"""Model-linked superpixel LIME and sampled KernelSHAP for 2D U-Net output."""
from __future__ import annotations

from math import comb
from pathlib import Path
import logging

import numpy as np
from PIL import Image
from skimage.segmentation import slic

logger = logging.getLogger(__name__)


def _fit_weighted_surrogate(features: np.ndarray, targets: np.ndarray, weights: np.ndarray) -> np.ndarray:
    design = np.column_stack((np.ones(len(features)), features.astype(np.float64)))
    root_weights = np.sqrt(np.maximum(weights, 1e-10))
    weighted_design = design * root_weights[:, None]
    weighted_targets = targets * root_weights
    penalty = np.eye(design.shape[1], dtype=np.float64) * 1e-3
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(weighted_design.T @ weighted_design + penalty,
                                   weighted_design.T @ weighted_targets)
    return coefficients[1:]


def _color_attribution(image: np.ndarray, segments: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    magnitude = float(np.max(np.abs(values)))
    if not np.isfinite(magnitude) or magnitude <= 1e-12:
        raise ValueError("Superpixel surrogate returned zero or non-finite feature weights.")
    scores = np.clip(values / magnitude, -1.0, 1.0)
    signed_map = scores[segments]
    heatmap = np.zeros((*image.shape, 3), dtype=np.uint8)
    positive = np.clip(signed_map, 0, 1)
    negative = np.clip(-signed_map, 0, 1)
    # Positive contributions are red; negative contributions are blue.
    heatmap[..., 0] = np.uint8(230 * positive)
    heatmap[..., 2] = np.uint8(230 * negative)
    gray = np.repeat(image[..., None], 3, axis=2)
    opacity = (0.18 + 0.42 * np.abs(signed_map))[..., None]
    overlay = np.clip(gray * (1.0 - opacity) + heatmap * opacity, 0, 255).astype(np.uint8)
    return heatmap, overlay


def explain_superpixels(predictor, image: np.ndarray, output_dir: Path, study_id: str,
                        n_segments: int = 40, num_samples: int = 96, batch_size: int = 8) -> dict:
    """Explain the mean foreground probability on the model's own predicted region.

    LIME and KernelSHAP use the same actual U-Net perturbation predictions, then fit
    their respective weighted local surrogates over SLIC superpixels.
    """
    import torch

    source = np.asarray(image)
    if source.ndim == 3:
        source = source.mean(axis=-1)
    source = np.nan_to_num(source.astype(np.float32))
    if source.ndim != 2 or min(source.shape) < 8:
        raise ValueError(f"Expected a 2D MRI slice with each dimension >= 8, received {source.shape}.")
    display = np.clip(source, 0, 255).astype(np.uint8)
    normalized = display.astype(np.float32) / max(float(display.max()), 1.0)
    segments = slic(normalized, n_segments=n_segments, compactness=8.0, sigma=0.8,
                    start_label=0, channel_axis=None, enforce_connectivity=True)
    segment_ids = np.unique(segments)
    feature_count = len(segment_ids)
    if feature_count < 2:
        raise ValueError("SLIC produced fewer than two superpixels for this MRI.")
    # Reindex so each feature maps directly to a contiguous segment id.
    segments = np.searchsorted(segment_ids, segments).astype(np.int32)

    original_tensor, _ = predictor._input_tensor(source)
    predictor.model.eval()
    with torch.no_grad():
        original_logits = predictor.model(original_tensor)
        foreground = original_logits[0, 0]
        original_probability = torch.sigmoid(foreground)
        target_mask = original_probability >= predictor.config.threshold
        if not bool(target_mask.any()):
            target_mask = torch.zeros_like(original_probability, dtype=torch.bool)
            target_mask.flatten()[original_probability.flatten().argmax()] = True
        target_indices = target_mask.flatten()

    seed = sum((index + 1) * value for index, value in enumerate(study_id.encode("utf-8")))
    rng = np.random.default_rng(seed)
    samples = max(num_samples, feature_count + 16)
    lime_design = rng.integers(0, 2, size=(samples, feature_count), dtype=np.int8)
    lime_design[0] = 1
    lime_design[1] = 0

    # KernelSHAP sampling covers small and large coalitions instead of relying only
    # on Bernoulli masks, which rarely sample coalition sizes near the endpoints.
    shap_design = np.zeros((samples, feature_count), dtype=np.int8)
    shap_design[0] = 1
    shap_design[1] = 0
    for row in range(2, samples):
        size = int(rng.integers(1, feature_count))
        shap_design[row, rng.choice(feature_count, size=size, replace=False)] = 1

    baseline = float(np.percentile(display, 5))
    design = np.concatenate((lime_design, shap_design), axis=0)
    perturbed = []
    for coalition in design:
        candidate = source.copy()
        removed = np.flatnonzero(coalition == 0)
        if removed.size:
            candidate[np.isin(segments, removed)] = baseline
        perturbed.append(predictor._input_tensor(candidate)[0])

    target_values = []
    with torch.no_grad():
        for start in range(0, len(perturbed), batch_size):
            batch = torch.cat(perturbed[start:start + batch_size], dim=0).to(predictor.device)
            probabilities = torch.sigmoid(predictor.model(batch))[:, 0].flatten(1)
            target_values.extend(probabilities[:, target_indices].mean(dim=1).cpu().numpy().tolist())
    predictions = np.asarray(target_values, dtype=np.float64)
    if not np.isfinite(predictions).all():
        raise ValueError("U-Net returned non-finite probabilities for superpixel perturbations.")

    lime_outputs = predictions[:samples]
    shap_outputs = predictions[samples:]
    all_features = np.ones(feature_count, dtype=np.float64)
    cosine = (lime_design @ all_features) / np.maximum(
        np.linalg.norm(lime_design, axis=1) * np.sqrt(feature_count), 1e-9)
    lime_weights = np.exp(-((1.0 - cosine) / 0.25) ** 2)

    coalition_sizes = shap_design.sum(axis=1)
    shap_weights = np.empty(samples, dtype=np.float64)
    for row, size in enumerate(coalition_sizes):
        if size in (0, feature_count):
            shap_weights[row] = 1e6
        else:
            shap_weights[row] = (feature_count - 1) / (comb(feature_count, int(size)) * size * (feature_count - size))

    fitted = {}
    explanations = {
        "lime": (lime_design, lime_outputs, lime_weights,
                 "SLIC superpixels ranked by a local weighted surrogate of the U-Net foreground probability."),
        "shap": (shap_design, shap_outputs, shap_weights,
                 "Sampled KernelSHAP values over SLIC superpixels; red supports and blue reduces the selected foreground probability."),
    }
    for method, (features, targets, weights, note) in explanations.items():
        try:
            coefficients = _fit_weighted_surrogate(features, targets, weights)
            heatmap, overlay = _color_attribution(display, segments, coefficients)
            output_dir.mkdir(parents=True, exist_ok=True)
            heat_path = output_dir / f"{study_id}_xai_{method}_heatmap.png"
            overlay_path = output_dir / f"{study_id}_xai_{method}_overlay.png"
            Image.fromarray(heatmap).save(heat_path)
            Image.fromarray(overlay).save(overlay_path)
            fitted[method] = {
                "status": "success", "reason": None, "note": note,
                "heatmap_path": heat_path, "overlay_path": overlay_path,
                "superpixel_count": feature_count,
                "perturbation_count": samples,
            }
        except Exception as exc:
            logger.exception("%s superpixel explanation failed for study %s", method, study_id)
            fitted[method] = {"status": "error", "reason": f"{type(exc).__name__}: {exc}", "note": note}
    return fitted
