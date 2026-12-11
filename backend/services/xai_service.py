"""Build truthful, model-linked explanation metadata for an analysis result."""
import logging
from pathlib import Path

from ml.inference.predictor import UNetPredictor

logger = logging.getLogger(__name__)


class XAIService:
    def generate(self, model, study_id: str, image, output_dir: Path, asset_names: dict) -> dict:
        methods = {
            "gradcam": {"available": False, "note": "Requires an available trained U-Net checkpoint."},
            "heatmap": {"available": False, "note": "Requires an available trained U-Net checkpoint."},
            "segmentation": {"available": True, "note": "Red boundary and mask are the model's predicted segmentation; measurements are derived from that mask."},
            "shap": {"available": False, "note": "Unavailable: no SHAP image explainer is installed/configured for this model."},
            "lime": {"available": False, "note": "Unavailable: no LIME image explainer is installed/configured for this model."},
            "counterfactual": {"available": False, "note": "Unavailable: no validated plausible counterfactual method is configured."},
        }
        images = {"segmentation": "/files/" + asset_names["annotated"], "mask": "/files/" + asset_names["segmentation"]}
        results = {}
        if isinstance(model, UNetPredictor):
            try:
                generated = model.explain(image, output_dir, study_id)
                for name in ("gradcam", "heatmap"):
                    detail = generated.get("methods", {}).get(name, {"status": "success" if generated.get(name) else "unavailable"})
                    if generated.get(name) and detail.get("status") == "success":
                        methods[name] = {"available": True, "status": "success", "note": generated["status"]}
                        images[name] = "/files/" + generated[name].name
                        heatmap_key = f"{name}_heatmap"
                        overlay_key = f"{name}_overlay"
                        results[name] = {
                            "status": detail.get("status", "success"),
                            "reason": detail.get("reason"),
                            "heatmap_url": "/files/" + generated[heatmap_key].name,
                            "overlay_url": "/files/" + generated[overlay_key].name,
                        }
                        images[heatmap_key] = "/files/" + generated[heatmap_key].name
                        images[overlay_key] = "/files/" + generated[overlay_key].name
                    else:
                        state = detail.get("status", "unavailable")
                        reason = detail.get("reason") or generated["status"]
                        methods[name] = {"available": False, "status": state, "note": reason}
                        results[name] = {"status": state, "reason": reason, "heatmap_url": None, "overlay_url": None}
            except Exception as exc:
                logger.exception("XAI gradient attribution failed for study %s", study_id)
                for name in ("gradcam", "heatmap"):
                    methods[name] = {"available": False, "status": "error", "note": f"Attribution failed: {type(exc).__name__}: {exc}"}
                    results[name] = {"status": "error", "reason": f"{type(exc).__name__}: {exc}", "heatmap_url": None, "overlay_url": None}
        else:
            reason = "Unavailable: the active model is the non-trained mock fallback, so it has no activations or gradients. Configure a valid trained U-Net checkpoint to generate attribution maps."
            for name in ("gradcam", "heatmap"):
                methods[name] = {"available": False, "status": "unavailable", "note": reason}
                results[name] = {"status": "unavailable", "reason": reason, "heatmap_url": None, "overlay_url": None}
        if isinstance(model, UNetPredictor):
            limitations = "No calibrated confidence or uncertainty estimate is available. Explanations are model-attribution aids, not clinically validated findings. SHAP, LIME, and plausible counterfactuals are not configured for this model."
        else:
            limitations = "No calibrated confidence or uncertainty estimate is available. No usable trained U-Net checkpoint is active, so this analysis uses the non-trained mock segmentation fallback; Grad-CAM and input-gradient visualizations are unavailable because the mock has no model activations or gradients. SHAP, LIME, and plausible counterfactuals are not configured. Outputs are not diagnostic."
        return {
            "methods": methods,
            "images": images,
            "visualizations": results,
            "grad_cam": results.get("gradcam", {"status": "unavailable", "reason": methods["gradcam"]["note"], "heatmap_url": None, "overlay_url": None}),
            "input_gradient": results.get("heatmap", {"status": "unavailable", "reason": methods["heatmap"]["note"], "heatmap_url": None, "overlay_url": None}),
            "confidence": None,
            "limitations": limitations,
        }
