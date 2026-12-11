"""Create independent, truthful explanations for the active segmentation model."""
import logging
from pathlib import Path

from ml.inference.predictor import UNetPredictor

logger = logging.getLogger(__name__)


class XAIService:
    def generate(self, model, study_id: str, image, output_dir: Path, asset_names: dict) -> dict:
        unavailable_model = (
            "The active model has no differentiable segmentation graph; this method requires the trained U-Net."
        )
        methods = {
            "segmentation": {
                "available": True, "status": "success",
                "note": "The displayed mask and connected components are the active model's predicted foreground; component measurements are computed from those pixels.",
            },
            "gradcam": {"available": False, "status": "unavailable", "note": unavailable_model},
            "heatmap": {"available": False, "status": "unavailable", "note": unavailable_model},
            "lime": {"available": False, "status": "unavailable", "note": unavailable_model},
            "shap": {"available": False, "status": "unavailable", "note": unavailable_model},
            "counterfactual": {
                "available": False, "status": "unavailable",
                "note": "No anatomy- and acquisition-constrained MRI counterfactual method is implemented. Pixel edits would be hypothetical and could be anatomically implausible, so no alternative image is presented.",
            },
        }
        images = {
            "segmentation": "/files/" + asset_names.get("segmentation", ""),
            "annotated": "/files/" + asset_names.get("annotated", ""),
            "boundary": "/files/" + asset_names.get("boundary", asset_names.get("annotated", "")),
        }
        visualizations = {}

        if isinstance(model, UNetPredictor):
            try:
                gradients = model.explain(image, output_dir, study_id)
                for method, legacy_key, status_key in (
                    ("gradcam", "gradcam", "gradcam"),
                    ("heatmap", "heatmap", "heatmap"),
                ):
                    detail = gradients.get("methods", {}).get(status_key, {})
                    status = detail.get("status", "success" if gradients.get(legacy_key) else "unavailable")
                    reason = detail.get("reason")
                    note = gradients.get("status") if status == "success" else reason or gradients.get("status", "Attribution was not generated.")
                    overlay_path = gradients.get(f"{legacy_key}_overlay") or gradients.get(legacy_key)
                    heatmap_path = gradients.get(f"{legacy_key}_heatmap")
                    urls = self._visualization_urls(output_dir, overlay_path, heatmap_path, status, reason)
                    status = urls["status"]
                    if status == "error":
                        note = urls["reason"] or note
                    visualizations["gradcam" if method == "gradcam" else "input_gradient"] = urls
                    methods[method] = {"available": status == "success", "status": status, "note": note}
                    if method == "gradcam":
                        images["gradcam"] = urls["overlay_url"]
                        images["gradcam_heatmap"] = urls["heatmap_url"]
                    else:
                        images["heatmap"] = urls["overlay_url"]
                        images["heatmap_heatmap"] = urls["heatmap_url"]
            except Exception as exc:
                logger.exception("Gradient XAI failed for study %s", study_id)
                reason = f"{type(exc).__name__}: {exc}"
                for method, key in (("gradcam", "gradcam"), ("heatmap", "input_gradient")):
                    methods[method] = {"available": False, "status": "error", "note": reason}
                    visualizations[key] = self._visualization_urls(output_dir, None, None, "error", reason)

            try:
                from ml.explainability.superpixel import explain_superpixels
                superpixel_results = explain_superpixels(model, image, output_dir, study_id)
                for method in ("lime", "shap"):
                    detail = superpixel_results.get(method, {"status": "error", "reason": "Method returned no result."})
                    status = detail["status"]
                    reason = detail.get("reason")
                    note = detail.get("note", "")
                    if status == "success":
                        image_url = "/files/" + Path(detail["overlay_path"]).name
                        heatmap_url = "/files/" + Path(detail["heatmap_path"]).name
                        note += f" Generated from {detail['superpixel_count']} superpixels and {detail['perturbation_count']} model perturbations."
                        visualizations[method] = {"status": "success", "reason": None, "overlay_url": image_url, "heatmap_url": heatmap_url}
                        images[method] = image_url
                        images[f"{method}_heatmap"] = heatmap_url
                    else:
                        visualizations[method] = {"status": status, "reason": reason, "overlay_url": None, "heatmap_url": None}
                        note = f"{note} {reason or ''}".strip()
                    methods[method] = {"available": status == "success", "status": status, "note": note}
            except Exception as exc:
                logger.exception("Superpixel XAI failed for study %s", study_id)
                reason = f"{type(exc).__name__}: {exc}"
                for method in ("lime", "shap"):
                    methods[method] = {"available": False, "status": "error", "note": reason}
                    visualizations[method] = {"status": "error", "reason": reason, "overlay_url": None, "heatmap_url": None}

            limitations = (
                "The model does not provide calibrated confidence or uncertainty. Grad-CAM and input gradients explain model scores, "
                "while LIME and sampled KernelSHAP approximate superpixel contributions. No validated anatomy-preserving counterfactual "
                "method is configured. Explanations are not clinically validated."
            )
        else:
            for method in ("gradcam", "heatmap", "lime", "shap"):
                methods[method] = {"available": False, "status": "unavailable", "note": unavailable_model}
                key = "input_gradient" if method == "heatmap" else method
                visualizations[key] = {"status": "unavailable", "reason": unavailable_model, "overlay_url": None, "heatmap_url": None}
            limitations = "The active model is not a differentiable trained U-Net. Gradient and superpixel explainers need actual model predictions; they were not generated. No calibrated confidence, uncertainty, or validated counterfactual method is available."

        visualizations.setdefault("counterfactual", {
            "status": "unavailable", "reason": methods["counterfactual"]["note"],
            "overlay_url": None, "heatmap_url": None,
        })
        methods["lime"]["explanation_type"] = "SLIC superpixel local surrogate"
        methods["shap"]["explanation_type"] = "Sampled KernelSHAP superpixel attribution"
        supported_statuses = [methods[key]["status"] for key in ("gradcam", "heatmap", "lime", "shap")]
        overall_status = "partial_success" if any(state == "success" for state in supported_statuses) else "unavailable"
        return {
            "status": overall_status,
            "methods": methods,
            "images": images,
            "visualizations": visualizations,
            "grad_cam": visualizations.get("gradcam", self._unavailable(methods["gradcam"]["note"])),
            "input_gradient": visualizations.get("input_gradient", self._unavailable(methods["heatmap"]["note"])),
            "confidence": None,
            "limitations": limitations,
        }

    @staticmethod
    def _visualization_urls(output_dir, overlay_path, heatmap_path, status, reason):
        overlay_url = "/files/" + Path(overlay_path).name if overlay_path and Path(overlay_path).is_file() else None
        heatmap_url = "/files/" + Path(heatmap_path).name if heatmap_path and Path(heatmap_path).is_file() else None
        if status == "success" and (not overlay_url or not heatmap_url):
            status = "error"
            reason = "Attribution image file is missing after generation."
        return {"status": status, "reason": reason, "overlay_url": overlay_url, "heatmap_url": heatmap_url}

    @staticmethod
    def _unavailable(reason):
        return {"status": "unavailable", "reason": reason, "overlay_url": None, "heatmap_url": None}
