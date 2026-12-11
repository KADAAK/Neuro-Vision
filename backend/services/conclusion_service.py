"""Build an analysis-grounded conclusion summary without clinical inference."""


METHOD_LABELS = {
    "gradcam": "Grad-CAM",
    "heatmap": "Input Gradient",
    "lime": "LIME",
    "shap": "SHAP",
    "counterfactual": "Prediction Alternatives",
}


class ConclusionService:
    def build(self, tumors: list[dict], model: dict, xai: dict, warnings: list[str]) -> dict:
        count = len(tumors)
        summary = (
            f"The active segmentation model returned {count} retained foreground component(s) "
            "from the uploaded MRI. These are model predictions, not confirmed diagnoses."
            if count else
            "The active segmentation model returned no retained foreground components for the uploaded MRI. "
            "This result does not rule out disease."
        )
        findings = []
        for tumor in tumors:
            centroid = tumor.get("centroid", [])
            centroid_text = ", ".join(f"{value:.1f}" for value in centroid)
            findings.append(
                f"{tumor.get('tumor_id', 'Component')}: area {tumor.get('area_pixels', 0):,} pixels; "
                f"bounding dimensions {tumor.get('width_pixels', 0)} × {tumor.get('height_pixels', 0)} pixels; "
                f"maximum Feret diameter {tumor.get('max_diameter_pixels', 0):.1f} pixels; "
                f"centroid (row, column) ({centroid_text})."
            )
        if not findings:
            findings.append("No connected foreground components met the analysis size threshold.")

        method_results = xai.get("methods", {})
        xai_summary = []
        for key, label in METHOD_LABELS.items():
            detail = method_results.get(key, {})
            status = detail.get("status", "unavailable")
            note = detail.get("note", "No method result was recorded.")
            xai_summary.append({"method": label, "status": status, "note": note})

        confidence = xai.get("confidence")
        reliability = [
            f"Active model: {model.get('name', 'unknown')} v{model.get('version', 'unknown')} ({model.get('status', 'unknown')}).",
            f"Checkpoint: {model.get('checkpoint') or 'not reported'}; epoch: {model.get('checkpoint_epoch') if model.get('checkpoint_epoch') is not None else 'not reported'}.",
            "The checkpoint's saved validation metrics describe its validation set; they are not confidence for this MRI.",
            "Per-scan calibrated confidence and uncertainty are unavailable." if confidence is None else f"Reported confidence: {confidence}.",
        ]
        if not any(tumor.get("physical_measurements_available") for tumor in tumors):
            reliability.append("Physical area and volume cannot be calculated because image spacing metadata is unavailable; measurements are in pixels/voxels.")
        reliability.extend(warnings)

        available = [item["method"] for item in xai_summary if item["status"] == "success"]
        unavailable = [item["method"] for item in xai_summary if item["status"] != "success"]
        method_line = "Generated explanations: " + (", ".join(available) if available else "none") + "."
        if unavailable:
            method_line += " Not generated: " + ", ".join(unavailable) + "; see method-specific reasons above."
        final = f"{summary} {method_line} This is an AI-generated research and decision-support summary, not a clinically validated diagnosis or treatment recommendation."
        return {
            "title": "CONCLUSION REPORT",
            "analysis_summary": summary,
            "segmentation_findings": findings,
            "measurement_method": "Area is the count of foreground pixels. Centroid is the mean (row, column) coordinate of component pixels. Width and height are bounding-box extents. Maximum diameter is the region's maximum Feret diameter. Physical units are reported only when image spacing is available.",
            "xai_summary": xai_summary,
            "model_reliability": reliability,
            "limitations": xai.get("limitations", "No additional limitations were recorded."),
            "final_conclusion": final,
            "disclaimer": "AI-generated research/decision-support summary. Not a diagnosis and not a substitute for clinician review.",
        }
