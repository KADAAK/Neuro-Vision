from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak


DISCLAIMER = "This is an AI-generated research and decision-support summary. It is not a diagnosis or treatment recommendation and requires clinician review."

IMAGE_GROUPS = (
    ("MRI and Segmentation Results", (
        ("Original MRI", "original"), ("Annotated MRI", "annotated"),
        ("Tumor Segmentation Mask", "segmentation"), ("Tumor Boundary Visualization", "boundary"),
    )),
    ("Explainable AI Visualizations", (
        ("Grad-CAM Overlay", "gradcam_overlay"), ("Grad-CAM Heatmap", "gradcam_heatmap"),
        ("Input Gradient Overlay", "heatmap_overlay"), ("Input Gradient Heatmap", "heatmap_heatmap"),
        ("LIME", "lime"), ("SHAP Feature Importance", "shap"),
    )),
)


def _table(rows):
    table = Table(rows, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#154360")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    return table


def _fit_image(path: Path, max_width: float, max_height: float):
    with PILImage.open(path) as source:
        width, height = source.size
    scale = min(max_width / width, max_height / height)
    return Image(str(path), width=width * scale, height=height * scale)


def _append_image_group(story, title, image_items, assets, styles):
    cells = []
    for label, asset_key in image_items:
        path = assets.get(asset_key)
        if not path or not Path(path).is_file():
            continue
        cells.append([
            Paragraph(escape(label), styles["Heading3"]),
            _fit_image(Path(path), 3.0 * inch, 2.35 * inch),
        ])
    if not cells:
        return
    story.extend([Spacer(1, 10), Paragraph(escape(title), styles["Heading1"])])
    rows = [cells[i:i + 2] for i in range(0, len(cells), 2)]
    if len(rows[-1]) == 1:
        rows[-1].append("")
    grid = Table(rows, colWidths=[3.25 * inch, 3.25 * inch], hAlign="LEFT")
    grid.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#E2E8F0")),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(grid)


def _append_bullets(story, items, styles):
    for item in items or []:
        story.append(Paragraph("• " + escape(str(item)), styles["BodyText"]))
        story.append(Spacer(1, 3))


def generate_pdf(result: dict, assets: dict, destination: Path) -> Path:
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ConclusionTitle", parent=styles["Heading1"], textColor=colors.HexColor("#123B78"), fontSize=19, leading=23, spaceAfter=12))
    story = [
        Spacer(1, 1.0 * inch),
        Paragraph("NeuroVision MRI Analysis", styles["Title"]),
        Spacer(1, 0.2 * inch),
        Paragraph(f"Study ID: {escape(str(result['study_id']))}", styles["Heading2"]),
        Paragraph(DISCLAIMER, styles["BodyText"]), PageBreak(),
        Paragraph("MRI Analysis Overview", styles["Heading1"]),
        Paragraph(f"Predicted connected components: {int(result.get('tumor_count', 0))}", styles["BodyText"]),
    ]
    model = result.get("model", {})
    story.append(Paragraph(
        f"Active model: {escape(str(model.get('name', 'unknown')))} v{escape(str(model.get('version', 'unknown')))} "
        f"({escape(str(model.get('status', 'unknown')))}); checkpoint: {escape(str(model.get('checkpoint') or 'not reported'))}.",
        styles["BodyText"],
    ))
    for title, image_items in IMAGE_GROUPS:
        _append_image_group(story, title, image_items, assets, styles)

    story.extend([Spacer(1, 12), Paragraph("Tumor Measurements", styles["Heading1"])])
    tumor_rows = [["ID", "Area (px²)", "Width × Height (px)", "Max Feret (px)", "Centroid (row, col)"]]
    tumor_rows.extend([
        [t["tumor_id"], f"{t['area_pixels']:,}", f"{t['width_pixels']} × {t['height_pixels']}",
         f"{t['max_diameter_pixels']:.1f}", str([round(value, 1) for value in t["centroid"]])]
        for t in result.get("tumors", [])
    ])
    if len(tumor_rows) == 1:
        tumor_rows.append(["—", "No retained components", "—", "—", "—"])
    story.append(_table(tumor_rows))
    story.append(Paragraph(
        "Area counts foreground pixels; centroid is the mean (row, column); dimensions are bounding-box extents; "
        "maximum diameter is the region's maximum Feret diameter. Physical measurements require image spacing metadata.",
        styles["BodyText"],
    ))
    if result.get("pairwise_analysis"):
        story.extend([Spacer(1, 10), Paragraph("Pairwise Spatial Analysis", styles["Heading1"])])
        pair_rows = [["Pair", "Centroid distance (px)", "Boundary gap (px)", "Relative position"]]
        pair_rows.extend([
            [f"{pair['tumor_a']}–{pair['tumor_b']}", f"{pair['centroid_distance_pixels']:.1f}",
             f"{pair['boundary_distance_pixels']:.1f}", str(pair["relative_position"])]
            for pair in result["pairwise_analysis"]
        ])
        story.append(_table(pair_rows))

    crops = assets.get("crops", [])
    if result.get("tumors"):
        story.extend([Spacer(1, 10), Paragraph("Segmented Component Details", styles["Heading1"])])
        for index, tumor in enumerate(result["tumors"]):
            story.append(Paragraph(f"{escape(str(tumor['tumor_id']))}", styles["Heading2"]))
            if index < len(crops) and Path(crops[index]).is_file():
                story.append(_fit_image(Path(crops[index]), 2.2 * inch, 2.2 * inch))
            story.append(Paragraph(
                f"Area {int(tumor['area_pixels']):,} px²; centroid (row, column) "
                f"{escape(str([round(value, 1) for value in tumor['centroid']]))}; "
                f"bounding box {escape(str(tumor['bbox']))}; equivalent radius {tumor.get('equivalent_radius_pixels', 0):.1f} px.",
                styles["BodyText"],
            ))

    xai = result.get("metadata", {}).get("xai", {})
    story.extend([Spacer(1, 10), Paragraph("Explainable AI Method Status", styles["Heading1"])])
    for name, explanation in xai.get("methods", {}).items():
        state = explanation.get("status", "success" if explanation.get("available") else "unavailable")
        story.append(Paragraph(f"<b>{escape(name.upper())}: {escape(str(state))}.</b> {escape(str(explanation.get('note', '')))}", styles["BodyText"]))
    if xai.get("limitations"):
        story.append(Paragraph(escape(xai["limitations"]), styles["BodyText"]))

    conclusion = result.get("metadata", {}).get("conclusion", {})
    story.extend([PageBreak(), Paragraph("CONCLUSION REPORT", styles["ConclusionTitle"])])
    for heading, key, as_bullets in (
        ("Analysis Summary", "analysis_summary", False),
        ("Segmentation Findings", "segmentation_findings", True),
        ("Measurement Method", "measurement_method", False),
        ("Explainable AI Summary", "xai_summary", True),
        ("Model Reliability and Limitations", "model_reliability", True),
    ):
        story.append(Paragraph(heading, styles["Heading2"]))
        value = conclusion.get(key, [])
        if as_bullets:
            if key == "xai_summary":
                value = [f"{line.get('method')}: {line.get('status')}. {line.get('note', '')}" for line in value]
            _append_bullets(story, value, styles)
        else:
            story.append(Paragraph(escape(str(value or "No result was recorded.")), styles["BodyText"]))
    story.append(Paragraph("Final Conclusion", styles["Heading2"]))
    story.append(Paragraph(f"<b>{escape(str(conclusion.get('final_conclusion', 'No conclusion was generated.')))}</b>", styles["BodyText"]))
    story.append(Spacer(1, 10))
    story.append(Paragraph(escape(str(conclusion.get("disclaimer", DISCLAIMER))), styles["Italic"]))

    SimpleDocTemplate(str(destination), pagesize=A4, rightMargin=0.55 * inch, leftMargin=0.55 * inch).build(story)
    return destination
