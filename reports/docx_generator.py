from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from reports.pdf_generator import DISCLAIMER, IMAGE_GROUPS


def _add_image_group(doc: Document, heading: str, image_items, assets: dict) -> None:
    found = [(label, assets.get(key)) for label, key in image_items
             if assets.get(key) and Path(assets[key]).is_file()]
    if not found:
        return
    doc.add_heading(heading, level=1)
    rows = (len(found) + 1) // 2
    table = doc.add_table(rows=rows, cols=2)
    table.style = "Table Grid"
    for index, (label, path) in enumerate(found):
        cell = table.cell(index // 2, index % 2)
        cell.paragraphs[0].add_run(label).bold = True
        paragraph = cell.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.add_run().add_picture(str(path), width=Inches(3.0))


def generate_docx(result: dict, assets: dict, destination: Path) -> Path:
    doc = Document()
    doc.add_heading("NeuroVision MRI Analysis", 0)
    doc.add_paragraph(f"Study ID: {result['study_id']}")
    doc.add_paragraph(DISCLAIMER)
    doc.add_heading("MRI Analysis Overview", 1)
    doc.add_paragraph(f"Predicted connected components: {result.get('tumor_count', 0)}")
    model = result.get("model", {})
    doc.add_paragraph(
        f"Active model: {model.get('name', 'unknown')} v{model.get('version', 'unknown')} "
        f"({model.get('status', 'unknown')}); checkpoint: {model.get('checkpoint') or 'not reported'}; "
        f"epoch: {model.get('checkpoint_epoch') if model.get('checkpoint_epoch') is not None else 'not reported'}."
    )
    for heading, image_items in IMAGE_GROUPS:
        _add_image_group(doc, heading, image_items, assets)

    doc.add_heading("Tumor Measurements", 1)
    table = doc.add_table(rows=1, cols=5)
    table.style = "Light Shading Accent 1"
    headers = ["ID", "Area (px²)", "Dimensions (W × H)", "Max Feret (px)", "Centroid (row, column)"]
    for cell, text in zip(table.rows[0].cells, headers):
        cell.text = text
    for tumor in result.get("tumors", []):
        cells = table.add_row().cells
        values = [tumor["tumor_id"], str(tumor["area_pixels"]),
                  f"{tumor['width_pixels']} × {tumor['height_pixels']}",
                  f"{tumor['max_diameter_pixels']:.1f}", str([round(value, 1) for value in tumor["centroid"]])]
        for cell, value in zip(cells, values):
            cell.text = value
    if not result.get("tumors"):
        cells = table.add_row().cells
        cells[0].text = "No retained components"
    doc.add_paragraph(
        "Area counts foreground pixels; centroid is the mean (row, column); dimensions are bounding-box extents; "
        "maximum diameter is the region's maximum Feret diameter. Physical measurements require image spacing metadata."
    )
    if result.get("pairwise_analysis"):
        doc.add_heading("Pairwise Spatial Analysis", 1)
        pairs_table = doc.add_table(rows=1, cols=4)
        pairs_table.style = "Light Shading Accent 1"
        for cell, text in zip(pairs_table.rows[0].cells,
                              ["Pair", "Centroid distance (px)", "Boundary gap (px)", "Relative position"]):
            cell.text = text
        for pair in result["pairwise_analysis"]:
            cells = pairs_table.add_row().cells
            for cell, value in zip(cells, [f"{pair['tumor_a']}–{pair['tumor_b']}",
                                           f"{pair['centroid_distance_pixels']:.1f}",
                                           f"{pair['boundary_distance_pixels']:.1f}", pair["relative_position"]]):
                cell.text = str(value)
    if result.get("tumors"):
        doc.add_heading("Segmented Component Details", 1)
        crops = assets.get("crops", [])
        for index, tumor in enumerate(result["tumors"]):
            doc.add_heading(str(tumor["tumor_id"]), 2)
            if index < len(crops) and Path(crops[index]).is_file():
                doc.add_picture(str(crops[index]), width=Inches(2.2))
            doc.add_paragraph(
                f"Area {tumor['area_pixels']:,} px²; centroid (row, column) {tumor['centroid']}; "
                f"bounding box {tumor['bbox']}; equivalent radius {tumor.get('equivalent_radius_pixels', 0):.1f} px."
            )

    xai = result.get("metadata", {}).get("xai", {})
    doc.add_heading("Explainable AI Method Status", 1)
    for name, explanation in xai.get("methods", {}).items():
        state = explanation.get("status", "success" if explanation.get("available") else "unavailable")
        doc.add_paragraph(f"{name.upper()}: {state}. {explanation.get('note', '')}")
    if xai.get("limitations"):
        doc.add_paragraph(xai["limitations"])

    conclusion = result.get("metadata", {}).get("conclusion", {})
    doc.add_page_break()
    title = doc.add_heading("CONCLUSION REPORT", 0)
    for run in title.runs:
        run.bold = True
        run.font.color.rgb = RGBColor(18, 59, 120)
    sections = (
        ("Analysis Summary", "analysis_summary", False),
        ("Segmentation Findings", "segmentation_findings", True),
        ("Measurement Method", "measurement_method", False),
        ("Explainable AI Summary", "xai_summary", True),
        ("Model Reliability and Limitations", "model_reliability", True),
    )
    for heading, key, as_list in sections:
        doc.add_heading(heading, 2)
        value = conclusion.get(key, [])
        if as_list:
            for item in value:
                if key == "xai_summary" and isinstance(item, dict):
                    text = f"{item.get('method')}: {item.get('status')}. {item.get('note', '')}"
                else:
                    text = str(item)
                doc.add_paragraph(text, style="List Bullet")
        else:
            doc.add_paragraph(str(value or "No result was recorded."))
    doc.add_heading("Final Conclusion", 2)
    final = doc.add_paragraph()
    final_run = final.add_run(str(conclusion.get("final_conclusion", "No conclusion was generated.")))
    final_run.bold = True
    final_run.font.size = Pt(12)
    doc.add_paragraph(str(conclusion.get("disclaimer", DISCLAIMER)), style="Caption")
    doc.save(destination)
    return destination
