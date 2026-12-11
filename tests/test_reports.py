from pathlib import Path
from zipfile import ZipFile
from PIL import Image
from reports.pdf_generator import generate_pdf
from reports.docx_generator import generate_docx


def sample_result():
    return {"study_id":"test", "tumor_count":1, "model":{"name":"mock","version":"0.1"}, "tumors":[{"tumor_id":"T1","area_pixels":10,"max_diameter_pixels":4.0,"width_pixels":4,"height_pixels":3,"centroid":[2,2],"bbox":[1,1,3,3],"equivalent_radius_pixels":1.8}],"pairwise_analysis":[],"metadata":{"xai":{"methods":{"lime":{"status":"success","available":True,"note":"Test surrogate"}},"limitations":"No calibrated uncertainty."},"conclusion":{"analysis_summary":"One predicted component.","segmentation_findings":["T1 area 10"],"measurement_method":"Pixel counts.","xai_summary":[{"method":"LIME","status":"success","note":"Test surrogate"}],"model_reliability":["No calibrated confidence."],"final_conclusion":"One model-predicted component. Not a diagnosis.","disclaimer":"Not a diagnosis."}}}


def test_generates_reports(tmp_path: Path):
    image=tmp_path/"image.png"; Image.new("L",(20,20)).save(image)
    assets={"original":image,"annotated":image,"segmentation":image,"boundary":image,"gradcam_overlay":image,"heatmap_overlay":image,"lime":image,"shap":image,"crops":[image]}
    pdf=generate_pdf(sample_result(),assets,tmp_path/"report.pdf")
    docx=generate_docx(sample_result(),assets,tmp_path/"report.docx")
    assert pdf.exists() and pdf.stat().st_size > 0
    assert docx.exists() and docx.stat().st_size > 0
    with ZipFile(docx) as archive:
        document_xml = archive.read("word/document.xml")
        assert document_xml.count(b"<w:drawing>") >= 6
        assert b"CONCLUSION REPORT" in document_xml
        assert b"Final Conclusion" in document_xml
