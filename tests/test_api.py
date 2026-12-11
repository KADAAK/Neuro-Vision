from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from backend.main import app
from backend.config import settings
import backend.services.segmentation_service as segmentation_service


def test_health():
    with TestClient(app) as client:
        response=client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_reject_invalid_upload():
    with TestClient(app) as client:
        response=client.post("/api/upload",files={"file":("not-mri.txt",b"no", "text/plain")})
    assert response.status_code == 415


def test_accept_nii_gz_upload_validation():
    with TestClient(app) as client:
        response=client.post("/api/upload",files={"file":("test.nii.gz",b"fake nii content", "application/gzip")})
    assert response.status_code == 200


def test_upload_analyze_uses_checkpoint_and_serves_real_xai(tmp_path: Path, monkeypatch):
    checkpoint = Path(__file__).resolve().parents[1] / "ml" / "checkpoints" / "brain_tumor_root_dataset_best.pth"
    assert checkpoint.is_file() and checkpoint.stat().st_size > 0
    source_path = Path(__file__).resolve().parents[1] / "dataset" / "Images" / "test_mri_01.png"
    monkeypatch.setattr(settings, "model_path", str(checkpoint))
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(settings, "processed_dir", tmp_path / "processed")
    monkeypatch.setattr(settings, "prediction_dir", tmp_path / "predictions")
    monkeypatch.setattr(settings, "report_dir", tmp_path / "reports")
    monkeypatch.setattr(settings, "database_path", tmp_path / "studies.sqlite")
    monkeypatch.setattr(segmentation_service, "_service", None)
    files_route = next(route for route in app.routes if getattr(route, "name", None) == "files")
    monkeypatch.setattr(files_route.app, "directory", settings.processed_dir)
    monkeypatch.setattr(files_route.app, "all_directories", [settings.processed_dir])
    monkeypatch.setattr(files_route.app, "config_checked", False)
    reports_route = next(route for route in app.routes if getattr(route, "name", None) == "reports")
    monkeypatch.setattr(reports_route.app, "directory", settings.report_dir)
    monkeypatch.setattr(reports_route.app, "all_directories", [settings.report_dir])
    monkeypatch.setattr(reports_route.app, "config_checked", False)

    with source_path.open("rb") as mri_file, TestClient(app) as client:
        uploaded = client.post("/api/upload", files={"file": ("test_mri.png", mri_file, "image/png")})
        assert uploaded.status_code == 200, uploaded.text
        study_id = uploaded.json()["study_id"]
        analyzed = client.post(f"/api/analysis/{study_id}")
        assert analyzed.status_code == 200, analyzed.text

        result = analyzed.json()
        assert result["model"]["status"] == "trained"
        assert result["model"]["checkpoint"] == checkpoint.name
        assert result["model"]["checkpoint_epoch"] == 27
        assert result["model"]["parameter_count"] > 1_000_000
        assert result["metadata"]["conclusion"]["title"] == "CONCLUSION REPORT"
        assert "not a clinically validated diagnosis" in result["metadata"]["conclusion"]["final_conclusion"]
        xai = result["metadata"]["xai"]
        assert xai["status"] == "partial_success"
        assert xai["grad_cam"]["status"] == "success"
        assert xai["input_gradient"]["status"] == "success"
        assert xai["methods"]["lime"]["status"] == "success"
        assert xai["methods"]["shap"]["status"] == "success"
        assert xai["methods"]["counterfactual"]["status"] == "unavailable"
        assert "anatomy" in xai["methods"]["counterfactual"]["note"]
        ground_truth_path = Path(__file__).resolve().parents[1] / "dataset" / "Masks" / "test_mri_01.png"
        ground_truth = np.asarray(Image.open(ground_truth_path).convert("L")) > 0
        predicted_response = client.get(result["segmentation_url"])
        assert predicted_response.status_code == 200
        predicted_mask = np.asarray(Image.open(BytesIO(predicted_response.content)).convert("L")) > 0
        intersection = np.count_nonzero(ground_truth & predicted_mask)
        dice = 2 * intersection / max(int(ground_truth.sum() + predicted_mask.sum()), 1)
        assert dice >= 0.70, f"Ground-truth Dice below acceptance threshold: {dice:.3f}"
        expected_size = (result["image_shape"][1], result["image_shape"][0])
        for visualization in (xai["grad_cam"], xai["input_gradient"], xai["visualizations"]["lime"], xai["visualizations"]["shap"]):
            for key in ("heatmap_url", "overlay_url"):
                response = client.get(visualization[key])
                assert response.status_code == 200
                image = Image.open(BytesIO(response.content))
                assert image.format == "PNG"
                assert image.size == expected_size
                assert np.asarray(image).std() > 0
        for report_format in ("pdf", "docx"):
            report = client.post(f"/api/reports/{study_id}/{report_format}")
            assert report.status_code == 200, report.text
            download = client.get(report.json()["download_url"])
            assert download.status_code == 200
            assert len(download.content) > 100


def test_missing_checkpoint_fails_without_mock_fallback(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "model_path", str(tmp_path / "missing-checkpoint.pth"))
    try:
        segmentation_service.SegmentationService()
    except FileNotFoundError as exc:
        assert "Trained U-Net checkpoint not found" in str(exc)
    else:
        raise AssertionError("Missing checkpoint must not silently select the mock model.")
