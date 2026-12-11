from pathlib import Path

import numpy as np
import torch
from PIL import Image

from backend.services.xai_service import XAIService
from ml.inference.predictor import MockSegmentationModel, UNetPredictor
from ml.models.unet import UNet
from ml.config import TrainingConfig


def test_unet_explanations_use_gradients_and_save_aligned_images(tmp_path: Path):
    # Test the real U-Net architecture and attribution code path. Random parameters
    # here are test-only; this does not claim trained-checkpoint clinical behavior.
    torch.manual_seed(1)
    predictor = UNetPredictor.__new__(UNetPredictor)
    predictor.device = torch.device("cpu")
    predictor.config = TrainingConfig(image_size=(64, 64), base_channels=2, threshold=0.5)
    predictor.model = UNet(in_channels=1, out_channels=1, base_channels=2).eval()
    sample_mri = Path(__file__).resolve().parents[1] / "dataset" / "Images" / "test_mri_01.png"
    with Image.open(sample_mri) as source:
        mri = np.asarray(source.convert("L"))
    height, width = mri.shape

    result = XAIService().generate(
        predictor, "gradient-test", mri, tmp_path,
        {"annotated": "annotated.png", "segmentation": "mask.png"},
    )

    assert result["methods"]["gradcam"]["status"] == "success"
    assert result["methods"]["heatmap"]["status"] == "success"
    assert result["grad_cam"]["status"] == "success"
    assert result["input_gradient"]["status"] == "success"
    for name in ("gradcam", "input_gradient"):
        for variant in ("heatmap_url", "overlay_url"):
            url = result["visualizations"][name][variant]
            assert url.startswith("/files/")
            path = tmp_path / url.rsplit("/", 1)[-1]
            assert path.is_file() and path.stat().st_size > 0
            with Image.open(path) as rendered:
                assert rendered.size == (width, height)
                pixels = np.asarray(rendered)
                assert np.isfinite(pixels).all()
                assert pixels.std() > 0
    assert not predictor.model.training


def test_mock_model_reports_gradient_methods_unavailable(tmp_path: Path):
    result = XAIService().generate(MockSegmentationModel(), "mock-test", np.zeros((20, 20), dtype=np.uint8), tmp_path, {"annotated": "annotated.png", "segmentation": "mask.png"})
    for method, visual in (("gradcam", "gradcam"), ("heatmap", "input_gradient")):
        assert result["methods"][method]["status"] == "unavailable"
        assert result["visualizations"][visual]["heatmap_url"] is None
        assert "differentiable segmentation graph" in result["visualizations"][visual]["reason"]
