from pathlib import Path
import numpy as np
from backend.config import settings
from ml.inference.predictor import MockSegmentationModel, UNetPredictor
from ml.models.unet import BaseSegmentationModel

class SegmentationService:
    """Single replacement point for mock, U-Net, Attention U-Net, or U-Net++ models."""

    def __init__(self, model: BaseSegmentationModel | None = None):
        if model is not None:
            self.model = model
        else:
            root = Path(__file__).resolve().parents[2]
            checkpoint = Path(settings.model_path) if settings.model_path else root / "ml" / "checkpoints" / "brain_tumor_root_dataset_best.pth"
            if not checkpoint.is_absolute():
                checkpoint = root / checkpoint
            if not checkpoint.is_file():
                raise FileNotFoundError(
                    f"Trained U-Net checkpoint not found: {checkpoint}. "
                    "Train the model with `python train_unet.py` or configure MODEL_PATH."
                )
            # Loading and compatibility errors must reach the caller; never silently
            # present the mock algorithm as a trained model's prediction.
            self.model = UNetPredictor(checkpoint)

    def predict(self, image: np.ndarray) -> np.ndarray:
        return self.model.predict(image).astype(bool)

    @property
    def model_info(self) -> dict:
        if isinstance(self.model, UNetPredictor):
            return {
                "name": "unet", "version": "1.0", "status": "trained",
                "checkpoint": self.model.path.name,
                "checkpoint_epoch": self.model.metadata.get("epoch"),
                "parameter_count": self.model.metadata.get("parameter_count"),
                "validation_metrics": self.model.metadata.get("val_metrics", {}),
            }
        return {"name": getattr(self.model, "name", "mock"), "version": getattr(self.model, "version", "0.1"), "status": getattr(self.model, "status", "mock")}


_service = None


def get_segmentation_service() -> SegmentationService:
    """Reuse the same model instance across analysis requests and health checks."""
    global _service
    if _service is None:
        _service = SegmentationService()
    return _service
