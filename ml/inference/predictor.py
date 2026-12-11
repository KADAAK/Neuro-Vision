"""Reusable U-Net inference interface for CLI and FastAPI."""
from __future__ import annotations
from pathlib import Path
import cv2, numpy as np
from ml.models.unet import BaseSegmentationModel
from processing.segmentation import mock_segment
class MockSegmentationModel(BaseSegmentationModel):
    """Existing non-clinical fallback used until an explicit checkpoint is configured."""
    name = "mock"; version = "0.1"; status = "mock"
    def predict(self, image: np.ndarray) -> np.ndarray: return mock_segment(image)

class UNetPredictor(BaseSegmentationModel):
    def __init__(self, checkpoint_path: str|Path, device: str|None=None):
        import torch  # lazy import — avoids OOM crash on Render free tier at module load
        from ml.config import TrainingConfig
        from ml.models.unet import UNet
        self.path=Path(checkpoint_path); self.device=torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if not self.path.is_file(): raise FileNotFoundError(f"U-Net checkpoint not found: {self.path}")
        checkpoint=torch.load(self.path,map_location=self.device,weights_only=False)
        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise ValueError(f"Invalid U-Net checkpoint format: {self.path} must contain model_state_dict.")
        state=checkpoint["model_state_dict"]
        if not isinstance(state, dict) or not state:
            raise ValueError(f"U-Net checkpoint contains no model parameters: {self.path}")
        nonfinite=[name for name,value in state.items() if torch.is_tensor(value) and not torch.isfinite(value).all()]
        if nonfinite:
            raise ValueError(f"U-Net checkpoint contains non-finite tensors: {', '.join(nonfinite[:5])}")
        saved=checkpoint.get("config",{}); self.config=TrainingConfig()
        for name in ("image_size","in_channels","out_channels","base_channels","threshold"):
            if name in saved: setattr(self.config,name,tuple(saved[name]) if name=="image_size" else saved[name])
        self.model=UNet(self.config.in_channels,self.config.out_channels,self.config.base_channels).to(self.device)
        # Strict loading verifies that this checkpoint was produced by a compatible
        # U-Net architecture; shape/key errors intentionally propagate to the API.
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self.metadata={"epoch":checkpoint.get("epoch"),"val_metrics":checkpoint.get("val_metrics",{}),"parameter_tensors":len(state),"parameter_count":sum(value.numel() for value in state.values() if torch.is_tensor(value))}
    def _input_tensor(self,image:np.ndarray):
        import torch
        source=np.asarray(image); source=source.mean(axis=-1) if source.ndim==3 else source
        resized=cv2.resize(source.astype(np.float32),(self.config.image_size[1],self.config.image_size[0]),interpolation=cv2.INTER_LINEAR)
        normalized=(resized-resized.mean())/max(float(resized.std()),1e-6)
        return torch.from_numpy(normalized[None,None]).float().to(self.device), source.shape

    def predict(self,image:np.ndarray)->np.ndarray:
        import torch
        tensor, original_shape=self._input_tensor(image)
        with torch.no_grad(): mask=(torch.sigmoid(self.model(tensor))[0,0].cpu().numpy()>=self.config.threshold).astype(np.uint8)
        return cv2.resize(mask,(original_shape[1],original_shape[0]),interpolation=cv2.INTER_NEAREST).astype(bool)

    def explain(self,image:np.ndarray,output_dir:Path,study_id:str)->dict:
        """Create Grad-CAM and input-gradient maps from the actual segmentation logits."""
        import torch
        from backend.utils.image_utils import normalize_uint8
        from PIL import Image
        output_dir.mkdir(parents=True, exist_ok=True)
        tensor, original_shape=self._input_tensor(image)
        tensor.requires_grad_(True)
        activation={}; gradient={}
        # Last decoder block retains spatial detail and feeds the segmentation head.
        layer=self.model.decoders[-1]
        def capture_activation(_module, _inputs, output):
            activation["value"] = output
            if output.requires_grad:
                output.register_hook(lambda grad: gradient.__setitem__("value", grad))
        forward_hook=layer.register_forward_hook(capture_activation)
        try:
            was_training=self.model.training
            self.model.eval()
            with torch.enable_grad():
                self.model.zero_grad(set_to_none=True)
                logits=self.model(tensor)
                if not isinstance(logits, torch.Tensor) or logits.ndim != 4 or logits.shape[1] < 1:
                    raise RuntimeError("U-Net returned an unsupported segmentation output; expected [N,C,H,W] logits.")
                # Explain the predicted foreground class. Use threshold-positive pixels;
                # if none cross threshold, use the model's top predicted logits rather
                # than returning fabricated or empty attribution.
                foreground=logits[0,0]
                predicted=torch.sigmoid(foreground.detach()) >= self.config.threshold
                scores=foreground[predicted] if bool(predicted.any()) else foreground.flatten().topk(max(1, foreground.numel()//100)).values
                target=scores.mean()
                grad_input, grad_activation=torch.autograd.grad(
                    target, (tensor, activation["value"]), allow_unused=False,
                    retain_graph=False, create_graph=False,
                )
                feature=activation["value"]
                weights=grad_activation.mean(dim=(2,3),keepdim=True)
                cam=torch.relu((weights*feature).sum(dim=1,keepdim=True))
                cam=torch.nn.functional.interpolate(cam,size=tensor.shape[-2:],mode="bilinear",align_corners=False)[0,0]
                # Absolute input-gradient magnitude aggregated over input channels.
                input_attr=grad_input.abs().sum(dim=1)[0]
                # Also retain absolute gradient-times-input attribution for audit/use.
                grad_x_input=(grad_input*tensor).abs().sum(dim=1)[0]
            self.model.train(was_training)
            def normalize_attribution(value, label):
                arr=value.detach().float().cpu().numpy()
                arr=np.nan_to_num(arr,nan=0.0,posinf=0.0,neginf=0.0)
                peak=float(arr.max())
                if not np.isfinite(peak) or peak <= np.finfo(np.float32).eps:
                    raise RuntimeError(f"{label} attribution is zero or non-finite for this input and model output.")
                return np.clip(arr/peak,0,1)
            base=normalize_uint8(image)
            if base.ndim != 2:
                base=base.mean(axis=-1).astype(np.uint8)
            paths={}; statuses={}
            for key,raw_attr in (("gradcam",cam),("heatmap",input_attr),("gradient_x_input",grad_x_input)):
                try:
                    attr=normalize_attribution(raw_attr,key.replace("_"," ").title())
                except RuntimeError as exc:
                    statuses[key]={"status":"error","reason":str(exc)}
                    continue
                attr=cv2.resize(attr,(original_shape[1],original_shape[0]),interpolation=cv2.INTER_LINEAR)
                heat=cv2.applyColorMap(np.uint8(np.clip(attr,0,1)*255),cv2.COLORMAP_TURBO)
                rgb_base=np.repeat(base[:,:,None],3,axis=2)
                overlay=cv2.addWeighted(rgb_base,.58,cv2.cvtColor(heat,cv2.COLOR_BGR2RGB),.42,0)
                heatmap_path=output_dir/f"{study_id}_{key}_heatmap.png"
                overlay_path=output_dir/f"{study_id}_{key}_overlay.png"
                Image.fromarray(cv2.cvtColor(heat,cv2.COLOR_BGR2RGB)).save(heatmap_path)
                Image.fromarray(overlay).save(overlay_path)
                paths[f"{key}_heatmap"]=heatmap_path; paths[f"{key}_overlay"]=overlay_path
                statuses[key]={"status":"success","reason":None}
            # Backward-compatible image keys point to the overlay shown in the UI.
            if "gradcam_overlay" in paths: paths["gradcam"]=paths["gradcam_overlay"]
            if "heatmap_overlay" in paths: paths["heatmap"]=paths["heatmap_overlay"]
            return {**paths,"methods":statuses,"status":"Attributions use gradients of the loaded U-Net segmentation logits. They are explanation aids, not tumor segmentations or clinically validated findings."}
        finally:
            forward_hook.remove()
            if 'was_training' in locals(): self.model.train(was_training)

def predict(image:np.ndarray,checkpoint_path:str|Path)->np.ndarray: return UNetPredictor(checkpoint_path).predict(image)
