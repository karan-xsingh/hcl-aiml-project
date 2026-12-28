"""Grad-CAM: shows which image regions drove the model's decision."""
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image


class GradCAM:
    def __init__(self, model, target_layer=None):
        self.model = model
        # Last conv block of EfficientNet by default
        layer = target_layer if target_layer is not None else model.features[-1]
        self.activations = None
        self.gradients = None
        self.handle = layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inputs, output):
        self.activations = output
        if output.requires_grad:
            output.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self.gradients = grad

    def __call__(self, x, class_idx=None):
        """x: (1, 3, H, W) tensor. Returns (heatmap HxW in [0,1], class probs)."""
        self.model.eval()
        self.model.zero_grad()
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            logits = self.model(x)
            if class_idx is None:
                class_idx = int(logits.argmax(1).item())
            logits[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        probs = logits.softmax(1)[0]
        return cam.detach().cpu().numpy(), probs.detach().cpu().numpy()

    def remove(self):
        self.handle.remove()


def overlay_heatmap(image, cam, alpha=0.45):
    """Blend a Grad-CAM heatmap over a PIL image."""
    h, w = cam.shape
    base = np.array(image.convert("RGB").resize((w, h)), dtype=np.float32)
    heat = colormaps["jet"](cam)[..., :3] * 255.0
    blended = (1 - alpha) * base + alpha * heat
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))
