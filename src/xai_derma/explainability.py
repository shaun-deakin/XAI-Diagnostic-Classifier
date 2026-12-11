"""Gradient-based visual explanations for convolutional classifiers."""

import torch
import torch.nn.functional as F
from torch import nn


def colorize_heatmap(heatmap: torch.Tensor) -> torch.Tensor:
    """Map a normalized 2D heatmap to a simple blue-to-red RGB display."""
    if heatmap.ndim != 2:
        raise ValueError("heatmap must have shape [height, width]")
    zero = torch.zeros_like(heatmap)
    return torch.stack((heatmap, zero, 1 - heatmap))


def overlay_heatmap(image: torch.Tensor, heatmap: torch.Tensor) -> torch.Tensor:
    """Blend red heat into an RGB [0, 1] image in proportion to activation."""
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("image must have shape [3, height, width]")
    if image.shape[1:] != heatmap.shape:
        raise ValueError("image and heatmap must have matching spatial dimensions")
    heat = heatmap.unsqueeze(0)
    alpha = 0.55 * heat
    return (image * (1 - alpha) + colorize_heatmap(heatmap) * alpha).clamp(0, 1)


class GradCAM:
    """Create a Grad-CAM map for one image and one target class.

    The target layer should be a convolutional layer. Maps are resized to the
    input image size for display; this interpolation does not add detail.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.activations = None
        self.gradients = None
        self._hook = target_layer.register_forward_hook(self._capture_activations)

    def _capture_activations(self, module, inputs, output) -> None:
        self.activations = output
        output.register_hook(self._capture_gradients)

    def _capture_gradients(self, gradients) -> None:
        self.gradients = gradients

    @torch.enable_grad()
    def generate(
        self,
        image: torch.Tensor,
        target_class: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Return normalized heatmap, logits, and the selected class ID.

        `image` must have shape [1, channels, height, width]. If no target class
        is supplied, the map explains the model's highest-scoring class.
        """
        if image.ndim != 4 or image.shape[0] != 1:
            raise ValueError("GradCAM expects one image with shape [1, C, H, W]")

        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None

        logits = self.model(image)
        predicted_class = int(logits.argmax(dim=1).item())
        class_id = predicted_class if target_class is None else int(target_class)
        if class_id < 0 or class_id >= logits.shape[1]:
            raise ValueError(f"target_class must be between 0 and {logits.shape[1] - 1}")

        logits[0, class_id].backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("The target layer did not produce activations and gradients")

        channel_weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((channel_weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(
            cam,
            size=image.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        cam = cam - cam.amin(dim=(2, 3), keepdim=True)
        cam = cam / cam.amax(dim=(2, 3), keepdim=True).clamp_min(1e-8)

        return cam[0, 0].detach(), logits.detach(), class_id

    def close(self) -> None:
        """Remove the forward hook when explanations are finished."""
        self._hook.remove()
