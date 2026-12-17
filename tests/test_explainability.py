"""Grad-CAM output checks using generated tensors, without patient images."""

import torch

from xai_derma.explainability import GradCAM, overlay_heatmap
from xai_derma.models import SkinLesionCNN


def test_gradcam_returns_finite_input_sized_map_and_logits() -> None:
    torch.manual_seed(7)
    model = SkinLesionCNN(num_classes=7)
    explainer = GradCAM(model, model.features[6])
    generated_image = torch.rand((1, 3, 28, 28), dtype=torch.float32)

    try:
        heatmap, logits, class_id = explainer.generate(
            generated_image,
            target_class=4,
        )
    finally:
        explainer.close()

    assert heatmap.shape == (28, 28)
    assert torch.isfinite(heatmap).all()
    assert 0.0 <= float(heatmap.min())
    assert float(heatmap.max()) <= 1.0
    assert logits.shape == (1, 7)
    assert torch.isfinite(logits).all()
    assert class_id == 4


def test_gradcam_overlay_is_rgb_sized_and_bounded() -> None:
    torch.manual_seed(9)
    model = SkinLesionCNN(num_classes=7)
    explainer = GradCAM(model, model.features[6])
    generated_image = torch.rand((1, 3, 28, 28), dtype=torch.float32)

    try:
        heatmap, _, _ = explainer.generate(generated_image)
    finally:
        explainer.close()

    overlay = overlay_heatmap(generated_image[0], heatmap)

    assert overlay.shape == (3, 28, 28)
    assert torch.isfinite(overlay).all()
    assert 0.0 <= float(overlay.min())
    assert float(overlay.max()) <= 1.0
