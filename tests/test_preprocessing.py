"""Tests for preprocessing behavior using generated images only."""

import pytest
import torch
from PIL import Image

from xai_derma.preprocessing import prepare_model_input


def test_converts_grayscale_image_to_rgb() -> None:
    generated_image = Image.new("L", (51, 37), color=128)

    rgb_image, _, _ = prepare_model_input(generated_image, image_size=28)

    assert rgb_image.mode == "RGB"
    assert rgb_image.size == (51, 37)
    assert rgb_image.getpixel((0, 0)) == (128, 128, 128)


def test_resizes_non_square_image_to_28_by_28() -> None:
    generated_image = Image.new("RGB", (80, 40), color=(40, 100, 200))

    _, model_image, _ = prepare_model_input(generated_image, image_size=28)

    assert model_image.mode == "RGB"
    assert model_image.size == (28, 28)


def test_returns_channel_first_float_tensor_in_unit_range() -> None:
    generated_image = Image.new("RGB", (31, 17), color=(25, 128, 240))

    _, _, image_tensor = prepare_model_input(generated_image, image_size=28)

    assert image_tensor.shape == (3, 28, 28)
    assert image_tensor.dtype == torch.float32
    assert 0.0 <= float(image_tensor.min())
    assert float(image_tensor.max()) <= 1.0
    torch.testing.assert_close(
        image_tensor[:, 0, 0],
        torch.tensor((25, 128, 240), dtype=torch.float32) / 255.0,
    )


def test_rejects_non_positive_image_size() -> None:
    generated_image = Image.new("RGB", (8, 8), color=(0, 0, 0))

    with pytest.raises(ValueError, match="image_size must be a positive integer"):
        prepare_model_input(generated_image, image_size=0)
