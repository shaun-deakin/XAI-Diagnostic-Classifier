"""Image preprocessing shared by the demo and automated checks."""

import torch
from PIL import Image
from torchvision.transforms import InterpolationMode, Resize, ToTensor


def prepare_model_input(
    image: Image.Image,
    image_size: int,
) -> tuple[Image.Image, Image.Image, torch.Tensor]:
    """Convert an image to RGB, resize it square, and create its input tensor.

    Returns the RGB image for display, the resized model image, and a
    channel-first float tensor in the [0, 1] range.
    """
    if image_size < 1:
        raise ValueError("image_size must be a positive integer")

    rgb_image = image.convert("RGB")
    model_image = Resize(
        (image_size, image_size),
        interpolation=InterpolationMode.BILINEAR,
    )(rgb_image)
    image_tensor = ToTensor()(model_image)
    return rgb_image, model_image, image_tensor
