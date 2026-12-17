"""Checkpoint loading helpers shared by the app and automated checks."""

from pathlib import Path

import torch

from xai_derma.models import SkinLesionCNN


def load_model_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | None = None,
) -> tuple[SkinLesionCNN, dict, torch.device]:
    """Load a project checkpoint and return its model, metadata, and device.

    The checkpoint is loaded with ``weights_only=True`` and mapped to CPU first,
    then the model is moved to the requested device (MPS when available by
    default, otherwise CPU).
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    model = SkinLesionCNN(num_classes=checkpoint["num_classes"])
    model.load_state_dict(checkpoint["model_state_dict"])

    if device is None:
        device = torch.device(
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
    model = model.to(device).eval()
    return model, checkpoint, device
