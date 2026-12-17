"""Checkpoint loader checks using temporary synthetic state dictionaries."""

import pytest
import torch

from xai_derma.checkpoints import load_model_checkpoint
from xai_derma.models import SkinLesionCNN


def test_missing_checkpoint_raises_clear_file_error(tmp_path) -> None:
    checkpoint_path = tmp_path / "missing.pt"

    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        load_model_checkpoint(checkpoint_path, device=torch.device("cpu"))


def test_incompatible_checkpoint_state_dict_is_rejected(tmp_path) -> None:
    checkpoint_path = tmp_path / "incompatible.pt"
    torch.save(
        {"num_classes": 7, "model_state_dict": {"unexpected": torch.tensor(1)}},
        checkpoint_path,
    )

    with pytest.raises(RuntimeError, match=r"Missing key\(s\)|Unexpected key\(s\)"):
        load_model_checkpoint(checkpoint_path, device=torch.device("cpu"))


def test_valid_checkpoint_loads_on_requested_device(tmp_path) -> None:
    checkpoint_path = tmp_path / "synthetic.pt"
    expected_model = SkinLesionCNN(num_classes=7)
    expected_state = expected_model.state_dict()
    torch.save(
        {
            "num_classes": 7,
            "image_size": 28,
            "model_state_dict": expected_state,
        },
        checkpoint_path,
    )

    model, checkpoint, device = load_model_checkpoint(
        checkpoint_path,
        device=torch.device("cpu"),
    )

    assert model.training is False
    assert checkpoint["image_size"] == 28
    assert device == torch.device("cpu")
    for key, tensor in expected_state.items():
        torch.testing.assert_close(model.state_dict()[key], tensor)
