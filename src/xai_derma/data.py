"""Data loading for the DermaMNIST learning prototype."""

from pathlib import Path

import torch
from medmnist import DermaMNIST
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor


def _target_to_class_id(target) -> int:
    """Convert MedMNIST's one-item label array to a scalar class ID."""
    return int(target[0])


def make_dataloaders(
    data_root: str | Path,
    batch_size: int = 32,
    seed: int = 42,
    size: int = 28,
) -> dict[str, DataLoader]:
    """Create train, validation, and test loaders from the official splits.

    Images become float32 tensors in [0, 1] with shape [channels, height, width].
    Labels become integer class IDs suitable for multiclass cross-entropy loss.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be a positive integer")

    transform = ToTensor()
    datasets = {
        split: DermaMNIST(
            split=split,
            root=str(data_root),
            download=False,
            size=size,
            transform=transform,
            target_transform=_target_to_class_id,
        )
        for split in ("train", "val", "test")
    }

    train_generator = torch.Generator().manual_seed(seed)
    return {
        split: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=0,
            generator=train_generator if split == "train" else None,
        )
        for split, dataset in datasets.items()
    }
