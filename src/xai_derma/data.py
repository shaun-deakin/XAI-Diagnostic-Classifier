"""Data loading for the DermaMNIST learning prototype."""

from pathlib import Path

import numpy as np
import torch
from medmnist import INFO, DermaMNIST
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import ToTensor


def _target_to_class_id(target) -> int:
    """Convert MedMNIST's one-item label array to a scalar class ID."""
    return int(target[0])


class NpzImageDataset(Dataset):
    """In-memory RGB image dataset read from a split-based NPZ archive."""

    def __init__(self, images: np.ndarray, labels: np.ndarray) -> None:
        if images.ndim != 4 or images.shape[-1] != 3:
            raise ValueError(
                "Expected RGB images with shape [N, height, width, 3]."
            )
        if images.shape[0] != labels.reshape(-1).shape[0]:
            raise ValueError("Image and label counts do not match.")
        if images.dtype != np.uint8:
            raise ValueError(f"Expected uint8 pixels, got {images.dtype}.")

        self.images = torch.from_numpy(images.copy()).permute(0, 3, 1, 2)
        self.images = self.images.to(torch.float32).div_(255.0)
        self.labels = torch.from_numpy(labels.reshape(-1).astype(np.int64))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[index], self.labels[index]


def _load_npz_splits(
    npz_path: str | Path,
    image_size: int,
    num_classes: int,
    splits: tuple[str, ...],
) -> dict[str, Dataset]:
    """Load and validate the standard train/val/test arrays in a DermaMNIST NPZ."""
    archive_path = Path(npz_path)
    required_keys = {
        f"{split}_{suffix}"
        for split in splits
        for suffix in ("images", "labels")
    }
    with np.load(archive_path, allow_pickle=False) as archive:
        missing_keys = required_keys.difference(archive.files)
        if missing_keys:
            raise ValueError(
                f"Dataset archive is missing keys: {sorted(missing_keys)}"
            )

        datasets = {}
        for split in splits:
            images = archive[f"{split}_images"]
            labels = archive[f"{split}_labels"]
            if images.shape[1:3] != (image_size, image_size):
                raise ValueError(
                    f"{split} images have shape {images.shape[1:3]}, "
                    f"but --size is {image_size}."
                )
            flattened_labels = labels.reshape(-1)
            if flattened_labels.size and (
                flattened_labels.min() < 0
                or flattened_labels.max() >= num_classes
            ):
                raise ValueError(
                    f"{split} labels must be integers from 0 to "
                    f"{num_classes - 1}."
                )
            datasets[split] = NpzImageDataset(images, labels)
    return datasets


def make_dataloaders(
    data_root: str | Path,
    batch_size: int = 32,
    seed: int = 42,
    size: int = 28,
    npz_path: str | Path | None = None,
    splits: tuple[str, ...] = ("train", "val", "test"),
) -> dict[str, DataLoader]:
    """Create train, validation, and test loaders from MedMNIST or an NPZ.

    Images become float32 tensors in [0, 1] with shape [channels, height, width].
    Labels become integer class IDs suitable for multiclass cross-entropy loss.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    valid_splits = {"train", "val", "test"}
    if not splits or set(splits).difference(valid_splits):
        raise ValueError(
            "splits must contain one or more of 'train', 'val', and 'test'."
        )

    if npz_path is None:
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
            for split in splits
        }
    else:
        num_classes = len(INFO["dermamnist"]["label"])
        datasets = _load_npz_splits(npz_path, size, num_classes, splits)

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
