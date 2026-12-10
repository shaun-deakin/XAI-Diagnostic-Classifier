"""Print the tensor shapes, value range, and labels in one training batch."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from medmnist import INFO

from xai_derma.data import make_dataloaders


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(28, 64), default=28)
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parents[1]
    loaders = make_dataloaders(
        project_dir / "data", batch_size=32, size=args.size
    )
    images, labels = next(iter(loaders["train"]))
    label_counts = Counter(labels.tolist())
    class_names = INFO["dermamnist"]["label"]

    print(f"Images: shape={tuple(images.shape)}, dtype={images.dtype}")
    print(f"Pixel range: {images.min().item():.3f} to {images.max().item():.3f}")
    print(f"Labels: shape={tuple(labels.shape)}, dtype={labels.dtype}")
    print("Classes represented in this batch:")
    for class_id, count in sorted(label_counts.items()):
        print(f"  {class_id} ({class_names[str(class_id)]}): {count}")
    print(f"Batch tensors are currently on: {images.device}")
    print("They stay on the CPU here; the training loop will move batches to MPS.")


if __name__ == "__main__":
    main()
