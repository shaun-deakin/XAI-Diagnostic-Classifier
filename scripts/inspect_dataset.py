"""Download DermaMNIST and summarize its official splits and labels."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from medmnist import INFO, DermaMNIST


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(28, 64), default=28)
    parser.add_argument(
        "--dataset-file",
        type=Path,
        help="inspect a split-based DermaMNIST NPZ instead of the MedMNIST files",
    )
    args = parser.parse_args()

    info = INFO["dermamnist"]
    data_dir = Path(__file__).resolve().parents[1] / "data"

    print(f"DermaMNIST class mapping ({args.size} x {args.size} images):")
    for class_id, class_name in info["label"].items():
        print(f"  {class_id}: {class_name}")

    if args.dataset_file is not None:
        dataset_path = args.dataset_file
        if not dataset_path.is_absolute():
            dataset_path = Path(__file__).resolve().parents[1] / dataset_path
        print(f"\nReading dataset archive: {dataset_path}")
        with np.load(dataset_path, allow_pickle=False) as archive:
            for split in ("train", "val", "test"):
                images = archive[f"{split}_images"]
                labels = archive[f"{split}_labels"].reshape(-1)
                counts = Counter(int(label) for label in labels)
                print(
                    f"\n{split}: {len(labels)} images; "
                    f"array shape {images.shape}"
                )
                for class_id, class_name in info["label"].items():
                    count = counts[int(class_id)]
                    percentage = 100 * count / len(labels)
                    print(
                        f"  {class_id} {class_name}: "
                        f"{count} ({percentage:.1f}%)"
                    )
        return

    print(f"\nDownloading or reading data under: {data_dir}")
    for split in ("train", "val", "test"):
        dataset = DermaMNIST(
            split=split,
            root=str(data_dir),
            download=True,
            size=args.size,
        )
        labels = dataset.labels.reshape(-1)
        counts = Counter(int(label) for label in labels)

        print(f"\n{split}: {len(dataset)} images; array shape {dataset.imgs.shape}")
        for class_id, class_name in info["label"].items():
            count = counts[int(class_id)]
            percentage = 100 * count / len(dataset)
            print(f"  {class_id} {class_name}: {count} ({percentage:.1f}%)")


if __name__ == "__main__":
    main()
