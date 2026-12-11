"""Report validation metrics for a saved classifier checkpoint."""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from medmnist import INFO

from xai_derma.data import make_dataloaders
from xai_derma.models import SkinLesionCNN
from xai_derma.training import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="dermamnist_cnn_28.pt",
        help="checkpoint filename under artifacts/",
    )
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parents[1]
    checkpoint_path = project_dir / "artifacts" / args.checkpoint
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    num_classes = checkpoint["num_classes"]
    model = SkinLesionCNN(num_classes=num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    print(f"Checkpoint: {checkpoint_path.name}")
    dataset_file = checkpoint.get("dataset_file")
    if dataset_file is not None:
        print(f"Validation dataset: {checkpoint['dataset_name']} ({dataset_file})")
    if "selection_metric" in checkpoint:
        print(
            f"Selected epoch: {checkpoint['selected_epoch']} by "
            f"{checkpoint['selection_metric']}="
            f"{checkpoint['selection_value']:.3f}"
        )

    loaders = make_dataloaders(
        project_dir / "data",
        batch_size=32,
        size=checkpoint["image_size"],
        splits=("val",),
        npz_path=(project_dir / dataset_file if dataset_file is not None else None),
    )
    metrics = evaluate(
        model,
        loaders["val"],
        nn.CrossEntropyLoss(),
        device,
        num_classes,
    )
    class_names = INFO["dermamnist"]["label"]

    print(f"Checkpoint device for evaluation: {device}")
    print(
        f"Validation | loss {metrics['loss']:.4f} | "
        f"accuracy {metrics['accuracy']:.3f} | "
        f"macro recall {metrics['macro_recall']:.3f} | "
        f"macro F1 {metrics['macro_f1']:.3f}"
    )
    print("\nPer-class results:")
    for class_id in range(num_classes):
        print(
            f"  {class_id} {class_names[str(class_id)]}: "
            f"recall {metrics['per_class_recall'][class_id]:.3f}, "
            f"precision {metrics['per_class_precision'][class_id]:.3f}, "
            f"support {metrics['class_support'][class_id]}"
        )

    print("\nConfusion matrix (rows=true, columns=predicted; IDs 0-6):")
    for row in metrics["confusion_matrix"]:
        print("  " + " ".join(f"{count:4d}" for count in row))


if __name__ == "__main__":
    main()
