"""Run the one-time test evaluation of the selected DermaMNIST-C candidate.

Run only after candidate selection is complete. Do not use the test results to
choose a different model, epoch, threshold, or preprocessing configuration.
"""

import hashlib
from pathlib import Path

import torch
import torch.nn as nn
from medmnist import INFO

from xai_derma.data import make_dataloaders
from xai_derma.models import SkinLesionCNN
from xai_derma.training import evaluate


CHECKPOINT_NAME = "dermamnist_corrected_cnn_28_weighted_best_macro_f1.pt"
EXPECTED_DATASET_FILE = "data/corrected/dermamnist_corrected_28.npz"
EXPECTED_DATASET_MD5 = "96e2862980877d45d9cacb5c25de6950"


def md5_file(path: Path) -> str:
    """Return the file's MD5 for verifying the published dataset download."""
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    project_dir = Path(__file__).resolve().parents[1]
    checkpoint_path = project_dir / "artifacts" / CHECKPOINT_NAME
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint.get("dataset_name") != "DermaMNIST-C":
        raise ValueError("The locked checkpoint is not a DermaMNIST-C model.")
    if checkpoint.get("dataset_file") != EXPECTED_DATASET_FILE:
        raise ValueError(
            "The checkpoint was trained from an unexpected dataset file."
        )
    if checkpoint.get("checkpoint_kind") != "best_validation_checkpoint":
        raise ValueError("Expected a validation-selected checkpoint.")

    dataset_path = project_dir / EXPECTED_DATASET_FILE
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Corrected dataset not found: {dataset_path}")
    if md5_file(dataset_path) != EXPECTED_DATASET_MD5:
        raise ValueError(
            "The corrected dataset checksum does not match the published file."
        )

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    model = SkinLesionCNN(num_classes=checkpoint["num_classes"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    loaders = make_dataloaders(
        project_dir / "data",
        batch_size=32,
        size=checkpoint["image_size"],
        splits=("test",),
        npz_path=dataset_path,
    )
    metrics = evaluate(
        model,
        loaders["test"],
        nn.CrossEntropyLoss(),
        device,
        checkpoint["num_classes"],
    )
    class_names = INFO["dermamnist"]["label"]

    print("One-time final evaluation on the corrected test split.")
    print("Do not use these results to change or select a model.")
    print(f"Checkpoint: {checkpoint_path.name}")
    print(
        f"Selected epoch: {checkpoint['selected_epoch']} by "
        f"{checkpoint['selection_metric']}="
        f"{checkpoint['selection_value']:.3f}"
    )
    print(f"Dataset: DermaMNIST-C ({EXPECTED_DATASET_FILE})")
    print(f"Evaluation device: {device}")
    print(
        f"Test | loss {metrics['loss']:.4f} | "
        f"accuracy {metrics['accuracy']:.3f} | "
        f"macro recall {metrics['macro_recall']:.3f} | "
        f"macro F1 {metrics['macro_f1']:.3f}"
    )
    print("\nPer-class results:")
    for class_id in range(checkpoint["num_classes"]):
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
