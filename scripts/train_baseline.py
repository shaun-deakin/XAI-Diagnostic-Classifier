"""Train the seven-class CNN with unweighted or inverse-frequency loss."""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from medmnist import INFO

from xai_derma.data import make_dataloaders
from xai_derma.models import SkinLesionCNN
from xai_derma.training import evaluate, train_one_epoch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weighted",
        action="store_true",
        help="train with inverse-frequency class weights from the training split",
    )
    parser.add_argument(
        "--size",
        type=int,
        choices=(28, 64),
        default=28,
        help="square image size in pixels",
    )
    parser.add_argument(
        "--dataset-file",
        type=Path,
        help="optional split-based DermaMNIST NPZ; paths are relative to the project root",
    )
    args = parser.parse_args()

    seed = 42
    epochs = 10
    batch_size = 32
    learning_rate = 1e-3
    num_classes = len(INFO["dermamnist"]["label"])

    torch.manual_seed(seed)
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print(f"Training device: {device}")
    loss_description = (
        "inverse-frequency weighted cross-entropy"
        if args.weighted
        else "unweighted cross-entropy"
    )
    print(f"Training loss: {loss_description}")

    project_dir = Path(__file__).resolve().parents[1]
    loaders = make_dataloaders(
        project_dir / "data",
        batch_size=batch_size,
        seed=seed,
        size=args.size,
        splits=("train", "val"),
        npz_path=(
            project_dir / args.dataset_file
            if args.dataset_file is not None
            else None
        ),
    )
    dataset_file = (
        (project_dir / args.dataset_file).resolve()
        if args.dataset_file is not None
        else None
    )
    if dataset_file is not None:
        dataset_file = dataset_file.relative_to(project_dir.resolve())
        dataset_name = "DermaMNIST-C"
        print(f"Training dataset: {dataset_name} ({dataset_file})")
        checkpoint_prefix = "dermamnist_corrected"
    else:
        dataset_name = "DermaMNIST"
        print(f"Training dataset: {dataset_name} (MedMNIST official split)")
        checkpoint_prefix = "dermamnist"
    model = SkinLesionCNN(num_classes=num_classes).to(device)
    class_weights = None
    if args.weighted:
        train_labels = torch.as_tensor(
            loaders["train"].dataset.labels.reshape(-1), dtype=torch.int64
        )
        class_counts = torch.bincount(train_labels, minlength=num_classes).float()
        class_weights = class_counts.sum() / (num_classes * class_counts)
        print("Class weights from training split only:")
        for class_id, weight in enumerate(class_weights.tolist()):
            print(f"  class {class_id}: {weight:.3f}")

    training_loss = nn.CrossEntropyLoss(
        weight=class_weights.to(device) if class_weights is not None else None
    )
    validation_loss = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    final_validation_metrics = {}
    best_validation_macro_f1 = -1.0
    best_epoch = 0
    best_state_dict = None
    best_validation_metrics = None
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model, loaders["train"], training_loss, optimizer, device
        )
        final_validation_metrics = evaluate(
            model,
            loaders["val"],
            validation_loss,
            device,
            num_classes,
        )
        if final_validation_metrics["macro_f1"] > best_validation_macro_f1:
            best_validation_macro_f1 = final_validation_metrics["macro_f1"]
            best_epoch = epoch
            best_state_dict = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            best_validation_metrics = final_validation_metrics.copy()
        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train loss {train_loss:.4f} | "
            f"val loss {final_validation_metrics['loss']:.4f} | "
            f"val accuracy {final_validation_metrics['accuracy']:.3f} | "
            f"val macro recall {final_validation_metrics['macro_recall']:.3f} | "
            f"val macro F1 {final_validation_metrics['macro_f1']:.3f}"
        )

    checkpoint_name = (
        f"{checkpoint_prefix}_cnn_{args.size}_weighted.pt"
        if args.weighted
        else f"{checkpoint_prefix}_cnn_{args.size}.pt"
    )
    checkpoint_path = project_dir / "artifacts" / checkpoint_name
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_metadata = {
        "model_name": "SkinLesionCNN",
        "dataset_name": dataset_name,
        "dataset_file": (
            dataset_file.as_posix() if dataset_file is not None else None
        ),
        "num_classes": num_classes,
        "image_size": args.size,
        "training_device": str(device),
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "loss": (
            "inverse-frequency weighted cross-entropy"
            if args.weighted
            else "unweighted cross-entropy"
        ),
        "class_weights": (
            class_weights.tolist() if class_weights is not None else None
        ),
    }
    final_checkpoint = {
        **checkpoint_metadata,
        "model_state_dict": {
            name: tensor.detach().cpu()
            for name, tensor in model.state_dict().items()
        },
        "checkpoint_kind": "final_epoch",
        "selected_epoch": epochs,
        "final_validation_metrics": final_validation_metrics,
    }
    torch.save(final_checkpoint, checkpoint_path)
    print(f"\nSaved model checkpoint to: {checkpoint_path}")

    best_checkpoint_path = checkpoint_path.with_name(
        f"{checkpoint_path.stem}_best_macro_f1.pt"
    )
    best_checkpoint = {
        **checkpoint_metadata,
        "model_state_dict": best_state_dict,
        "checkpoint_kind": "best_validation_checkpoint",
        "selected_epoch": best_epoch,
        "selection_metric": "validation_macro_f1",
        "selection_value": best_validation_macro_f1,
        "selected_validation_metrics": best_validation_metrics,
    }
    torch.save(best_checkpoint, best_checkpoint_path)
    print(
        f"Saved best validation macro-F1 checkpoint (epoch {best_epoch}) to: "
        f"{best_checkpoint_path}"
    )
    print("The test split was not loaded or used for training or model selection.")


if __name__ == "__main__":
    main()
