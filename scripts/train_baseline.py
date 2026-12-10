"""Train the unweighted seven-class CNN baseline."""

from pathlib import Path

import torch
import torch.nn as nn
from medmnist import INFO

from xai_derma.data import make_dataloaders
from xai_derma.models import SkinLesionCNN
from xai_derma.training import evaluate, train_one_epoch


def main() -> None:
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
    print("Baseline loss: unweighted cross-entropy")

    project_dir = Path(__file__).resolve().parents[1]
    loaders = make_dataloaders(project_dir / "data", batch_size, seed)
    model = SkinLesionCNN(num_classes=num_classes).to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    final_validation_metrics = {}
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model, loaders["train"], loss_function, optimizer, device
        )
        final_validation_metrics = evaluate(
            model,
            loaders["val"],
            loss_function,
            device,
            num_classes,
        )
        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train loss {train_loss:.4f} | "
            f"val loss {final_validation_metrics['loss']:.4f} | "
            f"val accuracy {final_validation_metrics['accuracy']:.3f} | "
            f"val macro recall {final_validation_metrics['macro_recall']:.3f}"
        )

    checkpoint_path = project_dir / "artifacts" / "dermamnist_cnn_28.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": {
            name: tensor.detach().cpu()
            for name, tensor in model.state_dict().items()
        },
        "model_name": "SkinLesionCNN",
        "num_classes": num_classes,
        "image_size": 28,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "loss": "unweighted cross-entropy",
        "final_validation_metrics": final_validation_metrics,
    }
    torch.save(checkpoint, checkpoint_path)
    print(f"\nSaved model checkpoint to: {checkpoint_path}")
    print("The test split was not used during training or model selection.")


if __name__ == "__main__":
    main()
