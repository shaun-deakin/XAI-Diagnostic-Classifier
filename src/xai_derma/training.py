"""Training and validation steps for the baseline classifier."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import TypedDict


class EvaluationMetrics(TypedDict):
    loss: float
    accuracy: float
    macro_recall: float
    macro_precision: float
    macro_f1: float
    per_class_recall: list[float]
    per_class_precision: list[float]
    class_support: list[int]
    confusion_matrix: list[list[int]]


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_function: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Train for one pass over the training split and return mean loss."""
    model.train()
    total_loss = 0.0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = loss_function(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
    num_classes: int,
) -> EvaluationMetrics:
    """Evaluate on a non-training split and return loss and class-aware metrics."""
    model.eval()
    total_loss = 0.0
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    for images, labels in loader:
        images = images.to(device)
        labels_on_device = labels.to(device)
        logits = model(images)
        loss = loss_function(logits, labels_on_device)
        predictions = logits.argmax(dim=1)

        total_loss += loss.item() * images.size(0)
        flat_indices = (
            labels * num_classes + predictions.detach().cpu()
        )
        confusion += torch.bincount(
            flat_indices, minlength=num_classes * num_classes
        ).reshape(num_classes, num_classes)

    class_support = confusion.sum(dim=1)
    class_recall = confusion.diag().float() / class_support.clamp_min(1)
    predicted_support = confusion.sum(dim=0)
    class_precision = confusion.diag().float() / predicted_support.clamp_min(1)
    class_f1 = (
        2 * class_precision * class_recall
        / (class_precision + class_recall).clamp_min(1e-12)
    )
    accuracy = confusion.diag().sum().item() / confusion.sum().item()

    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy,
        "macro_recall": class_recall.mean().item(),
        "macro_precision": class_precision.mean().item(),
        "macro_f1": class_f1.mean().item(),
        "per_class_recall": class_recall.tolist(),
        "per_class_precision": class_precision.tolist(),
        "class_support": class_support.tolist(),
        "confusion_matrix": confusion.tolist(),
    }
