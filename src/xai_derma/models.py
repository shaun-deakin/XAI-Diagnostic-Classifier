"""Neural-network models for the DermaMNIST experiments."""

import torch.nn as nn


class SkinLesionCNN(nn.Module):
    """A small CNN baseline for RGB images and seven classes.

    Adaptive pooling allows the same architecture to accept both 28 x 28 and
    64 x 64 inputs while keeping a fixed-size classifier head.
    """

    def __init__(self, num_classes: int = 7) -> None:
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(in_features=128, out_features=num_classes)

    def forward(self, images):
        """Return one raw score (logit) per class and image."""
        features = self.features(images)
        pooled = self.pool(features)
        flattened = pooled.flatten(start_dim=1)
        return self.classifier(flattened)
