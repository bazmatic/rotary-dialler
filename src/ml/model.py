import torch
import torch.nn as nn


class RotaryDialCNN(nn.Module):
    """Small CNN for classifying rotary dial mel spectrograms.

    Architecture: 3 convolutional blocks + global average pooling + classifier.
    Each block: Conv2d -> BatchNorm -> ReLU -> MaxPool2d.

    Designed to be <1MB (~250K params) for Raspberry Pi deployment.
    """

    def __init__(self, n_mels: int = 128, num_classes: int = 10):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1: 1 -> 16 channels
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 2: 16 -> 32 channels
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 3: 32 -> 64 channels
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Tensor of shape (batch, 1, n_mels, time_frames).

        Returns:
            Logits of shape (batch, num_classes).
        """
        x = self.features(x)
        x = self.classifier(x)
        return x
