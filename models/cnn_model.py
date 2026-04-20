"""CNN model definition for cat vs dog classification."""

from __future__ import annotations

import torch
from torch import nn


class CatDogCNN(nn.Module):
    """
    A beginner-friendly convolutional neural network for binary image classification.

    The network predicts a single logit:
    - Positive logit  -> model leans toward class 1
    - Negative logit  -> model leans toward class 0

    We intentionally return raw logits instead of probabilities because
    BCEWithLogitsLoss is numerically more stable than applying Sigmoid
    manually and then using BCELoss.
    """

    def __init__(self, num_classes: int = 1, dropout_rate: float = 0.30, debug_shapes: bool = True) -> None:
        super().__init__()

        # Block 1:
        # Input shape starts as [batch_size, 3, 128, 128]
        # 3 channels because RGB images have Red, Green, Blue channels.
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # After Block 1:
        # [batch_size, 32, 64, 64]
        self.block2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # After Block 2:
        # [batch_size, 64, 32, 32]
        self.block3 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # After Block 3:
        # [batch_size, 128, 16, 16]
        # Flatten turns the 3D feature map into a 1D vector per image.
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=128 * 16 * 16, out_features=256),
            nn.ReLU(),
            # Dropout randomly zeroes some activations during training.
            # This can reduce overfitting because the model cannot rely on a single small set of neurons too heavily.
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features=256, out_features=num_classes),
        )

        # This flag lets us print tensor shapes for learning.
        # You can disable it later once you understand the flow.
        self.debug_shapes = debug_shapes

    def _print_shape(self, name: str, tensor: torch.Tensor) -> None:
        """Print intermediate tensor shapes to make the forward pass easier to study."""
        if self.debug_shapes:
            print(f"{name} shape: {tuple(tensor.shape)}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass explanation:
        1. Convolutions learn visual patterns such as edges, textures, and object parts.
        2. ReLU introduces non-linearity so the network can learn complex patterns.
        3. MaxPooling reduces spatial size and keeps the strongest local features.
        4. Fully connected layers combine the learned visual features into a final decision.
        """
        #self._print_shape("Input", x)

        x = self.block1(x)
        #self._print_shape("After block1", x)

        x = self.block2(x)
        #self._print_shape("After block2", x)

        x = self.block3(x)
        #self._print_shape("After block3", x)

        x = self.classifier(x)
        #self._print_shape("Classifier output", x)

        # Output shape is [batch_size, 1].
        # This is one raw score per image for binary classification.
        return x
