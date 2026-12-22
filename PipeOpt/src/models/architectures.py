"""
PipeOpt model architectures for multi-model GPU benchmarking.

Preserves the exact original MLP baseline (512 -> 1024 -> 1024 -> 10)
and adds:
  - SimpleCNN        (3x32x32 image classification, CIFAR-10 compatible)
  - SmallResNet      (lightweight residual CNN for 3x32x32 images)
  - SmallTransformer (compact Transformer encoder for 3x32x32 patch sequences)
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn


class MLPBaseline(nn.Module):
    """Exact original PipeOpt MLP baseline: 512 -> 1024 -> 1024 -> 10."""

    def __init__(self, input_size: int = 512, hidden_size: int = 1024, num_classes: int = 10):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class SimpleCNN(nn.Module):
    """Compact 3-block CNN for 3x32x32 CIFAR-10-shaped images."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=False),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=False),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.relu(out)


class SmallResNet(nn.Module):
    """Lightweight ResNet-style network sized for 6 GB laptop GPUs."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=False),
        )
        self.layer1 = nn.Sequential(ResidualBlock(32, 32), ResidualBlock(32, 32))
        self.layer2 = nn.Sequential(ResidualBlock(32, 64, stride=2), ResidualBlock(64, 64))
        self.layer3 = nn.Sequential(ResidualBlock(64, 128, stride=2), ResidualBlock(128, 128))
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


class SmallTransformer(nn.Module):
    """
    Compact Vision-Transformer-style encoder for 3x32x32 images (patch_size=8 -> 16 tokens).
    Sized cleanly for single-GPU benchmarking on 6 GB VRAM.
    """

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 8,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 3,
        num_classes: int = 10,
    ):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        num_patches = (image_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)  # (B, N, D)
        tokens = tokens + self.pos_embed
        out = self.encoder(tokens)
        pooled = self.norm(out.mean(dim=1))
        return self.head(pooled)


def get_model_registry() -> Dict[str, Tuple]:
    """Return {name: (constructor, input_shape, dataset_label)}."""
    return {
        "MLP": (MLPBaseline, (512,), "synthetic_mlp_512"),
        "CNN": (SimpleCNN, (3, 32, 32), "cifar10_shaped_synthetic_3x32x32"),
        "SmallResNet": (SmallResNet, (3, 32, 32), "cifar10_shaped_synthetic_3x32x32"),
        "SmallTransformer": (SmallTransformer, (3, 32, 32), "cifar10_shaped_synthetic_3x32x32"),
    }


def make_two_stage_mlp_stages(input_size: int = 512, hidden_size: int = 1024, num_classes: int = 10):
    """Return (stage0, stage1) partitioning the baseline MLP for 2-stage pipelining."""
    stage0 = nn.Sequential(
        nn.Linear(input_size, hidden_size),
        nn.ReLU(),
    )
    stage1 = nn.Sequential(
        nn.Linear(hidden_size, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, num_classes),
    )
    return stage0, stage1
