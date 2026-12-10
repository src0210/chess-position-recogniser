"""ResNet18 square classifier and the class-balancing sampler."""

from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import WeightedRandomSampler
from torchvision.models import ResNet18_Weights, resnet18

from src.data.labels import CLASSES


def build_model(pretrained: bool = True) -> nn.Module:
    """ResNet18 with its final layer swapped for a 13-class one.

    Any input size works (the global average pool removes the spatial size),
    so our 96x160 crops go in unchanged.
    """
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    return model


def load_classifier(
    checkpoint_path: Path, device: torch.device
) -> tuple[nn.Module, dict]:
    """Load a trained best.pt. Returns (model in eval mode on device, checkpoint info)."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    # Everything except the weights: epoch, config, val metrics
    info = {k: v for k, v in checkpoint.items() if k != "model"}
    return model, info


def class_balance_weights(labels: list[int], power: float = 1.0) -> torch.Tensor:
    """Per-sample weight = count(its class) ** -power.

    power=1 makes every class equally likely; power=0.5 is a softer
    square-root balance; power=0 means no rebalancing.
    """
    counts = Counter(labels)
    return torch.tensor(
        [counts[label] ** -power for label in labels], dtype=torch.double
    )


def make_balanced_sampler(
    labels: list[int], power: float = 1.0, seed: int = 0
) -> WeightedRandomSampler:
    """Draws len(labels) samples per epoch, with replacement, by class_balance_weights."""
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(
        class_balance_weights(labels, power),
        num_samples=len(labels),
        replacement=True,
        generator=generator,
    )
