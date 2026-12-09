"""Train/eval image transforms for the square-crop classifier.

All transforms take a PIL crop and return a normalised float tensor (3, H, W).
"""

import math

import torch
from torch import nn
from torchvision.transforms import v2

# The pretrained ResNet weights expect ImageNet-normalised inputs
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class RandomShading(nn.Module):
    """Darken the image along a smooth linear ramp in a random direction.

    Simulates shadows and uneven lighting. The darkest edge is multiplied by a
    random factor in [min_brightness, 1]; the opposite edge stays unchanged.
    Expects a float tensor in [0, 1] of shape (C, H, W).
    """

    def __init__(self, p: float = 0.5, min_brightness: float = 0.4):
        super().__init__()
        self.p = p
        self.min_brightness = min_brightness

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() >= self.p:
            return image
        _, h, w = image.shape
        angle = torch.rand(1).item() * 2 * math.pi
        ys, xs = torch.meshgrid(
            torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij"
        )
        ramp = xs * math.cos(angle) + ys * math.sin(angle)
        ramp = (ramp - ramp.min()) / (ramp.max() - ramp.min())  # 0 ... 1
        darkest = self.min_brightness + (1 - self.min_brightness) * torch.rand(1).item()
        factor = 1 - (1 - darkest) * ramp  # 1 at one edge, `darkest` at the other
        return (image * factor).clamp(0, 1)


def _to_float() -> list[nn.Module]:
    return [v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]


def train_transform() -> v2.Compose:
    return v2.Compose([
        *_to_float(),
        # Small shifts only: the piece's base must stay near the bottom-centre
        v2.RandomAffine(degrees=3, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        v2.RandomHorizontalFlip(),  # a mirrored piece is the same piece
        # Lighting. Hue stays tiny so white / black / wood colours are kept.
        v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
        RandomShading(p=0.5, min_brightness=0.4),
        v2.RandomApply([v2.GaussianBlur(kernel_size=5, sigma=(0.1, 1.2))], p=0.2),
        v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])  # fmt: skip


def eval_transform() -> v2.Compose:
    return v2.Compose([*_to_float(), v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def denormalise(image: torch.Tensor) -> torch.Tensor:
    """Undo Normalize, for displaying a transformed image."""
    mean = torch.tensor(IMAGENET_MEAN)[:, None, None]
    std = torch.tensor(IMAGENET_STD)[:, None, None]
    return (image * std + mean).clamp(0, 1)
