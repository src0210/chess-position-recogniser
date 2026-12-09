"""PyTorch Dataset over the cached square crops (see scripts/make_square_crops.py)."""

import csv
from collections.abc import Callable
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.v2 import functional as F

DEFAULT_ROOT = Path("data/processed/chessred2k_squares")


def to_tensor(image: Image.Image) -> torch.Tensor:
    """PIL image -> float tensor (3, H, W) in [0, 1]."""
    return F.to_dtype(F.to_image(image), torch.float32, scale=True)


class SquareCropDataset(Dataset):
    """One item per square crop: (image, label, image_id, square name).

    image_id and square are returned so predictions can be regrouped into boards
    for whole-board accuracy.
    """

    def __init__(
        self,
        split: str,
        root: Path = DEFAULT_ROOT,
        transform: Callable[[Image.Image], torch.Tensor] = to_tensor,
    ):
        self.root = Path(root)
        self.transform = transform
        with open(self.root / "manifest.csv", newline="") as f:
            self.rows = [row for row in csv.DictReader(f) if row["split"] == split]
        if not self.rows:
            raise ValueError(f"No crops for split {split!r} in {self.root}")
        # Labels as a plain list: handy for class counts / weights in training
        self.labels = [int(row["label"]) for row in self.rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int, int, str]:
        row = self.rows[i]
        image = Image.open(self.root / row["path"]).convert("RGB")
        return (
            self.transform(image),
            self.labels[i],
            int(row["image_id"]),
            row["square"],
        )
