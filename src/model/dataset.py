"""PyTorch Dataset over the cached square crops (see scripts/make_square_crops.py)."""

import csv
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset
from torchvision.transforms.v2 import functional as F

from src.data.sources import SET_OF, SQUARE_ROOTS

DEFAULT_ROOT = Path("data/processed/chessred2k_squares")


def to_tensor(image: Image.Image) -> torch.Tensor:
    """PIL image -> float tensor (3, H, W) in [0, 1]."""
    return F.to_dtype(F.to_image(image), torch.float32, scale=True)


class SquareCropDataset(Dataset):
    """One item per square crop: (image, label, image_id, square name).

    image_id and square are returned so predictions can be regrouped into boards
    for whole-board accuracy.

    The manifest may hold several versions ("variants") of each crop: variant 0
    is cut at the true corners, others at jittered corners. By default only
    variant 0 is used; with use_variants=True each draw picks a random variant
    of that square, so the dataset length stays one item per (photo, square).
    """

    def __init__(
        self,
        split: str,
        root: Path = DEFAULT_ROOT,
        transform: Callable[[Image.Image], torch.Tensor] = to_tensor,
        use_variants: bool = False,
        set_name: str = "chessred",
    ):
        self.root = Path(root)
        self.set_name = set_name  # which physical chess set these crops show
        self.transform = transform
        self.rows, variant_paths = [], defaultdict(list)
        with open(self.root / "manifest.csv", newline="") as f:
            for row in csv.DictReader(f):
                if row["split"] != split:
                    continue
                key = (row["image_id"], row["square"])
                variant_paths[key].append(row["path"])
                if row.get("variant", "0") == "0":  # older manifests have no column
                    self.rows.append(row)
        if not self.rows:
            raise ValueError(f"No crops for split {split!r} in {self.root}")
        # Paths of all versions of each item (just the variant 0 one by default)
        self.paths = [
            variant_paths[(row["image_id"], row["square"])]
            if use_variants
            else [row["path"]]
            for row in self.rows
        ]
        # Labels as a plain list: handy for class counts / weights in training
        self.labels = [int(row["label"]) for row in self.rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int, int, str]:
        row, paths = self.rows[i], self.paths[i]
        # torch's RNG is seeded separately in each DataLoader worker
        path = (
            paths[torch.randint(len(paths), (1,)).item()]
            if len(paths) > 1
            else paths[0]
        )
        image = Image.open(self.root / path).convert("RGB")
        return (
            self.transform(image),
            self.labels[i],
            int(row["image_id"]),
            row["square"],
        )


def multi_source_dataset(
    split: str,
    sources: list[str],
    transform: Callable[[Image.Image], torch.Tensor] = to_tensor,
    use_variants: bool = False,
) -> ConcatDataset:
    """Crops of several sources joined into one dataset (sources lacking the split
    are skipped). Adds `.labels` and `.set_names` (one per item) for the sampler."""
    parts = []
    for source in sources:
        try:
            parts.append(
                SquareCropDataset(
                    split,
                    SQUARE_ROOTS[source],
                    transform,
                    use_variants,
                    set_name=SET_OF[source],
                )
            )
        except (ValueError, FileNotFoundError):  # e.g. no val split for pseudo
            continue
    if not parts:
        raise ValueError(f"no crops for split {split!r} in sources {sources}")
    combined = ConcatDataset(parts)
    combined.labels = [label for part in parts for label in part.labels]
    combined.set_names = [part.set_name for part in parts for _ in part.labels]
    return combined
