"""Save a grid of augmented crops: each row is one crop, column 0 is the original.

Usage (from the repo root):
    python scripts/show_augmentations.py --out data/processed/checks
"""

import argparse
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, not a window
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `src` imports work
from src.data.labels import CLASSES, EMPTY
from src.model.augment import denormalise, train_transform
from src.model.dataset import SquareCropDataset, to_tensor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--cols", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("data/processed/checks"))
    args = parser.parse_args()

    random.seed(args.seed)
    ds = SquareCropDataset("train", transform=lambda image: image)  # keep PIL images
    # Mostly pieces (they're the interesting part), plus one empty square
    pieces = [i for i, label in enumerate(ds.labels) if label != EMPTY]
    empties = [i for i, label in enumerate(ds.labels) if label == EMPTY]
    picks = random.sample(pieces, args.rows - 1) + random.sample(empties, 1)

    augment = train_transform()
    fig, axes = plt.subplots(args.rows, args.cols, figsize=(args.cols, args.rows * 1.7))
    for r, i in enumerate(picks):
        image, label, _, square = ds[i]
        axes[r, 0].imshow(to_tensor(image).permute(1, 2, 0))
        axes[r, 0].set_title(f"{square} {CLASSES[label]}", fontsize=7)
        for c in range(1, args.cols):
            axes[r, c].imshow(denormalise(augment(image)).permute(1, 2, 0))
    for ax in axes.flat:
        ax.axis("off")

    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "augmentations.png"
    fig.savefig(out, dpi=80, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
