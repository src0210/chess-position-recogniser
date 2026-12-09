"""Check square crops: photo with the 64 squares outlined, plus an 8x8 grid of crops.

Usage (from the repo root):
    python scripts/show_square_crops.py --index 0 300 700 --out data/processed/checks
"""

import argparse
import sys
from pathlib import Path

import chess
import matplotlib

matplotlib.use("Agg")  # draw to files, not a window
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `src` imports work
from src.data.chessred import ChessredSample, load_chessred
from src.data.labels import CLASSES, board_fen_to_labels
from src.vision.squares import board_to_image_homography, crop_squares, square_polygon


def show(sample: ChessredSample, out_dir: Path) -> Path:
    image = Image.open(sample.image_path)
    crops = crop_squares(image, sample.corners)
    labels = board_fen_to_labels(sample.board_fen)
    H = board_to_image_homography(sample.corners)

    fig, (ax_img, ax_grid) = plt.subplots(1, 2, figsize=(22, 12))
    ax_img.imshow(image)
    for sq in chess.SQUARES:
        poly = square_polygon(H, sq)
        ax_img.fill(poly[:, 0], poly[:, 1], fill=False, ec="yellow", lw=0.8)
        if labels[sq]:  # write the piece letter on occupied squares
            cx, cy = poly.mean(axis=0)
            ax_img.text(cx, cy, CLASSES[labels[sq]], color="red", fontsize=9,
                        ha="center", va="center", weight="bold")  # fmt: skip
    ax_img.set_title(f"{sample.image_path.name} ({sample.camera})")
    ax_img.axis("off")

    # One mosaic of all 64 crops laid out like a diagram: a8 top-left, h1 bottom-right
    w, h = next(iter(crops.values())).size
    gap = 4
    mosaic = Image.new("RGB", (8 * (w + gap), 8 * (h + gap)), "white")
    for sq, crop in crops.items():
        col, row = chess.square_file(sq), 7 - chess.square_rank(sq)
        mosaic.paste(crop, (col * (w + gap), row * (h + gap)))
    ax_grid.imshow(mosaic)
    for sq in chess.SQUARES:
        col, row = chess.square_file(sq), 7 - chess.square_rank(sq)
        ax_grid.text(col * (w + gap) + 3, row * (h + gap) + 3,
                     f"{chess.square_name(sq)} {CLASSES[labels[sq]]}", fontsize=7,
                     va="top", color="white", backgroundcolor="black")  # fmt: skip
    ax_grid.set_title("Crops (a8 top-left), true label")
    ax_grid.axis("off")

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{sample.image_path.stem}_crops.png"
    fig.savefig(out, dpi=70, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/raw/chessred"))
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--index", type=int, nargs="+", default=[0])
    parser.add_argument("--out", type=Path, default=Path("data/processed/checks"))
    args = parser.parse_args()

    samples = load_chessred(args.root, args.split, subset="2k")
    for i in args.index:
        print(show(samples[i], args.out))


if __name__ == "__main__":
    main()
