"""Draw a ChessReD 2K photo with its labelled corners next to its FEN, as a PNG.

Used to check the corner convention (is "bottom_left" really the a1 corner?).

Usage (from the repo root):
    python scripts/show_chessred_sample.py --index 0 --split train --out data/processed/checks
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

# Which square each corner name should be, if names are from White's point of view
EXPECTED_SQUARE = {
    "bottom_left": "a1",
    "bottom_right": "h1",
    "top_right": "h8",
    "top_left": "a8",
}
CORNER_COLOURS = {
    "bottom_left": "red",
    "bottom_right": "orange",
    "top_right": "cyan",
    "top_left": "lime",
}


def draw_board(ax, board_fen: str) -> None:
    """Simple 2D diagram, White at the bottom, corners coloured like the photo."""
    board = chess.Board(board_fen)
    for rank in range(8):
        for file in range(8):
            light = (rank + file) % 2 == 1
            ax.add_patch(
                plt.Rectangle(
                    (file, rank), 1, 1, color="#f0d9b5" if light else "#b58863"
                )
            )
            piece = board.piece_at(chess.square(file, rank))
            if piece:
                ax.text(
                    file + 0.5,
                    rank + 0.5,
                    piece.unicode_symbol(),
                    ha="center",
                    va="center",
                    fontsize=22,
                )
    for name, square in EXPECTED_SQUARE.items():
        sq = chess.parse_square(square)
        x, y = chess.square_file(sq) + 0.5, chess.square_rank(sq) + 0.5
        ax.add_patch(
            plt.Circle((x, y), 0.45, fill=False, lw=3, color=CORNER_COLOURS[name])
        )
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 8)
    ax.set_xticks([i + 0.5 for i in range(8)], list("abcdefgh"))
    ax.set_yticks([i + 0.5 for i in range(8)], [str(i + 1) for i in range(8)])
    ax.set_aspect("equal")
    ax.set_title(f"Label FEN\n{board_fen}", fontsize=9)


def show(sample: ChessredSample, out_dir: Path) -> Path:
    fig, (ax_img, ax_board) = plt.subplots(1, 2, figsize=(16, 8))
    ax_img.imshow(Image.open(sample.image_path))
    for name, (x, y) in sample.corners.items():
        colour = CORNER_COLOURS[name]
        ax_img.plot(x, y, "o", ms=12, color=colour, mec="black")
        ax_img.annotate(
            f"{name} (= {EXPECTED_SQUARE[name]}?)",
            (x, y),
            xytext=(10, -10),
            textcoords="offset points",
            color=colour,
            fontsize=12,
            weight="bold",
            backgroundcolor="black",
        )
    ax_img.set_title(f"{sample.image_path.name}  ({sample.camera})")
    ax_img.axis("off")
    draw_board(ax_board, sample.board_fen)

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{sample.image_path.stem}_corners.png"
    fig.savefig(out, dpi=80, bbox_inches="tight")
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
