"""End-to-end demo: photo + 4 corner taps -> board, FEN, flags -> Stockfish best move.

Usage (from the repo root):
    # your own photo: 4 corner taps in pixels (any order); --a1 says which tap is a1
    python scripts/analyse_photo.py photo.jpg --taps 120,900 880,910 860,100 140,90 --a1 0
    # your own photo with auto-suggested corners (orientation guessed unless --a1)
    python scripts/analyse_photo.py photo.jpg --auto-corners
    # a ChessReD2K photo, using its labelled corners as shuffled taps (or --auto-corners)
    python scripts/analyse_photo.py --chessred-id 5450 --side b
"""

import argparse
import random
import sys
from pathlib import Path

import chess
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `src` imports work
from src.data.chessred import load_chessred
from src.model.classifier import load_classifier
from src.model.train import pick_device
from src.pipeline import BoardResult, analyse_board, recognise_board
from src.vision.board_detect import load_board_model, suggest_corners

# Multi-set models (ChessReD + pseudo-labels + Chesscog), jittered-corner crops.
# Older single-set runs: models/runs/20261210_102112_resnet18_jitter and
# models/board_runs/20261210_125417_lraspp (see docs/experiments.md)
DEFAULT_RUN = Path("models/runs/20261210_201807_multiset")
DEFAULT_BOARD_RUN = Path("models/board_runs/20261210_223307_multiset")


def print_board(result: BoardResult) -> None:
    """ASCII board, White at the bottom; flagged squares shown in brackets."""
    board = chess.BaseBoard(result.board_fen)
    flagged = set(result.flagged)
    for rank in range(7, -1, -1):
        cells = []
        for file in range(8):
            sq = chess.square(file, rank)
            piece = board.piece_at(sq)
            symbol = piece.symbol() if piece else "."
            cells.append(
                f"[{symbol}]" if chess.square_name(sq) in flagged else f" {symbol} "
            )
        print(f"{rank + 1} {''.join(cells)}")
    print("   " + "  ".join("abcdefgh"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("photo", type=Path, nargs="?")
    parser.add_argument("--taps", nargs=4, help="four x,y pixel points, any order")
    parser.add_argument("--a1", type=int, help="index (0-3) of the tap on a1")
    parser.add_argument(
        "--chessred-id", type=int, help="use a ChessReD2K photo instead"
    )
    parser.add_argument(
        "--auto-corners",
        action="store_true",
        help="suggest the corners instead of taps",
    )
    parser.add_argument("--side", default="w", choices=["w", "b"], help="side to move")
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--board-run", type=Path, default=DEFAULT_BOARD_RUN)
    args = parser.parse_args()

    sample, truth, taps = None, None, None
    if args.chessred_id is not None:
        root = Path("data/raw/chessred")
        samples = {
            s.image_id: s
            for split in ("train", "val", "test")
            for s in load_chessred(root, split, subset="2k")
        }
        if args.chessred_id not in samples:
            sys.exit(f"Image {args.chessred_id} is not in ChessReD2K")
        sample = samples[args.chessred_id]
        photo, truth = sample.image_path, sample.board_fen
        taps = list(sample.corners.values())
        random.Random(0).shuffle(taps)
    elif args.photo is not None:
        photo = args.photo
        if args.taps:
            taps = [tuple(float(v) for v in t.split(",")) for t in args.taps]
    else:
        sys.exit("Give a photo (with --taps or --auto-corners), or --chessred-id")

    device = pick_device()
    image = Image.open(photo).convert("RGB")
    if args.auto_corners:
        board_model = load_board_model(args.board_run / "best.pt", device)
        suggested = suggest_corners(board_model, image, device)
        if suggested is None:
            sys.exit("No board found - tap the corners instead (--taps)")
        taps = [tuple(map(float, p)) for p in suggested]
        print(
            "Suggested corners:",
            ", ".join(f"{i}: ({x:.0f}, {y:.0f})" for i, (x, y) in enumerate(taps)),
        )
    elif taps is None:
        sys.exit("Give --taps or --auto-corners")

    a1 = args.a1
    if a1 is None and sample is not None:
        # Simulate the user tapping a1: the corner nearest the labelled a1
        true_a1 = np.array(sample.corners["bottom_left"])
        a1 = int(np.argmin([np.linalg.norm(np.array(p) - true_a1) for p in taps]))

    model, _ = load_classifier(args.run / "best.pt", device)
    result = recognise_board(image, taps, model, device, a1)

    print(f"Photo: {photo}")
    print(
        f"Orientation: {result.orientation}"
        + (
            ""
            if result.orientation_agrees is not False
            or not result.orientation_confident
            else "  (WARNING: the guess disagrees with the a1 tap - check it)"
        )
    )
    print_board(result)
    print(f"FEN placement: {result.board_fen}")
    if truth:
        print(
            f"True placement: {truth}  ({'MATCH' if truth == result.board_fen else 'DIFFERENT'})"
        )
    print(f"Flagged squares: {', '.join(result.flagged) or 'none'}")
    for c in result.changes:
        print(f"Clean-up: {c.square} {c.before} -> {c.after} ({c.reason})")

    if not result.is_legal:
        print("Position is not legal - fix it on the review screen before analysis.")
        return
    try:
        analysis = analyse_board(result, args.side)
    except ValueError as e:  # e.g. the side to move is already checkmated
        print(f"No analysis: {e}")
        return
    side = "White" if args.side == "w" else "Black"
    score = (
        f"mate in {analysis.mate_in}"
        if analysis.mate_in is not None
        else f"{analysis.centipawns / 100:+.2f} (White's view)"
    )
    best = chess.Board(f"{result.board_fen} {args.side} - - 0 1").san(
        chess.Move.from_uci(analysis.best_move)
    )
    print(f"{side} to move. Best move: {best} ({analysis.best_move}), eval {score}")


if __name__ == "__main__":
    main()
