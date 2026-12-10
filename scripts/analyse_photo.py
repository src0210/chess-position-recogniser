"""End-to-end demo: photo + 4 corner taps -> board, FEN, flags -> Stockfish best move.

Usage (from the repo root):
    # your own photo: 4 corner taps in pixels (any order); --a1 says which tap is a1
    python scripts/analyse_photo.py photo.jpg --taps 120,900 880,910 860,100 140,90 --a1 0
    # a ChessReD2K photo, using its labelled corners as shuffled taps
    python scripts/analyse_photo.py --chessred-id 5450 --side b
"""

import argparse
import random
import sys
from pathlib import Path

import chess
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `src` imports work
from src.data.chessred import load_chessred
from src.model.classifier import load_classifier
from src.model.train import pick_device
from src.pipeline import BoardResult, analyse_board, recognise_board

# Trained on jittered corners: more forgiving of imprecise taps (docs/experiments.md)
DEFAULT_RUN = Path("models/runs/20261210_102112_resnet18_jitter")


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
    parser.add_argument("--side", default="w", choices=["w", "b"], help="side to move")
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()

    truth = None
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
        a1 = taps.index(sample.corners["bottom_left"]) if args.a1 is None else args.a1
    else:
        if args.photo is None or args.taps is None:
            sys.exit("Give a photo and --taps, or --chessred-id")
        photo, a1 = args.photo, args.a1
        taps = [tuple(float(v) for v in t.split(",")) for t in args.taps]

    device = pick_device()
    model, _ = load_classifier(args.run / "best.pt", device)
    result = recognise_board(Image.open(photo).convert("RGB"), taps, model, device, a1)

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
