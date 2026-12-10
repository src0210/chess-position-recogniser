"""Evaluate the whole photo -> FEN pipeline on ChessReD2K photos.

Each photo's true corners are given as shuffled "taps", (a) with the a1 tap
known and (b) without it (orientation guessed). Reports clean-up gains,
orientation accuracy and how well the uncertainty flags catch mistakes.

Usage (from the repo root):
    python scripts/evaluate_pipeline.py --run models/runs/<run_folder> --split val
"""

import argparse
import json
import random
import sys
from pathlib import Path

import chess
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `src` imports work
from src.data.chessred import load_chessred
from src.data.labels import board_fen_to_labels, labels_to_board_fen
from src.model.classifier import load_classifier
from src.model.train import pick_device
from src.pipeline import is_legal_position, recognise_board

THRESHOLDS = [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--root", type=Path, default=Path("data/raw/chessred"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = pick_device()
    model, _ = load_classifier(args.run / "best.pt", device)
    samples = load_chessred(args.root, args.split, subset="2k")
    rng = random.Random(args.seed)

    raw_exact, clean_exact, raw_legal, clean_legal = [], [], [], []
    guess_right, guess_confident, guess_exact, disagree = [], [], [], []
    confident_disagree, guess_right_when_confident = [], []
    n_changed_boards = 0
    # Per threshold: flagged squares per board, wrong squares flagged, boards fully caught
    flag_stats = {
        t: {"flagged": [], "wrong": 0, "wrong_flagged": 0, "caught": []}
        for t in THRESHOLDS
    }

    for n, sample in enumerate(samples, 1):
        image = Image.open(sample.image_path).convert("RGB")
        truth = np.array(board_fen_to_labels(sample.board_fen))
        taps = list(sample.corners.values())
        rng.shuffle(taps)
        a1_index = taps.index(sample.corners["bottom_left"])

        # (a) a1 known
        res = recognise_board(image, taps, model, device, a1_index=a1_index)
        raw = res.probs.argmax(1)
        raw_exact.append((raw == truth).all())
        clean_exact.append((res.labels == truth).all())
        raw_legal.append(is_legal_position(labels_to_board_fen(raw.tolist())))
        clean_legal.append(res.is_legal)
        n_changed_boards += bool(res.changes)
        disagree.append(res.orientation_agrees is False)
        # The app only warns when the guess is confident AND disagrees
        confident_disagree.append(
            res.orientation_agrees is False and res.orientation_confident
        )

        changed = {chess.parse_square(c.square) for c in res.changes}
        wrong = res.labels != truth
        top = res.probs.max(1)
        for t, s in flag_stats.items():
            flagged = (top < t) | np.isin(np.arange(64), list(changed))
            s["flagged"].append(int(flagged.sum()))
            s["wrong"] += int(wrong.sum())
            s["wrong_flagged"] += int((wrong & flagged).sum())
            s["caught"].append(bool((~wrong | flagged).all()))  # every mistake flagged

        # (b) no a1: orientation guessed
        res_b = recognise_board(image, taps, model, device, a1_index=None)
        guess_right.append(res_b.corners == sample.corners)
        guess_confident.append(res_b.orientation_confident)
        guess_exact.append((res_b.labels == truth).all())
        if res_b.orientation_confident:
            guess_right_when_confident.append(res_b.corners == sample.corners)
        if n % 50 == 0:
            print(f"  {n}/{len(samples)} photos")

    out = {
        "split": args.split,
        "n_boards": len(samples),
        "with_a1_tap": {
            "board_exact_raw": float(np.mean(raw_exact)),
            "board_exact_after_clean_up": float(np.mean(clean_exact)),
            "boards_fixed_by_clean_up": int(np.sum(~np.array(raw_exact) & clean_exact)),
            "boards_broken_by_clean_up": int(
                np.sum(np.array(raw_exact) & ~np.array(clean_exact))
            ),
            "legal_raw": float(np.mean(raw_legal)),
            "legal_after_clean_up": float(np.mean(clean_legal)),
            "boards_changed_by_clean_up": n_changed_boards,
            "guess_disagrees_with_a1": float(np.mean(disagree)),
            "warning_rate_confident_and_disagrees": float(np.mean(confident_disagree)),
        },
        "without_a1_tap": {
            "orientation_correct": float(np.mean(guess_right)),
            "orientation_confident": float(np.mean(guess_confident)),
            "orientation_correct_when_confident": float(
                np.mean(guess_right_when_confident)
            ),
            "board_exact": float(np.mean(guess_exact)),
        },
        "flags": {
            str(t): {
                "mean_flagged_per_board": float(np.mean(s["flagged"])),
                "wrong_squares_flagged": s["wrong_flagged"] / max(s["wrong"], 1),
                "boards_with_all_errors_flagged": float(np.mean(s["caught"])),
            }
            for t, s in flag_stats.items()
        },
    }
    (args.run / f"pipeline_{args.split}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
