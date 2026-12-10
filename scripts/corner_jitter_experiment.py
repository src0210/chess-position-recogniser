"""How precise must corner taps be? Move the true corners randomly and re-measure.

Each corner is moved by `level` % of the board size in a random direction (board
size = mean side length of the corner quad in pixels; one square = 12.5%).
Uses the val split only.

Usage (from the repo root):
    python scripts/corner_jitter_experiment.py --run models/runs/<run_folder>
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, not a window
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `src` imports work
from src.data.chessred import load_chessred
from src.data.labels import board_fen_to_labels
from src.model.classifier import load_classifier
from src.model.metrics import compute_metrics
from src.model.train import pick_device
from src.pipeline import CORNER_ORDER, predict_square_probs

LEVELS = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0]  # % of board size


def board_size(corners: dict) -> float:
    pts = [corners[name] for name in CORNER_ORDER]
    return float(np.mean([math.dist(pts[i], pts[(i + 1) % 4]) for i in range(4)]))


def jitter(corners: dict, radius: float, rng: random.Random) -> dict:
    """Move each corner exactly `radius` pixels in a random direction."""
    out = {}
    for name, (x, y) in corners.items():
        angle = rng.uniform(0, 2 * math.pi)
        out[name] = (x + radius * math.cos(angle), y + radius * math.sin(angle))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("data/raw/chessred"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = pick_device()
    model, _ = load_classifier(args.run / "best.pt", device)
    samples = load_chessred(args.root, "val", subset="2k")
    rng = random.Random(args.seed)

    collected = {level: ([], [], []) for level in LEVELS}  # y_true, y_pred, image_ids
    for n, sample in enumerate(samples, 1):
        image = Image.open(sample.image_path).convert("RGB")  # decode once per photo
        truth = board_fen_to_labels(sample.board_fen)
        size = board_size(sample.corners)
        for level in LEVELS:
            corners = jitter(sample.corners, size * level / 100, rng)
            pred = predict_square_probs(model, image, corners, device).argmax(1)
            y_true, y_pred, ids = collected[level]
            y_true.extend(truth)
            y_pred.extend(pred.tolist())
            ids.extend([sample.image_id] * 64)
        if n % 50 == 0:
            print(f"  {n}/{len(samples)} photos")

    results = {}
    print(
        f"{'jitter %':>8} {'px (median)':>11} {'square acc':>10} {'board exact':>11} {'<=1 wrong':>9}"
    )
    median_size = float(np.median([board_size(s.corners) for s in samples]))
    for level in LEVELS:
        m = compute_metrics(*collected[level])
        results[level] = {
            k: m[k]
            for k in (
                "square_accuracy",
                "occupancy_accuracy",
                "board_exact",
                "board_at_most_1_wrong",
                "mean_wrong_per_board",
            )
        }
        print(
            f"{level:8.1f} {median_size * level / 100:11.0f} {m['square_accuracy']:10.4f} "
            f"{m['board_exact']:11.3f} {m['board_at_most_1_wrong']:9.3f}"
        )

    out = {"levels_percent_of_board": results, "median_board_size_px": median_size}
    (args.run / "corner_jitter_val.json").write_text(json.dumps(out, indent=2))
    fig, ax = plt.subplots(figsize=(6, 4))
    for key, label in [
        ("square_accuracy", "square accuracy"),
        ("board_exact", "boards fully correct"),
        ("board_at_most_1_wrong", "boards <=1 wrong"),
    ]:
        ax.plot(LEVELS, [results[lv][key] for lv in LEVELS], marker="o", label=label)
    ax.set(
        xlabel="corner error (% of board size; 1 square = 12.5%)",
        ylim=(0, 1.02),
        title="Val accuracy vs corner tap error",
    )
    ax.legend()
    fig.savefig(args.run / "corner_jitter_val.png", dpi=90, bbox_inches="tight")
    print(f"Saved to {args.run}")


if __name__ == "__main__":
    main()
