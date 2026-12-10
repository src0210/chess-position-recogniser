"""Evaluate auto-suggested corners on ChessReD2K: corner error and end-to-end boards.

For each photo: suggest corners (rough quad and refined), measure each corner's
error in % of board size, then run the full pipeline from the suggested corners
(a1 = the suggested corner nearest the true a1, i.e. simulating the user's a1 tap)
with one or more classifiers. Writes board_<split>.json and a worst-cases gallery.

Usage (from the repo root):
    python scripts/evaluate_board_detector.py --run models/board_runs/<run> --split val
"""

import argparse
import json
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
from src.model.train import pick_device
from src.pipeline import recognise_board
from src.vision.board_detect import (
    CORNER_ORDER,
    SEG_SIZE,
    corner_errors,
    fit_quad,
    load_board_model,
    predict_board_prob,
    refine_quad,
)

CLASSIFIERS = {
    "baseline": Path("models/runs/20261209_234723_resnet18_balanced"),
    "jitter": Path("models/runs/20261210_102112_resnet18_jitter"),
    "multiset": Path("models/runs/20261210_201807_multiset"),
}


def summarise(worst: np.ndarray) -> dict:
    """worst = each photo's largest corner error (%); a failure counts as 100%."""
    return {
        "median_worst_corner_pct": float(np.median(worst)),
        "mean_worst_corner_pct": float(np.mean(worst)),
        "p90_worst_corner_pct": float(np.percentile(worst, 90)),
        "all_corners_within_1pct": float((worst <= 1).mean()),
        "all_corners_within_2pct": float((worst <= 2).mean()),
        "all_corners_within_4pct": float((worst <= 4).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--root", type=Path, default=Path("data/raw/chessred"))
    args = parser.parse_args()

    device = pick_device()
    board_model = load_board_model(args.run / "best.pt", device)
    classifiers = {
        name: load_classifier(run / "best.pt", device)[0]
        for name, run in CLASSIFIERS.items()
    }
    samples = load_chessred(args.root, args.split, subset="2k")

    worst_rough, worst_refined, failures, exact = (
        [],
        [],
        0,
        {n: [] for n in classifiers},
    )
    cases = []  # (worst error, image path, true quad, predicted quad)
    for n, s in enumerate(samples, 1):
        image = Image.open(s.image_path).convert("RGB")
        scale = np.array(image.size, dtype=float) / SEG_SIZE
        mask = (predict_board_prob(board_model, image, device) > 0.5).astype(np.uint8)
        rough = fit_quad(mask)
        if rough is None:
            failures += 1
            worst_rough.append(100.0)
            worst_refined.append(100.0)
            for name in classifiers:
                exact[name].append(False)
            continue
        refined = refine_quad(mask, rough) * scale
        worst_rough.append(corner_errors(rough * scale, s.corners).max())
        worst_refined.append(corner_errors(refined, s.corners).max())
        cases.append((worst_refined[-1], s.image_path, s.corners, refined))

        # Simulate the user's a1 tap: the suggested corner closest to the true a1
        taps = [tuple(p) for p in refined]
        a1 = int(
            np.argmin(
                np.linalg.norm(refined - np.array(s.corners["bottom_left"]), axis=1)
            )
        )
        truth = np.array(board_fen_to_labels(s.board_fen))
        for name, model in classifiers.items():
            result = recognise_board(image, taps, model, device, a1_index=a1)
            exact[name].append(bool((result.labels == truth).all()))
        if n % 50 == 0:
            print(f"  {n}/{len(samples)} photos")

    out = {
        "split": args.split,
        "n_photos": len(samples),
        "failures": failures,
        "rough": summarise(np.array(worst_rough)),
        "refined": summarise(np.array(worst_refined)),
        "board_exact_with_suggested_corners": {
            n: float(np.mean(v)) for n, v in exact.items()
        },
    }
    (args.run / f"board_{args.split}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

    # Gallery of the 12 worst suggestions: green = labelled corners, red = suggested
    cases.sort(key=lambda c: -c[0])
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    for ax, (err, path, true, pred) in zip(axes.flat, cases[:12]):
        ax.imshow(Image.open(path))
        t = np.array([true[k] for k in CORNER_ORDER] + [true[CORNER_ORDER[0]]])
        p = np.vstack([pred, pred[:1]])
        ax.plot(t[:, 0], t[:, 1], "g-", lw=1.5)
        ax.plot(p[:, 0], p[:, 1], "r--", lw=1.5)
        ax.set_title(f"{path.name}: worst corner {err:.2f}%", fontsize=9)
        ax.axis("off")
    for ax in axes.flat:
        ax.axis("off")
    fig.savefig(args.run / f"board_worst_{args.split}.png", dpi=60, bbox_inches="tight")
    print(f"Saved to {args.run}")


if __name__ == "__main__":
    main()
