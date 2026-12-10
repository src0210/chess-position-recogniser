"""Cross-set test: run our ChessReD-trained pipeline, untouched, on Chesscog's rendered set.

Each part is measured separately, to see where an unfamiliar chess set breaks us:
  A  classifier only: true corners and a1 given
  B  corner detector: suggested corners vs labels (squashed vs letterboxed input),
     then boards with suggested corners and a perfect a1 tap
  C  fully automatic: suggested (letterboxed) corners + guessed orientation

Usage (from the repo root):
    python scripts/evaluate_chesscog.py --split val
    python scripts/evaluate_chesscog.py --split test --tag multiset \
        --classifier models/runs/<run>/best.pt --detector models/board_runs/<run>/best.pt
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, not a window
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `src` imports work
from src.data.chesscog import load_chesscog
from src.data.labels import CLASSES, EMPTY, board_fen_to_labels
from src.model.classifier import load_classifier
from src.model.metrics import confusion_matrix
from src.model.train import pick_device
from src.pipeline import (
    clean_up,
    corners_from_taps,
    infer_orientation,
    predict_square_probs,
    rotate_rows,
)
from src.vision.board_detect import corner_errors, load_board_model, suggest_corners

OUT_DIR = Path("models/cross_eval")
DETECTOR = Path("models/board_runs/20261210_125417_lraspp/best.pt")
CLASSIFIER = Path("models/runs/20261210_102112_resnet18_jitter/best.pt")


def wrong_per_rotation(
    model, image, quad, truth, device
) -> tuple[list[int], int, bool]:
    """Wrong squares for each of the 4 rotations, plus the guessed rotation."""
    raw = predict_square_probs(
        model, image, corners_from_taps([tuple(p) for p in quad]), device
    )
    guess, _, confident = infer_orientation(raw)
    wrong = [int((clean_up(rotate_rows(raw, k))[0] != truth).sum()) for k in range(4)]
    return wrong, guess, confident


def stats(wrong: list[int]) -> dict:
    w = np.array(wrong)
    return {
        "no_mistakes": float((w == 0).mean()),
        "le1": float((w <= 1).mean()),
        "mean_wrong": float(w.mean()),
        "square_error": float(w.mean() / 64),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--root", type=Path, default=Path("data/raw/chesscog"))
    parser.add_argument("--classifier", type=Path, default=CLASSIFIER)
    parser.add_argument("--detector", type=Path, default=DETECTOR)
    parser.add_argument("--tag", default="", help="suffix for the output files")
    args = parser.parse_args()
    name = f"chesscog_{args.split}" + (f"_{args.tag}" if args.tag else "")

    device = pick_device()
    detector = load_board_model(args.detector, device)
    model, _ = load_classifier(args.classifier, device)
    samples = load_chesscog(args.root, args.split)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    r = defaultdict(list)
    y_true, y_pred = [], []
    by_lighting = defaultdict(list)
    for n, s in enumerate(samples, 1):
        image = Image.open(s.image_path).convert("RGB")
        truth = np.array(board_fen_to_labels(s.board_fen))

        # A: classifier with the true, correctly named corners (a1 known)
        probs = predict_square_probs(model, image, s.corners, device)
        labels, _ = clean_up(probs)
        r["A_wrong"].append(int((labels != truth).sum()))
        r["A_occupancy_wrong"].append(
            int(((labels == EMPTY) != (truth == EMPTY)).sum())
        )
        y_true.extend(truth.tolist())
        y_pred.extend(probs.argmax(1).tolist())
        by_lighting[s.lighting].append(r["A_wrong"][-1])

        # B: corner detector, squashed vs letterboxed
        for mode, pad in (("squash", False), ("letterbox", True)):
            quad = suggest_corners(detector, image, device, pad_to_square=pad)
            if quad is None:
                r[f"B_{mode}_corner_err"].append(100.0)
                r[f"B_{mode}_wrong_a1"].append(64)
                if pad:
                    r["C_wrong"].append(64)
                continue
            r[f"B_{mode}_corner_err"].append(
                float(corner_errors(quad, s.corners).max())
            )
            wrong, guess, _ = wrong_per_rotation(model, image, quad, truth, device)
            r[f"B_{mode}_wrong_a1"].append(min(wrong))
            if pad:  # C: fully automatic
                r["C_wrong"].append(wrong[guess])
        if n % 50 == 0:
            print(f"  {n}/{len(samples)} images")

    out = {
        "split": args.split,
        "classifier": str(args.classifier),
        "detector": str(args.detector),
        "n_images": len(samples),
        "A_classifier_true_corners": stats(r["A_wrong"])
        | {
            "occupancy_error_per_square": float(np.mean(r["A_occupancy_wrong"]) / 64),
            "by_lighting": {k: stats(v) for k, v in by_lighting.items()},
        },
    }
    for mode in ("squash", "letterbox"):
        err = np.array(r[f"B_{mode}_corner_err"])
        out[f"B_detector_{mode}"] = {
            "median_worst_corner_pct": float(np.median(err)),
            "within_2pct": float((err <= 2).mean()),
            "within_5pct": float((err <= 5).mean()),
            "boards_with_a1_tap": stats(r[f"B_{mode}_wrong_a1"]),
        }
    out["C_fully_automatic"] = stats(r["C_wrong"])
    cm = confusion_matrix(y_true, y_pred)
    recall = {
        CLASSES[i]: float(cm[i, i] / max(cm[i].sum(), 1)) for i in range(len(CLASSES))
    }
    out["A_per_class_recall_raw"] = recall
    top = Counter(
        {
            (CLASSES[t], CLASSES[p]): int(cm[t, p])
            for t in range(13)
            for p in range(13)
            if t != p
        }
    )
    out["A_top_confusions"] = [f"{t}->{p}: {c}" for (t, p), c in top.most_common(10)]
    (OUT_DIR / f"{name}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(13), CLASSES)
    ax.set_yticks(range(13), CLASSES)
    ax.set(
        xlabel="predicted",
        ylabel="true",
        title=f"Chesscog {args.split}, true corners (raw, before clean-up)",
    )
    for t in range(13):
        for p in range(13):
            if cm[t, p]:
                ax.text(
                    p,
                    t,
                    cm[t, p],
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="white" if norm[t, p] > 0.5 else "black",
                )
    fig.savefig(OUT_DIR / f"{name}_confusion.png", dpi=90, bbox_inches="tight")


if __name__ == "__main__":
    main()
