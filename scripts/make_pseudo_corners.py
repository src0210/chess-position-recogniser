"""Pseudo-label board corners for TRAIN photos that only have a FEN, checked against it.

For each photo: suggest corners -> classify all 64 squares -> try the 4 rotations.
A photo is accepted only if one rotation reproduces the true FEN exactly (0 wrong
squares) and the next-best rotation is clearly wrong (>= 4 squares), so both the
corners and which corner is a1 are trustworthy. Accepted corners are saved named
like ChessReD's labels (bottom_left = a1 ...).

Modes:
    unlabelled  the 5,037 train photos without corner labels -> pseudo-labels
    2k          the 330 VAL photos with corner labels: same rule, then measure how far
                accepted pseudo-corners are from the real ones. Val, not train, because
                the detector was trained on the labelled train photos (that would flatter
                it). Val labels are only measured against, never trained on.

Resumable (one CSV row per photo). Usage (from the repo root):
    python scripts/make_pseudo_corners.py --mode unlabelled --limit 30   # dry run
    python scripts/make_pseudo_corners.py --mode unlabelled
    python scripts/make_pseudo_corners.py --mode 2k
"""

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `src` imports work
from src.data.chessred import load_chessred
from src.data.labels import board_fen_to_labels
from src.model.classifier import load_classifier
from src.model.train import pick_device
from src.pipeline import (
    CORNER_ORDER,
    clean_up,
    corners_from_taps,
    predict_square_probs,
    rotate_corners,
    rotate_rows,
)
from src.vision.board_detect import load_board_model, suggest_corners
from src.vision.squares import board_size

OUT_DIR = Path("data/processed/pseudo_corners")
DETECTOR = Path("models/board_runs/20261210_125417_lraspp/best.pt")
CLASSIFIER = Path("models/runs/20261210_102112_resnet18_jitter/best.pt")
MIN_MARGIN = 4  # the second-best rotation must have at least this many wrong squares
FIELDS = [
    "image_id",
    "game_id",
    "camera",
    "n_pieces",
    "status",
    "best_wrong",
    "second_wrong",
    "err_vs_label_pct",
] + [f"{n}_{a}" for n in CORNER_ORDER for a in "xy"]


def label_photo(image, truth, detector, classifier, device) -> dict:
    """Status, wrong-square counts and (if found) named corners for one photo."""
    quad = suggest_corners(detector, image, device)
    if quad is None:
        return {"status": "no_board"}
    corners0 = corners_from_taps([tuple(map(float, p)) for p in quad])
    raw = predict_square_probs(classifier, image, corners0, device)
    wrong = [int((clean_up(rotate_rows(raw, k))[0] != truth).sum()) for k in range(4)]
    order = np.argsort(wrong)
    best, second = wrong[order[0]], wrong[order[1]]
    status = (
        "wrong_squares"
        if best > 0
        else "ambiguous_orientation"
        if second < MIN_MARGIN
        else "accepted"
    )
    named = rotate_corners(corners0, int(order[0]))  # bottom_left = a1 in this rotation
    return {
        "status": status,
        "best_wrong": best,
        "second_wrong": second,
        "corners": named,
    }


def run(args, rows_path: Path) -> None:
    done = set()
    if rows_path.exists():
        with open(rows_path, newline="") as f:
            done = {int(r["image_id"]) for r in csv.DictReader(f)}
    if args.mode == "2k":
        pool = load_chessred(args.root, "val", subset="2k")
    else:
        pool = [s for s in load_chessred(args.root, "train") if s.corners is None]
    todo = [s for s in pool if s.image_id not in done]
    if args.limit:
        todo = todo[: max(args.limit - len(done), 0)]
    print(f"{args.mode}: {len(pool)} photos, {len(done)} done, {len(todo)} to go")
    if not todo:
        return

    device = pick_device()
    detector = load_board_model(DETECTOR, device)
    classifier, _ = load_classifier(CLASSIFIER, device)
    new_file = not rows_path.exists()
    start = time.time()
    with open(rows_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for n, s in enumerate(todo, 1):
            image = Image.open(s.image_path).convert("RGB")
            truth = np.array(board_fen_to_labels(s.board_fen))
            result = label_photo(image, truth, detector, classifier, device)
            row = {
                "image_id": s.image_id,
                "game_id": s.game_id,
                "camera": s.camera,
                "n_pieces": int((truth > 0).sum()),
                "status": result["status"],
                "best_wrong": result.get("best_wrong", ""),
                "second_wrong": result.get("second_wrong", ""),
            }
            corners = result.get("corners")
            if corners:
                for name in CORNER_ORDER:
                    row[f"{name}_x"], row[f"{name}_y"] = (
                        round(v, 1) for v in corners[name]
                    )
                if s.corners is not None:  # 2k mode: compare same-named corners
                    worst = max(
                        math.dist(corners[k], s.corners[k]) for k in CORNER_ORDER
                    )
                    row["err_vs_label_pct"] = round(
                        100 * worst / board_size(s.corners), 3
                    )
            writer.writerow(row)
            f.flush()
            if n % 100 == 0:
                rate = (time.time() - start) / n
                print(
                    f"  {n}/{len(todo)} photos, {rate:.2f}s each, "
                    f"~{rate * (len(todo) - n) / 60:.0f} min left"
                )


def summarise(args, rows_path: Path) -> None:
    with open(rows_path, newline="") as f:
        rows = list(csv.DictReader(f))
    accepted = [r for r in rows if r["status"] == "accepted"]
    summary = {
        "mode": args.mode,
        "n_photos": len(rows),
        "accepted": len(accepted),
        "accepted_share": len(accepted) / max(len(rows), 1),
        "status_counts": dict(Counter(r["status"] for r in rows)),
    }

    def band(n: int) -> str:
        return (
            "25-32" if n >= 25 else "17-24" if n >= 17 else "9-16" if n >= 9 else "<=8"
        )

    groups = defaultdict(list)
    for r in rows:
        groups[f"camera: {r['camera']}"].append(r["status"] == "accepted")
        groups[f"pieces: {band(int(r['n_pieces']))}"].append(r["status"] == "accepted")
    summary["accepted_share_by"] = {
        k: round(float(np.mean(v)), 4) for k, v in sorted(groups.items())
    }
    per_game = defaultdict(list)
    for r in rows:
        per_game[r["game_id"]].append(r["status"] == "accepted")
    shares = sorted((float(np.mean(v)), g) for g, v in per_game.items())
    summary["games"] = {
        "n": len(shares),
        "lowest_5": [(g, round(s, 3)) for s, g in shares[:5]],
    }

    if args.mode == "2k":  # how good are accepted pseudo-corners vs real labels?
        errs = np.array([float(r["err_vs_label_pct"]) for r in accepted])
        summary["accepted_vs_label"] = {
            "median_worst_corner_pct": float(np.median(errs)),
            "p95_worst_corner_pct": float(np.percentile(errs, 95)),
            "max_worst_corner_pct": float(errs.max()),
            "within_1pct": float((errs <= 1).mean()),
            "within_2pct": float((errs <= 2).mean()),
            # a wrong a1 would put a corner a whole board side (~100%) away
            "orientation_wrong": int((errs > 50).sum()),
        }
    else:  # write the pseudo-labels themselves
        labels = {
            r["image_id"]: {
                "corners": {
                    n: [float(r[f"{n}_x"]), float(r[f"{n}_y"])] for n in CORNER_ORDER
                },
                "detector": str(DETECTOR),
                "classifier": str(CLASSIFIER),
            }
            for r in accepted
        }
        (OUT_DIR / "train_pseudo_corners.json").write_text(json.dumps(labels, indent=1))
    (OUT_DIR / f"{args.mode}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def gallery(args) -> None:
    """24 random accepted photos (named quad, a1 = red dot) and 12 rejected ones."""
    import random

    import matplotlib

    matplotlib.use("Agg")  # draw to files, not a window
    import matplotlib.pyplot as plt

    with open(OUT_DIR / "unlabelled_rows.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    rng = random.Random(0)
    accepted = rng.sample([r for r in rows if r["status"] == "accepted"], 24)
    rejected = rng.sample([r for r in rows if r["status"] != "accepted"], 12)
    paths = {s.image_id: s.image_path for s in load_chessred(args.root, "train")}
    fig, axes = plt.subplots(6, 6, figsize=(18, 18))
    for ax, r in zip(axes.flat, accepted + rejected):
        ax.imshow(Image.open(paths[int(r["image_id"])]))
        ax.axis("off")
        if r["status"] == "accepted":
            q = np.array(
                [[float(r[f"{n}_x"]), float(r[f"{n}_y"])] for n in CORNER_ORDER]
            )
            ax.plot(*np.vstack([q, q[:1]]).T, "y-", lw=1.5)
            ax.plot(*q[0], "ro", ms=8)  # bottom_left = a1
            ax.set_title(f"#{r['image_id']} accepted (red = a1)", fontsize=8)
        else:
            ax.set_title(
                f"#{r['image_id']} REJECTED: {r['best_wrong']} wrong", fontsize=8
            )
    fig.savefig(OUT_DIR / "pseudo_gallery.png", dpi=45, bbox_inches="tight")
    print(OUT_DIR / "pseudo_gallery.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", default="unlabelled", choices=["unlabelled", "2k"])
    parser.add_argument("--root", type=Path, default=Path("data/raw/chessred"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--summarise", action="store_true")
    parser.add_argument("--gallery", action="store_true", help="spot-check picture")
    parser.add_argument("--rows", type=Path, help="override the rows CSV path")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows_path = args.rows or OUT_DIR / f"{args.mode}_rows.csv"
    if args.gallery:
        gallery(args)
        return
    if not args.summarise:
        run(args, rows_path)
    summarise(args, rows_path)


if __name__ == "__main__":
    main()
