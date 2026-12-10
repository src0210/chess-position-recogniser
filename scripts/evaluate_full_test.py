"""Run the whole pipeline on every photo of a ChessReD split, using no labels.

Photo -> suggested corners -> classifier -> guessed orientation -> clean-up -> FEN,
compared with the true FEN. Also reports the result with a perfect a1 tap (the
rotation with the fewest wrong squares; labels used for orientation only).

Resumable: one CSV row per photo in models/full_eval/full_<split>_rows.csv; a
restart skips photos already done.

Usage (from the repo root):
    python scripts/evaluate_full_test.py --split val --limit 50   # dry run
    python scripts/evaluate_full_test.py --split test
    python scripts/evaluate_full_test.py --split test --summarise  # summary only
"""

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, not a window
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `src` imports work
from src.data.chessred import load_chessred
from src.data.labels import board_fen_to_labels, labels_to_board_fen
from src.model.classifier import load_classifier
from src.model.train import pick_device
from src.pipeline import (
    clean_up,
    corners_from_taps,
    infer_orientation,
    is_legal_position,
    predict_square_probs,
    rotate_rows,
)
from src.vision.board_detect import load_board_model, suggest_corners

OUT_DIR = Path("models/full_eval")
DETECTOR = Path("models/board_runs/20261210_125417_lraspp/best.pt")
CLASSIFIERS = {
    "baseline": Path("models/runs/20261209_234723_resnet18_balanced/best.pt"),
    "jitter": Path("models/runs/20261210_102112_resnet18_jitter/best.pt"),
}
BASE_FIELDS = ["image_id", "game_id", "camera", "in_2k", "n_pieces", "detector_ok"]
BASE_FIELDS += [f"q{i}{a}" for i in range(4) for a in "xy"]  # suggested corners
PER_CLASSIFIER = [
    "wrong_auto",
    "wrong_a1",
    "legal_auto",
    "guess_correct",
    "guess_confident",
]
FIELDS = BASE_FIELDS + [f"{c}_{f}" for c in CLASSIFIERS for f in PER_CLASSIFIER]
PAPER = {
    "no_mistakes": 0.1526,
    "le1_mistake": 0.2592,
    "mean_wrong": 3.40,
    "square_error": 0.0531,
}


def evaluate_photo(image, truth, quad, model, device) -> dict:
    """Wrong-square counts with the guessed orientation and with a perfect a1 tap."""
    raw = predict_square_probs(model, image, corners_from_taps(quad), device)
    guess, _, confident = infer_orientation(raw)
    wrong, legal = [], []
    for k in range(4):  # clean up every rotation once, reuse for both settings
        labels, _ = clean_up(rotate_rows(raw, k))
        wrong.append(int((labels != truth).sum()))
        legal.append(is_legal_position(labels_to_board_fen(labels.tolist())))
    best = int(np.argmin(wrong))
    return {
        "wrong_auto": wrong[guess],
        "wrong_a1": wrong[best],
        "legal_auto": int(legal[guess]),
        "guess_correct": int(guess == best),
        "guess_confident": int(confident),
    }


def run(args, rows_path: Path) -> None:
    done = set()
    if rows_path.exists():
        with open(rows_path, newline="") as f:
            done = {int(r["image_id"]) for r in csv.DictReader(f)}
    samples = load_chessred(args.root, args.split)
    in_2k = {s.image_id for s in load_chessred(args.root, args.split, subset="2k")}
    todo = [s for s in samples if s.image_id not in done]
    if args.limit:
        todo = todo[: max(args.limit - len(done), 0)]
    print(f"{len(done)} photos already done, {len(todo)} to go")
    if not todo:
        return

    device = pick_device()
    detector = load_board_model(DETECTOR, device)
    classifiers = {n: load_classifier(p, device)[0] for n, p in CLASSIFIERS.items()}
    new_file = not rows_path.exists()
    start = time.time()
    with open(rows_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for n, s in enumerate(todo, 1):
            image = Image.open(s.image_path).convert("RGB")
            truth = np.array(board_fen_to_labels(s.board_fen))
            row = {
                "image_id": s.image_id,
                "game_id": s.game_id,
                "camera": s.camera,
                "in_2k": int(s.image_id in in_2k),
                "n_pieces": int((truth > 0).sum()),
            }
            quad = suggest_corners(detector, image, device)
            row["detector_ok"] = int(quad is not None)
            if quad is not None:
                for i, (x, y) in enumerate(quad):
                    row[f"q{i}x"], row[f"q{i}y"] = (
                        round(float(x), 1),
                        round(float(y), 1),
                    )
            for name, model in classifiers.items():
                if quad is None:  # no board: count every square as wrong
                    result = dict.fromkeys(PER_CLASSIFIER, 0) | {
                        "wrong_auto": 64,
                        "wrong_a1": 64,
                    }
                else:
                    result = evaluate_photo(
                        image, truth, [tuple(p) for p in quad], model, device
                    )
                row |= {f"{name}_{k}": v for k, v in result.items()}
            writer.writerow(row)
            f.flush()  # every row is safe on disk, so a crash or sleep loses nothing
            if n % 100 == 0:
                rate = (time.time() - start) / n
                print(
                    f"  {n}/{len(todo)} photos, {rate:.2f}s each, "
                    f"~{rate * (len(todo) - n) / 60:.0f} min left"
                )


def board_stats(wrong: np.ndarray) -> dict:
    return {
        "n": len(wrong),
        "no_mistakes": float((wrong == 0).mean()),
        "le1_mistake": float((wrong <= 1).mean()),
        "mean_wrong": float(wrong.mean()),
        "square_error": float(wrong.mean() / 64),
    }


def summarise(args, rows_path: Path) -> None:
    with open(rows_path, newline="") as f:
        rows = list(csv.DictReader(f))
    col = lambda name, sel=rows: np.array([float(r[name]) for r in sel])
    summary = {
        "split": args.split,
        "n_photos": len(rows),
        "detector_failures": int((col("detector_ok") == 0).sum()),
        "paper": PAPER,
    }
    for c in CLASSIFIERS:
        s = {
            "automatic (guessed orientation)": board_stats(col(f"{c}_wrong_auto")),
            "perfect a1 tap": board_stats(col(f"{c}_wrong_a1")),
            "legal_auto": float(col(f"{c}_legal_auto").mean()),
            "guess_correct": float(col(f"{c}_guess_correct").mean()),
            "guess_confident": float(col(f"{c}_guess_confident").mean()),
        }
        conf = col(f"{c}_guess_confident") == 1
        s["guess_correct_when_confident"] = float(
            col(f"{c}_guess_correct")[conf].mean()
        )
        groups = defaultdict(list)
        for r in rows:
            n = int(r["n_pieces"])
            band = (
                "25-32 pieces"
                if n >= 25
                else "17-24"
                if n >= 17
                else "9-16"
                if n >= 9
                else "<=8"
            )
            for key in (
                f"2K: {r['in_2k'] == '1'}",
                f"camera: {r['camera']}",
                f"pieces: {band}",
                f"game: {r['game_id']}",
            ):
                groups[key].append(r)
        s["breakdown"] = {
            key: {
                "automatic": board_stats(col(f"{c}_wrong_auto", sel)),
                "perfect_a1": board_stats(col(f"{c}_wrong_a1", sel)),
            }
            for key, sel in sorted(groups.items())
        }
        summary[c] = s
    out = OUT_DIR / f"full_{args.split}_summary.json"
    out.write_text(json.dumps(summary, indent=2))

    print(
        f"\n{args.split}: {len(rows)} photos, detector failures {summary['detector_failures']}"
    )
    print(
        f"{'':34s}{'no mistakes':>12s}{'<=1 wrong':>11s}{'mean wrong':>11s}{'sq error':>10s}"
    )
    print(
        f"{'paper (ResNeXt-101, full test)':34s}{PAPER['no_mistakes']:12.2%}"
        f"{PAPER['le1_mistake']:11.2%}{PAPER['mean_wrong']:11.2f}{PAPER['square_error']:10.2%}"
    )
    for c in CLASSIFIERS:
        for setting in ("automatic (guessed orientation)", "perfect a1 tap"):
            b = summary[c][setting]
            print(
                f"{c + ', ' + setting:34s}{b['no_mistakes']:12.2%}{b['le1_mistake']:11.2%}"
                f"{b['mean_wrong']:11.2f}{b['square_error']:10.2%}"
            )
    j = summary["jitter"]
    print(
        f"jitter: orientation guess correct {j['guess_correct']:.2%}, confident on "
        f"{j['guess_confident']:.2%}, correct when confident {j['guess_correct_when_confident']:.2%}"
    )
    for key, v in j["breakdown"].items():
        if not key.startswith("game"):
            print(
                f"  {key:32s} n={v['automatic']['n']:5d}  auto {v['automatic']['no_mistakes']:.2%}"
                f"  a1 {v['perfect_a1']['no_mistakes']:.2%}"
            )
    games = {
        k: v["perfect_a1"]["no_mistakes"]
        for k, v in j["breakdown"].items()
        if k.startswith("game")
    }
    print("  per game (a1):", ", ".join(f"{k[6:]}: {v:.0%}" for k, v in games.items()))

    # Gallery: the 12 boards with the most wrong squares (jitter, perfect a1 tap)
    worst = sorted(rows, key=lambda r: -float(r["jitter_wrong_a1"]))[:12]
    images = {s.image_id: s.image_path for s in load_chessred(args.root, args.split)}
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    for ax in axes.flat:
        ax.axis("off")
    for ax, r in zip(axes.flat, worst):
        ax.imshow(Image.open(images[int(r["image_id"])]))
        if r["detector_ok"] == "1":
            q = np.array([[float(r[f"q{i}x"]), float(r[f"q{i}y"])] for i in range(4)])
            q = np.vstack([q, q[:1]])
            ax.plot(q[:, 0], q[:, 1], "r-", lw=1.5)
        ax.set_title(
            f"#{r['image_id']} game {r['game_id']}: {r['jitter_wrong_a1']} wrong "
            f"(auto {r['jitter_wrong_auto']})",
            fontsize=9,
        )
    fig.savefig(OUT_DIR / f"full_{args.split}_worst.png", dpi=60, bbox_inches="tight")
    print(f"Saved summary and gallery to {OUT_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--root", type=Path, default=Path("data/raw/chessred"))
    parser.add_argument(
        "--limit", type=int, default=0, help="stop after N photos in total"
    )
    parser.add_argument(
        "--summarise", action="store_true", help="only summarise the CSV"
    )
    parser.add_argument("--rows", type=Path, help="override the rows CSV path")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows_path = args.rows or OUT_DIR / f"full_{args.split}_rows.csv"
    if not args.summarise:
        run(args, rows_path)
    summarise(args, rows_path)


if __name__ == "__main__":
    main()
