"""Cut every corner-labelled photo of one source into 64 square crops + a manifest.

Decoding big photos is the slow part, so we do it once here instead of every
training epoch. Output (root per source, see src/data/sources.py SQUARE_ROOTS):
    <root>/<image_id>/<square>.jpg   (e.g. 00042/e4.jpg)
    <root>/manifest.csv              (one row per crop)

Usage (from the repo root):
    python scripts/make_square_crops.py
    # plus 4 jittered-corner versions of every train photo (corners moved up to 3%)
    python scripts/make_square_crops.py --variants 4 --jitter-max 3
    python scripts/make_square_crops.py --source chessred_pseudo --variants 1
    python scripts/make_square_crops.py --source chesscog --variants 2
"""

import argparse
import csv
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import chess
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `src` imports work
from src.data.labels import board_fen_to_labels
from src.data.sources import SOURCES, SQUARE_ROOTS, BoardPhoto, load_board_photos
from src.vision.squares import crop_squares, jitter_corners

FIELDS = [
    "path",
    "label",
    "square",
    "image_id",
    "game_id",
    "split",
    "camera",
    "variant",
]


def process(job: tuple[BoardPhoto, Path, int, float, int]) -> list[dict]:
    """Crop one photo (true corners + jittered variants); return its manifest rows.

    Runs in a worker process. Variant 0 uses the true corners and keeps the old
    path <image_id>/<square>.jpg; variant k >= 1 goes to <image_id>/v<k>/<square>.jpg.
    """
    sample, out_root, n_variants, jitter_max, seed = job
    labels = board_fen_to_labels(sample.board_fen)
    image = Image.open(sample.image_path).convert("RGB")  # decode once
    # One random stream per photo, so results don't depend on which worker ran it
    rng = random.Random(seed * 1_000_003 + sample.image_id)
    rows = []
    for variant in range(n_variants + 1):
        corners = (
            sample.corners
            if variant == 0
            else jitter_corners(sample.corners, jitter_max, rng)
        )
        rel_dir = Path(f"{sample.image_id:05d}") / (f"v{variant}" if variant else "")
        (out_root / rel_dir).mkdir(parents=True, exist_ok=True)
        for sq, crop in crop_squares(image, corners).items():
            name = chess.square_name(sq)
            crop.save(out_root / rel_dir / f"{name}.jpg", quality=95)
            rows.append(
                {
                    "path": str(rel_dir / f"{name}.jpg"),  # relative to out_root
                    "label": labels[sq],
                    "square": name,
                    "image_id": sample.image_id,
                    "game_id": sample.game_id,
                    "split": sample.split,
                    "camera": sample.camera,
                    "variant": variant,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="chessred2k", choices=SOURCES)
    parser.add_argument("--out", type=Path, help="default: SQUARE_ROOTS[source]")
    parser.add_argument("--workers", type=int, default=4)  # 8 GB Mac: keep it modest
    parser.add_argument(
        "--variants",
        type=int,
        default=0,
        help="extra jittered-corner versions per TRAIN photo",
    )
    parser.add_argument(
        "--jitter-max",
        type=float,
        default=3.0,
        help="max corner shift for variants, %% of board size",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out = args.out or SQUARE_ROOTS[args.source]
    args.out.mkdir(parents=True, exist_ok=True)

    jobs = [
        (
            sample,
            args.out,
            args.variants if split == "train" else 0,
            args.jitter_max,
            args.seed,
        )
        for split in ("train", "val", "test")
        for sample in load_board_photos(args.source, split)
    ]
    print(f"Cropping {len(jobs)} photos with {args.workers} workers...")
    start = time.time()
    rows = []
    with Pool(args.workers) as pool:
        # imap keeps the order of `jobs`; chunksize sends work in batches
        for i, board_rows in enumerate(pool.imap(process, jobs, chunksize=8), 1):
            rows.extend(board_rows)
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)} ({time.time() - start:.0f}s)")

    with open(args.out / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} crops in {time.time() - start:.0f}s to {args.out}")


if __name__ == "__main__":
    main()
