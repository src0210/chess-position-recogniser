"""Cut every ChessReD2K photo into 64 square crops and write a manifest.

Decoding 3000x3000 JPEGs is the slow part, so we do it once here instead of every
training epoch. Output:
    data/processed/chessred2k_squares/<image_id>/<square>.jpg   (e.g. 00042/e4.jpg)
    data/processed/chessred2k_squares/manifest.csv              (one row per crop)

Usage (from the repo root):
    python scripts/make_square_crops.py
"""

import argparse
import csv
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import chess
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `src` imports work
from src.data.chessred import ChessredSample, load_chessred
from src.data.labels import board_fen_to_labels
from src.vision.squares import crop_squares

FIELDS = ["path", "label", "square", "image_id", "game_id", "split", "camera"]


def process(job: tuple[ChessredSample, str, Path]) -> list[dict]:
    """Crop one photo; return its 64 manifest rows. Runs in a worker process."""
    sample, split, out_root = job
    board_dir = out_root / f"{sample.image_id:05d}"
    board_dir.mkdir(parents=True, exist_ok=True)
    labels = board_fen_to_labels(sample.board_fen)
    crops = crop_squares(Image.open(sample.image_path).convert("RGB"), sample.corners)
    rows = []
    for sq, crop in crops.items():
        name = chess.square_name(sq)
        crop.save(board_dir / f"{name}.jpg", quality=95)
        rows.append({
            "path": f"{sample.image_id:05d}/{name}.jpg",  # relative to out_root
            "label": labels[sq],
            "square": name,
            "image_id": sample.image_id,
            "game_id": sample.game_id,
            "split": split,
            "camera": sample.camera,
        })  # fmt: skip
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/raw/chessred"))
    parser.add_argument(
        "--out", type=Path, default=Path("data/processed/chessred2k_squares")
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    jobs = [
        (sample, split, args.out)
        for split in ("train", "val", "test")
        for sample in load_chessred(args.root, split, subset="2k")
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
