"""Resize every ChessReD2K photo to 512x512 for training the board-corner detector.

Photos are square, so resizing is one scale factor; corners are scaled on the fly.
Output: data/processed/board_seg/<image_id>.jpg

Usage (from the repo root):
    python scripts/make_board_seg_cache.py
"""

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `src` imports work
from src.data.chessred import load_chessred
from src.vision.board_detect import SEG_SIZE

DEFAULT_OUT = Path("data/processed/board_seg")


def resize(job: tuple[Path, Path]) -> None:
    src, dest = job
    if not dest.exists():
        Image.open(src).convert("RGB").resize(
            (SEG_SIZE, SEG_SIZE), Image.Resampling.BILINEAR
        ).save(dest, quality=95)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/raw/chessred"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [
        (s.image_path, args.out / f"{s.image_id:05d}.jpg")
        for split in ("train", "val", "test")
        for s in load_chessred(args.root, split, subset="2k")
    ]
    start = time.time()
    with Pool(args.workers) as pool:
        pool.map(resize, jobs, chunksize=16)
    print(f"Resized {len(jobs)} photos in {time.time() - start:.0f}s to {args.out}")


if __name__ == "__main__":
    main()
