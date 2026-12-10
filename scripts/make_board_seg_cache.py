"""Resize every corner-labelled photo of a source to 512x512 for the board detector.

Non-square photos (Chesscog) are letterboxed first, like suggest_corners does at
inference; ChessReD photos are square, so that is a no-op. Corners are converted
on the fly (board_detect.letterbox_cache_coords).
Output: data/processed/board_seg/<image_id>.jpg

Usage (from the repo root):
    python scripts/make_board_seg_cache.py
    python scripts/make_board_seg_cache.py --source chesscog
"""

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `src` imports work
from src.data.sources import SOURCES, load_board_photos
from src.vision.board_detect import SEG_SIZE, letterbox

DEFAULT_OUT = Path("data/processed/board_seg")


def resize(job: tuple[Path, Path]) -> None:
    src, dest = job
    if not dest.exists():
        letterbox(Image.open(src).convert("RGB"))[0].resize(
            (SEG_SIZE, SEG_SIZE), Image.Resampling.BILINEAR
        ).save(dest, quality=95)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="chessred2k", choices=SOURCES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [
        (s.image_path, args.out / f"{s.image_id:05d}.jpg")
        for split in ("train", "val", "test")
        for s in load_board_photos(args.source, split)
    ]
    start = time.time()
    with Pool(args.workers) as pool:
        pool.map(resize, jobs, chunksize=16)
    print(f"Resized {len(jobs)} photos in {time.time() - start:.0f}s to {args.out}")


if __name__ == "__main__":
    main()
