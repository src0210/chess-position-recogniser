"""Download and extract ChessReD into data/raw/chessred/.

Usage (from the repo root):
    python scripts/download_chessred.py           # annotations + 2K subset (~4.7 GB)
    python scripts/download_chessred.py --full    # also all 10,800 images (~24.6 GB more)

Files that already exist are skipped, so it's safe to rerun. For a very flaky
connection, `curl -L -C - -o <file> <url>` can resume a partial download.
"""

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

BASE_URL = "https://data.4tu.nl/file/99b5c721-280b-450b-b058-b2900b69a90f"
FILES = {
    "annotations.json": "3cae6364-daca-4967-b426-1e4b68cdb64c",
    "chessred2k.zip": "410e41c7-dde5-413f-8722-3e112363a1a2",
    "chessred.zip": "6329e969-616e-48e3-b893-a0379d1c15ba",
}
DEFAULT_ROOT = Path("data/raw/chessred")


def download(name: str, dest: Path) -> None:
    if dest.exists():
        print(f"{name}: already downloaded, skipping")
        return
    print(f"{name}: downloading...")
    partial = dest.with_suffix(dest.suffix + ".part")
    # Write to a .part file first so an interrupted download never looks complete.
    with (
        urllib.request.urlopen(f"{BASE_URL}/{FILES[name]}") as resp,
        open(partial, "wb") as f,
    ):
        shutil.copyfileobj(resp, f, length=1024 * 1024)
    partial.rename(dest)


def extract(zip_path: Path, root: Path) -> None:
    print(f"{zip_path.name}: extracting...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--full", action="store_true", help="also get all 10,800 images"
    )
    args = parser.parse_args()

    args.root.mkdir(parents=True, exist_ok=True)
    names = ["annotations.json", "chessred.zip" if args.full else "chessred2k.zip"]
    for name in names:
        download(name, args.root / name)
    for name in names[1:]:
        extract(args.root / name, args.root)
    print("Done.")


if __name__ == "__main__":
    main()
