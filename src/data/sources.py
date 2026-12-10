"""One record type for every corner-labelled board photo we can train on.

Sources:
    chessred2k       ChessReD photos with hand-labelled corners (all splits)
    chessred_pseudo  ChessReD TRAIN photos with FEN-verified pseudo-corners
    chesscog         Chesscog rendered photos (all splits)

`set_name` is the physical chess set ("chessred" / "chesscog"): training mixes sets
by share, and validation is reported per set. image_ids are unique across sources
(Chesscog ids are offset), so crops and caches from all sources can't collide.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from src.data.chesscog import load_chesscog
from src.data.chessred import load_chessred

CHESSRED_ROOT = Path("data/raw/chessred")
CHESSCOG_ROOT = Path("data/raw/chesscog")
PSEUDO_CORNERS = Path("data/processed/pseudo_corners/train_pseudo_corners.json")
CHESSCOG_ID_OFFSET = 1_000_000  # ChessReD ids are < 11,000

SOURCES = ("chessred2k", "chessred_pseudo", "chesscog")
SET_OF = {
    "chessred2k": "chessred",
    "chessred_pseudo": "chessred",
    "chesscog": "chesscog",
}
# Where each source's square crops are cached (scripts/make_square_crops.py)
SQUARE_ROOTS = {
    "chessred2k": Path("data/processed/chessred2k_squares"),
    "chessred_pseudo": Path("data/processed/chessred_pseudo_squares"),
    "chesscog": Path("data/processed/chesscog_squares"),
}


@dataclass(frozen=True)
class BoardPhoto:
    source: str
    set_name: str
    split: str
    image_id: int
    image_path: Path
    board_fen: str
    corners: dict[str, tuple[float, float]]  # ChessReD names, bottom_left = a1
    game_id: str
    camera: str


def load_board_photos(
    source: str,
    split: str,
    chessred_root: Path = CHESSRED_ROOT,
    chesscog_root: Path = CHESSCOG_ROOT,
    pseudo_path: Path = PSEUDO_CORNERS,
) -> list[BoardPhoto]:
    """All corner-labelled photos of one source and split (may be empty)."""
    if source == "chesscog":
        if not (Path(chesscog_root) / split).exists():
            return []
        return [
            BoardPhoto(
                source,
                "chesscog",
                split,
                CHESSCOG_ID_OFFSET + int(s.image_id),
                s.image_path,
                s.board_fen,
                s.corners,
                game_id="chesscog",
                camera=f"render-{s.lighting}",
            )
            for s in load_chesscog(chesscog_root, split)
        ]
    if source == "chessred2k":
        samples = load_chessred(chessred_root, split, subset="2k")
    elif source == "chessred_pseudo":
        if split != "train":  # pseudo-labels exist for train photos only
            return []
        pseudo = json.loads(Path(pseudo_path).read_text())
        extra = {int(k): v["corners"] for k, v in pseudo.items()}
        samples = [
            s
            for s in load_chessred(chessred_root, split, extra_corners=extra)
            if s.corners_source == "pseudo"
        ]
    else:
        raise ValueError(f"unknown source {source!r}; expected one of {SOURCES}")
    return [
        BoardPhoto(
            source,
            "chessred",
            split,
            s.image_id,
            s.image_path,
            s.board_fen,
            s.corners,
            game_id=str(s.game_id),
            camera=s.camera,
        )
        for s in samples
    ]
