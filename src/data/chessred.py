"""Loader for ChessReD (Masouris & van Gemert, 2023).

Reads annotations.json once and returns one lightweight ChessredSample per photo.
Images are not loaded here, only their paths.
"""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import chess

Split = Literal["train", "val", "test"]
Subset = Literal["full", "2k"]

# ChessReD category_id -> FEN symbol (uppercase = white). 12 ("empty") is never used.
CATEGORY_TO_SYMBOL = {
    0: "P", 1: "R", 2: "N", 3: "B", 4: "Q", 5: "K",
    6: "p", 7: "r", 8: "n", 9: "b", 10: "q", 11: "k",
}  # fmt: skip

# Corner names are from White's point of view, so bottom_left is the a1 corner.
CORNER_NAMES = ("top_left", "top_right", "bottom_right", "bottom_left")


@dataclass(frozen=True)
class ChessredSample:
    image_id: int
    image_path: Path
    # Piece placement only, e.g. "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
    board_fen: str
    game_id: int
    move_id: int
    camera: str
    # Pixel (x, y) per corner name; only the 2K subset has corners, else None
    corners: dict[str, tuple[float, float]] | None
    # Where the corners came from: "label" (ChessReD), "pseudo" (our detector,
    # checked against the FEN; see scripts/make_pseudo_corners.py) or None
    corners_source: str | None = None


def pieces_to_board_fen(pieces: list[tuple[str, int]]) -> str:
    """Turn [(square, category_id), ...] into a FEN placement string.

    Raises ValueError if a square is used twice or there isn't exactly one king per side.
    """
    board = chess.Board(None)  # None = empty board
    for square_name, category_id in pieces:
        square = chess.parse_square(square_name)
        if board.piece_at(square) is not None:
            raise ValueError(f"Two pieces on {square_name}")
        board.set_piece_at(
            square, chess.Piece.from_symbol(CATEGORY_TO_SYMBOL[category_id])
        )

    for color in (chess.WHITE, chess.BLACK):
        n_kings = len(board.pieces(chess.KING, color))
        if n_kings != 1:
            raise ValueError(
                f"Expected 1 {chess.COLOR_NAMES[color]} king, got {n_kings}"
            )
    return board.board_fen()


def load_chessred(
    root: Path,
    split: Split,
    subset: Subset = "full",
    extra_corners: dict[int, dict[str, tuple[float, float]]] | None = None,
) -> list[ChessredSample]:
    """Load one official split. `root` is the folder holding annotations.json.

    extra_corners ({image_id: corners}) fills in corners for photos that have no
    labelled ones (e.g. pseudo-labels). Labelled corners are never overwritten.
    """
    root = Path(root)
    with open(root / "annotations.json") as f:
        data = json.load(f)

    splits = data["splits"]["chessred2k"] if subset == "2k" else data["splits"]
    image_ids = splits[split]["image_ids"]

    # Group annotations by image once, instead of searching the full list per image.
    pieces_by_image = defaultdict(list)
    for p in data["annotations"]["pieces"]:
        pieces_by_image[p["image_id"]].append(
            (p["chessboard_position"], p["category_id"])
        )
    corners_by_image = {
        c["image_id"]: {name: tuple(c["corners"][name]) for name in CORNER_NAMES}
        for c in data["annotations"]["corners"]
    }
    images = {img["id"]: img for img in data["images"]}

    samples = []
    for image_id in image_ids:
        img = images[image_id]
        try:
            fen = pieces_to_board_fen(pieces_by_image[image_id])
        except ValueError as e:
            raise ValueError(f"Bad labels for {img['file_name']}: {e}") from e
        corners, source = corners_by_image.get(image_id), None
        if corners is not None:
            source = "label"
        elif extra_corners and image_id in extra_corners:
            corners = {k: tuple(v) for k, v in extra_corners[image_id].items()}
            source = "pseudo"
        samples.append(
            ChessredSample(
                image_id=image_id,
                image_path=root / img["path"],
                board_fen=fen,
                game_id=img["game_id"],
                move_id=img["move_id"],
                camera=img["camera"],
                corners=corners,
                corners_source=source,
            )
        )
    return samples
