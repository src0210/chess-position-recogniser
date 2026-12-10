"""Loader for the Chesscog rendered dataset (Wölflein & Arandjelović, 2021).

Layout: <root>/<split>/NNNN.png + NNNN.json (fen, white_turn, camera, lighting,
corners, pieces). The 4 corners are listed as [a1, a8, h8, h1] (checked on all
488 val/test images via the labelled piece squares); here they are renamed to
the ChessReD convention (bottom_left = a1, ...). Images are 1200x800.
"""

import json
from dataclasses import dataclass
from pathlib import Path

CORNER_KEYS = ("bottom_left", "top_left", "top_right", "bottom_right")  # a1 a8 h8 h1


@dataclass(frozen=True)
class ChesscogSample:
    image_id: str  # file stem, e.g. "0046"
    image_path: Path
    board_fen: str  # piece placement only
    corners: dict[str, tuple[float, float]]  # ChessReD names, bottom_left = a1
    white_turn: bool  # the photo is taken from the side to move
    lighting: str  # "flash" or "spotlights"
    camera_angle: float  # degrees


def load_chesscog(root: Path, split: str) -> list[ChesscogSample]:
    samples = []
    for label_path in sorted((Path(root) / split).glob("*.json")):
        label = json.loads(label_path.read_text())
        samples.append(
            ChesscogSample(
                image_id=label_path.stem,
                image_path=label_path.with_suffix(".png"),
                board_fen=label["fen"].split()[0],
                corners={
                    k: tuple(map(float, p))
                    for k, p in zip(CORNER_KEYS, label["corners"])
                },
                white_turn=bool(label["white_turn"]),
                lighting=label["lighting"]["mode"],
                camera_angle=float(label["camera"]["angle"]),
            )
        )
    return samples
