"""Photo + 4 corner taps -> cleaned-up, flagged board FEN (-> Stockfish).

Steps: taps -> ordered corners -> 64 square probabilities (one model pass) ->
orientation (from the a1 tap and/or a chess-plausibility guess) -> clean-up of
impossible positions -> flags for uncertain squares.
"""

import math

import chess
import numpy as np
import torch
from PIL import Image
from torch import nn

from src.data.labels import CLASSES
from src.model.augment import eval_transform
from src.vision.squares import crop_squares

Point = tuple[float, float]
CORNER_ORDER = ("bottom_left", "bottom_right", "top_right", "top_left")  # a1 h1 h8 a8

WHITE_PAWN, BLACK_PAWN = CLASSES.index("P"), CLASSES.index("p")
WHITE_KING, BLACK_KING = CLASSES.index("K"), CLASSES.index("k")


# ---------------------------------------------------------------- probabilities


@torch.no_grad()
def predict_square_probs(
    model: nn.Module,
    image: Image.Image,
    corners: dict[str, Point],
    device: torch.device,
) -> np.ndarray:
    """Class probabilities for every square: shape (64, 13), row = python-chess square."""
    crops = crop_squares(image, corners)
    transform = eval_transform()
    batch = torch.stack([transform(crops[sq]) for sq in chess.SQUARES]).to(device)
    return model(batch).softmax(1).cpu().numpy()


# ---------------------------------------------------------------- corners from taps


def sort_anticlockwise(points: list[Point]) -> list[int]:
    """Indices of the points in anticlockwise order as seen on screen.

    Image y points down, so on-screen anticlockwise = decreasing atan2 angle.
    """
    cx = sum(p[0] for p in points) / len(points)
    cy = sum(p[1] for p in points) / len(points)
    angles = [math.atan2(p[1] - cy, p[0] - cx) for p in points]
    return sorted(range(len(points)), key=lambda i: -angles[i])


def corners_from_taps(
    taps: list[Point], a1_index: int | None = None
) -> dict[str, Point]:
    """Turn 4 taps (any order) into a corner dict.

    a1 -> h1 -> h8 -> a8 always runs anticlockwise on screen (photos are never
    mirrored), so knowing which tap is a1 fixes the other three. Without
    a1_index the rotation is arbitrary and must be inferred.
    """
    if len(taps) != 4:
        raise ValueError(f"Need 4 taps, got {len(taps)}")
    order = sort_anticlockwise(taps)
    if a1_index is not None:
        start = order.index(a1_index)
        order = order[start:] + order[:start]
    return {name: tuple(taps[i]) for name, i in zip(CORNER_ORDER, order)}


# ---------------------------------------------------------------- orientation


def _rotate_once() -> np.ndarray:
    """perm[s] = the square that s becomes when a1 moves to the next corner (h1).

    Derived from board coordinates: (x, y) -> (y, 8 - x), so square (file f,
    rank r) becomes (file r, rank 7 - f).
    """
    perm = np.empty(64, dtype=int)
    for sq in chess.SQUARES:
        f, r = chess.square_file(sq), chess.square_rank(sq)
        perm[sq] = chess.square(r, 7 - f)
    return perm


def rotate_rows(rows: np.ndarray, k: int) -> np.ndarray:
    """Relabel per-square rows (probs or labels) as if a1 were k corners further anticlockwise."""
    step = _rotate_once()
    out = np.asarray(rows)
    for _ in range(k % 4):
        rotated = np.empty_like(out)
        rotated[step] = out
        out = rotated
    return out


def rotate_corners(corners: dict[str, Point], k: int) -> dict[str, Point]:
    """The same 4 points with a1 moved k corners further anticlockwise."""
    points = [corners[name] for name in CORNER_ORDER]
    points = points[k % 4 :] + points[: k % 4]
    return dict(zip(CORNER_ORDER, points))


def orientation_score(labels) -> float:
    """How much a 64-label board (a1 first) looks like a real position, White at the bottom.

    Chess knowledge only: white pawns sit lower than black pawns, pawns are never
    on the back ranks, and pieces start on their own side.
    """
    labels = np.asarray(labels)
    ranks = np.array([chess.square_rank(sq) for sq in chess.SQUARES])
    white = (labels >= 1) & (labels <= 6)
    black = labels >= 7
    wp, bp = labels == WHITE_PAWN, labels == BLACK_PAWN

    score = 0.0
    if wp.any() and bp.any():
        score += ranks[bp].mean() - ranks[wp].mean()
    elif wp.any():
        score += 3.5 - ranks[wp].mean()
    elif bp.any():
        score += ranks[bp].mean() - 3.5
    if white.any() and black.any():
        score += 0.5 * (ranks[black].mean() - ranks[white].mean())
    score -= 3.0 * ((wp | bp) & ((ranks == 0) | (ranks == 7))).sum()
    score += 0.5 * (ranks[labels == WHITE_KING] <= 3).sum()
    score += 0.5 * (ranks[labels == BLACK_KING] >= 4).sum()
    return float(score)


ORIENTATION_MARGIN = (
    1.0  # best minus second-best score needed to call a guess "confident"
)


def infer_orientation(probs: np.ndarray) -> tuple[int, list[float], bool]:
    """Best rotation k for (64, 13) probs, all 4 scores, and whether the guess is confident."""
    scores = [orientation_score(rotate_rows(probs, k).argmax(1)) for k in range(4)]
    ranked = sorted(scores, reverse=True)
    best = int(np.argmax(scores))
    return best, scores, ranked[0] - ranked[1] >= ORIENTATION_MARGIN


# ---------------------------------------------------------------- legality


def is_legal_position(board_fen: str) -> bool:
    """True if the placement is a legal position with either side to move."""
    return any(chess.Board(f"{board_fen} {side} - - 0 1").is_valid() for side in "wb")
