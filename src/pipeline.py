"""Photo + 4 corner taps -> cleaned-up, flagged board FEN (-> Stockfish).

Steps: taps -> ordered corners -> 64 square probabilities (one model pass) ->
orientation (from the a1 tap and/or a chess-plausibility guess) -> clean-up of
impossible positions -> flags for uncertain squares.
"""

import math
from dataclasses import dataclass

import chess
import numpy as np
import torch
from PIL import Image
from torch import nn

from src.data.labels import CLASSES, EMPTY, labels_to_board_fen
from src.engine import Analysis, analyse_position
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


# Best minus second-best score needed to call a guess "confident"
ORIENTATION_MARGIN = 1.0
# With few pieces (endgames, passed pawns) a wrong rotation can look plausible,
# so the guess is never called confident below this many pieces.
ORIENTATION_MIN_PIECES = 9


def infer_orientation(probs: np.ndarray) -> tuple[int, list[float], bool]:
    """Best rotation k for (64, 13) probs, all 4 scores, and whether the guess is confident."""
    scores = [orientation_score(rotate_rows(probs, k).argmax(1)) for k in range(4)]
    ranked = sorted(scores, reverse=True)
    best = int(np.argmax(scores))
    n_pieces = int((probs.argmax(1) != EMPTY).sum())
    confident = ranked[0] - ranked[1] >= ORIENTATION_MARGIN
    return best, scores, confident and n_pieces >= ORIENTATION_MIN_PIECES


# ---------------------------------------------------------------- legality


def is_legal_position(board_fen: str) -> bool:
    """True if the placement is a legal position with either side to move."""
    return any(chess.Board(f"{board_fen} {side} - - 0 1").is_valid() for side in "wb")


# ---------------------------------------------------------------- clean-up


@dataclass(frozen=True)
class Change:
    square: str  # e.g. "e4"
    before: str  # class symbol, e.g. "K"
    after: str
    reason: str


WHITE_CLASSES = {CLASSES.index(s) for s in "PNBRQK"}
BLACK_CLASSES = {CLASSES.index(s) for s in "pnbrqk"}
MIN_KING_PROB = 0.05  # below this we don't invent a missing king; the user fixes it


def clean_up(probs: np.ndarray) -> tuple[np.ndarray, list[Change]]:
    """Fix impossible boards using each square's next-best class.

    Rules, applied until nothing changes: no pawns on ranks 1/8; one king per
    side (keep the most confident; restore a missing one if any square
    believes in it enough); at most 8 pawns and 16 pieces per side (demote the
    least confident). A square never goes back to a class it was moved away from.
    """
    labels = probs.argmax(1)
    banned = {sq: set() for sq in chess.SQUARES}
    changes: list[Change] = []

    def set_label(sq: int, new: int, reason: str) -> None:
        changes.append(
            Change(chess.square_name(sq), CLASSES[labels[sq]], CLASSES[new], reason)
        )
        labels[sq] = new

    def demote(sq: int, ban: set[int], reason: str) -> None:
        """Move sq to its most likely class that isn't banned."""
        banned[sq] |= ban | {int(labels[sq])}
        order = np.argsort(-probs[sq])
        set_label(sq, int(next(c for c in order if c not in banned[sq])), reason)

    def demote_excess(squares: list[int], limit: int, ban: set[int], reason: str):
        """Demote the least confident squares until only `limit` remain."""
        by_confidence = sorted(squares, key=lambda sq: probs[sq, labels[sq]])
        for sq in by_confidence[: max(len(squares) - limit, 0)]:
            demote(sq, ban, reason)

    back_ranks = {0, 7}
    for _ in range(5):  # a demotion can occasionally create a new problem
        n_changes = len(changes)
        for sq in chess.SQUARES:
            is_pawn = labels[sq] in (WHITE_PAWN, BLACK_PAWN)
            if is_pawn and chess.square_rank(sq) in back_ranks:
                demote(sq, {WHITE_PAWN, BLACK_PAWN}, "pawn on first/last rank")

        for king, pawn, side in (
            (WHITE_KING, WHITE_PAWN, WHITE_CLASSES),
            (BLACK_KING, BLACK_PAWN, BLACK_CLASSES),
        ):
            name = CLASSES[king]
            kings = [sq for sq in chess.SQUARES if labels[sq] == king]
            if len(kings) > 1:
                keep = max(kings, key=lambda sq: probs[sq, king])
                for sq in kings:
                    if sq != keep:
                        demote(sq, {king}, f"extra {name} king")
            elif not kings:
                candidates = [sq for sq in chess.SQUARES if king not in banned[sq]]
                best = max(candidates, key=lambda sq: probs[sq, king])
                if probs[best, king] >= MIN_KING_PROB:
                    set_label(best, king, f"missing {name} king")

            pawns = [sq for sq in chess.SQUARES if labels[sq] == pawn]
            demote_excess(pawns, 8, {pawn}, "more than 8 pawns")
            others = [sq for sq in chess.SQUARES if labels[sq] in side - {king}]
            demote_excess(others, 15, side - {king}, "more than 16 pieces")  # + king
        if len(changes) == n_changes:
            break
    return labels, changes


# ---------------------------------------------------------------- whole board

FLAG_THRESHOLD = (
    0.99  # tuned on val; squares whose top probability is below this get flagged
)


@dataclass
class BoardResult:
    board_fen: str
    labels: np.ndarray  # (64,) class ids, a1 first
    probs: np.ndarray  # (64, 13), already rotated to the chosen orientation
    corners: dict[str, Point]  # bottom_left = a1 ...
    flagged: list[str]  # square names the review screen should highlight
    changes: list[Change]
    is_legal: bool
    orientation: str  # "a1 tap" or "guessed"
    orientation_confident: bool  # was the plausibility guess clear-cut?
    orientation_agrees: bool | None  # with an a1 tap: does the guess agree?


def recognise_board(
    image: Image.Image,
    taps: list[Point],
    model: nn.Module,
    device: torch.device,
    a1_index: int | None = None,
    flag_threshold: float = FLAG_THRESHOLD,
) -> BoardResult:
    """Photo + 4 corner taps (+ which tap is a1, if known) -> BoardResult."""
    corners = corners_from_taps(taps, a1_index)
    raw = predict_square_probs(model, image, corners, device)
    guess, _, confident = infer_orientation(raw)
    k = 0 if a1_index is not None else guess

    probs = rotate_rows(raw, k)
    labels, changes = clean_up(probs)
    changed = {c.square for c in changes}
    flagged = [
        chess.square_name(sq)
        for sq in chess.SQUARES
        if probs[sq].max() < flag_threshold or chess.square_name(sq) in changed
    ]
    board_fen = labels_to_board_fen(labels.tolist())
    return BoardResult(
        board_fen=board_fen,
        labels=labels,
        probs=probs,
        corners=rotate_corners(corners, k),
        flagged=flagged,
        changes=changes,
        is_legal=is_legal_position(board_fen),
        orientation="a1 tap" if a1_index is not None else "guessed",
        orientation_confident=confident,
        orientation_agrees=(guess == 0) if a1_index is not None else None,
    )


def analyse_board(result: BoardResult, side_to_move: str = "w") -> Analysis:
    """Stockfish on the recognised board. Castling / en passant are left empty for now."""
    return analyse_position(f"{result.board_fen} {side_to_move} - - 0 1")
