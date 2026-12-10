import random

import chess
import numpy as np
import pytest
import torch
from PIL import Image

from src.data.labels import CLASSES, board_fen_to_labels
from src.model.classifier import build_model
from src.pipeline import (
    BoardResult,
    clean_up,
    corners_from_taps,
    infer_orientation,
    is_legal_position,
    orientation_score,
    recognise_board,
    rotate_corners,
    rotate_rows,
)
from src.vision.squares import board_to_image_homography, square_polygon

# Top-down photo from White's side (image y points down)
FROM_WHITE = {
    "bottom_left": (100.0, 900.0),
    "bottom_right": (900.0, 900.0),
    "top_right": (900.0, 100.0),
    "top_left": (100.0, 100.0),
}
# Photo from Black's side: a1 appears top-right
FROM_BLACK = {
    "bottom_left": (900.0, 100.0),
    "bottom_right": (100.0, 100.0),
    "top_right": (100.0, 900.0),
    "top_left": (900.0, 900.0),
}
# Oblique photo: a skewed quadrilateral
OBLIQUE = {
    "bottom_left": (1063.0, 2304.0),
    "bottom_right": (2610.0, 1561.0),
    "top_right": (1772.0, 638.0),
    "top_left": (489.0, 1079.0),
}
MIDDLEGAME_FEN = "8/3q2pk/2p2p1p/1p1p4/3P4/P3QPBP/6PK/1b6"


@pytest.mark.parametrize("corners", [FROM_WHITE, FROM_BLACK, OBLIQUE])
def test_corners_from_shuffled_taps_with_a1(corners):
    taps = list(corners.values())
    random.Random(0).shuffle(taps)
    a1_index = taps.index(corners["bottom_left"])
    assert corners_from_taps(taps, a1_index) == corners


def test_wrong_number_of_taps_raises():
    with pytest.raises(ValueError):
        corners_from_taps([(0, 0), (1, 0), (1, 1)])


@pytest.mark.parametrize("k", [1, 2, 3])
def test_rotate_rows_matches_geometry(k):
    """Square s seen with the original corners is square perm[s] with rotated corners."""
    H = board_to_image_homography(OBLIQUE)
    H_rot = board_to_image_homography(rotate_corners(OBLIQUE, k))
    moved = rotate_rows(np.arange(64), k)  # moved[new_square] = old_square
    for new_sq in chess.SQUARES:
        old_poly = square_polygon(H, int(moved[new_sq]))
        new_poly = square_polygon(H_rot, new_sq)
        np.testing.assert_allclose(old_poly.mean(0), new_poly.mean(0), atol=1e-2)


def test_four_rotations_is_identity():
    rows = np.arange(64)
    assert (rotate_rows(rows, 4) == rows).all()


@pytest.mark.parametrize("board_fen", [chess.STARTING_BOARD_FEN, MIDDLEGAME_FEN])
def test_true_orientation_scores_highest(board_fen):
    labels = np.array(board_fen_to_labels(board_fen))
    scores = [orientation_score(rotate_rows(labels, k)) for k in range(4)]
    assert np.argmax(scores) == 0


def test_infer_orientation_finds_rotated_board():
    labels = np.array(board_fen_to_labels(chess.STARTING_BOARD_FEN))
    probs = np.eye(13)[labels]  # one-hot "perfect" probabilities
    rotated = rotate_rows(probs, 3)  # pretend a1 was tapped at the wrong corner
    k, _, confident = infer_orientation(rotated)
    assert (rotate_rows(rotated, k).argmax(1) == labels).all()
    assert confident


def test_is_legal_position():
    assert is_legal_position(chess.STARTING_BOARD_FEN)
    assert not is_legal_position("4k3/8/8/8/8/8/8/4KK2")  # two white kings


def confident_probs(board_fen: str, confidence: float = 0.98) -> np.ndarray:
    """Probabilities that pick each square's true class with `confidence`."""
    labels = board_fen_to_labels(board_fen)
    probs = np.full((64, 13), (1 - confidence) / 12)
    probs[np.arange(64), labels] = confidence
    return probs


def set_square(probs, square, best, best_p, second, second_p):
    """Give one square a chosen top-2 classes (rest share the leftovers)."""
    row = np.full(13, (1 - best_p - second_p) / 11)
    row[CLASSES.index(best)], row[CLASSES.index(second)] = best_p, second_p
    probs[square] = row


def test_clean_up_keeps_a_legal_board():
    labels, changes = clean_up(confident_probs(MIDDLEGAME_FEN))
    assert changes == []
    assert labels.tolist() == board_fen_to_labels(MIDDLEGAME_FEN)


def test_clean_up_extra_king_takes_next_best():
    probs = confident_probs(chess.STARTING_BOARD_FEN)
    set_square(probs, chess.D1, "K", 0.6, "Q", 0.35)  # queen misread as a king
    labels, changes = clean_up(probs)
    assert CLASSES[labels[chess.D1]] == "Q" and CLASSES[labels[chess.E1]] == "K"
    assert [(c.square, c.before, c.after) for c in changes] == [("d1", "K", "Q")]


def test_clean_up_pawn_on_last_rank():
    probs = confident_probs("4k3/8/8/8/8/8/8/4K3")
    set_square(probs, chess.A8, "P", 0.7, "Q", 0.2)
    labels, _ = clean_up(probs)
    assert CLASSES[labels[chess.A8]] == "Q"


def test_clean_up_restores_missing_king():
    probs = confident_probs("4k3/8/8/8/8/8/8/4K3")
    set_square(probs, chess.E8, "empty", 0.6, "k", 0.35)
    labels, changes = clean_up(probs)
    assert CLASSES[labels[chess.E8]] == "k"
    assert changes[0].reason == "missing k king"


def test_clean_up_too_many_pawns():
    probs = confident_probs("4k3/8/8/8/8/8/PPPPPPPP/4K3")
    set_square(probs, chess.C3, "P", 0.5, "empty", 0.45)  # a 9th, unsure pawn
    labels, _ = clean_up(probs)
    assert CLASSES[labels[chess.C3]] == "empty"
    assert (labels == CLASSES.index("P")).sum() == 8


def test_recognise_board_shapes_and_flags():
    """Untrained model on a blank image: only checks the plumbing."""
    torch.manual_seed(0)
    model = build_model(pretrained=False).eval()
    image = Image.new("RGB", (1000, 1000), "white")
    taps = list(FROM_WHITE.values())
    result = recognise_board(image, taps, model, torch.device("cpu"), a1_index=0)
    assert isinstance(result, BoardResult)
    assert result.probs.shape == (64, 13) and result.labels.shape == (64,)
    assert result.corners == FROM_WHITE
    assert result.orientation == "a1 tap"
    assert len(result.flagged) == 64  # an untrained model is unsure everywhere
