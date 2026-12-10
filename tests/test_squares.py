import math
import random

import chess
import numpy as np
import pytest
from PIL import Image

from src.vision.squares import (
    ASPECT,
    CROP_SIZE,
    board_size,
    board_to_image_homography,
    crop_box,
    crop_squares,
    jitter_corners,
    square_polygon,
)

# Fake top-down photo: an 800 px board with its a1 corner at pixel (100, 900).
# Image y points down, so rank 8 is at the top (small y).
TOP_DOWN = {
    "bottom_left": (100.0, 900.0),
    "bottom_right": (900.0, 900.0),
    "top_right": (900.0, 100.0),
    "top_left": (100.0, 100.0),
}

# Photo taken from Black's side: the board appears rotated 180 degrees.
FROM_BLACK = {
    "bottom_left": (900.0, 100.0),
    "bottom_right": (100.0, 100.0),
    "top_right": (100.0, 900.0),
    "top_left": (900.0, 900.0),
}


def test_corners_map_back_onto_themselves():
    H = board_to_image_homography(TOP_DOWN)
    a1 = square_polygon(H, chess.A1)
    h8 = square_polygon(H, chess.H8)
    np.testing.assert_allclose(a1[0], TOP_DOWN["bottom_left"], atol=1e-3)
    np.testing.assert_allclose(h8[2], TOP_DOWN["top_right"], atol=1e-3)


def test_a1_is_bottom_left_cell_top_down():
    polygon = square_polygon(board_to_image_homography(TOP_DOWN), chess.A1)
    np.testing.assert_allclose(polygon.min(axis=0), [100, 800], atol=1e-3)
    np.testing.assert_allclose(polygon.max(axis=0), [200, 900], atol=1e-3)


def test_a1_is_top_right_cell_from_black_side():
    polygon = square_polygon(board_to_image_homography(FROM_BLACK), chess.A1)
    np.testing.assert_allclose(polygon.min(axis=0), [800, 100], atol=1e-3)
    np.testing.assert_allclose(polygon.max(axis=0), [900, 200], atol=1e-3)


@pytest.mark.parametrize("square", [chess.A1, chess.E4, chess.H8])
def test_crop_box_contains_square_and_keeps_aspect(square):
    polygon = square_polygon(board_to_image_homography(TOP_DOWN), square)
    left, top, right, bottom = crop_box(polygon)
    assert left <= polygon[:, 0].min() and right >= polygon[:, 0].max()
    assert top <= polygon[:, 1].min() and bottom >= polygon[:, 1].max()
    assert (bottom - top) / (right - left) == pytest.approx(ASPECT, rel=0.02)


def test_crop_squares_gives_64_fixed_size_crops():
    image = Image.new("RGB", (1000, 1000), "white")
    crops = crop_squares(image, TOP_DOWN)
    assert sorted(crops) == list(chess.SQUARES)
    assert all(c.size == CROP_SIZE for c in crops.values())


def test_crop_outside_photo_is_padded_black():
    # h8 is at the top edge, so its upward extension leaves the photo
    image = Image.new("RGB", (1000, 1000), "white")
    h8 = crop_squares(image, TOP_DOWN)[chess.H8]
    assert h8.getpixel((CROP_SIZE[0] // 2, 0)) == (0, 0, 0)
    assert h8.getpixel((CROP_SIZE[0] // 2, CROP_SIZE[1] - 5)) == (255, 255, 255)


def test_board_size_of_square_quad():
    assert board_size(TOP_DOWN) == pytest.approx(800)


@pytest.mark.parametrize("seed", range(5))
def test_jitter_stays_within_max(seed):
    moved = jitter_corners(TOP_DOWN, 2.0, random.Random(seed))
    for name, (x, y) in moved.items():
        assert math.dist((x, y), TOP_DOWN[name]) <= 0.02 * 800 + 1e-9


def test_fixed_jitter_moves_exact_distance():
    moved = jitter_corners(TOP_DOWN, 2.0, random.Random(0), fixed=True)
    for name, point in moved.items():
        assert math.dist(point, TOP_DOWN[name]) == pytest.approx(16)


def test_zero_jitter_is_identity():
    moved = jitter_corners(TOP_DOWN, 0.0, random.Random(0))
    for name, point in moved.items():
        assert point == pytest.approx(TOP_DOWN[name])
