"""Locate the 64 squares in a photo from the 4 board corners, and crop each one.

Board coordinates are in units of squares, with White at the bottom:
a1's outer corner = (0, 0), h1 = (8, 0), h8 = (8, 8), a8 = (0, 8).
A homography (3x3 perspective transform) maps these to image pixels.

Crops are taken from the original photo, not a warped board, and extend upward
so tall pieces (kings are ~2 squares tall in the photo) aren't cut off.
"""

import math
import random

import chess
import cv2
import numpy as np
from PIL import Image

# Corner name (White's view) -> board coordinates
BOARD_CORNERS = {
    "bottom_left": (0.0, 0.0),  # a1
    "bottom_right": (8.0, 0.0),  # h1
    "top_right": (8.0, 8.0),  # h8
    "top_left": (0.0, 8.0),  # a8
}

# Crop box, as fractions of the square's width in the photo. Tuned visually.
SIDE_MARGIN = 0.15  # added on the left and on the right
BOTTOM_MARGIN = 0.15  # below the square's lowest point
ASPECT = 5 / 3  # crop height / width; height sets how much room is above the square
CROP_SIZE = (96, 160)  # (width, height) of saved crops: same 3:5 ratio


def board_to_image_homography(corners: dict[str, tuple[float, float]]) -> np.ndarray:
    """3x3 matrix mapping board coordinates to image pixels."""
    src = np.array([BOARD_CORNERS[name] for name in BOARD_CORNERS], dtype=np.float32)
    dst = np.array([corners[name] for name in BOARD_CORNERS], dtype=np.float32)
    return cv2.getPerspectiveTransform(src, dst)


def square_polygon(H: np.ndarray, square: chess.Square) -> np.ndarray:
    """The square's 4 corners in the photo, shape (4, 2)."""
    f, r = chess.square_file(square), chess.square_rank(square)
    board_pts = np.array([[f, r], [f + 1, r], [f + 1, r + 1], [f, r + 1]], np.float32)
    # cv2.perspectiveTransform wants shape (N, 1, 2)
    return cv2.perspectiveTransform(board_pts[:, None, :], H)[:, 0, :]


def crop_box(polygon: np.ndarray) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) pixel box around a square, extended upward.

    May go outside the photo: PIL fills those parts with black, which keeps every
    crop at the same aspect ratio.
    """
    x_min, y_min = polygon.min(axis=0)
    x_max, y_max = polygon.max(axis=0)
    bottom = y_max + BOTTOM_MARGIN * (x_max - x_min)
    # Normally the width sets the height; but a square that looks tall in the photo
    # still gets room above it (then the crop is widened to keep the aspect ratio).
    height = max(
        (x_max - x_min) * (1 + 2 * SIDE_MARGIN) * ASPECT, 1.5 * (bottom - y_min)
    )
    width = height / ASPECT
    left = (x_min + x_max) / 2 - width / 2
    return round(left), round(bottom - height), round(left + width), round(bottom)


def crop_squares(
    image: Image.Image,
    corners: dict[str, tuple[float, float]],
    size: tuple[int, int] = CROP_SIZE,
) -> dict[chess.Square, Image.Image]:
    """All 64 crops, keyed by python-chess square (a1 = 0 ... h8 = 63)."""
    H = board_to_image_homography(corners)
    return {
        sq: image.crop(crop_box(square_polygon(H, sq))).resize(
            size, Image.Resampling.BILINEAR
        )
        for sq in chess.SQUARES
    }


def board_size(corners: dict[str, tuple[float, float]]) -> float:
    """Mean side length of the corner quad, in pixels."""
    pts = [corners[name] for name in BOARD_CORNERS]
    return float(np.mean([math.dist(pts[i], pts[(i + 1) % 4]) for i in range(4)]))


def jitter_corners(
    corners: dict[str, tuple[float, float]],
    max_percent: float,
    rng: random.Random,
    fixed: bool = False,
) -> dict[str, tuple[float, float]]:
    """Move each corner in a random direction, like an imprecise tap.

    The distance is up to max_percent % of the board size (uniformly random),
    or exactly that much with fixed=True (used by the jitter experiment).
    """
    max_px = board_size(corners) * max_percent / 100
    out = {}
    for name, (x, y) in corners.items():
        angle = rng.uniform(0, 2 * math.pi)
        radius = max_px if fixed else rng.uniform(0, max_px)
        out[name] = (x + radius * math.cos(angle), y + radius * math.sin(angle))
    return out
