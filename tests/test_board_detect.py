import numpy as np
import pytest
import torch

from src.vision.board_detect import (
    build_board_model,
    corner_errors,
    corners_to_mask,
    fit_quad,
    refine_quad,
    sort_anticlockwise,
)

# A skewed board, like an oblique photo, at 512 px (anticlockwise on screen)
QUAD = np.array([[120.0, 420.0], [430.0, 380.0], [390.0, 110.0], [150.0, 140.0]])
TRUE = dict(
    zip(("bottom_left", "bottom_right", "top_right", "top_left"), map(tuple, QUAD))
)


def test_mask_covers_quad():
    mask = corners_to_mask(QUAD)
    assert mask[260, 270] == 1  # centre
    assert mask[10, 10] == 0 and mask[500, 500] == 0


def test_fit_quad_recovers_corners():
    quad = fit_quad(corners_to_mask(QUAD))
    assert corner_errors(quad, TRUE).max() < 1.0  # within 1% of board size


def test_fit_quad_ignores_a_bite_from_an_edge_piece():
    mask = corners_to_mask(QUAD)
    mask[370:400, 250:280] = 0  # a piece hiding part of the bottom edge
    quad = fit_quad(mask)
    assert corner_errors(quad, TRUE).max() < 1.0


def test_fit_quad_empty_mask_is_none():
    assert fit_quad(np.zeros((512, 512), dtype=np.uint8)) is None


def test_refine_beats_rough_on_noisy_edges():
    rng = np.random.default_rng(0)
    # Draw the mask 4x larger then shrink it: a soft, slightly jagged edge
    big = corners_to_mask(QUAD * 4, size=2048).astype(float)
    small = big.reshape(512, 4, 512, 4).mean(axis=(1, 3))
    mask = (small + rng.normal(0, 0.15, small.shape) > 0.5).astype(np.uint8)
    rough = fit_quad(mask)
    refined = refine_quad(mask, rough)
    assert corner_errors(refined, TRUE).max() < 0.5
    assert (
        corner_errors(refined, TRUE).mean() <= corner_errors(rough, TRUE).mean() + 0.05
    )


def test_corner_errors_handles_rotation():
    shifted = np.roll(QUAD, 2, axis=0)  # same quad, different starting corner
    assert corner_errors(shifted, TRUE) == pytest.approx(np.zeros(4), abs=1e-9)


def test_sort_anticlockwise_is_stable_under_shuffle():
    shuffled = QUAD[[2, 0, 3, 1]]
    ordered = sort_anticlockwise(shuffled)
    start = int(np.argmin(np.linalg.norm(ordered - QUAD[0], axis=1)))
    assert np.allclose(np.roll(ordered, -start, axis=0), QUAD)


def test_model_output_shape():
    model = build_board_model(pretrained_backbone=False).eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 512, 512))["out"]
    assert out.shape == (1, 1, 512, 512)


def test_letterbox_keeps_shape_and_offsets():
    from PIL import Image

    from src.vision.board_detect import letterbox

    image = Image.new("RGB", (1200, 800), "white")
    square, (ox, oy) = letterbox(image)
    assert square.size == (1200, 1200) and (ox, oy) == (0, 200)
    assert square.getpixel((600, 100)) == (0, 0, 0)  # padding
    assert square.getpixel((600 + ox // 2, 200 + 10)) == (255, 255, 255)  # photo
    square, offset = letterbox(Image.new("RGB", (500, 500)))
    assert square.size == (500, 500) and offset == (0, 0)


def test_letterbox_cache_coords_matches_letterbox():
    from src.vision.board_detect import SEG_SIZE, letterbox_cache_coords

    # a 1200x800 photo is padded to 1200x1200 with 200 px above and below
    out = letterbox_cache_coords([[0, 0], [1200, 800]], 1200, 800)
    assert np.allclose(
        out, [[0, 200 * SEG_SIZE / 1200], [SEG_SIZE, 1000 * SEG_SIZE / 1200]]
    )
    # square photos: plain scaling, as before
    assert np.allclose(letterbox_cache_coords([[3024, 0]], 3024, 3024), [[SEG_SIZE, 0]])
