import json
from pathlib import Path

import chess
import pytest

from src.data.chessred import load_chessred, pieces_to_board_fen

REAL_ROOT = Path("data/raw/chessred")

# Only the two kings: white on e1 (category 5), black on e8 (category 11)
KINGS_ONLY = [("e1", 5), ("e8", 11)]

CORNERS = {
    "top_left": [10.0, 20.0],
    "top_right": [30.0, 20.0],
    "bottom_right": [30.0, 40.0],
    "bottom_left": [10.0, 40.0],
}


def start_position_pieces() -> list[tuple[str, int]]:
    """Start position as ChessReD-style (square, category_id) pairs."""
    symbol_to_category = {s: i for i, s in enumerate("PRNBQKprnbqk")}
    board = chess.Board()
    return [
        (chess.square_name(sq), symbol_to_category[piece.symbol()])
        for sq, piece in board.piece_map().items()
    ]


@pytest.fixture
def fake_root(tmp_path: Path) -> Path:
    """A tiny annotations.json: 3 images, image 0 is in the 2K subset."""
    data = {
        "images": [
            {
                "id": i,
                "file_name": f"G00{i}_IMG000.jpg",
                "path": f"images/{i}/G00{i}_IMG000.jpg",
                "camera": "Test phone",
                "game_id": i,
                "move_id": 0,
            }
            for i in range(3)
        ],
        "annotations": {
            "pieces": [
                {"image_id": i, "chessboard_position": sq, "category_id": cat}
                for i in range(3)
                for sq, cat in KINGS_ONLY
            ],
            "corners": [{"image_id": 0, "corners": CORNERS}],
        },
        "splits": {
            "train": {"image_ids": [0, 1]},
            "val": {"image_ids": [2]},
            "test": {"image_ids": []},
            "chessred2k": {
                "train": {"image_ids": [0]},
                "val": {"image_ids": []},
                "test": {"image_ids": []},
            },
        },
    }
    (tmp_path / "annotations.json").write_text(json.dumps(data))
    return tmp_path


def test_start_position_fen():
    assert pieces_to_board_fen(start_position_pieces()) == chess.STARTING_BOARD_FEN


def test_kings_only_fen():
    assert pieces_to_board_fen(KINGS_ONLY) == "4k3/8/8/8/8/8/8/4K3"


def test_two_pieces_on_one_square_raises():
    with pytest.raises(ValueError, match="Two pieces on e4"):
        pieces_to_board_fen(KINGS_ONLY + [("e4", 0), ("e4", 6)])


def test_missing_king_raises():
    with pytest.raises(ValueError, match="black king"):
        pieces_to_board_fen([("e1", 5)])


def test_split_filtering(fake_root):
    assert [s.image_id for s in load_chessred(fake_root, "train")] == [0, 1]
    assert [s.image_id for s in load_chessred(fake_root, "val")] == [2]
    assert load_chessred(fake_root, "test") == []


def test_sample_fields(fake_root):
    sample = load_chessred(fake_root, "val")[0]
    assert sample.image_path == fake_root / "images/2/G002_IMG000.jpg"
    assert sample.board_fen == "4k3/8/8/8/8/8/8/4K3"
    assert sample.camera == "Test phone"


def test_only_2k_images_have_corners(fake_root):
    two_k = load_chessred(fake_root, "train", subset="2k")
    assert [s.image_id for s in two_k] == [0]
    assert two_k[0].corners["bottom_left"] == (10.0, 40.0)
    assert load_chessred(fake_root, "train")[1].corners is None


@pytest.mark.skipif(
    not (REAL_ROOT / "annotations.json").exists(), reason="ChessReD not downloaded"
)
def test_real_split_sizes():
    sizes = {s: len(load_chessred(REAL_ROOT, s)) for s in ("train", "val", "test")}
    assert sizes == {"train": 6479, "val": 2192, "test": 2129}
    two_k = load_chessred(REAL_ROOT, "train", subset="2k")
    assert len(two_k) == 1442
    assert all(s.corners is not None for s in two_k)


def test_extra_corners_fill_only_unlabelled_photos(fake_root):
    pseudo = {k: (1.0, 2.0) for k in CORNERS}
    samples = load_chessred(fake_root, "train", extra_corners={0: pseudo, 1: pseudo})
    labelled, unlabelled = samples
    assert labelled.corners["bottom_left"] == (10.0, 40.0)  # label kept
    assert labelled.corners_source == "label"
    assert unlabelled.corners["bottom_left"] == (1.0, 2.0)
    assert unlabelled.corners_source == "pseudo"
    # photo 2 isn't listed, so it stays without corners
    assert load_chessred(fake_root, "val", extra_corners={0: pseudo})[0].corners is None


def test_default_has_no_pseudo_corners(fake_root):
    sources = [s.corners_source for s in load_chessred(fake_root, "train")]
    assert sources == ["label", None]
