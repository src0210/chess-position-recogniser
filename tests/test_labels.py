import chess
import pytest

from src.data.labels import (
    CLASSES,
    EMPTY,
    board_fen_to_labels,
    labels_to_board_fen,
)


def test_thirteen_classes():
    assert len(CLASSES) == 13
    assert CLASSES[EMPTY] == "empty"


def test_start_position_labels():
    labels = board_fen_to_labels(chess.STARTING_BOARD_FEN)
    assert len(labels) == 64
    assert CLASSES[labels[chess.A1]] == "R"
    assert CLASSES[labels[chess.E8]] == "k"
    assert labels[chess.E4] == EMPTY
    assert labels.count(EMPTY) == 32


KINGS_ONLY_FEN = "4k3/8/8/8/8/8/8/4K3"
MIDDLEGAME_FEN = "8/3q2pk/2p2p1p/1p1p4/3P4/P3QPBP/6PK/1b6"  # from ChessReD G056


@pytest.mark.parametrize(
    "board_fen", [chess.STARTING_BOARD_FEN, KINGS_ONLY_FEN, MIDDLEGAME_FEN]
)
def test_round_trip(board_fen):
    assert labels_to_board_fen(board_fen_to_labels(board_fen)) == board_fen


def test_wrong_length_raises():
    with pytest.raises(ValueError):
        labels_to_board_fen([EMPTY] * 63)
