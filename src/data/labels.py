"""The 13 square classes, and conversions between board FENs and 64 labels.

Labels are indexed by python-chess square number: a1 = 0, b1 = 1, ..., h8 = 63.
"""

import chess

# Class id = index in this list. FEN symbols: uppercase = white.
CLASSES = ["empty", "P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]
EMPTY = 0
SYMBOL_TO_CLASS = {symbol: i for i, symbol in enumerate(CLASSES) if i != EMPTY}


def board_fen_to_labels(board_fen: str) -> list[int]:
    """'rnbqkbnr/pppppppp/8/...' -> 64 class ids (a1 first)."""
    board = chess.BaseBoard(board_fen)
    labels = [EMPTY] * 64
    for square, piece in board.piece_map().items():
        labels[square] = SYMBOL_TO_CLASS[piece.symbol()]
    return labels


def labels_to_board_fen(labels: list[int]) -> str:
    """64 class ids (a1 first) -> FEN placement string. Inverse of board_fen_to_labels."""
    if len(labels) != 64:
        raise ValueError(f"Expected 64 labels, got {len(labels)}")
    board = chess.BaseBoard.empty()
    for square, label in enumerate(labels):
        if label != EMPTY:
            board.set_piece_at(square, chess.Piece.from_symbol(CLASSES[label]))
    return board.board_fen()
