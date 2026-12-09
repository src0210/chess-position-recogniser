import numpy as np
import pytest

from src.data.labels import CLASSES, EMPTY
from src.model.metrics import compute_metrics, confusion_matrix

WK, BQ = CLASSES.index("K"), CLASSES.index("q")


def two_boards():
    """Board 1 is predicted perfectly; board 2 has one king predicted as a queen."""
    y_true = np.full(128, EMPTY)
    y_true[[4, 64 + 4]] = WK
    y_pred = y_true.copy()
    y_pred[64 + 4] = BQ
    image_ids = np.repeat([1, 2], 64)
    return y_true, y_pred, image_ids


def test_board_metrics():
    m = compute_metrics(*two_boards())
    assert m["n_boards"] == 2
    assert m["board_exact"] == 0.5
    assert m["board_at_most_1_wrong"] == 1.0
    assert m["mean_wrong_per_board"] == 0.5
    assert m["square_accuracy"] == pytest.approx(127 / 128)
    assert m["occupancy_accuracy"] == 1.0  # K vs q is still "occupied"


def test_per_class():
    m = compute_metrics(*two_boards())
    assert m["per_class"]["K"]["recall"] == 0.5
    assert m["per_class"]["K"]["precision"] == 1.0
    assert m["per_class"]["q"]["precision"] == 0.0
    assert m["per_class"]["empty"]["f1"] == 1.0


def test_confusion_matrix_counts():
    cm = confusion_matrix([0, 0, 6, 6], [0, 6, 6, 11])
    assert cm[0, 0] == 1 and cm[0, 6] == 1 and cm[6, 6] == 1 and cm[6, 11] == 1
    assert cm.sum() == 4
