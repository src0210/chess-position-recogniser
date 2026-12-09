"""Square-level and board-level metrics. Plain numpy, no torch.

Inputs are flat arrays with one entry per square crop: true label, predicted
label, and the image_id of the board the crop came from.
"""

from collections import defaultdict

import numpy as np

from src.data.labels import CLASSES, EMPTY


def confusion_matrix(y_true, y_pred, n_classes: int = len(CLASSES)) -> np.ndarray:
    """cm[t, p] = number of squares with true class t predicted as p."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def per_class(cm: np.ndarray) -> dict[str, dict[str, float]]:
    """Precision, recall, F1 and support per class from a confusion matrix."""
    out = {}
    for i, name in enumerate(CLASSES):
        tp = cm[i, i]
        predicted, actual = cm[:, i].sum(), cm[i, :].sum()
        precision = tp / predicted if predicted else 0.0
        recall = tp / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
        out[name] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(actual),
        }
    return out


def board_errors(y_true, y_pred, image_ids) -> np.ndarray:
    """Number of wrong squares on each board."""
    wrong = defaultdict(int)
    for t, p, board in zip(y_true, y_pred, image_ids):
        wrong[board] += int(t != p)
    return np.array(list(wrong.values()))


def compute_metrics(y_true, y_pred, image_ids) -> dict:
    """All headline metrics. The board ones match the ChessReD paper's."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    errors = board_errors(y_true, y_pred, image_ids)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "square_accuracy": float((y_true == y_pred).mean()),
        # Empty vs occupied only: separates "where" mistakes from "which piece"
        "occupancy_accuracy": float(((y_true == EMPTY) == (y_pred == EMPTY)).mean()),
        "board_exact": float((errors == 0).mean()),
        "board_at_most_1_wrong": float((errors <= 1).mean()),
        "mean_wrong_per_board": float(errors.mean()),
        "n_boards": len(errors),
        "per_class": per_class(cm),
        "confusion_matrix": cm.tolist(),
    }
