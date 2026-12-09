"""Evaluate a trained run on val or test: metrics, confusion matrix, error gallery.

Writes metrics_<split>.json, confusion_<split>.png and errors_<split>.png into the run folder.
Use val for all decisions; run test once at the end.

Usage (from the repo root):
    python scripts/evaluate_classifier.py --run models/runs/<run_folder> --split val
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import chess
import matplotlib

matplotlib.use("Agg")  # draw to files, not a window
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `src` imports work
from src.data.labels import CLASSES, labels_to_board_fen
from src.model.augment import eval_transform
from src.model.classifier import build_model
from src.model.dataset import SquareCropDataset
from src.model.metrics import compute_metrics
from src.model.train import pick_device, predict


def is_legal_position(board_fen: str) -> bool:
    """True if the placement is a legal position with either side to move."""
    return any(chess.Board(f"{board_fen} {side} - - 0 1").is_valid() for side in "wb")


def board_validity(pred: dict) -> float:
    """Fraction of predicted boards that python-chess accepts as legal."""
    boards = defaultdict(lambda: [0] * 64)
    for label, image_id, square in zip(
        pred["y_pred"], pred["image_ids"], pred["squares"]
    ):
        boards[image_id][chess.parse_square(square)] = int(label)
    return float(
        np.mean([is_legal_position(labels_to_board_fen(b)) for b in boards.values()])
    )


def plot_confusion(cm: np.ndarray, out: Path, title: str) -> None:
    """Row-normalised (each row = a true class sums to 1), raw counts written in cells."""
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for t in range(len(CLASSES)):
        for p in range(len(CLASSES)):
            if cm[t, p]:
                ax.text(
                    p,
                    t,
                    cm[t, p],
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if norm[t, p] > 0.5 else "black",
                )
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set(xlabel="predicted", ylabel="true", title=title)
    fig.savefig(out, dpi=90, bbox_inches="tight")
    plt.close(fig)


def plot_errors(pred: dict, ds: SquareCropDataset, out: Path, n: int = 48) -> None:
    """The n mistakes the model was most confident about."""
    wrong = np.flatnonzero(pred["y_true"] != pred["y_pred"])
    worst = wrong[np.argsort(-pred["confidence"][wrong])][:n]
    cols = 12
    rows = max(1, int(np.ceil(len(worst) / cols)))
    fig, axes = plt.subplots(
        rows, cols, figsize=(cols * 1.1, rows * 2.1), squeeze=False
    )
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, worst):
        ax.imshow(Image.open(ds.root / ds.rows[i]["path"]))
        ax.set_title(
            f"{pred['squares'][i]} {CLASSES[pred['y_true'][i]]}->"
            f"{CLASSES[pred['y_pred'][i]]}\n{pred['confidence'][i]:.2f} "
            f"#{pred['image_ids'][i]}",
            fontsize=6,
        )
    fig.suptitle(
        "Most confident mistakes: square true->predicted, confidence, image id"
    )
    fig.savefig(out, dpi=90, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    device = pick_device()
    checkpoint = torch.load(args.run / "best.pt", map_location="cpu")
    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["model"])
    model.to(device)

    ds = SquareCropDataset(args.split, transform=eval_transform())
    loader = DataLoader(ds, batch_size=256, num_workers=args.workers)
    pred = predict(model, loader, device)

    m = compute_metrics(pred["y_true"], pred["y_pred"], pred["image_ids"])
    m["legal_position_fraction"] = board_validity(pred)
    m["checkpoint_epoch"] = checkpoint["epoch"]
    (args.run / f"metrics_{args.split}.json").write_text(json.dumps(m, indent=2))

    title = f"{args.run.name} - {args.split} (epoch {checkpoint['epoch']})"
    plot_confusion(
        np.array(m["confusion_matrix"]), args.run / f"confusion_{args.split}.png", title
    )
    plot_errors(pred, ds, args.run / f"errors_{args.split}.png")

    print(
        f"{args.split}: {m['n_boards']} boards, checkpoint epoch {checkpoint['epoch']}"
    )
    for key in (
        "square_accuracy",
        "occupancy_accuracy",
        "board_exact",
        "board_at_most_1_wrong",
        "mean_wrong_per_board",
        "legal_position_fraction",
    ):
        print(f"  {key:26s} {m[key]:.4f}")
    print(f"  {'class':6s} {'prec':>6s} {'recall':>6s} {'f1':>6s} {'support':>8s}")
    for name, c in m["per_class"].items():
        print(
            f"  {name:6s} {c['precision']:6.3f} {c['recall']:6.3f} {c['f1']:6.3f} {c['support']:8d}"
        )
    print(f"Saved metrics, confusion and error gallery to {args.run}")


if __name__ == "__main__":
    main()
