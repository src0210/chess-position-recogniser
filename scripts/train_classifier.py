"""Fine-tune ResNet18 on the ChessReD2K square crops.

Each run gets its own folder models/runs/<timestamp>_<name>/ with config.json,
history.csv, best.pt (best val whole-board accuracy) and curves.png.

Usage (from the repo root):
    python scripts/train_classifier.py --name baseline
    python scripts/train_classifier.py --name smoke --epochs 1 --limit 2000
    python scripts/train_classifier.py --name resnet18_jitter --jitter-variants
"""

import argparse
import csv
import json
import random
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, not a window
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `src` imports work
from src.data.labels import CLASSES
from src.model import augment
from src.model.classifier import build_model, make_balanced_sampler
from src.model.dataset import SquareCropDataset
from src.model.metrics import compute_metrics
from src.model.train import pick_device, predict, train_one_epoch
from src.vision import squares

HISTORY_FIELDS = [
    "epoch",
    "lr",
    "train_loss",
    "train_acc",
    "val_square_acc",
    "val_occupancy_acc",
    "val_board_exact",
    "val_board_le1",
    "val_mean_wrong",
    "seconds",
]


def git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def plot_history(rows: list[dict], out: Path) -> None:
    epochs = [r["epoch"] for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epochs, [r["train_loss"] for r in rows], marker="o")
    ax1.set(title="Train loss (balanced, augmented)", xlabel="epoch")
    for key, label in [
        ("val_square_acc", "val square acc"),
        ("val_board_exact", "val board exact"),
        ("val_board_le1", "val board <=1 wrong"),
    ]:
        ax2.plot(epochs, [r[key] for r in rows], marker="o", label=label)
    ax2.set(title="Validation", xlabel="epoch", ylim=(0, 1))
    ax2.legend()
    fig.savefig(out, dpi=90, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="run")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--balance-power",
        type=float,
        default=1.0,
        help="1 = fully balanced classes, 0.5 = sqrt, 0 = off",
    )
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument(
        "--jitter-variants",
        action="store_true",
        help="train on random jittered-corner crop variants (make_square_crops --variants)",
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="use only the first N train/val crops (quick smoke test)",
    )
    args = parser.parse_args()

    seed_everything(args.seed)
    device = pick_device()
    run_dir = Path("models/runs") / f"{datetime.now():%Y%m%d_%H%M%S}_{args.name}"
    run_dir.mkdir(parents=True)
    config = {
        **vars(args),
        "device": str(device),
        "git_commit": git_commit(),
        "classes": CLASSES,
        "crop": {
            k: getattr(squares, k)
            for k in ("SIDE_MARGIN", "BOTTOM_MARGIN", "ASPECT", "CROP_SIZE")
        },
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"Run folder: {run_dir}  (device: {device})")

    train_tf = (
        augment.eval_transform() if args.no_augment else augment.train_transform()
    )
    train_ds = SquareCropDataset(
        "train", transform=train_tf, use_variants=args.jitter_variants
    )
    val_ds = SquareCropDataset("val", transform=augment.eval_transform())
    train_labels = train_ds.labels
    if args.limit:
        # Whole boards only (64 crops each), so board metrics still make sense
        n = args.limit // 64 * 64
        train_labels = train_ds.labels[:n]
        train_ds, val_ds = Subset(train_ds, range(n)), Subset(val_ds, range(n))

    sampler = make_balanced_sampler(train_labels, args.balance_power, seed=args.seed)
    drawn = Counter(train_labels[i] for i in list(sampler)[: 64 * 50])
    print(
        "Class mix in sampled batches:",
        {CLASSES[k]: v for k, v in sorted(drawn.items())},
    )

    loader_kw = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(train_ds, sampler=sampler, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

    model = build_model(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    # Cosine schedule: the learning rate glides from lr down to ~0 over all epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        lr = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch}/{args.epochs}  lr {lr:.2e}")
        train = train_one_epoch(model, train_loader, optimizer, device)
        scheduler.step()
        pred = predict(model, val_loader, device)
        m = compute_metrics(pred["y_true"], pred["y_pred"], pred["image_ids"])
        row = {
            "epoch": epoch,
            "lr": lr,
            "train_loss": train["loss"],
            "train_acc": train["accuracy"],
            "val_square_acc": m["square_accuracy"],
            "val_occupancy_acc": m["occupancy_accuracy"],
            "val_board_exact": m["board_exact"],
            "val_board_le1": m["board_at_most_1_wrong"],
            "val_mean_wrong": m["mean_wrong_per_board"],
            "seconds": round(time.time() - start),
        }
        history.append(row)
        print(
            f"  train loss {train['loss']:.4f} acc {train['accuracy']:.4f} | "
            f"val square {m['square_accuracy']:.4f} board exact {m['board_exact']:.3f} "
            f"<=1 wrong {m['board_at_most_1_wrong']:.3f} mean wrong "
            f"{m['mean_wrong_per_board']:.2f} | {row['seconds']}s"
        )

        with open(run_dir / "history.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
            writer.writeheader()
            writer.writerows(history)
        plot_history(history, run_dir / "curves.png")

        # Keep the best model by whole-board accuracy; ties go to per-square accuracy
        score = m["board_exact"] + 1e-3 * m["square_accuracy"]
        if score > best:
            best = score
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "val_metrics": {k: v for k, v in m.items() if k != "per_class"},
                },
                run_dir / "best.pt",
            )
            print(f"  saved best.pt (epoch {epoch})")

    print(
        f"Done. Best epoch: {max(history, key=lambda r: r['val_board_exact'])['epoch']}"
    )


if __name__ == "__main__":
    main()
