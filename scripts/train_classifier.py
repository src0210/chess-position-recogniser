"""Fine-tune ResNet18 on the ChessReD2K square crops.

Each run gets its own folder models/runs/<timestamp>_<name>/ with config.json,
history.csv, best.pt (best val whole-board accuracy) and curves.png.

Usage (from the repo root):
    python scripts/train_classifier.py --name baseline
    python scripts/train_classifier.py --name smoke --epochs 1 --limit 2000
    python scripts/train_classifier.py --name resnet18_jitter --jitter-variants
    # multi-set: fixed draws per epoch, warm start, stopping rules
    python scripts/train_classifier.py --name multiset --jitter-variants \
        --sources chessred2k chessred_pseudo chesscog --samples-per-epoch 100000 \
        --init models/runs/20261210_102112_resnet18_jitter/best.pt --epochs 15 \
        --target 0.95 --soft-target 0.90 --patience 3 --max-hours 2.5 --workers 4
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
from src.data.sources import SET_OF, SOURCES
from src.model import augment
from src.model.classifier import build_model, make_balanced_sampler
from src.model.dataset import multi_source_dataset
from src.model.metrics import compute_metrics
from src.model.stopping import EarlyStopper
from src.model.train import pick_device, predict, train_one_epoch
from src.vision import squares

PER_SET_FIELDS = [
    "square_acc",
    "occupancy_acc",
    "board_exact",
    "board_le1",
    "mean_wrong",
]


def history_fields(set_names: list[str]) -> list[str]:
    per_set = [f"{n}_{k}" for n in set_names for k in PER_SET_FIELDS]
    return ["epoch", "lr", "train_loss", "train_acc", *per_set, "score", "seconds"]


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


def plot_history(rows: list[dict], set_names: list[str], out: Path) -> None:
    epochs = [r["epoch"] for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epochs, [r["train_loss"] for r in rows], marker="o")
    ax1.set(title="Train loss (balanced, augmented)", xlabel="epoch")
    for name in set_names:
        for key, style in [("board_exact", "-"), ("square_acc", ":")]:
            ax2.plot(
                epochs,
                [r[f"{name}_{key}"] for r in rows],
                style,
                marker="o",
                label=f"{name} val {key.replace('_', ' ')}",
            )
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
    parser.add_argument("--sources", nargs="+", default=["chessred2k"], choices=SOURCES)
    parser.add_argument(
        "--samples-per-epoch",
        type=int,
        default=0,
        help="crops drawn per epoch (0 = one per train crop); sets get equal shares",
    )
    parser.add_argument("--init", type=Path, help="warm start from this checkpoint")
    # Stopping rules (src/model/stopping.py); --epochs is the max
    parser.add_argument("--target", type=float, help="stop: every val set >= this")
    parser.add_argument("--soft-target", type=float, help="then <= --extra-epochs more")
    parser.add_argument("--extra-epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, help="epochs without improvement")
    parser.add_argument("--max-hours", type=float)
    parser.add_argument(
        "--min-epochs", type=int, default=0, help="no patience stop before"
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="continue this run folder from last.pt (pass the same other flags)",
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
    if args.resume:
        run_dir = args.resume
    else:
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
    config = json.loads(json.dumps(config, default=str))  # Paths -> text: safe to load
    config_name = "config_resume.json" if args.resume else "config.json"
    (run_dir / config_name).write_text(json.dumps(config, indent=2, default=str))
    print(f"Run folder: {run_dir}  (device: {device})")

    train_tf = (
        augment.eval_transform() if args.no_augment else augment.train_transform()
    )
    train_ds = multi_source_dataset(
        "train", args.sources, train_tf, use_variants=args.jitter_variants
    )
    train_labels, train_groups = train_ds.labels, train_ds.set_names
    # One val set per physical chess set (sources without val crops are skipped)
    set_names = sorted({SET_OF[src] for src in args.sources})
    val_sets = {}
    for name in set_names:
        try:
            val_sets[name] = multi_source_dataset(
                "val",
                [src for src in args.sources if SET_OF[src] == name],
                augment.eval_transform(),
            )
        except ValueError:
            print(f"  (no val crops for {name})")
    set_names = list(val_sets)
    if args.limit:
        # Whole boards only (64 crops each), so board metrics still make sense
        n = args.limit // 64 * 64
        train_labels, train_groups = train_labels[:n], train_groups[:n]
        train_ds = Subset(train_ds, range(n))
        val_sets = {k: Subset(v, range(min(n, len(v)))) for k, v in val_sets.items()}
    print(
        f"Train crops: {len(train_labels)} "
        f"({dict(Counter(train_groups))}); val sets: "
        f"{ {k: len(v) // 64 for k, v in val_sets.items()} } boards"
    )

    sampler = make_balanced_sampler(
        train_labels,
        args.balance_power,
        seed=args.seed,
        groups=train_groups if len(set(train_groups)) > 1 else None,
        num_samples=args.samples_per_epoch or None,
    )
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
    val_loaders = {
        k: DataLoader(v, shuffle=False, **loader_kw) for k, v in val_sets.items()
    }

    model = build_model(pretrained=True).to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device)["model"])
        print(f"Warm start from {args.init}")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    # Cosine schedule: the learning rate glides from lr down to ~0 over all epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    stopper = EarlyStopper(
        target=args.target,
        soft_target=args.soft_target,
        extra_epochs=args.extra_epochs,
        patience=args.patience,
        min_epochs=args.min_epochs,
        max_epochs=args.epochs,
        max_hours=args.max_hours,
    )
    fields = history_fields(set_names)
    history, best, reason = [], -1.0, None
    if args.resume:
        # Pick up where the run stopped: weights (+ optimizer if saved), history,
        # learning-rate schedule position, stopping counters and time used
        last = torch.load(run_dir / "last.pt", map_location=device)
        model.load_state_dict(last["model"])
        if "optimizer" in last:
            optimizer.load_state_dict(last["optimizer"])
        with open(run_dir / "history.csv", newline="") as f:
            history = [
                {k: float(v) if k != "epoch" else int(v) for k, v in r.items()}
                for r in csv.DictReader(f)
            ]
        for r in history:
            scheduler.step()
            stopper.update([r[f"{n}_board_exact"] for n in set_names])
        stopper.start -= sum(r["seconds"] for r in history)
        best = max(r["score"] for r in history)
        print(f"Resumed after epoch {len(history)} (best so far {best:.4f})")
    for epoch in range(len(history) + 1, args.epochs + 1):
        start = time.time()
        lr = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch}/{args.epochs}  lr {lr:.2e}")
        train = train_one_epoch(model, train_loader, optimizer, device)
        scheduler.step()
        row = {
            "epoch": epoch,
            "lr": lr,
            "train_loss": train["loss"],
            "train_acc": train["accuracy"],
        }
        metrics = {}
        for name, loader in val_loaders.items():
            pred = predict(model, loader, device)
            m = compute_metrics(pred["y_true"], pred["y_pred"], pred["image_ids"])
            metrics[name] = m
            row |= {
                f"{name}_square_acc": m["square_accuracy"],
                f"{name}_occupancy_acc": m["occupancy_accuracy"],
                f"{name}_board_exact": m["board_exact"],
                f"{name}_board_le1": m["board_at_most_1_wrong"],
                f"{name}_mean_wrong": m["mean_wrong_per_board"],
            }
        board_scores = [metrics[n]["board_exact"] for n in set_names]
        # Best model: mean whole-board accuracy over sets; ties -> square accuracy
        score = EarlyStopper.combined(board_scores) + 1e-3 * EarlyStopper.combined(
            [metrics[n]["square_accuracy"] for n in set_names]
        )
        row |= {"score": score, "seconds": round(time.time() - start)}
        history.append(row)
        reason = stopper.update(board_scores)
        per_set = " | ".join(
            f"{n}: board {metrics[n]['board_exact']:.3f} "
            f"square {metrics[n]['square_accuracy']:.4f}"
            for n in set_names
        )
        print(
            f"  train loss {train['loss']:.4f} acc {train['accuracy']:.4f} | "
            f"{per_set} | {row['seconds']}s, {stopper.hours():.2f} h so far, "
            f"<= {stopper.eta_hours(args.epochs - epoch):.2f} h left"
        )

        with open(run_dir / "history.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(history)
        plot_history(history, set_names, run_dir / "curves.png")

        checkpoint = {
            "model": model.state_dict(),
            "config": config,
            "epoch": epoch,
            "optimizer": optimizer.state_dict(),  # for an exact --resume
            "val_metrics": {
                n: {k: v for k, v in m.items() if k != "per_class"}
                for n, m in metrics.items()
            },
        }
        torch.save(checkpoint, run_dir / "last.pt")  # stopping early loses nothing
        if score > best:
            best = score
            torch.save(checkpoint, run_dir / "best.pt")
            print(f"  saved best.pt (epoch {epoch})")
        if reason:
            print(f"Stopping: {reason}")
            break

    best_row = max(history, key=lambda r: r["score"])
    summary = {
        "stop_reason": reason or "all epochs done",
        "epochs_run": len(history),
        "hours": round(stopper.hours(), 3),
        "best_epoch": best_row["epoch"],
        "best": {k: v for k, v in best_row.items() if k.endswith("board_exact")},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("Done.", json.dumps(summary))


if __name__ == "__main__":
    main()
