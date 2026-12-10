"""Train the board-corner detector (playing-area segmentation).

Each epoch is scored on val by corner error (% of board size) after fitting and
refining a quad: the thing the app actually needs. The best checkpoint goes to
models/board_runs/<timestamp>_<name>/best.pt.

Usage (from the repo root):
    python scripts/train_board_detector.py --name lraspp
    python scripts/train_board_detector.py --name smoke --epochs 1 --limit 32
    # multi-set: fixed draws per epoch, warm start, stopping rules
    python scripts/train_board_detector.py --name multiset \
        --sources chessred2k chessred_pseudo chesscog --samples-per-epoch 2000 \
        --init models/board_runs/20261210_125417_lraspp/best.pt --epochs 25 \
        --target 0.95 --soft-target 0.90 --patience 4 --max-hours 2
"""

import argparse
import csv
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `src` imports work
from src.data.sources import SOURCES
from src.model.classifier import make_balanced_sampler
from src.model.stopping import EarlyStopper
from src.model.train import pick_device
from src.vision.board_detect import (
    CORNER_ORDER,
    BoardSegDataset,
    build_board_model,
    corner_errors,
    fit_quad,
    refine_quad,
    seg_loss,
)


@torch.no_grad()
def evaluate(model, loader, ds: BoardSegDataset, device) -> dict:
    """Corner errors on val (rough fit and refined), plus mask IoU."""
    model.eval()
    worst_rough, worst_refined, ious, failures = [], [], [], 0
    for images, masks, idx in loader:
        probs = model(images.to(device))["out"].sigmoid().cpu().numpy()[:, 0]
        for prob, mask, i in zip(probs, masks.numpy()[:, 0], idx.tolist()):
            pred = prob > 0.5
            union = (pred | (mask > 0)).sum()
            ious.append((pred & (mask > 0)).sum() / max(union, 1))
            truth = dict(zip(CORNER_ORDER, map(tuple, ds.quads[i])))
            rough = fit_quad(pred.astype(np.uint8))
            if rough is None:
                failures += 1
                worst_rough.append(100.0)
                worst_refined.append(100.0)
                continue
            worst_rough.append(corner_errors(rough, truth).max())
            refined = refine_quad(pred.astype(np.uint8), rough)
            worst_refined.append(corner_errors(refined, truth).max())
    worst_rough, worst_refined = np.array(worst_rough), np.array(worst_refined)
    return {
        "iou": float(np.mean(ious)),
        "failures": failures,
        # "worst corner" per photo: every corner must be good for the board to be
        "median_worst_rough": float(np.median(worst_rough)),
        "median_worst_refined": float(np.median(worst_refined)),
        "within_1pct_refined": float((worst_refined <= 1).mean()),
        "within_2pct_refined": float((worst_refined <= 2).mean()),
        "within_2pct_rough": float((worst_rough <= 2).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="run")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)  # 16 swaps on an 8 GB Mac
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="quick smoke test")
    parser.add_argument("--sources", nargs="+", default=["chessred2k"], choices=SOURCES)
    parser.add_argument(
        "--samples-per-epoch",
        type=int,
        default=0,
        help="photos drawn per epoch (0 = all once); sets get equal shares",
    )
    parser.add_argument("--init", type=Path, help="warm start from this checkpoint")
    # Stopping rules on 'every corner within 1%' per val set; --epochs is the max
    parser.add_argument("--target", type=float)
    parser.add_argument("--soft-target", type=float)
    parser.add_argument("--extra-epochs", type=int, default=10)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--max-hours", type=float)
    parser.add_argument(
        "--min-epochs", type=int, default=0, help="no patience stop before"
    )
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device()
    run_dir = Path("models/board_runs") / f"{datetime.now():%Y%m%d_%H%M%S}_{args.name}"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(
        json.dumps({**vars(args), "device": str(device)}, indent=2, default=str)
    )
    print(f"Run folder: {run_dir}  (device: {device})")

    train_ds = BoardSegDataset("train", tuple(args.sources), augment=True)
    val_ds = BoardSegDataset("val", tuple(args.sources))
    train_idx = list(range(args.limit or len(train_ds)))
    groups = [train_ds.set_names[i] for i in train_idx]
    # One val subset per chess set (indices into val_ds, as evaluate() expects)
    val_parts = {}
    for name in sorted(set(val_ds.set_names)):
        idx = [i for i, n in enumerate(val_ds.set_names) if n == name]
        val_parts[name] = Subset(val_ds, idx[: args.limit] if args.limit else idx)
    print(
        f"Train photos: {len(train_idx)} ({ {n: groups.count(n) for n in set(groups)} }), "
        f"val: { {k: len(v) for k, v in val_parts.items()} }"
    )
    sampler = make_balanced_sampler(
        [0] * len(train_idx),  # one "class": only the chess-set shares matter
        power=0,
        seed=args.seed,
        groups=groups if len(set(groups)) > 1 else None,
        num_samples=args.samples_per_epoch or None,
    )
    loader_kw = {"num_workers": args.workers, "persistent_workers": args.workers > 0}
    train_loader = DataLoader(
        Subset(train_ds, train_idx),
        batch_size=args.batch_size,
        sampler=sampler,
        **loader_kw,
    )
    val_loaders = {
        k: DataLoader(v, batch_size=args.batch_size, **loader_kw)
        for k, v in val_parts.items()
    }

    model = build_board_model().to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device)["model"])
        print(f"Warm start from {args.init}")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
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
    history, best, reason = [], -1.0, None
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        model.train()
        total, seen = 0.0, 0
        for images, masks, _ in train_loader:
            images, masks = images.to(device), masks.to(device)
            loss = seg_loss(model(images)["out"], masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(images)
            seen += len(images)
        scheduler.step()

        metrics = {
            name: evaluate(model, loader, val_ds, device)
            for name, loader in val_loaders.items()
        }
        row = {"epoch": epoch, "train_loss": total / seen}
        for name, m in metrics.items():
            row |= {f"{name}_{k}": v for k, v in m.items()}
        within_1 = [m["within_1pct_refined"] for m in metrics.values()]
        # Best = most photos with every corner within 1% (boards stay correct up to
        # ~1% corner error), averaged over sets; ties -> within 2%, then median error
        score = (
            EarlyStopper.combined(within_1)
            + 1e-3
            * EarlyStopper.combined(
                [m["within_2pct_refined"] for m in metrics.values()]
            )
            - 1e-6
            * EarlyStopper.combined(
                [m["median_worst_refined"] for m in metrics.values()]
            )
        )
        row |= {"score": score, "seconds": round(time.time() - start)}
        history.append(row)
        reason = stopper.update(within_1)
        per_set = " | ".join(
            f"{n}: <=1% {m['within_1pct_refined']:.3f} <=2% "
            f"{m['within_2pct_refined']:.3f} median {m['median_worst_refined']:.2f}% "
            f"fails {m['failures']}"
            for n, m in metrics.items()
        )
        print(
            f"Epoch {epoch}/{args.epochs} loss {row['train_loss']:.4f} | {per_set} | "
            f"{row['seconds']}s, {stopper.hours():.2f} h so far, "
            f"<= {stopper.eta_hours(args.epochs - epoch):.2f} h left"
        )
        with open(run_dir / "history.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)

        checkpoint = {
            "model": model.state_dict(),
            "epoch": epoch,
            "val": metrics,
            "config": {
                k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            },
        }
        # Always keep the latest weights, so stopping a run early loses nothing
        torch.save(checkpoint, run_dir / "last.pt")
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
        "best": {k: v for k, v in best_row.items() if "within" in k or "median" in k},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("Done.", json.dumps(summary))


if __name__ == "__main__":
    main()
