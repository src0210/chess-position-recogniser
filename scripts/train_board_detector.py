"""Train the board-corner detector (playing-area segmentation) on ChessReD2K.

Each epoch is scored on val by corner error (% of board size) after fitting and
refining a quad: the thing the app actually needs. The best checkpoint goes to
models/board_runs/<timestamp>_<name>/best.pt.

Usage (from the repo root):
    python scripts/train_board_detector.py --name lraspp
    python scripts/train_board_detector.py --name smoke --epochs 1 --limit 32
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
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device()
    run_dir = Path("models/board_runs") / f"{datetime.now():%Y%m%d_%H%M%S}_{args.name}"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(
        json.dumps({**vars(args), "device": str(device)}, indent=2)
    )
    print(f"Run folder: {run_dir}  (device: {device})")

    train_ds = BoardSegDataset("train", augment=True)
    val_ds = BoardSegDataset("val")
    train_part = Subset(train_ds, range(args.limit)) if args.limit else train_ds
    val_part = Subset(val_ds, range(args.limit)) if args.limit else val_ds
    loader_kw = {"num_workers": args.workers, "persistent_workers": args.workers > 0}
    train_loader = DataLoader(
        train_part, batch_size=args.batch_size, shuffle=True, **loader_kw
    )
    val_loader = DataLoader(val_part, batch_size=args.batch_size, **loader_kw)

    model = build_board_model().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history, best = [], -1.0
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

        m = evaluate(model, val_loader, val_ds, device)
        row = {
            "epoch": epoch,
            "train_loss": total / seen,
            **m,
            "seconds": round(time.time() - start),
        }
        history.append(row)
        print(
            f"Epoch {epoch}/{args.epochs} loss {row['train_loss']:.4f} | IoU {m['iou']:.4f} "
            f"| worst-corner median {m['median_worst_rough']:.2f}% -> refined "
            f"{m['median_worst_refined']:.2f}% | <=2%: {m['within_2pct_refined']:.3f} "
            f"| fails {m['failures']} | {row['seconds']}s"
        )
        with open(run_dir / "history.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)

        checkpoint = {
            "model": model.state_dict(),
            "epoch": epoch,
            "val": m,
            "config": vars(args),
        }
        # Always keep the latest weights, so stopping a run early loses nothing
        torch.save(checkpoint, run_dir / "last.pt")
        # Best = most photos with every corner within 1% (boards stay correct up to
        # ~1% corner error); ties -> within 2%, then lower median worst-corner error
        score = (
            m["within_1pct_refined"]
            + 1e-3 * m["within_2pct_refined"]
            - 1e-6 * m["median_worst_refined"]
        )
        if score > best:
            best = score
            torch.save(checkpoint, run_dir / "best.pt")
            print(f"  saved best.pt (epoch {epoch})")
    print("Done.")


if __name__ == "__main__":
    main()
