"""Training and prediction loops for the square classifier."""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def pick_device() -> torch.device:
    """Apple GPU if available, else CPU."""
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    log_every: int = 100,
) -> dict[str, float]:
    """One pass over `loader`; returns mean loss and accuracy on the (augmented) batches."""
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    total_loss, correct, seen = 0.0, 0, 0
    for step, (images, labels, _, _) in enumerate(loader, 1):
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = loss_fn(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
        seen += len(labels)
        if log_every and step % log_every == 0:
            print(f"    step {step}/{len(loader)}  loss {total_loss / seen:.4f}")
    return {"loss": total_loss / seen, "accuracy": correct / seen}


@torch.no_grad()  # no gradients needed: faster and uses less memory
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    """Run the model over a loader. Returns numpy arrays, one entry per crop."""
    model.eval()
    out = {"y_true": [], "y_pred": [], "confidence": [], "image_ids": [], "squares": []}
    for images, labels, image_ids, squares in loader:
        probs = model(images.to(device)).softmax(1).cpu()
        confidence, pred = probs.max(1)
        out["y_true"].append(labels)
        out["y_pred"].append(pred)
        out["confidence"].append(confidence)
        out["image_ids"].append(image_ids)
        out["squares"].extend(squares)
    for key in ("y_true", "y_pred", "confidence", "image_ids"):
        out[key] = torch.cat(out[key]).numpy()
    out["squares"] = np.array(out["squares"])
    return out
