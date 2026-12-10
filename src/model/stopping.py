"""Stopping rules shared by the training scripts, so no compute is wasted.

After each epoch, call `stopper.update(per_set_scores)` with one score per
validation set (e.g. board-exact on ChessReD val and on Chesscog val). It returns
a reason string when training should stop, else None. Rules, first match wins:
    target        every set has reached `target` (e.g. 95% boards)  -> done
    soft target   every set reached `soft_target` (e.g. 90%) at epoch E -> at most
                  `extra_epochs` more epochs after E
    patience      the combined score (mean over sets) hasn't improved for
                  `patience` epochs (ignored before `min_epochs`)
    max epochs / max hours   hard caps
"""

import time
from dataclasses import dataclass, field


@dataclass
class EarlyStopper:
    target: float | None = None
    soft_target: float | None = None
    extra_epochs: int = 10
    patience: int | None = None
    min_epochs: int = 0
    max_epochs: int | None = None
    max_hours: float | None = None
    best: float = float("-inf")
    best_epoch: int = 0
    epoch: int = 0
    soft_reached_epoch: int | None = None
    start: float = field(default_factory=time.time)

    @staticmethod
    def combined(scores: list[float]) -> float:
        return sum(scores) / len(scores)

    def update(self, scores: list[float]) -> str | None:
        self.epoch += 1
        score = self.combined(scores)
        if score > self.best:
            self.best, self.best_epoch = score, self.epoch
        worst = min(scores)
        if (
            self.soft_target is not None
            and self.soft_reached_epoch is None
            and worst >= self.soft_target
        ):
            self.soft_reached_epoch = self.epoch

        if self.target is not None and worst >= self.target:
            return f"target {self.target} reached on every set"
        if (
            self.soft_reached_epoch is not None
            and self.epoch - self.soft_reached_epoch >= self.extra_epochs
        ):
            return (
                f"{self.extra_epochs} epochs after soft target {self.soft_target} "
                f"(reached at epoch {self.soft_reached_epoch})"
            )
        if (
            self.patience is not None
            and self.epoch >= self.min_epochs
            and self.epoch - self.best_epoch >= self.patience
        ):
            return f"no improvement for {self.patience} epochs"
        if self.max_epochs is not None and self.epoch >= self.max_epochs:
            return f"max epochs ({self.max_epochs})"
        if self.max_hours is not None and self.hours() >= self.max_hours:
            return f"max hours ({self.max_hours})"
        return None

    def hours(self) -> float:
        return (time.time() - self.start) / 3600

    def eta_hours(self, epochs_left: int) -> float:
        """Rough time left if every remaining epoch takes the average so far."""
        return self.hours() / max(self.epoch, 1) * epochs_left
