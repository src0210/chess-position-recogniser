from src.model.stopping import EarlyStopper


def run(stopper: EarlyStopper, history: list[list[float]]) -> tuple[int, str | None]:
    """Feed epochs until the stopper fires; return (epoch, reason)."""
    for scores in history:
        reason = stopper.update(scores)
        if reason:
            return stopper.epoch, reason
    return stopper.epoch, None


def test_target_needs_every_set():
    s = EarlyStopper(target=0.95)
    epoch, reason = run(s, [[0.97, 0.80], [0.96, 0.94], [0.96, 0.95]])
    assert epoch == 3 and "target" in reason


def test_soft_target_allows_extra_epochs():
    s = EarlyStopper(soft_target=0.90, extra_epochs=2)
    history = [[0.8, 0.8], [0.91, 0.90], [0.92, 0.91], [0.93, 0.92], [0.94, 0.93]]
    epoch, reason = run(s, history)
    assert s.soft_reached_epoch == 2
    assert epoch == 4 and "soft target" in reason


def test_patience_uses_combined_score():
    s = EarlyStopper(patience=2)
    # combined: 0.5, 0.6, 0.55, 0.6 (not better than 0.6) -> stop at epoch 4
    epoch, reason = run(s, [[0.5, 0.5], [0.7, 0.5], [0.6, 0.5], [0.6, 0.6]])
    assert epoch == 4 and "no improvement" in reason
    assert s.best_epoch == 2


def test_max_epochs_and_no_rules():
    assert run(EarlyStopper(max_epochs=2), [[0.1]] * 5) == (2, "max epochs (2)")
    assert run(EarlyStopper(), [[0.1]] * 5) == (5, None)


def test_max_hours():
    s = EarlyStopper(max_hours=0.0)
    assert "max hours" in s.update([0.1])


def test_min_epochs_delays_patience():
    s = EarlyStopper(patience=1, min_epochs=4)
    epoch, reason = run(s, [[0.9], [0.5], [0.5], [0.5], [0.5]])
    assert epoch == 4 and "no improvement" in reason


def test_resume_carries_counters():
    # resuming after epoch 6, best was epoch 3 with combined 0.88
    s = EarlyStopper(patience=3, min_epochs=10, epoch=6, best=0.88, best_epoch=3)
    epoch, reason = run(s, [[0.8]] * 6)
    assert epoch == 10 and "no improvement" in reason
