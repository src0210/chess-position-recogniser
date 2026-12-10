from collections import Counter

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.model.classifier import (
    build_model,
    class_balance_weights,
    make_balanced_sampler,
)
from src.model.train import predict, train_one_epoch

# Very skewed fake labels: 900 empty, 90 pawns, 10 kings
SKEWED = [0] * 900 + [1] * 90 + [6] * 10


def test_balanced_sampler_equalises_classes():
    drawn = [SKEWED[i] for i in make_balanced_sampler(SKEWED, power=1.0)]
    counts = Counter(drawn)
    assert len(drawn) == len(SKEWED)
    for label in (0, 1, 6):
        assert counts[label] == pytest.approx(len(SKEWED) / 3, rel=0.2)


def test_sqrt_balance_weights():
    weights = class_balance_weights(SKEWED, power=0.5)
    assert weights[0].item() == pytest.approx(900**-0.5)
    assert weights[-1].item() == pytest.approx(10**-0.5)


def test_model_output_shape():
    model = build_model(pretrained=False)  # no weight download in tests
    assert model(torch.zeros(2, 3, 160, 96)).shape == (2, 13)


def fake_loader() -> DataLoader:
    """8 random 'crops' as (image, label, image_id, square) like SquareCropDataset."""
    torch.manual_seed(0)
    images = torch.randn(8, 3, 160, 96)
    labels = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    image_ids = torch.tensor([1, 1, 1, 1, 2, 2, 2, 2])
    squares = torch.arange(8)  # stand-in for square names
    return DataLoader(TensorDataset(images, labels, image_ids, squares), batch_size=8)


def test_training_lowers_loss():
    torch.manual_seed(0)
    model, loader = build_model(pretrained=False), fake_loader()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    first = train_one_epoch(model, loader, optimizer, torch.device("cpu"))["loss"]
    for _ in range(5):
        last = train_one_epoch(model, loader, optimizer, torch.device("cpu"))["loss"]
    assert last < first


def test_predict_shapes():
    out = predict(build_model(pretrained=False), fake_loader(), torch.device("cpu"))
    assert out["y_pred"].shape == (8,)
    assert out["image_ids"].tolist() == [1, 1, 1, 1, 2, 2, 2, 2]
    assert ((out["confidence"] > 0) & (out["confidence"] <= 1)).all()


def test_grouped_sampler_gives_each_group_an_equal_share():
    # group "a" has 90 items, group "b" only 10: draws should still be ~50/50
    labels = [0] * 60 + [1] * 30 + [0] * 5 + [1] * 5
    groups = ["a"] * 90 + ["b"] * 10
    sampler = make_balanced_sampler(labels, groups=groups, num_samples=4000)
    drawn = list(sampler)
    assert len(drawn) == 4000
    share_b = sum(groups[i] == "b" for i in drawn) / len(drawn)
    assert 0.45 < share_b < 0.55
    # classes balanced within group "a" too
    in_a = [labels[i] for i in drawn if groups[i] == "a"]
    assert 0.45 < in_a.count(1) / len(in_a) < 0.55
