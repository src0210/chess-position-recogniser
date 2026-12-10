import csv
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.model.dataset import DEFAULT_ROOT, SquareCropDataset
from src.vision.squares import CROP_SIZE

ROWS = [
    {"path": "00001/e1.jpg", "label": 6, "square": "e1", "image_id": 1, "split": "train"},
    {"path": "00001/e4.jpg", "label": 0, "square": "e4", "image_id": 1, "split": "train"},
    {"path": "00002/e8.jpg", "label": 12, "square": "e8", "image_id": 2, "split": "val"},
]  # fmt: skip


@pytest.fixture
def fake_root(tmp_path: Path) -> Path:
    """A manifest with 3 crops (2 train, 1 val) and matching blank JPEGs."""
    for row in ROWS:
        (tmp_path / row["path"]).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", CROP_SIZE, "white").save(tmp_path / row["path"])
    with open(tmp_path / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ROWS[0].keys())
        writer.writeheader()
        writer.writerows(ROWS)
    return tmp_path


def test_split_filtering(fake_root):
    assert len(SquareCropDataset("train", fake_root)) == 2
    assert len(SquareCropDataset("val", fake_root)) == 1


def test_unknown_split_raises(fake_root):
    with pytest.raises(ValueError):
        SquareCropDataset("test", fake_root)


def test_item(fake_root):
    image, label, image_id, square = SquareCropDataset("train", fake_root)[0]
    assert image.shape == (3, CROP_SIZE[1], CROP_SIZE[0])  # (C, H, W)
    assert image.dtype == torch.float32 and image.max() == 1.0
    assert (label, image_id, square) == (6, 1, "e1")


def test_dataloader_batches(fake_root):
    images, labels, image_ids, squares = next(
        iter(DataLoader(SquareCropDataset("train", fake_root), batch_size=2))
    )
    assert images.shape == (2, 3, CROP_SIZE[1], CROP_SIZE[0])
    assert labels.tolist() == [6, 0]
    assert image_ids.tolist() == [1, 1]
    assert list(squares) == ["e1", "e4"]


@pytest.mark.skipif(
    not (DEFAULT_ROOT / "manifest.csv").exists(), reason="crops not generated"
)
def test_real_split_sizes():
    assert len(SquareCropDataset("train")) == 1442 * 64
    assert len(SquareCropDataset("val")) == 330 * 64
    assert len(SquareCropDataset("test")) == 306 * 64


@pytest.fixture
def variant_root(tmp_path: Path) -> Path:
    """One train crop with 3 variants, each a different solid colour."""
    rows = []
    for variant, colour in enumerate(["red", "green", "blue"]):
        path = "00001/e1.jpg" if variant == 0 else f"00001/v{variant}/e1.jpg"
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", CROP_SIZE, colour).save(tmp_path / path)
        rows.append(
            {
                "path": path,
                "label": 6,
                "square": "e1",
                "image_id": 1,
                "split": "train",
                "variant": variant,
            }
        )
    with open(tmp_path / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return tmp_path


def dominant_channel(image: torch.Tensor) -> int:
    return int(image.mean(dim=(1, 2)).argmax())


def test_variants_off_uses_only_variant_0(variant_root):
    ds = SquareCropDataset("train", variant_root)
    assert len(ds) == 1
    assert {dominant_channel(ds[0][0]) for _ in range(10)} == {0}  # always red


def test_variants_on_draws_all_versions(variant_root):
    torch.manual_seed(0)
    ds = SquareCropDataset("train", variant_root, use_variants=True)
    assert len(ds) == 1  # still one item per (photo, square)
    assert {dominant_channel(ds[0][0]) for _ in range(30)} == {0, 1, 2}
    assert ds.labels == [6]


def test_multi_source_dataset(fake_root, tmp_path, monkeypatch):
    import src.model.dataset as dataset_module

    monkeypatch.setitem(dataset_module.SQUARE_ROOTS, "chessred2k", fake_root)
    monkeypatch.setitem(dataset_module.SQUARE_ROOTS, "chesscog", fake_root)
    ds = dataset_module.multi_source_dataset("train", ["chessred2k", "chesscog"])
    assert len(ds) == 4 and ds.labels == [6, 0, 6, 0]
    assert ds.set_names == ["chessred", "chessred", "chesscog", "chesscog"]
    # a source without the split is skipped (only one val crop in fake_root)
    monkeypatch.setitem(dataset_module.SQUARE_ROOTS, "chessred_pseudo", tmp_path / "x")
    with pytest.raises(ValueError):
        dataset_module.multi_source_dataset("val", ["chessred_pseudo"])
