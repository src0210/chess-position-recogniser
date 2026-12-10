import json
from pathlib import Path

import pytest

from src.data.chesscog import load_chesscog

REAL_ROOT = Path("data/raw/chesscog")


def test_loader_renames_corners(tmp_path: Path):
    (tmp_path / "test").mkdir()
    label = {
        "fen": "4k3/8/8/8/8/8/8/4K3",
        "white_turn": False,
        "camera": {"angle": 50},
        "lighting": {"mode": "flash"},
        "corners": [[10, 90], [10, 10], [90, 10], [90, 90]],  # a1 a8 h8 h1
        "pieces": [],
    }
    (tmp_path / "test" / "0001.json").write_text(json.dumps(label))
    (sample,) = load_chesscog(tmp_path, "test")
    assert sample.corners["bottom_left"] == (10.0, 90.0)  # a1
    assert sample.corners["top_left"] == (10.0, 10.0)  # a8
    assert sample.corners["bottom_right"] == (90.0, 90.0)  # h1
    assert sample.image_path == tmp_path / "test" / "0001.png"
    assert sample.lighting == "flash" and not sample.white_turn


@pytest.mark.skipif(not (REAL_ROOT / "test").exists(), reason="chesscog not downloaded")
def test_real_counts():
    assert len(load_chesscog(REAL_ROOT, "test")) == 342
    assert len(load_chesscog(REAL_ROOT, "val")) == 146
    if (REAL_ROOT / "train").exists():
        assert len(load_chesscog(REAL_ROOT, "train")) == 4400
