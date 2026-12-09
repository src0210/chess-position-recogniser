import torch
from PIL import Image

from src.model.augment import RandomShading, eval_transform, train_transform
from src.vision.squares import CROP_SIZE


def test_shading_keeps_shape_and_range_and_darkens():
    torch.manual_seed(0)
    image = torch.ones(3, 160, 96)
    shaded = RandomShading(p=1.0, min_brightness=0.4)(image)
    assert shaded.shape == image.shape
    assert shaded.min() >= 0.4 - 1e-6 and shaded.max() <= 1.0
    assert shaded.mean() < 1.0  # something got darker


def test_shading_p0_is_identity():
    image = torch.rand(3, 160, 96)
    assert torch.equal(RandomShading(p=0.0)(image), image)


def test_transforms_output_shape():
    crop = Image.new("RGB", CROP_SIZE, "white")
    for transform in (train_transform(), eval_transform()):
        out = transform(crop)
        assert out.shape == (3, CROP_SIZE[1], CROP_SIZE[0])
        assert out.dtype == torch.float32
