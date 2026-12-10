"""Suggest the 4 board corners: segment the playing area, fit a quad, refine it.

1. A small segmentation network (LRASPP-MobileNetV3) marks each pixel of a
   512x512 copy of the photo as "playing area" or not.
2. fit_quad: largest region -> convex hull (bridges bites from pieces on the
   edge) -> the 4 hull points enclosing the largest area.
3. refine_quad: fit a straight line to the region's boundary along each side
   and intersect neighbouring lines. Hundreds of edge points give much more
   precise corners than 4 noisy corner points.

Corners come back in anticlockwise screen order with no a1 information, ready
for src.pipeline.corners_from_taps(points, a1_index).
"""

import itertools
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.models import MobileNet_V3_Large_Weights
from torchvision.models.segmentation import lraspp_mobilenet_v3_large
from torchvision.transforms import v2

from src.data.sources import load_board_photos
from src.model.augment import IMAGENET_MEAN, IMAGENET_STD

SEG_SIZE = 512  # photos are resized to SEG_SIZE x SEG_SIZE for the detector
CORNER_ORDER = ("bottom_left", "bottom_right", "top_right", "top_left")  # anticlockwise

Quad = np.ndarray  # shape (4, 2), float (x, y) pixels


# ---------------------------------------------------------------- geometry helpers


def sort_anticlockwise(points: np.ndarray) -> np.ndarray:
    """Points in anticlockwise screen order (image y points down)."""
    centre = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - centre[1], points[:, 0] - centre[0])
    return points[np.argsort(-angles)]


def polygon_area(points: np.ndarray) -> float:
    """Shoelace formula; points in order around the polygon."""
    x, y = points[:, 0], points[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def corners_to_mask(quad: Quad, size: int = SEG_SIZE) -> np.ndarray:
    """Filled quad as a uint8 mask (1 inside)."""
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(quad).astype(np.int32)], 1)
    return mask


def corner_errors(pred: Quad, true: dict[str, tuple[float, float]]) -> np.ndarray:
    """Error of each corner in % of board size, after matching the best rotation.

    Both quads are put in anticlockwise order; the predicted one has no a1, so
    we try the 4 cyclic shifts and keep the best.
    """
    truth = np.array([true[name] for name in CORNER_ORDER], dtype=float)
    side = np.mean([math.dist(truth[i], truth[(i + 1) % 4]) for i in range(4)])
    pred = sort_anticlockwise(np.asarray(pred, dtype=float))
    errors = [
        np.linalg.norm(np.roll(pred, k, axis=0) - truth, axis=1) for k in range(4)
    ]
    best = min(errors, key=lambda e: e.sum())
    return 100 * best / side


# ---------------------------------------------------------------- mask -> quad


def largest_region(mask: np.ndarray) -> np.ndarray | None:
    """Keep only the largest connected region of a binary mask."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n <= 1:
        return None
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == biggest).astype(np.uint8)


def fit_quad(mask: np.ndarray, min_area_frac: float = 0.01) -> Quad | None:
    """Best 4-corner fit to a binary mask, or None if there's no clear board."""
    region = largest_region(mask)
    if region is None or region.sum() < min_area_frac * region.size:
        return None
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    # Simplify the hull a little so trying every 4-point subset stays cheap
    hull = cv2.approxPolyDP(hull, 0.005 * cv2.arcLength(hull, True), True)[:, 0, :]
    if len(hull) < 4:
        return None
    best = max(
        itertools.combinations(range(len(hull)), 4),
        key=lambda idx: polygon_area(hull[list(idx)]),
    )
    return sort_anticlockwise(hull[list(best)].astype(float))


def _intersect(line_a: np.ndarray, line_b: np.ndarray) -> np.ndarray | None:
    """Intersection of two lines given as (vx, vy, x0, y0)."""
    (vx1, vy1, x1, y1), (vx2, vy2, x2, y2) = line_a, line_b
    det = vx1 * (-vy2) - vy1 * (-vx2)
    if abs(det) < 1e-9:
        return None
    t = ((x2 - x1) * (-vy2) - (y2 - y1) * (-vx2)) / det
    return np.array([x1 + t * vx1, y1 + t * vy1])


def refine_quad(
    mask: np.ndarray, quad: Quad, band: float = 0.04, keep: tuple = (0.15, 0.85)
) -> Quad:
    """Snap the quad to straight lines fitted along each side of the mask boundary.

    For each side, boundary points within `band` x (side length) of it and away
    from the corners (`keep` = middle part of the side) are used with a robust
    (Huber) line fit, so a piece biting into the edge barely matters.
    """
    region = largest_region(mask)
    if region is None:
        return quad
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    boundary = max(contours, key=len)[:, 0, :].astype(float)

    lines = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        direction = b - a
        length = np.linalg.norm(direction)
        t = (boundary - a) @ direction / length**2  # position along the side, 0..1
        normal = np.array([-direction[1], direction[0]]) / length
        dist = np.abs((boundary - a) @ normal)
        near = boundary[(t > keep[0]) & (t < keep[1]) & (dist < band * length)]
        if len(near) < 10:
            return quad  # not enough edge to trust; keep the rough quad
        lines.append(
            cv2.fitLine(near.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01)[:, 0]
        )

    refined = []
    for i in range(4):  # corner i lies between side i-1 and side i
        point = _intersect(lines[i - 1], lines[i])
        if point is None or np.linalg.norm(point - quad[i]) > 0.1 * mask.shape[0]:
            return quad  # implausible jump: keep the rough quad
        refined.append(point)
    return np.array(refined)


# ---------------------------------------------------------------- model


def build_board_model(pretrained_backbone: bool = True) -> nn.Module:
    weights = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained_backbone else None
    return lraspp_mobilenet_v3_large(
        weights=None, weights_backbone=weights, num_classes=1
    )


def seg_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """BCE (per pixel) + Dice (overlap of the whole region)."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    prob = logits.sigmoid()
    inter = (prob * target).sum(dim=(1, 2, 3))
    dice = 1 - (2 * inter + 1) / (
        prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1
    )
    return bce + dice.mean()


def _normalise() -> v2.Compose:
    return v2.Compose(
        [
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


@torch.no_grad()
def predict_board_prob(
    model: nn.Module, image: Image.Image, device: torch.device
) -> np.ndarray:
    """Playing-area probability map at SEG_SIZE x SEG_SIZE."""
    small = image.convert("RGB").resize((SEG_SIZE, SEG_SIZE), Image.Resampling.BILINEAR)
    x = _normalise()(
        tv_tensors.Image(torch.from_numpy(np.array(small)).permute(2, 0, 1))
    )
    return model(x[None].to(device))["out"][0, 0].sigmoid().cpu().numpy()


def letterbox(image: Image.Image) -> tuple[Image.Image, tuple[int, int]]:
    """Pad a non-square image with black to a centred square (no stretching).

    Returns the square image and the (x, y) offset of the original inside it.
    """
    w, h = image.size
    side = max(w, h)
    offset = ((side - w) // 2, (side - h) // 2)
    square = Image.new("RGB", (side, side))
    square.paste(image.convert("RGB"), offset)
    return square, offset


def suggest_corners(
    model: nn.Module,
    image: Image.Image,
    device: torch.device,
    refine: bool = True,
    pad_to_square: bool = True,
) -> Quad | None:
    """4 corners in original-image pixels (anticlockwise), or None if no board found.

    The detector sees a square 512x512 image. With pad_to_square (default) a
    non-square photo (e.g. a 4:3 phone photo) is letterboxed instead of being
    squashed, so the board keeps its shape. Square photos are unaffected.
    """
    offset = np.zeros(2)
    if pad_to_square and image.size[0] != image.size[1]:
        image, (ox, oy) = letterbox(image)
        offset = np.array([ox, oy], dtype=float)
    prob = predict_board_prob(model, image, device)
    mask = (prob > 0.5).astype(np.uint8)
    quad = fit_quad(mask)
    if quad is None:
        return None
    if refine:
        quad = refine_quad(mask, quad)
    scale = np.array(image.size, dtype=float) / SEG_SIZE  # (sx, sy)
    return quad * scale - offset


def load_board_model(checkpoint_path: Path, device: torch.device) -> nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model = build_board_model(pretrained_backbone=False)
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


# ---------------------------------------------------------------- dataset


def letterbox_cache_coords(corners: np.ndarray, width: int, height: int) -> np.ndarray:
    """Photo pixel coordinates -> the letterboxed SEG_SIZE cache image."""
    side = max(width, height)
    offset = np.array([(side - width) // 2, (side - height) // 2])
    return (np.asarray(corners, dtype=float) + offset) * (SEG_SIZE / side)


class BoardSegDataset(Dataset):
    """(image, mask) pairs from the 512 px cache (scripts/make_board_seg_cache.py).

    Cached photos are letterboxed to a square (a no-op for ChessReD's square
    photos), matching what suggest_corners(pad_to_square=True) sees.
    `set_names` holds each photo's chess set, for set-balanced sampling.
    """

    def __init__(
        self,
        split: str,
        sources: tuple[str, ...] = ("chessred2k",),
        cache: Path = Path("data/processed/board_seg"),
        augment: bool = False,
    ):
        self.cache = Path(cache)
        self.samples = [p for src in sources for p in load_board_photos(src, split)]
        self.set_names = [p.set_name for p in self.samples]
        # Corner coordinates moved from the full photo into the cache image
        self.quads = []
        for s in self.samples:
            width, height = Image.open(s.image_path).size  # reads the header only
            self.quads.append(
                letterbox_cache_coords(
                    [s.corners[n] for n in CORNER_ORDER], width, height
                )
            )
        self.transform = (
            v2.Compose(
                [
                    v2.RandomRotation(30),
                    v2.RandomPerspective(distortion_scale=0.2, p=0.5),
                    v2.RandomResizedCrop(SEG_SIZE, scale=(0.6, 1.0), ratio=(0.9, 1.1)),
                    v2.RandomHorizontalFlip(),
                    v2.ColorJitter(
                        brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02
                    ),
                    v2.RandomApply([v2.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2),
                ]
            )
            if augment
            else v2.Identity()
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        s = self.samples[i]
        image = Image.open(self.cache / f"{s.image_id:05d}.jpg").convert("RGB")
        image = tv_tensors.Image(torch.from_numpy(np.array(image)).permute(2, 0, 1))
        mask = tv_tensors.Mask(torch.from_numpy(corners_to_mask(self.quads[i]))[None])
        image, mask = self.transform(image, mask)  # same random geometry for both
        return _normalise()(image), mask.float(), i
