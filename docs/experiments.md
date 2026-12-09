# Experiments

Log of design decisions and results, newest at the bottom. Each entry: what was tried, why, and what happened.

## 2026-12-09: Square crop design (Stage 1)

**Question:** how to cut a photo into 64 per-square images for a classifier.

**Measurement:** on the ChessReD2K piece bounding boxes, piece height in the photo divided by the board's average square side:

| Piece | Median | 95th percentile |
|---|---|---|
| Pawn | 1.02 | 1.21 |
| Rook | 1.17 | 1.43 |
| Knight | 1.29 | 1.50 |
| Bishop | 1.38 | 1.65 |
| Queen | 1.69 | 2.00 |
| King | 1.98 | 2.40 |

So a tight square crop would cut off the tops that tell a king from a queen or a bishop from a pawn.

**Options:**
1. Warp the board top-down, then crop each square with padding. 3D pieces get smeared by the warp, in a different direction for each viewpoint.
2. **Chosen:** locate each square in the original photo with a homography from the 4 corners, then crop a box from just below the square upward. Pieces stay upright and undistorted. Close to Chesscog's "extended" piece crops (Wölflein & Arandjelović, 2021).

For context, ChessReD's own main model (Masouris & van Gemert) skips crops entirely: a ResNeXt-101 classifies the whole image into 64 × 13 outputs. Its result is 15.26% of test boards fully correct and ~94.7% per-square accuracy. That's the baseline to beat.

**Settings** (`src/vision/squares.py`):
- Side margin 0.15 and bottom margin 0.15 (fractions of the square's width in the photo).
- Crop aspect ratio 3:5 (w:h), resized to 96 × 160.
- Never shorter than 1.5× the square's height in the photo.
- Parts outside the photo are padded black.

Checked visually (`scripts/show_square_crops.py`) on photos taken from White's far side, diagonally, from the lowest camera angle and the most top-down. King and queen tops fit in all of them.

**Known quirk:** a tall piece on the square in front can poke into the bottom of a crop (e.g. an "empty" b6 crop shows the top of the b7 pawn). The model has to learn that the occupying piece's base is at the bottom-centre.

**Result:** 132,992 crops (2,078 photos × 64) cached in ~1 minute, ~1.1 GB.

| Split | Boards | Crops | Empty |
|---|---|---|---|
| train | 1,442 | 92,288 | 66.7% |
| val | 330 | 21,120 | 71.0% |
| test | 306 | 19,584 | 67.9% |

Queens are the rarest piece (838 white queens in train; 125 black queens in val), so per-class results for queens will be noisy.
