# Datasets

| Dataset | Source | Licence | Images | Chess sets | Used for |
|---|---|---|---|---|---|
| ChessReD | 4TU.ResearchData | CC BY-SA 4.0 | 10,800 (100 games) | 1 | train / val / test |
| Synthetic | TBD | TBD | TBD | TBD | train |
| Own photos | Taken by me | n/a | TBD | TBD | test / validation only, never trained on |

## ChessReD (Chess Recognition Dataset)

- **Paper:** Masouris, A. & van Gemert, J. C. "End-to-End Chess Recognition", arXiv:2310.04086 (2023).
- **Data:** https://data.4tu.nl/datasets/99b5c721-280b-450b-b058-b2900b69a90f, DOI 10.4121/99b5c721-280b-450b-b058-b2900b69a90f.v2
- **Code:** https://github.com/ThanosM97/end-to-end-chess-recognition
- **Licence:** CC BY-SA 4.0. Credit the authors. Anything that redistributes the data (or a derived dataset) must use the same licence.
- **Downloaded:** 2026-12-09 into `data/raw/chessred/` (reproduce with `scripts/download_chessred.py`). Zips extract to `images/<game_id>/G<game>_IMG<move>.jpg`, matching the `path` field in annotations.json.

### Files
| File | Size | Contents |
|---|---|---|
| `annotations.json` | 22 MB | Labels, corners and splits for all images |
| `chessred2k.zip` | 4.7 GB | Images of the 2K subset |
| `chessred.zip` | 24.6 GB | All 10,800 images |

### Contents
- 10,800 smartphone photos of 100 games, one photo per move. Viewpoints range from top-down to low oblique angles, taken from the player's side, from the side and from the corners.
- **One physical chess set and board** ("a single physical chessboard, commonly used at chess clubs"). So the model can't learn to handle other sets from ChessReD alone, which is what the synthetic data and own photos are for.
- 3 phones (each game shot on one phone): Apple iPhone 12 (3,635), Huawei P40 pro (3,611), Samsung Galaxy S8 (3,554). Square images, 3024² or 3072² px.
- Lighting varies between natural and artificial.

### Splits (official, by game, no game in two splits)
| Split | Images | Games | of which ChessReD2K (images / games) |
|---|---|---|---|
| train | 6,479 | 60 | 1,442 / 14 |
| val | 2,192 | 20 | 330 / 3 |
| test | 2,129 | 20 | 306 / 3 |

We use these official splits so results are comparable with the paper. Since Stage 4b (auto-suggested corners), the whole pipeline also runs on photos without corner labels, so we evaluate on the **full** val/test splits (`scripts/evaluate_full_test.py`), like the paper.

### Label format (things to know)
- `annotations.pieces`: one entry per **occupied** square: `image_id`, `category_id`, `chessboard_position` (e.g. `"e4"`). Empty squares are not listed. Category 12 ("empty") exists but is never used.
- Categories 0–5 = white pawn, rook, knight, bishop, queen, king; 6–11 = the same for black.
- `bbox` (piece bounding boxes) only exists for the ChessReD2K subset.
- `annotations.corners`: 4 board corners in pixels, **only for ChessReD2K** (2,078 images). Names (`top_left`, ...) are "relative to the white player's perspective", not the image. **Confirmed visually** (`scripts/show_chessred_sample.py`, including photos taken from Black's side): `bottom_left` = a1, `bottom_right` = h1, `top_right` = h8, `top_left` = a8.
- Checked on load: every image has exactly one king per side and no doubled squares (all 10,800 pass).

### Paper baseline (ResNeXt-101, whole-image classification, test split)
- Boards with no mistakes: **15.26%**. At most one mistake: 25.92%.
- Per-square error 5.31%, i.e. about 94.7% per-square accuracy. Mean 3.40 wrong squares per board.
- Chesscog (Wolflein & Arandjelovic) on ChessReD: only found the board in 34% of images; 2.30% boards with no mistakes.
