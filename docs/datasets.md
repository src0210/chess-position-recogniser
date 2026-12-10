# Datasets

| Dataset | Source | Licence | Images | Chess sets | Used for |
|---|---|---|---|---|---|
| ChessReD | 4TU.ResearchData | CC BY-SA 4.0 | 10,800 (100 games) | 1 | train / val / test |
| Chesscog (rendered) | OSF (Wölflein & Arandjelović 2021) | CC BY 4.0 | 4,888 (train 4,400 / val 146 / test 342) | 1 (different from ChessReD) | train (train split); val for model selection; test held out |
| Synthetic (own) | TBD | TBD | TBD | TBD | train |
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

## Pseudo-labelled corners for ChessReD train photos

ChessReD only labels corners for its 2K subset (1,442 train photos). For the other **5,037 train photos** we generate corners with our own models, checked against the known FEN (`scripts/make_pseudo_corners.py`):
1. suggest corners with the Stage 4b detector, run the jitter classifier, and clean up each of the 4 rotations;
2. accept only if one rotation reproduces the **true FEN exactly** and the next-best rotation has ≥ 4 wrong squares, so the a1 corner is unambiguous;
3. save the corners named like ChessReD's (`bottom_left` = a1 …).

- **Output:** `data/processed/pseudo_corners/train_pseudo_corners.json` (`{image_id: {"corners": {...}, "detector": ..., "classifier": ...}}`). Use it with `load_chessred(root, "train", extra_corners={int(k): v["corners"] ...})`; samples then carry `corners_source = "pseudo"`.
- **Yield:** 4,891 / 5,037 (97.1%). Train photos with corners: 1,442 → **6,333**. All 146 rejections are "the classifier got at least one square wrong" (no missing boards, no ambiguous orientations).
- **Accuracy:** the same rule on the 330 labelled **val** photos (never trained on by the detector) accepts 98.8%. Accepted pseudo-corners vs hand labels: median worst corner **0.51%** of board size, 95.7% within 1%, 99.7% within 2%, max 2.04%, **0 wrong orientations**. About as accurate as the hand labels for our purposes.
- **Bias:** small. Acceptance is 96.8–97.3% per camera and 97–99% per piece-count band; the lowest game is 92.4%. Rejected photos look normal and each had a single wrong square, so the hardest photos (distant, low-angle) are slightly under-represented.
- **Never** used for val/test photos: val would contaminate model selection, and test must stay unseen.
- Licence: derived from ChessReD (CC BY-SA 4.0), so the pseudo-labels inherit it if ever shared.

## Chesscog rendered dataset

- **Paper:** Wölflein, G. & Arandjelović, O. "Determining Chess Game State from an Image", J. Imaging 7(6):94 (2021). Code: https://github.com/georg-wolflein/chesscog (MIT).
- **Data:** OSF project https://osf.io/xf3ka/ (DOI 10.17605/OSF.IO/XF3KA). **Licence: CC BY 4.0** (from the OSF API). Files: `val.zip` 223 MB, `test.zip` 522 MB, train 6.7 GB (`train.zip` + `train.z01`, a split archive: merge with `zip -s 0` before unzipping).
- **Downloaded:** 2026-12-10 to `data/raw/chesscog/{train,val,test}/` (train: OSF files `np56u` = train.z01, `z5vgm` = train.zip; merged with `zip -s 0`, zips deleted).
- **In training (multi-set retrain):** loaded through `src/data/sources.py` as source `chesscog`, with image ids offset by 1,000,000 so they never collide with ChessReD ids. Crops: `data/processed/chesscog_squares/` (train: true corners + 2 jittered variants). Detector cache: letterboxed to 512 px in `data/processed/board_seg/`.
- **Contents:** 4,888 positions from Magnus Carlsen games, rendered in Blender from **one 3D chess set**: a wooden board without a white border, light/dark wooden pieces, a wooden table. 1200×800 PNG, camera 45–60° from the side to move, lighting "flash" or "spotlights".
- **Labels** (`NNNN.json` next to `NNNN.png`): `fen`, `white_turn`, `camera`, `lighting`, `corners`, `pieces` (letter, square, box). **Corners are listed as [a1, a8, h8, h1]** (verified on all 488 val/test images using the piece squares) and mark the playing area, like ChessReD's. `src/data/chesscog.py` renames them to ChessReD's convention.
