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

## 2026-12-10: Baseline ResNet18 on square crops (Stage 2)

**Setup** (run `models/runs/20261209_234723_resnet18_balanced`, commit fc72d71):
- ImageNet-pretrained ResNet18, last layer replaced by a 13-class one. Input is the 96×160 crop.
- Fully class-balanced sampling (`--balance-power 1`): each class is ~1/13 of every batch.
- Augmentation: small affine (±3°, ±5% shift, 0.9–1.1 scale), horizontal flip, colour jitter (brightness/contrast 0.3, saturation 0.2, hue 0.02), random shading ramp (p=0.5, darkest edge ×0.4–1), mild blur (p=0.2).
- AdamW, lr 3e-4, weight decay 1e-4, cosine schedule, 12 epochs, batch 128, on the Apple GPU (MPS). About 7–11 min per epoch, ~1h50 total.
- The best checkpoint is picked by val whole-board accuracy. That was the last epoch (12).

**Results:**

| Metric | Val (330 boards) | Test (306 boards) | Paper, ResNeXt-101 whole image (full test, 2,129) |
|---|---|---|---|
| Per-square accuracy | 99.94% | 99.90% | ~94.7% |
| Occupancy accuracy (empty vs piece) | 99.99% | 99.95% | n/a |
| Boards fully correct | **97.0%** | **95.4%** | 15.26% |
| Boards with ≤1 mistake | 99.4% | 99.3% | 25.92% |
| Mean wrong squares per board | 0.04 | 0.06 | 3.40 |
| Predicted boards that are legal positions | 98.5% | 98.4% | n/a |

Every class has F1 ≥ 0.995 on test. 19 wrong squares out of 19,584.

**Caveats:**
- Our test set is ChessReD2K test (3 games), not the paper's full test (20 games). Our pipeline also gets the **ground-truth corners**, while the paper's model has to find the board itself. So this measures the classifier, not a full photo → FEN system. Not a like-for-like comparison.
- Train and test use the **same single chess set**, so this says nothing yet about other sets.
- Val is only 3 games of very similar consecutive photos, so it jumps around between epochs (epoch 5 fell to 57.6% boards exact, then recovered). Treat val differences of a few % with caution.

**Training curve:** board-exact on val went 76% → 87% → 89% → 86% → 58% → 94% → 94% → 96% → 93% → 94% → 96% → 97%. Train loss kept falling to 0.0004, so the model fits the training crops almost perfectly. Val levelled off at ~93–97% from epoch 6.

**Remaining errors (test error gallery):**
1. **Empty edge squares predicted as a piece** (h7, g6, g3, h2, h1, g5…): mostly table in the crop, with the top of the piece standing in front at the bottom. This is the known side effect of upward-extended crops.
2. **Pieces hidden behind other pieces** (d3 b→B, e3 P→N, e6 p→n).
3. One hard photo (#24) holds 5 of the 19 test mistakes.

**Ideas for next:**
- Tell the model exactly where its square is, e.g. a 4th input channel with the square's outline, so a piece top poking in from the square in front is easier to ignore.
- Board-level clean-up using the probabilities: exactly one king per side, no pawns on ranks 1/8. 1.6% of predicted boards are illegal and could be fixed this way.
- Square-root balancing (`--balance-power 0.5`). Less important now that empty-square errors are rare.
- The biggest gap is not the classifier: we need **automatic corner detection** to run on any photo (and on the 8,722 ChessReD images without corner labels), then other chess sets (synthetic data, own photos).

## 2026-12-10: How precise must corner taps be? (Stage 3)

**Setup:** `scripts/corner_jitter_experiment.py`, Stage 2 model, val 2K photos (330). Each true corner is moved by a fixed distance in a random direction, given as a % of the board's side length in pixels (1 square = 12.5%; median board side ≈ 1,400 px in the 3000 px photos). Crops are cut fresh in memory, not from the JPEG cache.

| Corner error (% of board) | ≈ px in photo | Square acc | Boards fully correct | Boards ≤1 wrong |
|---|---|---|---|---|
| 0 | 0 | 99.93% | 96.4% | 99.4% |
| 0.5 | 7 | 99.95% | 97.3% | 99.7% |
| 1 | 14 | 99.94% | 96.1% | 100% |
| 2 | 28 | 99.78% | 88.8% | 97.6% |
| 3 | 42 | 99.00% | 71.8% | 86.1% |
| 4 | 56 | 97.03% | 46.7% | 65.8% |

- At 0% we get 96.4% instead of the 97.0% from cached crops (2 boards). The cached crops went through JPEG compression and these didn't, a small train/test mismatch. Worth saving the cache losslessly (or not caching) in future.
- **Takeaway for the app:** taps within ~1% of the board size (about ⅛ of a square) cost nothing; 2% costs ~8 points of board accuracy; 4% halves it. On a phone where the board is ~270 pt wide, 1% is under 3 pt, while a finger tap is typically off by 5–10 pt. So **the app needs a precise way to place corners**: draggable corner handles with a magnifier loupe, and/or an auto-suggested quad.
- Follow-up: retrain with corner-jitter augmentation (random 0–3% corner shifts when cropping) so the classifier tolerates sloppier taps. This needs crops cut on the fly or several cached variants.

## 2026-12-10: Photo -> FEN pipeline: orientation, clean-up, flags (Stage 3)

Code: `src/pipeline.py` (`recognise_board`, `clean_up`, `infer_orientation`), evaluated with `scripts/evaluate_pipeline.py` (true corners given as shuffled taps); demo in `scripts/analyse_photo.py`.

**Orientation guess from chess plausibility.** Rotating the board only relabels the 64 crops, so the model runs once. The guess scores each of the 4 relabellings: white pawns below black pawns, no pawns on the back ranks, pieces on their own side.
- On the **true** positions of all 10,800 ChessReD photos: 96.9% right overall; 100% with 17+ pieces, 97.7% with 9–16, **56% with ≤8**. Endgames with passed pawns can look equally plausible rotated, so the a1 tap matters there.
- A guess is only called *confident* when it beats the runner-up by ≥1.0 **and** at least 9 pieces are on the board (rule chosen on val). The app should only warn when a confident guess disagrees with the a1 tap.

**Results** (Stage 2 model, a1 tap known unless stated):

| | Val (330) | Test (306, run once) |
|---|---|---|
| Boards fully correct, raw | 96.4% | 95.1% |
| Boards fully correct, after clean-up | **97.0%** | **96.4%** |
| Boards fixed / broken by clean-up | 2 / 0 | 4 / 0 |
| Legal positions, raw → after clean-up | 98.5% → 100% | 98.4% → 100% |
| Wrong squares flagged (threshold 0.99) | 100% (10/10) | 86.7% (13/15) |
| Boards fully correct or with every mistake flagged | 100% | 99.3% |
| Flagged squares per board | 0.18 | 0.23 |
| No a1 tap: orientation right (all / when confident) | 88.5% / 100% | 97.7% / 100% |
| No a1 tap: share of boards with a confident guess | 82.4% | 93.1% |
| False "check your a1 tap" warnings | 0% | 0% |
| No a1 tap: boards fully correct | 85.8% | 94.1% |

**Takeaways:**
- Clean-up is free accuracy: it never broke a board, and every output is now a legal position Stockfish can analyse.
- A 0.99 flag threshold highlights about one square every 4–5 scans and catches most mistakes. The misses are the edge-square occlusion errors (e.g. demo photo #32: h7 empty → pawn, confident and unflagged). Those still rely on the user's eye on the review screen.
- Asking for the a1 corner is worth it: without it, endgames often get the wrong orientation. With it, the background guess is a reliable second check that never cried wolf on val or test.
- These numbers still use labelled corners and the single ChessReD set.

## 2026-12-10: Retraining with jittered corners (Stage 4a)

**Why:** taps (and auto-suggested corners) won't be as precise as ChessReD's labels, and the baseline dropped to 47% boards exact at 4% corner error.

**Setup** (run `models/runs/20261210_102112_resnet18_jitter`): identical to the baseline (same seed, epochs, sampling, augmentation) except that each train crop is drawn at random from 5 cached versions: the true corners plus 4 cut with every corner moved a random 0–3% of board size (`make_square_crops.py --variants 4 --jitter-max 3`, `--jitter-variants`). Val/test crops stay at the true corners. **Both models are kept**; the jittered one is now the default in `analyse_photo.py`.

**Results** (boards fully correct; jitter curve = crops cut in memory with every corner moved exactly that far, same seed for both models):

| | Baseline val | Jitter val | Baseline test | Jitter test |
|---|---|---|---|---|
| Classifier only, cached clean crops | 97.0% | 97.0% | 95.4% | **97.1%** |
| Full pipeline, after clean-up | 97.0% | **98.5%** | 96.4% | **98.0%** |
| Corner error 0% | 96.4% | 97.0% | 95.1% | 96.4% |
| 1% | 96.1% | 96.4% | 96.7% | 95.8% |
| 2% | 88.8% | **94.5%** | 89.5% | **92.2%** |
| 3% | 71.8% | **82.1%** | 69.3% | **85.0%** |
| 4% | 46.7% | **64.8%** | 44.8% | **64.4%** |

- Charts: `models/runs/jitter_compare_val.png`, `models/runs/jitter_compare_test.png`.
- Jitter training cost nothing on clean corners and made the model much more forgiving: at 3% corner error, test boards exact went from 69% to 85%.
- Test, jittered model, full pipeline: clean-up fixed 5 boards and broke 0; 100% legal; flags at 0.99 caught 84.6% of wrong squares at 0.26 flags per board; 99.3% of boards fully correct or with every mistake flagged.
- Beyond ~2% the curve still drops. So precise corners (loupe and drag handles, or a good auto-suggestion) still matter, and training with larger jitter (e.g. 5%) is a possible follow-up.

## 2026-12-10: Auto-suggested corners (Stage 4b)

**Approach** (`src/vision/board_detect.py`):
- A LRASPP-MobileNetV3 network (ImageNet backbone, BSD licence, phone-sized) segments the 8×8 playing area on a 512×512 copy of the photo.
- `fit_quad`: largest region → convex hull → the 4 hull points enclosing the most area.
- `refine_quad`: a robust (Huber) line fit along each side of the region's boundary, ignoring the parts near the corners; neighbouring lines are intersected.

Trained on ChessReD2K train (1,442 photos), with augmentation (rotation, perspective, crops, flips, colour, blur) applied to image and mask together. Batch 8: batch 16 at 512 px made the 8 GB Mac swap, slowing each step from 0.7 s to 20+ s.

**Training:** run `models/board_runs/20261210_125417_lraspp`, stopped at epoch 30 (planned 40). The share of val photos with every corner within 1% rose 37% → 96% → 99% (epoch 29). The kept checkpoint is **epoch 15** (95.8% within 1%, lowest median error 0.51%). The script's selection rule (within 2%, then median) didn't match the within-1% metric used for early stopping, and epoch 29's weights weren't saved. The script now selects by within-1% and always saves `last.pt`. Next retrain (with pseudo-labels / new photos) should recover the epoch-29 level.

**Results** ("worst corner" = the largest of a photo's 4 corner errors, % of board size):

| | Val (330) | Test (306, run once) |
|---|---|---|
| No board found | 0 | 0 |
| Median worst corner: rough fit → refined | 1.85% → **0.52%** | 1.89% → **0.51%** |
| 90th percentile worst corner, refined | 0.82% | 0.85% |
| All 4 corners within 1%: rough → refined | 3% → **95.8%** | 4% → **94.8%** |
| All 4 corners within 2%, refined | 99.7% | **100%** |
| Boards fully correct with suggested corners: baseline classifier | 97.6% | 96.4% |
| Boards fully correct with suggested corners: **jitter classifier** | **98.8%** | **97.7%** |
| (for reference) jitter classifier with labelled corners, after clean-up | 98.5% | 98.0% |

**Takeaways:**
- The suggested corners are about as good as the hand labels: the full pipeline with **no taps at all** (except a1) gets 97.7% of test boards exactly right.
- Line-fit refinement is essential: the rough quad alone is rarely within 1%.
- The jitter-trained classifier is worth it here too: +1.2 to +1.3 points over the baseline with suggested corners.
- Even the worst val suggestion (2.04%) looks right by eye (`board_worst_val.png`).
- Caveats: same single chess set, square ChessReD photos (non-square phone photos are squashed to 512×512, untested), a1 simulated from labels.

Demo without taps: `python scripts/analyse_photo.py --chessred-id 3921 --auto-corners --side b`.

## 2026-12-10: Full ChessReD test split, no labels used (Bonus 1)

**Setup** (`scripts/evaluate_full_test.py`): every photo of the official split goes photo → suggested corners (Stage 4b detector) → classifier → orientation → clean-up → FEN, and is compared with the true FEN. Two settings:
- **Automatic:** orientation guessed from the pieces. Nothing from the labels is used, like the paper.
- **Perfect a1 tap:** the rotation with the fewest wrong squares. Labels are used for orientation only, simulating the app's a1 tap.

Per-photo rows in `models/full_eval/full_<split>_rows.csv`, summaries in `full_<split>_summary.json`.

**Results**, full official test split: 2,129 photos, 20 games, the same split as the paper.

| | Boards with no mistakes | ≤1 mistake | Mean wrong squares | Per-square error |
|---|---|---|---|---|
| Paper: ResNeXt-101, whole image | 15.26% | 25.92% | 3.40 | 5.31% |
| Ours, baseline classifier, automatic | 94.22% | 97.56% | 0.32 | 0.50% |
| Ours, jitter classifier, **automatic** | **95.26%** | 97.46% | 0.31 | 0.49% |
| Ours, jitter classifier, perfect a1 tap | **97.09%** | 99.39% | 0.04 | 0.06% |

Val (2,192 photos): automatic 91.97%, a1 tap 97.03% (jitter classifier).

**Breakdown (test, jitter classifier):**
- **Detector:** found the board in **all 2,129 photos** (and all 2,192 val). 1,823 of these test photos have no corner labels, so the detector had never been checked on them before; their results match the 2K subset (a1 tap 97.0% vs 97.7%).
- **Cameras:** all three within 97.0–97.3% (a1 tap).
- **Games:** 93–100% per game (a1 tap).
- **Piece count:** automatic = a1 tap for 17+ pieces (~97%). With ≤8 pieces automatic drops to 76% (val: 55%) vs 98% with a1, all due to the orientation guess. A confident guess was right 99.95% of the time on test (99.3% on val), on 94% of photos.
- **Worst photos** (`full_test_worst.png`): the board is found correctly in all of them. The errors are the classifier's on distant, low-angle shots where the pieces are tiny and crowded. The worst has 5 wrong squares.

**What this does and doesn't show:**
- On ChessReD's own setting, the modular pipeline (find board → crop squares → classify → chess rules) is far ahead of the paper's end-to-end model: **95% vs 15%** boards fully correct, with no labels. Splitting the problem makes it much easier to learn from 1,442 labelled photos.
- It is still **one chess set, one board design, one room**. Training and test differ by game, not by look. Robustness to other sets and boards is untested and is now the main open question: synthetic data and own photos.
- The paper's model takes the whole photo with no board localisation, so this is a comparison of approaches, not of identical models. Our corner detector and classifier were trained with ChessReD2K corner labels, which the paper's model didn't use.

## 2026-12-10: Pseudo-labelling corners for unlabelled train photos (Bonus 2)

Full details in docs/datasets.md ("Pseudo-labelled corners"). In short: 4,891 of 5,037 unlabelled train photos (97.1%) got FEN-verified corners, giving 4.4× the corner-labelled training photos. On held-out labelled val photos the accepted pseudo-corners are within 0.51% median of the hand labels, with no orientation errors. **Not yet used for training** (decision: retrain later together with synthetic data / own photos). The same FEN-check loop can semi-automatically label Sam's own photos once their FENs are known.

## 2026-12-10: Cross-set test on Chesscog's rendered dataset

**Why:** every result so far is on ChessReD's single chess set. Chesscog's dataset (Wölflein & Arandjelović 2021, CC BY 4.0) is rendered from a different 3D set: a wooden board with no white border, light/dark wooden pieces, a wooden table, flash or spotlight lighting, 1200×800 images. We ran our pipeline **untouched** (`scripts/evaluate_chesscog.py`), measuring each part separately.

| | Val (146) | Test (342) |
|---|---|---|
| A. Classifier, true corners + a1: boards fully correct | 0% | 0% |
| A. … mean wrong squares / per-square error | 15.9 / 24.8% | 15.6 / 24.4% |
| A. … empty-vs-piece error per square | 10.3% | 9.4% |
| B. Detector: median worst-corner error (squashed / letterboxed) | 33% / 40% | 34% / 41% |
| B. … boards fully correct with suggested corners + a1 | 0% | 0% |
| C. Fully automatic: boards fully correct (mean wrong) | 0% (30.5) | 0% (29.8) |

![ChessReD vs Chesscog: full images and one crop per class, with our model's prediction on each](img/chessred_vs_chesscog.png)

**What broke:**
- **Colour means something different.** ChessReD's black pieces are black; Chesscog's are brown wood. The classifier calls them white: black pawn → white pawn is the top confusion (1,194 on test), and recall for black pieces is 0–12% (val). White pieces fare better (P 86%, K 82%).
- **It hallucinates pieces on wood:** empty → K / B (438 / 400 on test). It never saw a wooden board's grain and shading.
- **The detector learned ChessReD's white paper board**, not "a chessboard": on a borderless wooden board it outlines the wrong region in every image. Letterboxing (padding 3:2 to square) doesn't help; the failure isn't about aspect ratio.

**Conclusion:** the 95% on ChessReD doesn't transfer at all to a different set. Augmentation (colour jitter, shading) can't teach "brown wood = black side"; only data from varied sets can. That makes **multi-set training data** the top priority. Chesscog's own train split (4,400 rendered images, CC BY 4.0, ~6.7 GB) is the obvious first step: train on ChessReD + Chesscog train, keep Chesscog val/test held out, and check ChessReD accuracy doesn't drop. After that, more varied synthetic sets and Sam's own photos.

## 2026-12-10: Multi-set retrain: ChessReD + pseudo-labels + Chesscog train

**Why:** the cross-set test above (0% on Chesscog) showed every model was set-specific. Retrain both models on two chess sets and check that ChessReD doesn't suffer.

**Data:**
- **ChessReD**: 1,442 hand-labelled 2K photos plus the 4,891 FEN-verified pseudo-labelled photos (first use of Bonus 2).
- **Chesscog train**: 4,400 photos.
- **Held out:** ChessReD test and Chesscog test (342), never used for training or stopping. Model selection and stopping use ChessReD 2K val (330) and Chesscog val (146).
- **Loader:** all sources go through `src/data/sources.py`; Chesscog image ids are offset by 1,000,000.

**Keeping it cheap (8 GB Mac):**
- **Fixed work per epoch.** Each epoch draws a set number of samples (classifier 100k crops, detector 2,000 photos), half from each chess set, with classes balanced within each set. Seven times more data therefore didn't make epochs seven times longer: about 7.5 min for the classifier and 3 min for the detector.
- **Warm starts** from the previous models.
- **One heavy job at a time.**
- **Fewer jittered variants** for the new data: 1 for pseudo-labelled photos, 2 for Chesscog.
- **Shared stopping rules** (`src/model/stopping.py`):
  - stop when every val set reaches 95%;
  - once every set reaches 90%, at most 10 more epochs;
  - patience (3 epochs for the classifier, 4 for the detector), ignored before `--min-epochs` (10);
  - max epochs and max hours.
- **Resuming:** `train_classifier.py --resume` continues a run in place.
- **Spotlight:** it was found indexing the 1.5M new crops, so a `.metadata_never_index` marker was added to `data/` and `models/`.

**Training:**
- **Classifier** (`models/runs/20261210_201807_multiset`): stopped by patience at epoch 6, then resumed with a minimum of 10 epochs (Sam's call). It ran to the 15-epoch cap in 2.2 h; one epoch was slowed by tests run alongside. Val board-exact is noisy epoch to epoch (Chesscog val is only 146 boards, 0.7 points per board) but kept rising as the learning rate decayed. The best epoch was the last one: **Chesscog 94.5%, ChessReD 98.2%**.
- **Detector** (`models/board_runs/20261210_223307_multiset`): **stopped at epoch 15 by the 95% target** after 0.8 h. Every corner within 1% on Chesscog 98.6% / ChessReD 95.5% of val photos; every photo on both sets within 2%.

![Multi-set classifier training curves](img/multiset_classifier_curves.png)

**Held-out test results**

Chesscog test (342 photos), before and after:

| | Single-set models | Multi-set models |
|---|---|---|
| A. Classifier, true corners + a1: boards fully correct | 0% | **94.2%** (99.7% ≤1 wrong) |
| A. … per-square error | 24.4% | **0.10%** |
| B. Detector: median worst corner / within 2% | 41% / 0% | **0.49% / 100%** |
| B. … boards fully correct with suggested corners + a1 | 0% | **93.3%** |
| C. Fully automatic (orientation guessed) | 0% | **90.6%** (97.4% ≤1 wrong) |

ChessReD 2K test (306 photos), checking nothing was lost:

| | Single-set | Multi-set |
|---|---|---|
| Pipeline with a1 tap, after clean-up | 98.0% | **98.0%** (raw 96.4% → 96.7%) |
| Fully automatic with true corners (orientation guessed) | 95.8% | 95.8% |
| Detector: corners within 1% / 2%, median | 94.8% / 100%, 0.51% | 95.4% / 99.7%, 0.64% |
| Suggested corners + a1 tap: boards fully correct | 97.7% | 97.4% (1 board of 306) |

**What this shows:**
- Data from a second set fixed the cross-set failure almost entirely: per-class recall on Chesscog is now ≥99.4% for every class (black pieces were 0–12%). The detector learned "a chessboard", not "ChessReD's white paper board".
- ChessReD didn't pay for it. The differences are within a board or two.
- The remaining Chesscog errors are mostly empty squares read as pawns (empty → P/p: 15 of the 21 wrong squares, true corners, test). Spotlight lighting is harder than flash: 92% vs 96% boards with true corners.
- **Caveat:** this shows the pipeline can learn a second set when it has training data for it, not that it generalises to *unseen* sets. Chesscog is rendered, with one set and one board, so the real test of generalisation is still a third set the models never saw: Sam's own photos or more synthetic sets.

**Decision:** the multi-set models are now the defaults in `scripts/analyse_photo.py`. The single-set runs are kept.
