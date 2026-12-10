# Chess position recogniser

Photo of a chessboard → FEN → Stockfish's best move.

On [ChessReD](https://data.4tu.nl/datasets/99b5c721-280b-450b-b058-b2900b69a90f), a modular pipeline (find the board, crop squares, classify, apply chess rules) gets **95% of boards fully right with no help**, against 15% for the original paper's end-to-end model.

| Full ChessReD test split (2,129 photos, 20 games) | Boards fully correct | Per-square error |
|---|---|---|
| Masouris & van Gemert (2023), ResNeXt-101 on the whole image | 15.3% | 5.31% |
| **This project, fully automatic** | **95.3%** | **0.49%** |
| This project, user taps the a1 corner | 97.1% | 0.06% |

Those full-split numbers are from the single-set models. The current models are also trained on a second chess set (Chesscog's rendered wooden set, 4,400 images). On Chesscog's held-out test split they get **90.6% of boards fully right automatically** (previously 0%). On ChessReD's 2K test subset, nothing was lost: 98.0% with an a1 tap, before and after.

## How it works

1. **Find the board**: a LRASPP-MobileNetV3 network segments the playing area. A quadrilateral is fitted to it, and its corners are refined with line fits along each edge (median corner error 0.5% of board size).
2. **Crop each square** from the original photo. The crops extend upwards so tall pieces keep their tops, and nothing is warped.
3. **Classify** each 96×160 crop into 13 classes (6 white, 6 black, empty) with a fine-tuned ResNet18, trained on two chess sets, using crops cut at randomly jittered corners so imperfect corners don't hurt.
4. **Apply chess rules**: work out which side is White (from an a1 tap, or guessed from the pieces), fix impossible boards using each square's next-best guess (e.g. two white kings), and flag low-confidence squares for review.
5. **Analyse** with Stockfish via python-chess.

Design decisions, measurements and dead ends are logged in [docs/experiments.md](docs/experiments.md). Datasets and licences are listed in [docs/datasets.md](docs/datasets.md).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt               # Stockfish expected at /opt/homebrew/bin/stockfish
python scripts/download_chessred.py --full    # ~29 GB
python -m pytest

# End-to-end demo on a ChessReD photo, corners found automatically
python scripts/analyse_photo.py --chessred-id 3921 --auto-corners --side b
```

Training and evaluation scripts are in `scripts/` (`train_classifier.py`, `train_board_detector.py`, `evaluate_full_test.py`, …). Trained weights aren't in the repo yet.

## Limitations

- **Two chess sets so far.** Trained only on ChessReD's set, the pipeline got **0%** of boards right on Chesscog's wooden set: it read the brown "black" pieces as white and couldn't find a borderless board. Adding Chesscog's train split fixed that (90.6% automatic on its test split). How well it does on a set it has *never* seen is still untested; synthetic sets and real photos are next.
- Without the a1 tap, endgames with few pieces can be read the wrong way round (76% fully correct with ≤8 pieces).
- The remaining errors are mostly on distant, low-angle shots, and on far-edge squares where the piece in front pokes into the crop.

## Credits

ChessReD dataset © Masouris & van Gemert, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Chesscog rendered dataset © Wölflein & Arandjelović, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); ideas borrowed from their paper (2021).
