# Chess position recogniser

Photo of a chessboard → FEN → Stockfish's best move.

On [ChessReD](https://data.4tu.nl/datasets/99b5c721-280b-450b-b058-b2900b69a90f), a modular pipeline (find the board, crop squares, classify, apply chess rules) gets **95% of boards fully right with no help**, against 15% for the original paper's end-to-end model.

| Full ChessReD test split (2,129 photos, 20 games) | Boards fully correct | Per-square error |
|---|---|---|
| Masouris & van Gemert (2023), ResNeXt-101 on the whole image | 15.3% | 5.31% |
| **This project, fully automatic** | **95.3%** | **0.49%** |
| This project, user taps the a1 corner | 97.1% | 0.06% |

## How it works

1. **Find the board**: a LRASPP-MobileNetV3 network segments the playing area. A quadrilateral is fitted to it, and its corners are refined with line fits along each edge (median corner error 0.5% of board size).
2. **Crop each square** from the original photo. The crops extend upwards so tall pieces keep their tops, and nothing is warped.
3. **Classify** each 96×160 crop into 13 classes (6 white, 6 black, empty) with a fine-tuned ResNet18, trained on crops cut at randomly jittered corners so imperfect corners don't hurt.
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

- **One chess set.** ChessReD uses a single set, board and room. On a different set (Chesscog's rendered wooden set) the pipeline currently gets **0%** of boards right: it reads the brown "black" pieces as white, and the corner detector doesn't recognise a borderless wooden board. Training on more varied sets (Chesscog's train split, synthetic data, real photos) is the next step.
- Without the a1 tap, endgames with few pieces can be read the wrong way round (76% fully correct with ≤8 pieces).
- The remaining errors are mostly on distant, low-angle shots, and on far-edge squares where the piece in front pokes into the crop.

## Credits

ChessReD dataset © Masouris & van Gemert, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Ideas borrowed from Chesscog (Wölflein & Arandjelović, 2021).
