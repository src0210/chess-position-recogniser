# Chess position recogniser

Photo of a chessboard -> FEN -> Stockfish analysis. Portfolio project, possible phone app later.

## Status
- Phase 1 done: `src/engine.py` (StockfishEngine class, analyse_position, get_best_move) with tests in `tests/`. Stockfish at /opt/homebrew/bin/stockfish (Mac).
- Phase 2 (image -> FEN), Stage 0 done: ChessReD in `data/raw/chessred/` (see docs/datasets.md). `src/data/chessred.py`: `load_chessred(root, split, subset="full"|"2k")` -> list of `ChessredSample` (image_path, board_fen, game_id, move_id, camera, corners). Official game-level splits; images are loaded lazily (paths only).
- ChessReD corners (2K subset only) are named from White's view: bottom_left=a1, bottom_right=h1, top_right=h8, top_left=a8 (confirmed visually). ChessReD uses ONE chess set.
- Stage 1 done: `src/data/labels.py` (CLASSES, 0 = empty; FEN <-> 64 labels, a1 = index 0). `src/vision/squares.py` (corners -> homography -> per-square crop from the photo, extended upward, 96x160). `scripts/make_square_crops.py` caches 132,992 2K crops + manifest.csv in `data/processed/chessred2k_squares/`. `src/model/dataset.py`: `SquareCropDataset(split)` -> (image, label, image_id, square). Design notes in docs/experiments.md.
- Stage 2 done: `src/model/{augment,classifier,metrics,train}.py`, `scripts/train_classifier.py` (runs -> models/runs/<time>_<name>/), `scripts/evaluate_classifier.py`. Baseline ResNet18, balanced sampling: test 95.4% boards exact, 99.90% squares (given true corners, single chess set). Details in docs/experiments.md.
- Full ChessReD (10,800 photos) downloaded and unzipped; only the 2,078 2K photos have corners.
- Next (to discuss): automatic corner detection, board-level legality clean-up, other chess sets (synthetic / own photos).
- Placeholder: `src/pipeline.py` is empty (will become photo -> FEN -> analysis glue).

## Environment
- Python 3.12 in `.venv/` (activate with `source .venv/bin/activate`). Deps pinned in `requirements.txt` (`pip freeze > requirements.txt` after installing).
- Installed: chess (python-chess), pytest, ruff, numpy, pillow, matplotlib, torch, torchvision, opencv-python. Apple GPU available: use `torch.device("mps")`.
- Load ChessReD photos with plain `Image.open` (no EXIF rotation): the corner labels match raw pixel orientation.
- `.gitignore` uses `/data/` (leading slash = repo root only), so `src/data/` is still tracked.
- Remote: GitHub `origin` (src0210/chess-position-recogniser), branch `main`.

## Phase 2 plan
Pipeline: find board corners -> homography locates each square in the photo -> crop each square from the photo, extended upward (pieces stay undistorted; see docs/experiments.md) -> classify (13 classes: 6 white, 6 black, empty) -> assemble FEN -> validate with python-chess.
- Start with a pretrained ResNet (e.g. ResNet18) fine-tuned on square crops. Train a from-scratch CNN later as a comparison.
- Follow the ChessReD paper (Masouris & van Gemert, "End-to-End Chess Recognition") as the main process; borrow ideas from Wolflein & Arandjelovic (board localisation, adapting to an unseen set from a couple of photos) and others - feel free to explore other ideas with me!
- Data: ChessReD (real photos, licence confirmed CC BY-SA 4.0) plus a synthetic dataset. Record each dataset's source, licence, size and number of chess sets in docs/datasets.md.
- Own photos (a few weeks away): test/validation only, never trained on. Manifest columns: image, fen, set_id, camera, lighting. Label by playing through a game and generating FENs with python-chess.
- Split by board image, and by chess set where possible. Never split by square.
- Metrics: per-square accuracy AND whole-board exact match, plus per-class results and confusion matrix.

## App flow (decided)
- Corners: user taps/drags the 4 board corners (auto-detected suggestion later is a nice-to-have, not a blocker). Need orientation too: ask which side is White, or infer by scoring all 4 rotations.
- After prediction: review screen where the user accepts the board or drags pieces to fix it; uncertain squares highlighted.
- Board clean-up before review uses per-square probabilities: duplicate kings / too many of a piece -> least confident switches to its next-best class; pawns on rank 1/8 -> best non-pawn class.

## FEN extras (UI rules)
- Photo gives piece placement only. Side to move: plain toggle.
- Castling: a right is only possible if king and that rook are on home squares; otherwise no box. When possible, show an UNCHECKED box the user can tick.
- En passant: only offered when a pawn is on the 5th rank (white) or 4th rank (black) beside an enemy pawn; user picks one or none.
- Flag very low-confidence squares in the UI.
- Use board.is_valid() to catch impossible positions from the model.

## Repo layout
data/{raw,processed,synthetic,own_photos}/ (gitignored), models/ (gitignored), src/data/ (dataset loaders), src/vision/ (corners, square localisation, crops), src/model/ (classifier, training), scripts/ (CLI entry points: download, train, evaluate), docs/{experiments.md,datasets.md}, tests/.
- Import code as `from src.engine import ...`, and run tests/scripts from the repo root.

## How to work with me
- I want to understand what is going on in the code. Explain what each change does briefly, and use plan mode before big changes.
- I'm confident with Python/ML/CV libraries but less so with Git workflow, project structure, best practices and library function syntax. Point those out sometimes as you go.
- Commit after each small step with clear messages. Format with ruff. Tests with pytest (`python -m pytest`).