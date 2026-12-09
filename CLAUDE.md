# Chess position recogniser

Photo of a chessboard -> FEN -> Stockfish analysis. Portfolio project, possible phone app later.

## Status
- Phase 1 done: `src/engine.py` (StockfishEngine class, analyse_position, get_best_move) with tests in `tests/`. Stockfish at /opt/homebrew/bin/stockfish (Mac).
- Phase 2 (image -> FEN), Stage 0 done: ChessReD in `data/raw/chessred/` (see docs/datasets.md). `src/data/chessred.py`: `load_chessred(root, split, subset="full"|"2k")` -> list of `ChessredSample` (image_path, board_fen, game_id, move_id, camera, corners). Official game-level splits; images are loaded lazily (paths only).
- ChessReD corners (2K subset only) are named from White's view: bottom_left=a1, bottom_right=h1, top_right=h8, top_left=a8 (confirmed visually). ChessReD uses ONE chess set.
- Next: Stage 1 = warp 2K images top-down using the corners, cut 64 square crops, torch Dataset of crops.
- Placeholders: `src/pipeline.py` is empty (will become photo -> FEN -> analysis glue). `src/{model,vision}/` are empty, so git doesn't track them yet (git only tracks files).

## Environment
- Python 3.12 in `.venv/` (activate with `source .venv/bin/activate`). Deps pinned in `requirements.txt` (`pip freeze > requirements.txt` after installing).
- Installed so far: chess (python-chess), pytest, ruff, numpy, pillow, matplotlib. Not yet: torch, torchvision, opencv.
- `.gitignore` uses `/data/` (leading slash = repo root only), so `src/data/` is still tracked.
- Remote: GitHub `origin` (src0210/chess-position-recogniser), branch `main`.

## Phase 2 plan
Pipeline: find board corners -> warp top-down -> 64 square crops -> classify (13 classes: 6 white, 6 black, empty) -> assemble FEN -> validate with python-chess.
- Start with a pretrained ResNet (e.g. ResNet18) fine-tuned on square crops. Train a from-scratch CNN later as a comparison.
- Follow the ChessReD paper (Masouris & van Gemert, "End-to-End Chess Recognition") as the main process; borrow ideas from Wolflein & Arandjelovic (board localisation, adapting to an unseen set from a couple of photos) and others - feel free to explore other ideas with me!
- Data: ChessReD (real photos, licence confirmed CC BY-SA 4.0) plus a synthetic dataset. Record each dataset's source, licence, size and number of chess sets in docs/datasets.md.
- Own photos (a few weeks away): test/validation only, never trained on. Manifest columns: image, fen, set_id, camera, lighting. Label by playing through a game and generating FENs with python-chess.
- Split by board image, and by chess set where possible. Never split by square.
- Metrics: per-square accuracy AND whole-board exact match, plus per-class results and confusion matrix.

## FEN extras (UI rules)
- Photo gives piece placement only. Side to move: plain toggle.
- Castling: a right is only possible if king and that rook are on home squares; otherwise no box. When possible, show an UNCHECKED box the user can tick.
- En passant: only offered when a pawn is on the 5th rank (white) or 4th rank (black) beside an enemy pawn; user picks one or none.
- Flag very low-confidence squares in the UI.
- Use board.is_valid() to catch impossible positions from the model.

## Repo layout
data/{raw,processed,synthetic,own_photos}/ (gitignored), models/ (gitignored), src/data/ (dataset loaders), src/vision/ (corners, warp, square crops), src/model/ (classifier, training), scripts/ (CLI entry points: download, train, evaluate), docs/{experiments.md,datasets.md}, tests/.
- Import code as `from src.engine import ...`, and run tests/scripts from the repo root.

## How to work with me
- I want to understand what is going on in the code. Explain what each change does briefly, and use plan mode before big changes.
- I'm confident with Python/ML/CV libraries but less so with Git workflow, project structure, best practices and library function syntax. Point those out sometimes as you go.
- Commit after each small step with clear messages. Format with ruff. Tests with pytest (`python -m pytest`).