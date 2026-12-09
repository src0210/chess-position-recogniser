# Chess position recogniser

Photo of a chessboard -> FEN -> Stockfish analysis. Portfolio project, possible phone app later.

## Status
- Phase 1 done: `src/engine.py` (StockfishEngine class, analyse_position, get_best_move) with tests in `tests/`. Stockfish at /opt/homebrew/bin/stockfish (Mac).
- Phase 2 (image -> FEN) starting: Stage 0 = download datasets, write loader.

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
data/{raw,processed,synthetic,own_photos}/ (gitignored), models/ (gitignored), src/{vision,model}/, scripts/, docs/{experiments.md,datasets.md}, tests/.

## How to work with me
- I want to understand what is going on in the code. Explain what each change does briefly, and use plan mode before big changes.
- I'm confident with Python/ML/CV libraries but less so with Git workflow, project structure, best practices and library function syntax. Point those out sometimes as you go.
- Commit after each small step with clear messages. Format with ruff. Tests with pytest (`python -m pytest`).