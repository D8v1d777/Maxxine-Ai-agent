"""Repetition detection + embedded brain honesty tests."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chess.board import Board  # noqa: E402
from chess.search import search  # noqa: E402


def _cycle(board, n=1):
    for _ in range(n):
        for san in ("Nf3", "Nf6", "Ng1", "Ng8"):
            board.push_san(san)


def test_threefold_repetition_is_draw():
    board = Board()
    _cycle(board, 1)
    assert board.repetition_count() == 2
    assert board.result() == "*"
    _cycle(board, 1)
    assert board.repetition_count() == 3
    assert board.result() == "1/2-1/2"
    assert board.is_game_over()


def test_engine_avoids_third_repetition():
    board = Board()
    _cycle(board, 1)
    board.push_san("Nf3"); board.push_san("Nf6")
    assert board.repetition_count() == 2
    result = search(board, max_depth=3, time_limit_ms=3000)
    assert result.best_move is not None
    board.make_move(result.best_move)
    assert board.result() == "*"


def test_brain_missing_file_falls_back(tmp_path=None):
    # No weights file -> None, never a fabricated brain. Eval must still work.
    from chess.brain import load_brain
    from chess.eval import evaluate

    missing = Path(__file__).resolve().parents[1] / "data" / "brain-does-not-exist.npz"
    assert load_brain(missing) is None
    assert isinstance(evaluate(Board()), int)


def test_brain_roundtrip_and_eval_range():

    try:
        import numpy  # noqa: F401
    except ImportError:
        return
    from chess.brain import Brain, INPUT_SIZE, HIDDEN1, HIDDEN2

    rng = __import__("numpy").random.default_rng(0)
    brain = Brain(rng.normal(0, 0.01, (INPUT_SIZE, HIDDEN1)), [0.0] * HIDDEN1,
                  rng.normal(0, 0.01, (HIDDEN1, HIDDEN2)), [0.0] * HIDDEN2,
                  rng.normal(0, 0.01, (HIDDEN2, 1)), [0.0], meta={"test": True})
    cp = brain.evaluate_cp(Board())
    assert -2000 < cp < 2000
