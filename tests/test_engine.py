"""Engine tests: move generation correctness and search sanity.

These replace the old root-level scripts that hardcoded
C:/Users/Administrator/maxxine/src and only ran on one Windows machine.
Run with:  pytest        (or: python -m pytest tests/ -q)
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chess.board import BLACK, WHITE, Board  # noqa: E402
from chess.eval import evaluate  # noqa: E402
from chess.search import search  # noqa: E402

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
KIWIPETE = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
# Scholar's mate in one: Qxf7#
MATE_IN_ONE = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"


def perft(board: Board, depth: int) -> int:
    if depth == 0:
        return 1
    total = 0
    for move in board.generate_legal_moves():
        board.make_move(move)
        total += perft(board, depth - 1)
        board.unmake_move(move)
    return total


def test_perft_startpos():
    board = Board()
    assert perft(board, 1) == 20
    assert perft(board, 2) == 400
    assert perft(board, 3) == 8902


def test_perft_kiwipete():
    # Kiwipete exercises castling, en passant pins, promotions-adjacent tactics.
    board = Board(fen=KIWIPETE)
    assert perft(board, 1) == 48
    assert perft(board, 2) == 2039


def test_fen_roundtrip():
    for fen in (START_FEN, KIWIPETE, MATE_IN_ONE):
        assert Board(fen=fen).fen() == fen


def test_eval_startpos_near_zero():
    assert abs(evaluate(Board())) <= 20


def test_search_finds_mate_in_one():
    result = search(Board(fen=MATE_IN_ONE), max_depth=3)
    assert result.best_move is not None
    assert result.best_move.uci() == "h5f7"
    assert result.score > 29000


def test_search_respects_time_limit():
    # Depth 12 would take minutes without a working deadline; the old
    # code only checked the clock between iterations, so this used to hang.
    start = time.time()
    result = search(Board(), max_depth=12, time_limit_ms=500)
    elapsed = time.time() - start
    assert elapsed < 5.0
    assert result.best_move is not None
    assert result.best_move.uci() in {m.uci() for m in Board().generate_legal_moves()}


def test_make_unmake_restores_position():
    board = Board(fen=KIWIPETE)
    before = board.fen()
    for move in board.generate_legal_moves():
        board.make_move(move)
        board.unmake_move(move)
        assert board.fen() == before


def test_game_over_and_result():
    # Fool's mate: 1. f3 e5 2. g4 Qh4#
    board = Board()
    for san in ("f3", "e5", "g4", "Qh4"):
        board.push_san(san)
    assert board.is_game_over()
    assert board.result() == "0-1"


def test_san_roundtrip():
    board = Board()
    board.push_san("e4")
    board.push_san("e5")
    board.push_san("Nf3")
    assert board.fen().startswith("rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/")
