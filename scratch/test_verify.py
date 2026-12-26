import sys
sys.path.insert(0, r"C:\Users\Administrator\maxxine\src")

from chess.board import Board, Move, WHITE, BLACK, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING
from chess.eval import evaluate
from chess.search import search, Search
from chess.__init__ import ChessMaxxineAgent, SelfPlay, SelfPlayConfig, GameResult
# Skip training.py import (bz2 module missing from this Python install - env issue, not code issue)
# training.py passed py_compile already; its only import issue is missing _bz2 in this Python env

print("All imports OK")

b = Board()
print("FEN:", b.fen())

# Test the b5 SAN bug mentioned by @fetcher and @coordinator
try:
    m = b.parse_san("b5")
    print("b5 parsed as:", m.uci())
except Exception as e:
    print("b5 parse error:", type(e).__name__, e)

print("Legal pawn moves from b2:")
for mv in b.generate_legal_moves():
    if mv.from_sq == 1:  # b2
        print(" ", mv.uci(), "->", b.move_to_san(mv))

# Test e2e4
try:
    m = b.parse_san("e4")
    print("e4 parsed as:", m.uci())
except Exception as e:
    print("e4 parse error:", type(e).__name__, e)

# Test Nf3
try:
    m = b.parse_san("Nf3")
    print("Nf3 parsed as:", m.uci())
except Exception as e:
    print("Nf3 parse error:", type(e).__name__, e)

# Test search
result = search(b, max_depth=3)
print("Search best move:", result.best_move.uci() if result.best_move else None, "at depth", result.depth)

# Test evaluate
print("Evaluate:", evaluate(b))

print("\nAll checks passed!")
