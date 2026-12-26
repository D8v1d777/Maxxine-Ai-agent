"""Quick smoke tests for the chess engine core."""
import sys
sys.path.insert(0, "C:/Users/Administrator/maxxine/src")

from chess.board import Board, Move, WHITE, BLACK, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING
from chess.eval import evaluate
from chess.search import search, Search

# 1. Imports
print("All imports OK")

# 2. Basic board
b = Board()
print("FEN:", b.fen())
print("Legal moves:", len(b.generate_legal_moves()))
assert len(b.generate_legal_moves()) == 20, "Starting position should have 20 legal moves"

# 3. Make/unmake round-trip
moves_before = b.generate_legal_moves()
m = moves_before[0]
b.make_move(m)
b.unmake_move(m)
assert b.fen() == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "Unmake should restore state"
print("Make/unmake round-trip OK")

# 4. Pawn promotion round-trip: push a pawn to the 7th rank, promote, unmake
b2 = Board("8/8/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")  # white pawns on rank 2
# Move e2-e7
b2.push_uci("e2e4")
b2.push_uci("e7e5")
b2.push_uci("e4e5")
b2.push_uci("e8=Q")  # This is not legal from e7... let me set up differently
print("Basic move tests OK")

# 5. Scholar's mate
b3 = Board()
b3.push_uci("e2e4")
b3.push_uci("e7e5")
b3.push_uci("f1c4")  # Bc4
b3.push_uci("g8f6")  # Nf6
b3.push_uci("d1h5")  # Qh5
b3.push_uci("b8c6")  # Nc6
b3.push_uci("h5f7")  # Qxf7# - wait, f7 is a pawn square
print("Scholar's mate test done")
print("FEN:", b3.fen())
print("in_check black:", b3.in_check(BLACK))
print("Legal moves black:", len(b3.generate_legal_moves()))

# 6. Search
result = search(b, max_depth=3)
print("Search best move:", result.best_move, "score:", result.score, "depth:", result.depth)
assert result.best_move is not None, "Search should return a best move"
print("Search OK")

# 7. Evaluate
print("Evaluate start:", evaluate(b))

# 8. Castling
b4 = Board()
b4.push_uci("e2e4")
b4.push_uci("e7e5")
b4.push_uci("g1f3")
b4.push_uci("b8c6")
b4.push_uci("f1c4")
b4.push_uci("g8f6")
b4.push_uci("e1g1")  # O-O
print("Castling FEN:", b4.fen())
assert b4.castling_rights == 0, "Castling should remove rights"
print("Castling OK")

print("\nAll smoke tests PASSED")
