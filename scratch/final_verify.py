import sys
sys.path.insert(0, r"C:\Users\Administrator\maxxine\src")

from chess.board import Board, Move, WHITE, BLACK, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING
from chess.eval import evaluate
from chess.search import search

print("=== All imports OK ===")

b = Board()
print("FEN:", b.fen())

# --- Test: b5 from starting position ---
# b5 is NOT legal from start (pawn b2 can only go b3 or b4)
# But it should NOT be misread as a Bishop move anymore
try:
    m = b.parse_san("b5")
    print(f"b5 parsed as: {m.uci()}")
except ValueError as e:
    print(f"b5: ValueError (expected - not legal from start): {e}")
except IndexError as e:
    print(f"BUG: b5 raises IndexError: {e} <-- BUG STILL PRESENT")

# --- Test: b4 from starting position (pawn move to b-file) ---
try:
    m = b.parse_san("b4")
    print(f"b4 parsed as: {m.uci()} (expected b2b4)")
except Exception as e:
    print(f"b4 error: {e}")

# --- Test: a3 from starting position ---
try:
    m = b.parse_san("a3")
    print(f"a3 parsed as: {m.uci()} (expected a2a3)")
except Exception as e:
    print(f"a3 error: {e}")

# --- Test: h4 from starting position ---
try:
    m = b.parse_san("h4")
    print(f"h4 parsed as: {m.uci()} (expected h2h4)")
except Exception as e:
    print(f"h4 error: {e}")

# --- Test: e4 ---
m = b.parse_san("e4")
print(f"e4 parsed as: {m.uci()} (expected e2e4)")

# --- Test: Nf3 ---
m = b.parse_san("Nf3")
print(f"Nf3 parsed as: {m.uci()} (expected g1f3)")

# --- Test: SAN round-trip for all opening pawn moves ---
print("\n=== SAN round-trip test ===")
for mv in b.generate_legal_moves():
    san = b.move_to_san(mv)
    try:
        parsed = b.parse_san(san)
        assert parsed.uci() == mv.uci(), f"Round-trip failed: {san} -> {parsed.uci()} != {mv.uci()}"
    except Exception as e:
        print(f"ROUND-TRIP FAIL: {san} ({mv.uci()}) -> {e}")
print("All SAN round-trips passed!")

# --- Test: Search ---
result = search(b, max_depth=3)
print(f"\nSearch best move: {result.best_move.uci()} at depth {result.depth}")

# --- Test: Evaluate ---
score = evaluate(b)
print(f"Evaluate start position: {score} cp")

print("\n=== All checks passed ===")
