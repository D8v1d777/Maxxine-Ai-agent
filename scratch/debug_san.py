"""Debug SAN generation for bishop."""
import sys
sys.path.insert(0, "C:/Users/Administrator/maxxine/src")

from chess.board import Board, square_from_name

b = Board("rnbqkbnr/pppp1ppp/8/4P3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1")
moves = b.generate_legal_moves()
m = [m for m in moves if m.uci() == "f1c4"][0]
san = b.move_to_san(m)
print(f"move_to_san(f1c4) = {san!r}")

# Try to parse it back
try:
    parsed = b.parse_san(san)
    print(f"parse_san({san!r}) = {parsed.uci()}")
except Exception as e:
    print(f"parse_san({san!r}) FAILED: {e}")
