"""Focused tests to verify bugs in the chess engine core."""
import sys
sys.path.insert(0, "C:/Users/Administrator/maxxine/src")

from chess.board import Board, Move, WHITE, BLACK, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, square_from_name
from chess.eval import evaluate
from chess.search import search, Search

errors = []

def check(cond, msg):
    if not cond:
        errors.append(msg)
        print(f"  FAIL: {msg}")
    else:
        print(f"  OK: {msg}")

# === Bug 1: Pawn promotion make/unmake round-trip ===
print("\n--- Pawn promotion make/unmake ---")
b = Board("k7/4P3/8/8/8/8/8/4K3 w - - 0 1")  # white pawn on e7, black king on a8
moves = b.generate_legal_moves()
promo_moves = [m for m in moves if m.promotion]
check(len(promo_moves) > 0, "Should have promotion moves")
m = promo_moves[0]
check(m.promotion == QUEEN, f"Promotion should be QUEEN, got {m.promotion}")
fen_before = b.fen()
b.make_move(m)
check(b.piece_at(m.to_sq) == (WHITE, QUEEN), f"Promoted piece should be QUEEN at {m.to_sq}, got {b.piece_at(m.to_sq)}")
b.unmake_move(m)
check(b.piece_at(m.from_sq) == (WHITE, PAWN), f"After unmake, from_sq should have PAWN, got {b.piece_at(m.from_sq)}")
check(b.piece_at(m.to_sq) is None, f"After unmake, to_sq should be empty, got {b.piece_at(m.to_sq)}")
check(b.fen() == fen_before, f"FEN should match after unmake: {b.fen()} != {fen_before}")

# === Bug 2: Castling make/unmake ===
print("\n--- Castling make/unmake ---")
b2 = Board()
b2.push_uci("e2e4")
b2.push_uci("e7e5")
b2.push_uci("g1f3")
b2.push_uci("b8c6")
b2.push_uci("f1c4")
b2.push_uci("g8f6")
b2.push_uci("e1g1")  # O-O
check(not (b2.castling_rights & 1), "White kingside castling right should be cleared")
check(not (b2.castling_rights & 2), "White queenside castling right should be cleared")

# Unmake the castle
last_move = b2.move_history[-1]
check(last_move.castling, "Last move should be castling")
b2.unmake_move(last_move)
check(b2.castling_rights & 1, "After unmake, castling right should be restored")
check(b2.piece_at(square_from_name("e1")) == (WHITE, KING), "King should be back on e1")
check(b2.piece_at(square_from_name("h1")) == (WHITE, ROOK), "Rook should be back on h1")

# === Bug 3: En passant make/unmake ===
print("\n--- En passant make/unmake ---")
# Set up: white pawn on d5, black pawn on e7, black to move
# Black plays e7e5 (double step), then white can capture en passant dxe6
b3 = Board("4k3/4p3/8/3P4/8/8/8/4K3 b - - 0 1")
b3.push_uci("e7e5")  # black double step, en_passant = e6
ep_moves = [m for m in b3.generate_legal_moves() if m.en_passant]
check(len(ep_moves) > 0, f"Should have en passant moves, got {len(ep_moves)}")
if ep_moves:
    m = ep_moves[0]
    fen_before = b3.fen()
    b3.make_move(m)
    check(b3.piece_at(m.to_sq) == (WHITE, PAWN), "White pawn should be at destination")
    check(b3.piece_at(square_from_name("e5")) is None, "Black pawn on e5 should be captured")
    b3.unmake_move(m)
    check(b3.fen() == fen_before, f"FEN should match after EP unmake")

# === Bug 4: Search returns a move ===
print("\n--- Search ---")
b4 = Board()
result = search(b4, max_depth=3)
check(result.best_move is not None, "Search should return a best move")
check(result.depth > 0, "Search should complete at least depth 1")

# === Bug 5: Evaluate from side-to-move perspective ===
print("\n--- Evaluate ---")
b5 = Board()
score = evaluate(b5)
check(abs(score) < 100, f"Starting position should be roughly equal, got {score}")

# === Bug 6: Scholar's mate detection ===
print("\n--- Scholar's mate ---")
b6 = Board()
b6.push_uci("e2e4")
b6.push_uci("e7e5")
b6.push_uci("f1c4")
b6.push_uci("g8f6")
b6.push_uci("d1h5")
b6.push_uci("b8c6")
moves = b6.generate_legal_moves()
qxf7 = [m for m in moves if m.from_sq == square_from_name("h5") and m.to_sq == square_from_name("f7")]
check(len(qxf7) > 0, "Qxf7 should be a legal move")
if qxf7:
    b6.make_move(qxf7[0])
    check(b6.in_check(BLACK), "Black should be in check after Qxf7")
    black_moves = b6.generate_legal_moves()
    check(len(black_moves) == 0, f"Black should have no legal moves (checkmate), got {len(black_moves)}")
    b6.unmake_move(qxf7[0])

print(f"\n=== RESULTS: {len(errors)} error(s) ===")
for e in errors:
    print(f"  - {e}")
sys.exit(1 if errors else 0)
