"""Test SAN parsing fix for b-file pawn moves."""
import sys
sys.path.insert(0, "C:/Users/Administrator/maxxine/src")

from chess.board import Board, square_from_name

errors = []

def check(cond, msg):
    if not cond:
        errors.append(msg)
        print(f"  FAIL: {msg}")
    else:
        print(f"  OK: {msg}")

# Test b-file pawn move parsing
print("--- SAN parsing: b-file pawn moves ---")
b = Board()
try:
    m = b.parse_san("b4")  # b2-b4
    check(m.from_sq == square_from_name("b2") and m.to_sq == square_from_name("b4"),
          f"parse_san('b4') should be b2->b4, got {m.uci() if m else None}")
except Exception as e:
    check(False, f"parse_san('b4') raised: {e}")

# Test bishop move parsing still works
b2 = Board()
try:
    m = b2.parse_san("Bc4")  # f1-c4
    check(m.from_sq == square_from_name("f1") and m.to_sq == square_from_name("c4"),
          f"parse_san('Bc4') should be f1->c4, got {m.uci() if m else None}")
except Exception as e:
    check(False, f"parse_san('Bc4') raised: {e}")

# Test knight move
try:
    m = b2.parse_san("Nf3")
    check(m.from_sq == square_from_name("g1") and m.to_sq == square_from_name("f3"),
          f"parse_san('Nf3') should be g1->f3, got {m.uci() if m else None}")
except Exception as e:
    check(False, f"parse_san('Nf3') raised: {e}")

# Test pawn capture
b3 = Board()
b3.push_uci("e2e4")
b3.push_uci("e7e5")
try:
    m = b3.parse_san("exd5")  # This may not be legal yet, but tests parsing
except ValueError:
    pass  # Expected if exd5 not legal from start position
# Test a legal pawn capture
b4 = Board()
b4.push_uci("e2e4")
b4.push_uci("d7d5")
try:
    m = b4.parse_san("exd5")
    check(m.from_sq == square_from_name("e4") and m.to_sq == square_from_name("d5"),
          f"parse_san('exd5') should be e4->d5, got {m.uci() if m else None}")
except Exception as e:
    check(False, f"parse_san('exd5') raised: {e}")

# Test b-file pawn move on starting position
b6 = Board()
try:
    m = b6.parse_san("b3")
    check(m.from_sq == square_from_name("b2") and m.to_sq == square_from_name("b3"),
          f"parse_san('b3') should be b2->b3, got {m.uci() if m else None}")
except Exception as e:
    check(False, f"parse_san('b3') raised: {e}")

# Full round-trip: generate legal moves, convert to SAN, parse back
print("\n--- SAN round-trip for all legal moves ---")
b7 = Board()
moves = b7.generate_legal_moves()
round_trip_ok = True
for m in moves:
    san = b7.move_to_san(m)
    b8 = Board()
    try:
        parsed = b8.parse_san(san)
        if parsed.from_sq != m.from_sq or parsed.to_sq != m.to_sq:
            round_trip_ok = False
            print(f"  Mismatch: {m.uci()} -> {san} -> {parsed.uci() if parsed else None}")
    except Exception as e:
        round_trip_ok = False
        print(f"  Parse error: {m.uci()} -> {san}: {e}")
check(round_trip_ok, f"All {len(moves)} moves round-trip through SAN correctly")

print(f"\n=== RESULTS: {len(errors)} error(s) ===")
for e in errors:
    print(f"  - {e}")
sys.exit(1 if errors else 0)
