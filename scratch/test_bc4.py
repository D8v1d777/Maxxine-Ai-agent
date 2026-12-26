"""Debug bishop moves."""
import sys
sys.path.insert(0, "C:/Users/Administrator/maxxine/src")

from chess.board import Board, square_from_name

# f1 bishop, d-pawn on d4 (rank 3), e-pawn on e4
# f1->c4 diagonal: f1,e2,d3,c4 - d3 needs to be empty
b = Board("rnbqkbnr/pppp1ppp/8/4P3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1")
print("Piece at f1:", b.piece_at(square_from_name("f1")))
print("Piece at c4:", b.piece_at(square_from_name("c4")))
print("Piece at d3:", b.piece_at(square_from_name("d3")))
print("Piece at e2:", b.piece_at(square_from_name("e2")))
moves = b.generate_legal_moves()
bishop_moves = [m for m in moves if m.from_sq == square_from_name("f1")]
print("Bishop f1 moves:", [m.uci() for m in bishop_moves])
