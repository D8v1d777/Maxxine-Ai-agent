import sys
sys.path.insert(0, 'src')
from chess.board import Board

board = Board()
moves = board.generate_legal_moves()
# find e2e4
for m in moves:
    if m.uci() == 'e2e4':
        print('e2e4 san:', board.move_to_san(m))
# find b7b5 after some moves
# play: e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1
seq = ['e4','e5','Nf3','Nc6','Bb5','a6','Ba4','Nf6','O-O','Be7','Re1']
for san in seq:
    m = board.push_san(san)
    print(f'{san} -> {m.uci()} san={board.move_to_san(m)}')
print('side to move:', board.side_to_move)
# now try b5 for black
legal = board.generate_legal_moves()
for m in legal:
    if m.uci() == 'b7b5':
        print('b7b5 san:', board.move_to_san(m))
