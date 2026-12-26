import sys
sys.path.insert(0, 'src')
from chess.board import Board

board = Board()
seq = ['e4','e5','Nf3','Nc6','Bb5','a6','Ba4','Nf6','O-O','Be7','Re1']
for san in seq:
    legal = board.generate_legal_moves()
    found = None
    for m in legal:
        if board.move_to_san(m) == san:
            found = m
            break
    if found is None:
        print('NOT FOUND:', san); break
    board.make_move(found)
    print(f'{san} -> {found.uci()}')

print('side to move:', board.side_to_move)
# black to play b7b5
legal = board.generate_legal_moves()
for m in legal:
    if m.uci() == 'b7b5':
        print('b7b5 san:', board.move_to_san(m))
