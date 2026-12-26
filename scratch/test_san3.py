import sys
sys.path.insert(0, 'src')
from chess.board import Board

board = Board()
seq = ['e4','e5','Nf3','Nc6','Bb5','a6','Ba4','Nf6','O-O','Be7','Re1','b5']
for san in seq:
    legal = board.generate_legal_moves()
    san_to_move = {}
    for m in legal:
        try:
            s = board.move_to_san(m)
        except Exception as e:
            print(f'move_to_san ERROR for {m.uci()}: {e}')
            continue
        san_to_move[s] = m
    if san not in san_to_move:
        print('NOT FOUND:', san, 'available:', list(san_to_move)[:10]); break
    m = san_to_move[san]
    board.make_move(m)
    print(f'{san} -> {m.uci()}')
print('done. side to move:', board.side_to_move)
