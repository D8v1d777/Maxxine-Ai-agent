import sys
sys.path.insert(0, 'src')
from chess.training import PgnParser, tokenize_moves
from chess.board import Board

pgn = '''[Event "Test"]
[White "Carlsen"]
[Black "Nepo"]
[WhiteElo "2830"]
[BlackElo "2750"]
[Result "1-0"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 d6 8. c3 O-O 9. h3 Nb8 10. d4 Nbd7 1-0
'''

games = PgnParser.parse_text(pgn)
g = games[0]
print('all moves:', g.moves)
print('count:', len(g.moves))

board = Board()
for ply, san in enumerate(g.moves):
    print(f'ply {ply}: san={san!r}', end=' ')
    try:
        m = board.push_san(san)
        print('->', m.uci())
    except Exception as e:
        print('ERROR:', type(e).__name__, e)
        break
