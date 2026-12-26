import sys, os, tempfile
sys.path.insert(0, 'src')

from chess.training import (
    PgnParser, ChessTrainingDataset, encode_position, move_to_uci,
    encoded_dim, save_jsonl, load_jsonl,
)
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
print('games:', len(games))
g = games[0]
print('headers:', g.headers)
print('moves:', g.moves[:5])
print('avg elo:', g.average_elo, 'max elo:', g.max_elo)

ds = ChessTrainingDataset.from_pgn_text(pgn)
print('examples:', len(ds))
ex = ds.examples[0]
print('first example:', ex.fen, '|', ex.move_uci, '|', ex.move_san, '| elo', ex.elo)

b = Board()
vec = encode_position(b)
print('encoded dim:', encoded_dim(), 'len:', len(vec))
print('uci of e2e4 move:', move_to_uci(b.generate_legal_moves()[0]))

p = os.path.join(tempfile.gettempdir(), 'chess_train.jsonl')
save_jsonl(ds.examples, p)
loaded = load_jsonl(p)
print('loaded:', len(loaded), 'first:', loaded[0].move_uci)
print('OK')
