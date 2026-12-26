import urllib.request, sys, os, tempfile
sys.path.insert(0, 'src')
from chess.training import download_file, _decompress, PgnParser, ChessTrainingDataset

url = 'https://database.lichess.org/standard/lichess_db_standard_rated_2024-01.pgn.bz2'
d = tempfile.gettempdir()
archive = os.path.join(d, 'lichess_sample.pgn.bz2')
try:
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    download_file(url, archive)
    print('downloaded', archive, os.path.getsize(archive), 'bytes')
    pgn = os.path.join(d, 'lichess_sample.pgn')
    _decompress(archive, pgn)
    print('decompressed', pgn, os.path.getsize(pgn), 'bytes')
    games = PgnParser.parse_file(pgn)
    print('games parsed:', len(games))
    if games:
        print('first headers:', games[0].headers)
        print('first moves:', games[0].moves[:8])
        ds = ChessTrainingDataset.from_pgn_files([pgn], min_elo=2400, max_games=5)
        print('dataset examples (>=2400 elo, 5 games):', len(ds))
        if ds.examples:
            print('first ex:', ds.examples[0].fen[:40], '|', ds.examples[0].move_uci, '| elo', ds.examples[0].elo)
except Exception as e:
    print('ERR', type(e).__name__, e)
