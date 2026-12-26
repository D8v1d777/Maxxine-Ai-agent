import urllib.request, sys, os, tempfile
sys.path.insert(0, 'src')
from chess.training import download_file, _decompress, PgnParser, ChessTrainingDataset

def get(url):
    req = urllib.request.Request(url, headers={
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Accept': '*/*',
    })
    return urllib.request.urlopen(req, timeout=60)

url = 'https://theweekinchess.com/zips/twic1676g.zip'
d = tempfile.gettempdir()
archive = os.path.join(d, 'twic1676g.zip')
try:
    r = get(url)
    data = r.read()
    with open(archive,'wb') as f: f.write(data)
    print(f'downloaded {len(data)} bytes, status {r.status}')
    pgn = os.path.join(d, 'twic1676g.pgn')
    _decompress(archive, pgn)
    size = os.path.getsize(pgn)
    print(f'decompressed {size} bytes')
    games = PgnParser.parse_file(pgn)
    print(f'games parsed: {len(games)}')
    if games:
        print('first headers:', dict(list(games[0].headers.items())[:8]))
        print('first moves:', games[0].moves[:8])
        ds = ChessTrainingDataset.from_pgn_files([pgn], min_elo=2400, max_games=5)
        print('dataset examples (>=2400, 5 games):', len(ds))
        if ds.examples:
            e = ds.examples[0]
            print('first ex:', e.fen[:45], '|', e.move_uci, '| elo', e.elo)
except Exception as e:
    print('ERR', type(e).__name__, e)
