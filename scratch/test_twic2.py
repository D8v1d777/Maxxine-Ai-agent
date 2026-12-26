import urllib.request, sys, os, tempfile
sys.path.insert(0, 'src')
from chess.training import download_file, _decompress, PgnParser, ChessTrainingDataset

def get(url):
    req = urllib.request.Request(url, headers={
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/zip,*/*',
        'Accept-Encoding': 'identity',
        'Referer': 'https://theweekinchess.com/',
    })
    return urllib.request.urlopen(req, timeout=30)

for issue in ['1450','1400','1300','1000']:
    url = f'https://theweekinchess.com/zips/twic{issue}.pgn.zip'
    d = tempfile.gettempdir()
    archive = os.path.join(d, f'twic{issue}.pgn.zip')
    try:
        r = get(url)
        data = r.read()
        with open(archive,'wb') as f: f.write(data)
        print(f'twic{issue}: downloaded {len(data)} bytes, status {r.status}, content-type {r.headers.get("Content-Type")}')
        pgn = os.path.join(d, f'twic{issue}.pgn')
        _decompress(archive, pgn)
        size = os.path.getsize(pgn)
        print(f'  decompressed {size} bytes')
        games = PgnParser.parse_file(pgn)
        print(f'  games parsed: {len(games)}')
        if games:
            print('  first headers:', dict(list(games[0].headers.items())[:6]))
            print('  first moves:', games[0].moves[:6])
            ds = ChessTrainingDataset.from_pgn_files([pgn], min_elo=2400, max_games=3)
            print('  dataset examples (>=2400, 3 games):', len(ds))
            if ds.examples:
                e = ds.examples[0]
                print('  first ex:', e.fen[:45], '|', e.move_uci, '| elo', e.elo)
        break
    except Exception as e:
        print(f'twic{issue}: ERR {type(e).__name__} {e}')
