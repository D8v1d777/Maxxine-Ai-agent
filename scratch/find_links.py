import urllib.request, sys, os, tempfile, re
sys.path.insert(0, 'src')
from chess.training import download_file, _decompress, PgnParser, ChessTrainingDataset

req = urllib.request.Request('https://database.lichess.org/', headers={'User-Agent': 'Mozilla/5.0'})
try:
    r = urllib.request.urlopen(req, timeout=15)
    html = r.read().decode('utf-8', 'replace')
    print('html len', len(html))
    links = re.findall(r'href="([^"]+\.pgn\.bz2)"', html)
    print('found links:')
    for l in links[:10]:
        print(' ', l)
except Exception as e:
    print('ERR', type(e).__name__, e)
