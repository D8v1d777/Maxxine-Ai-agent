import urllib.request, re
req = urllib.request.Request('https://database.lichess.org/', headers={'User-Agent': 'Mozilla/5.0'})
html = urllib.request.urlopen(req, timeout=15).read().decode('utf-8', 'replace')
# print lines mentioning .pgn or bz2 or database
for line in html.splitlines():
    if '.pgn' in line or 'bz2' in line or 'standard' in line.lower():
        print(line[:300])
print('---total lines mentioning pgn---')
print(sum(1 for l in html.splitlines() if '.pgn' in l))
