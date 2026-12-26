import urllib.request, re
req = urllib.request.Request('https://theweekinchess.com/', headers={
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
    'Accept': 'text/html,*/*',
})
html = urllib.request.urlopen(req, timeout=30).read().decode('utf-8','replace')
print('len', len(html))
# find links to zips
links = re.findall(r'href="([^"]+)"', html)
zips = [l for l in links if 'zip' in l.lower() or 'twic' in l.lower()]
for l in zips[:30]:
    print(l)
print('total zips/twic links:', len(zips))
