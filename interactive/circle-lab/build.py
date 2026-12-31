"""Deterministic UTF-8 offline assembly. No dependencies or network."""
from pathlib import Path
root = Path(__file__).resolve().parent
html = (root / 'source/shell.html').read_text(encoding='utf-8')
for marker, file in [('STYLE','style.css'),('MODEL','model.js'),('CONTENT','content.js'),('APP','app.js')]:
    token = f'/* {marker} */'
    assert html.count(token) == 1, token
    html = html.replace(token, (root / 'source' / file).read_text(encoding='utf-8'))
(root / 'circle-lab.html').write_bytes(html.encode('utf-8'))
print(f'Built circle-lab.html ({len(html.encode("utf-8"))} bytes)')
