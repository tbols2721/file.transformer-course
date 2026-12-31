"""Deterministic, standard-library assembly of a self-contained notebook."""
from pathlib import Path
import json
root = Path(__file__).resolve().parent
source = root / 'source'
snippets = {p.stem: p.read_text() for p in sorted((root / 'python').glob('*.py'))}
(source / 'snippets.js').write_text('const snippets = ' + json.dumps(snippets, ensure_ascii=False, indent=2) + ';\n')
html = (source / 'shell.html').read_text()
for marker, name in [('STYLE','style.css'),('MODEL','model.js'),('CONTENT','content.js'),('SNIPPETS','snippets.js'),('APP','app.js')]:
    html = html.replace(f'/* {marker} */', (source / name).read_text())
(root / 'recursion-lab.html').write_text(html)
print(f'Built recursion-lab.html ({len(html.encode())} bytes)')
