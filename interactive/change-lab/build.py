"""Assemble the single-file offline deliverable; Python standard library only."""
from pathlib import Path
root = Path(__file__).resolve().parent
source = root / 'source'
html = (source / 'shell.html').read_text()
for marker, name in [('STYLE', 'style.css'), ('MODEL', 'model.js'), ('APP', 'app.js')]:
    html = html.replace(f'/* {marker} */', (source / name).read_text())
(root / 'change-lab.html').write_text(html)
print(f'Built change-lab.html ({len(html.encode())} bytes)')
