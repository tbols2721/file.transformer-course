"""Verify deterministic assembly, exact embedded snippets and offline surface."""
import hashlib
from pathlib import Path
import re
import subprocess
import sys
root=Path(__file__).resolve().parents[1]
file=root/'recursion-lab.html'
before=file.read_bytes()
subprocess.run([sys.executable,str(root/'build.py')],check=True)
assert file.read_bytes()==before
html=before.decode()
for p in (root/'python').glob('*.py'):
    import json
    assert json.dumps(p.read_text(),ensure_ascii=False) in html,p
assert '/* STYLE */' not in html
assert len(re.findall(r'<script>',html))==4
assert not re.search(r'<(?:script|img|iframe|link)[^>]+(?:src|href)=',html)
js=(root/'source/app.js').read_text()+(root/'source/model.js').read_text()
assert not re.search(r'\b(?:eval|fetch|XMLHttpRequest|WebSocket|Worker|localStorage|sessionStorage|indexedDB)\b|new\s+Function',js)
assert not re.search(r'https?://',html)
assert '<a class="skip" href="#main">' in html and 'id="main"' in html
print('PASS deterministic assembly, exact Python embedding, local anchor, no external assets/URLs/evaluation/network/storage APIs')
print('HTML SHA-256:',hashlib.sha256(before).hexdigest())
