"""CPU-only evidence and chapter-contract audit; does not retrain models."""
import argparse
import hashlib
import json
from pathlib import Path
import re
argparse.ArgumentParser(description=__doc__).parse_args()
root=Path(__file__).resolve().parents[2]
chapter=root/'tutorial/49_reproducing_papers.md'
text=chapter.read_text(); writeup=(root/'runs/49/WRITEUP.md').read_text()
assert 6000 <= len(text.split())  # no upper bound
assert 800 <= len(writeup.split()) <= 1200
assert text.rstrip().endswith('Next: [Chapter 50: Producing public work →](50_producing_public_work.md)')
for key in ['🧠 Think','🔬 Do','🛠 Build','🗣 Speak','📓 Act']: assert text.count('### '+key)==1
assert text.count('> **Mental model**')==7
abstract='We investigated'+text.split('> We investigated',1)[1].split('\n\n',1)[0]
assert len(abstract.split())==150
missing=[]
for link in re.findall(r'\]\(([^)]+)\)',text):
    if not link.startswith(('https:','http:','#')) and not (chapter.parent/link.split('#')[0]).exists(): missing.append(link)
assert set(missing)=={'50_producing_public_work.md'}
grid=root/'runs/49/grid'; jobs=json.loads((grid/'jobs.json').read_text())
assert len(jobs)==12 and all(j['returncode']==0 for j in jobs)
assert all(j['wall_seconds_including_lock_wait']<140 for j in jobs)
for directory in grid.iterdir():
    if not directory.is_dir(): continue
    cfg=json.loads((directory/'config.json').read_text()); result=json.loads((directory/'result.json').read_text())
    assert result['status']=='complete'
    assert result['tokens']==cfg['steps']*cfg['batch']*cfg['block']
    assert result['compute_proxy']==6*result['params']*result['tokens']
    for name,path in [('scaling49.py',root/'code/research/scaling49.py'),('my_gpt.py',root/'code/lab_gpt/my_gpt.py'),('train_gpt.py',root/'code/lab_gpt/train_gpt.py')]:
        assert cfg['source_sha256'][name]==hashlib.sha256(path.read_bytes()).hexdigest()
print(f'chapter_words={len(text.split())} writeup_words={len(writeup.split())} abstract_words={len(abstract.split())}')
print('researcher_blocks=5 mental_models=7; all required headings and final Next link verified')
print('jobs=12 complete=12; token and compute arithmetic verified; execution source hashes unchanged')
print(f'max_launcher_seconds={max(j["wall_seconds_including_lock_wait"] for j in jobs):.6f}')
print(f'total_launcher_seconds={sum(j["wall_seconds_including_lock_wait"] for j in jobs):.6f}')
print('missing_local_link=50_producing_public_work.md (documented integration target)')
