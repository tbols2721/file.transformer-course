#!/usr/bin/env python3
"""Three independent structured versions of the chapter's shell queries."""
from pathlib import Path
import json
import re
ROOT=Path(__file__).resolve().parents[3]
blocks=re.findall(r'^```bash\n(.*?)^```\s*$',(ROOT/'runs/28b_session_commands.md').read_text(),re.M|re.S)
print(f'blocks={len(blocks)} pipe-text={sum("|" in block for block in blocks)}')
for p in sorted((ROOT/'runs/36').glob('sweep-*/metrics.jsonl')):
    rows=[json.loads(line) for line in p.read_text().splitlines()]
    print(p.parent.relative_to(ROOT),min(row['val_loss'] for row in rows),sep='\t')
for world in (1,2,4):
    values=re.findall(r'\s(\d+) tok/s',(ROOT/f'runs/multigpu/ddp-{world}.txt').read_text())
    if not values: raise ValueError(f'no throughput observations: {world}')
    print(world,int(values[-1]))
