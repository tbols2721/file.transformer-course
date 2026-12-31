"""Read-only schema audit of available prepared translation output."""
import json
from pathlib import Path
import torch
root=Path('code/wmt14/data/multi30k')
results={}
for split in ('train','valid','test'):
    p=root/f'{split}.pt'
    if not p.exists():
        results[split]={'available':False}
        continue
    obj=torch.load(p,weights_only=True)
    assert set(obj)=={'src','tgt'} and len(obj['src'])==len(obj['tgt'])
    assert all(isinstance(seq,list) and all(type(x) is int and x>=0 for x in seq)
               for side in obj.values() for seq in side)
    results[split]={'available':True,'pairs':len(obj['src']),'schema':'paired nonnegative integer lists'}
print(json.dumps(results,indent=2))
