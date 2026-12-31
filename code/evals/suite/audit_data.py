"""Streaming raw WMT14 pair audit, keeping only digests; no corpus mutation."""
import argparse
import hashlib
import itertools
from .support import ROOT, write, sha


def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',default='work/chapters/ch62/wmt-audit.json')
    a=p.parse_args()  # archived evidence: --out runs/62/wmt-audit.json
    root=ROOT/'code/wmt14/data/wmt14'; seen={}; result={}; train=set()
    for split in ('train','valid','test'):
        hashes=set(); count=duplicates=leaks=blank=0
        with (root/f'{split}.en').open() as src,(root/f'{split}.de').open() as tgt:
            for a,b in itertools.zip_longest(src,tgt):
                if a is None or b is None: raise ValueError('parallel file cardinality mismatch')
                pair=[' '.join(x.casefold().split()) for x in (a,b)]
                key=hashlib.sha256('\0'.join(pair).encode()).digest()
                count+=1; duplicates+=key in hashes; leaks+=key in train
                blank+=not all(pair); hashes.add(key)
        result[split]=dict(rows=count,normalized_pair_duplicates=duplicates,train_pair_overlap=leaks,blank_pairs=blank)
        if split=='train': train=hashes
        else: seen[split]=hashes
    result['valid_test_pair_overlap']=len(seen['valid'] & seen['test'])
    result['definition']='casefold + whitespace collapse; paired text SHA256, not near-duplicate or source-only audit'
    write(ROOT/a.out,result)
    for key,value in result.items(): print(key,value)

if __name__=='__main__': main()
