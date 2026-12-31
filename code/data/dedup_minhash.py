"""Small deterministic MinHash + banded LSH; confirm candidates by exact Jaccard."""
import hashlib, re
import numpy as np
from collections import defaultdict
PRIME = 4294967291

def shingles(text, width=5):
    words = re.findall(r'\w+', text.casefold())
    return {' '.join(words[i:i+width]) for i in range(max(0,len(words)-width+1))}

def jaccard(a,b):
    return len(a & b)/len(a | b) if a or b else 1.0

class MinHashLSH:
    def __init__(self, size=32, rows=4, threshold=.85):
        if size % rows: raise ValueError('signature size must divide into bands')
        self.size,self.rows,self.threshold = size,rows,threshold
        rng = np.random.default_rng(0)
        self.a = rng.integers(1,PRIME,size,dtype=np.uint64)
        self.b = rng.integers(0,PRIME,size,dtype=np.uint64)
        self.buckets=defaultdict(list); self.texts={}; self.comparisons=0
    def signature(self, values):
        if not values: return None
        x = np.array([int.from_bytes(hashlib.blake2b(s.encode(),digest_size=4).digest(),'little') % PRIME for s in sorted(values)],dtype=np.uint64)
        return tuple(int(((a*x+b)%PRIME).min()) for a,b in zip(self.a,self.b))
    def duplicate(self, text, key):
        values = shingles(text); sig = self.signature(values)
        if sig is None: return None  # short text must not collapse into one empty bucket
        keys=[(i//self.rows,sig[i:i+self.rows]) for i in range(0,self.size,self.rows)]
        candidates=set(c for band in keys for c in self.buckets[band])
        for candidate in sorted(candidates):
            self.comparisons+=1
            if jaccard(values,shingles(self.texts[candidate]))>=self.threshold:
                return candidate
        self.texts[key]=text
        for band in keys: self.buckets[band].append(key)
        return None

if __name__=='__main__':
    a={'a','b','c','d'}; b={'b','c','d','e'}; m=MinHashLSH(size=128)
    sa,sb=m.signature(a),m.signature(b)
    print('intersection',len(a&b),'union',len(a|b),'Jaccard',jaccard(a,b),'estimate',sum(x==y for x,y in zip(sa,sb))/128)
    for s in [.5,.85,1.0]: print('similarity',s,'candidate_probability',1-(1-s**4)**8)
