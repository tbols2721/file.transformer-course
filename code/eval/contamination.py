"""Word n-gram overlap as an audit signal, not a detector of all leakage."""
import argparse
import json
import re
from pathlib import Path


def words(text):
    return re.findall(r'\w+',text.casefold())


def grams(text,n):
    if n<1:
        raise ValueError('n must be positive')
    w=words(text)
    return {tuple(w[i:i+n]) for i in range(max(0,len(w)-n+1))}


def overlap(corpus,items,n=8):
    # Keep document boundaries: do not invent grams across separate documents.
    index=set().union(*(grams(doc,n) for doc in corpus))
    rows=[]
    for i,text in enumerate(items):
        g=grams(text,n); hits=sorted(g & index)
        rows.append({'item':i,'ngrams':len(g),'matched':len(hits),'flagged':bool(hits),
                     'examples':[' '.join(h) for h in hits[:3]]})
    return {'n':n,'corpus_unique_ngrams':len(index),'items':len(rows),
            'flagged':sum(r['flagged'] for r in rows),'rows':rows}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--corpus',required=True,help='JSON list of document strings')
    ap.add_argument('--benchmark',required=True,help='JSON list of item strings')
    ap.add_argument('--n',type=int,default=8)
    ap.add_argument('--out',required=True)
    a=ap.parse_args()
    r=overlap(json.loads(Path(a.corpus).read_text()),json.loads(Path(a.benchmark).read_text()),a.n)
    Path(a.out).write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps({k:v for k,v in r.items() if k!='rows'}))
    print('positive_control',json.dumps(overlap(['a shared phrase in a corpus document'],['a shared phrase in a corpus document'],4)))


if __name__=='__main__':
    main()
