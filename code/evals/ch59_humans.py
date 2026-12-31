"""Blind annotation packet and honest ingestion. Never fabricate human ratings."""
import argparse
import json
import random
from pathlib import Path
from ch59_data import pairs
from ch59_metrics import cohen,fleiss
from ch59_run import resolve_out
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'work/chapters/ch59'  # yours; runs/59 is the reference


def packet():
    rng=random.Random(59);source=pairs();rng.shuffle(source);rows=[];key=[]
    for i,r in enumerate(source):
        swap=bool(rng.randrange(2));identifier=f'blind{i:02}'
        rows.append(dict(id=identifier,question=r['question'],a=r['b'] if swap else r['a'],b=r['a'] if swap else r['b'],human_1=None,human_2=None,human_3=None,notes=''))
        key.append(dict(id=identifier,source_id=r['id'],swap=swap))
    (OUT/'human_packet.json').write_text(json.dumps(rows,indent=2)+'\n');(OUT/'human_key.json').write_text(json.dumps(key,indent=2)+'\n')
    print(f'blind_items={len(rows)} seed=59 human_ratings=0')


def score(path):
    rows=json.loads(Path(path).read_text());labels=('A','B','TIE');counts=[]
    if len(rows)!=50 or {r['id'] for r in rows}!={f'blind{i:02}' for i in range(50)}:raise ValueError('need all 50 expected packet IDs')
    for r in rows:
        votes=[r.get(f'human_{i}') for i in (1,2,3)]
        if any(v not in labels for v in votes):raise ValueError('missing human rating; no imputation')
        counts.append([votes.count(v) for v in labels])
    result=dict(cohen_1_2=cohen([r['human_1'] for r in rows],[r['human_2'] for r in rows]),fleiss=fleiss(counts),provenance='submitted ratings; human authorship must be documented separately')
    (OUT/'human_agreement.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--ratings');p.add_argument('--out',default='work/chapters/ch59',help='output directory (default: yours; runs/59 is the reference)');a=p.parse_args()
    OUT=resolve_out(a.out);score(a.ratings) if a.ratings else packet()
