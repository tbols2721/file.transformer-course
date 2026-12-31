"""Reuse Chapter 35 BM25; disclose whether searching ASR or existing outlines."""
import argparse,importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
p=argparse.ArgumentParser()
p.add_argument('--allow-outlines',action='store_true')
p.add_argument('query',nargs='*')
a=p.parse_args()
spec=importlib.util.spec_from_file_location('chapter35',ROOT/'code/19_moe_rag_agents.py')
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
paths=sorted((ROOT/'courses/karpathy').glob('[0-9][0-9]_*/transcript.md'))
if not a.allow_outlines:
    paths=[x for x in paths if list((x.parent/'transcript').glob('*.complete.json'))]
if not paths:
    print('No completed ASR transcripts. Supply audio and complete recognition first.')
    raise SystemExit(2)
docs=[x.read_text() for x in paths]
index=m.BM25(docs)
print(f'corpus={len(paths)} kind={"existing outlines plus any completed ASR" if a.allow_outlines else "completed ASR"}')
queries=[' '.join(a.query)] if a.query else ['backpropagation gradient','tokenizer byte pair','convolution image classification']
for query in queries:
    scores=index.scores(query)
    ranked=sorted(range(len(paths)),key=lambda i:(-scores[i],str(paths[i])))[:3]
    print(query)
    for i in ranked: print(f'  {scores[i]:.4f} {paths[i].parent.name}')
