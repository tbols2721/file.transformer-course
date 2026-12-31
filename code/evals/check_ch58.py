"""Chapter 58 Done-when check: tests YOUR bundle in work/chapters/ch58, not the author's.

PASS needs (1) your 🔬 result format_diagnostic.json from eval_diagnostics.py, covering every
arithmetic item with stable, unique IDs; (2) a portfolio manifest whose copies still match
their recorded hashes; (3) eval_card.md; (4) your own ~150-word abstract.md that names
both the strict arithmetic result and the post-hoc formatting diagnostic (and is not the
author's reference abstract); (5) log.md with a written prediction and a scored
prediction (met / failed / partly met). Prints one line per check; exits 1 on any FAIL.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
from harness import ROOT,READER_OUT,load_task

REFERENCE=ROOT/'runs/research/reference/ch58'


def checks(d):
    _,items=load_task(ROOT/'code/evals/tasks/registry.json','arithmetic')
    ids=[x['id'] for x in items]
    diag=d/'format_diagnostic.json'
    if not diag.exists(): yield 'diagnostic', False, f'{diag.name} missing: run code/evals/eval_diagnostics.py (🔬 Do)'
    else:
        result=json.loads(diag.read_text())
        ok=all([r['id'] for r in result.get(m,{}).get('rows',[])]==ids for m in ['qwen25','qwen3'])
        yield 'diagnostic', ok and len(set(ids))==len(ids), f'qwen25 and qwen3 rows cover all {len(ids)} arithmetic IDs, unique and in order'
    manifest=d/'manifest.json'
    if not manifest.exists(): yield 'manifest', False, f'{manifest.name} missing: run code/evals/portfolio.py (🛠 Build)'
    else:
        rows=json.loads(manifest.read_text())
        bad=[r['copy'] for r in rows if not (ROOT/r['copy']).exists() or hashlib.sha256((ROOT/r['copy']).read_bytes()).hexdigest()!=r['sha256']]
        yield 'manifest', bool(rows) and not bad, f'{len(rows)} hashed files match' if not bad else f'hash mismatch: {bad}'
    card=(d/'eval_card.md').exists()
    yield 'eval_card', card, 'eval_card.md present' if card else 'eval_card.md missing: portfolio.py writes a starter; edit it'
    abstract=d/'abstract.md'
    if not abstract.exists(): yield 'abstract', False, 'abstract.md missing: write your 150-word abstract (🗣 Speak)'
    else:
        text=abstract.read_text().strip(); words=len(text.split())
        reference=(REFERENCE/'abstract.md').read_text().strip() if (REFERENCE/'abstract.md').exists() else None
        lower=text.lower()
        ok=130<=words<=170 and text!=reference and 'strict' in lower and any(k in lower for k in ['bold','post-hoc','diagnostic'])
        yield 'abstract', ok, f'{words} words (130–170), your own text, names the strict result and the post-hoc diagnostic'
    log=d/'log.md'
    if not log.exists(): yield 'log', False, 'log.md missing (📓 Act)'
    else:
        text=log.read_text()
        pred=re.search(r'^Prediction:[ \t]*([^\r\n]+)$',text,re.M)
        score=re.search(r'^Prediction score:[ \t]*(.+)$',text,re.M)
        p_ok=bool(pred) and bool(re.search(r'[A-Za-z0-9]', pred[1])) and not pred[1].strip().startswith(('[', '_'))
        s_ok=bool(score) and not score[1].strip().startswith('[') and bool(re.search(r'\b(met|failed|partly|partially)\b',score[1],re.I))
        yield 'log', p_ok and s_ok, 'log has a written Prediction: line and a scored Prediction score: line (met / failed / partly met)'


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dir',default=str(READER_OUT),help='bundle to check (default work/chapters/ch58)')
    d=Path(ap.parse_args().dir).resolve(); failed=0
    print(f'checking {d}')
    for name,ok,detail in checks(d):
        print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}"); failed+=not ok
    print('Chapter 58 done-when:','PASS' if not failed else f'FAIL ({failed} checks)')
    raise SystemExit(1 if failed else 0)
if __name__=='__main__': main()
