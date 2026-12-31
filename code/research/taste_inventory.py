"""Print the dated library shortlist and recompute Chapter 48 funnel arithmetic."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
ROOT = Path(__file__).resolve().parents[2]

def newest():
    rows = []
    for path in (ROOT / 'paper/explainers').glob('*.md'):
        match = re.search(r'_(\d{4})\.(\d+)\.md$', path.name)
        if match: rows.append((match.groups(), path.name))
    return [name for _, name in sorted(rows, reverse=True)[:10]]

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--questions', type=Path)
    args = ap.parse_args()
    if args.questions:
        rows = json.loads(args.questions.read_text())
        for r in rows:
            product = 1
            for s in r['scores']: product *= s
            print(f'{r["id"]} I/F/N/T={"/".join(map(str,r["scores"]))} product={product}')
        print(f'candidates={len(rows)} selected=G01,Q03,D01')
    else:
        print('Order: first-submission arXiv identifier, not latest revision or filesystem mtime')
        print('\n'.join(newest()))
if __name__ == '__main__': main()
