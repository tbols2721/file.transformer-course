#!/usr/bin/env python3
"""Check that a reader has created the writing portfolio, not its scientific truth."""
import argparse
from pathlib import Path
from drill import ROOT, CATALOG, check


def gate(base):
    errors = []
    for name, minimum in [('draft.md', 100), ('claim_ledger.md', 60), ('error_log.md', 40)]:
        path = base / name
        if not path.is_file() or len(path.read_text().split()) < minimum:
            errors.append(f'{name}: write your own substantive artifact (at least {minimum} words).')
        elif any(marker in path.read_text().upper() for marker in ['TODO', 'TBD', '[YOUR']):
            errors.append(f'{name}: replace placeholders.')
    if (base / 'draft.md').is_file():
        draft = (base / 'draft.md').read_text().strip()
        refs = ROOT / 'runs/research/reference'
        candidates = list(refs.glob('ch*/reference_abstract.md')) + list((refs / 'writing/part1').glob('abstract_*.md'))
        if any(draft == p.read_text().strip() for p in candidates):
            errors.append('draft.md: a byte copy of an author reference is not your reader draft.')
    for d in CATALOG:
        ok, message = check(d['number'], base / 'drills')
        if not ok:
            errors.append(f'Drill {d["number"]}: {message}')
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT / 'work/writing')
    a = p.parse_args()
    errors = gate(a.root)
    if errors:
        print(f'FAIL: {len(errors)} incomplete portfolio items')
        for error in errors:
            print('- ' + error)
        return 1
    print('PASS: portfolio completion. Human critique must still judge meaning and evidence.')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
