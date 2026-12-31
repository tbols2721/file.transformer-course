#!/usr/bin/env python3
"""Completion gate for open-ended writing drills; never claims semantic grading."""
import argparse
import json
from pathlib import Path
import re
import sys
ROOT = Path(__file__).resolve().parents[3]
CATALOG = json.loads(Path(__file__).with_name('drills.json').read_text())


def check(number, base=None):
    base = Path(base) if base else ROOT / 'work/writing/drills'
    target = base / f'{number:02}.md'
    if not target.is_file():
        return False, f'Missing reader answer: {target}'
    text = target.read_text()
    drill = CATALOG[number - 1]
    for heading in ('Answer', 'Reason', 'Rule'):
        if not re.search(rf'^## {heading}\s*\n\S', text, re.M):
            return False, f'Add ## {heading} followed by your own text.'
    if drill['rule'] not in text:
        return False, f'Explain {drill["rule"]} in your Rule section.'
    if len(text.split()) < 25 or re.search(r'\b(?:TODO|TBD)\b|\[your', text, re.I):
        return False, 'Replace placeholders and explain the meaning of your repair.'
    return True, 'Completion gate only. Compare the model answer and obtain critique for correctness.'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('number', type=int, choices=range(1, 61))
    group = p.add_mutually_exclusive_group()
    group.add_argument('--check', action='store_true')
    group.add_argument('--solution', action='store_true')
    a = p.parse_args()
    d = CATALOG[a.number - 1]
    if a.solution:
        print(d['answer'] + '\nReason: ' + d['reason'] + '\nRule: ' + d['rule'])
        return 0
    if a.check:
        ok, message = check(a.number)
        print(('PASS: ' if ok else 'FAIL: ') + message)
        return 0 if ok else 1
    print(f'Drill {a.number:02}, level {d["level"]}, {d["rule"]}\n{d["prompt"]}')
    print(f'Write work/writing/drills/{a.number:02}.md with ## Answer, ## Reason, and ## Rule.')
    print('Use --check for completion, then --solution for comparison; multiple correct rewrites are possible.')
    return 0

if __name__ == '__main__':
    sys.exit(main())
