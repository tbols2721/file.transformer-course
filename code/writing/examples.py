#!/usr/bin/env python3
"""Replay the course's literal worked examples and constructed arithmetic."""
from decimal import Decimal
import json
from pathlib import Path
import re
import argparse
ROOT = Path(__file__).resolve().parents[2]
COURSE = ROOT / 'tutorial/00_writing_1_grammar_and_style.md'


def examples():
    return re.findall(r'^```text\n(.*?)^```', COURSE.read_text(), re.M | re.S)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--show', type=int, help='Print the numbered literal example block (1-based).')
    a = p.parse_args()
    blocks = examples()
    if a.show is not None:
        if not 1 <= a.show <= len(blocks):
            p.error(f'--show must be between 1 and {len(blocks)}')
        print(blocks[a.show - 1])
        return
    start, end = Decimal('80'), Decimal('90')
    before, after = Decimal('40'), Decimal('20')
    abstract = ROOT / 'runs/research/reference/writing/part1/abstract_after.md'
    print(json.dumps({'literal_example_blocks': len(blocks),
                      'abstract_after_words': len(abstract.read_text().split()),
                      'accuracy_gain_percentage_points': str(end - start),
                      'accuracy_relative_increase_percent': str((end-start)/start*100),
                      'error_relative_decrease_percent': str((before-after)/before*100)}, sort_keys=True))

if __name__ == '__main__':
    main()
