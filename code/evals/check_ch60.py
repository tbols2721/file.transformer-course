"""Chapter 60 Done-when check for YOUR portfolio, work/chapters/ch60/ (not the author's
reference in runs/research/reference/ch60/). CPU only, a few seconds; no training.

  OMP_NUM_THREADS=4 .venv/bin/python code/evals/check_ch60.py [--dir work/chapters/ch60]

Checks: your measure_ch60.py receipt (all named invariants recorded), a log with a filled
numerical prediction and its score, your own ~150-word abstract with a measured number,
and fresh reruns of the two deliberate-failure demos (shrinking fails with tokens=[0];
the mask mutant is killed). Run the pytest suite separately (see the chapter).
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def log_problems(log):
    """A filled 'Prediction:' line with a number, and a 'Prediction score:' line."""
    problems = []
    pred = re.search(r'^\W*Prediction\W*:\s*(.+)$', log, re.M | re.I)
    if not pred or '____' in pred.group(1) or not re.search(r'\d', pred.group(1)):
        problems.append('log.md: write a "Prediction: <number> ..." line before running')
    score = re.search(r'^\W*Prediction score\W*:\s*(.+)$', log, re.M | re.I)
    if not score or '____' in score.group(1) or len(score.group(1).split()) < 2:
        problems.append('log.md: add a "Prediction score: ..." line comparing prediction and result')
    return problems


def abstract_problems(text, reference):
    """About 150 words, at least one measured number, and not the reference abstract."""
    n = len(text.split())
    problems = []
    if not 120 <= n <= 180:
        problems.append(f'abstract.md: {n} words; write about 150 (120–180)')
    if not re.search(r'\d', text):
        problems.append('abstract.md: state at least one measured number')
    if reference and ' '.join(text.split()) == ' '.join(reference.split()):
        problems.append('abstract.md: this is the reference abstract; write your own')
    return problems


def chapter_abstract(path, start, end):
    """The reference abstract printed in the chapter, used only to reject a copy."""
    try:
        block = path.read_text().split(start, 1)[1].split(end, 1)[0]
    except (OSError, IndexError):
        return ''
    return ' '.join(line.lstrip('> ').strip() for line in block.strip().splitlines())


def main():
    ap = argparse.ArgumentParser(description='Chapter 60 Done-when check')
    ap.add_argument('--dir', type=Path, default=ROOT / 'work/chapters/ch60')
    d = ap.parse_args().dir
    if d.resolve().is_relative_to(ROOT / 'runs'):
        ap.error('check your own portfolio, not the author reference')
    problems = []
    try:
        m = json.loads((d / 'measurements.json').read_text())
        if not m.get('invariants') or m.get('total') != len(m['invariants']):
            problems.append('measurements.json: not a measure_ch60.py receipt')
        else:
            print(f"measurements: {m['passed']}/{m['total']} named invariants, cached_delta {m['cached_delta']}")
    except (OSError, ValueError) as exc:
        problems.append(f'measurements.json missing or unreadable ({exc.__class__.__name__}); run measure_ch60.py')
    log = (d / 'log.md').read_text() if (d / 'log.md').is_file() else ''
    problems += log_problems(log) if log else ['log.md missing']
    reference = chapter_abstract(ROOT / 'tutorial/60_testing_ml_code.md',
                                 'A measured-result abstract to revise:', 'Research-discussion')
    abstract = (d / 'abstract.md').read_text() if (d / 'abstract.md').is_file() else ''
    problems += abstract_problems(abstract, reference) if abstract else ['abstract.md missing']
    env = {**os.environ, 'OMP_NUM_THREADS': '4'}
    shrink = subprocess.run([sys.executable, str(HERE / 'shrink_demo.py')],
                            capture_output=True, text=True, timeout=60, env=env)
    if shrink.returncode == 0 or 'tokens=[0]' not in shrink.stderr:
        problems.append('shrink_demo.py: expected a failing run with counterexample tokens=[0]')
    mutant = subprocess.run([sys.executable, str(HERE / 'mutation_ch60.py')],
                            capture_output=True, text=True, timeout=60, env=env)
    if mutant.returncode != 0 or 'KILLED' not in mutant.stdout:
        problems.append('mutation_ch60.py: the mask mutant was not killed')
    if problems:
        print('NOT DONE:\n- ' + '\n- '.join(problems))
        raise SystemExit(1)
    print('shrinking counterexample tokens=[0]; mask mutant killed')
    print('DONE: your receipt, scored prediction and abstract are in', d)


if __name__ == '__main__':
    main()
