"""Chapter 61 Done-when check for YOUR portfolio, work/chapters/ch61/ (not the author's
reference in runs/research/reference/ch61/). CPU only, a few seconds; no model loading.

  OMP_NUM_THREADS=4 .venv/bin/python code/evals/check_ch61.py [--dir work/chapters/ch61]

Checks: your flake experiment (50 sampled + 50 greedy attempts in evidence/flakes.json),
your gate fixtures and result store (both fixture records, no duplicates), a fresh gate
call that must refuse an incompatible record, a README, a log with a filled prediction
and its score, and your own ~150-word abstract. The optional 🔬 extension
(ch58/gate.json, Chapter 58 Qwen3 vs Qwen2.5) is reported if present. Run the Make
targets separately (see the chapter).
"""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'infra61'))
from check_ch60 import abstract_problems, chapter_abstract, log_problems  # noqa: E402
from gate import gate  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description='Chapter 61 Done-when check')
    ap.add_argument('--dir', type=Path, default=ROOT / 'work/chapters/ch61')
    d = ap.parse_args().dir
    if d.resolve().is_relative_to(ROOT / 'runs'):
        ap.error('check your own portfolio, not the author reference')
    ev, problems = d / 'evidence', []
    try:
        f = json.loads((ev / 'flakes.json').read_text())
        if f.get('n') != 50 or len(f.get('rows', [])) != 50 or len(f.get('greedy_rows', [])) != 50:
            problems.append('evidence/flakes.json: expected 50 sampled and 50 greedy attempts')
        else:
            print(f"flakes: sampled failures {f['failures']}/50, greedy failures {f['greedy_failures']}/50")
    except (OSError, ValueError) as exc:
        problems.append(f'evidence/flakes.json missing ({exc.__class__.__name__}); run experiments.py flakes')
    try:
        cand = json.loads((ev / 'candidate.json').read_text())
        base = json.loads((ev / 'baseline.json').read_text())
        policy = json.loads((ev / 'gate_config.json').read_text())
        broken = dict(base, protocol_hash='changed-protocol')
        try:
            gate(cand, broken, policy)
            problems.append('gate accepted an incompatible protocol_hash')
        except ValueError as exc:
            print(f'gate refuses incompatible record: {exc}')
    except (OSError, ValueError) as exc:
        problems.append(f'gate fixtures missing ({exc.__class__.__name__}); run experiments.py arithmetic')
    if (ev / 'results.duckdb').is_file():
        import duckdb
        with duckdb.connect(str(ev / 'results.duckdb'), read_only=True) as db:
            rows = db.execute('SELECT model, count(*) FROM results GROUP BY model ORDER BY model').fetchall()
        if rows != [('fixture-baseline', 1), ('fixture-candidate', 1)]:
            problems.append(f'results.duckdb: expected one row per fixture, found {rows}')
        else:
            print('results.duckdb: both fixture records, no duplicates')
    else:
        problems.append('evidence/results.duckdb missing; run experiments.py database')
    if not (d / 'README.md').is_file():
        problems.append('README.md missing (measured execution vs unverified deployment)')
    log = (d / 'log.md').read_text() if (d / 'log.md').is_file() else ''
    problems += log_problems(log) if log else ['log.md missing']
    reference = chapter_abstract(ROOT / 'tutorial/61_eval_and_test_infrastructure.md',
                                 '**Measured-result abstract:**', '“Why not gate')
    abstract = (d / 'abstract.md').read_text() if (d / 'abstract.md').is_file() else ''
    problems += abstract_problems(abstract, reference) if abstract else ['abstract.md missing']
    ext = d / 'ch58' / 'gate.json'
    print('extension (Ch58 gate):', json.loads(ext.read_text())['decision'] if ext.is_file() else 'not run (optional)')
    if problems:
        print('NOT DONE:\n- ' + '\n- '.join(problems))
        raise SystemExit(1)
    print('DONE: your flakes, gate, result store, scored prediction and abstract are in', d)


if __name__ == '__main__':
    main()
