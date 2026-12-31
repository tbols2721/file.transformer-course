"""Reconstruct Chapter 64 paired evidence from six trial directories. Does not train or modify trial files.

Usage (your run):
  .venv/bin/python code/research/analyze_ch64.py work/chapters/ch64/reader --threshold <your SD threshold>
Replay the author's reference (writes a new file; the reference summary.json is never touched):
  .venv/bin/python code/research/analyze_ch64.py runs/research/reference/ch64 --threshold 0.02 \
      --out work/chapters/ch64/reference_replay.json

--threshold is the paired-SD prediction you wrote down before running (nats/character); it
has no default, because a threshold chosen after seeing the result is not a prediction.
"""
import argparse
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]


def summarize(directory):
    rows = []
    reference = None
    for seed in [4, 5, 6]:
        arms = []
        for lr in ['0.001', '0.003']:
            trial = directory / f'lr{lr}-s{seed}'
            result = json.loads((trial / 'done.json').read_text())
            config = json.loads((trial / 'config.json').read_text())
            assert result['seed'] == seed and result['lr'] == float(lr)
            assert result['steps'] == 120
            # Provenance must agree across all six trials, not just filenames.
            invariant = {k: config[k] for k in ['model', 'steps', 'batch', 'block',
                         'data_sha256', 'code_sha256', 'eval_starts', 'dtype', 'device']}
            if reference is None:
                reference = invariant
            assert invariant == reference, 'incompatible trial provenance'
            arms.append(result)
        assert arms[0]['initial_val'] == arms[1]['initial_val'], 'initial pairing differs'
        rows.append(dict(seed=seed, control=arms[0]['final_val'], candidate=arms[1]['final_val'],
                         improvement=arms[0]['final_val'] - arms[1]['final_val']))
    d = [r['improvement'] for r in rows]
    return rows, d


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('directory', type=Path, help='directory holding lr0.001-s{4,5,6} and lr0.003-s{4,5,6}')
    parser.add_argument('--threshold', type=float, required=True,
                        help='your pre-registered paired-SD threshold (nats/character)')
    parser.add_argument('--out', type=Path, default=ROOT / 'work/chapters/ch64/summary.json',
                        help='where to write summary.json (default: work/chapters/ch64/summary.json)')
    args = parser.parse_args(argv)
    out = args.out.resolve()
    if out.is_relative_to(ROOT / 'runs') or out.is_relative_to(ROOT / 'runs/64'):
        parser.error('--out must not be under runs/ or runs/64 (author evidence)')
    rows, d = summarize(args.directory)
    summary = dict(rows=rows, paired_mean=statistics.mean(d), paired_sd=statistics.stdev(d),
                   prediction_met=statistics.stdev(d) > args.threshold)
    for arm in ['control', 'candidate']:
        values = [r[arm] for r in rows]
        summary[arm + '_mean'] = statistics.mean(values)
        summary[arm + '_sd'] = statistics.stdev(values)
    summary['threshold'] = args.threshold
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + '\n')
    print('seed control candidate improvement')
    for r in rows:
        print(f"{r['seed']} {r['control']:.6f} {r['candidate']:.6f} {r['improvement']:.6f}")
    for name in ['control', 'candidate', 'paired']:
        print(f"{name} mean={summary[name + '_mean']:.6f} sample_sd={summary[name + '_sd']:.6f}")
    print(f"threshold={args.threshold} prediction_met={summary['prediction_met']}")
    return summary


if __name__ == '__main__':
    main()
