"""Reanalyse saved ARC item scores with paired bootstrap and both decision rules."""
from rt6_common import ROOT, chapter, cli, digest
import json
import numpy as np


def experiment(out, smoke, device):
    """Change only answer-length normalization; retain question pairing."""
    stats = chapter('eval', 'bootstrap_ci')
    if smoke:
        raw = np.array([1, 1, 0, 0], dtype=float)
        norm = np.array([1, 0, 1, 0], dtype=float)
        ids = list(range(len(raw)))
        source = 'explicit correctness fixture'
    else:
        paths = sorted((ROOT/'runs/42/arc_easy').rglob('samples_arc_easy*.jsonl'))
        if len(paths) != 1:
            raise ValueError('need exactly one Ch42 ARC sample file; run Chapter 42 first')
        samples = [json.loads(line) for line in paths[0].read_text().splitlines()]
        raw, norm = np.array([s['acc'] for s in samples]), np.array([s['acc_norm'] for s in samples])
        ids = [s['doc_id'] for s in samples]
        source = dict(path=str(paths[0].relative_to(ROOT)), sha256=digest(paths[0]))
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate question IDs inflate the sample count')
    paired = stats.paired_ci(norm, raw, seed=0, resamples=256 if smoke else 10000)
    rows = [dict(id=i, raw=float(a), normalized=float(b)) for i,a,b in zip(ids,raw,norm)]
    (out/'items.json').write_text(json.dumps(rows, indent=2)+'\n')
    return dict(source=source, raw=float(raw.mean()), normalized=float(norm.mean()), paired=paired,
                gains=int(((norm-raw)>0).sum()), losses=int(((norm-raw)<0).sum()))


def summarize(r):
    p = r['paired']
    return (f"items={p['n']} raw_accuracy={r['raw']:.6f} normalized_accuracy={r['normalized']:.6f}\n"
            f"gains={r['gains']} losses={r['losses']} delta={p['mean']:.6f} paired95=[{p['low']:.6f},{p['high']:.6f}]")


def main(argv=None):
    return cli(42, experiment, summarize, argv)


if __name__ == '__main__':
    main()
