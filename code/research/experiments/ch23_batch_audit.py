"""Controlled batching audit with exactly the same sentence groups and examples."""
import numpy as np
from rt3_common import cli, module


def run(smoke=False):
    """Separate saved padded cells from claims about speed or translation quality."""
    m = module('wmt14.prepare_data')
    rng = np.random.default_rng(0)
    lengths = rng.integers(3, 61, size=64 if smoke else 512)
    src = [[4]*int(n) for n in lengths]
    tgt = [[5]*int(n + (i % 3)) for i,n in enumerate(lengths)]
    rows = []
    for seed in ([0] if smoke else [0,1,2]):
        buckets = m.bucket_batches(src,tgt,256,np.random.default_rng(seed))
        order = np.random.default_rng(seed).permutation(len(src)).tolist()
        random_groups, offset = [], 0
        for batch in buckets:
            random_groups.append(order[offset:offset+len(batch)]); offset += len(batch)
        for name, batches in [('random_matched_sizes',random_groups),('bucketed',buckets)]:
            assert sorted(i for b in batches for i in b) == list(range(len(src)))
            waste, real, cells = m.padding_waste(src,tgt,batches)
            targets = sum(int((m.collate(src,tgt,b)[2] != m.PAD).sum()) for b in batches)
            rows.append(dict(seed=seed, arm=name, batches=len(batches), real_cells=real,
                             padded_cells=cells, waste=round(waste,6), target_tokens=targets))
    return rows


def main(argv=None):
    return cli(run, 23, ['code/wmt14/prepare_data.py'], argv)

if __name__ == '__main__':
    main()
