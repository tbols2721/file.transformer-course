"""Measure legal-window weighting with the chapter's real memmap loader."""
from rt6_common import chapter, cli
import json
import numpy as np


def experiment(out, smoke, device):
    """Hold token windows fixed; compare legal-start and uniform-shard sampling."""
    loader = chapter('data', 'loader')
    files = []
    for name, length, marker in [('short.bin', 17, 1), ('long.bin', 113, 2)]:
        path = out / name
        np.full(length, marker, dtype='<u2').tofile(path)
        files.append(dict(name=name, bytes=path.stat().st_size))
    index = out / 'fixture.index.json'
    index.write_text(json.dumps(dict(dtype='<u2', files=files)))
    n = 256 if smoke else 10000
    rows = []
    for seed in ([0] if smoke else [0, 1, 2]):
        stream = loader.ShardLoader(index, block=16, batch=n, seed=seed)
        x, y = stream.batch_numpy()  # (draws,16), next-token pairs
        naive = np.random.default_rng(seed).integers(0, 2, n)  # (draws,)
        rows.append(dict(seed=seed, weighted_short=int((x[:, 0] == 1).sum()),
                         uniform_short=int((naive == 0).sum()), draws=n,
                         shifted=bool(np.array_equal(x[:, 1:], y[:, :-1])),
                         writable=any(m.flags.writeable for m in stream.maps)))
    return dict(rows=rows, legal_starts=[1, 97], expected_short=1/98,
                scope='constructed shards, not WikiText quality or throughput')


def summarize(r):
    return 'legal_starts=1,97 expected_short_fraction=0.010204\nseed draws weighted_short uniform_short shifted read_only\n' + '\n'.join(
        f"{v['seed']} {v['draws']} {v['weighted_short']} {v['uniform_short']} {v['shifted']} {not v['writable']}" for v in r['rows'])


def main(argv=None):
    return cli(39, experiment, summarize, argv)


if __name__ == '__main__':
    main()
