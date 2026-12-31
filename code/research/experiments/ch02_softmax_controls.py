"""Distinguish a common score shift from a change of score scale."""
import numpy as np
from rt1_common import load, main as cli
SOURCES = ['code/01_attention_numpy.py']

def run(smoke=False):
    """Compare fixed float64 scores; no random sampling or training."""
    m = load(SOURCES[0])
    scores = np.array([2., 1., .1])  # (keys,)
    base = m.softmax(scores)
    rows = []
    for name, values in [('baseline', scores), ('shift+1000', scores + 1000), ('scale*2', scores * 2)]:
        p = m.softmax(values)  # (keys,)
        rows.append([name, float(p.max()), float(p.sum()), float(abs(p-base).max())])
    assert rows[1][3] < 1e-12 and rows[2][1] > rows[0][1]
    return dict(columns=['arm', 'max_probability', 'sum', 'max_abs_delta'], rows=rows)

def main(argv=None):
    return cli(run, '02', SOURCES, argv)
if __name__ == '__main__':
    main()
