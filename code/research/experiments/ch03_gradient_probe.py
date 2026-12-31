"""Probe the chapter's trained NumPy XOR gradient at several step sizes."""
import numpy as np
from rt1_common import load, main as cli
SOURCES = ['code/00_neural_net_numpy.py']

def run(smoke=False):
    """Run the original training loop, then compare all first-layer weights."""
    m = load(SOURCES[0])
    rows = []
    for eps in (1e-2, 1e-4, 1e-6):
        numerical = np.zeros_like(m.W1)  # (input=2, hidden=8)
        crossing_probes = 0
        for index in np.ndindex(m.W1.shape):
            plus, minus = m.W1.copy(), m.W1.copy()
            plus[index] += eps
            minus[index] -= eps
            crossing_probes += int(np.any((m.X @ plus + m.b1 > 0) != (m.X @ minus + m.b1 > 0)))
            numerical[index] = (m.loss_fn(plus)-m.loss_fn(minus))/(2*eps)
        rows.append([eps, float(abs(numerical-m.dW1).max()), float(np.linalg.norm(m.dW1)), crossing_probes])
    assert min(row[1] for row in rows) < 1e-8
    return dict(columns=['epsilon', 'max_gradient_error', 'analytic_norm', 'probes_crossing_ReLU_boundary'], rows=rows, chapter_stdout=m._rt1_stdout)

def main(argv=None):
    return cli(run, '03', SOURCES, argv)
if __name__ == '__main__':
    main()
