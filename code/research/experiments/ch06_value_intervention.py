"""Change one future value while keeping Chapter 6.3 queries and keys fixed."""
import numpy as np
from rt1_common import load, main as cli
SOURCES = ['code/01_attention_numpy.py']

def run(smoke=False):
    """Measure direct value routing with and without a causal mask."""
    m = load(SOURCES[0])
    q = np.array([[2.,0.],[0.,1.],[1.,1.]])  # (tokens=3, dk=2)
    k = np.array([[0.,1.],[2.,0.],[1.,1.]])  # (tokens=3, dk=2)
    v = np.array([[1.,0.],[0.,2.],[1.,1.]])  # (tokens=3, dv=2)
    changed = v.copy(); changed[2, 0] += 10
    rows = []
    for name, mask in [('open', None), ('causal', np.tril(np.ones((3,3), dtype=bool)))]:
        out, a = m.scaled_dot_product_attention(q,k,v,mask)
        modified, a2 = m.scaled_dot_product_attention(q,k,changed,mask)
        delta = modified-out  # (tokens=3, dv=2)
        error = abs(delta[:,0]-10*a[:,2]).max()
        assert error < 1e-12 and np.array_equal(a,a2)
        rows.append([name, float(a[0,2]), float(delta[0,0]), float(abs(delta[:2]).max()), float(error)])
    assert rows[1][3] == 0 and rows[0][3] > 0
    return dict(columns=['mask', 'A_0_2', 'delta_O_0_0', 'earlier_max_delta', 'routing_error'], rows=rows)

def main(argv=None):
    return cli(run, '06', SOURCES, argv)
if __name__ == '__main__':
    main()
