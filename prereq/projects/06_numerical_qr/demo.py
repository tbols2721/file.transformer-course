"""Run the guide's hand regression example from any working directory.

The printed NumPy representations are illustrative. Mathematical assertions
use the accepted hand values/tolerances; this is not a new frozen experiment.
"""
import numpy as np
from qr import householder_qr, least_squares, qr_metrics


def main():
    a = np.array([[1., 0.], [1., 1.], [1., 2.]])
    b = np.array([1., 2., 2.])
    q, r = householder_qr(a)
    theta = least_squares(a, b)
    diagnostics = qr_metrics(a, q, r)
    print(q.shape, r.shape)
    print(theta)
    print(diagnostics)

    # Independent exact hand derivation: intercept7/6, slope1/2,
    # residual(-1/6,1/3,-1/6), squared residual1/6.
    assert q.shape == (3, 2) and r.shape == (2, 2)
    assert np.max(np.abs(theta - [7 / 6, 1 / 2])) <= 1e-14
    residual = b - a @ theta
    assert np.max(np.abs(residual - [-1 / 6, 1 / 3, -1 / 6])) <= 1e-14
    assert abs(float(residual @ residual) - 1 / 6) <= 1e-14
    assert all(np.isfinite(value) and value <= 1e-13 for value in diagnostics.values())
    print('PASS: shapes, hand coefficients/residual/SSE, orthogonality and reconstruction assertions')


if __name__ == '__main__':
    main()
