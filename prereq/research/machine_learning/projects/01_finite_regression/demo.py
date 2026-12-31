"""Deterministic hand algebra, checked QR and retained-result reading; no PRNG."""
from fractions import Fraction as F
import math
import sys

from replay_portable import checked_backend, inspect_package


def main():
    base, captured, record = inspect_package()
    x, y = tuple(map(F, (0, 1, 2))), tuple(map(F, (1, 2, 2)))
    n, sx, sy = F(len(x)), sum(x), sum(y)
    sxx, sxy = sum(v*v for v in x), sum(a*b for a, b in zip(x, y))
    determinant = n*sxx-sx*sx
    intercept = (sy*sxx-sx*sxy)/determinant
    slope = (n*sxy-sx*sy)/determinant
    residuals = tuple(target-(intercept+slope*feature) for feature, target in zip(x, y))
    sse = sum(v*v for v in residuals)
    constant = sy/n
    constant_sse = sum((target-constant)**2 for target in y)
    assert (intercept, slope, sse, sse/n, constant, constant_sse/n) == (F(7, 6), F(1, 2), F(1, 6), F(1, 18), F(5, 3), F(2, 9))
    assert sum(residuals) == 0 and sum(feature*residual for feature, residual in zip(x, residuals)) == 0
    with checked_backend(captured) as (modules, counters):
        import numpy as np
        fitted = modules["models"].solve_design(np.array([[1., 0.], [1., 1.], [1., 2.]]), np.array([1., 2., 2.]))
        assert all(math.isclose(float(a), float(b), rel_tol=0., abs_tol=1e-14) for a, b in zip(fitted, (intercept, slope)))
        print("Hand rows only: (0,1) and (1,2) are outside the principal population support")
        print(f"Exact coefficients: intercept={intercept}, slope={slope}")
        print("Exact observed-minus-fitted residuals:", ", ".join(map(str, residuals)))
        print(f"Exact line SSE={sse}, MSE={sse/n}; constant={constant}, MSE={constant_sse/n}")
        print("Both normal-equation residual sums: 0; accepted QR agrees within 1e-14")
        print("Forbidden generation calls:", counters["forbidden_generation_calls"])
    selected = record["selected_test"]
    print("Stored study only: selected", selected["selected_kind"], "with coefficient", record["candidates"][0]["model"]["coefficients"][0])
    print("Stored validation normalized losses:", ", ".join(str(v["mean_clipped_normalized_loss"]) for v in record["seal"]["payload"]["validation_metrics"]))
    print("Stored selected test normalized loss:", selected["metrics"]["mean_clipped_normalized_loss"])
    print("Hand calculation/record reading is not a new study or a full replay")
    _, after, _ = inspect_package(base)
    if after != captured:
        raise ValueError("retained bytes changed during demo")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as error:
        print("BLOCKED: " + str(error), file=sys.stderr)
        raise SystemExit(2)
