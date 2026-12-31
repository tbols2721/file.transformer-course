"""CPU checks for Math Foundations part 1.

Each item function reproduces its standalone textbook snippet.
Run --item all for examples, --item experiment for geometric convergence.
No training, network, or accelerator is used.
"""
from __future__ import annotations
import argparse
import contextlib
import csv
from fractions import Fraction
import io
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]


def item_numbers():
    from fractions import Fraction
    import numpy as np
    print(Fraction(1, 10) + Fraction(2, 10))
    print(0.1 + 0.2, 0.1 + 0.2 == 0.3)
    a, b, c = np.float64(1e16), np.float64(-1e16), np.float64(1)
    print((a + b) + c, a + (b + c))


def item_place():
    from fractions import Fraction
    import numpy as np
    print(3 * 100 + 0 * 10 + 7 + 2 / 10 + 5 / 100)
    print(f'{307.25:.4e}', 1e-3)
    print(Fraction(1, 2**11), np.float64(2)**-11)


def item_signed():
    import numpy as np
    print(-4 * (3 - 8) - (-2)**2)
    print(-2**2, (-2)**2)
    print(18 / 3 * 2, 18 / (3 * 2))
    print(np.sign([-3, 0, 2]).tolist())


def item_fractions():
    from fractions import Fraction
    import numpy as np
    parts = [Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)]
    print(sum(parts))
    print(np.array([int(120 * p) for p in parts]).tolist())
    print(Fraction(3, 4) / Fraction(1, 2))


def item_percent():
    from fractions import Fraction
    import numpy as np
    print(60 - 48, 100 * Fraction(60 - 48, 48))
    print(Fraction(8 + 20, 10 + 40))
    print(np.average([0.8, 0.5], weights=[10, 40]))
    print((80 + 50) / 2, 2.75 * 60)


def item_powers():
    import numpy as np
    print(6 / np.sqrt(4))
    print(4**2, 8**2, 8**2 / 4**2)
    print(np.sqrt((-3)**2), 8**(2 / 3))
    print(2**3 * 2**2, (2**3)**2)


def item_equations():
    import numpy as np
    x = (10 + 5) / (5 - 2)
    print(x, 5 * (x - 1), 2 * x + 10)
    candidates = np.array([4, 5, 6])
    print((5 * (candidates - 1)).tolist(), (2 * candidates + 10).tolist())
    print((5 * (candidates - 1) == 2 * candidates + 10).tolist())
    x = (13 + 5) / (5 - 2)
    print(x, 5 * (x - 1), 2 * x + 13)
    x = -2
    print(2 * x**2 - 3 * x + 1)
    x = (26 - 5) / 3
    print(x, 3 * x + 5)
    for x in [0, 6]:
        print(x, x**2, 6 * x)
    for a, b, c in [(3, 5, 26), (0, 5, 5), (0, 5, 26), (2, 0, 1)]:
        if a != 0:
            print((a, b, c), "one real solution:", (c - b) / a)
        elif b == c:
            print((a, b, c), "every real input")
        else:
            print((a, b, c), "no solution")


def item_equation_practice():
    from fractions import Fraction
    x = -3
    print("evaluation:", 2 * x**2 - 3 * x + 1)
    x = Fraction(43 - 7, 4)
    print("scaffolded:", x, 4 * x + 7)
    for x in [-4, 0]:
        print("quadratic:", x, x**2, -4 * x)
    x = Fraction(14 + 5, 5 - 2)
    print("changed constant:", x, 5 * (x - 1), 2 * x + 14)
    for t in [2, 5, 6]:
        a = t - 2
        if a != 0:
            x = Fraction(10 - 4, a)
            print("parameter:", t, x, a * x + 4, "integer:", x.denominator == 1)
            print("right side four:", t, Fraction(4 - 4, a))
        else:
            print("parameter:", t, "no solution")
            print("right side four:", t, "every real input")


def item_inequalities():
    import numpy as np
    n = np.arange(8)
    print(n[5 + 3 * n <= 20].tolist())
    print(173 // 15, 173 % 15, int(np.ceil(173 / 15)))
    print(-7 // 3, int(-7 / 3))


def item_sets():
    import numpy as np
    a, b = {1, 2, 4}, {2, 3, 4}
    print(sorted(a | b), sorted(a & b))
    print(len(a) + len(b) - len(a & b))
    x = np.array([1.5, 2.0, 2.5])
    print((x != 2).tolist())


def item_logic():
    import numpy as np
    x = np.array([-1, 0, 1])
    print(bool(np.all(x**2 >= 0)), bool(np.all(x**2 > 0)))
    print(bool(np.any(x**2 == 1)))
    print(all([]), any([]))


def item_direct():
    from fractions import Fraction
    import numpy as np
    print(3 + 5, (3 + 5) % 2 == 0)
    x = Fraction(1, 2)
    print(x**2, x, x**2 >= x)
    print(np.square([-2, -1, 0, 1, 2]).tolist())


def item_contradiction():
    import numpy as np
    n = 6
    print(sum(range(1, n + 1)), n * (n + 1) // 2)
    odd = np.array([-3, -1, 1, 3])
    print((odd**2 % 2).tolist())


def item_functions():
    import numpy as np
    x = np.array([-2, -1, 0, 1, 2])
    y = x**2
    print(list(zip(x.tolist(), y.tolist())))
    print(sorted(set(y.tolist())))


def item_composition():
    import numpy as np
    f = lambda x: x + 1
    g = lambda x: 2 * x
    print(g(f(3)), f(g(3)))
    x = np.array([-1., 0., 5.])
    print(((4 * x - 8 + 8) / 4).tolist())


def item_piecewise():
    import numpy as np
    x = np.array([-2, 0, 3])
    print(np.maximum(0, x).tolist())
    scores = np.array([1, 4, 4])
    print(scores.max(), int(scores.argmax()))
    print(np.flatnonzero(scores == scores.max()).tolist())


def item_slopes():
    import numpy as np
    m = (13 - 7) / (5 - 2)
    b = 7 - m * 2
    print(m, b, m * 4 + b)
    h = np.array([1., 0.5, 0.25])
    print(((2 * (4 + h) + 3 - (2 * 4 + 3)) / h).tolist())


def item_systems():
    import numpy as np
    a = np.array([[1., 1.], [2., 1.]])  # (2, 2): equation coefficients
    rhs = np.array([7., 11.])  # (2,): right sides
    solution = np.linalg.solve(a, rhs)  # (2,): x, y
    print(solution.tolist(), (a @ solution).tolist())


def item_polynomials():
    import numpy as np
    x = 3
    print((2 * x - 3) * (x + 4), 2 * x**2 + 5 * x - 12)
    allowed = np.array([0., 1., 2., 4.])
    print(((allowed**2 - 9) / (allowed - 3)).tolist())


def item_quadratics():
    import numpy as np
    theta = np.array([2, 3, 4, 5, 6])
    loss = (theta - 2)**2 + (theta - 6)**2
    print(loss.tolist())
    print((2 * (theta - 4)**2 + 8).tolist())
    print(int(theta[loss.argmin()]), int(loss.min()))


def item_absolute():
    import numpy as np
    error = -2 - 3
    print(error, abs(error), error**2)
    path = np.array([0, 2, 1])
    print(int(np.abs(np.diff(path)).sum()), abs(int(path[-1] - path[0])))


def item_exponentials():
    import numpy as np
    z = np.array([0., np.log(2)]) + 1000
    with np.errstate(over='ignore'):
        print(np.exp(z).tolist())
    weights = np.exp(z - z.max())
    print(np.round(weights / weights.sum(), 6).tolist())
    print(f'{np.e:.6f}', f'{(1 + 1 / 10000)**10000:.6f}')


def item_logs():
    import numpy as np
    print(np.log2(8), np.log2(0.25))
    threshold = np.log2(10)
    k = int(np.ceil(threshold))
    print(f'{threshold:.6f}', k, 100 * 2**(k - 1), 100 * 2**k)
    print(f'{np.log(8) / np.log(2):.6f}')


def item_logloss():
    import numpy as np
    p = np.array([0.5, 0.25])
    print(float(p.prod()), (-np.log2(p)).tolist())
    print(float(-np.log2(p.prod())))
    print(f'{-np.log(p).sum():.6f}', f'{-np.log(p).mean():.6f}')


def item_notation():
    import numpy as np
    x = np.array([2, 3, 4])
    print(int(x.sum()), int(x.prod()))
    scores = np.array([0., 1.])
    weights = np.exp(scores) / np.exp(scores).sum()
    print(np.round(weights, 6).tolist())
    print(f'{(weights * np.array([2., 4.])).sum():.6f}')


def item_series():
    from fractions import Fraction
    import numpy as np
    r = Fraction(1, 2)
    s = sum(r**k for k in range(4))
    print(s, 2 - s, (1 - r**4) / (1 - r))
    print(int(np.array([3, 5, 7, 9]).sum()))


def item_recurrences():
    from fractions import Fraction
    import numpy as np
    x, states = Fraction(0), [Fraction(0)]
    for _ in range(3):
        x = x / 2 + 2
        states.append(x)
    print([str(v) for v in states])
    s = np.array([1., 4., 16.])
    print((4**-0.5 * np.minimum(s**-0.5, s * 4**-1.5)).tolist())


def item_counting():
    import math
    import numpy as np
    from itertools import product
    print(math.factorial(5), math.perm(5, 2), math.comb(5, 2))
    print(len(list(product('AB', repeat=3))))
    print(int(np.sum([math.comb(5, k) for k in range(6)])))


def item_geometry():
    import numpy as np
    p, q = np.array([-1, 2]), np.array([2, 6])
    delta = q - p
    print(delta.tolist(), int((delta**2).sum()))
    print(float(np.sqrt((delta**2).sum())), ((p + q) / 2).tolist())


def item_trigonometry():
    import numpy as np
    theta = np.pi / 6
    print(f'{theta:.6f}', f'{np.sin(theta):.6f}', f'{np.cos(theta):.6f}')
    print(f'{np.sin(theta)**2 + np.cos(theta)**2:.6f}')
    print(f'{np.arcsin(0.5):.6f}', f'{np.sin(np.pi):.18f}')


def item_rotations():
    import numpy as np
    x, y = 3, 4
    print(-y, x, (-y)**2 + x**2)
    p, k, omega = 2., 3., 0.1
    direct = np.sin(omega * (p + k))
    shifted = np.sin(omega * p) * np.cos(omega * k) + np.cos(omega * p) * np.sin(omega * k)
    print(f'{direct:.9f}', f'{shifted:.9f}')


def item_complex():
    import numpy as np
    z = 3 + 4j
    print(1j * z, z * z.conjugate(), abs(z))
    print((3 + 2j) / (1 - 1j))
    theta = np.pi / 2
    rotated = z * np.exp(1j * theta)
    print(f'{rotated.real:.6f}', f'{rotated.imag:.6f}')


def item_growth():
    import numpy as np
    n = np.array([4, 8])
    print((n**2).tolist(), (n * (n + 1) // 2).tolist())
    print([sum(1 for i in range(k) for j in range(k)) for k in n])
    print((3 * n**2 + 2 * n + 7).tolist())


ITEMS = {
    "numbers": item_numbers,
    "place": item_place,
    "signed": item_signed,
    "fractions": item_fractions,
    "percent": item_percent,
    "powers": item_powers,
    "equations": item_equations,
    "inequalities": item_inequalities,
    "sets": item_sets,
    "logic": item_logic,
    "direct": item_direct,
    "contradiction": item_contradiction,
    "functions": item_functions,
    "composition": item_composition,
    "piecewise": item_piecewise,
    "slopes": item_slopes,
    "systems": item_systems,
    "polynomials": item_polynomials,
    "quadratics": item_quadratics,
    "absolute": item_absolute,
    "exponentials": item_exponentials,
    "logs": item_logs,
    "logloss": item_logloss,
    "notation": item_notation,
    "series": item_series,
    "recurrences": item_recurrences,
    "counting": item_counting,
    "geometry": item_geometry,
    "trigonometry": item_trigonometry,
    "rotations": item_rotations,
    "complex": item_complex,
    "growth": item_growth,
}


def run_item(name: str) -> str:
    """Return actual output for comparison against the published example."""
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        ITEMS[name]()
    return stream.getvalue()


def geometric_rows(counts=(4, 8, 16, 24, 25, 32, 53, 54, 64)):
    """Sequential sums of exactly representable halves; exact baseline."""
    if any(not isinstance(n, int) or n < 1 for n in counts):
        raise ValueError("counts must contain positive integers")
    rows = []
    for n in counts:
        exact = sum((Fraction(1, 2)**k for k in range(n)), Fraction(0))
        tail = Fraction(2) - exact
        row = {"terms": n, "exact_sum": str(exact), "exact_tail": str(tail)}
        for dtype in (np.float32, np.float64):
            total, term = dtype(0), dtype(1)
            for _ in range(n):
                total = dtype(total + term)
                term = dtype(term * dtype(0.5))
            row[dtype.__name__ + "_sum"] = float(total)
            row[dtype.__name__ + "_gap"] = 2.0 - float(total)
        rows.append(row)
    return rows


def experiment(save=True, out=None):
    """Print the table; with save, write experiment.txt, convergence.csv and the figure.

    out=None keeps the author's paths (runs/math/math1 and tutorial/figures/math);
    an explicit out directory receives all three files, so reader runs never touch tracked files.
    """
    rows = geometric_rows()
    lines = ["terms exact_tail_decimal float32_gap float64_gap"]
    for row in rows:
        lines.append(
            f"{row['terms']:>5} {float(Fraction(row['exact_tail'])):.9e} "
            f"{row['float32_gap']:.9e} {row['float64_gap']:.9e}"
        )
    output = "\n".join(lines) + "\n"
    if save:
        figure = (ROOT / "tutorial/figures/math/math1_convergence.png" if out is None
                  else Path(out) / "math1_convergence.png")
        out = ROOT / "runs/math/math1" if out is None else Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "experiment.txt").write_text(output)
        with (out / "convergence.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        n = [r["terms"] for r in rows]
        tail = [float(Fraction(r["exact_tail"])) for r in rows]
        ax.semilogy(n, tail, "-", color="black", label="Exact finite tail")
        for key, marker in (("float32", "o"), ("float64", "x")):
            positive = [r for r in rows if r[key + "_gap"] > 0]
            ax.semilogy([r["terms"] for r in positive],
                        [r[key + "_gap"] for r in positive],
                        marker, label=key + " observed gap", markersize=7)
        ax.set(xlabel="Number of terms added", ylabel="Distance below limit 2",
               title="Geometric series: exact convergence and rounded sums")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend()
        figure.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(figure, dpi=160)
        plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--item", choices=[*ITEMS, "all", "experiment", "equation-practice"], default="all")
    parser.add_argument("--out", type=Path, default=None,
                        help="(experiment) write experiment.txt, convergence.csv and the figure here "
                             "instead of the author's runs/math/math1 and tutorial/figures/math")
    args = parser.parse_args()
    if args.item == "experiment":
        print(experiment(out=args.out), end="")
    elif args.item == "equation-practice":
        item_equation_practice()
    elif args.item == "all":
        for name in ITEMS:
            print(f"[{name}]")
            print(run_item(name), end="")
    else:
        print(run_item(args.item), end="")


if __name__ == "__main__":
    main()
