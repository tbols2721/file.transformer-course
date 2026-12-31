"""f068.py -- figures for prereq lesson 068 (numerical elimination, partial pivoting, backward error).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Run it as a script to write the tracked copies into prereq/figures/.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
RED = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
GREY = "#555555"
U_ROUND = 2.0 ** -53


def _exact_solve(A, b):
    """Exact solution of the stored float system A x = b (rational Gauss-Jordan). Returns Fractions."""
    n = len(b)
    T = [[Fraction(float(t)) for t in A[i]] + [Fraction(float(b[i]))] for i in range(n)]
    for k in range(n):
        p = next(i for i in range(k, n) if T[i][k] != 0)
        T[k], T[p] = T[p], T[k]
        T[k] = [t / T[k][k] for t in T[k]]
        for i in range(n):
            if i != k:
                T[i] = [a - T[i][k] * c for a, c in zip(T[i], T[k])]
    return [T[i][n] for i in range(n)]


def _exact_errors(A, b, x_hat, x_exact):
    """Exact normwise backward error (infinity norm) and exact relative forward error of x_hat."""
    n = len(b)
    Ae = [[Fraction(float(t)) for t in row] for row in A]
    be = [Fraction(float(t)) for t in b]
    xe = [Fraction(float(t)) for t in x_hat]
    r = [be[i] - sum(Ae[i][j] * xe[j] for j in range(n)) for i in range(n)]
    norm_a = max(sum(abs(t) for t in row) for row in Ae)
    eta = max(abs(t) for t in r) / (norm_a * max(abs(t) for t in xe) + max(abs(t) for t in be))
    forward = max(abs(xe[i] - x_exact[i]) for i in range(n)) / max(abs(t) for t in x_exact)
    return float(eta), float(forward), float(max(abs(t) for t in r) / max(abs(t) for t in be))


def two_lines(plt, outdir: Path, delta=0.05) -> Path:
    """The two equations delta*x1 + x2 = 1 + delta and x1 + x2 = 2 as lines, with both computed answers."""
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    xs = [-0.6, 2.6]
    ax.plot(xs, [1 + delta - delta * x for x in xs], color=BLUE, lw=2.4,
            label=f"equation 1:  δ·x₁ + x₂ = 1 + δ   (δ = {delta:g}, nearly flat)")
    ax.plot(xs, [2 - x for x in xs], color=ORANGE, lw=2.4, linestyle="--",
            label="equation 2:  x₁ + x₂ = 2")
    ax.plot([1], [1], marker="o", color=GREEN, markersize=13, linestyle="none",
            label="true solution (1, 1): on both lines; partial pivoting returns it")
    ax.plot([0], [1], marker="s", color=RED, markersize=12, linestyle="none",
            label="answer without pivoting when δ is tiny: (0, 1)")
    ax.annotate("", xy=(0.04, 1.0 + 0.02), xytext=(0.96, 1.0 + 0.02),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.6, linestyle=":"))
    ax.text(0.45, 0.9, "x₁ is wrong by 1:\nsliding along the nearly flat line\nhardly changes equation 1",
            ha="center", va="top", fontsize=10, color=RED)
    ax.annotate("", xy=(0.0, 1.97), xytext=(0.0, 1.06),
                arrowprops=dict(arrowstyle="<->", color=GREY, lw=1.2))
    ax.text(-0.05, 1.5, "equation 2\nmissed by 1", ha="right", va="center", fontsize=10, color=GREY)
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(-0.4, 2.7)
    ax.set_aspect("equal")
    ax.grid(True, color="#dddddd", lw=0.6)
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.set_title("A tiny pivot: equation 1 fixes x₂ well and x₁ hardly at all.\n"
                 "Dividing by δ to get x₁ from it magnifies the rounding error in x₂ by 1/δ.", fontsize=11)
    ax.legend(loc="lower left", fontsize=9, framealpha=0.95)
    fig.tight_layout()
    path = Path(outdir) / "068_two_lines.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _grid(ax, rows, title, hatched=(), shaded=()):
    import matplotlib.patches as patches
    m, n = len(rows), len(rows[0])
    for i in range(m):
        for j in range(n):
            face = "#dbe9f4" if (i, j) in shaded else "white"
            ax.add_patch(patches.Rectangle((j, m - 1 - i), 1, 1, facecolor=face, edgecolor="black", lw=1.2,
                                           hatch="///" if (i, j) in hatched else None))
            ax.text(j + 0.5, m - 1 - i + 0.5, rows[i][j], ha="center", va="center", fontsize=15,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5) if (i, j) in hatched else None)
        ax.text(-0.15, m - 1 - i + 0.5, f"row {i + 1}", ha="right", va="center", fontsize=9)
    ax.set_xlim(-0.9, n + 0.1)
    ax.set_ylim(-0.1, m + 0.1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=10)


def elimination_staircase(plt, outdir: Path) -> Path:
    """The hand example without row exchanges: A, after step 1, after step 2, with every multiplier."""
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.9))
    _grid(axes[0], [["2", "1", "1"], ["4", "−6", "0"], ["−2", "9", "2"]],
          "A: the starting matrix.\nPivot 2 (shaded).", shaded={(0, 0)})
    _grid(axes[1], [["2", "1", "1"], ["0", "−8", "−2"], ["0", "10", "3"]],
          "After step 1.  Multipliers 4/2 = 2 and −2/2 = −1:\nrow 2 − 2·row 1,   row 3 − (−1)·row 1.  Pivot −8.",
          hatched={(1, 0), (2, 0)}, shaded={(1, 1)})
    _grid(axes[2], [["2", "1", "1"], ["0", "−8", "−2"], ["0", "0", "1/2"]],
          "After step 2.  Multiplier 10/(−8) = −5/4:\nrow 3 − (−5/4)·row 2.  This is U.",
          hatched={(1, 0), (2, 0), (2, 1)}, shaded={(0, 0), (1, 1), (2, 2)})
    fig.suptitle("Elimination makes a staircase of zeros, one column per step. Hatched cells are zeros already made.\n"
                 "The multipliers 2, −1, −5/4 go into L below its diagonal, in the positions of the zeros they made.",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    path = Path(outdir) / "068_elimination_staircase.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _solve_2x2(a, b, pivot):
    rows = [list(a[0]), list(a[1])]
    rhs = list(b)
    if pivot and abs(rows[1][0]) > abs(rows[0][0]):
        rows[0], rows[1] = rows[1], rows[0]
        rhs[0], rhs[1] = rhs[1], rhs[0]
    m = rows[1][0] / rows[0][0]
    x2 = (rhs[1] - m * rhs[0]) / (rows[1][1] - m * rows[0][1])
    return [(rhs[0] - rows[0][1] * x2) / rows[0][0], x2]


def tiny_pivot(plt, outdir: Path, powers=tuple(range(1, 21))) -> Path:
    """Error of the 2-by-2 solve against the pivot size delta, without and with partial pivoting."""
    deltas, plain, pivoted = [], [], []
    for k in powers:
        delta = 10.0 ** -k
        a = [[delta, 1.0], [1.0, 1.0]]
        b = [1.0 + delta, 2.0]
        exact = _exact_solve(a, b)
        deltas.append(delta)
        for store, flag in [(plain, False), (pivoted, True)]:
            x = _solve_2x2(a, b, flag)
            store.append(float(max(abs(Fraction(x[i]) - exact[i]) for i in range(2))))
    floor = 1e-18
    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    ax.loglog(deltas, [max(e, floor) for e in plain], color=RED, marker="s", lw=2.2,
              label="no pivoting: the pivot is δ, the multiplier is 1/δ")
    ax.loglog(deltas, [max(e, floor) for e in pivoted], color=BLUE, marker="o", lw=2.2, linestyle="--",
              label="partial pivoting: the pivot is 1, the multiplier is δ")
    ax.loglog(deltas, [min(U_ROUND / d, 1.0) for d in deltas], color=GREY, lw=1.2, linestyle=":",
              label="guide: u/δ (capped at 1), with u = 2⁻⁵³")
    ax.axhline(U_ROUND, color=GREY, lw=0.8)
    ax.text(deltas[0], U_ROUND * 1.6, "unit roundoff u ≈ 1.1e-16", fontsize=9, color=GREY, ha="left")
    ax.invert_xaxis()
    ax.set_xlabel("pivot size δ (smaller to the right)")
    ax.set_ylabel("largest error in x₁, x₂ against the exact solution of the stored system")
    ax.set_title("δ·x₁ + x₂ = 1 + δ,  x₁ + x₂ = 2: the same equations, two elimination orders.\n"
                 f"Errors below {floor:g} are drawn at {floor:g}.", fontsize=11)
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    path = Path(outdir) / "068_tiny_pivot.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _growth(np, A):
    U = np.array(A, dtype=np.float64)
    n = U.shape[0]
    start = np.max(np.abs(U))
    largest = start
    for k in range(n - 1):
        p = k + int(np.argmax(np.abs(U[k:, k])))
        U[[k, p]] = U[[p, k]]
        multipliers = U[k + 1:, k] / U[k, k]
        U[k + 1:, k:] -= np.outer(multipliers, U[k, k:])
        largest = max(largest, np.max(np.abs(U)))
    return largest / start


def growth(plt, outdir: Path, seed=0, sizes=(4, 8, 16, 32, 64, 128), trials=20) -> Path:
    """Growth factor against n: the worst case 2^(n-1) (attained by W_n) and random matrices."""
    import numpy as np
    rng = np.random.default_rng(seed)
    means, highs, lows, wilk = [], [], [], []
    for n in sizes:
        values = [_growth(np, rng.standard_normal((n, n))) for _ in range(trials)]
        means.append(np.mean(values))
        highs.append(np.max(values))
        lows.append(np.min(values))
        W = np.eye(n) - np.tril(np.ones((n, n)), -1)
        W[:, -1] = 1.0
        wilk.append(_growth(np, W))
    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    ax.loglog(sizes, wilk, color=RED, marker="s", lw=2.2, label="W_n (the worst case): measured growth = 2^(n−1)")
    ax.loglog(sizes, means, color=BLUE, marker="o", lw=2.2, linestyle="--",
              label=f"random Gaussian matrices: mean of {trials}")
    ax.fill_between(sizes, lows, highs, color=BLUE, alpha=0.18, label="random matrices: smallest to largest")
    ax.loglog(sizes, sizes, color=GREY, lw=1.2, linestyle=":", label="guide: n")
    ax.set_xlabel("matrix size n")
    ax.set_ylabel("growth factor ρ with partial pivoting")
    ax.set_xticks(list(sizes))
    ax.set_xticklabels([str(n) for n in sizes])
    ax.set_title("The growth bound 2^(n−1) is attained, and ordinary matrices stay far below it.\n"
                 "(Measured in float64; the random curve is one experiment, not a theorem.)", fontsize=11)
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    path = Path(outdir) / "068_growth.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def error_triangle(plt, outdir: Path, n_max=12) -> Path:
    """Hilbert systems solved by np.linalg.solve: backward error, forward error and the bound, against kappa."""
    import numpy as np
    kappas, etas, forwards, bounds = [], [], [], []
    for n in range(2, n_max + 1):
        H = np.array([[1.0 / (i + j + 1) for j in range(n)] for i in range(n)])
        b = H @ np.ones(n)
        x_hat = np.linalg.solve(H, b)
        He = [[Fraction(float(t)) for t in row] for row in H]
        x_exact = _exact_solve(H, b)
        eta, forward, rel_res = _exact_errors(H, b, x_hat, x_exact)
        # exact inverse norm, one column at a time
        inv_cols = [_exact_solve(H, [1.0 if i == j else 0.0 for i in range(n)]) for j in range(n)]
        inv_norm = max(sum(abs(inv_cols[j][i]) for j in range(n)) for i in range(n))
        kappa = float(max(sum(abs(t) for t in row) for row in He) * inv_norm)
        kappas.append(kappa)
        etas.append(eta)
        forwards.append(max(forward, 1e-18))
        bounds.append(kappa * rel_res)
    fig, ax = plt.subplots(figsize=(9.8, 6.0))
    ax.loglog(kappas, bounds, color=GREY, marker="^", lw=1.8, linestyle="-.",
              label="the bound: κ∞ · ‖r‖∞/‖b‖∞")
    ax.loglog(kappas, forwards, color=RED, marker="s", lw=2.2, label="forward error ‖x − x̂‖∞/‖x‖∞ (what you want)")
    ax.loglog(kappas, etas, color=BLUE, marker="o", lw=2.2, linestyle="--",
              label="backward error η∞ (what the algorithm controls)")
    ax.loglog(kappas, [U_ROUND * k for k in kappas], color=GREY, lw=1.0, linestyle=":", label="guide: u·κ∞")
    ax.axhline(U_ROUND, color=GREY, lw=0.8)
    ax.text(kappas[-1], U_ROUND * 1.7, "u ≈ 1.1e-16", fontsize=9, color=GREY, ha="right")
    ax.set_xlabel("condition number κ∞ of the Hilbert matrix (n = 2 … %d), exact for the stored matrix" % n_max)
    ax.set_ylabel("relative size")
    ax.set_title("One solver, harder and harder problems: the backward error stays near u,\n"
                 "the forward error grows with κ, and it never crosses the bound.", fontsize=11)
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    path = Path(outdir) / "068_error_triangle.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def solve_vs_inv(plt, outdir: Path, seed=11, n=8, powers=tuple(range(1, 14))) -> Path:
    """Backward and forward error of np.linalg.solve and of inv(A) @ b against the condition number."""
    import numpy as np
    rng = np.random.default_rng(seed)
    kappas = [10.0 ** p for p in powers]
    data = {"solve": ([], []), "inv": ([], [])}
    for p in powers:
        U, _ = np.linalg.qr(rng.standard_normal((n, n)))
        V, _ = np.linalg.qr(rng.standard_normal((n, n)))
        A = U @ np.diag(np.logspace(0, -p, n)) @ V.T
        b = A @ rng.standard_normal(n)
        x_exact = _exact_solve(A, b)
        for name, x_hat in [("solve", np.linalg.solve(A, b)), ("inv", np.linalg.inv(A) @ b)]:
            eta, forward, _ = _exact_errors(A, b, x_hat, x_exact)
            data[name][0].append(eta)
            data[name][1].append(max(forward, 1e-18))
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6), sharey=True)
    for ax, index, title in [(axes[0], 0, "Backward error η∞: how well the equations are satisfied"),
                             (axes[1], 1, "Forward error: how close x̂ is to the exact solution")]:
        ax.loglog(kappas, data["solve"][index], color=BLUE, marker="o", lw=2.2, label="np.linalg.solve(A, b)")
        ax.loglog(kappas, data["inv"][index], color=RED, marker="s", lw=2.2, linestyle="--",
                  label="np.linalg.inv(A) @ b")
        ax.loglog(kappas, [U_ROUND * k for k in kappas], color=GREY, lw=1.0, linestyle=":", label="guide: u·κ")
        ax.axhline(U_ROUND, color=GREY, lw=0.8)
        ax.set_xlabel("condition number κ₂(A)")
        ax.set_title(title, fontsize=10)
        ax.grid(True, which="major", color="#dddddd", lw=0.6)
        ax.legend(loc="upper left", fontsize=9)
    axes[0].set_ylabel("relative size (exact rational arithmetic on the stored inputs)")
    fig.suptitle(f"solve against an explicit inverse, random {n}-by-{n} systems with chosen singular values", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = Path(outdir) / "068_solve_vs_inv.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches  # noqa: F401  (used by _grid)
    import matplotlib.pyplot as plt
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [two_lines(plt, outdir), elimination_staircase(plt, outdir), tiny_pivot(plt, outdir),
            growth(plt, outdir), error_triangle(plt, outdir), solve_vs_inv(plt, outdir)]


if __name__ == "__main__":
    for p in make(Path(__file__).resolve().parents[3] / "prereq" / "figures"):
        print(p.name)
