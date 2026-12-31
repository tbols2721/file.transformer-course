"""f078.py -- figures for prereq lesson 078 (QR eigenvalue iteration: convergence, deflation and limits).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Run it as a script to write the tracked copies into prereq/figures/.
"""
from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
RED = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
GREY = "#555555"


# ----------------------------------------------------------------------------- small exact and float helpers
def exact_step(A):
    """One unshifted QR step on a 2-by-2 matrix of Fractions (no square root needed)."""
    (a, b), (c, d) = A
    rho2 = a * a + c * c
    G = [[a, -c], [c, a]]
    Gt = [[a, c], [-c, a]]
    AG = [[sum(A[i][l] * G[l][j] for l in range(2)) for j in range(2)] for i in range(2)]
    return [[sum(Gt[i][l] * AG[l][j] for l in range(2)) / rho2 for j in range(2)] for i in range(2)]


def sym_step(a, b, d, sigma=0.0):
    """One shifted QR step on the symmetric matrix [[a, b], [b, d]]; the shift is added back."""
    a, d = a - sigma, d - sigma
    rho = math.hypot(a, b)
    if rho == 0.0:
        return a + sigma, b, d + sigma
    cs, sn = a / rho, b / rho
    r12 = cs * b + sn * d
    r22 = -sn * b + cs * d
    return rho * cs + r12 * sn + sigma, r22 * sn, r22 * cs + sigma


def nearest_block_root(a, b, d):
    delta = (a - d) / 2
    rho = math.hypot(delta, b)
    if rho + abs(delta) == 0.0:
        return d
    sign = 1.0 if delta >= 0 else -1.0
    return d - sign * b * b / (rho + abs(delta))


def _grid(ax, M, title, fmt=str, shade=None, fontsize=13):
    """Draw a matrix as a grid of boxes with the entry written in each box."""
    n, m = len(M), len(M[0])
    for i in range(n):
        for j in range(m):
            colour = shade(i, j, M[i][j]) if shade else "white"
            ax.add_patch(__import__("matplotlib").patches.Rectangle((j, n - 1 - i), 1, 1, facecolor=colour,
                                                                    edgecolor="black", lw=1.2))
            ax.text(j + 0.5, n - 1 - i + 0.5, fmt(M[i][j]), ha="center", va="center", fontsize=fontsize)
    ax.set_xlim(-0.05, m + 0.05)
    ax.set_ylim(-0.05, n + 0.05)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=12)


# ----------------------------------------------------------------------------- the figures
def matrix_sequence(plt, outdir: Path) -> Path:
    """A_0 .. A_3 for [[2,1],[1,2]] as grids of exact fractions: off-diagonal shrinks, trace stays 4."""
    A = [[Fraction(2), Fraction(1)], [Fraction(1), Fraction(2)]]
    fig, axes = plt.subplots(1, 4, figsize=(15, 5.2))
    for k, ax in enumerate(axes):
        def shade(i, j, x):
            return "#cfe6f5" if i == j else "#fbe3c0"
        trace = A[0][0] + A[1][1]
        det = A[0][0] * A[1][1] - A[0][1] * A[1][0]
        _grid(ax, A, f"A_{k}\ntrace {trace}, determinant {det}", shade=shade, fontsize=15)
        ax.set_ylim(-0.45, 2.05)
        ax.text(1.0, -0.25, f"off-diagonal = {float(A[1][0]):.4f}", ha="center", fontsize=12)
        A = exact_step(A)
    fig.suptitle("Three QR steps on [[2, 1], [1, 2]]: the entries move, the trace and determinant do not\n"
                 "(blue boxes: diagonal, moving toward 3 and 1; orange boxes: off-diagonal, moving toward 0)",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0.02, 1, 0.9))
    path = outdir / "078_matrix_sequence.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def offdiag_log(plt, outdir: Path) -> Path:
    """Measured decay on a log axis against the predicted rates, for a 2-by-2 and a 3-by-3 matrix."""
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    ax = axes[0]
    a, b, d = 2.0, 1.0, 2.0
    ks, off, err = [0], [b], [3.0 - a]
    for k in range(1, 13):
        a, b, d = sym_step(a, b, d)
        ks.append(k)
        off.append(abs(b))
        err.append(3.0 - a)
    ax.semilogy(ks, off, "o", color=BLUE, ms=8, label="measured |below-diagonal entry|")
    ax.semilogy(ks, [2 * 3.0 ** -k for k in ks], "-", color=BLUE, lw=1.5, label="predicted 2 · (1/3)^k")
    ax.semilogy(ks, err, "s", color=RED, ms=7, label="measured 3 − (top-left entry)")
    ax.semilogy(ks, [2 * 9.0 ** -k for k in ks], "--", color=RED, lw=1.5, label="predicted 2 · (1/9)^k")
    ax.set_xlabel("QR step k")
    ax.set_ylabel("size (log scale)")
    ax.set_title("[[2, 1], [1, 2]], eigenvalues 3 and 1:\nsuccessive ratios approach 1/3 for the coupling and 1/9 for the diagonal error")
    ax.grid(True, which="both", color="#dddddd", lw=0.6)
    ax.legend(fontsize=10, loc="lower left")

    ax = axes[1]
    V = np.array([[2.0, -2.0, 1.0], [2.0, 1.0, -2.0], [1.0, 2.0, 2.0]]) / 3.0
    Ak = V @ np.diag([4.0, 2.0, 1.0]) @ V.T
    rows = [(abs(Ak[1, 0]), abs(Ak[2, 1]), abs(Ak[2, 0]))]
    for k in range(1, 26):
        Q, R = np.linalg.qr(Ak)
        Ak = R @ Q
        rows.append((abs(Ak[1, 0]), abs(Ak[2, 1]), abs(Ak[2, 0])))
    ks = list(range(26))
    styles = [("o", BLUE, "|a21|: eigenvalues 2 against 4"), ("^", GREEN, "|a32|: eigenvalues 1 against 2"),
              ("s", RED, "|a31|: eigenvalues 1 against 4")]
    for i, (marker, colour, label) in enumerate(styles):
        ax.semilogy(ks, [r[i] for r in rows], marker, color=colour, ms=6, label="measured " + label)
    ax.semilogy(ks, [rows[25][0] * 0.5 ** (k - 25) for k in ks], "-", color=GREY, lw=1.3, label="slope of (1/2)^k")
    ax.semilogy(ks, [rows[25][2] * 0.25 ** (k - 25) for k in ks], "--", color=GREY, lw=1.3, label="slope of (1/4)^k")
    ax.set_xlabel("QR step k")
    ax.set_ylabel("size of the entry (log scale)")
    ax.set_title("A 3-by-3 symmetric matrix with eigenvalues 4, 2, 1:\neach entry below the diagonal has its own ratio")
    ax.grid(True, which="both", color="#dddddd", lw=0.6)
    ax.legend(fontsize=10, loc="lower left")
    fig.tight_layout()
    path = outdir / "078_offdiag_log.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def failures(plt, outdir: Path) -> Path:
    """|below-diagonal entry| per step for one case that converges and the cases that do not."""
    import numpy as np

    cases = [
        ("[[2,1],[1,2]]: converges (ratio 1/3)", [[2, 1], [1, 2]], "o", "-", BLUE),
        ("quarter turn [[0,−1],[1,0]]: stuck at 1", [[0, -1], [1, 0]], "s", "--", RED),
        ("swap [[0,1],[1,0]]: stuck at 1", [[0, 1], [1, 0]], "x", ":", ORANGE),
        ("diag(1,3) plus 1e−10 off the diagonal:\ninitially grows, then shrinks", [[1, 1e-10], [1e-10, 3]],
         "^", "-.", GREEN),
    ]
    fig, ax = plt.subplots(figsize=(11, 6.5))
    for label, A, marker, line, colour in cases:
        Ak = np.array(A, dtype=float)
        ys = [abs(Ak[1, 0])]
        for _ in range(45):
            Q, R = np.linalg.qr(Ak)
            Ak = R @ Q
            ys.append(abs(Ak[1, 0]))
        ax.semilogy(range(46), ys, marker=marker, linestyle=line, color=colour, ms=5, lw=1.3, label=label)
    ax.axhline(2.2e-16, color=GREY, lw=1.0)
    ax.text(23, 4e-16, "float64 round-off level (about 2.2e−16)", fontsize=10, color=GREY, ha="center")
    ax.set_xlabel("unshifted QR step k")
    ax.set_ylabel("|below-diagonal entry| (log scale)")
    ax.set_ylim(1e-22, 30)
    ax.set_title("Similarity holds in every case; convergence does not.\n"
                 "The quarter turn and swap stay at coupling 1; equal sizes can stall iteration")
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.legend(fontsize=10, loc="lower left")
    fig.tight_layout()
    path = outdir / "078_failures.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def hessenberg_pattern(plt, outdir: Path) -> Path:
    """Zero patterns: dense, upper Hessenberg, after a rotation QR step, and the singular counterexample."""
    import numpy as np

    rng = np.random.default_rng(3)
    dense = rng.integers(1, 9, size=(5, 5)).astype(float)
    hess = np.triu(dense, -1)
    R = hess.copy()
    Q = np.eye(5)
    for j in range(4):
        a, c = R[j, j], R[j + 1, j]
        rho = math.hypot(a, c)
        G = np.eye(5)
        G[j, j], G[j, j + 1], G[j + 1, j], G[j + 1, j + 1] = a / rho, c / rho, -c / rho, a / rho
        R = G @ R
        Q = Q @ G.T
    after = R @ Q
    Hs = np.diag([0.0, 0.0, 1.0])
    Qbad = np.array([[0.6, 0.0, 0.8], [0.0, 1.0, 0.0], [-0.8, 0.0, 0.6]])
    bad = Qbad.T @ Hs @ Qbad

    def pattern(ax, M, title, band_ok=True):
        n = len(M)

        def shade(i, j, x):
            if abs(x) < 1e-12:
                return "white"
            return "#f5b7a8" if i > j + 1 else ("#fbe3c0" if i == j + 1 else "#cfe6f5")

        def fmt(x):
            return "0" if abs(x) < 1e-12 else ("×" if n == 5 else f"{x:.2f}")
        _grid(ax, M.tolist(), title, fmt=fmt, shade=shade, fontsize=13)

    fig, axes = plt.subplots(1, 4, figsize=(16, 5.2))
    pattern(axes[0], dense, "dense 5-by-5\n(× marks a nonzero entry)")
    pattern(axes[1], hess, "upper Hessenberg:\nzero below the first subdiagonal")
    pattern(axes[2], after, "after one QR step by\nneighbouring-row rotations: same pattern")
    pattern(axes[3], bad, "diag(0,0,1) with an unrestricted QR:\nentry (3,1) = −0.48 breaks the pattern")
    fig.suptitle("Blue: on or above the diagonal.  Orange: the first subdiagonal (allowed).  "
                 "Red: below the band (not allowed).  White: zero.", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = outdir / "078_hessenberg_pattern.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def shift_effect(plt, outdir: Path) -> Path:
    """The same 2-by-2 problem with no shift, a fixed shift, and a shift taken from the matrix."""
    fig, ax = plt.subplots(figsize=(11, 7.4))
    runs = [
        ("no shift on [[2,1],[1,2]]: ratio 1/3", (2.0, 1.0, 2.0), lambda a, b, d: 0.0, "o", "-", BLUE),
        ("fixed shift 0.9 on [[2,1],[1,2]]: ratio 0.1/2.1", (2.0, 1.0, 2.0), lambda a, b, d: 0.9, "s", "--", GREEN),
        ("trailing-diagonal shift on [[2,1],[1,2]]: stuck", (2.0, 1.0, 2.0), lambda a, b, d: d, "x", ":", ORANGE),
        ("trailing-diagonal shift on [[2,1],[1,1]]:\neach value about the cube of the one before",
         (2.0, 1.0, 1.0), lambda a, b, d: d, "^", "-.", RED),
    ]
    for label, start, pick, marker, line, colour in runs:
        a, b, d = start
        ys = [abs(b)]
        for _ in range(12):
            a, b, d = sym_step(a, b, d, pick(a, b, d))
            ys.append(max(abs(b), 1e-60))
        xs = [k for k, y in enumerate(ys) if y > 1e-20]
        ax.semilogy(xs, [ys[k] for k in xs], marker=marker, linestyle=line, color=colour, ms=7, lw=1.4, label=label)
    ax.axhline(2.2e-16, color=GREY, lw=1.0)
    ax.text(12, 4e-16, "float64 round-off level", fontsize=10, color=GREY, ha="right")
    ax.set_xlabel("QR step k")
    ax.set_ylabel("|below-diagonal entry| (log scale)")
    ax.set_ylim(1e-18, 10)
    ax.set_title("What a shift changes: the ratio per step (fixed shift),\nor the kind of convergence (a shift read from the matrix)")
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.legend(fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2)
    fig.tight_layout()
    path = outdir / "078_shift_effect.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def deflation(plt, outdir: Path) -> Path:
    """Shifted QR on a 3-by-3 tridiagonal matrix: the last coupling falls below the threshold and the problem splits."""
    import numpy as np

    T = np.array([[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]])
    tau = 1e-12
    active = T.copy()
    steps, c32, c21, splits = [0], [abs(T[2, 1])], [abs(T[1, 0])], []
    step = 0
    while len(active) > 1 and step < 20:
        n = len(active)
        if abs(active[n - 1, n - 2]) <= tau * (abs(active[n - 2, n - 2]) + abs(active[n - 1, n - 1])):
            splits.append((step, n))
            active = active[: n - 1, : n - 1]
            continue
        sigma = nearest_block_root(active[n - 2, n - 2], active[n - 1, n - 2], active[n - 1, n - 1])
        Q, R = np.linalg.qr(active - sigma * np.eye(n))
        active = R @ Q + sigma * np.eye(n)
        step += 1
        steps.append(step)
        c21.append(abs(active[1, 0]))
        c32.append(abs(active[2, 1]) if n == 3 else float("nan"))

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    floor = 1e-19
    ax.semilogy(steps, [max(v, floor) if v == v else float("nan") for v in c32], "o-", color=RED, ms=8, lw=1.5,
                label="|t32|: coupling to the last row")
    ax.semilogy(steps, [max(v, floor) for v in c21], "s--", color=BLUE, ms=8, lw=1.5,
                label="|t21|: coupling inside the leading block")
    ax.axhline(7.7e-12, color=GREY, lw=1.2)
    ax.text(0.05, 2.5e-11, "threshold 1e−12 · (|t22| + |t33|) ≈ 7.7e−12", fontsize=10, color=GREY)
    for at, n in splits:
        ax.axvline(at, color=GREEN, lw=1.5, linestyle=":")
        ax.text(at - 0.06, 1e-5 if n == 3 else 1e-8, f"split: size {n} → {n - 1}", rotation=90, fontsize=10,
                color=GREEN, ha="right", va="center")
    ax.set_xticks(steps)
    ax.set_ylim(1e-19, 10)
    ax.set_xlabel("shifted QR step (nearest-block-root shift)")
    ax.set_ylabel("|coupling| (log scale; values below 1e−19 drawn at 1e−19)")
    ax.set_title("Deflation on [[2,1,0],[1,3,1],[0,1,4]]:\nthree steps split off one eigenvalue, one more finishes")
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.legend(fontsize=10, loc="lower left")

    ax = axes[1]
    M = [["b", "b", "c"], ["b", "b", "c"], ["0", "0", "d"]]

    def shade(i, j, x):
        return {"b": "#cfe6f5", "c": "#eeeeee", "d": "#fbe3c0", "0": "white"}[x]

    def fmt(x):
        return {"b": "B", "c": "C", "d": "D", "0": "0"}[x]
    _grid(ax, M, "after the split: block triangular.\n"
                 "Eigenvalues of H = eigenvalues of B and of D", fmt=fmt, shade=shade, fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = outdir / "078_deflation.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches  # noqa: F401  (the grid helper draws rectangles)
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [draw(plt, outdir) for draw in
            (matrix_sequence, offdiag_log, failures, hessenberg_pattern, shift_effect, deflation)]


if __name__ == "__main__":
    for p in make(Path(__file__).resolve().parents[3] / "prereq" / "figures"):
        print(p.name)
