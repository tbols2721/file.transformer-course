"""f067.py -- figures for prereq lesson 067 (numerical orthogonality, Householder QR, least squares).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Run it as a script to write the tracked copies into prereq/figures/.
"""
from __future__ import annotations

import math
from decimal import Decimal, getcontext
from fractions import Fraction
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
RED = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
GREY = "#555555"


def _arrow(ax, start, end, colour, style="-", width=2.4):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=colour, lw=width, linestyle=style,
                                shrinkA=0, shrinkB=0, mutation_scale=18))


def _plane(ax, xlim, ylim):
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.grid(True, color="#dddddd", lw=0.6)
    ax.set_xlabel("first coordinate")
    ax.set_ylabel("second coordinate")


def mirror(plt, outdir: Path, z=(3.0, 1.0), v=(1.0, 2.0)) -> Path:
    """One reflection in the plane: the vector z, the mirror line, the normal v and the image Hz."""
    vv = v[0] * v[0] + v[1] * v[1]
    c = (v[0] * z[0] + v[1] * z[1]) / vv
    along = (c * v[0], c * v[1])
    across = (z[0] - along[0], z[1] - along[1])
    hz = (across[0] - along[0], across[1] - along[1])
    reach = max(4.5, 1.25 * max(abs(t) for t in (*z, *hz, *v)))
    fig, ax = plt.subplots(figsize=(8.2, 8.0))
    _plane(ax, (-reach, reach), (-reach, reach))
    d = (-v[1], v[0])                                   # direction of the mirror line
    k = 2 * reach / math.hypot(*d)
    ax.plot([-k * d[0], k * d[0]], [-k * d[1], k * d[1]], color=GREY, lw=2.5, ls="--",
            label="mirror line: all vectors perpendicular to v")
    _arrow(ax, (0, 0), v, GREEN, width=2.0)
    _arrow(ax, (0, 0), z, BLUE)
    _arrow(ax, (0, 0), hz, RED)
    _arrow(ax, (0, 0), across, ORANGE, style=":", width=2.0)
    ax.plot([z[0], hz[0]], [z[1], hz[1]], color=GREY, lw=1.2, ls=":")
    ax.plot([across[0]], [across[1]], "s", color=ORANGE, ms=9, zorder=5)
    ax.text(v[0] + 0.15, v[1] + 0.15, f"v = ({v[0]:g}, {v[1]:g})\nnormal direction", color=GREEN, fontsize=12)
    ax.text(z[0] + 0.15, z[1] + 0.1, f"z = ({z[0]:g}, {z[1]:g})", color=BLUE, fontsize=13)
    ax.text(hz[0] + 0.15, hz[1] - 0.45, f"Hz = ({hz[0]:g}, {hz[1]:g})", color=RED, fontsize=13)
    ax.text(across[0] + 0.25, across[1] - 0.1, f"part of z in the mirror\n({across[0]:g}, {across[1]:g}): kept",
            color="#8a5f00", fontsize=11)
    mid_up = ((z[0] + across[0]) / 2, (z[1] + across[1]) / 2)
    mid_down = ((hz[0] + across[0]) / 2, (hz[1] + across[1]) / 2)
    ax.text(mid_up[0] + 0.38, mid_up[1] + 0.12, f"+({along[0]:g}, {along[1]:g})", color=GREY, fontsize=11)
    ax.text(mid_down[0] + 0.38, mid_down[1], f"−({along[0]:g}, {along[1]:g})", color=GREY, fontsize=11)
    ax.legend(loc="upper left", fontsize=11)
    ax.set_title("A reflection keeps the part in the mirror and flips the part along the normal v",
                 fontsize=12)
    fig.tight_layout()
    path = outdir / "067_mirror.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def two_targets(plt, outdir: Path, x=(3.0, 4.0)) -> Path:
    """The two reflectors that send x to the first axis: target -rho (left) and +rho (right)."""
    rho = math.hypot(*x)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.6))
    for ax, alpha, name in [(axes[0], -rho, "opposite-sign target α = −ρ"),
                            (axes[1], rho, "same-sign target α = +ρ")]:
        _plane(ax, (-7.5, 12.0), (-6.5, 7.5))
        v = (x[0] - alpha, x[1])
        d = (-v[1], v[0])
        k = 12 / math.hypot(*d)
        ax.plot([-k * d[0], k * d[0]], [-k * d[1], k * d[1]], color=GREY, lw=2.2, ls="--",
                label="mirror line (perpendicular to v)")
        _arrow(ax, (0, 0), x, BLUE)
        _arrow(ax, (0, 0), (alpha, 0), RED)
        _arrow(ax, (alpha, 0), x, GREEN, style="-", width=2.0)
        ax.text(x[0] + 0.2, x[1] + 0.2, f"x = ({x[0]:g}, {x[1]:g})", color=BLUE, fontsize=13)
        ax.text(alpha - 1.4, -0.9, f"Hx = ({alpha:g}, 0)", color=RED, fontsize=13)
        mid = ((alpha + x[0]) / 2, x[1] / 2)
        where = (-7.3, 3.0) if alpha < 0 else (5.2, 1.0)
        ax.text(where[0], where[1], f"v = x − αe₁ = ({v[0]:g}, {v[1]:g})", color=GREEN, fontsize=12)
        ax.legend(loc="lower right", fontsize=11)
        ax.set_title(f"{name}\nfirst entry of v: {x[0]:g} − ({alpha:g}) = {v[0]:g}", fontsize=12)
    fig.suptitle("Two mirrors send x = (3, 4) to the first axis. Both arrows have length 5. "
                 "The left one computes v₁ by adding magnitudes (3 + 5); the right one subtracts (3 − 5).",
                 fontsize=12)
    fig.tight_layout()
    path = outdir / "067_two_targets.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def cancellation(plt, outdir: Path) -> Path:
    """Relative error of v1 = 1 - sqrt(1 + t^2): direct subtraction against the rationalized form."""
    getcontext().prec = 60
    ts, direct_err, rational_err = [], [], []
    for k in range(4, 37):
        t = 10.0 ** (-k / 4)
        rho = math.hypot(1.0, t)
        direct = 1.0 - rho
        rationalized = -(t * t) / (1.0 + rho)
        td = Decimal(t)
        reference = Decimal(1) - (Decimal(1) + td * td).sqrt()
        ts.append(t)
        direct_err.append(max(float(abs((Decimal(direct) - reference) / reference)), 1e-18))
        rational_err.append(max(float(abs((Decimal(rationalized) - reference) / reference)), 1e-18))
    fig, ax = plt.subplots(figsize=(10, 6.2))
    ax.loglog(ts, direct_err, "o-", color=RED, lw=2, ms=6, label="direct: 1 − ρ (same-sign target)")
    ax.loglog(ts, rational_err, "s--", color=BLUE, lw=2, ms=6, label="rationalized: −t²/(1 + ρ)")
    ax.axhline(2.0 ** -53, color=GREY, lw=1.2, ls=":")
    ax.text(ts[-1], 6e-15, "dotted line below: unit roundoff u = 2⁻⁵³ ≈ 1.1e−16", color=GREY, fontsize=11, ha="right")
    ax.axhline(1.0, color=GREY, lw=1.2, ls=":")
    ax.text(ts[0], 0.2, "relative error 1: every digit lost", color=GREY, fontsize=11, ha="left")
    ax.invert_xaxis()
    ax.set_xlabel("t, the small second coordinate of x = (1, t)   (smaller to the right)")
    ax.set_ylabel("relative error of the computed v₁")
    ax.set_ylim(1e-18, 30)
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.legend(loc="center right", bbox_to_anchor=(0.995, 0.36), fontsize=11)
    ax.set_title("Subtracting two nearby numbers loses digits as t shrinks;\n"
                 "the rewritten formula stays at rounding level", fontsize=12)
    fig.tight_layout()
    path = outdir / "067_cancellation.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _grid(ax, rows, title, zero_from=None):
    """Draw a matrix as a grid of cells; cells listed in zero_from are hatched (zeros made so far)."""
    m, n = len(rows), len(rows[0])
    import matplotlib.patches as patches
    for i in range(m):
        for j in range(n):
            made_zero = zero_from is not None and (i, j) in zero_from
            face = "#f3f3f3" if made_zero else ("#dbeaf5" if i <= j else "white")
            ax.add_patch(patches.Rectangle((j, m - 1 - i), 1, 1, facecolor=face, edgecolor="black", lw=1.2,
                                           hatch="///" if made_zero else None))
            ax.text(j + 0.5, m - 1 - i + 0.5, str(rows[i][j]).replace("-", "−"), ha="center", va="center", fontsize=17,
                    bbox=dict(facecolor="white", edgecolor="none", pad=2.5) if made_zero else None)
    ax.set_xlim(-0.1, n + 0.1)
    ax.set_ylim(-0.1, m + 0.1)
    ax.set_aspect("equal")
    ax.set_xticks([j + 0.5 for j in range(n)])
    ax.set_xticklabels([f"column {j + 1}" for j in range(n)], fontsize=10)
    ax.set_yticks([m - 1 - i + 0.5 for i in range(m)])
    ax.set_yticklabels([f"row {i + 1}" for i in range(m)], fontsize=10)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title, fontsize=12)


def qr_staircase(plt, outdir: Path) -> Path:
    """A, H1 A and H2 H1 A for the 3-by-2 hand example, with the zeros each reflection makes hatched."""
    F = Fraction
    A = [[F(2), F(-4)], [F(2), F(1)], [F(1), F(3)]]

    def reflect_rows(M, k, v):
        vv = sum(t * t for t in v)
        out = [row[:] for row in M]
        for j in range(len(M[0])):
            c = 2 * sum(v[i] * M[k + i][j] for i in range(len(v))) / vv
            for i in range(len(v)):
                out[k + i][j] = M[k + i][j] - c * v[i]
        return out

    A1 = reflect_rows(A, 0, [F(5), F(2), F(1)])
    A2 = reflect_rows(A1, 1, [F(8), F(4)])
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.4))
    _grid(axes[0], A, "A: the starting matrix")
    _grid(axes[1], A1, "H₁A: reflection 1 uses rows 1–3\nand zeros column 1 below row 1",
          zero_from={(1, 0), (2, 0)})
    _grid(axes[2], A2, "H₂H₁A: reflection 2 uses rows 2–3 only\nand zeros column 2 below row 2",
          zero_from={(1, 0), (2, 0), (2, 1)})
    fig.suptitle("Householder QR builds a staircase of zeros, one column per reflection. "
                 "Hatched cells are zeros already made; shaded cells form R.", fontsize=12)
    fig.tight_layout()
    path = outdir / "067_qr_staircase.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def line_fit(plt, outdir: Path, inputs=(0.0, 1.0, 2.0), targets=(1.0, 2.0, 2.0)) -> Path:
    """The three-point line fit: data, least-squares line and the three residuals."""
    import numpy as np
    t = np.array(inputs, dtype=float)
    b = np.array(targets, dtype=float)
    A = np.column_stack([np.ones_like(t), t])
    theta = np.linalg.lstsq(A, b, rcond=None)[0]
    fitted = A @ theta
    fig, ax = plt.subplots(figsize=(9, 6.4))
    grid = np.linspace(t.min() - 0.5, t.max() + 0.5, 50)
    ax.plot(grid, theta[0] + theta[1] * grid, color=BLUE, lw=2.4,
            label=f"least-squares line: {theta[0]:.4f} + {theta[1]:.4f}·input")
    ax.plot(t, b, "o", color="black", ms=11, label="observations b", zorder=5)
    ax.plot(t, fitted, "s", color=ORANGE, ms=9, label="fitted values Aθ", zorder=4)
    for ti, bi, fi in zip(t, b, fitted):
        ax.plot([ti, ti], [fi, bi], color=RED, lw=2.5, ls="--")
        ax.text(ti + 0.05, (bi + fi) / 2, f"r = {bi - fi:+.4f}", color=RED, fontsize=12, va="center")
    ax.plot([], [], color=RED, lw=2.5, ls="--", label="residuals r = b − Aθ")
    sse = float(np.sum((b - fitted) ** 2))
    ax.set_xlabel("input")
    ax.set_ylabel("target")
    ax.grid(True, color="#dddddd", lw=0.6)
    ax.legend(loc="lower right", fontsize=11)
    ax.set_title(f"The line that makes the sum of squared residuals smallest: SSE = {sse:.4f}", fontsize=12)
    fig.tight_layout()
    path = outdir / "067_line_fit.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _cgs(np, A):
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    for j in range(n):
        R[:j, j] = Q[:, :j].T @ A[:, j]
        v = A[:, j] - Q[:, :j] @ R[:j, j]
        R[j, j] = np.linalg.norm(v)
        Q[:, j] = v / R[j, j]
    return Q, R


def _mgs(np, A):
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            R[i, j] = Q[:, i] @ v
            v -= R[i, j] * Q[:, i]
        R[j, j] = np.linalg.norm(v)
        Q[:, j] = v / R[j, j]
    return Q, R


def orthogonality_loss(plt, outdir: Path, powers=tuple(range(2, 33))) -> Path:
    """Size of Q^T Q - I for classical GS, modified GS and Householder on the family A_eps."""
    import numpy as np
    u = 2.0 ** -53
    kappas, c, mg, h = [], [], [], []
    for p in powers:
        eps = 10.0 ** (-p / 4)
        A = np.array([[1.0, 1.0, 1.0], [eps, 0, 0], [0, eps, 0], [0, 0, eps]])
        kappas.append(math.sqrt(3 + eps * eps) / eps)
        eye = np.eye(3)
        c.append(np.linalg.norm(_cgs(np, A)[0].T @ _cgs(np, A)[0] - eye, "fro"))
        mg.append(np.linalg.norm(_mgs(np, A)[0].T @ _mgs(np, A)[0] - eye, "fro"))
        Qh = np.linalg.qr(A)[0]
        h.append(np.linalg.norm(Qh.T @ Qh - eye, "fro"))
    kappas = np.array(kappas)
    fig, ax = plt.subplots(figsize=(10.5, 6.6))
    ax.loglog(kappas, c, "o-", color=RED, lw=2, ms=6, label="classical Gram–Schmidt")
    ax.loglog(kappas, mg, "s--", color=ORANGE, lw=2, ms=6, label="modified Gram–Schmidt")
    ax.loglog(kappas, h, "^-.", color=BLUE, lw=2, ms=6, label="Householder (np.linalg.qr)")
    ax.loglog(kappas, np.minimum(u * kappas ** 2, 1.0), color=GREY, lw=1.2, ls=":")
    ax.loglog(kappas, u * kappas, color=GREY, lw=1.2, ls=":")
    ax.axhline(u, color=GREY, lw=1.2, ls=":")
    ax.text(kappas[-1] * 1.3, min(u * kappas[-1] ** 2, 1.0), "u·κ²", color=GREY, fontsize=12, va="center")
    ax.text(kappas[-1] * 1.3, u * kappas[-1], "u·κ", color=GREY, fontsize=12, va="center")
    ax.text(kappas[-1] * 1.3, u * 2.2, "u", color=GREY, fontsize=12, va="center")
    ax.set_xlim(kappas[0] / 2, kappas[-1] * 8)
    ax.set_ylim(1e-17, 10)
    ax.set_xlabel("condition number κ₂(A_ε) = √(3 + ε²)/ε   (columns closer to dependent to the right)")
    ax.set_ylabel("orthogonality defect ‖QᵀQ − I‖ (Frobenius)")
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.legend(loc="upper left", fontsize=11)
    ax.set_title("Loss of orthogonality on a nearly dependent matrix:\n"
                 "classical grows like κ², modified like κ, Householder stays near u", fontsize=12)
    fig.tight_layout()
    path = outdir / "067_orthogonality_loss.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _exact_ls(np, A, b):
    F = Fraction
    m, n = A.shape
    Af = [[F(float(t)) for t in row] for row in A]
    bf = [F(float(t)) for t in b]
    M = [[sum(Af[k][i] * Af[k][j] for k in range(m)) for j in range(n)]
         + [sum(Af[k][i] * bf[k] for k in range(m))] for i in range(n)]
    for k in range(n):
        p = next(i for i in range(k, n) if M[i][k] != 0)
        M[k], M[p] = M[p], M[k]
        M[k] = [t / M[k][k] for t in M[k]]
        for i in range(n):
            if i != k:
                M[i] = [a - M[i][k] * c for a, c in zip(M[i], M[k])]
    return np.array([float(M[i][n]) for i in range(n)])


def ls_error(plt, outdir: Path, seed=7, m=12, n=3) -> Path:
    """Least-squares parameter error against the condition number: QR and the normal equations."""
    import numpy as np
    u = 2.0 ** -53
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.standard_normal((m, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    theta = rng.standard_normal(n)
    kappas, e_qr, e_ne, e_inv = [], [], [], []
    for q in range(2, 25):
        power = q / 2
        sigma = np.logspace(0, -power, n)
        A = (U * sigma) @ V.T
        b = A @ theta
        ref = _exact_ls(np, A, b)
        Q, R = np.linalg.qr(A)
        kappas.append(10.0 ** power)
        e_qr.append(np.linalg.norm(np.linalg.solve(R, Q.T @ b) - ref) / np.linalg.norm(ref))
        G, h = A.T @ A, A.T @ b
        try:
            e_ne.append(np.linalg.norm(np.linalg.solve(G, h) - ref) / np.linalg.norm(ref))
        except np.linalg.LinAlgError:
            e_ne.append(np.nan)
        try:
            e_inv.append(np.linalg.norm(np.linalg.inv(G) @ h - ref) / np.linalg.norm(ref))
        except np.linalg.LinAlgError:
            e_inv.append(np.nan)
    kappas = np.array(kappas)
    floor = 1e-17
    fig, ax = plt.subplots(figsize=(10.5, 6.6))
    ax.loglog(kappas, np.maximum(e_ne, floor), "o-", color=RED, lw=2, ms=6,
              label="normal equations: solve(AᵀA, Aᵀb)")
    ax.loglog(kappas, np.maximum(e_inv, floor), "x:", color=PURPLE, lw=1.6, ms=8,
              label="explicit inverse: inv(AᵀA) @ Aᵀb")
    ax.loglog(kappas, np.maximum(e_qr, floor), "^-.", color=BLUE, lw=2, ms=6,
              label="Householder QR, then a triangular solve")
    ax.loglog(kappas, np.minimum(u * kappas ** 2, 1.0), color=GREY, lw=1.2, ls=":")
    ax.loglog(kappas, u * kappas, color=GREY, lw=1.2, ls=":")
    ax.text(kappas[-1] * 2.2, 0.25, "u·κ² (capped at 1)", color=GREY, fontsize=11, va="center")
    ax.text(kappas[-1] * 1.3, u * kappas[-1], "u·κ", color=GREY, fontsize=11, va="center")
    ax.axvline(1 / math.sqrt(u), color=GREY, lw=1.0, ls="--")
    ax.text(1 / math.sqrt(u) * 1.15, 3e-17, "κ = 1/√u ≈ 9.5e7:\nκ² reaches 1/u", color=GREY, fontsize=10)
    ax.set_xlim(kappas[0] / 2, kappas[-1] * 300)
    ax.set_ylim(1e-17, 100)
    ax.set_xlabel("condition number κ₂(A) of the design matrix")
    ax.set_ylabel("relative parameter error ‖θ̂ − θ_ref‖ / ‖θ_ref‖")
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.legend(loc="upper left", fontsize=11)
    ax.set_title("Least squares as conditioning worsens: forming AᵀA squares the condition number\n"
                 f"(random {m}-by-{n} designs with chosen singular values; reference solved in exact fractions)",
                 fontsize=12)
    fig.tight_layout()
    path = outdir / "067_ls_error.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def flat_valley(plt, outdir: Path, eps=0.1) -> Path:
    """Level curves of the residual length for A = diag(1, eps): a long flat valley in theta_2."""
    import numpy as np
    t1 = np.linspace(-0.6, 2.6, 321)
    t2 = np.linspace(-0.6, 2.6, 321)
    T1, T2 = np.meshgrid(t1, t2)
    res = np.sqrt((1 - T1) ** 2 + (eps - eps * T2) ** 2)
    fig, ax = plt.subplots(figsize=(9.2, 9.0))
    levels = [0.05, 0.1, 0.15]
    cs = ax.contour(T1, T2, res, levels=levels, colors=GREY, linewidths=1.3)
    for level in levels:
        ax.text(1.06, 1 + level / eps - 0.08, f"residual {level:.2f}", color=GREY, fontsize=10)
    ax.set_aspect("equal")
    ax.plot([1], [1], "o", color=BLUE, ms=12, zorder=5, label="exact minimizer θ⋆ = (1, 1): residual 0")
    ax.plot([1], [0], "s", color=RED, ms=11, zorder=5,
            label=f"trial θ̂ = (1, 0): residual {eps:g}, parameter error 1")
    ax.plot([1 + eps], [1], "^", color=ORANGE, ms=11, zorder=5,
            label=f"trial ({1 + eps:g}, 1): the same residual {eps:g}, parameter error {eps:g}")
    ax.annotate("", xy=(1, 0.06), xytext=(1, 0.94),
                arrowprops=dict(arrowstyle="<->", color=RED, lw=1.8))
    ax.text(0.8, 0.5, "1 unit of\nparameter error", color=RED, fontsize=11, va="center", ha="right")
    ax.set_xlabel("θ₁ (changes the output by 1 per unit)")
    ax.set_ylabel(f"θ₂ (changes the output by only ε = {eps:g} per unit)")
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(True, color="#dddddd", lw=0.6)
    ax.set_title(f"A = diag(1, ε), ε = {eps:g}: the residual is nearly flat along θ₂,\n"
                 "so equal residuals do not mean equal parameter errors", fontsize=12)
    fig.tight_layout()
    path = outdir / "067_flat_valley.png"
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
    return [mirror(plt, outdir), two_targets(plt, outdir), cancellation(plt, outdir),
            qr_staircase(plt, outdir), line_fit(plt, outdir), orthogonality_loss(plt, outdir),
            ls_error(plt, outdir), flat_valley(plt, outdir)]


if __name__ == "__main__":
    for p in make(Path(__file__).resolve().parents[3] / "prereq" / "figures"):
        print(p.name)
