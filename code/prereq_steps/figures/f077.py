"""f077.py -- figures for prereq lesson 077 (complex Householder QR and Schur factorization).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Run it as a script to write the tracked copies into prereq/figures/.

Only NumPy and Matplotlib are used. The drawing functions take their numbers as arguments with the
lesson's values as defaults, so the companion notebook can call them with numbers the reader changed.
"""
from __future__ import annotations

import math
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


def _c(value, digits=3):
    """A complex number written the way the lesson writes it: 3+4i, -5i, 0.6+0.8i."""
    value = complex(value)
    re, im = round(value.real, 6) + 0.0, round(value.imag, 6) + 0.0
    if im == 0:
        return f"{re:.{digits}g}"
    unit = "" if abs(im) == 1 else f"{abs(im):.{digits}g}"
    if re == 0:
        return ("−" if im < 0 else "") + unit + "i"
    return f"{re:.{digits}g}" + ("−" if im < 0 else "+") + unit + "i"


def reflector(np, x):
    """The lesson's reflector for a complex column x: returns (H, alpha, v) with H x = alpha e1."""
    x = np.asarray(x, dtype=complex)
    s = x.shape[0]
    rho = float(np.linalg.norm(x))
    if rho == 0.0:
        return np.eye(s, dtype=complex), 0.0 + 0.0j, np.zeros(s, dtype=complex)
    p = x[0] / abs(x[0]) if x[0] != 0 else 1.0
    alpha = -p * rho
    v = x.copy()
    v[0] = v[0] - alpha
    H = np.eye(s, dtype=complex) - 2.0 * np.outer(v, v.conj()) / np.vdot(v, v)
    return H, alpha, v


def schur_by_induction(np, A):
    """Complex Schur factors by the lesson's proof: an eigenvector, a unitary completion, recursion."""
    A = np.asarray(A, dtype=complex)
    n = A.shape[0]
    if n == 1:
        return np.eye(1, dtype=complex), A.copy()
    values, vectors = np.linalg.eig(A)
    first = int(np.argmax(np.abs(values)))             # a fixed, documented choice: largest modulus first
    Q1, _, _ = reflector(np, vectors[:, first])
    block = Q1.conj().T @ A @ Q1
    V, _ = schur_by_induction(np, block[1:, 1:])
    embed = np.eye(n, dtype=complex)
    embed[1:, 1:] = V
    Q = Q1 @ embed
    return Q, Q.conj().T @ A @ Q


def real_reflector(plt, outdir: Path, x=(3.0, 4.0)) -> Path:
    """A real Householder reflection in the plane: x, its mirror line, v and the image H x on the first axis."""
    rho = math.hypot(x[0], x[1])
    sign = 1.0 if x[0] >= 0 else -1.0
    alpha = -sign * rho
    v = (x[0] - alpha, x[1])
    fig, ax = plt.subplots(figsize=(9.0, 10.2))
    lim = rho * 1.25
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    circle = [(rho * math.cos(a), rho * math.sin(a)) for a in [2 * math.pi * i / 360 for i in range(361)]]
    ax.plot([c[0] for c in circle], [c[1] for c in circle], color="#bbbbbb", lw=1.0)
    ax.text(-0.72 * rho, -0.86 * rho, f"circle of radius {rho:g}:\nall vectors as long as x", color=GREY,
            fontsize=10.5, ha="center")
    # the mirror: the line through the origin perpendicular to v
    m = (-v[1], v[0])
    mn = math.hypot(*m)
    m = (m[0] / mn, m[1] / mn)
    ax.plot([-lim * m[0], lim * m[0]], [-lim * m[1], lim * m[1]], "--", color=GREY, lw=1.8,
            label="mirror line (all y with v·y = 0): H leaves it fixed")
    _arrow(ax, (0, 0), x, BLUE)
    ax.plot([], [], color=BLUE, lw=2.4, label=f"x = ({x[0]:g}, {x[1]:g}), length {rho:g}")
    _arrow(ax, (0, 0), (alpha, 0.0), RED, style="--")
    ax.plot([], [], color=RED, lw=2.4, ls="--", label=f"H x = ({alpha:g}, 0) = alpha e1: same length, on the first axis")
    _arrow(ax, (alpha, 0.0), x, GREEN, style=":")
    ax.plot([], [], color=GREEN, lw=2.4, ls=":", label=f"v = x − alpha e1 = ({v[0]:g}, {v[1]:g}): the direction that is reversed")
    ax.text(x[0] + 0.15, x[1] + 0.2, "x", color=BLUE, fontsize=14, fontweight="bold")
    ax.text(alpha - 0.2, 0.3, "H x", color=RED, fontsize=14, fontweight="bold", ha="center")
    ax.text((alpha + x[0]) / 2 - 0.35, x[1] / 2 + 0.35, "v", color=GREEN, fontsize=14, fontweight="bold")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.grid(True, color="#dddddd", lw=0.6)
    ax.set_xlabel("first component")
    ax.set_ylabel("second component")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), fontsize=10, ncol=1)
    ax.set_title("A real Householder reflector: x is mirrored onto the first axis.\n"
                 "The mirror is perpendicular to v = x − alpha e1", fontsize=12.5)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.93, bottom=0.2)
    path = outdir / "077_real_reflector.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def complex_phase(plt, outdir: Path, vectors=((4j, 3), (3 + 4j, 12))) -> Path:
    """The leading entry x_1, its phase p, the target alpha = -p rho and v_1 = x_1 - alpha in the complex plane."""
    import numpy as np

    fig, axes = plt.subplots(1, len(vectors), figsize=(7.6 * len(vectors), 7.4))
    if len(vectors) == 1:
        axes = [axes]
    for ax, x in zip(axes, vectors):
        _, alpha, v = reflector(np, x)
        x1 = complex(x[0])
        rho = abs(alpha)
        p = x1 / abs(x1) if x1 != 0 else 1.0
        lim = (abs(x1) + rho) * 1.18
        angles = np.linspace(0, 2 * np.pi, 361)
        ax.plot(np.cos(angles), np.sin(angles), color="#999999", lw=1.0, ls=":")
        ax.plot(rho * np.cos(angles), rho * np.sin(angles), color="#bbbbbb", lw=1.0)
        ax.plot([-lim * p.real, lim * p.real], [-lim * p.imag, lim * p.imag], color="#cccccc", lw=1.0)
        ax.axhline(0, color="black", lw=0.8)
        ax.axvline(0, color="black", lw=0.8)
        points = [(x1, BLUE, "o", f"x₁ = {_c(x1)}, modulus {abs(x1):g}"),
                  (p, PURPLE, "D", f"p = x₁/|x₁| = {_c(p)}, modulus 1"),
                  (alpha, RED, "s", f"alpha = −p·rho = {_c(alpha)}, modulus rho = {rho:g}"),
                  (v[0], GREEN, "^", f"v₁ = x₁ − alpha = {_c(v[0])}, modulus |x₁| + rho = {abs(v[0]):g}")]
        for value, colour, marker, label in points:
            ax.plot([value.real], [value.imag], marker, color=colour, ms=11, label=label, zorder=5)
        _arrow(ax, (alpha.real, alpha.imag), (x1.real, x1.imag), GREEN, style=":", width=1.8)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.grid(True, color="#dddddd", lw=0.6)
        ax.set_xlabel("real part")
        ax.set_ylabel("imaginary part")
        ax.legend(loc="upper left" if p.real + p.imag < 0.5 else "lower right", fontsize=9.5)
        ax.set_title(f"x = ({_c(x[0])}, {_c(x[1])}): rho = {rho:g}\n"
                     "alpha is on the ray opposite to x₁, at distance rho", fontsize=12)
    fig.suptitle("The complex target: same line through 0 as the leading entry, opposite side, length of the whole vector",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = outdir / "077_complex_phase.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _grid(ax, np, M, title, fmt="{:.2f}", zero=1e-10):
    """A matrix drawn as a grid of cells: shaded and labelled with the modulus where the entry is nonzero."""
    M = np.asarray(M)
    rows, cols = M.shape
    mags = np.abs(M)
    top = mags.max() if mags.max() > 0 else 1.0
    for i in range(rows):
        for j in range(cols):
            nonzero = mags[i, j] > zero
            shade = 0.25 + 0.6 * mags[i, j] / top if nonzero else 0.0
            ax.add_patch(plt_rect((j, rows - 1 - i), 1, 1, facecolor=(0.0, 0.447, 0.698, shade) if nonzero else "white",
                                  edgecolor="black", lw=1.2, hatch=None if nonzero else "///"))
            ax.text(j + 0.5, rows - 1 - i + 0.5, fmt.format(mags[i, j]) if nonzero else "0",
                    ha="center", va="center", fontsize=12, color="black" if shade < 0.6 else "white",
                    fontweight="bold" if nonzero else "normal",
                    bbox=None if nonzero else dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_aspect("equal")
    ax.set_xticks([j + 0.5 for j in range(cols)])
    ax.set_xticklabels([f"col {j + 1}" for j in range(cols)])
    ax.set_yticks([rows - 1 - i + 0.5 for i in range(rows)])
    ax.set_yticklabels([f"row {i + 1}" for i in range(rows)])
    ax.tick_params(length=0)
    ax.set_title(title, fontsize=12)


def plt_rect(*args, **kwargs):
    import matplotlib.patches as patches
    return patches.Rectangle(*args, **kwargs)


def qr_staircase(plt, outdir: Path, matrix=((4j, 1), (3, 1j), (0, 2))) -> Path:
    """The moduli of the entries of A, of H1 A and of H2 H1 A: zeros appear below the diagonal column by column."""
    import numpy as np

    A = np.array(matrix, dtype=complex)
    m, n = A.shape
    stages = [A.copy()]
    R = A.copy()
    for j in range(min(m, n)):
        H_hat = np.eye(m, dtype=complex)
        H_hat[j:, j:] = reflector(np, R[j:, j])[0]
        R = H_hat @ R
        stages.append(R.copy())
    fig, axes = plt.subplots(1, len(stages), figsize=(5.2 * len(stages), 5.6))
    titles = ["A (moduli of the entries)"] + [
        f"after stage {j}: " + " ".join(f"Ĥ{i}" for i in range(j, 0, -1)) + " A" for j in range(1, len(stages))]
    for ax, M, title in zip(axes, stages, titles):
        _grid(ax, np, M, title)
    norms = ",  ".join(f"column {j + 1}: {np.linalg.norm(A[:, j]):.3f}" for j in range(n))
    fig.suptitle("Householder QR: each stage puts zeros (hatched) below one diagonal entry and keeps every column's length\n"
                 f"(column lengths of A: {norms}; compare the columns of the last grid)", fontsize=12.5)
    fig.tight_layout()
    path = outdir / "077_qr_staircase.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def hidden_block_example(np):
    """A real 4 by 4 matrix with eigenvalues 3, 1+2i, 1-2i, -1: returns (A, real block form, orthogonal basis)."""
    rng = np.random.default_rng(3)
    hidden = np.array([[3.0, 1.0, 0.0, 2.0],
                       [0.0, 1.0, 4.0, 1.0],
                       [0.0, -1.0, 1.0, 0.5],
                       [0.0, 0.0, 0.0, -1.0]])
    basis, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    return basis @ hidden @ basis.T, hidden, basis


def schur_patterns(plt, outdir: Path) -> Path:
    """A dense real matrix, a real Schur form with a 2 by 2 block, a complex Schur form, and the eigenvalues."""
    import numpy as np

    A, hidden, _ = hidden_block_example(np)
    _, T = schur_by_induction(np, A)
    fig, axes = plt.subplots(1, 4, figsize=(22.5, 6.2))
    _grid(axes[0], np, A, "A: real, every entry nonzero\n(moduli shown)")
    _grid(axes[1], np, hidden, "a real Schur form OᵀAO: block upper triangular,\none 2 by 2 block for the pair 1 ± 2i")
    _grid(axes[2], np, T, "a complex Schur form Q*AQ: upper triangular,\ndiagonal moduli 3, √5, √5, 1")
    ax = axes[3]
    diagonal = np.diag(T)
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    angles = np.linspace(0, 2 * np.pi, 361)
    ax.plot(np.cos(angles), np.sin(angles), color="#999999", lw=1.0, ls=":", label="unit circle")
    ax.plot(diagonal.real, diagonal.imag, "o", color=RED, ms=12, label="diagonal entries of T = eigenvalues of A")
    for value in diagonal:
        ax.annotate(f"{value.real:.0f}{value.imag:+.0f}i" if abs(value.imag) > 1e-9 else f"{value.real:.0f}",
                    (value.real, value.imag), textcoords="offset points", xytext=(10, 8), fontsize=12)
    ax.set_xlim(-2.2, 4.2)
    ax.set_ylim(-3.2, 3.2)
    ax.set_aspect("equal")
    ax.grid(True, color="#dddddd", lw=0.6)
    ax.set_xlabel("real part")
    ax.set_ylabel("imaginary part")
    ax.legend(loc="upper left", fontsize=10)
    ax.set_title("the diagonal of T in the complex plane:\na real matrix's nonreal eigenvalues come in conjugate pairs", fontsize=12)
    fig.suptitle("Unitarily similar to upper triangular: same matrix in a new orthonormal basis, zeros below the diagonal, "
                 "eigenvalues on the diagonal", fontsize=13)
    fig.tight_layout()
    path = outdir / "077_schur_patterns.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def schur_vs_eigen(plt, outdir: Path, couplings=(0.0, 1.0, 3.0)) -> Path:
    """For T = [[1, K], [0, 2]]: the perpendicular Schur vectors e1, e2 and the two eigenvector directions."""
    fig, axes = plt.subplots(1, len(couplings), figsize=(6.0 * len(couplings), 6.4))
    for ax, K in zip(axes, couplings):
        ax.axhline(0, color="black", lw=0.8)
        ax.axvline(0, color="black", lw=0.8)
        angles = [2 * math.pi * i / 360 for i in range(361)]
        ax.plot([math.cos(a) for a in angles], [math.sin(a) for a in angles], color="#cccccc", lw=1.0)
        _arrow(ax, (0, 0), (1, 0), BLUE)
        _arrow(ax, (0, 0), (0, 1), BLUE, style="--")
        norm = math.hypot(K, 1.0)
        eig = (K / norm, 1.0 / norm)
        _arrow(ax, (0, 0), (1.0, 0.0), RED, style=":", width=1.6)
        _arrow(ax, (0, 0), eig, RED, style=":", width=2.8)
        ax.plot([], [], color=BLUE, lw=2.4, label="Schur vector q₁ = e₁ (also the eigenvector for 1)")
        ax.plot([], [], color=BLUE, lw=2.4, ls="--", label="Schur vector q₂ = e₂ (perpendicular to q₁)")
        ax.plot([], [], color=RED, lw=2.8, ls=":", label=f"eigenvector for 2: ({K:g}, 1)/{norm:.3g}")
        angle = math.degrees(math.atan2(1.0, K))
        ax.text(0.03, -0.42, f"angle between the two eigenvectors: {angle:.1f}°\n"
                             f"eigenpair residual of q₂: |T e₂ − 2 e₂| = {K:g}", fontsize=10.5)
        ax.set_xlim(-0.6, 1.5)
        ax.set_ylim(-0.6, 1.5)
        ax.set_aspect("equal")
        ax.grid(True, color="#dddddd", lw=0.6)
        ax.set_xlabel("first component")
        ax.set_ylabel("second component")
        ax.legend(loc="upper right", fontsize=9)
        ax.set_title(f"T = [[1, {K:g}], [0, 2]]", fontsize=12.5)
    fig.suptitle("Schur vectors stay perpendicular for every coupling K; the eigenvectors lean together as K grows",
                 fontsize=13)
    fig.tight_layout()
    path = outdir / "077_schur_vs_eigen.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def transient_growth(plt, outdir: Path, couplings=(0.0, 1.0, 5.0), radius=0.9, steps=120) -> Path:
    """|W^k| in the 2-norm for W = [[r, K], [0, r]]: same eigenvalues, very different behaviour before the decay."""
    import numpy as np

    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    styles = [("o-", BLUE), ("s--", ORANGE), ("^-.", RED), ("d:", GREEN)]
    ks = np.arange(1, steps + 1)
    for (style, colour), K in zip(styles, couplings):
        W = np.array([[radius, K], [0.0, radius]])
        power = np.eye(2)
        norms = []
        for _ in ks:
            power = power @ W
            norms.append(np.linalg.norm(power, 2))
        ax.semilogy(ks, norms, style, color=colour, ms=4, lw=1.3, markevery=4,
                    label=f"coupling K = {K:g}: peak {max(norms):.2f} at k = {int(np.argmax(norms)) + 1}")
    ax.semilogy(ks, radius ** ks, "-", color=GREY, lw=1.0, label=f"{radius:g}^k: what the eigenvalues alone predict")
    ax.axhline(1.0, color="black", lw=0.8)
    ax.set_xlabel("power k (number of time steps)")
    ax.set_ylabel("2-norm of W^k (log scale)")
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.legend(loc="upper right", fontsize=10.5)
    ax.set_title(f"W = [[{radius:g}, K], [0, {radius:g}]]: both eigenvalues are {radius:g} for every K.\n"
                 "The coupling above the Schur diagonal decides how large W^k becomes before it decays", fontsize=12.5)
    fig.tight_layout()
    path = outdir / "077_transient_growth.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches  # noqa: F401  (used by plt_rect)
    import matplotlib.pyplot as plt
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [real_reflector(plt, outdir), complex_phase(plt, outdir), qr_staircase(plt, outdir),
            schur_patterns(plt, outdir), schur_vs_eigen(plt, outdir), transient_growth(plt, outdir)]


if __name__ == "__main__":
    for p in make(Path(__file__).resolve().parents[3] / "prereq" / "figures"):
        print(p.name)
