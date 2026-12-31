"""f075.py -- figures for prereq lesson 075 (complex inner products, normal spectra, eigenpair residuals).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a marker shape, a line style or a text label.
"""
from __future__ import annotations

from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#777777"


def _arrow(ax, start, end, color, lw=2.4, style="-"):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=style, shrinkA=0, shrinkB=0))


def _conjugate_length(plt, path, z=3 + 4j, u=(1, 1j)):
    """Left: z, its conjugate and its modulus. Right: the two ways of summing the entries of u."""
    z = complex(z)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.6, 5.6))
    m = max(abs(z.real), abs(z.imag), 1.0) + 1.3
    a.axhline(0, color="black", lw=0.8)
    a.axvline(0, color="black", lw=0.8)
    _arrow(a, (0, 0), (z.real, z.imag), BLUE)
    _arrow(a, (0, 0), (z.real, -z.imag), ORANGE, style="--")
    a.plot([z.real, z.real], [0, z.imag], color=GREY, lw=1.2, linestyle=":")
    a.plot([z.real, z.real], [0, -z.imag], color=GREY, lw=1.2, linestyle=":")
    a.scatter([z.real], [z.imag], s=90, color=BLUE, marker="o", zorder=4)
    a.scatter([z.real], [-z.imag], s=90, color=ORANGE, marker="s", zorder=4)
    a.text(z.real + 0.15, z.imag + 0.15, f"z = {z.real:g} + {z.imag:g}i", fontsize=11)
    a.text(z.real + 0.15, -z.imag - 0.45, f"conj(z) = {z.real:g} - {z.imag:g}i", fontsize=11)
    a.text(-3.0, z.imag / 2 + 0.25, f"length |z| = {abs(z):g}", fontsize=11, color=BLUE)
    a.text(z.real / 2 - 0.3, -0.45, f"{z.real:g}", fontsize=10, color=GREY)
    a.text(z.real + 0.1, z.imag / 2, f"{z.imag:g}", fontsize=10, color=GREY)
    a.set_xlim(-3.2, m + 1.6)
    a.set_ylim(-m, m)
    a.set_aspect("equal")
    a.grid(True, alpha=0.3)
    a.set_xlabel("real part")
    a.set_ylabel("imaginary part")
    zz, cz = z * z, z.conjugate() * z
    a.set_title(f"One complex number: z*z = {zz.real:g} + {zz.imag:g}i is not a length;\n"
                f"conj(z)*z = {cz.real:g} = |z| squared is")

    rows = [("without the conjugate: add u_j * u_j", [complex(e) * complex(e) for e in u], RED, 1.0),
            ("with the conjugate: add conj(u_j) * u_j", [complex(e).conjugate() * complex(e) for e in u], GREEN, -1.0)]
    b.axhline(0, color="black", lw=0.8)
    b.axvline(0, color="black", lw=0.8)
    for label, terms, color, level in rows:
        position = 0j
        for j, term in enumerate(terms):
            offset = level + 0.45 * j * (1 if level > 0 else -1)
            _arrow(b, (position.real, position.imag + offset), ((position + term).real, (position + term).imag + offset), color)
            b.text((position + term / 2).real - 0.3, (position + term / 2).imag + offset + 0.1,
                   f"term {j}: {term.real:g}" + (f" + {term.imag:g}i" if term.imag else ""), fontsize=10, color=color)
            position += term
        b.scatter([position.real], [position.imag + level + 0.45 * (len(terms) - 1) * (1 if level > 0 else -1)],
                  s=110, color=color, marker="D", zorder=4)
        total = f"{position.real:g}" + (f" + {position.imag:g}i" if position.imag else "")
        b.text(-2.9, level + (0.25 if level > 0 else -0.45), f"{label}\nends at {total}", fontsize=10.5, color=color)
    b.set_xlim(-3.0, 3.0)
    b.set_ylim(-2.4, 2.4)
    b.set_xlabel("real part of the running sum")
    b.set_yticks([])
    b.grid(True, axis="x", alpha=0.3)
    b.set_title("The vector u = (1, i): the squares cancel to 0,\nthe conjugated products add to 2 = length squared")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _spectra_classes(plt, path):
    """Eigenvalues of the lesson's 2 by 2 examples in the complex plane, one panel per class."""
    import numpy as np
    Q = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    panels = [
        ("Hermitian: A = A*\neigenvalues on the real axis", [("H = [[2, i], [-i, 2]]", np.array([[2, 1j], [-1j, 2]]), BLUE, "o")]),
        ("Unitary: A* A = I\neigenvalues on the unit circle", [("Q = [[1, i], [i, 1]]/sqrt(2)", Q, GREEN, "s"),
                                                             ("R = [[0, -1], [1, 0]]", np.array([[0, -1], [1, 0]]), ORANGE, "^")]),
        ("Normal: A* A = A A*\neigenvalues anywhere", [("N = Q diag(i, 2) Q*", Q @ np.diag([1j, 2]) @ Q.conj().T, PURPLE, "D"),
                                                    ("S = [[2, i], [i, 2]]", np.array([[2, 1j], [1j, 2]]), RED, "v")]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.4))
    circle = np.linspace(0, 2 * np.pi, 400)
    for ax, (title, items) in zip(axes, panels):
        ax.axhline(0, color="black", lw=2.2 if "Hermitian" in title else 0.8)
        ax.axvline(0, color="black", lw=0.8)
        ax.plot(np.cos(circle), np.sin(circle), color=GREY, lw=2.2 if "Unitary" in title else 0.8,
                linestyle="-" if "Unitary" in title else ":")
        for label, A, color, marker in items:
            values = np.linalg.eigvals(A)
            ax.scatter(values.real, values.imag, s=150, color=color, marker=marker, edgecolor="black", zorder=4, label=label)
            for value in values:
                text = (f"{value.real:.3g}" if abs(value.imag) < 1e-9 else f"{value.imag:.3g}i" if abs(value.real) < 1e-9
                        else f"{value.real:.3g}{value.imag:+.3g}i")
                ax.annotate(text, (value.real, value.imag), textcoords="offset points", xytext=(9, 9), fontsize=10)
        ax.set_xlim(-1.8, 3.8)
        ax.set_ylim(-2.2, 2.2)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("real part")
        ax.set_title(title, fontsize=11)
        ax.legend(loc="lower right", fontsize=9)
    axes[0].set_ylabel("imaginary part")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _residual_vs_angle(plt, path, low=1.0, high=3.0, mark_degrees=45.0):
    """Residual of the Rayleigh pair and distance to the spectrum, as x turns from one eigenvector to the other."""
    import numpy as np
    theta = np.linspace(0, np.pi / 2, 400)
    gap = high - low
    rho = low + gap * np.sin(theta) ** 2
    residual = gap * np.sin(theta) * np.cos(theta)
    distance = np.minimum(rho - low, high - rho)
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    ax.plot(np.degrees(theta), residual, color=BLUE, lw=2.6, label="residual |Hx - rho x|")
    ax.plot(np.degrees(theta), distance, color=RED, lw=2.4, linestyle="--", label="distance from rho to the nearest eigenvalue")
    ax.plot(np.degrees(theta), rho, color=GREY, lw=1.6, linestyle=":", label="the Rayleigh value rho = x*Hx")
    ax.fill_between(np.degrees(theta), distance, residual, color=BLUE, alpha=0.12)
    t = np.radians(mark_degrees)
    r_here = gap * np.sin(t) * np.cos(t)
    d_here = min(gap * np.sin(t) ** 2, gap * np.cos(t) ** 2)
    ax.scatter([mark_degrees, mark_degrees], [r_here, d_here], s=90, color="black", zorder=5)
    ax.annotate(f"at {mark_degrees:g} degrees:\nresidual {r_here:.3f}, distance {d_here:.3f}", (mark_degrees, r_here),
                textcoords="offset points", xytext=(12, 22), fontsize=10, arrowprops=dict(arrowstyle="->", color="black"))
    ax.text(1.5, low + 0.6, f"x = eigenvector for {low:g}", fontsize=10)
    ax.text(66, high - 0.85, f"x = eigenvector for {high:g}", fontsize=10)
    ax.set_xlabel("mixing angle theta in degrees (0: first eigenvector, 90: second eigenvector)")
    ax.set_ylabel("value")
    ax.set_xlim(0, 90)
    ax.set_ylim(0, high + 0.5)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=10)
    ax.set_title(f"Hermitian H with eigenvalues {low:g} and {high:g}: the dashed curve never rises above the solid one")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _bound_scatter(plt, path, trials=600, seed=2, witness_K=(1, 3, 10, 30)):
    """Distance to the spectrum against residual: normal matrices stay under the diagonal, the witness does not."""
    import numpy as np
    rng = np.random.default_rng(seed)
    residuals, distances = [], []
    for _ in range(trials):
        n = int(rng.integers(2, 6))
        Q = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
        eigenvalues = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        A = Q @ np.diag(eigenvalues) @ Q.conj().T
        x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        k = int(rng.integers(0, n))
        rho = eigenvalues[k] + 10 ** rng.uniform(-2.5, 0.3) * np.exp(2j * np.pi * rng.uniform())
        x = Q[:, k] + 10 ** rng.uniform(-2.5, 0.3) * x
        residuals.append(np.linalg.norm(A @ x - rho * x) / np.linalg.norm(x))
        distances.append(np.abs(eigenvalues - rho).min())
    fig, ax = plt.subplots(figsize=(8.6, 6.6))
    ax.scatter(residuals, distances, s=14, color=BLUE, alpha=0.55, marker="o", label=f"{trials} random normal matrices")
    line = np.array([1e-3, 30.0])
    ax.plot(line, line, color="black", lw=1.8, label="distance = residual")
    ax.fill_between(line, line, 100.0, color=RED, alpha=0.08)
    for K in witness_K:
        residual = 1 / np.sqrt(K * K + 1)
        ax.scatter([residual], [1.0], s=130, color=RED, marker="X", edgecolor="black", zorder=5,
                   label="non-normal witness A_K, rho = 1" if K == witness_K[0] else None)
        ax.annotate(f"K = {K}", (residual, 1.0), textcoords="offset points", xytext=(-8, 11), fontsize=9.5)
    ax.text(2e-3, 6.0, "forbidden for a normal matrix:\ndistance larger than residual", fontsize=10.5, color=RED)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-3, 30)
    ax.set_ylim(1e-3, 30)
    ax.set_xlabel("residual |Ax - rho x| / |x|")
    ax.set_ylabel("distance from rho to the nearest eigenvalue")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", fontsize=10)
    ax.set_title("Normal matrices: every point is on or under the line.\nThe witness A_K = [[0, K], [0, 0]] is above it")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _pseudospectra(plt, path, K=5.0, levels=(0.1, 0.3, 0.6), grid=241):
    """Where a residual at most epsilon is possible: the zero matrix (normal) beside A_K (not normal)."""
    import numpy as np
    xs = np.linspace(-3.0, 3.0, grid)
    X, Y = np.meshgrid(xs, xs)
    matrices = [("normal: the 2 by 2 zero matrix", np.zeros((2, 2))), (f"not normal: A_K = [[0, {K:g}], [0, 0]]", np.array([[0.0, K], [0.0, 0.0]]))]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.2))
    styles = ["-", "--", ":"]
    for ax, (title, A) in zip(axes, matrices):
        Z = np.empty_like(X)
        for i in range(grid):
            for j in range(grid):
                Z[i, j] = np.linalg.svd(A - (X[i, j] + 1j * Y[i, j]) * np.eye(2), compute_uv=False)[-1]
        colors = [BLUE, GREEN, PURPLE]
        ax.contour(X, Y, Z, levels=list(levels), colors=colors[:len(levels)], linestyles=styles[:len(levels)], linewidths=2.2)
        for level, color, style in zip(levels, colors, styles):
            ax.plot([], [], color=color, linestyle=style, lw=2.2, label=f"residual {level:g} is possible inside")
        ax.scatter([0], [0], s=150, color="black", marker="o", zorder=5, label="the only eigenvalue, 0")
        ax.scatter([1], [0], s=170, color=RED, marker="X", edgecolor="black", zorder=5, label="the claimed value rho = 1")
        smallest = np.linalg.svd(A - np.eye(2), compute_uv=False)[-1]
        ax.text(-2.85, -2.75, f"smallest possible residual at rho = 1: {smallest:.3f}", fontsize=10.5,
                bbox=dict(facecolor="white", edgecolor=GREY, alpha=0.9))
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("real part of rho")
        ax.set_title(title, fontsize=11)
        ax.legend(loc="upper left", fontsize=9)
    axes[0].set_ylabel("imaginary part of rho")
    fig.suptitle("Inside a curve, some unit vector gives a residual at most the value in the legend", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _rayleigh_slopes(plt, path, seed=7, n=6):
    """Eigenvalue error against residual on logarithmic axes: slope 2 for the Rayleigh value, slope 1 otherwise."""
    import numpy as np
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    A = M + M.conj().T
    values, vectors = np.linalg.eigh(A)
    v, other = vectors[:, 2], vectors[:, 4]
    angles = np.array([1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4])
    ray, shifted = [], []
    for t in angles:
        x = np.cos(t) * v + np.sin(t) * other
        rho = np.vdot(x, A @ x).real
        ray.append((np.linalg.norm(A @ x - rho * x), abs(rho - values[2])))
        shifted.append((np.linalg.norm(A @ x - (values[2] + t) * x), t))
    ray, shifted = np.array(ray), np.array(shifted)
    fig, ax = plt.subplots(figsize=(8.6, 6.0))
    ax.plot(ray[:, 0], ray[:, 1], color=BLUE, marker="o", lw=2.2, markersize=8, label="Rayleigh value rho = x*Ax")
    ax.plot(shifted[:, 0], shifted[:, 1], color=ORANGE, marker="s", lw=2.2, linestyle="--", markersize=8,
            label="a value that is off by the angle")
    line = np.array([1e-3, 1.0])
    ax.plot(line, line, color="black", lw=1.4, linestyle=":", label="error = residual (the proved bound)")
    ax.text(3e-2, 1.2e-5, "slope 2:\nresidual 10 times smaller,\nerror 100 times smaller", fontsize=10, color=BLUE)
    ax.text(2.2e-2, 1.4e-3, "slope 1", fontsize=10, color=ORANGE)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("residual |Ax - rho x|")
    ax.set_ylabel("eigenvalue error |rho - lambda|")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left", fontsize=10)
    ax.set_title("A Hermitian 6 by 6 matrix: both curves stay under the dotted line")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [
        _conjugate_length(plt, outdir / "075_conjugate_length.png"),
        _spectra_classes(plt, outdir / "075_spectra_classes.png"),
        _residual_vs_angle(plt, outdir / "075_residual_vs_angle.png"),
        _bound_scatter(plt, outdir / "075_bound_scatter.png"),
        _pseudospectra(plt, outdir / "075_pseudospectra.png"),
        _rayleigh_slopes(plt, outdir / "075_rayleigh_slopes.png"),
    ]
