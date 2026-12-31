"""f066.py -- figures for prereq lesson 066 (complex roots, factorization and eigenvalues).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a line style, a marker shape, a hatch pattern or a text label.
"""
from __future__ import annotations

import cmath
import math
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#777777"


def _arrow(ax, start, end, colour, style="-", width=2.2):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=colour, linewidth=width, linestyle=style,
                                shrinkA=0, shrinkB=0, mutation_scale=16))


def _label(ax, at, text, colour, size=11):
    ax.text(at[0], at[1], text, color=colour, fontsize=size, fontweight="bold", ha="center", va="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85))


def _plane(ax, lo, hi):
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.grid(True, color="#dddddd", linewidth=0.6)
    ax.set_xlabel("real part", fontsize=10)
    ax.set_ylabel("imaginary part", fontsize=10)


def _fmt(z, digits=2):
    z = complex(z)
    re, im = round(z.real, digits) + 0.0, round(z.imag, digits) + 0.0
    if im == 0:
        return f"{re:g}"
    if re == 0:
        return f"{im:g}i"
    return f"{re:g}{im:+g}i"


def _complex_plane(plt, path: Path, z=1 + 2j, w=3 + 1j) -> Path:
    """Left: addition as arrows placed tip to tail. Right: multiplication multiplies lengths and adds angles."""
    import numpy as np

    z, w = complex(z), complex(w)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.6))

    ax = axes[0]
    total = z + w
    _arrow(ax, (0, 0), (z.real, z.imag), RED)
    _arrow(ax, (0, 0), (w.real, w.imag), GREEN, style="--")
    _arrow(ax, (z.real, z.imag), (total.real, total.imag), GREEN, style="--", width=1.4)
    _arrow(ax, (w.real, w.imag), (total.real, total.imag), RED, width=1.4)
    _arrow(ax, (0, 0), (total.real, total.imag), "black", style="-.")
    _label(ax, (z.real - 0.45, z.imag + 0.25), f"z = {_fmt(z)}", RED)
    _label(ax, (w.real + 0.55, w.imag - 0.3), f"w = {_fmt(w)}", GREEN)
    _label(ax, (total.real + 0.1, total.imag + 0.4), f"z + w = {_fmt(total)}", "black")
    reach = max(abs(total.real), abs(total.imag), abs(z), abs(w)) + 1.2
    _plane(ax, -1.0, reach)
    ax.set_title("Addition: put the arrow of w at the tip of z (or z at the tip of w).\n"
                 "Real parts add, imaginary parts add.", fontsize=11)

    ax = axes[1]
    product = z * w
    for value, colour, style, name in [(z, RED, "-", "z"), (w, GREEN, "--", "w"), (product, "black", "-.", "z w")]:
        _arrow(ax, (0, 0), (value.real, value.imag), colour, style=style)
        r, phi = cmath.polar(value)
        ts = np.linspace(0, phi, 60)
        radius = {"z": 0.9, "w": 1.5, "z w": 2.2}[name]
        ax.plot(radius * np.cos(ts), radius * np.sin(ts), color=colour, linestyle=style, linewidth=1.4)
        offset = {"z": (4.6, 1.3), "w": (2.9, 0.45), "z w": (2.3, 0.2)}[name]
        _label(ax, (value.real + offset[0], value.imag + offset[1]),
               f"{name} = {_fmt(value)}\nlength {r:.3f}, angle {math.degrees(phi):.1f} deg", colour, size=10)
    reach = abs(product) + 1.6
    _plane(ax, -reach * 0.35, reach)
    rz, pz = cmath.polar(z)
    rw, pw = cmath.polar(w)
    ax.set_title("Multiplication: multiply the lengths, add the angles.\n"
                 f"Product length ≈ {rz * rw:.3f}; angle sum ≈ {math.degrees(pz + pw):.1f}° (round after computing)", fontsize=11)

    fig.suptitle("A complex number is a point (an arrow from 0) in the plane", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _roots_of_unity(plt, path: Path, n_values=(3, 6), target=-8 + 0j, k=3) -> Path:
    """Roots of unity for two values of n, and the k-th roots of one other number."""
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.8))
    ts = np.linspace(0, 2 * math.pi, 400)
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    for ax, n in zip(axes[:2], n_values):
        ax.plot(np.cos(ts), np.sin(ts), color=GREY, linewidth=1.2, linestyle=":")
        for j in range(n):
            root = cmath.rect(1.0, 2 * math.pi * j / n)
            ax.plot([0, root.real], [0, root.imag], color=BLUE, linewidth=1.0)
            ax.plot([root.real], [root.imag], marker=markers[j % 8], markersize=11, color=RED, markeredgecolor="black",
                    linestyle="none")
            ax.text(root.real * 1.28, root.imag * 1.22, f"k={j}\n{360 * j / n:g} deg", ha="center", va="center", fontsize=9)
        _plane(ax, -1.7, 1.7)
        ax.set_title(f"The {n} solutions of z^{n} = 1:\nangles are multiples of 360/{n} = {360 / n:g} degrees", fontsize=11)
    ax = axes[2]
    radius, phi = cmath.polar(complex(target))
    r = radius ** (1 / k)
    ax.plot(r * np.cos(ts), r * np.sin(ts), color=GREY, linewidth=1.2, linestyle=":")
    for j in range(k):
        root = cmath.rect(r, (phi + 2 * math.pi * j) / k)
        ax.plot([0, root.real], [0, root.imag], color=BLUE, linewidth=1.0)
        ax.plot([root.real], [root.imag], marker=markers[j % 8], markersize=11, color=RED, markeredgecolor="black",
                linestyle="none")
        lift = 0.6 if root.imag > 1e-9 else (-0.6 if root.imag < -1e-9 else 0.5)
        ax.text(root.real + (0.5 if abs(root.imag) > 1e-9 else 0.0), root.imag + lift, _fmt(root, 3),
                ha="center", va="center", fontsize=10)
    ax.plot([complex(target).real], [complex(target).imag], marker="x", markersize=9, color="black")
    _plane(ax, -(r + 1.2) * 1.0, (r + 1.2) * 1.0)
    ax.set_xlim(min(complex(target).real - 1, -(r + 1.2)), r + 1.2)
    ax.set_ylim(-(abs(complex(target).real) + 1 + r + 1.2) / 2, (abs(complex(target).real) + 1 + r + 1.2) / 2)
    ax.text(complex(target).real, complex(target).imag - 0.95, f"{_fmt(target)}", ha="center", fontsize=10)
    ax.set_title(f"The {k} solutions of z^{k} = {_fmt(target)}: radius {r:g},\n"
                 f"first angle {math.degrees(phi) / k:g} degrees, then steps of {360 / k:g} degrees", fontsize=11)
    fig.suptitle("n-th roots sit at equal angles on one circle (the dotted circle)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _modulus_landscape(plt, path: Path, coefficients=(2, 0, -7, 4), half_width=3.0) -> Path:
    """Left: |p(z)| over the plane with its roots. Right: the smallest |p| on each circle against the lower bound."""
    import numpy as np

    coefficients = [complex(c) for c in coefficients]
    axis = np.linspace(-half_width, half_width, 401)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    z = x + 1j * y
    size = np.abs(np.polyval(coefficients, z))
    roots = np.roots(coefficients)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 6.2))

    ax = axes[0]
    levels = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]
    from matplotlib.colors import LogNorm
    filled = ax.pcolormesh(x, y, np.maximum(size, 0.05), cmap="cividis", shading="auto",
                           norm=LogNorm(vmin=0.05, vmax=max(64.0, float(size.max()))))
    lines = ax.contour(x, y, size, levels=levels, colors="white", linewidths=0.7)
    ax.clabel(lines, fmt="%g", fontsize=8)
    ax.plot(roots.real, roots.imag, marker="X", markersize=12, color=RED, markeredgecolor="white", linestyle="none",
            label="roots: |p(z)| = 0")
    ax.plot([0], [0], marker="o", markersize=7, color="white", markeredgecolor="black", linestyle="none",
            label=f"z = 0, |p(0)| = {abs(coefficients[-1]):g}")
    ax.set_aspect("equal")
    ax.set_xlabel("real part of z", fontsize=10)
    ax.set_ylabel("imaginary part of z", fontsize=10)
    ax.legend(loc="upper right", fontsize=9)
    fig.colorbar(filled, ax=ax, label="|p(z)| (labelled contour lines; dark = small)", shrink=0.85)
    ax.set_title("The size |p(z)| over the plane: every valley bottom is at height 0", fontsize=11)

    ax = axes[1]
    lead = abs(coefficients[0])
    S = sum(abs(c) for c in coefficients[1:])
    radii = np.geomspace(1.0, 64.0, 60)
    angles = np.linspace(0, 2 * math.pi, 720, endpoint=False)
    smallest = [float(np.abs(np.polyval(coefficients, r * np.exp(1j * angles))).min()) for r in radii]
    bound = radii ** len(coefficients[1:]) * (lead - S / radii)
    ax.loglog(radii, smallest, color=BLUE, linewidth=2.2, label="smallest |p(z)| on the circle |z| = r")
    positive = bound > 0
    ax.loglog(radii[positive], bound[positive], color=RED, linewidth=2.0, linestyle="--",
              label="lower bound r^n (|a_n| - S/r)")
    ax.loglog(radii, lead / 2 * radii ** len(coefficients[1:]), color=GREEN, linewidth=1.6, linestyle="-.",
              label="(|a_n|/2) r^n")
    threshold = max(1.0, 2 * S / lead)
    ax.axvline(threshold, color=GREY, linestyle=":", linewidth=1.5)
    ax.text(threshold * 1.08, min(smallest) * 1.2, f"r = max(1, 2S/|a_n|) = {threshold:g}", fontsize=9, va="bottom")
    ax.axhline(abs(coefficients[-1]), color="black", linewidth=1.0)
    ax.text(1.05, abs(coefficients[-1]) * 1.15, f"|p(0)| = {abs(coefficients[-1]):g}", fontsize=9)
    ax.set_xlabel("radius r = |z| (logarithmic scale)", fontsize=10)
    ax.set_ylabel("size of p (logarithmic scale)", fontsize=10)
    ax.grid(True, which="both", color="#dddddd", linewidth=0.5)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("Far from 0 the leading term wins: |p| stays above the bound,\nand the bound grows without limit",
                 fontsize=11)
    fig.suptitle("p(z) = 2z^3 - 7z + 4" if list(coefficients) == [2, 0, -7, 4] else "the polynomial with your coefficients",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _descent_direction(plt, path: Path) -> Path:
    """|q(r u)| for q(w) = 1 + 2i w^2 + 3 w^3 along the chosen direction and along three others."""
    import numpy as np

    def q(w):
        return 1 + 2j * w ** 2 + 3 * w ** 3

    rs = np.linspace(0, 0.45, 200)
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    directions = [(cmath.rect(1, math.pi / 4), "u = cis(45 deg): 2i u^2 = -2  (the chosen direction)", BLUE, "-", 2.6),
                  (1 + 0j, "direction 1 (0 deg): 2i u^2 = 2i", GREEN, "--", 1.8),
                  (1j, "direction i (90 deg): 2i u^2 = -2i", PURPLE, "-.", 1.8),
                  (cmath.rect(1, 3 * math.pi / 4), "direction cis(135 deg): 2i u^2 = +2", ORANGE, ":", 2.2)]
    for u, name, colour, style, width in directions:
        ax.plot(rs, [abs(q(r * u)) for r in rs], color=colour, linestyle=style, linewidth=width, label=name)
    ax.plot(rs, 1 - rs ** 2, color=RED, linewidth=1.3, label="proof's upper bound 1 - (c/2) r^2 (valid for r <= 1/3)")
    ax.axhline(1, color="black", linewidth=0.9)
    ax.plot([0.25], [abs(q(0.25 * directions[0][0]))], marker="o", markersize=9, color=BLUE, markeredgecolor="black")
    ax.annotate("r = 1/4: |q| ≈ 0.8425,\nbelow the bound 59/64 ≈ 0.9219", xy=(0.25, abs(q(0.25 * directions[0][0]))),
                xytext=(0.03, 0.62), fontsize=10, arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_xlabel("step length r (distance moved from w = 0)", fontsize=10)
    ax.set_ylabel("|q(r u)|", fontsize=10)
    ax.set_title("From a nonzero value there is always a direction that lowers |q|:\n"
                 "q(w) = 1 + 2i w^2 + 3w^3 starts at |q(0)| = 1", fontsize=11)
    ax.grid(True, color="#dddddd")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _rotation_eigen(plt, path: Path, degrees=60.0) -> Path:
    """Left: a symmetric matrix keeps two real directions. Right: a rotation keeps none."""
    import numpy as np

    theta = math.radians(degrees)
    S = np.array([[2.5, 0.5], [0.5, 2.5]])
    R = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.6))
    for ax, M, name in [(axes[0], S, "S = [[2.5, 0.5], [0.5, 2.5]]: real eigenvalues 3 and 2"),
                        (axes[1], R, f"R = rotation by {degrees:g} degrees: eigenvalues cos +/- i sin, not real")]:
        for a in (np.arange(0, 360, 45) if M is S else np.arange(0, 360, 30)):
            x = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
            y = M @ x
            cross = x[0] * y[1] - x[1] * y[0]
            kept = abs(cross) < 1e-9
            _arrow(ax, (0, 0), tuple(x), GREY, width=1.2)
            _arrow(ax, tuple(x), tuple(y), RED if kept else BLUE, style="-" if kept else "--", width=2.4 if kept else 1.3)
        ts = np.linspace(0, 2 * math.pi, 300)
        ax.plot(np.cos(ts), np.sin(ts), color=GREY, linewidth=0.8, linestyle=":")
        reach = 3.4 if M is S else 1.9
        _plane(ax, -reach, reach)
        ax.set_xlabel("first coordinate", fontsize=10)
        ax.set_ylabel("second coordinate", fontsize=10)
        ax.set_title(name, fontsize=11)
    axes[0].text(0, -3.05, "solid thick arrows: x and S x on one line (eigenvectors)\ndashed arrows: S x has left the line of x",
                 ha="center", fontsize=9)
    axes[1].text(0, -1.72, "every arrow x (grey) is turned by the same angle:\nno real direction stays on its own line",
                 ha="center", fontsize=9)
    fig.suptitle("Grey arrow: a unit vector x.  Arrow from its tip: where the matrix moves it (from x to M x)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _recurrence_oscillation(plt, path: Path, eta_lam=0.5, beta=0.9, steps=60, real_case=(0.05, 0.5)) -> Path:
    """Left: the path of the state (theta, v) under the momentum recurrence. Right: theta_k against k."""
    import numpy as np

    def run(el, b):
        M = np.array([[1 - el, -el * b], [1.0, b]])
        state = np.array([1.0, 0.0])
        out = [state.copy()]
        for _ in range(steps):
            state = M @ state
            out.append(state.copy())
        return M, np.array(out)

    M, states = run(eta_lam, beta)
    values = np.linalg.eigvals(M)
    rho = float(abs(values[0]))
    phi = float(abs(np.angle(values[0])))
    M2, states2 = run(*real_case)
    values2 = np.sort(np.linalg.eigvals(M2).real)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 6.0))

    ax = axes[0]
    ax.plot(states[:, 0], states[:, 1], color=BLUE, linewidth=1.3, marker="o", markersize=4)
    for k in (0, 1, 2, 3, 4, 8):
        ax.text(states[k, 0] + 0.03, states[k, 1] + 0.04, f"k={k}", fontsize=9)
    ax.plot([0], [0], marker="X", markersize=11, color=RED, linestyle="none", label="the fixed point (0, 0)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.grid(True, color="#dddddd")
    ax.set_xlabel("theta_k (the parameter)", fontsize=10)
    ax.set_ylabel("v_k (the velocity)", fontsize=10)
    ax.legend(loc="lower left", fontsize=9)
    ax.set_title(f"State path for eta*lambda = {eta_lam:g}, beta = {beta:g}: a spiral.\n"
                 f"Eigenvalues {values[0].real:.3f} +/- {abs(values[0].imag):.3f} i: modulus {rho:.4f}, angle {math.degrees(phi):.2f} deg",
                 fontsize=11)

    ax = axes[1]
    ks = np.arange(steps + 1)
    amplitude = math.sqrt(1 + ((M[0, 0] - rho * math.cos(phi)) / (rho * math.sin(phi))) ** 2) if phi > 1e-9 else 1.0
    ax.plot(ks, states[:, 0], color=BLUE, marker="o", markersize=4, linewidth=1.3,
            label=f"complex eigenvalues (eta*lambda = {eta_lam:g}, beta = {beta:g}): oscillates")
    ax.plot(ks, amplitude * rho ** ks, color=RED, linestyle="--", linewidth=1.6, label=f"envelope +/- C rho^k, rho = {rho:.4f}")
    ax.plot(ks, -amplitude * rho ** ks, color=RED, linestyle="--", linewidth=1.6)
    ax.plot(ks, states2[:, 0], color=GREEN, marker="s", markersize=4, linewidth=1.3, linestyle="-.",
            label=f"real eigenvalues {values2[0]:.3f}, {values2[1]:.3f} (eta*lambda = {real_case[0]:g}, beta = {real_case[1]:g}): no sign change")
    ax.axhline(0, color="black", linewidth=0.8)
    if phi > 1e-9:
        period = 2 * math.pi / phi
        ax.annotate("", xy=(period, -0.97), xytext=(0, -0.97), arrowprops=dict(arrowstyle="<->", color="black"))
        ax.text(period + 1.5, -0.97, f"phase cycle: 360°/phi ≈ {period:.2f} steps", ha="left", va="center",
                fontsize=9)
    ax.set_ylim(-1.05, 1.25)
    ax.grid(True, color="#dddddd")
    ax.set_xlabel("step k", fontsize=10)
    ax.set_ylabel("theta_k", fontsize=10)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("The same recurrence, read as a sequence:\nthe angle of the eigenvalue sets the rhythm, its modulus sets the decay",
                 fontsize=11)
    fig.suptitle("A complex pair gives rotation in suitable coordinates: the real iterates oscillate", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _dft_basis(plt, path: Path) -> Path:
    """The four exact cyclic-shift eigenvectors, drawn as discrete samples."""
    import numpy as np

    vectors = np.array([[1, 1, 1, 1], [1, 1j, -1, -1j],
                        [1, -1, 1, -1], [1, -1j, -1, 1j]])
    eigenvalues = ["1", "-i", "-1", "i"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for k, ax in enumerate(axes.flat):
        ax.plot(range(4), vectors[k].real, "o-", color=BLUE,
                linewidth=1.8, markersize=8, label="real part")
        ax.plot(range(4), vectors[k].imag, "s--", color="#D55E00",
                linewidth=1.8, markersize=6, label="imaginary part")
        ax.axhline(0, color="black", linewidth=0.7)
        ax.set(xticks=range(4), yticks=[-1, 0, 1], ylim=(-1.3, 1.8),
               xlabel="sample slot n", ylabel="entry value",
               title=f"v_{k}: right shift multiplies it by {eigenvalues[k]}")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", fontsize=9)
    fig.suptitle("The DFT basis: four patterns that a cyclic shift only scales", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _dft_leakage(plt, path: Path, cycles=3.5, N=16) -> Path:
    """Compare three whole cycles with an editable number of cycles per record."""
    import numpy as np

    n = np.arange(N)
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for col, count in enumerate((3.0, cycles)):
        values = np.cos(2 * np.pi * count * n / N)
        following = float(np.cos(2 * np.pi * count))
        ax = axes[0, col]
        ax.plot(n, values, "o-", color=BLUE, linewidth=1.4,
                markersize=5, label="observed samples")
        ax.plot([N - 1, N], [values[-1], following], "--", color="#666666",
                linewidth=1.7, label="cosine's next step")
        ax.plot([N], [following], "s", color="#666666", markersize=8)
        ax.plot([N - 1, N], [values[-1], values[0]], ":", color="#D55E00",
                linewidth=2)
        ax.plot([N], [values[0]], "x", color="#D55E00", markersize=10,
                markeredgewidth=2, label="record repeats at n = N")
        ax.set(xlim=(-0.5, N + 0.5), ylim=(-1.3, 1.95),
               xticks=np.arange(0, N + 1, max(1, N // 8)),
               xlabel="sample index n", ylabel="sample value",
               title=f"{count:g} cycles across {N} sample intervals")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, alpha=0.25)

        spectrum = np.fft.fft(values, norm="backward")
        ax = axes[1, col]
        ax.bar(n, np.abs(spectrum), color=BLUE, edgecolor="black", linewidth=0.5)
        ax.set(xticks=n, xlabel="bin k (unshifted NumPy order)",
               ylabel="coefficient magnitude |X_k|", ylim=(0, N * 0.58))
        ax.set_title("Integer DFT bins describe the repeating record")
        ax.grid(True, axis="y", alpha=0.25)
    fig.suptitle("Spectral leakage: a noninteger cycle count spreads across DFT bins", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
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
        _complex_plane(plt, outdir / "066_complex_plane.png"),
        _roots_of_unity(plt, outdir / "066_roots_of_unity.png"),
        _modulus_landscape(plt, outdir / "066_modulus_landscape.png"),
        _descent_direction(plt, outdir / "066_descent_direction.png"),
        _rotation_eigen(plt, outdir / "066_rotation_eigen.png"),
        _recurrence_oscillation(plt, outdir / "066_recurrence_oscillation.png"),
        _dft_basis(plt, outdir / "066_dft_basis.png"),
        _dft_leakage(plt, outdir / "066_dft_leakage.png"),
    ]


if __name__ == "__main__":
    for made in make(Path(__file__).resolve().parents[3] / "prereq" / "figures"):
        print(made)
