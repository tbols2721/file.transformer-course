"""f018.py -- figures for prereq lesson 018 (complex numbers and rotations), step-by-step layer.

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are the Okabe-Ito colour-blind-safe set, and every
series also differs by line style or marker, so no information is carried by colour alone.
"""
from __future__ import annotations

import cmath
import math
from pathlib import Path

BLUE, ORANGE, RED, GREEN, GREY = "#0072B2", "#E69F00", "#D55E00", "#009E73", "#555555"


def _plane(ax, lim, real="real part (Re)", imag="imaginary part (Im)"):
    ax.axhline(0.0, color=GREY, lw=0.8)
    ax.axvline(0.0, color=GREY, lw=0.8)
    if isinstance(lim, tuple):
        ax.set_xlim(lim[0], lim[1])
        ax.set_ylim(lim[2], lim[3])
    else:
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel(real)
    ax.set_ylabel(imag)
    ax.grid(alpha=0.25)


def _arrow(ax, z0, z1, color, ls="-", lw=2.5):
    ax.annotate("", xy=(z1.real, z1.imag), xytext=(z0.real, z0.imag),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, mutation_scale=18,
                                shrinkA=0, shrinkB=0))


def _arc(ax, np, a0, a1, radius, color, lw=2.0, ls="-"):
    t = np.linspace(a0, a1, 60)
    ax.plot(radius * np.cos(t), radius * np.sin(t), color=color, lw=lw, ls=ls)


def complex_plane(plt, np, path):
    fig, ax = plt.subplots(figsize=(8.2, 8.2))
    _plane(ax, (-2.5, 7.5, -5.5, 5.5))
    z = 3 + 4j
    _arrow(ax, 0j, z, BLUE)
    _arrow(ax, 0j, z.conjugate(), RED, ls="--")
    ax.plot([0, 3], [0, 0], color=GREEN, lw=5, solid_capstyle="butt")
    ax.plot([3, 3], [0, 4], color=ORANGE, lw=5, ls=(0, (3, 1)))
    ax.plot([3, 3], [0, -4], color=GREY, lw=1.2, ls=":")
    ax.plot([3], [4], marker="o", color=BLUE, ms=9)
    ax.plot([3], [-4], marker="s", color=RED, ms=9)
    ax.text(3.15, 4.1, "z = 3 + 4i\nthe point (3, 4)", fontsize=12, color=BLUE)
    ax.text(3.15, -4.6, "conj(z) = 3 − 4i\nthe mirror image", fontsize=12, color=RED)
    ax.text(1.7, 0.22, "real part a = 3", fontsize=11, color="black", ha="center")
    ax.text(3.15, 1.9, "imaginary part b = 4\n(a real number)", fontsize=11)
    ax.text(0.55, 2.35, "modulus |z| = √(3² + 4²) = 5", fontsize=11, rotation=53, ha="center", va="center")
    ax.set_title("A complex number is a point of the plane;\nits conjugate is the reflection across the real axis", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def add_multiply(plt, np, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.6, 6.2))
    _plane(a, (-1.0, 7.5, -2.5, 4.5))
    z, w = 2 + 3j, 4 - 1j
    _arrow(a, 0j, z, BLUE)
    _arrow(a, z, z + w, RED, ls="--")
    _arrow(a, 0j, w, RED, ls="--", lw=1.2)
    _arrow(a, 0j, z + w, GREEN, lw=3.5)
    a.text(0.9, 3.25, "z = 2 + 3i", color=BLUE, fontsize=12)
    a.text(3.9, 2.95, "w moved to the tip of z", color=RED, fontsize=11)
    a.text(2.6, -1.25, "w = 4 − i", color=RED, fontsize=12)
    a.text(3.6, 0.55, "z + w = 6 + 2i", color=GREEN, fontsize=12)
    a.set_title("Addition: place one arrow at the tip of the other\n(real parts add, imaginary parts add)", fontsize=12)

    _plane(b, 3.2)
    z = 2 + 1j
    names = ["z = 2 + i", "i·z = −1 + 2i", "i²·z = −2 − i", "i³·z = 1 − 2i"]
    colors = [BLUE, GREEN, RED, ORANGE]
    styles = ["-", "--", "-.", ":"]
    offsets = [(0.1, 0.15), (-1.55, 0.2), (-1.15, -0.55), (0.1, -0.45)]
    t = np.linspace(0, 2 * np.pi, 300)
    b.plot(abs(z) * np.cos(t), abs(z) * np.sin(t), color=GREY, lw=0.8, ls=":")
    for n in range(4):
        p = (1j ** n) * z
        _arrow(b, 0j, p, colors[n], ls=styles[n])
        b.text(p.real + offsets[n][0], p.imag + offsets[n][1], names[n], color="black", fontsize=11)
    _arc(b, np, cmath.phase(z), cmath.phase(z) + math.pi / 2, 0.75, "black", lw=1.5)
    b.text(0.25, 0.85, "quarter\nturn", fontsize=10)
    b.set_title("Multiplying by i: a quarter turn each time,\nlength unchanged; four turns return to z", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def polar_branch(plt, np, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.0, 5.8), gridspec_kw=dict(width_ratios=[1, 1.25]))
    _plane(a, 2.2)
    z1, z2 = 1 + 1j, -1 - 1j
    _arrow(a, 0j, z1, BLUE)
    _arrow(a, 0j, z2, RED, ls="--")
    _arc(a, np, 0, math.pi / 4, 0.55, BLUE)
    _arc(a, np, 0, -3 * math.pi / 4, 0.8, RED, ls="--")
    _arc(a, np, 0, 5 * math.pi / 4, 1.05, GREY, lw=1.2, ls=":")
    a.text(1.05, 1.1, "1 + i\nr = √2, θ = π/4", fontsize=11, color=BLUE)
    a.text(-2.1, -1.75, "−1 − i\nr = √2", fontsize=11, color=RED)
    a.text(0.35, -0.95, "θ = −3π/4\n(principal)", fontsize=10, color=RED)
    a.text(-1.9, 0.75, "θ = 5π/4\n(same point)", fontsize=10, color=GREY)
    a.plot([-2.2, 0], [0, 0], color="black", lw=4, alpha=0.35)
    a.text(-2.1, 0.12, "branch cut", fontsize=9)
    a.set_title("Polar form: a distance r and an angle θ;\nθ is not unique", fontsize=12)

    t = np.linspace(0.0, 2 * np.pi, 721)
    principal = np.arctan2(np.sin(t), np.cos(t))
    lo = t <= np.pi
    b.plot(t[lo], principal[lo], color=BLUE, lw=3, label="principal argument in (−π, π]")
    b.plot(t[~lo], principal[~lo], color=BLUE, lw=3)
    b.plot(t, t, color=GREY, lw=1.5, ls="--", label="the turn itself (no jump)")
    b.plot([np.pi], [np.pi], marker="o", color=BLUE, ms=9)
    b.plot([np.pi], [-np.pi], marker="o", mfc="white", mec=BLUE, mew=2, ms=9)
    b.annotate("jump of 2π when the point\ncrosses the negative real axis", xy=(np.pi, -1.0), xytext=(3.6, 0.6),
               arrowprops=dict(arrowstyle="->", color="black"), fontsize=10)
    ticks = [0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi]
    b.set_xticks(ticks)
    b.set_xticklabels(["0", "π/2", "π", "3π/2", "2π"])
    b.set_yticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi])
    b.set_yticklabels(["−π", "−π/2", "0", "π/2", "π", "3π/2", "2π"])
    b.set_xlabel("how far the point has turned around the unit circle (radians)")
    b.set_ylabel("angle reported (radians)")
    b.set_title("The principal argument follows the turn up to π, then jumps", fontsize=12)
    b.grid(alpha=0.3)
    b.legend(loc="upper left", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def product_angles(plt, np, path):
    fig, ax = plt.subplots(figsize=(7.8, 7.8))
    _plane(ax, (-1.5, 6.5, -1.0, 7.0))
    z = cmath.rect(2, math.pi / 6)
    w = cmath.rect(3, math.pi / 3)
    p = z * w
    _arrow(ax, 0j, z, BLUE)
    _arrow(ax, 0j, w, GREEN, ls="--")
    _arrow(ax, 0j, p, RED, ls="-.", lw=3.5)
    _arc(ax, np, 0, math.pi / 6, 1.2, BLUE)
    _arc(ax, np, 0, math.pi / 3, 1.9, GREEN, ls="--")
    _arc(ax, np, 0, math.pi / 2, 2.6, RED, ls="-.")
    ax.text(2.75, 0.55, "z: length 2, angle 30°", color=BLUE, fontsize=12)
    ax.text(w.real + 0.15, w.imag + 0.05, "w: length 3, angle 60°", color=GREEN, fontsize=12)
    ax.text(0.15, 6.3, "z·w = 6i: length 2 × 3 = 6,\nangle 30° + 60° = 90°", color=RED, fontsize=12)
    ax.text(1.33, 0.28, "30°", color=BLUE, fontsize=10)
    ax.text(1.62, 1.42, "60°", color=GREEN, fontsize=10)
    ax.text(0.55, 2.75, "90°", color=RED, fontsize=10)
    ax.set_title("Multiplication: the lengths multiply and the angles add", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def roots(plt, np, path):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.6))
    cases = [(3, 1.0, 0.0, "z³ = 1"), (4, 1.0, 0.0, "z⁴ = 1"), (3, 8.0, math.pi / 2, "z³ = 8i")]
    t = np.linspace(0, 2 * np.pi, 300)
    for ax, (n, R, phi, name) in zip(axes, cases):
        radius = R ** (1 / n)
        lim = 2.1 * radius
        _plane(ax, lim)
        ax.plot(radius * np.cos(t), radius * np.sin(t), color=GREY, lw=1.0, ls=":")
        pts = [cmath.rect(radius, (phi + 2 * k * math.pi) / n) for k in range(n)]
        for k, z in enumerate(pts):
            ax.plot([0, z.real], [0, z.imag], color=BLUE, lw=1.5)
            ax.plot([z.real], [z.imag], marker="o", color=RED, ms=10)
            re, im = round(z.real, 3) + 0.0, round(z.imag, 3) + 0.0
            lift = 0.24 * radius if abs(z.imag) < 0.3 * radius else 0.0
            ax.text(z.real * 1.5, z.imag * 1.42 + lift, f"k = {k}\n{re:+.3f}{im:+.3f}i", ha="center", va="center", fontsize=9.5)
        closed = pts + [pts[0]]
        ax.plot([z.real for z in closed], [z.imag for z in closed], color=GREEN, lw=1.2, ls="--")
        step = 360 / n
        ax.set_title(f"{name}: {n} roots on the circle of radius {radius:g},\n{step:g}° apart", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def rope(plt, np, path):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.6))
    q, k, theta = complex(1.4, 0.5), complex(0.6, 1.1), 0.3
    cases = [(0, 0, "No rotation"), (1, 3, "Positions m = 1, n = 3"), (5, 7, "Positions m = 5, n = 7")]
    for ax, (m, n, name) in zip(axes, cases):
        _plane(ax, 2.0, real="first number of the pair", imag="second number of the pair")
        qq, kk = q * cmath.rect(1, m * theta), k * cmath.rect(1, n * theta)
        _arrow(ax, 0j, qq, BLUE)
        _arrow(ax, 0j, kk, RED, ls="--")
        a0, a1 = cmath.phase(qq), cmath.phase(qq) + (cmath.phase(kk * qq.conjugate()))
        _arc(ax, np, a0, a1, 0.6, "black", lw=1.5)
        gap = math.degrees(cmath.phase(kk * qq.conjugate()))
        score = (qq * kk.conjugate()).real
        ax.text(qq.real * 1.12, qq.imag * 1.12 + 0.14, "q" if m == 0 else "q turned", color=BLUE, fontsize=11, ha="center")
        ax.text(kk.real * 1.14, kk.imag * 1.14 + 0.14, "k" if n == 0 else "k turned", color=RED, fontsize=11, ha="center")
        ax.text(-1.9, -1.75, f"angle from q to k: {gap:.1f}°\nscore Re(q·conj(k)) = {score:.4f}", fontsize=10,
                bbox=dict(boxstyle="round", fc="white", ec=GREY))
        ax.set_title(name + (f"\n(q turned by {m}×0.3, k by {n}×0.3 radians)" if m or n else "\n(the pair as stored)"), fontsize=11)
    fig.suptitle("Rotary position embedding on one pair: equal offsets n − m give equal angles between q and k, and equal scores",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def euler_bridge(plt, np, path):
    """Two finite-product experiments; their targets are references, not a limit proof."""
    from fractions import Fraction as F

    ns = [1, 2, 4, 16, 64, 256, 1024]
    complex_values, real_values = [], []
    for n in ns:
        a, b = F(1), F(0)
        step = F(1, n)
        for _ in range(n):
            a, b = a - b * step, a * step + b
        complex_values.append(complex(float(a), float(b)))
        real_values.append(float((F(1) + step) ** n))
    target = complex(math.cos(1), math.sin(1))
    fig, (plane, real, errors) = plt.subplots(1, 3, figsize=(16, 5.6))
    _plane(plane, (0.0, 1.14, 0.0, 1.17))
    angles = np.linspace(0, np.pi / 2, 200)
    plane.plot(np.cos(angles), np.sin(angles), color=GREY, ls=":", label="unit circle")
    plane.plot([z.real for z in complex_values], [z.imag for z in complex_values],
               "o--", color=BLUE, label="finite products")
    for index, offset in [(0, (0, 12)), (1, (-30, 25)), (2, (20, -4)), (3, (40, -46))]:
        z = complex_values[index]
        plane.annotate(f"n = {ns[index]}", (z.real, z.imag), xytext=offset,
                       textcoords="offset points", fontsize=10,
                       arrowprops=dict(arrowstyle="-", color=GREY))
    plane.plot([target.real], [target.imag], "*", color="black", ms=13, label="target: cis(1)")
    plane.annotate("cis(1): one radian", (target.real, target.imag), xytext=(8, -82),
                   textcoords="offset points", fontsize=10,
                   arrowprops=dict(arrowstyle="->", color="black"))
    plane.set_title("Imaginary increment: approach a rotation\n(1 + i/n)ⁿ, θ = 1 radian")
    plane.legend(loc="lower left", fontsize=9)

    real.semilogx(ns, real_values, "s--", color=ORANGE, label="(1 + 1/n)ⁿ")
    real.axhline(math.e, color="black", ls=":", label="target: e")
    real.set_xlabel("number of factors n (log scale)")
    real.set_ylabel("real product")
    real.set_title("Real increment: approach e\nx = 1")
    real.grid(alpha=0.25)
    real.legend(loc="lower right")

    errors.loglog(ns, [abs(z - target) for z in complex_values], "o-", color=BLUE,
                  label="complex distance to cis(1)")
    errors.loglog(ns, [abs(v - math.e) for v in real_values], "s--", color=ORANGE,
                  label="real distance to e")
    errors.set_xlabel("number of factors n (log scale)")
    errors.set_ylabel("distance to target (log scale)")
    errors.set_title("Measured errors fall\nFinite evidence, not a limit proof")
    errors.grid(alpha=0.25)
    errors.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("018_complex_plane.png", complex_plane),
        ("018_add_multiply.png", add_multiply),
        ("018_polar_branch.png", polar_branch),
        ("018_product_angles.png", product_angles),
        ("018_euler_bridge.png", euler_bridge),
        ("018_roots.png", roots),
        ("018_rope.png", rope),
    ]
    paths = []
    for name, fn in jobs:
        path = outdir / name
        fn(plt, np, path)
        paths.append(path)
    return paths


if __name__ == "__main__":
    import sys
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3] / "prereq" / "figures"
    for p in make(target):
        print(p.name)
