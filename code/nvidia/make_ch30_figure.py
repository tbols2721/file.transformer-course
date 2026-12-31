"""
make_ch30_figure.py -- draw the "driver outside, CUDA inside" layer diagram for
Chapter 30 into tutorial/figures/30_container_layers.png.

    python code/nvidia/make_ch30_figure.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[2] / "tutorial" / "figures" / "30_container_layers.png"


def box(ax, x, y, w, h, text, fc, fs=9.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.02",
                                fc=fc, ec="#333333", lw=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.3)


def main():
    fig, ax = plt.subplots(figsize=(10, 6.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    # host column
    ax.text(2.4, 5.95, "HOST: the DGX Spark (measured 2026-10-06)", ha="center", fontsize=10.5, fontweight="bold")
    box(ax, 0.3, 4.75, 4.2, 0.9, "NVIDIA GB10 GPU  (compute capability 12.1)", "#d9d9d9", bold=True)
    box(ax, 0.3, 3.65, 4.2, 0.9, "Linux kernel 7.0.0-1019-nvidia + nvidia.ko\ndriver 595.91.07  (reports CUDA 13.2)", "#f4cccc")
    box(ax, 0.3, 2.55, 4.2, 0.9, "Docker Engine 29.6.2 (runc 1.3.6, containerd 2.2.5)\nNVIDIA Container Toolkit 1.20.1  ->  CDI spec\n/var/run/cdi/nvidia.yaml", "#fff2cc", fs=8.8)
    box(ax, 0.3, 1.45, 4.2, 0.9, "your files (bind-mounted in):\n~/file.transformer, ~/.cache/huggingface", "#d9ead3", fs=9)

    # container column
    ax.text(7.5, 5.95, "CONTAINER: nvcr.io/nvidia/pytorch:26.09-py3", ha="center", fontsize=10.5, fontweight="bold")
    box(ax, 5.4, 4.75, 4.2, 0.9, "your code: python code/train_gpu.py ...\n/workspace  (= the bind mount)", "#d9ead3")
    box(ax, 5.4, 3.65, 4.2, 0.9, "PyTorch 2.14.0a0+b2c75dd, Transformer Engine 2.19,\nJupyterLab 4.6.3, DALI, Torch-TensorRT ...", "#cfe2f3")
    box(ax, 5.4, 2.55, 4.2, 0.9, "CUDA toolkit 13.4.1, cuDNN 9.26.0, NCCL 2.31.2,\ncuBLAS 13.8  (image built against driver 615.71.09)", "#cfe2f3")
    box(ax, 5.4, 1.45, 4.2, 0.9, "Ubuntu 24.04 user space, Python 3.12\n(68 layers, 11.43 GiB compressed, arm64)", "#eeeeee")

    # the split line and the rule
    ax.plot([5.0, 5.0], [1.2, 5.8], ls="--", color="#555555", lw=1.2)
    ax.annotate("", xy=(5.4, 3.0), xytext=(4.5, 3.7),
                arrowprops=dict(arrowstyle="->", lw=1.4, color="#990000"))
    ax.text(4.93, 4.2, "libcuda.so +\n/dev/nvidia*\ninjected by\nthe toolkit", ha="center", va="center",
            fontsize=7.2, color="#990000", bbox=dict(boxstyle="round,pad=0.04", fc="white", ec="none"))

    ax.text(5.0, 0.72,
            "Rule (CUDA Compatibility Guide): the kernel driver stays OUTSIDE and must be >= the CUDA major's minimum\n"
            "(CUDA 13.x: >= 580).  595.91 >= 580, so the 13.4 container runs.  Measured: its entrypoint printed\n"
            "\"CUDA Forward Compatibility mode ENABLED ... driver version 615.71.09 with kernel driver version 595.91.07\":\n"
            "the container uses its own bundled libcuda (615) on top of the host's kernel module (595).",
            ha="center", va="center", fontsize=8.8,
            bbox=dict(boxstyle="round,pad=0.4", fc="#ffffff", ec="#990000"))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
