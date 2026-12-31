"""
make_figures_ch32.py -- the two figures of Chapter 32 from the measurements in runs/ch32 (copied back from the Spark).

    python code/nvidia/make_figures_ch32.py --runs code/nvidia/runs_ch32 --out tutorial/figures

Figure 1 (ch32_batch_sweep.png): ms/step and tok/s vs batch for the 1.1M and 10M configs (sweep_*.txt).
Figure 2 (ch32_memory_timeline.png): allocated bytes over time during 3 training steps, from the memory
snapshot .pickle written by memory_snapshot.py (device_traces: alloc / free_completed events with sizes).
"""

import argparse
import pickle
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROW = re.compile(r"batch\s+(\d+) \(\s*([\d,]+) tokens\)\s+([\d.]+) ms/step\s+([\d,]+) tok/s")


def parse_sweep(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        m = ROW.search(line)
        if m:
            rows.append((int(m.group(1)), float(m.group(3)), int(m.group(4).replace(",", ""))))
    return rows


def fig_sweep(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for name, fn in (("1.1M (T=128)", "sweep_1.1M_b.txt"), ("10M (T=512)", "sweep_10M.txt")):
        p = Path(runs) / fn
        if not p.exists():
            p = Path(runs) / fn.replace("_b", "")
        rows = parse_sweep(p)
        b = [r[0] for r in rows]
        axes[0].plot(b, [r[1] for r in rows], "o-", label=name)
        axes[1].plot(b, [r[2] / 1e3 for r in rows], "o-", label=name)
    for ax, yl in zip(axes, ("ms per step", "thousand tokens / s")):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("batch (sequences)")
        ax.set_ylabel(yl)
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_yscale("log")
    axes[0].set_title("overhead-bound: flat, then linear")
    axes[1].set_title("tok/s saturates once the GPU is busy")
    fig.tight_layout()
    fig.savefig(Path(out) / "ch32_batch_sweep.png", dpi=130)


def fig_memory(pickle_path, out):
    snap = pickle.load(open(pickle_path, "rb"))
    trace = snap["device_traces"][0]
    t, cur, ts, ys = 0, 0, [], []
    t0 = trace[0].get("time_us", 0)
    for e in trace:
        if e["action"] == "alloc":
            cur += e["size"]
        elif e["action"] in ("free_completed",):
            cur -= e["size"]
        else:
            continue
        ts.append((e.get("time_us", 0) - t0) / 1e3)
        ys.append(cur / 1e9)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(ts, ys, lw=0.8)
    ax.set_xlabel("time (ms) since recording started")
    ax.set_ylabel("allocated (GB)")
    ax.set_title("10M model, B=64, T=512, bf16: three training steps (forward climbs, backward frees)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(out) / "ch32_memory_timeline.png", dpi=130)
    print(f"memory timeline: {len(trace)} events, peak {max(ys):.2f} GB, final {ys[-1]:.2f} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="code/nvidia/runs_ch32")
    ap.add_argument("--pickle", default=None, help="memory snapshot (default <runs>/mem_10M.pickle)")
    ap.add_argument("--out", default="tutorial/figures")
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    fig_sweep(args.runs, args.out)
    pk = Path(args.pickle or (Path(args.runs) / "mem_10M.pickle"))
    if pk.exists():
        fig_memory(pk, args.out)
    else:
        print(f"no snapshot at {pk}; skipping the memory figure")


if __name__ == "__main__":
    main()
