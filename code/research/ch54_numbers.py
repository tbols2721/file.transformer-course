"""Chapter 54: every number the chapter's explanations, discussions and critique use,
recomputed from the raw session logs (never typed by hand).

    python code/research/ch54_numbers.py            # prints the tables pasted into Chapter 54
    python code/research/ch54_numbers.py --json     # same, machine-readable

Sources (read-only):
  runs/multigpu/session.log   4x L40S Brev session (Chapter 36.8): DDP weak scaling 1/2/4 GPUs
  runs/h100/session.log       1x H100 SXM5 Brev session (Chapter 34): matmul, lab GPT, WMT14 timing
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MULTI = ROOT / "runs/multigpu/session.log"
H100 = ROOT / "runs/h100/session.log"

STEP = re.compile(r"step\s+(\d+) loss ([\d.]+) lr \S+ \|g\|\s+[\d.]+\s+([\d.]+)s\s+(\d+) tok/s")
WORLD = re.compile(r"world (\d+), device \S+ matmul dtype bfloat16 \(autocast\), DDP; ([\d,]+) params; ([\d,]+) tokens/step")


def parse_ddp(text: str) -> dict[int, dict]:
    """Return {world: {params, tokens_per_step, rows: [(step, loss, seconds, cum_tok_s)]}}."""
    runs: dict[int, dict] = {}
    for block in re.split(r"^=== ", text, flags=re.M):
        if not block.startswith("DDP weak scaling world="):
            continue
        m = WORLD.search(block)
        if not m:
            continue
        w = int(m.group(1))
        rows = [(int(s), float(l), float(t), int(r)) for s, l, t, r in STEP.findall(block)]
        runs[w] = {"params": int(m.group(2).replace(",", "")),
                   "tokens_per_step": int(m.group(3).replace(",", "")), "rows": rows}
    return runs


def matched_tokens(runs: dict[int, dict], tokens: int = 102_400) -> dict[int, tuple]:
    """Loss and wall time of each world size at the logged step where it has seen `tokens`."""
    out = {}
    for w, r in sorted(runs.items()):
        for step, loss, sec, _ in r["rows"]:
            if step * r["tokens_per_step"] == tokens:
                out[w] = (step, loss, sec)
    return out


def ddp_tables(runs: dict[int, dict]) -> dict:
    out = {}
    base_cum = runs[1]["rows"][-1][3]
    s25_1, s100_1 = runs[1]["rows"][0], runs[1]["rows"][-1]
    base_int = (s100_1[0] - s25_1[0]) * runs[1]["tokens_per_step"] / (s100_1[2] - s25_1[2])
    for w, r in sorted(runs.items()):
        first, last = r["rows"][0], r["rows"][-1]
        steps = last[0] - first[0]
        dt = last[2] - first[2]
        interval_tok_s = steps * r["tokens_per_step"] / dt
        out[w] = {
            "params": r["params"],
            "tokens_per_step": r["tokens_per_step"],
            "loss_step100": last[1],
            "seconds_step25": first[2],
            "seconds_step100": last[2],
            "cum_tok_s": last[3],
            "cum_speedup": last[3] / base_cum,
            "cum_efficiency": last[3] / (w * base_cum),
            "interval_tok_s_25_100": interval_tok_s,
            "ms_per_step_25_100": 1000 * dt / steps,
            "interval_efficiency": interval_tok_s / (w * base_int),
            # ring all-reduce: each GPU sends and receives 2(W-1)/W of the gradient bytes
            "allreduce_MB_per_gpu_fp32": 2 * (w - 1) / w * r["params"] * 4 / 1e6,
        }
    return out


def parse_h100(text: str) -> dict:
    d: dict = {}
    m = re.search(r"n=4096: fp32\s+([\d.]+) \| tf32\s+([\d.]+) \| bf16\s+([\d.]+)", text)
    d["bf16_tflops_4096"] = float(m.group(3))
    m = re.search(r"n=8192: fp32\s+([\d.]+) \| tf32\s+([\d.]+) \| bf16\s+([\d.]+)", text)
    d["bf16_tflops_8192"] = float(m.group(3))
    d["copy_GBps"] = int(re.search(r"device copy bandwidth: (\d+) GB/s", text).group(1))
    m = re.search(r"trained (\d+) steps in ([\d.]+) min\s+-> ([\d.]+) s/step, ~(\d+)k tokens/s; (\d+)k steps ~ ([\d.]+) h ~ \$(\d+) at \$([\d.]+)/h", text)
    d.update(wmt_steps=int(m.group(1)), wmt_s_per_step=float(m.group(3)), wmt_ktok_s=int(m.group(4)),
             wmt_hours_100k=float(m.group(6)), wmt_dollars=int(m.group(7)), price_per_h=float(m.group(8)))
    # lab GPT 10M: step-100 and step-200 rows
    sections = re.split(r"^=== ", text, flags=re.M)
    tenm = next(b for b in sections if b.startswith("lab GPT 10M"))
    rows = re.findall(r"^\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s", tenm, flags=re.M)
    d["gpt10m_rows"] = [(int(s), float(t), float(v)) for s, t, v in rows]
    hund = next(b for b in sections if b.startswith("lab GPT 100M"))
    rows = re.findall(r"^\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s", hund, flags=re.M)
    d["gpt100m_rows"] = [(int(s), float(t), float(v)) for s, t, v in rows]
    d["gpt10m_params"] = int(re.search(r"model: ([\d,]+) parameters", tenm).group(1).replace(",", ""))
    d["gpt100m_params"] = int(re.search(r"model: ([\d,]+) parameters", hund).group(1).replace(",", ""))
    d["tests"] = re.search(r"(\d+ passed, \d+ skipped in [\d.]+s)", text).group(1)
    return d


def wmt_mfu(h: dict, n_params: int = 63_082_496, tokens_per_step: int = 25_000) -> dict:
    """6*N*D FLOPs per step (Chapter 8/22) with D = target-side token positions (padded budget).
    6N per target token already covers the encoder: the encoder's ~19M parameters act on about as
    many source tokens, and N (63.1M) is encoder + decoder + tied embedding/output layer (Chapter 34.7).
    Counting source tokens again with the full N would double-count, so no 'both sides' figure."""
    tok_s = tokens_per_step / h["wmt_s_per_step"]
    tflops = 6 * n_params * tok_s / 1e12
    return {"tok_s": tok_s, "achieved_TFLOPS_6N_per_target_token": tflops,
            "MFU_vs_measured_bf16_8192": tflops / h["bf16_tflops_8192"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    runs = parse_ddp(MULTI.read_text())
    ddp = ddp_tables(runs)
    matched = matched_tokens(runs)
    h = parse_h100(H100.read_text())
    mfu = wmt_mfu(h)
    if a.json:
        print(json.dumps({"ddp": ddp, "h100": h, "wmt_mfu": mfu}, indent=2))
        return
    print("DDP weak scaling, 4x L40S, lab GPT 9,482,112 params, 8 x 128 tokens per GPU per step")
    print("world tok/step loss@100 t@25s t@100s cum_tok/s cum_eff  int_tok/s ms/step int_eff  allreduce_MB/gpu")
    for w, r in ddp.items():
        print(f"{w:5d} {r['tokens_per_step']:8d} {r['loss_step100']:8.4f} {r['seconds_step25']:5.1f} "
              f"{r['seconds_step100']:6.1f} {r['cum_tok_s']:9d} {r['cum_efficiency']:7.3f} "
              f"{r['interval_tok_s_25_100']:10.0f} {r['ms_per_step_25_100']:7.1f} {r['interval_efficiency']:7.3f} "
              f"{r['allreduce_MB_per_gpu_fp32']:8.1f}")
    base_ms = ddp[1]["ms_per_step_25_100"]
    for gbps in (25.0, 32.0):   # Ch 22.9's PCIe-class figure; L40S page: 64 GB/s bidirectional = 32 each way
        est = ", ".join(f"W={w} {r['allreduce_MB_per_gpu_fp32'] / gbps:.1f} ms" for w, r in ddp.items() if w > 1)
        print(f"ring all-reduce estimate at {gbps:.0f} GB/s per direction: {est}")
    print("measured extra ms/step over W=1 (steps 25-100): " +
          ", ".join(f"W={w} {r['ms_per_step_25_100'] - base_ms:.1f} ms" for w, r in ddp.items() if w > 1))
    print("tokens seen by step 100: " + ", ".join(f"W={w} {100 * r['tokens_per_step']:,}" for w, r in ddp.items()))
    print("matched at 102,400 tokens seen: " + "; ".join(
        f"W={w} step {st} loss {lo:.4f} at {se:.1f} s" for w, (st, lo, se) in matched.items()))
    print()
    print("H100 SXM5 session")
    print(f"bf16 matmul TFLOPS: {h['bf16_tflops_4096']} (n=4096), {h['bf16_tflops_8192']} (n=8192); copy {h['copy_GBps']} GB/s")
    print(f"WMT14 base: {h['wmt_s_per_step']} s/step over {h['wmt_steps']} steps, ~{h['wmt_ktok_s']}k tok/s; "
          f"100k steps ~ {h['wmt_hours_100k']} h ~ ${h['wmt_dollars']} at ${h['price_per_h']}/h")
    print(f"WMT14 6ND: {mfu['tok_s']:.0f} tok/s -> {mfu['achieved_TFLOPS_6N_per_target_token']:.1f} TFLOPS "
          f"= {100*mfu['MFU_vs_measured_bf16_8192']:.1f}% of measured bf16 "
          f"(6N per target-side token, encoder included; padded positions counted)")
    for name in ("gpt10m", "gpt100m"):
        rows = h[f"{name}_rows"]
        print(f"lab GPT {name[3:]} ({h[name + '_params']:,} params): " +
              "; ".join(f"step {s} train {t:.3f} val {v:.3f} gap {v - t:+.3f}" for s, t, v in rows))
    print(f"test suite: {h['tests']}")


if __name__ == "__main__":
    main()
