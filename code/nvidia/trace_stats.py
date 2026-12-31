"""
trace_stats.py -- read a Chrome trace written by torch.profiler (Chapter 32.5) and answer the two questions
the timeline answers visually: how busy was the GPU inside each profiled step, and what kinds of kernels
filled it.

    python code/nvidia/trace_stats.py runs/ch32/prof_1.1M/*.pt.trace.json
    python code/nvidia/trace_stats.py runs/ch32/prof_10M/*.pt.trace.json --top 8

Events used: cat == "kernel" / "gpu_memcpy" / "gpu_memset" (the GPU rows), cat == "cuda_runtime" with
"Launch" in the name (the CPU's launch calls), and the ProfilerStep#N spans (one per active step).
"""

import argparse
import collections
import json
import glob

CATS = (("gemm", ("gemm", "nvjet", "cutlass", "xmma")), ("softmax", ("softmax",)), ("copy/cast", ("copy",)),
        ("reduce", ("reduce",)), ("optimizer (multi_tensor)", ("multi_tensor", "foreach")),
        ("elementwise", ("elementwise",)), ("index/embedding", ("index", "embedding", "gather")))


def category(name):
    n = name.lower()
    for cat, keys in CATS:
        if any(k in n for k in keys):
            return cat
    return "other"


def by_line(ev, top):
    """GPU time per Python line. kernel --correlation--> cudaLaunchKernel (CPU thread, time) --> enclosing cpu_op;
    a backward op (autograd thread) is mapped to the forward op with the same 'Sequence number'; then the innermost
    python_function frame of our files enclosing that forward launch is charged."""
    import bisect
    launches = {e["args"]["correlation"]: e for e in ev if e.get("cat") in ("cuda_runtime", "cuda_driver")
                and "correlation" in e.get("args", {})}
    ops = [e for e in ev if e.get("cat") == "cpu_op"]
    main_tid = collections.Counter(e["tid"] for e in ev if e.get("cat") == "python_function").most_common(1)[0][0]
    fwd_by_seq = {}
    for o in ops:                                   # forward ops: main thread, sequence number; keep the outermost
        seq = o.get("args", {}).get("Sequence number")
        if seq is not None and o["tid"] == main_tid and seq not in fwd_by_seq:
            fwd_by_seq[seq] = o
    bwd_ops = sorted([o for o in ops if o["tid"] != main_tid and "Sequence number" in o.get("args", {})],
                     key=lambda o: o["ts"])
    bwd_ts = [o["ts"] for o in bwd_ops]
    frames = sorted([e for e in ev if e.get("cat") == "python_function"
                     and any(f in e["name"] for f in ("my_gpt.py", "ch32_common.py", "train_gpt.py"))],
                    key=lambda e: e["ts"])
    frame_ts = [f["ts"] for f in frames]

    def frame_at(tid, t):
        best = None
        i = bisect.bisect_right(frame_ts, t)
        for fr in frames[max(0, i - 400):i]:                           # frames that started before t
            if fr["tid"] == tid and t <= fr["ts"] + fr["dur"] and (best is None or fr["dur"] < best["dur"]):
                best = fr
        return best["name"] if best else None

    def bwd_op_at(tid, t):
        i = bisect.bisect_right(bwd_ts, t)
        best = None
        for o in bwd_ops[max(0, i - 50):i]:
            if o["tid"] == tid and t <= o["ts"] + o["dur"] and (best is None or o["dur"] < best["dur"]):
                best = o
        return best

    kernels = [e for e in ev if e.get("cat") == "kernel"]
    total, per_line, unrecorded = 0.0, collections.Counter(), 0.0
    for k in kernels:
        la = launches.get(k["args"].get("correlation"))
        if la is None:                       # launched before the CPU recording window (the GPU was still draining)
            unrecorded += k["dur"]
            continue
        total += k["dur"]
        t, tid = la["ts"], la["tid"]
        line = frame_at(tid, t)
        if line is None:                                               # autograd thread: go to the forward op
            b = bwd_op_at(tid, t)
            f = fwd_by_seq.get(b["args"]["Sequence number"]) if b else None
            line = frame_at(f["tid"], f["ts"]) if f else None
            line = ("[backward of] " + line) if line else "(backward op without a forward frame)"
        per_line[line] += k["dur"]
    n_steps = max(1, len([e for e in ev if e.get("name", "").startswith("ProfilerStep") and e.get("ph") == "X"
                          and e.get("cat") != "gpu_user_annotation"]))
    print(f"GPU kernel time by Python function ({len(kernels)} kernels; {unrecorded / 1e3:.1f} ms launched before the "
          f"recording window ignored; {total / n_steps / 1e3:.1f} ms per step over {n_steps} steps). "
          f"'file(line): name' is the function's def line:")
    for line, d in per_line.most_common(top):
        print(f"  {100 * d / total:5.1f}%  {d / n_steps / 1e3:8.2f} ms/step  {line[:95]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", nargs="+")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--by-line", action="store_true",
                    help="trace recorded with with_stack=True: GPU time per Python line of my_gpt.py / ch32_common.py")
    args = ap.parse_args()
    traces = [match for pattern in args.trace for match in sorted(glob.glob(pattern))]
    if not traces:
        ap.error("no trace files matched")
    for trace in traces:
        ev = json.load(open(trace))["traceEvents"]
        if args.by_line:
            return by_line(ev, args.top)
        steps = [e for e in ev if e.get("name", "").startswith("ProfilerStep") and e.get("ph") == "X"
                 and e.get("cat") != "gpu_user_annotation"]
        gpu = [e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
        launches = [e for e in ev if e.get("cat") == "cuda_runtime" and "Launch" in e.get("name", "")]
        print(f"{trace}: {len(ev):,} events, {len(steps)} ProfilerStep spans, {len(gpu):,} GPU kernels/memcpys")
        print(f"{'step':>16} {'CPU span ms':>12} {'GPU ops':>8} {'GPU busy ms':>12} {'busy %':>7} {'idle gaps ms':>13} "
              f"{'median gap us':>14} {'launches':>9} {'us/launch':>10}")
        for s in steps:
            t0, t1 = s["ts"], s["ts"] + s["dur"]
            ops = sorted([k for k in gpu if t0 <= k["ts"] < t1], key=lambda k: k["ts"])
            busy = sum(k["dur"] for k in ops)
            gaps = [b["ts"] - (a["ts"] + a["dur"]) for a, b in zip(ops, ops[1:])]
            gaps = [g for g in gaps if g > 0]
            ls = [l for l in launches if t0 <= l["ts"] < t1]
            print(f"{s['name']:>16} {s['dur'] / 1e3:12.2f} {len(ops):8d} {busy / 1e3:12.2f} {100 * busy / s['dur']:7.1f} "
                  f"{sum(gaps) / 1e3:13.2f} {sorted(gaps)[len(gaps) // 2] if gaps else 0:14.1f} {len(ls):9d} "
                  f"{sum(l['dur'] for l in ls) / max(1, len(ls)):10.1f}")
        kern = [e for e in ev if e.get("cat") == "kernel"]
        tot = sum(k["dur"] for k in kern)
        by_cat = collections.Counter()
        by_name = collections.defaultdict(lambda: [0, 0.0])
        for k in kern:
            by_cat[category(k["name"])] += k["dur"]
            by_name[k["name"]][0] += 1
            by_name[k["name"]][1] += k["dur"]
        print("kernel time by category: " + ", ".join(f"{c} {100 * d / tot:.1f}%" for c, d in by_cat.most_common()))
        print(f"top {args.top} kernels by total time:")
        for n, (c, d) in sorted(by_name.items(), key=lambda kv: -kv[1][1])[:args.top]:
            print(f"  {100 * d / tot:5.1f}% {c:6d}x {d / c:9.1f} us  {n[:105]}")


if __name__ == "__main__":
    main()
