"""Compact, reproducible views of the measured evidence for the chapter."""

import argparse
import json
from pathlib import Path

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "section", choices=["arithmetic", "flakes", "canary", "environment"]
    )
    # Read-only viewer. Default: the author's evidence; --dir work/chapters/ch61/evidence
    # shows your own run.
    ap.add_argument("--dir", type=Path, default=Path("runs/61/evidence"))
    a = ap.parse_args()
    root = a.dir
    if a.section == "arithmetic":
        r = json.loads((root / "arithmetic.json").read_text())
        print("fixture accuracy / CI:", r["gate"]["accuracy_ci"])
        print("paired delta / CI:", r["gate"]["paired_ci"])
        print("gate:", r["gate"]["decision"])
        print("PSI:", r["drift"]["psi"], "KS:", r["drift"]["ks"])
        print("sequential:", r["sequential_last"])
        print("assumed API dollars:", r["cost"]["hypothetical_dollars"])
        print("retry all-fail:", r["retry"]["all_fail_probability"])
        print(
            "stratified:",
            r["stratification"]["weighted"],
            "unweighted:",
            r["stratification"]["unweighted"],
        )
    elif a.section == "flakes":
        r = json.loads((root / "flakes.json").read_text())
        for k in (
            "model",
            "revision",
            "n",
            "failures",
            "failure_rate",
            "wilson_95",
            "sampled_seconds",
            "greedy_seconds",
            "greedy_unique",
            "greedy_failures",
        ):
            print(f"{k}: {r[k]}")
    elif a.section == "canary":
        rows = [json.loads(s) for s in (root / "canary.jsonl").read_text().splitlines()]
        for i, r in enumerate(rows):
            print(
                i,
                r["status"],
                r["prompt_tokens"],
                r["completion_tokens"],
                round(r["latency_s"], 4),
                r["exact_match"],
            )
    else:
        r = json.loads((root / "environment.json").read_text())
        print(r["machine"], "OMP_NUM_THREADS=" + r["omp_num_threads"])
        for k, v in r["versions"].items():
            print(k, v)
