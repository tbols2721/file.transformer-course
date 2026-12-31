"""Executed Chapter 61 arithmetic, drift, flake and result-store experiments."""

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import duckdb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_checks import audit, ks_distance, psi, sequential
from gate import digest, gate


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def wilson(k, n):
    z = 1.959963984540054
    center = (k / n + z * z / (2 * n)) / (1 + z * z / n)
    half = (
        z * math.sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    )
    return [center - half, center + half]


def arithmetic(out):
    config = {
        "alpha": 0.05,
        "floor": 0.7,
        "margin": 0.1,
        "max_seconds": 60,
        "max_tokens": 10000,
    }
    base = {
        "suite_hash": digest("constructed-binary-fixture-v1"),
        "scorer_hash": digest("exact-v1"),
        "protocol_hash": digest("fixture-v1"),
        "model": "fixture-baseline",
        "elapsed_s": 1.0,
        "tokens": 0,
        "rows": [
            {"id": str(i), "item_hash": digest({"id": i}), "score": int(i % 5 != 0)}
            for i in range(1000)
        ],
    }
    candidate = json.loads(json.dumps(base))
    candidate["model"] = "fixture-candidate"
    for i in range(50):
        candidate["rows"][20 * i]["score"] = 1
    result = gate(candidate, base, config)
    save(out / "baseline.json", base)
    save(out / "candidate.json", candidate)
    save(out / "gate_config.json", config)
    save(out / "gate.json", result)
    # Explicitly constructed text slices, not production observations.
    reference = ["short text"] * 6 + ["a somewhat longer text sample"] * 4
    current = (
        ["short text"] * 2
        + ["a somewhat longer text sample"] * 3
        + ["this is a much longer text slice with extra words"] * 5
    )
    lengths_a, lengths_b = (
        [len(s.split()) for s in reference],
        [len(s.split()) for s in current],
    )
    drift = psi(lengths_a, lengths_b, [-np.inf, 3, 7, np.inf])
    drift["ks"] = ks_distance(lengths_a, lengths_b)
    drift["reference_words"], drift["current_words"] = lengths_a, lengths_b
    drift["audit"] = audit(
        [
            {"id": str(i), "text": s, "slice": "reference"}
            for i, s in enumerate(reference)
        ],
        ["SHORT text!"],
    )
    save(out / "drift.json", drift)
    seq = sequential([1.0] * 500, threshold=0.8)
    save(out / "sequential.json", seq)
    summary = {
        "gate": result,
        "drift": drift,
        "sequential_last": seq["last"],
        "cost": {
            "items": 1000,
            "input_tokens_per_item": 200,
            "output_tokens_per_item": 50,
            "assumed_input_price_per_million": 1,
            "assumed_output_price_per_million": 3,
            "hypothetical_dollars": 1000 * (200 * 1 + 50 * 3) / 1e6,
            "observed_api_dollars": 0,
            "gpu_minutes": 0,
        },
        "retry": {
            "assumed_failure_probability": 0.2,
            "attempts": 3,
            "all_fail_probability": 0.2**3,
        },
        "wilson_zero_of_50": wilson(0, 50),
        "stratification": {
            "weights": [0.8, 0.2],
            "slice_scores": [0.9, 0.5],
            "weighted": 0.8 * 0.9 + 0.2 * 0.5,
            "unweighted": (0.9 + 0.5) / 2,
        },
    }
    save(out / "arithmetic.json", summary)
    print(json.dumps(summary, sort_keys=True))


def flakes(out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = "gpt2"
    tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(name, local_files_only=True).cpu().eval()
    )
    inputs = tok("The capital of France is", return_tensors="pt")  # (1,T)
    records = []
    start = time.perf_counter()
    with torch.inference_mode():
        for seed in range(50):
            torch.manual_seed(seed)
            output = model.generate(
                **inputs,
                max_new_tokens=1,
                do_sample=True,
                temperature=1.0,
                top_k=0,
                top_p=1.0,
                pad_token_id=tok.eos_token_id,
            )  # (1,T+1)
            text = tok.decode(output[0, inputs["input_ids"].shape[1] :])
            records.append(
                {"seed": seed, "token": text, "pass": text.strip() == "Paris"}
            )
        greedy_start = time.perf_counter()
        greedy = []
        for seed in range(50):
            torch.manual_seed(seed)
            output = model.generate(
                **inputs,
                max_new_tokens=1,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )  # (1,T+1)
            greedy.append(tok.decode(output[0, inputs["input_ids"].shape[1] :]))
    greedy_seconds = time.perf_counter() - greedy_start
    failed = sum(not r["pass"] for r in records)
    result = {
        "model": name,
        "revision": Path(
            __import__("transformers").utils.hub.cached_file(
                name, "config.json", local_files_only=True
            )
        ).parent.name,
        "n": 50,
        "failures": failed,
        "failure_rate": failed / 50,
        "wilson_95": wilson(failed, 50),
        "sampled_seconds": greedy_start - start,
        "greedy_seconds": greedy_seconds,
        "greedy_unique": sorted(set(greedy)),
        "greedy_failures": sum(s.strip() != "Paris" for s in greedy),
        "rows": records,
        "greedy_rows": greedy,
    }
    save(out / "flakes.json", result)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("rows", "greedy_rows")},
            sort_keys=True,
        )
    )


def smoke(out):
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lab_gpt"))
    from my_gpt import GPT, GPTConfig

    torch.manual_seed(0)
    model = (
        GPT(
            GPTConfig(
                vocab_size=16,
                n_layers=1,
                n_heads=2,
                n_kv_heads=1,
                d_model=16,
                d_ff=32,
                max_seq_len=16,
            )
        )
        .cpu()
        .eval()
    )
    x = torch.tensor([[1, 2, 3, 4]])  # (1,T)
    with torch.inference_mode():
        logits = model(x)  # (1,T,V)
    assert logits.shape == (1, 4, 16) and torch.isfinite(logits).all()
    result = {
        "kind": "random-initialized tiny model plumbing smoke; not quality",
        "shape": list(logits.shape),
        "finite": True,
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    save(out / "smoke.json", result)
    print(json.dumps(result, sort_keys=True))


def database(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = []
    for path in (out / "baseline.json", out / "candidate.json"):
        r = json.loads(path.read_text())
        records.append(
            (
                digest(r),
                datetime.now(timezone.utc).isoformat(),
                r["model"],
                r["suite_hash"],
                r["scorer_hash"],
                r["protocol_hash"],
                sum(x["score"] for x in r["rows"]) / len(r["rows"]),
                len(r["rows"]),
            )
        )
    with duckdb.connect(str(out / "results.duckdb")) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS results (run_hash VARCHAR PRIMARY KEY, observed_utc VARCHAR, model VARCHAR, suite VARCHAR, scorer VARCHAR, protocol VARCHAR, score DOUBLE, n INTEGER)"
        )
        db.executemany(
            "INSERT INTO results VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
            records,
        )
        rows = db.execute(
            "SELECT model, score, n FROM results ORDER BY observed_utc, run_hash"
        ).fetchall()
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot([r[0] for r in rows], [r[1] for r in rows], "o-")
    ax.set(
        ylabel="Constructed fixture accuracy",
        ylim=(0, 1),
        title="Two ingestions, same suite; not model progress",
    )
    fig.tight_layout()
    fig.savefig(out / "results.png", dpi=150)
    plt.close(fig)
    print(json.dumps({"database_rows": rows}))


def environment(out):
    result = {
        "python": sys.version,
        "machine": platform.machine(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "versions": {
            p: importlib.metadata.version(p)
            for p in (
                "torch",
                "transformers",
                "numpy",
                "pandas",
                "duckdb",
                "pytest",
                "nbclient",
                "nbformat",
                "ruff",
            )
        },
    }
    save(out / "environment.json", result)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "experiment",
        choices=["arithmetic", "flakes", "smoke", "database", "environment"],
    )
    # Your runs go to work/chapters/ch61/evidence. A path under runs/ is refused, so the
    # reference portfolio is never a target.
    root = Path(__file__).resolve().parents[3]
    ap.add_argument("--out", type=Path, default=root / "work/chapters/ch61/evidence")
    args = ap.parse_args()
    if args.out.resolve().is_relative_to(root / "runs"):
        ap.error("--out must not be under runs/ (author evidence)")
    args.out.mkdir(parents=True, exist_ok=True)
    globals()[args.experiment](args.out)
