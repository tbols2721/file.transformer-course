"""retry_experiment.py -- how often does a turn still fail, and how long does it wait,
when Bedrock throttles a fraction of calls and BedrockChat retries with full jitter?

A fake client throttles each call independently with probability --throttle-rate (a
simplification: real throttling comes in bursts). Waits are recorded, not slept.
Each seed is one independent run of --turns turns; the spread across seeds is the
variance source. Nothing contacts AWS.

    python code/cloud/enterprise/retry_experiment.py --throttle-rate 0.3 --max-attempts 4 \
        --seeds 10 --turns 400 --out work/day0/aws_enterprise/retry_p30.json

Importing this module has no side effects.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


class ThrottlingFakeClient:
    """Implements just ``converse``; raises ThrottlingException with probability p."""

    def __init__(self, p: float, rng: random.Random):
        self.p = p
        self.rng = rng

    def converse(self, **kwargs):
        from botocore.exceptions import ClientError

        if self.rng.random() < self.p:
            raise ClientError({"Error": {"Code": "ThrottlingException", "Message": "Too many requests"},
                               "ResponseMetadata": {"HTTPStatusCode": 429}}, "Converse")
        return {"output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 100, "outputTokens": 10, "totalTokens": 110},
                "metrics": {"latencyMs": 400}}


def run_seed(seed: int, p: float, max_attempts: int, turns: int, base: float, cap: float) -> dict:
    sys.path.insert(0, str(HERE / "app"))
    import bedrock_app as ba

    rng = random.Random(seed)
    waits: list[float] = []
    chat = ba.BedrockChat(ThrottlingFakeClient(p, rng), "fake-model", max_attempts=max_attempts,
                          base_delay=base, max_delay=cap, sleep=waits.append, rng=random.Random(seed + 10_000))
    failed, attempts, turn_waits = 0, 0, []
    for _ in range(turns):
        before = len(waits)
        try:
            r = chat.ask([], "hi")
            attempts += r.attempts
        except ba.BedrockError as err:
            failed += 1
            attempts += err.attempts
        turn_waits.append(sum(waits[before:]))
    return {"seed": seed, "failure_rate": failed / turns, "mean_attempts": attempts / turns,
            "mean_wait_s": statistics.fmean(turn_waits), "max_wait_s": max(turn_waits)}


def refuse_runs(path: Path) -> None:
    resolved = path.resolve()
    if (ROOT / "runs").resolve() in resolved.parents:
        raise SystemExit("refusing to write under runs/ (author evidence); write under work/")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--throttle-rate", type=float, required=True)
    ap.add_argument("--max-attempts", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--turns", type=int, default=400)
    ap.add_argument("--base-delay", type=float, default=0.5)
    ap.add_argument("--max-delay", type=float, default=8.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    refuse_runs(out)
    rows = [run_seed(s, a.throttle_rate, a.max_attempts, a.turns, a.base_delay, a.max_delay)
            for s in range(a.seeds)]
    fr = [r["failure_rate"] for r in rows]
    mw = [r["mean_wait_s"] for r in rows]
    summary = {
        "throttle_rate": a.throttle_rate, "max_attempts": a.max_attempts, "seeds": a.seeds, "turns": a.turns,
        "predicted_failure_rate": a.throttle_rate ** a.max_attempts,
        "failure_rate_mean": statistics.fmean(fr), "failure_rate_min": min(fr), "failure_rate_max": max(fr),
        "mean_wait_s_mean": statistics.fmean(mw), "mean_wait_s_min": min(mw), "mean_wait_s_max": max(mw),
        "per_seed": rows,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1))
    print(f"throttle rate {a.throttle_rate}, attempts {a.max_attempts}, {a.seeds} seeds x {a.turns} turns")
    print(f"predicted failure rate p^n = {summary['predicted_failure_rate']:.4f}")
    print(f"measured failure rate      = {summary['failure_rate_mean']:.4f} "
          f"(range over seeds {summary['failure_rate_min']:.4f}-{summary['failure_rate_max']:.4f})")
    print(f"mean added wait per turn   = {summary['mean_wait_s_mean']:.3f} s "
          f"(range {summary['mean_wait_s_min']:.3f}-{summary['mean_wait_s_max']:.3f})")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
