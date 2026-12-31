"""retry.py -- throttling, retries, backoff, jitter and token buckets, as arithmetic.

By hand first, then in Python:

* ``caps()``, ``expected_total_wait()``, ``worst_total_wait()``: the retry schedule.
* ``failure_probability()``: p ** attempts, under the independence assumption.
* ``TokenBucket``: the standard model of a rate limit (capacity, refill rate).
* ``quota_tokens()``: what one Converse call takes from a tokens-per-minute quota.
* ``call_with_retries()``: the retry loop the lesson's application uses.
* ``simulate()`` and the command line: an experiment. Many clients hit one
  token bucket at the same moment; compare retry strategies.

    python code/cloud/bedrock/retry.py --clients 40 --seeds 10 --out work/day0/bedrock/retry.json

Nothing here sleeps or contacts AWS: time is a number the simulation advances.
Importing this module has no side effects.
"""
from __future__ import annotations

import argparse
import heapq
import json
import random
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[3]

# Transient errors: the same request may succeed later. Everything else
# (ValidationException, AccessDeniedException, ResourceNotFoundException, ...)
# fails the same way every time, so a retry only adds cost and delay.
RETRYABLE = frozenset({"ThrottlingException", "ModelTimeoutException", "ServiceUnavailableException",
                       "InternalServerException", "ModelNotReadyException"})

STRATEGIES = ("none", "fixed", "exponential", "full_jitter")


# ------------------------------------------------------------- the schedule
def caps(base: float, cap: float, retries: int) -> list[float]:
    """The largest wait before retry i (i = 0, 1, ...): min(cap, base * 2**i)."""
    return [min(cap, base * 2 ** i) for i in range(retries)]


def expected_total_wait(base: float, cap: float, retries: int, strategy: str = "full_jitter") -> float:
    """Mean total wait if every one of ``retries`` retries is needed.

    Full jitter draws each wait uniformly from [0, cap_i]; the mean of a uniform
    draw on [0, c] is c / 2. Without jitter the wait is exactly cap_i.
    """
    total = sum(caps(base, cap, retries))
    return total / 2 if strategy == "full_jitter" else total


def worst_total_wait(base: float, cap: float, retries: int) -> float:
    """The longest possible total wait: every draw lands on its cap."""
    return sum(caps(base, cap, retries))


def failure_probability(p_throttle: float, attempts: int) -> float:
    """P(all attempts fail) when each fails independently with probability p."""
    return p_throttle ** attempts


def expected_attempts(p_throttle: float, attempts: int) -> float:
    """Mean number of calls made: 1 + p + p**2 + ... (at most ``attempts`` terms)."""
    return sum(p_throttle ** k for k in range(attempts))


def wait_for(strategy: str, retry_index: int, base: float, cap: float, rng: random.Random) -> float:
    """The wait before retry number ``retry_index`` (0 for the first retry)."""
    if strategy == "none":
        return 0.0
    if strategy == "fixed":
        return base
    limit = min(cap, base * 2 ** retry_index)
    if strategy == "exponential":
        return limit
    if strategy == "full_jitter":
        return rng.uniform(0.0, limit)
    raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")


# ----------------------------------------------------------- token buckets
@dataclass
class TokenBucket:
    """A rate limit: at most ``capacity`` tokens, refilled at ``rate`` tokens per second.

    A request that needs ``cost`` tokens is allowed only if the bucket holds
    that many; allowed requests remove them.
    """

    capacity: float
    rate: float
    tokens: float | None = None
    last: float = 0.0

    def __post_init__(self) -> None:
        if self.tokens is None:
            self.tokens = self.capacity                       # a bucket starts full

    def level(self, now: float) -> float:
        """Tokens in the bucket at time ``now`` (seconds); never above capacity."""
        return min(self.capacity, self.tokens + (now - self.last) * self.rate)

    def take(self, now: float, cost: float = 1.0) -> bool:
        level = self.level(now)
        self.last = now
        if level >= cost:
            self.tokens = level - cost
            return True
        self.tokens = level
        return False

    def seconds_until(self, now: float, cost: float = 1.0) -> float:
        """How long until ``cost`` tokens are available (0 if they are there now)."""
        missing = cost - self.level(now)
        return max(0.0, missing / self.rate)


def quota_tokens(input_tokens: int, max_tokens: int, output_tokens: int, burndown: int,
                 cache_write_tokens: int = 0) -> dict:
    """Tokens one call takes from a tokens-per-minute quota, and tokens billed.

    Start of the call: total input + maxTokens are deducted, where the page's
    "total input" is InputTokenCount + CacheWriteInputTokenCount (cache READS
    are not counted). End of the call: the deduction is settled to input +
    cache writes + output * burndown rate. The bill counts each output token once.
    Source: userguide/quotas-token-burndown.html, read 2026-12-08; its example
    gives "Initial deduction when request is made: 36,000 (= 3,000 + 1,000 + 32,000)".
    """
    return {"reserved_at_start": input_tokens + cache_write_tokens + max_tokens,
            "settled_at_end": input_tokens + cache_write_tokens + output_tokens * burndown,
            "billed": input_tokens + output_tokens}


def calls_per_minute(tpm_quota: int, input_tokens: int, max_tokens: int) -> int:
    """How many calls can START in one minute if all arrive together (reservation only)."""
    return tpm_quota // (input_tokens + max_tokens)


# ----------------------------------------------------------- the retry loop
class GaveUp(RuntimeError):
    """A call failed for good: not retryable, or every attempt was used."""

    def __init__(self, code: str, message: str, attempts: int):
        super().__init__(f"{code} after {attempts} attempt(s): {message}")
        self.code, self.attempts = code, attempts


def call_with_retries(call: Callable[[], dict], *, max_attempts: int = 4, base: float = 0.5,
                      cap: float = 8.0, sleep: Callable[[float], None], rng: random.Random,
                      log: list | None = None) -> dict:
    """Run ``call()``; on a retryable ClientError wait (full jitter) and try again.

    ``sleep`` is a parameter so tests record the waits instead of waiting.
    ``log`` receives one ``(attempt, code, wait)`` tuple per failed attempt.
    """
    from botocore.exceptions import ClientError

    for attempt in range(1, max_attempts + 1):
        try:
            return call()
        except ClientError as err:
            code = err.response.get("Error", {}).get("Code", "Unknown")
            message = err.response.get("Error", {}).get("Message", "")
            if code not in RETRYABLE or attempt == max_attempts:
                if log is not None:
                    log.append((attempt, code, None))
                raise GaveUp(code, message, attempt) from err
            wait = wait_for("full_jitter", attempt - 1, base, cap, rng)
            if log is not None:
                log.append((attempt, code, wait))
            sleep(wait)
    raise AssertionError("unreachable")  # pragma: no cover


# ------------------------------------------------------------ the experiment
def simulate(strategy: str, clients: int, capacity: float, rate: float, base: float, cap: float,
             max_attempts: int, seed: int) -> dict:
    """``clients`` requests arrive at t = 0 at one bucket; each retries until served.

    Events are (time, tie-breaker, client, attempts so far). A served client
    leaves. A refused client schedules its next attempt after ``wait_for``.
    Returns total calls made, how many clients gave up, and when the last
    served client finished.
    """
    rng = random.Random(seed)
    bucket = TokenBucket(capacity=capacity, rate=rate)
    order = list(range(clients))
    rng.shuffle(order)                                    # who gets the first tokens is arbitrary
    events = [(0.0, i, c, 0) for i, c in enumerate(order)]
    heapq.heapify(events)
    counter = clients
    calls = gave_up = served = 0
    finish = 0.0
    per_second: dict[int, int] = {}
    while events:
        now, _, client, attempts = heapq.heappop(events)
        calls += 1
        per_second[int(now)] = per_second.get(int(now), 0) + 1
        if bucket.take(now):
            served += 1
            finish = max(finish, now)
            continue
        attempts += 1
        if attempts >= max_attempts:
            gave_up += 1
            continue
        wait = wait_for(strategy, attempts - 1, base, cap, rng)
        if strategy == "none":
            wait = 0.001                                  # an immediate retry still takes a moment
        counter += 1
        heapq.heappush(events, (now + wait, counter, client, attempts))
    return {"strategy": strategy, "seed": seed, "calls": calls, "served": served, "gave_up": gave_up,
            "finish_s": finish, "peak_calls_in_one_second": max(per_second.values())}


def summarise(rows: list[dict]) -> dict:
    def stats(key: str) -> dict:
        values = [r[key] for r in rows]
        return {"mean": statistics.fmean(values), "min": min(values), "max": max(values)}

    return {"strategy": rows[0]["strategy"], "seeds": len(rows), "calls": stats("calls"),
            "gave_up": stats("gave_up"), "finish_s": stats("finish_s"),
            "peak_calls_in_one_second": stats("peak_calls_in_one_second")}


def experiment(clients: int, capacity: float, rate: float, base: float, cap: float,
               max_attempts: int, seeds: int) -> list[dict]:
    return [summarise([simulate(s, clients, capacity, rate, base, cap, max_attempts, seed)
                       for seed in range(seeds)]) for s in STRATEGIES]


def table(summaries: list[dict], clients: int) -> str:
    lines = [f"{'strategy':<12} {'calls made':<18} {'gave up':<14} {'last served (s)':<22} {'peak calls/s':<12}"]
    for s in summaries:
        c, g, f, p = s["calls"], s["gave_up"], s["finish_s"], s["peak_calls_in_one_second"]
        calls = f"{c['mean']:.1f} ({c['min']}-{c['max']})"
        gave = f"{g['mean']:.1f} ({g['min']}-{g['max']})"
        last = f"{f['mean']:.2f} ({f['min']:.2f}-{f['max']:.2f})"
        lines.append(f"{s['strategy']:<12} {calls:<18} {gave:<14} {last:<22} {p['mean']:.1f}")
    lines.append(f"{clients} clients; each range is the minimum and maximum over the seeds")
    return "\n".join(lines)


def refuse_runs(path: Path) -> None:
    if (ROOT / "runs").resolve() in path.resolve().parents:
        raise SystemExit("refusing to write under runs/ (author evidence); write under work/")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clients", type=int, default=40)
    ap.add_argument("--capacity", type=float, default=5.0, help="bucket size (burst)")
    ap.add_argument("--rate", type=float, default=5.0, help="tokens refilled per second")
    ap.add_argument("--base", type=float, default=0.5)
    ap.add_argument("--cap", type=float, default=8.0)
    ap.add_argument("--max-attempts", type=int, default=6)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", required=True, help="JSON result file (under work/, never runs/)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    refuse_runs(out)
    summaries = experiment(a.clients, a.capacity, a.rate, a.base, a.cap, a.max_attempts, a.seeds)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"settings": vars(a), "summaries": summaries}, indent=1))
    print(f"bucket: capacity {a.capacity:g}, refill {a.rate:g}/s; base {a.base:g} s, cap {a.cap:g} s, "
          f"at most {a.max_attempts} attempts; {a.seeds} seeds")
    print(table(summaries, a.clients))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
