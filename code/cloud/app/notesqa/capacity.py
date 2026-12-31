"""capacity.py -- which limit a load reaches first, and a safe way to find out.

``concurrency`` is the documented Lambda formula. ``quota_tokens`` is what one
request takes from a model's tokens-per-minute quota, which counts output tokens
several times over (the burndown rate). ``first_limit`` compares a
planned load with the limits you pass in (read yours from Service Quotas; the
defaults here are a documented Lambda quota, this service's API route throttle, and
a PLACEHOLDER for the model's tokens-per-minute quota, which differs per
account and model). ``TokenBucket`` is a small model of rate limiting with a
burst allowance, used to plan a load test before running one.

Importing this module has no side effects.
"""
from __future__ import annotations

from dataclasses import dataclass


def concurrency(requests_per_second: float, average_seconds: float) -> float:
    """Concurrency = (average requests per second) * (average request duration in seconds)."""
    return requests_per_second * average_seconds


OUTPUT_BURNDOWN = 5     # Anthropic Claude models of version 4.7 and below: each output token counts 5 times


def quota_tokens(input_tokens: int, output_tokens: int, burndown: int = OUTPUT_BURNDOWN) -> int:
    """Tokens one request takes from a tokens-per-minute quota once it has finished:
    input + burndown x output. This is NOT the billed count (input + output); the
    quota and the bill count tokens differently. While the request runs, Bedrock
    holds input + max_tokens against the quota and settles to this figure at the end."""
    return input_tokens + burndown * output_tokens


@dataclass(frozen=True)
class Limits:
    lambda_concurrency: int = 1000           # documented default account quota per Region
    api_requests_per_second: int = 10        # this service's route throttle; lower than the account quota
    model_tokens_per_minute: int = 200_000   # PLACEHOLDER: read your own value in Service Quotas
    function_reserved_concurrency: int | None = None


def first_limit(rps: float, seconds_per_request: float, quota_tokens_per_request: int, limits: Limits = Limits()) -> list[dict]:
    """Each limit with the load's use of it, most used first. A ratio of 1.0 or more means throttling."""
    function_cap = limits.function_reserved_concurrency or limits.lambda_concurrency
    rows = [
        {"limit": "model tokens per minute", "use": rps * 60 * quota_tokens_per_request, "cap": limits.model_tokens_per_minute},
        {"limit": "Lambda concurrency", "use": concurrency(rps, seconds_per_request), "cap": function_cap},
        {"limit": "API Gateway requests per second", "use": rps, "cap": limits.api_requests_per_second},
    ]
    for row in rows:
        row["ratio"] = row["use"] / row["cap"]
    return sorted(rows, key=lambda row: -row["ratio"])


def max_rps(seconds_per_request: float, quota_tokens_per_request: int, limits: Limits = Limits()) -> tuple[float, str]:
    """The highest steady request rate under every limit, and the limit that sets it."""
    function_cap = limits.function_reserved_concurrency or limits.lambda_concurrency
    candidates = {
        "model tokens per minute": limits.model_tokens_per_minute / (60 * quota_tokens_per_request),
        "Lambda concurrency": function_cap / seconds_per_request,
        "API Gateway requests per second": float(limits.api_requests_per_second),
    }
    name = min(candidates, key=candidates.get)
    return candidates[name], name


class TokenBucket:
    """A bucket holds up to ``burst`` tokens and gains ``rate`` tokens per second.
    A request takes one token; with no token left it is throttled (HTTP 429)."""

    def __init__(self, rate: float, burst: float):
        self.rate, self.burst, self.tokens, self.clock = rate, burst, burst, 0.0

    def allow(self, now: float) -> bool:
        self.tokens = min(self.burst, self.tokens + (now - self.clock) * self.rate)
        self.clock = now
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True
        return False


def ramp(stages: list[tuple[float, float]], rate: float, burst: float) -> list[dict]:
    """Send evenly spaced requests through a token bucket. ``stages`` is [(requests per second, seconds), ...].
    Returns one row per stage with how many requests were accepted and how many were throttled."""
    bucket, now, rows = TokenBucket(rate, burst), 0.0, []
    for rps, seconds in stages:
        sent = int(round(rps * seconds))
        accepted = 0
        for i in range(sent):
            accepted += bucket.allow(now + i / rps)
        now += seconds
        rows.append({"rps": rps, "seconds": seconds, "sent": sent, "accepted": accepted, "throttled": sent - accepted})
    return rows
