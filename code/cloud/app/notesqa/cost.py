"""cost.py -- what one thousand requests cost, from prices that are parameters.

Prices never live in code. ``load_prices`` reads two JSON files of dated example
prices (each entry names its unit and its official pricing page). ``estimate``
multiplies a workload by those prices with ``decimal.Decimal``, so the sums are
exact and can be checked by hand. No free tier is applied.

Importing this module has no side effects.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRICE_FILES = (HERE.parents[1] / "enterprise" / "prices_example_us_east_1_2026-12-08.json",
               HERE.parent / "prices_additions_us_east_1_2026-12-08.json")
MILLION = Decimal(1_000_000)


@dataclass(frozen=True)
class Workload:
    """What ONE request uses, on average. Every field is an assumption you must replace with a measurement."""
    input_tokens: int = 900              # system prompt + two notes + the question
    output_tokens: int = 250
    lambda_memory_mb: int = 512
    lambda_seconds: float = 1.8          # billed duration; almost all of it is waiting for the model
    dynamodb_read_units: float = 3.0     # one Query over ~20 KB of notes, eventually consistent, + one GetItem
    dynamodb_write_units: float = 2.0    # one ~2 KB answer item
    log_bytes: int = 1000                # one JSON line plus Lambda's START/END/REPORT lines
    async_fraction: float = 0.0          # share of requests that go through the queue and the worker
    sqs_requests_per_job: int = 3        # send, receive, delete


@dataclass(frozen=True)
class Line:
    name: str
    quantity: Decimal
    unit: str
    unit_price: Decimal
    usd: Decimal


def load_prices(paths=PRICE_FILES) -> dict[str, Decimal]:
    prices: dict[str, Decimal] = {}
    for path in paths:
        for key, entry in json.loads(Path(path).read_text()).items():
            if isinstance(entry, dict) and "value" in entry:
                if entry["value"] is None:
                    raise ValueError(f"{key} has no price: look it up at {entry.get('source')}")
                prices[key] = Decimal(str(entry["value"]))
    return prices


def estimate(w: Workload, prices: dict[str, Decimal], requests: int = 1000) -> list[Line]:
    """Cost lines for ``requests`` requests, largest first."""
    n = Decimal(requests)
    d = lambda x: Decimal(str(x))
    jobs = n * d(w.async_fraction)
    invocations = n + jobs                               # the worker is a second invocation
    gb_seconds = invocations * d(w.lambda_memory_mb) / Decimal(1024) * d(w.lambda_seconds)
    rows = [
        ("Bedrock output tokens", n * w.output_tokens, "tokens", prices["bedrock_output_per_million_tokens"] / MILLION),
        ("Bedrock input tokens", n * w.input_tokens, "tokens", prices["bedrock_input_per_million_tokens"] / MILLION),
        ("Lambda duration", gb_seconds, "GB-seconds", prices["lambda_per_gb_second"]),
        ("API Gateway HTTP API", n, "requests", prices["http_api_per_million_requests"] / MILLION),
        ("DynamoDB writes", (n + jobs * 2) * d(w.dynamodb_write_units), "write units",
         prices["dynamodb_per_million_write_units"] / MILLION),
        ("DynamoDB reads", invocations * d(w.dynamodb_read_units), "read units",
         prices["dynamodb_per_million_read_units"] / MILLION),
        ("CloudWatch Logs ingestion", invocations * w.log_bytes / Decimal(1024 ** 3), "GB", prices["logs_ingest_per_gb"]),
        ("Lambda requests", invocations, "requests", prices["lambda_per_million_requests"] / MILLION),
        ("SQS requests", jobs * w.sqs_requests_per_job, "requests",
         prices["sqs_standard_per_million_requests"] / MILLION),
    ]
    lines = [Line(name, Decimal(q), unit, price, Decimal(q) * price) for name, q, unit, price in rows]
    return sorted(lines, key=lambda line: -line.usd)


def total(lines: list[Line]) -> Decimal:
    return sum((line.usd for line in lines), Decimal(0))


def table(lines: list[Line]) -> str:
    """A plain-text table with each line's share of the total."""
    whole = total(lines)
    out = [f"{'line':<28}{'quantity':>14}  {'unit':<12}{'USD':>12}{'share':>8}"]
    for line in lines:
        share = (line.usd / whole * 100) if whole else Decimal(0)
        out.append(f"{line.name:<28}{float(line.quantity):>14,.4f}  {line.unit:<12}{float(line.usd):>12.6f}{float(share):>7.2f}%")
    out.append(f"{'total':<28}{'':>14}  {'':<12}{float(whole):>12.6f}{100:>7.2f}%")
    return "\n".join(out)
