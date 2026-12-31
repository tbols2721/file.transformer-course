"""cost.py -- what a Bedrock call is billed for, as a worksheet.

A call is billed per token, in up to four kinds, each with its own price:
input tokens, output tokens, cache-read tokens and cache-write tokens.

    cost = sum over kinds of  tokens / 1,000,000 x price per 1,000,000 tokens

Prices are NEVER constants in this file. They are read from a JSON file that
records, for every number, the unit, the source and the date it was read
(``prices_example_2026-12-08.json`` is a dated example). Look the current
prices up yourself before you rely on a total.

    python code/cloud/bedrock/cost.py --calls-per-day 2000 --input 1800 --output 250

Importing this module has no side effects.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXAMPLE_PRICES = HERE / "prices_example_2026-12-08.json"
MILLION = Decimal(1_000_000)
KINDS = ("input", "output", "cache_read", "cache_write")


@dataclass(frozen=True)
class Prices:
    """USD per 1,000,000 tokens for one model and routing type, with where they came from."""

    label: str
    input: Decimal
    output: Decimal
    cache_read: Decimal
    cache_write: Decimal
    source: str
    looked_up_on: str


def load_prices(path: Path = EXAMPLE_PRICES, key: str | None = None) -> Prices:
    """Read one price set from a JSON file; ``key`` picks the entry (default: the file's default)."""
    raw = json.loads(Path(path).read_text())
    undated = [k for k in ("source", "looked_up_on") if not raw.get(k)]
    if undated:
        raise ValueError(f"{Path(path).name}: a price file must say where and when its numbers "
                         f"were read; missing {undated}")
    key = key or raw["default"]
    entry = raw["models"][key]
    missing = [k for k in KINDS if entry.get(f"{k}_per_million_usd") in (None, "")]
    if missing:
        raise ValueError(f"{path.name}: fill in {missing} for {key!r} from {raw['source']}")
    return Prices(label=entry["label"], source=raw["source"], looked_up_on=raw["looked_up_on"],
                  **{k: Decimal(str(entry[f"{k}_per_million_usd"])) for k in KINDS})


def _d(x) -> Decimal:
    return x if isinstance(x, Decimal) else Decimal(str(x))


def call_cost(prices: Prices, input_tokens=0, output_tokens=0, cache_read_tokens=0,
              cache_write_tokens=0) -> dict[str, Decimal]:
    """Cost of one call, split by token kind, in USD (exact Decimal arithmetic)."""
    parts = {
        "input": _d(input_tokens) * prices.input / MILLION,
        "output": _d(output_tokens) * prices.output / MILLION,
        "cache_read": _d(cache_read_tokens) * prices.cache_read / MILLION,
        "cache_write": _d(cache_write_tokens) * prices.cache_write / MILLION,
    }
    parts["total"] = sum(parts.values(), Decimal(0))
    return parts


def usage_cost(prices: Prices, usage: dict) -> Decimal:
    """Cost from a Converse ``usage`` object (or a sum of them)."""
    return call_cost(prices, usage.get("inputTokens", 0), usage.get("outputTokens", 0),
                     usage.get("cacheReadInputTokens", 0), usage.get("cacheWriteInputTokens", 0))["total"]


def money(x: Decimal, places: str = "0.01") -> str:
    return str(_d(x).quantize(Decimal(places), rounding=ROUND_HALF_UP))


def monthly(prices: Prices, calls_per_day: int, input_tokens: int, output_tokens: int,
            days: int = 30) -> dict[str, Decimal]:
    """A month of identical calls, no caching."""
    one = call_cost(prices, input_tokens, output_tokens)
    calls = Decimal(calls_per_day * days)
    return {"calls": calls, "input": one["input"] * calls, "output": one["output"] * calls,
            "total": one["total"] * calls}


def cached_prefix_cost(prices: Prices, prefix_tokens: int, calls: int, writes: int = 1) -> dict[str, Decimal]:
    """Cost of a shared prefix sent on ``calls`` calls, with and without prompt caching.

    ``writes`` calls write the prefix to the cache (the first call, and each call
    that arrives after the entry expired); the other calls read it.
    """
    if not 1 <= writes <= calls:
        raise ValueError("writes must be between 1 and calls")
    without = _d(prefix_tokens) * calls * prices.input / MILLION
    with_cache = (_d(prefix_tokens) * writes * prices.cache_write
                  + _d(prefix_tokens) * (calls - writes) * prices.cache_read) / MILLION
    return {"without_cache": without, "with_cache": with_cache, "saving": without - with_cache}


def cache_break_even_calls(prices: Prices) -> int:
    """Smallest number of calls (one write, the rest reads) at which caching is cheaper.

    Without: n x input.  With: write + (n - 1) x read.  Cheaper when
    n > (write - read) / (input - read).
    """
    if prices.cache_read >= prices.input:
        raise ValueError("a cache read is not cheaper than normal input at these prices")
    n = 1
    while prices.cache_write + (n - 1) * prices.cache_read >= n * prices.input:
        n += 1
    return n


def worksheet(prices: Prices, calls_per_day: int, input_tokens: int, output_tokens: int,
              cached_prefix_tokens: int = 0, cache_writes_per_day: int = 0, days: int = 30) -> str:
    """The printed worksheet: quantity x unit price = cost, one line per token kind."""
    calls = calls_per_day * days
    if cached_prefix_tokens:
        writes = cache_writes_per_day * days
        rows = [("input (not cached)", (input_tokens - cached_prefix_tokens) * calls, prices.input),
                ("cache write", cached_prefix_tokens * writes, prices.cache_write),
                ("cache read", cached_prefix_tokens * (calls - writes), prices.cache_read),
                ("output", output_tokens * calls, prices.output)]
    else:
        rows = [("input", input_tokens * calls, prices.input), ("output", output_tokens * calls, prices.output)]
    lines = [f"{prices.label}; prices read {prices.looked_up_on}; {calls_per_day:,} calls/day x {days} days = {calls:,} calls",
             f"{'token kind':<20}{'tokens':>16}{'USD per 1M':>12}{'USD':>12}"]
    total = Decimal(0)
    for name, tokens, price in rows:
        cost = _d(tokens) * price / MILLION
        total += cost
        lines.append(f"{name:<20}{tokens:>16,}{str(price):>12}{money(cost):>12}")
    lines.append(f"{'TOTAL':<20}{'':>16}{'':>12}{money(total):>12}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prices", default=str(EXAMPLE_PRICES))
    ap.add_argument("--model", default=None, help="key in the prices file (default: the file's default)")
    ap.add_argument("--calls-per-day", type=int, default=2000)
    ap.add_argument("--input", type=int, default=1800, help="input tokens per call")
    ap.add_argument("--output", type=int, default=250, help="output tokens per call")
    ap.add_argument("--cached-prefix", type=int, default=0, help="input tokens per call that sit before a cachePoint")
    ap.add_argument("--cache-writes-per-day", type=int, default=0)
    a = ap.parse_args(argv)
    prices = load_prices(Path(a.prices), a.model)
    print(worksheet(prices, a.calls_per_day, a.input, a.output, a.cached_prefix, a.cache_writes_per_day))
    return 0


if __name__ == "__main__":
    sys.exit(main())
