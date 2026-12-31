"""cost_worksheet.py -- an itemised monthly cost estimate for the question-answering API.

Every unit price is a PARAMETER. Copy each one from the pricing page named next to it,
with the date you looked, into a JSON file shaped like ``prices_template.json``. The
worksheet multiplies; it never invents a price.

Deliberately conservative simplifications (each one stated, so you can remove it):
* free tiers are ignored (they expire or are shared across your whole account);
* every request is assumed to make ``model_calls_per_request`` Converse calls with the
  same average token counts;
* DynamoDB reads are eventually consistent GetItem calls (half a read request unit per
  4 KB) and writes are one PutItem (one write request unit per 1 KB);
* the month has 30 days.

    python code/cloud/enterprise/cost_worksheet.py --prices my_prices.json --requests-per-day 1000

Importing this module has no side effects.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent

PRICE_KEYS = {
    # key: (unit, where to look it up)
    "bedrock_input_per_million_tokens": ("USD per 1M input tokens", "https://aws.amazon.com/bedrock/pricing/"),
    "bedrock_output_per_million_tokens": ("USD per 1M output tokens", "https://aws.amazon.com/bedrock/pricing/"),
    "http_api_per_million_requests": ("USD per 1M requests", "https://aws.amazon.com/api-gateway/pricing/"),
    "lambda_per_million_requests": ("USD per 1M requests", "https://aws.amazon.com/lambda/pricing/"),
    "lambda_per_gb_second": ("USD per GB-second", "https://aws.amazon.com/lambda/pricing/"),
    "dynamodb_per_million_write_units": ("USD per 1M write request units", "https://aws.amazon.com/dynamodb/pricing/on-demand/"),
    "dynamodb_per_million_read_units": ("USD per 1M read request units", "https://aws.amazon.com/dynamodb/pricing/on-demand/"),
    "dynamodb_per_gb_month": ("USD per GB-month", "https://aws.amazon.com/dynamodb/pricing/on-demand/"),
    "logs_ingest_per_gb": ("USD per GB ingested", "https://aws.amazon.com/cloudwatch/pricing/"),
    "logs_storage_per_gb_month": ("USD per GB-month", "https://aws.amazon.com/cloudwatch/pricing/"),
    "alarm_per_month": ("USD per standard alarm metric per month", "https://aws.amazon.com/cloudwatch/pricing/"),
    "kms_key_per_month": ("USD per customer managed key per month", "https://aws.amazon.com/kms/pricing/"),
    "kms_per_10k_requests": ("USD per 10,000 requests", "https://aws.amazon.com/kms/pricing/"),
}


@dataclass
class Workload:
    requests_per_day: int = 1000
    model_calls_per_request: float = 1.3     # some turns use the tool: 2 calls
    input_tokens_per_call: int = 600         # system prompt + tool spec + history + question
    output_tokens_per_call: int = 150
    lambda_memory_mb: int = 256
    lambda_seconds_per_request: float = 2.5  # mostly waiting for the model
    item_kb: float = 3.0                     # stored conversation per session
    stored_gb: float = 0.1
    log_bytes_per_request: int = 1500        # one usage line + platform lines
    log_retention_months: float = 1.0
    alarms: int = 4
    kms_keys: int = 1
    kms_requests_per_request: float = 2.0    # DynamoDB read + write with a customer managed key
    days: int = 30


@dataclass
class Line:
    item: str
    quantity: Decimal
    unit: str
    unit_price: Decimal
    cost: Decimal


@dataclass
class Estimate:
    lines: list[Line] = field(default_factory=list)

    @property
    def total(self) -> Decimal:
        return sum((l.cost for l in self.lines), Decimal("0"))

    def table(self) -> str:
        rows = [f"{'item':<34}{'quantity':>16}  {'unit price':>14}  {'USD/month':>10}"]
        for l in self.lines:
            rows.append(f"{l.item:<34}{l.quantity:>16,.2f}  {format(l.unit_price, "f"):>14}  {l.cost:>10.2f}")
        rows.append(f"{'TOTAL':<34}{'':>16}  {'':>14}  {self.total:>10.2f}")
        return "\n".join(rows)


def load_prices(path: Path) -> dict[str, Decimal]:
    raw = json.loads(Path(path).read_text())
    prices = {}
    for key in PRICE_KEYS:
        entry = raw.get(key)
        value = entry.get("value") if isinstance(entry, dict) else entry
        if value is None:
            raise ValueError(f"fill in {key} ({PRICE_KEYS[key][0]}) from {PRICE_KEYS[key][1]}")
        prices[key] = Decimal(str(value))
    return prices


def _d(x) -> Decimal:
    return Decimal(str(x))


def estimate(w: Workload, p: dict[str, Decimal]) -> Estimate:
    req = _d(w.requests_per_day * w.days)
    calls = req * _d(w.model_calls_per_request)
    m = Decimal(1_000_000)
    gb_s = req * _d(w.lambda_seconds_per_request) * _d(w.lambda_memory_mb) / Decimal(1024)
    wru = req * _d(math.ceil(w.item_kb))                    # 1 WRU per 1 KB written
    rru = req * _d(math.ceil(w.item_kb / 4)) / Decimal(2)   # eventually consistent: 0.5 RRU per 4 KB
    log_gb = req * _d(w.log_bytes_per_request) / _d(1024 ** 3)
    rows = [
        ("Bedrock input tokens", calls * _d(w.input_tokens_per_call), "tokens",
         p["bedrock_input_per_million_tokens"] / m),
        ("Bedrock output tokens", calls * _d(w.output_tokens_per_call), "tokens",
         p["bedrock_output_per_million_tokens"] / m),
        ("API Gateway HTTP API requests", req, "requests", p["http_api_per_million_requests"] / m),
        ("Lambda requests", req, "requests", p["lambda_per_million_requests"] / m),
        ("Lambda compute", gb_s, "GB-seconds", p["lambda_per_gb_second"]),
        ("DynamoDB writes", wru, "WRU", p["dynamodb_per_million_write_units"] / m),
        ("DynamoDB reads", rru, "RRU", p["dynamodb_per_million_read_units"] / m),
        ("DynamoDB storage", _d(w.stored_gb), "GB-month", p["dynamodb_per_gb_month"]),
        ("CloudWatch Logs ingestion", log_gb, "GB", p["logs_ingest_per_gb"]),
        ("CloudWatch Logs storage", log_gb * _d(w.log_retention_months), "GB-month",
         p["logs_storage_per_gb_month"]),
        ("CloudWatch alarms", _d(w.alarms), "alarm-months", p["alarm_per_month"]),
        ("KMS customer managed key", _d(w.kms_keys), "key-months", p["kms_key_per_month"]),
        ("KMS requests", req * _d(w.kms_requests_per_request), "requests",
         p["kms_per_10k_requests"] / Decimal(10_000)),
    ]
    est = Estimate()
    for item, qty, unit, price in rows:
        cost = (qty * price).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
        est.lines.append(Line(item, qty, unit, price.normalize(), cost))
    return est


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prices", required=True, help="JSON file shaped like prices_template.json")
    ap.add_argument("--requests-per-day", type=int, default=1000)
    ap.add_argument("--input-tokens", type=int, default=600)
    ap.add_argument("--output-tokens", type=int, default=150)
    a = ap.parse_args()
    w = Workload(requests_per_day=a.requests_per_day, input_tokens_per_call=a.input_tokens,
                 output_tokens_per_call=a.output_tokens)
    print(estimate(w, load_prices(Path(a.prices))).table())
    return 0


if __name__ == "__main__":
    sys.exit(main())
