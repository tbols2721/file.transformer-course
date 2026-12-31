"""Section 11: what one thousand requests cost, by hand and then in Python, from dated example prices."""
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # code/cloud/app, where the package lives
from notesqa import cost

prices = cost.load_prices()
for regional, global_rate in (("1.10", "1.00"), ("5.50", "5.00")):
    reduction = (Fraction(regional) - Fraction(global_rate)) / Fraction(regional)
    print(f"regional {regional} -> global {global_rate}: decrease {reduction} ≈ {float(reduction * 100):.2f}%")
series = 3 * 5 + 2 + 5
metric_month = Decimal("0.30")   # dated example from the lesson's CloudWatch price table
alarm_month = Decimal("0.10")
print(f"one deployment: {series} API metric series, published every hour: {series * metric_month:.2f} USD/month")
print(f"five alarms all month: {5 * alarm_month:.2f} USD; combined: {series * metric_month + 5 * alarm_month:.2f} USD")
print(f"no metric publications: {0 * metric_month:.2f} USD for custom metrics (alarms/storage separate)")
print()
w = cost.Workload()
print("dated example prices (us-east-1, read 2026-12-08, no free tier):")
for key in ("bedrock_input_per_million_tokens", "bedrock_output_per_million_tokens", "http_api_per_million_requests",
            "lambda_per_million_requests", "lambda_per_gb_second", "dynamodb_per_million_write_units",
            "dynamodb_per_million_read_units", "logs_ingest_per_gb", "sqs_standard_per_million_requests"):
    print(f"   {key:<36}{prices[key]}")

print()
print("by hand, for 1,000 requests:")
out_usd = Decimal(1000 * w.output_tokens) / 1_000_000 * prices["bedrock_output_per_million_tokens"]
in_usd = Decimal(1000 * w.input_tokens) / 1_000_000 * prices["bedrock_input_per_million_tokens"]
gb_s = Decimal(1000) * Decimal(w.lambda_memory_mb) / 1024 * Decimal(str(w.lambda_seconds))
print(f"   output tokens: 1000 x {w.output_tokens} = {1000 * w.output_tokens:,} tokens = 0.25 M x 5.50 = {out_usd} USD")
print(f"   input tokens : 1000 x {w.input_tokens} = {1000 * w.input_tokens:,} tokens = 0.90 M x 1.10 = {in_usd} USD")
print(f"   Lambda       : 1000 x (512/1024 GB) x 1.8 s = {gb_s} GB-s x 0.0000166667 = {gb_s * prices['lambda_per_gb_second']} USD")

print()
lines = cost.estimate(w, prices, requests=1000)
print(cost.table(lines))
tokens = sum(line.usd for line in lines if line.name.startswith("Bedrock"))
print(f"model tokens: {float(tokens / cost.total(lines) * 100):.2f}% of the total")
print(f"per request: {float(cost.total(lines) / 1000):.6f} USD   per 30-day month at 1,000 requests a day: "
      f"{float(cost.total(lines) * 30):.2f} USD")

print()
print("what changes the bill:")
variants = [("base case", w),
            ("30% of requests go through the queue", cost.Workload(async_fraction=0.3)),
            ("answers four times longer (1,000 tokens)", cost.Workload(output_tokens=1000, lambda_seconds=6.0)),
            ("five notes in the prompt instead of two", cost.Workload(input_tokens=2100)),
            ("Lambda memory 1,024 MB instead of 512", cost.Workload(lambda_memory_mb=1024))]
for label, variant in variants:
    print(f"   {label:<42}{float(cost.total(cost.estimate(variant, prices))):>9.4f} USD per 1,000")
