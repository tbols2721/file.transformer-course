# A monthly cost estimator. Every unit price is a PARAMETER with its source
# and the date it was read. Prices change: look each one up again yourself.
LAMBDA_PAGE = "https://aws.amazon.com/lambda/pricing/"
VPC_PAGE = "https://aws.amazon.com/vpc/pricing/"
PRICES = {   # dated examples read on 2026-12-08 from the official pages above
    "lambda_requests": {"usd_per_unit": 0.20 / 1_000_000, "free_units": 1_000_000,
                        "source": LAMBDA_PAGE, "read": "2026-12-08",
                        "note": "US East (N. Virginia), x86, worked example on the page"},
    "lambda_gb_seconds": {"usd_per_unit": 0.0000166667, "free_units": 400_000,
                          "source": LAMBDA_PAGE, "read": "2026-12-08",
                          "note": "US East (N. Virginia), x86, worked example on the page"},
    "nat_gateway_hours": {"usd_per_unit": 0.045, "source": VPC_PAGE, "read": "2026-12-08",
                          "note": "US East (Ohio) example on the page"},
    "nat_gateway_gb": {"usd_per_unit": 0.045, "source": VPC_PAGE, "read": "2026-12-08",
                       "note": "US East (Ohio) example on the page"},
    "public_ipv4_hours": {"usd_per_unit": 0.005, "source": VPC_PAGE, "read": "2026-12-08",
                          "note": "in-use public IPv4 address"},
    "s3_standard_gb_months": {"usd_per_unit": None,      # not read: look it up
                              "source": "https://aws.amazon.com/s3/pricing/"},
}


def lambda_gb_seconds(requests, avg_seconds, memory_mb):
    """Duration is billed in GB-seconds: requests x seconds x memory in GB."""
    return requests * avg_seconds * (memory_mb / 1024)


def estimate(usage, prices):
    """Return (lines, missing): one priced line per usage item, plus the
    names of usage items whose price you have not filled in yet."""
    lines, missing = [], []
    for name, quantity in usage.items():
        price = prices.get(name, {}).get("usd_per_unit")
        if price is None:
            missing.append(name)
            continue
        billable = max(0.0, quantity - prices[name].get("free_units", 0))
        lines.append((name, quantity, billable, billable * price))
    return lines, missing


HOURS = 730                               # 24 * 365 / 12, rounded
usage = {
    "lambda_requests": 2_000_000,
    "lambda_gb_seconds": lambda_gb_seconds(2_000_000, avg_seconds=0.3, memory_mb=512),
    "nat_gateway_hours": HOURS,
    "nat_gateway_gb": 50,
    "public_ipv4_hours": HOURS,
    "s3_standard_gb_months": 20,
}
lines, missing = estimate(usage, PRICES)
total = sum(cost for *_, cost in lines)
print(f"{'item':<20} {'usage':>12} {'billable':>12} {'USD':>8}")
for name, quantity, billable, cost in sorted(lines, key=lambda line: -line[3]):
    print(f"{name:<20} {quantity:>12,.0f} {billable:>12,.0f} {cost:>8.2f}")
print(f"{'total (priced items)':<46} {total:>8.2f}")
print("not priced yet, look up:", missing)
largest = max(lines, key=lambda line: line[3])
print(f"largest line: {largest[0]} = {100 * largest[3] / total:.0f}% of the priced total")
