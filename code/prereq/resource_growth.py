# Provenance: OpenAI Astra and Sol-6.1, ~/file.oai on DGX Spark, 2026-10-03..06.
# Source: prereq/projects/02_resource_growth/analyze.py
# Source SHA-256: 6037b695c7b3ecacb0f311c05e597628678dc8b5ddec72bd8400d065dc74fedc
# Integration: see code/prereq/README.md; original retained unchanged.
"""Exact toy resource counts, not timings or neural-network capacity estimates."""

import argparse
import json


def nonnegative_integer(value):
    if type(value) is not int or value < 0:
        raise ValueError("expected a nonnegative integer")
    return value


def counts(n):
    """One visit per item, ordered pair, unordered pair, or subset."""
    nonnegative_integer(n)
    return {"n": n, "linear": n, "ordered_pairs": n * n,
            "unordered_pairs": n * (n - 1) // 2, "subsets": 2**n}


def first_exceeding(budget, model):
    """Least n>=0 whose integer count exceeds budget; caller chooses the model."""
    nonnegative_integer(budget)
    if model not in ("linear", "ordered_pairs", "unordered_pairs", "subsets"):
        raise ValueError("unknown resource model")
    n = 0
    while counts(n)[model] <= budget:
        n += 1
    return n


def report():
    return {
        "scope": "exact operation counts for four toy enumeration rules",
        "rows": [counts(n) for n in (0, 1, 2, 4, 8, 16)],
        "budget": 100,
        "first_n_exceeding_budget": {
            name: first_exceeding(100, name)
            for name in ("linear", "ordered_pairs", "unordered_pairs", "subsets")
        },
        "units": "one counted visit per modeled object; not seconds or bytes",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(report(), indent=2))


if __name__ == "__main__":
    main()
