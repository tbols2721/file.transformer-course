"""Compare already-built integer list and NumPy array sums on CPU."""
import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np


def measure(n=1_000_000, repeats=7):
    if n < 1 or repeats < 1:
        raise ValueError("n and repeats must be positive")
    values = list(range(n))
    array = np.arange(n, dtype=np.int64)  # (n,)
    expected = n * (n - 1) // 2
    if expected > np.iinfo(np.int64).max:
        raise ValueError("sum would overflow int64")
    operations = {"list": lambda: sum(values), "numpy": lambda: int(array.sum())}
    for operation in operations.values():
        if operation() != expected:
            raise AssertionError("warmup sum differs from exact integer formula")
    samples = {name: [] for name in operations}
    for repeat in range(repeats):
        names = list(operations) if repeat % 2 == 0 else list(reversed(operations))
        for name in names:
            start = time.perf_counter()
            answer = operations[name]()
            elapsed = time.perf_counter() - start
            if answer != expected:
                raise AssertionError("timed sum differs from exact integer formula")
            samples[name].append(elapsed)
    return {"n": n, "repeats": repeats, "sum": expected, "samples_seconds": samples,
            "median_seconds": {name: statistics.median(times) for name, times in samples.items()},
            "python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(),
            "hostname": platform.node(), "dtype": str(array.dtype), "construction_timed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1_000_000)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("work/day0/python_sum.json"))
    args = parser.parse_args()
    # Permit only this primer's output area, including symlink resolution.
    root = Path("work/day0").resolve()
    if not args.output.resolve().is_relative_to(root):
        parser.error("output must be inside work/day0")
    result = measure(args.n, args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"host={result['hostname']} machine={result['machine']} Python={result['python']} NumPy={result['numpy']}")
    print(f"n={result['n']} repeats={result['repeats']} sum={result['sum']} dtype={result['dtype']}")
    for name, seconds in result["median_seconds"].items():
        print(f"{name} median_seconds={seconds:.6f}")
    print(f"list/numpy ratio={result['median_seconds']['list'] / result['median_seconds']['numpy']:.2f}")
    print(f"saved {args.output.as_posix()}")

if __name__ == "__main__":
    main()
