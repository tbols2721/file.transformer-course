"""A reproducible, CPU-only first Python measurement (no files are written)."""
import argparse
import os
import platform
import statistics
import sys
from time import perf_counter

import numpy as np


def measure(size, repeats=5):
    """Return the median product time and a correctness witness."""
    if size < 1 or repeats < 1:
        raise ValueError("size and repeats must be positive")
    rng = np.random.default_rng(0)
    a = rng.standard_normal((size, size))  # (rows, shared dimension)
    b = rng.standard_normal((size, size))  # (shared dimension, columns)
    product = a @ b  # (rows, columns); warm the library before timing
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        product = a @ b  # (rows, columns)
        samples.append(perf_counter() - start)
    expected = float(np.dot(a[0], b[:, 0]))
    if not np.isclose(product[0, 0], expected):
        raise AssertionError("matrix product disagrees with a dot product")
    return statistics.median(samples), float(product[0, 0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[100])
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.sizes) < 1 or args.repeats < 1:
        parser.error("sizes and repeats must be positive")
    print(f"python={platform.python_version()} numpy={np.__version__}")
    print(f"executable={sys.executable}")
    print(f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'unset')}")
    print("size median_ms first_cell")
    for size in args.sizes:
        elapsed, witness = measure(size, args.repeats)
        print(f"{size} {elapsed * 1000:.6f} {witness:.6f}")


if __name__ == "__main__":
    main()
