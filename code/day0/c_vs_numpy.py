"""CPU-only ctypes lesson and matched C/NumPy benchmark; no GPU imports.

Run from the repository root with its .venv/bin/python. Set thread limits
before starting Python. Outputs and compiled libraries stay in work/day0/c.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work/day0/c"


def build_library(level: str, output: Path) -> Path:
    if level not in ("O0", "O2", "O3"):
        raise ValueError("optimization must be O0, O2, or O3")
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["gcc", "-std=c11", f"-{level}", "-Wall", "-Wextra",
                    "-shared", "-fPIC", str(ROOT / "code/day0/matmul.c"),
                    "-o", str(output)], check=True, timeout=30)
    return output


def load_matmul(path: Path):
    library = ctypes.CDLL(str(path.resolve()))
    pointer = ctypes.POINTER(ctypes.c_float)
    library.matmul.argtypes = [pointer, pointer, pointer, ctypes.c_size_t]
    library.matmul.restype = ctypes.c_int
    return library.matmul


def call_matmul(function, a: np.ndarray, b: np.ndarray, out: np.ndarray) -> None:
    arrays = (a, b, out)
    if any(x.dtype != np.float32 or x.ndim != 2 or
           not x.flags.c_contiguous for x in arrays):
        raise ValueError("all arrays must be C-contiguous float32 matrices")
    if (a.shape[0] == 0 or a.shape[0] != a.shape[1] or
            b.shape != a.shape or out.shape != a.shape):
        raise ValueError("all arrays must have the same nonempty square shape")
    if not out.flags.writeable:
        raise ValueError("output must be writable")
    if np.shares_memory(out, a) or np.shares_memory(out, b):
        raise ValueError("output must not overlap either input")
    pointer = ctypes.POINTER(ctypes.c_float)
    code = function(*(x.ctypes.data_as(pointer) for x in arrays), a.shape[0])
    if code != 0:
        raise RuntimeError(f"C matmul returned {code}")


def measure(function, repeats: int) -> list[float]:
    function()  # Warm-up excluded, same for both methods.
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append(time.perf_counter() - start)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--optimizations", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.n <= 512 or not 1 <= args.repeats <= 10:
        parser.error("n must be 1..512 and repeats 1..10")
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    a = rng.uniform(-1, 1, (args.n, args.n)).astype(np.float32)
    b = rng.uniform(-1, 1, (args.n, args.n)).astype(np.float32)
    expected = np.empty_like(a)
    out = np.empty_like(a)
    numpy_samples = measure(lambda: np.matmul(a, b, out=expected), args.repeats)
    numpy_median = statistics.median(numpy_samples)
    levels = ["O0", "O2", "O3"] if args.optimizations else ["O2"]
    record = {"host": platform.node(), "machine": platform.machine(),
              "numpy": np.__version__, "n": args.n, "seed": 0,
              "repeats": args.repeats, "dtype": "float32",
              "threads": {key: os.environ.get(key) for key in
                          ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
              "numpy_seconds": numpy_samples, "c": {}}
    print(f"host={record['host']} machine={record['machine']} numpy={np.__version__}")
    print(f"n={args.n} dtype=float32 seed=0 repeats={args.repeats} warmup=1")
    print(f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')} "
          f"OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS')}")
    print(f"NumPy median={numpy_median*1000:.3f} ms")
    for level in levels:
        filename = "matmul.so" if level == "O2" else f"matmul_{level}.so"
        function = load_matmul(build_library(level, OUT / filename))
        samples = measure(lambda: call_matmul(function, a, b, out), args.repeats)
        error = float(np.max(np.abs(out - expected)))
        np.testing.assert_allclose(out, expected, rtol=2e-4, atol=1e-4)
        median = statistics.median(samples)
        record["c"][level] = {"seconds": samples, "max_abs_error": error,
                               "ratio_to_numpy": median / numpy_median}
        print(f"C -{level} median={median*1000:.3f} ms "
              f"range={min(samples)*1000:.3f}..{max(samples)*1000:.3f} ms "
              f"C/NumPy={median/numpy_median:.1f}x max_abs_error={error:.3e} PASS")
    path = OUT / ("optimizations.json" if args.optimizations else "comparison.json")
    path.write_text(json.dumps(record, indent=2) + "\n")
    print(f"saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
