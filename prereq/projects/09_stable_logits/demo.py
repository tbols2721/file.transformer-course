"""Colocated CLI for the reviewed finite-logit helper; no cwd import assumption."""
import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np


def helper_module():
    filename = Path(__file__).resolve().with_name("stable_logits.py")
    spec = importlib.util.spec_from_file_location("course_stable_logits_demo", filename)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load colocated helper: {filename}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logits", default="0,1,2",
                        help="Comma-separated decimals, first rounded to float64; use --logits=... for negative entries")
    parser.add_argument("--target",
                        help="Nonnegative stored target values must sum exactly to one; default last-class one-hot")
    args = parser.parse_args()
    try:
        logits = np.array([float(x) for x in args.logits.split(",")], dtype=np.float64)
        target = (np.zeros(logits.size, dtype=np.float64) if args.target is None else
                  np.array([float(x) for x in args.target.split(",")], dtype=np.float64))
    except ValueError:
        parser.error("logits and target must be comma-separated decimal numbers")
    if args.target is None and target.size:
        target[-1] = 1.
    try:
        result = helper_module().cross_entropy(logits, target)
    except ValueError as error:
        parser.error(str(error))
    normal = result.normalization
    print("stable log probabilities", [f"{x:.6f}" for x in normal.log_probabilities])
    print("stable target loss", f"{result.value:.6f}")
    print("stored probability zeros", normal.probability_zero_count)
    print("finite target optimizer exists", result.finite_minimizer_exists)
    print("optimizer flag describes target support, not these logits' stationarity")


if __name__ == "__main__":
    main()
