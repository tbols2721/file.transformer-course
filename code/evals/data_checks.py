"""Chapter 61: hand-written schema, leakage and distribution checks."""

import hashlib
import math
import re
import numpy as np
import pandas as pd


def normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def audit(rows, training):
    frame = pd.DataFrame(rows)
    required = {"id", "text", "slice"}
    if not required <= set(frame.columns) or frame.empty:
        raise ValueError("nonempty id/text/slice table required")
    if frame[list(required)].isna().any().any():
        raise ValueError("null required field")
    if any(not isinstance(v, str) or not v.strip() for k in required for v in frame[k]):
        raise ValueError("nonempty strings required")
    if frame.id.duplicated().any():
        raise ValueError("duplicate ID")
    frame["normalized"] = frame.text.map(normalized)
    if (frame.normalized == "").any():
        raise ValueError("empty normalized text")
    train = {normalized(t) for t in training}
    return {
        "n": len(frame),
        "duplicates": int(frame.normalized.duplicated().sum()),
        "leaks": sorted(frame.loc[frame.normalized.isin(train), "id"].tolist()),
        "slices": {str(k): int(v) for k, v in frame["slice"].value_counts().items()},
        "text_hashes": [hashlib.sha256(t.encode()).hexdigest() for t in frame.text],
    }


def psi(reference, current, edges, smoothing=0.5):
    a, b = np.asarray(reference, dtype=float), np.asarray(current, dtype=float)
    edges = np.asarray(edges, dtype=float)
    if not a.size or not b.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("finite nonempty samples required")
    if (
        len(edges) < 3
        or not np.all(np.diff(edges) > 0)
        or edges[0] != -np.inf
        or edges[-1] != np.inf
        or smoothing <= 0
    ):
        raise ValueError("increasing exhaustive bins and positive smoothing required")
    ac, bc = np.histogram(a, edges)[0], np.histogram(b, edges)[0]
    p, q = (
        (ac + smoothing) / (len(a) + smoothing * len(ac)),
        (bc + smoothing) / (len(b) + smoothing * len(bc)),
    )
    return {
        "reference_counts": ac.tolist(),
        "current_counts": bc.tolist(),
        "p": p.tolist(),
        "q": q.tolist(),
        "psi": float(np.sum((q - p) * np.log(q / p))),
    }


def ks_distance(a, b):
    a, b = np.sort(a), np.sort(b)
    if not len(a) or not len(b) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("finite nonempty samples required")
    support = np.unique(np.concatenate([a, b]))
    return float(
        np.max(
            np.abs(
                np.searchsorted(a, support, side="right") / len(a)
                - np.searchsorted(b, support, side="right") / len(b)
            )
        )
    )


def sequential(values, threshold, alpha=0.05):
    """Anytime-valid via alpha spending and Hoeffding; independent bounded draws."""
    if not 0 < alpha < 1 or not 0 <= threshold <= 1:
        raise ValueError("invalid sequential policy")
    total = 0.0
    trace = []
    for n, value in enumerate(values, 1):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("scores must be in [0,1]")
        total += value
        alpha_n = alpha / (n * (n + 1))
        radius = math.sqrt(math.log(2 / alpha_n) / (2 * n))
        low, high = max(0, total / n - radius), min(1, total / n + radius)
        decision = (
            "PASS" if low >= threshold else "FAIL" if high < threshold else "CONTINUE"
        )
        trace.append(
            {
                "n": n,
                "mean": total / n,
                "low": low,
                "high": high,
                "alpha_n": alpha_n,
                "decision": decision,
            }
        )
        if decision != "CONTINUE":
            break
    if not trace:
        raise ValueError("empty stream")
    return {"last": trace[-1], "trace": trace}
