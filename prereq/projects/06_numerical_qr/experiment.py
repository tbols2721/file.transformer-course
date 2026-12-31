"""Execute the predeclared numerical QR protocol; preserve source-hashed evidence."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import numpy as np
import qr

HERE = Path(__file__).resolve().parent


def fixtures():
    return {
        "tall_hand": np.array([[1., 0.], [1., 1.], [1., 2.]]),
        "square": np.array([[3., 1.], [4., 2.]]),
        "wide": np.array([[1., 2., 3.], [4., 5., 7.]]),
        "dependent": np.array([[1., 2.], [2., 4.], [3., 6.]]),
        "zero": np.zeros((3, 2)),
        "tiny": np.diag([3., 4.]) * 1e-300,
        "huge": np.diag([3., 4.]) * 1e300,
        "near_positive_axis": np.array([[1.], [1e-12]]),
        "near_negative_axis": np.array([[-1.], [1e-12]]),
    }


def lauchli():
    return np.vstack([np.ones((1, 8)), 1e-8 * np.eye(8)])


def run():
    gates, observations = {}, {}

    def bound(name, actual, limit):
        actual = float(actual)
        gates[name] = {"actual": actual, "maximum": limit,
                       "passed": bool(np.isfinite(actual) and actual <= limit)}

    def yes(name, condition):
        gates[name] = {"actual": bool(condition), "expected": True, "passed": bool(condition)}

    for name, a in fixtures().items():
        observations[name] = {"shape": list(a.shape)}
        for method, factor in (("householder", qr.householder_qr), ("numpy", np.linalg.qr)):
            q, r = factor(a)
            metrics = qr.qr_metrics(a, q, r)
            observations[name][method] = metrics
            yes(f"{name}_{method}_shape", q.shape == (a.shape[0], min(a.shape)) and r.shape == (min(a.shape), a.shape[1]))
            for metric, value in metrics.items():
                bound(f"{name}_{method}_{metric}", value, 1e-13)
    a = fixtures()["tall_hand"]
    b = np.array([1., 2., 2.])
    x = qr.least_squares(a, b)
    reference = np.linalg.lstsq(a, b, rcond=None)[0]
    expected = np.array([7 / 6, 1 / 2])
    metrics = qr.ls_metrics(a, b, x)
    observations["hand_fit"] = {"x": x.tolist(), "numpy_x": reference.tolist(), **metrics}
    bound("hand_coefficients", np.max(np.abs(x - expected)), 1e-14)
    bound("hand_numpy_coefficients", np.max(np.abs(x - reference)), 1e-14)
    bound("hand_residual", np.max(np.abs(np.array(metrics["residual"]) - [-1 / 6, 1 / 3, -1 / 6])), 1e-14)
    bound("hand_stationarity", metrics["normalized_stationarity"], 1e-13)
    bound("hand_squared_error", abs(np.dot(metrics["residual"], metrics["residual"]) - 1 / 6), 1e-14)

    a = lauchli()
    observations["lauchli"] = {"shape": list(a.shape), "epsilon": 1e-8,
                               "numpy_condition_2": float(np.linalg.cond(a))}
    for method, factor in (("cgs", qr.gram_schmidt), ("mgs", lambda a: qr.gram_schmidt(a, modified=True)),
                           ("householder", qr.householder_qr), ("numpy", np.linalg.qr)):
        q, r = factor(a)
        metrics = qr.qr_metrics(a, q, r)
        observations["lauchli"][method] = metrics
        bound(f"lauchli_{method}_reconstruction", metrics["relative_reconstruction_fro"], 1e-13)
        if method in ("householder", "numpy"):
            bound(f"lauchli_{method}_orthogonality", metrics["orthogonality_fro"], 1e-13)
    yes("lauchli_exposes_cgs", observations["lauchli"]["cgs"]["orthogonality_fro"] > 1e-3)
    bound("lauchli_mgs_orthogonality", observations["lauchli"]["mgs"]["orthogonality_fro"], 1e-6)
    b = np.array([0., 1e-8, -1e-8, 0., 0., 0., 0., 0., 0.])
    x = qr.least_squares(a, b)
    reference = np.linalg.lstsq(a, b, rcond=None)[0]
    observations["lauchli_fit"] = {"x": x.tolist(), "numpy_x": reference.tolist(), **qr.ls_metrics(a, b, x)}
    bound("lauchli_coefficients", np.max(np.abs(x - [1., -1., 0., 0., 0., 0., 0., 0.])), 1e-6)
    bound("lauchli_numpy_coefficients", np.max(np.abs(x - reference)), 1e-6)

    for name in ("dependent", "wide"):
        a = fixtures()[name]
        try:
            qr.least_squares(a, np.ones(a.shape[0]))
        except ValueError as error:
            observations[f"{name}_ls_rejection"] = str(error)
            yes(f"{name}_ls_rejected", True)
        else:
            yes(f"{name}_ls_rejected", False)
    for name, scale in (("tiny", 1e-300), ("huge", 1e300)):
        x = qr.least_squares(fixtures()[name], np.array([3., 8.]) * scale)
        observations[f"{name}_fit"] = x.tolist()
        bound(f"{name}_fit_coefficients", np.max(np.abs(x - [1., 2.])), 1e-13)
    for label, a, expected in (("large", [3e200, 4e200], 5e200), ("small", [3e-300, 4e-300], 5e-300)):
        norm = qr.scaled_norm(np.array(a))
        observations[f"{label}_scaled_norm"] = norm
        bound(f"{label}_scaled_norm", abs(norm / expected - 1), 1e-14)

    try:
        qr.least_squares(np.diag([1e200, 1e190]), np.array([0., 1e-130]))
    except ValueError as error:
        observations["zero_scale_ratio_rejection"] = str(error)
        yes("zero_scale_ratio_rejected", True)
    else:
        yes("zero_scale_ratio_rejected", False)
    dynamic = np.diag([1e308, 1e-100])
    q, r = qr.householder_qr(dynamic)
    observations["global_underflow_limit"] = {"input_second_diagonal": 1e-100,
        "computed_second_diagonal": float(r[1, 1]), **qr.qr_metrics(dynamic, q, r)}

    a = fixtures()["tall_hand"]
    b = np.array([1., 2., 2.])
    q, r = qr.householder_qr(a)
    wrong_order = qr.qr_metrics(a, q[:, ::-1], r)["relative_reconstruction_fro"]
    wrong_x = np.linalg.solve(r, b[:2])
    wrong_error = float(np.max(np.abs(wrong_x - [7 / 6, 1 / 2])))
    with np.errstate(over="ignore"):
        naive_norm = float(np.sqrt(np.sum(np.array([3e200, 4e200]) ** 2)))
    controls = {
        "reconstruction_alone": {"orthogonality": observations["lauchli"]["cgs"]["orthogonality_fro"],
                                 "rejected": observations["lauchli"]["cgs"]["orthogonality_fro"] > 1e-13},
        "wrong_q_order": {"relative_reconstruction": wrong_order, "rejected": wrong_order > 1e-13},
        "missing_q_transpose": {"coefficient_error": wrong_error, "rejected": wrong_error > 1e-14},
        "naive_overflow_norm": {"wrong_was_nonfinite": not np.isfinite(naive_norm), "rejected": not np.isfinite(naive_norm)},
    }
    for control in controls.values():
        control["rejected"] = bool(control["rejected"])
    return {"schema_version": 1, "runtime": {"python": platform.python_version(), "numpy": np.__version__,
            "implementation": platform.python_implementation(), "system": platform.system(), "machine": platform.machine()},
            "source_sha256": {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                              for name in ("qr.py", "experiment.py", "test_qr.py", "PROTOCOL.md")},
            "gates": gates, "observations": observations, "negative_controls": controls,
            "passed": all(g["passed"] for g in gates.values()) and all(c["rejected"] for c in controls.values())}


def check_saved(actual, saved):
    if not actual["passed"]:
        raise ValueError("declared numerical gates or controls failed")
    if not isinstance(saved, dict):
        raise ValueError("saved evidence must be an object")
    for key in ("runtime", "source_sha256"):
        if actual[key] != saved.get(key):
            raise ValueError(f"saved {key} differs; inspect before replacing evidence")
    if actual != saved:
        raise ValueError("saved result differs despite matching runtime/source")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    actual = run()
    if args.check:
        try:
            check_saved(actual, json.loads((HERE / "results.json").read_text()))
        except (OSError, ValueError) as error:
            parser.exit(1, f"FAIL: {error}\n")
        print("PASS: numerical QR experiment and saved evidence match")
    else:
        print(json.dumps(actual, indent=2, allow_nan=False))
    return 0 if actual["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
