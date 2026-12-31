"""Principal recording candidate: REVIEW REQUIRED; importing performs no study.

No principal inventory is executed by --plan. --write/--check require an
independent approval receipt binding every candidate hash. --write exclusively
creates a new record; --check recomputes and compares the entire observation,
without writing. Neither mode searches inputs, retries, or tunes tolerances.
"""
import argparse
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import sys
from contextlib import redirect_stdout
from types import ModuleType
import numpy as np

BASE = Path(__file__).resolve().parent
FILES = ("svd.py", "test_svd_development.py", "fixtures.py", "PROTOCOL.md", "experiment.py")
DEFAULTS = {"correlation_tol": 1e-12, "max_rotations": 10000,
            "recovery_rtol": 1e-10, "truncate_rtol": None}
CASE_IDS = (
    "rational_rotation", "bidiagonal_hand", "tall_axis", "wide_axis",
    "single_column", "single_row", "distinct_diagonal", "repeated_diagonal",
    "zero_modes", "zero_tall", "zero_wide", "exact_dependent_sparse",
    "moderate_tall", "moderate_wide", "moderate_square", "clustered_diagonal",
    "rational_conditioned", "weak_diagonal", "deliberate_truncation", "cap_zero",
    "zero_rounded_gram", "cap_zero_truncated", "global_scaling_loss",
    "singular_restoration_overflow",
)
SUCCESS = ("expected_acceptance", "raw_success", "shapes_finiteness",
           "reconstruction_budget", "both_orthogonalities", "both_invariants",
           "raw_drop_metadata", "numpy_raw_reference", "independent_ownership",
           "zero_completion_accounting")
FAILURE = ("accepted_false", "raw_false", "expected_reason_counter",
           "finite_shaped_candidate", "all_raw_scales_retained",
           "no_silent_positive_erasure", "invariant", "ownership")
REJECTION = ("value_error", "unchanged_input")
SUPPLEMENT = (
    "hand/exact_fraction", "hand/B_magnitudes", "hand/offband_zeros",
    "hand/left_orthogonality", "hand/right_orthogonality", "hand/reconstruction",
    "hand/positive_zero", "hand/negative_zero", "hand/zero_identity",
    "rotation/tcs", "rotation/C", "rotation/sorted_norms", "rotation/invariant",
    "raw_wide/truthful_stopping", "raw_wide/correlation_obstruction",
    "wrong/omit_left", "wrong/omit_right", "wrong/inplace", "wrong/unpaired_sort",
    "wrong/cap_zero_acceptance", "wrong/absolute_gram_acceptance",
)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def source_hashes():
    return {name: hashlib.sha256((BASE / name).read_bytes()).hexdigest() for name in FILES}


def load_local(name, approved_hash):
    # Read-only replay must not create import caches even without a CLI -B flag.
    sys.dont_write_bytecode = True
    path = BASE / (name + ".py")
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != approved_hash:
        raise ValueError("source snapshot differs from approved hash: " + name)
    module = ModuleType("project07_recording_" + name)
    module.__file__ = str(path)
    # Execute exactly the checked bytes rather than reopening through a loader.
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def pack(value):
    """Lossless stored float/array encoding, including unexpected nonfinite data."""
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "f":
            entries = [{"decimal": repr(float(x)), "hex": float(x).hex()} for x in value.flat]
        else:
            entries = [pack(x.item()) for x in value.flat]
        return {"array_dtype": str(value.dtype), "shape": list(value.shape), "row_major": entries}
    if isinstance(value, (float, np.floating)):
        return {"decimal": repr(float(value)), "hex": float(value).hex()}
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, Fraction):
        return {"fraction": str(value)}
    if isinstance(value, dict):
        return {str(k): pack(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [pack(v) for v in value]
    if value is None or isinstance(value, str):
        return value
    raise TypeError("unsupported observation type: " + str(type(value)))


def input_record(a):
    body = {"shape": list(a.shape), "row_major_hex": [float(x).hex() for x in a.flat]}
    return {"array": pack(a), "hex_sha256": digest(body)}


def norm(a):
    """Independent scaled Frobenius norm for finite fixture-level gate checks."""
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        return math.inf
    scale = float(np.max(np.abs(a))) if a.size else 0.
    return 0. if scale == 0 else scale * float(np.linalg.norm((a / scale).ravel()))


def close(a, b, atol=1e-13):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all() and bool(np.all(np.abs(a - b) <= atol))


def arrays(value):
    if isinstance(value, np.ndarray):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from arrays(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from arrays(child)


def owned(result, a, before):
    return np.array_equal(a, before) and all(v.flags.owndata and not np.shares_memory(a, v) for v in arrays(result))


def observe(call):
    try:
        return call(), None
    except Exception as error:
        # Retain every failure, including unexpected exceptions; never rerun it.
        return None, {"type": type(error).__name__, "message": str(error)}


def gate(identifier, check):
    value, error = observe(check)
    return {"id": identifier, "passed": bool(value) if error is None else False,
            "evaluation_error": error}


def outcome_for(name):
    if name in CASE_IDS[19:22]:
        return "raw_nonconverged"
    if name in CASE_IDS[22:]:
        return "range_rejection"
    return "accepted"


def attempt_id(name, method, full):
    return name + "/" + method + "/" + ("full" if full else "thin")


def plan():
    """Static inventory only; does not load fixtures or call numerical code."""
    attempt_ids, groups = [], []
    for name in CASE_IDS:
        outcome = outcome_for(name)
        kinds = SUCCESS if outcome == "accepted" else FAILURE if outcome == "raw_nonconverged" else REJECTION
        for method in ("svd", "svd_direct"):
            for full in (False, True):
                identifier = attempt_id(name, method, full)
                attempt_ids.append(identifier)
                groups.extend(identifier + "/" + kind for kind in kinds)
    groups.extend(SUPPLEMENT)
    for name, kinds in (("weak_diagonal", ("weak_relative",)),
                        ("rational_conditioned", ("weak_ideal_relative", "weak_reference_relative")),
                        ("repeated_diagonal", ("repeated_projectors",))):
        for method in ("svd", "svd_direct"):
            for full in (False, True):
                groups.extend(attempt_id(name, method, full) + "/" + kind for kind in kinds)
    assert len(CASE_IDS) == 24 and len(attempt_ids) == 96 and len(groups) == 909
    assert len(set(groups)) == len(groups)
    return {"case_ids": list(CASE_IDS), "attempt_ids": attempt_ids, "gate_ids": groups,
            "source_sha256": source_hashes(), "settings": pack(DEFAULTS)}


def shape_finite(r, a, full):
    m, n = a.shape; p = min(m, n)
    return (r["U"].shape == (m, m if full else p)
            and r["Vt"].shape == (n if full else p, n)
            and r["singular_values"].shape == (p,)
            and all(np.isfinite(v).all() for v in arrays(r)))


def measurements(r, a, reference):
    p = min(a.shape)
    scale = float(np.max(np.abs(a)))
    normalized = a / scale if scale else a.copy()
    denominator = norm(normalized)
    singulars = r["singular_values"] / scale if scale else r["singular_values"]
    residual = norm(normalized - (r["U"][:, :p] * singulars) @ r["Vt"][:p, :])
    discarded = r["discarded_columns_scaled"]
    omission = norm(discarded) / denominator if denominator else norm(discarded)
    raw = r["raw_scales_sorted"] / scale if scale else r["raw_scales_sorted"]
    ref = reference / scale if scale else reference
    discrepancy = np.abs(raw - ref)
    allowance = 1e-12 + 1e-10 * np.maximum(np.abs(raw), np.abs(ref))
    reduction = r["reduction"]
    reduction_error = (norm(normalized - reduction["U_left"] @ reduction["B"] @ reduction["V_right"].T)
                       / denominator if reduction is not None and denominator else 0.)
    work = reduction["B"] if reduction is not None else normalized
    jacobi_input = work.T if a.shape[0] < a.shape[1] else work
    jacobi_denominator = norm(jacobi_input)
    jacobi_residual = norm(r["jacobi"]["C"] - jacobi_input @ r["jacobi"]["V"])
    return {"reconstruction_relative": residual / denominator if denominator else residual,
            "discarded_relative": omission,
            "U_orthogonality": norm(r["U"].T @ r["U"] - np.eye(r["U"].shape[1])),
            "V_orthogonality": norm(r["Vt"] @ r["Vt"].T - np.eye(r["Vt"].shape[0])),
            "jacobi_invariant_relative": jacobi_residual / jacobi_denominator if jacobi_denominator else jacobi_residual,
            "reduction_reconstruction_relative": reduction_error,
            "raw_reference_discrepancy_scaled": discrepancy, "raw_reference_allowance_scaled": allowance}


def metadata_consistent(r, settings):
    raw = r["raw_scales"]; order = r["sort_indices"]; p = len(raw)
    sorted_raw = raw[order]
    positive = sorted_raw > 0
    cutoff = settings["truncate_rtol"]
    ref = float(sorted_raw[0])
    dropped = np.array([bool(x > 0 and cutoff is not None and
                            Fraction(float(x)) <= Fraction(ref) * Fraction(float(cutoff)))
                        for x in sorted_raw], dtype=bool)
    returned = sorted_raw.copy(); returned[dropped] = 0.
    return (order.shape == (p,) and np.array_equal(np.sort(order), np.arange(p))
            and np.array_equal(order, np.argsort(-raw, kind="stable"))
            and np.array_equal(r["raw_scales_sorted"], sorted_raw)
            and np.array_equal(r["singular_values"], returned)
            and np.array_equal(r["discarded_indices"], order[dropped])
            and np.array_equal(r["retained_indices"], order[positive & ~dropped])
            and np.array_equal(r["represented_zero_indices"], order[~positive])
            and np.array_equal(r["discarded_raw_scales"], sorted_raw[dropped])
            and r["discarded_columns_scaled"].shape[1] == int(np.sum(dropped))
            and r["truncation_reference_raw_scale"] == ref
            and r["truncate_rtol"] == cutoff
            and close(r["discarded_columns_fro_scaled"], norm(r["discarded_columns_scaled"]))
            and close(r["discarded_columns_fro"], norm(r["discarded_columns_scaled"]) * r["input_scale"])
            and bool(np.all(raw >= 0)) and np.isfinite(raw).all())


def raw_truth(r, settings):
    raw = r["jacobi"]
    correlation = raw["diagnostics"]["max_normalized_correlation"]
    success = math.isfinite(correlation) and correlation <= settings["correlation_tol"]
    reasons = {"zero_matrix", "no_pair", "correlation_tolerance"} if success else {
        "rotation_cap", "zero_rounded_gram_pivot", "zero_locally_scaled_gram_pivot", "unchanged_columns_stagnation"}
    return (type(r["raw_jacobi_converged"]) is bool and type(raw["converged"]) is bool
            and r["raw_jacobi_converged"] == raw["converged"] == success
            and raw["reason"] in reasons
            and type(raw["rotations"]) is int and 0 <= raw["rotations"] <= settings["max_rotations"]
            and len(raw["history"]) == raw["rotations"]
            and [item["rotation"] for item in raw["history"]] == list(range(1, raw["rotations"] + 1)))


def reported_acceptance(r, settings, a):
    d, p = r["diagnostics"], min(a.shape)
    m, n = a.shape; full = settings["full_matrices"]; budget = settings["recovery_rtol"]
    actual = {"raw_jacobi_converged": r["raw_jacobi_converged"],
              "completion": r["completion"]["success"],
              "reconstruction": d["relative_reconstruction_fro"] <= d["permitted_reconstruction_error"],
              "U_orthogonality": d["U_orthogonality_fro"] <= budget,
              "V_orthogonality": d["V_orthogonality_fro"] <= budget,
              "jacobi_invariant": r["jacobi"]["diagnostics"]["relative_invariant_fro"] <= budget,
              "reduction_reconstruction": d["reduction_reconstruction_fro"] <= budget,
              "finite_factors": np.isfinite(r["U"]).all() and np.isfinite(r["Vt"]).all(),
              "shapes": r["U"].shape == (m, m if full else p) and r["Vt"].shape == (n if full else p, n)}
    return (type(r["accepted"]) is bool and set(r["gates"]) == set(actual)
            and all(isinstance(v, (bool, np.bool_)) for v in r["gates"].values())
            and all(r["gates"][key] == value for key, value in actual.items())
            and r["accepted"] == all(r["gates"].values())
            and r["gates"]["raw_jacobi_converged"] == r["raw_jacobi_converged"]
            and r["gates"]["completion"] == r["completion"]["success"])


def attempt(case, method, full, implementation, emit=lambda *_: None):
    name, a = case["name"], case["A"].copy()
    before = a.copy(); settings = dict(DEFAULTS, **case["settings"], full_matrices=full)
    identifier = attempt_id(name, method, full)
    declared_input = input_record(a)
    emit("attempt_start", {"id": identifier, "input": declared_input,
                           "settings": settings, "settings_sha256": digest(pack(settings))})
    r, error = observe(lambda: getattr(implementation, method)(a, **settings))
    emit("attempt_return", {"id": identifier, "result": r, "error": error,
                            "postcall_input": input_record(a)})
    reference, reference_error = (None, None)
    measured, measurement_error = (None, None)
    if r is not None:
        reference, reference_error = observe(lambda: np.linalg.svd(before, full_matrices=full, compute_uv=False))
        if reference is not None:
            measured, measurement_error = observe(lambda: measurements(r, before, reference))
    invariants = lambda: (measured["jacobi_invariant_relative"] <= 1e-10
                          and measured["reduction_reconstruction_relative"] <= 1e-10
                          and r["jacobi"]["diagnostics"]["relative_invariant_fro"] <= 1e-10
                          and r["diagnostics"]["reduction_reconstruction_fro"] <= 1e-10)
    consistent = lambda: metadata_consistent(r, settings)
    completion = lambda: (r["completion"]["success"] is True
                           and r["completion"]["unfilled_slot"] is None
                           and len(r["completion"]["records"]) == len(r["represented_zero_indices"]) + len(r["discarded_indices"])
                               + ((max(before.shape) - min(before.shape)) if full else 0))
    if case["expected"] == "accepted":
        checks = [lambda: error is None and r["accepted"] is True and reported_acceptance(r, settings, before)
                          and all(r["gates"].values()),
                  lambda: r["raw_jacobi_converged"] is True and raw_truth(r, settings),
                  lambda: shape_finite(r, before, full),
                  lambda: math.isfinite(measured["reconstruction_relative"])
                          and measured["reconstruction_relative"] <= settings["recovery_rtol"] + measured["discarded_relative"]
                          and math.isfinite(r["diagnostics"]["permitted_reconstruction_error"])
                          and r["diagnostics"]["permitted_reconstruction_error"] == settings["recovery_rtol"] + r["diagnostics"]["discarded_relative_fro"],
                  lambda: measured["U_orthogonality"] <= 1e-10 and measured["V_orthogonality"] <= 1e-10,
                  invariants, consistent,
                  lambda: np.isfinite(measured["raw_reference_discrepancy_scaled"]).all()
                          and np.isfinite(measured["raw_reference_allowance_scaled"]).all()
                          and bool(np.all(measured["raw_reference_discrepancy_scaled"] <= measured["raw_reference_allowance_scaled"])),
                  lambda: owned(r, a, before), completion]
        kinds = SUCCESS
    elif case["expected"] == "raw_nonconverged":
        reason = "zero_rounded_gram_pivot" if name == "zero_rounded_gram" else "rotation_cap"
        checks = [lambda: r["accepted"] is False and reported_acceptance(r, settings, before),
                  lambda: r["raw_jacobi_converged"] is False and raw_truth(r, settings),
                  lambda: r["jacobi"]["reason"] == reason and r["jacobi"]["rotations"] == 0,
                  lambda: shape_finite(r, before, full),
                  lambda: r["raw_scales"].shape == (min(before.shape),)
                          and r["jacobi"]["raw_norms"].shape == (min(before.shape),)
                          and np.isfinite(r["raw_scales"]).all(),
                  consistent, invariants, lambda: owned(r, a, before)]
        kinds = FAILURE
    else:
        checks = [lambda: error is not None and error["type"] == "ValueError"
                          and ("range loss" in error["message"] if name == "global_scaling_loss"
                               else any(word in error["message"] for word in ("restoration", "range", "nonfinite"))),
                  lambda: np.array_equal(a, before)]
        kinds = REJECTION
    groups = [gate(identifier + "/" + kind, check) for kind, check in zip(kinds, checks)]
    return {"id": identifier, "case": name, "method": method, "expected": case["expected"],
            "precall_input": declared_input, "postcall_input": input_record(a),
            "settings": settings, "settings_sha256": digest(pack(settings)), "result": r, "error": error, "reference": reference,
            "reference_error": reference_error, "measurements": measured,
            "measurement_error": measurement_error, "gates": groups}


def supplementary(implementation, attempts, emit=lambda *_: None):
    """Fixed 37 gates, including actually executed wrong computations."""
    observed, groups = {}, []
    def record(key, call):
        result, error = observe(call)
        observed[key] = {"result": result, "error": error}
        emit("supplement_observation", {"id": key, **observed[key]})
        return result
    def add(key, check):
        group = gate(key, check)
        groups.append(group)
        emit("supplement_gate", group)
    f = Fraction
    mm = lambda a, b: [[sum(a[i][k] * b[k][j] for k in range(len(b)))
                        for j in range(len(b[0]))] for i in range(len(a))]
    a_exact = [[f(3), f(0), f(5)], [f(4), f(5), f(0)], [f(0), f(0), f(5)]]
    h1 = [[f(-3, 5), f(-4, 5), f(0)], [f(-4, 5), f(3, 5), f(0)], [f(0), f(0), f(1)]]
    k1 = [[f(1), f(0), f(0)], [f(0), f(-4, 5), f(-3, 5)], [f(0), f(-3, 5), f(4, 5)]]
    h2 = [[f(1), f(0), f(0)], [f(0), f(0), f(1)], [f(0), f(1), f(0)]]
    k2 = [[f(1), f(0), f(0)], [f(0), f(1), f(0)], [f(0), f(0), f(-1)]]
    exact = record("exact_hand", lambda: mm(mm(mm(k2, h2), mm(h1, a_exact)), mm(k1, k2)))
    add("hand/exact_fraction", lambda: mm(mm(h1, a_exact), k1)[1][1] == 0
        and exact == [[-5, 5, 0], [0, -3, -4], [0, 0, -5]])
    a = np.array([[3., 0., 5.], [4., 5., 0.], [0., 0., 5.]])
    hand = record("float_hand", lambda: implementation.bidiagonalize(a))
    add("hand/B_magnitudes", lambda: close(np.abs(hand["B"]), [[5., 5., 0.], [0., 3., 4.], [0., 0., 5.]]))
    add("hand/offband_zeros", lambda: all(hand["B"][i, j] == 0 for i in range(3) for j in range(3) if j not in (i, i + 1)))
    add("hand/left_orthogonality", lambda: norm(hand["U_left"].T @ hand["U_left"] - np.eye(3)) <= 1e-13)
    add("hand/right_orthogonality", lambda: norm(hand["V_right"].T @ hand["V_right"] - np.eye(3)) <= 1e-13)
    add("hand/reconstruction", lambda: norm(a - hand["U_left"] @ hand["B"] @ hand["V_right"].T) <= 1e-13)
    plus = record("reflector_pluszero", lambda: implementation._reflector(np.array([0., -3.])))
    minus = record("reflector_minuszero", lambda: implementation._reflector(np.array([-0., -3.])))
    zero = record("reflector_zero", lambda: implementation._reflector(np.zeros(2)))
    add("hand/positive_zero", lambda: plus[1] == -3 and close((np.eye(2) - 2*np.outer(plus[0], plus[0])) @ [0., -3.], [-3., 0.]))
    add("hand/negative_zero", lambda: minus[1] == 3 and close((np.eye(2) - 2*np.outer(minus[0], minus[0])) @ [-0., -3.], [3., 0.]))
    add("hand/zero_identity", lambda: zero == (None, 0.))
    a_col, b_col = np.array([3., -12/5]), np.array([4., 9/5])
    matrix = np.column_stack((a_col, b_col))
    rotation = record("rational_rotation", lambda: implementation.jacobi_rotation(a_col, b_col))
    raw = record("rational_columns", lambda: implementation.jacobi_columns(matrix))
    add("rotation/tcs", lambda: close([rotation["t"], rotation["c"], rotation["s"]], [.75, .8, .6]))
    add("rotation/C", lambda: close(np.column_stack((rotation["a"], rotation["b"])), [[0., 5.], [-3., 0.]]))
    add("rotation/sorted_norms", lambda: raw["converged"] is True and raw["rotations"] == 1 and close(np.sort(raw["raw_norms"])[::-1], [5., 3.]))
    add("rotation/invariant", lambda: norm(raw["C"] - matrix @ raw["V"]) / norm(matrix) <= 1e-13)
    wide = record("raw_wide", lambda: implementation.jacobi_columns(np.array([[1., 0., 1.], [0., 1., 1.]]), max_rotations=10))
    add("raw_wide/truthful_stopping", lambda: wide["raw_norms"].size == 3
        and wide["converged"] == (wide["diagnostics"]["max_normalized_correlation"] <= 1e-12)
        and len(wide["history"]) == wide["rotations"] <= 10
        and wide["reason"] in ({"correlation_tolerance"} if wide["converged"] else
            {"rotation_cap", "zero_rounded_gram_pivot", "zero_locally_scaled_gram_pivot", "unchanged_columns_stagnation"}))
    add("raw_wide/correlation_obstruction", lambda: (np.all(wide["raw_norms"] > 0)
        and wide["diagnostics"]["max_normalized_correlation"] >= .5-1e-13)
        or (np.any(wide["raw_norms"] == 0) and len(wide["raw_norms"]) == 3))
    wrong_left = record("wrong_omit_left", lambda: hand["B"] @ hand["V_right"].T)
    wrong_right = record("wrong_omit_right", lambda: hand["U_left"] @ hand["B"])
    add("wrong/omit_left", lambda: norm(a - wrong_left) > 1e-13)
    add("wrong/omit_right", lambda: norm(a - wrong_right) > 1e-13)
    def inplace():
        new_a = .8*a_col - .6*b_col
        new_b = .6*new_a + .8*b_col
        c = np.column_stack((new_a, new_b)); j = np.array([[.8, .6], [-.6, .8]])
        return {"C": c, "invariant_error": norm(c - matrix @ j), "offdiag": abs(float(new_a @ new_b))}
    wrong_inplace = record("wrong_inplace", inplace)
    add("wrong/inplace", lambda: wrong_inplace["invariant_error"] > 1e-13 or wrong_inplace["offdiag"] > 1e-13)
    wrong_sort = record("wrong_sort", lambda: ((raw["C"] / raw["raw_norms"]) * np.sort(raw["raw_norms"])[::-1]) @ raw["V"].T)
    add("wrong/unpaired_sort", lambda: norm(matrix - wrong_sort) > 1e-13)
    cap = record("wrong_cap_acceptance", lambda: implementation.jacobi_columns(np.array([[1., 1.], [0., 1.]]), max_rotations=0))
    cap_wrong_flag = record("wrong_cap_flag", lambda: cap["diagnostics"]["relative_invariant_fro"] <= 1e-10)
    add("wrong/cap_zero_acceptance", lambda: cap_wrong_flag is True and cap["converged"] is False
        and cap["diagnostics"]["max_normalized_correlation"] > 1e-12)
    weak_a = np.array([[1., 0., 0.], [0., 1e-200, 1e-200], [0., 0., 1e-200]])
    absolute = record("wrong_absolute_gram_acceptance", lambda: implementation.jacobi_columns(weak_a))
    absolute_wrong_flag = record("wrong_absolute_flag", lambda: absolute["diagnostics"]["gram_offdiag_fro_scaled"] <= 1e-12)
    add("wrong/absolute_gram_acceptance", lambda: absolute_wrong_flag is True
        and absolute["diagnostics"]["gram_offdiag_fro_scaled"] == 0
        and absolute["diagnostics"]["max_normalized_correlation"] > 1e-12 and absolute["converged"] is False)
    for name, kinds in (("weak_diagonal", ("weak_relative",)),
                        ("rational_conditioned", ("weak_ideal_relative", "weak_reference_relative")),
                        ("repeated_diagonal", ("repeated_projectors",))):
        for method in ("svd", "svd_direct"):
            for full in (False, True):
                identifier = attempt_id(name, method, full)
                entry = attempts[identifier]
                r, ref = entry["result"], entry["reference"]
                if name == "weak_diagonal":
                    add(identifier + "/weak_relative", lambda r=r: r["singular_values"][-1] > 0
                        and math.isfinite(float(r["singular_values"][-1] / 1e-200 - 1))
                        and abs(float(r["singular_values"][-1] / 1e-200 - 1)) <= 1e-13)
                elif name == "rational_conditioned":
                    add(identifier + "/weak_ideal_relative", lambda r=r: r["singular_values"][-1] > 0
                        and math.isfinite(float(r["singular_values"][-1] / 1e-8 - 1))
                        and abs(float(r["singular_values"][-1] / 1e-8 - 1)) <= 1e-6)
                    add(identifier + "/weak_reference_relative", lambda r=r, ref=ref: ref[-1] > 0
                        and math.isfinite(float(r["singular_values"][-1] / ref[-1] - 1))
                        and abs(float(r["singular_values"][-1] / ref[-1] - 1)) <= 1e-6)
                else:
                    add(identifier + "/repeated_projectors", lambda r=r: norm(r["U"][:, :2] @ r["U"][:, :2].T - np.diag([1., 1., 0.])) <= 1e-10
                        and norm(r["Vt"][:2, :].T @ r["Vt"][:2, :] - np.diag([1., 1., 0.])) <= 1e-10)
    assert len(groups) == 37
    return {"observations": observed, "gates": groups}


def runtime():
    config = io.StringIO()
    with redirect_stdout(config):
        np.show_config()
    return {"python": sys.version, "implementation": platform.python_implementation(),
            "numpy": np.__version__, "platform": platform.platform(), "machine": platform.machine(),
            "byteorder": sys.byteorder, "numpy_configuration": config.getvalue()}


def preflight(receipt):
    """Workflow guard: compare approved source AND complete plan before imports."""
    declared = plan()
    if receipt["approved_source_sha256"] != declared["source_sha256"]:
        raise ValueError("approved source mapping differs before fixture import/decomposition")
    if receipt["approved_plan_sha256"] != digest(declared):
        raise ValueError("approved plan mapping differs before fixture import/decomposition")
    return declared


def collect(receipt, emit=lambda *_: None):
    """Execute reviewed inventory once, preserving observations incrementally."""
    declared = preflight(receipt)
    emit("preflight", declared)
    # Both modules execute the exact checked snapshots. This is an explicit
    # reviewed-workflow guard, not a claim about hostile concurrent processes.
    implementation = load_local("svd", declared["source_sha256"]["svd.py"])
    fixtures = load_local("fixtures", declared["source_sha256"]["fixtures.py"])
    cases = fixtures.principal_cases()
    if [case["name"] for case in cases] != list(CASE_IDS):
        raise ValueError("fixture inventory differs from predeclared IDs/order")
    if any(case["expected"] != outcome_for(case["name"]) for case in cases):
        raise ValueError("fixture expected outcomes differ from predeclared contract")
    entries, inputs = [], []
    for case in cases:
        # Keep a private declared baseline. Numerical methods receive a fresh
        # writable copy for EVERY attempt, never this or the fixture array.
        case = dict(case, A=case["A"].copy())
        case["A"].setflags(write=False)
        declared_input = {"id": case["name"], "expected": case["expected"], "settings_overrides": pack(case["settings"]),
                          **input_record(case["A"])}
        inputs.append(declared_input)
        emit("declared_input", declared_input)
        for method in ("svd", "svd_direct"):
            for full in (False, True):
                entry = attempt(case, method, full, implementation, emit)
                entries.append(entry)
                emit("attempt_complete", entry)
    supplements = supplementary(implementation, {entry["id"]: entry for entry in entries}, emit)
    groups = [group for entry in entries for group in entry["gates"]] + supplements["gates"]
    if [group["id"] for group in groups] != declared["gate_ids"]:
        raise ValueError("actual named gate inventory differs from static predeclared plan")
    # Detect source mutations during execution, rather than sealing a mixed run.
    if source_hashes() != declared["source_sha256"]:
        raise ValueError("candidate source changed during observation")
    environment = runtime()
    return {"schema": "project07-observation-v1", "plan": declared, "runtime": environment,
            "runtime_sha256": digest(environment), "plan_sha256": digest(declared),
            "inputs": inputs, "attempts": pack(entries), "supplementary": pack(supplements),
            "counts": {"cases": len(cases), "attempts": len(entries), "groups": len(groups),
                       "passed_groups": sum(group["passed"] for group in groups)},
            "all_gates_passed": all(group["passed"] for group in groups)}


def approval(path):
    """Parse structured reviewer approval; preflight checks mappings immediately."""
    data = path.read_bytes()
    approved = json.loads(data)
    required = {"schema", "decision", "approved_source_sha256", "approved_plan_sha256"}
    if (type(approved) is not dict or set(approved) != required
            or approved["schema"] != "project07-prestudy-approval-v1"
            or approved["decision"] != "principal_execution_approved"
            or type(approved["approved_source_sha256"]) is not dict
            or set(approved["approved_source_sha256"]) != set(FILES)):
        raise ValueError("invalid structured independent approval receipt")
    hashes = list(approved["approved_source_sha256"].values()) + [approved["approved_plan_sha256"]]
    if any(type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value) for value in hashes):
        raise ValueError("approval must contain exact lowercase SHA-256 source/plan mappings")
    return {**approved, "path": str(path.resolve()), "sha256": hashlib.sha256(data).hexdigest()}


class Journal:
    """Append-only exclusive output; each complete observation is flushed/fsynced."""
    def __init__(self, stream):
        self.stream, self.sequence, self.previous = stream, 0, None
        self.completed_attempt_ids = []

    def emit(self, event, payload):
        body = {"sequence": self.sequence, "previous_sha256": self.previous,
                "event": event, "data": pack(payload)}
        sealed = {**body, "sha256": digest(body)}
        self.stream.write(canonical(sealed).decode("utf-8") + "\n")
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.sequence += 1
        self.previous = sealed["sha256"]
        if event == "attempt_complete":
            self.completed_attempt_ids.append(payload["id"])


def read_record(path):
    """Validate preserved journal and complete record before read-only replay."""
    lines = path.read_text(encoding="utf-8").splitlines()
    events, previous = [], None
    for sequence, line in enumerate(lines):
        event = json.loads(line)
        if set(event) != {"sequence", "previous_sha256", "event", "data", "sha256"}:
            raise ValueError("journal event schema differs")
        body = {key: value for key, value in event.items() if key != "sha256"}
        if event["sequence"] != sequence or event["previous_sha256"] != previous or digest(body) != event["sha256"]:
            raise ValueError("journal sequence/hash differs")
        previous = event["sha256"]
        events.append(event)
    if not events or events[0]["event"] != "run_header" or events[-1]["event"] != "run_complete":
        raise ValueError("incomplete/failed journal retained; no complete record available for replay")
    record = events[-1]["data"]
    if set(record) != {"schema", "created_utc", "approval", "observation", "observation_sha256"} or record["schema"] != "project07-record-v2":
        raise ValueError("record schema/keys differ")
    if events[0]["data"] != {key: record[key] for key in ("schema", "created_utc", "approval")}:
        raise ValueError("journal header differs from final record")
    observation = record["observation"]
    allowed = {"run_header", "preflight", "declared_input", "attempt_start", "attempt_return",
               "attempt_complete", "supplement_observation", "supplement_gate", "run_complete"}
    if any(event["event"] not in allowed for event in events):
        raise ValueError("unexpected event in complete journal")
    if sum(event["event"] == "run_header" for event in events) != 1 or sum(event["event"] == "run_complete" for event in events) != 1:
        raise ValueError("journal header/completion count differs")
    if [event["data"] for event in events if event["event"] == "preflight"] != [observation["plan"]]:
        raise ValueError("preserved preflight differs from final observation")
    if [event["data"] for event in events if event["event"] == "attempt_complete"] != observation["attempts"]:
        raise ValueError("preserved attempts differ from final observation")
    if [event["data"] for event in events if event["event"] == "declared_input"] != observation["inputs"]:
        raise ValueError("preserved inputs differ from final observation")
    if [event["data"] for event in events if event["event"] == "supplement_gate"] != observation["supplementary"]["gates"]:
        raise ValueError("preserved supplementary gates differ from final observation")
    starts = [{"id": entry["id"], "input": entry["precall_input"], "settings": entry["settings"],
               "settings_sha256": entry["settings_sha256"]} for entry in observation["attempts"]]
    returns = [{"id": entry["id"], "result": entry["result"], "error": entry["error"],
                "postcall_input": entry["postcall_input"]} for entry in observation["attempts"]]
    if [event["data"] for event in events if event["event"] == "attempt_start"] != starts:
        raise ValueError("preserved pre-call inputs/settings differ from final observation")
    if [event["data"] for event in events if event["event"] == "attempt_return"] != returns:
        raise ValueError("preserved immediate method returns differ from final observation")
    raw_supplements = [{"id": key, **value} for key, value in observation["supplementary"]["observations"].items()]
    actual_supplements = [event["data"] for event in events if event["event"] == "supplement_observation"]
    if {value["id"]: value for value in actual_supplements} != {value["id"]: value for value in raw_supplements} or len(actual_supplements) != len(raw_supplements):
        raise ValueError("preserved supplementary observations differ from final observation")
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true", help="static IDs/counts/hashes only; no inventory construction or decomposition")
    mode.add_argument("--write", type=Path, help="exclusive first recording, never overwrite existing output")
    mode.add_argument("--check", type=Path, help="read-only full observation replay; never writes any artifact")
    parser.add_argument("--approval", type=Path, help="independent explicit five-file approval receipt, required for execution")
    args = parser.parse_args(argv)
    if args.plan:
        print(json.dumps(plan(), indent=2, sort_keys=True))
        return 0
    if args.approval is None:
        parser.error("principal execution requires --approval with independent five-file clearance")
    receipt = approval(args.approval)
    # Repeat inside collect, immediately before executing checked snapshots.
    preflight(receipt)
    if args.write:
        # Exclusive opening occurs before collecting, so existing evidence stops
        # the command before any principal attempt. Failed gates are still saved.
        with args.write.open("x", encoding="utf-8") as stream:
            journal = Journal(stream)
            header = {"schema": "project07-record-v2", "created_utc": datetime.now(timezone.utc).isoformat(), "approval": receipt}
            journal.emit("run_header", header)
            try:
                observation = collect(receipt, journal.emit)
                record = {**header, "observation": observation, "observation_sha256": digest(observation)}
                journal.emit("run_complete", record)
            except BaseException as error:
                failure_sources, failure_source_error = observe(source_hashes)
                journal.emit("run_failure", {"type": type(error).__name__, "message": str(error),
                    "completed_attempt_ids": journal.completed_attempt_ids,
                    "source_sha256_at_failure": failure_sources, "source_hash_error": failure_source_error})
                raise
        print("Recorded", observation["counts"], "all_gates_passed=", observation["all_gates_passed"])
        return 0 if observation["all_gates_passed"] else 1
    record = read_record(args.check)
    datetime.fromisoformat(record["created_utc"])
    if record["approval"] != receipt or digest(record["observation"]) != record["observation_sha256"]:
        raise ValueError("approval receipt or observation digest differs")
    observation = collect(receipt)
    if canonical(observation) != canonical(record["observation"]):
        raise ValueError("entire observed record differs on replay; original evidence remains untouched")
    print("Exact observation replay matched;", observation["counts"], "all_gates_passed=", observation["all_gates_passed"])
    return 0 if observation["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
