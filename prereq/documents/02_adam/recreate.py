"""Execute the fixed Adam mechanism recreation and deterministic local studies."""

import argparse
from decimal import Decimal, localcontext
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import platform
import sys
import unittest

import numpy as np

from adam import Adam, number


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIELDS = ("m", "v", "mhat", "vhat", "update", "theta")
HAND = {"initial": [1., -2., 3.], "alpha": .1, "beta1": .5, "beta2": .5, "epsilon": .5,
        "gradients": [[2., -1., 0.], [-1., 2., 0.], [.5, -.5, 0.]]}
MIXED = {"initial": [.5, -.25, 1.], "alpha": .001, "beta1": .9, "beta2": .999, "epsilon": 1e-8,
         "gradients": [[1e-9, -2., 0.], [4., -.5, 3.], [0., 2., -3.], [-1., 0., 1e-9]]}
QUADRATIC_STEPS = (1, 2, 10, 73, 200)
DENSE_STEPS = (1, 2, 10, 100, 211, 500)
SEEDS = (0, 1, 2)
ATOL, RTOL = 1e-10, 1e-8


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


array_ad = _load(ROOT / "research/neural_networks/array_autodiff/experiment.py", "adam_array_ad_reference")
references = array_ad.ref


def comparison(actual, expected):
    if (type(actual) is not list or type(expected) is not list or not actual or len(actual) != len(expected)):
        raise ValueError("comparison requires equal nonempty coordinate lists")
    actual, expected = [number(v) for v in actual], [number(v) for v in expected]
    errors = [number(abs(a - b)) for a, b in zip(actual, expected)]
    bounds = [number(ATOL + RTOL * max(abs(a), abs(b))) for a, b in zip(actual, expected)]
    scaled = [number(e / b) for e, b in zip(errors, bounds)]
    return {"coordinates": len(actual), "max_absolute_error": max(errors),
            "max_scaled_error": max(scaled), "worst_scaled_coordinate": max(range(len(scaled)), key=scaled.__getitem__),
            "passed": all(e <= 1 for e in scaled)}


def serial(step):
    return {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in step.items()}


class DecimalOracle:
    """80-digit indexed moments rebuilt from weighted history, without recurrence."""

    def __init__(self, initial, alpha=.001, beta1=.9, beta2=.999, epsilon=1e-8):
        self.theta = [Decimal(str(v)) for v in initial]
        self.alpha, self.beta1, self.beta2, self.epsilon = map(lambda v: Decimal(str(v)), (alpha, beta1, beta2, epsilon))
        self.history = []

    def step(self, gradient):
        with localcontext() as context:
            context.prec = 80
            self.history.append([Decimal(str(value)) for value in gradient])
            t = len(self.history)
            power = lambda beta, n: Decimal(1) if n == 0 else beta ** n
            m, v = [], []
            for coordinate in range(len(self.theta)):
                m.append((1 - self.beta1) * sum(power(self.beta1, t - 1 - i) * g[coordinate]
                                               for i, g in enumerate(self.history)))
                v.append((1 - self.beta2) * sum(power(self.beta2, t - 1 - i) * g[coordinate] ** 2
                                               for i, g in enumerate(self.history)))
            mhat = [value / (1 - self.beta1 ** t) for value in m]
            vhat = [value / (1 - self.beta2 ** t) for value in v]
            update = [self.alpha * a / (b.sqrt() + self.epsilon) for a, b in zip(mhat, vhat)]
            self.theta = [p - d for p, d in zip(self.theta, update)]
            return {"m": m, "v": v, "mhat": mhat, "vhat": vhat, "update": update, "theta": list(self.theta)}


def decimal_comparisons(actual, expected):
    return {key: comparison(actual[key], [float(v) for v in expected[key]]) for key in FIELDS}


def decimal_strings(expected):
    return {key: [str(v) for v in values] for key, values in expected.items()}


def trace_case(fixture, hand=False):
    options = {key: fixture[key] for key in ("alpha", "beta1", "beta2", "epsilon")}
    optimizer = Adam(np.array(fixture["initial"], dtype=np.float64), **options)
    oracle = DecimalOracle(fixture["initial"], **options)
    trace, checks, exact = [], {}, True
    hand_m = [[1., -.5, 0.], [0., .75, 0.], [.25, .125, 0.]]
    hand_v = [[2., .5, 0.], [1.5, 2.25, 0.], [.875, 1.25, 0.]]
    for index, gradient in enumerate(fixture["gradients"]):
        actual = serial(optimizer.step(np.array(gradient, dtype=np.float64)))
        expected = oracle.step(gradient)
        checks.update({f"step{index + 1}_{field}": check for field, check in decimal_comparisons(actual, expected).items()})
        if hand:
            checks[f"step{index + 1}_hand_m"] = comparison(actual["m"], hand_m[index])
            checks[f"step{index + 1}_hand_v"] = comparison(actual["v"], hand_v[index])
            exact &= actual["m"] == hand_m[index] and actual["v"] == hand_v[index]
        trace.append({"gradient": gradient, "actual": actual, "decimal": decimal_strings(expected)})
    if hand:
        checks["first_hand_parameters"] = comparison(trace[0]["actual"]["theta"], [23 / 25, -29 / 15, 3.])
    return {"fixture": fixture, "trace": trace, "checks": checks, "exact_hand_moments": exact if hand else None}


def constant_case():
    gradient = np.array([2., -3., 0.], dtype=np.float64)
    optimizer = Adam(np.zeros(3, dtype=np.float64), alpha=.01)
    checkpoints, checks = [], {}
    for t in range(1, 21):
        actual = serial(optimizer.step(gradient))
        if t in (1, 2, 5, 20):
            expected = (-t * .01 * gradient / (np.abs(gradient) + 1e-8)).tolist()
            checks[f"step{t}_mhat"] = comparison(actual["mhat"], gradient.tolist())
            checks[f"step{t}_vhat"] = comparison(actual["vhat"], (gradient * gradient).tolist())
            checks[f"step{t}_theta"] = comparison(actual["theta"], expected)
            checkpoints.append({"actual": actual, "expected_theta": expected})
    return {"gradient": gradient.tolist(), "steps": 20, "alpha": .01, "checkpoints": checkpoints, "checks": checks}


CURVATURE = np.array([1., 10., 100.], dtype=np.float64)
TARGET = np.array([1., -2., .5], dtype=np.float64)
START = np.array([4., 3., -2.], dtype=np.float64)


def quadratic(parameters):
    difference = parameters - TARGET
    return float(.5 * np.sum(CURVATURE * difference * difference)), CURVATURE * difference


def decimal_quadratic(parameters):
    with localcontext() as context:
        context.prec = 80
        return Decimal('.5') * sum(Decimal(str(c)) * (p - Decimal(str(target))) ** 2
                                   for c, p, target in zip(CURVATURE.tolist(), parameters, TARGET.tolist()))


def quadratic_case():
    optimizer, oracle = Adam(START, alpha=.05), DecimalOracle(START.tolist(), alpha=.05)
    gd = START.copy()
    adam_losses, gd_losses = [quadratic(START)[0]], [quadratic(START)[0]]
    decimal_losses = [str(decimal_quadratic(oracle.theta))]
    checkpoints, checks, saved = [], {}, None
    for t in range(1, 201):
        actual = serial(optimizer.step(quadratic(optimizer.parameters)[1]))
        with localcontext() as context:
            context.prec = 80
            gradient = [Decimal(str(c)) * (p - Decimal(str(target)))
                        for c, p, target in zip(CURVATURE.tolist(), oracle.theta, TARGET.tolist())]
        expected = oracle.step(gradient)
        decimal_losses.append(str(decimal_quadratic(oracle.theta)))
        gd -= .01 * quadratic(gd)[1]
        adam_losses.append(quadratic(optimizer.parameters)[0])
        gd_losses.append(quadratic(gd)[0])
        if t == 73:
            saved = json.loads(json.dumps(optimizer.state_dict(), allow_nan=False))
        if t in QUADRATIC_STEPS:
            checks.update({f"step{t}_adam_{field}": check for field, check in decimal_comparisons(actual, expected).items()})
            gd_expected = TARGET + (START - TARGET) * (1 - .01 * CURVATURE) ** t
            checks[f"step{t}_gradient_descent"] = comparison(gd.tolist(), gd_expected.tolist())
            checkpoints.append({"t": t, "adam": actual, "decimal": decimal_strings(expected),
                                "gradient_descent": gd.tolist(), "gradient_descent_formula": gd_expected.tolist()})
    resumed = Adam.from_state_dict(saved)
    for _ in range(73, 200):
        resumed.step(quadratic(resumed.parameters)[1])
    return {"initial": START.tolist(), "curvature": CURVATURE.tolist(), "target": TARGET.tolist(),
            "steps": 200, "adam_alpha": .05, "gradient_descent_alpha": .01,
            "adam_losses": adam_losses, "gradient_descent_losses": gd_losses, "decimal_losses": decimal_losses,
            "checkpoints": checkpoints, "checks": checks, "resume_at": 73,
            "resume_exact": resumed.state_dict() == optimizer.state_dict(),
            "adam_decreased": adam_losses[-1] < adam_losses[0], "gradient_descent_decreased": gd_losses[-1] < gd_losses[0]}


def indexed_adam_step(state, gradient, alpha=.03, beta1=.9, beta2=.999, epsilon=1e-8):
    """Independent list/math coordinate loop; does not call Adam or NumPy arithmetic."""
    t = state["t"] + 1
    m = [beta1 * old + (1 - beta1) * g for old, g in zip(state["m"], gradient)]
    v = [beta2 * old + (1 - beta2) * (g * g) for old, g in zip(state["v"], gradient)]
    theta = [p - alpha * (a / (1 - beta1 ** t)) / (math.sqrt(b / (1 - beta2 ** t)) + epsilon)
             for p, a, b in zip(state["theta"], m, v)]
    return {"theta": theta, "m": m, "v": v, "t": t}


def dense_objective(parameters, route):
    if route == "array_ad":
        return array_ad.dense(parameters, 2, 3, references.XOR)
    if route == "manual_array":
        x, targets = references.arrays(references.XOR)
        result = references.net.loss_and_gradients(references.net.pack(parameters, 2, 3), x, targets)
        return {"loss": result["loss"], "gradient": references.net.unpack(result["gradient"]),
                "logits": result["logits"].ravel().tolist()}
    loss, gradient = references.manual.Network(2, 3, parameters).loss_and_gradients(references.XOR)
    return {"loss": loss, "gradient": gradient}


def dense_case(seed, method):
    initial = references.initial_parameters(2, 3, seed)
    optimizer = Adam(np.array(initial, dtype=np.float64), alpha=.03) if method == "adam" else None
    theta = list(initial)
    reference = {"theta": list(initial), "m": [0.] * len(initial), "v": [0.] * len(initial), "t": 0}
    reference_route = "manual_array" if method == "adam" else "manual_scalar"
    actual_value, reference_value = dense_objective(theta, "array_ad"), dense_objective(initial, reference_route)
    losses, reference_losses, checks, checkpoints = [actual_value["loss"]], [reference_value["loss"]], {}, []
    saved = None
    for t in range(1, 501):
        if optimizer is not None:
            optimizer.step(np.array(actual_value["gradient"], dtype=np.float64))
            theta = optimizer.parameters.tolist()
            reference = indexed_adam_step(reference, reference_value["gradient"])
            if t == 211:
                saved = json.loads(json.dumps(optimizer.state_dict(), allow_nan=False))
        else:
            theta = (np.array(theta, dtype=np.float64) - .5 * np.array(actual_value["gradient"], dtype=np.float64)).tolist()
            reference["theta"] = [p - .5 * g for p, g in zip(reference["theta"], reference_value["gradient"])]
        actual_value = dense_objective(theta, "array_ad")
        reference_value = dense_objective(reference["theta"], reference_route)
        losses.append(actual_value["loss"])
        reference_losses.append(reference_value["loss"])
        if t in DENSE_STEPS:
            actual = {"theta": list(theta), "loss": [actual_value["loss"]], "gradient": actual_value["gradient"]}
            expected = {"theta": list(reference["theta"]), "loss": [reference_value["loss"]], "gradient": reference_value["gradient"]}
            if optimizer is not None:
                state = optimizer.state_dict()
                actual.update({key: state[key] for key in ("m", "v")})
                expected.update({key: list(reference[key]) for key in ("m", "v")})
            checks.update({f"step{t}_{key}": comparison(value, expected[key]) for key, value in actual.items()})
            checkpoints.append({"t": t, "actual": actual, "reference": expected})
    resume_exact = None
    if optimizer is not None:
        restored = Adam.from_state_dict(saved)
        for _ in range(211, 500):
            gradient = dense_objective(restored.parameters.tolist(), "array_ad")["gradient"]
            restored.step(np.array(gradient, dtype=np.float64))
        resume_exact = restored.state_dict() == optimizer.state_dict()
    correct = sum((logit >= 0) == bool(example[1]) for logit, example in zip(actual_value["logits"], references.XOR))
    return {"seed": seed, "method": method, "initial": initial, "steps": 500,
            "alpha": .03 if optimizer else .5, "losses": losses, "reference_losses": reference_losses,
            "reference_route": reference_route, "checkpoints": checkpoints, "checks": checks,
            "final_parameters": theta, "final_logits": actual_value["logits"], "correct_training_rows": correct,
            "resume_at": 211 if optimizer else None, "resume_exact": resume_exact,
            "loss_decreased": losses[-1] < losses[0]}


def negative_controls():
    options = {key: HAND[key] for key in ("alpha", "beta1", "beta2", "epsilon")}
    actual_optimizer = Adam(np.array([1.], dtype=np.float64), **options)
    correct = actual_optimizer.step(np.array([2.], dtype=np.float64))["theta"].tolist()
    controls = {}
    for defect in ("omit_bias_correction", "epsilon_inside_sqrt", "center_second_moment", "wrong_correction_time", "gradient_ascent"):
        m, v, t = .5 * 2., .5 * 2. ** 2, 1
        if defect == "wrong_correction_time":
            t += 1
        mhat, vhat = m / (1 - .5 ** t), v / (1 - .5 ** t)
        if defect == "omit_bias_correction":
            mhat, vhat = m, v
        if defect == "center_second_moment":
            vhat -= mhat * mhat
        denominator = math.sqrt(vhat + .5) if defect == "epsilon_inside_sqrt" else math.sqrt(vhat) + .5
        update = .1 * mhat / denominator
        wrong = [1. + update if defect == "gradient_ascent" else 1. - update]
        check = comparison(wrong, correct)
        controls[defect] = {"wrong_theta": wrong, "correct_theta": correct, "comparison": check, "detected": not check["passed"]}
    restarted = Adam(actual_optimizer.parameters, **options)
    correct = actual_optimizer.step(np.array([-1.], dtype=np.float64))["theta"].tolist()
    wrong = restarted.step(np.array([-1.], dtype=np.float64))["theta"].tolist()
    check = comparison(wrong, correct)
    controls["restart_moments_and_time"] = {"wrong_theta": wrong, "correct_theta": correct,
                                          "comparison": check, "detected": not check["passed"]}
    return controls


def recreate():
    hand, mixed, constant, quad = trace_case(HAND, True), trace_case(MIXED), constant_case(), quadratic_case()
    dense = [dense_case(seed, method) for seed in SEEDS for method in ("adam", "gradient_descent")]
    wrong = negative_controls()
    checks = [check for case in [hand, mixed, constant, quad] + dense for check in case["checks"].values()]
    behaviors = {"exact_hand_moments": hand["exact_hand_moments"], "quadratic_resume": quad["resume_exact"],
                 "quadratic_adam_decreased": quad["adam_decreased"], "quadratic_gradient_descent_decreased": quad["gradient_descent_decreased"]}
    for case in dense:
        behaviors[f"dense_{case['seed']}_{case['method']}_decreased"] = case["loss_decreased"]
        if case["method"] == "adam":
            behaviors[f"dense_{case['seed']}_resume"] = case["resume_exact"]
    # Reject nonfinite losses even outside selected comparison checkpoints.
    all_losses = quad["adam_losses"] + quad["gradient_descent_losses"]
    all_losses += [float(loss) for loss in quad["decimal_losses"]]
    all_losses += [loss for case in dense for key in ("losses", "reference_losses") for loss in case[key]]
    behaviors["all_recorded_losses_finite"] = all(math.isfinite(loss) for loss in all_losses)
    return {"protocol": "adam_algorithm1_v1", "atol": ATOL, "rtol": RTOL, "decimal_precision": 80,
            "hand": hand, "mixed_default": mixed, "constant_gradient": constant, "quadratic": quad,
            "dense": dense, "negative_controls": wrong, "behavior_gates": behaviors,
            "summary": {"declared_comparisons": 240, "actual_comparisons": len(checks),
                        "passed_comparisons": sum(check["passed"] for check in checks),
                        "declared_controls": 6, "detected_controls": sum(control["detected"] for control in wrong.values())},
            "passed": (len(checks) == 240 and all(check["passed"] for check in checks)
                       and len(wrong) == 6 and all(control["detected"] for control in wrong.values()) and all(behaviors.values()))}


# The inventory is explicit: changes to discovered tests require conscious review.
TEST_NAMES = (
    'test_beta_zero_reduces_to_current_gradient',
    'test_comparison_rejects_bad_values',
    'test_constant_gradients_corrected_moments_and_zero',
    'test_counter_limit_is_atomic',
    'test_decimal_weighted_history_hand_and_mixed',
    'test_evidence_comparison_fails_closed',
    'test_exact_first_two_steps_and_hand_moments',
    'test_gradient_and_result_storage_are_independent',
    'test_gradient_reversal_and_zero_after_nonzero_keep_memory',
    'test_hyperparameter_ranges_and_types',
    'test_indexed_optimizer_matches_separate_gradient_routes',
    'test_json_resume_exact_and_export_import_ownership',
    'test_overflow_step_is_atomic_and_can_recover',
    'test_parameter_and_gradient_validation',
    'test_parameter_ownership_and_noncontiguous_readonly',
    'test_restore_rejects_invalid_schema_arrays_and_time',
    'test_six_wrong_controls_are_detected',
    'test_update_overflow_and_allowed_underflow',
)


def inventory(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from inventory(item)
        else:
            yield item.id()


def evidence():
    import test_recreate
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_recreate)
    found = sorted(inventory(suite))
    expected = ["test_recreate.AdamTests." + name for name in TEST_NAMES]
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=0).run(suite)
    test_passed = (found == expected and result.testsRun == len(expected) and bool(expected)
                   and result.wasSuccessful() and not result.skipped and not result.expectedFailures)
    if not test_passed:
        print(stream.getvalue(), file=sys.stderr, end="")
    numerical = recreate()
    source_paths = [HERE / name for name in ("adam.py", "recreate.py", "test_recreate.py", "SOURCE.md", "PROTOCOL.md",
                                            "README.md", "TUTORIAL.md", "EXERCISES.md", "SOLUTIONS.md")]
    source_paths += [ROOT / "research/neural_networks" / name for name in (
        "array_autodiff/engine.py", "array_autodiff/experiment.py", "arrays/experiment.py", "arrays/network.py",
        "autodiff/engine.py", "from_scratch/network.py")]
    record = {"schema": "adam_recreation_evidence_v1", "runtime": {"python": platform.python_version(),
              "numpy": np.__version__, "implementation": platform.python_implementation(),
              "system": platform.system(), "machine": platform.machine()},
              "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths},
              "tests": {"declared_count": len(expected), "discovered_count": len(found), "inventory": found,
                        "tests_run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
                        "skipped": len(result.skipped), "expected_failures": len(result.expectedFailures),
                        "unexpected_successes": len(result.unexpectedSuccesses), "passed": test_passed},
              "experiment": numerical, "passed": test_passed and numerical["passed"]}
    return json.loads(json.dumps(record, allow_nan=False))


def check_saved(actual, saved):
    if not actual["passed"]:
        raise ValueError("declared experiment or test gates failed")
    if actual != saved:
        raise ValueError("saved evidence differs from fresh runtime, source, tests, or numerical results")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", nargs="?", const=HERE / "results.json", type=Path)
    action.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        actual = evidence()
        if args.output:
            args.output.write_text(json.dumps(actual, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        if not actual["passed"]:
            raise ValueError("declared experiment or test gates failed")
        if args.check:
            check_saved(actual, json.loads(args.check.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError, AssertionError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(f"PASS: {len(TEST_NAMES)} tests, 240 numerical comparisons, 6 defect controls")
    if args.check:
        print("PASS: exact saved evidence replay")
    return 0


if __name__ == "__main__":
    sys.modules["recreate"] = sys.modules[__name__]
    raise SystemExit(main())
