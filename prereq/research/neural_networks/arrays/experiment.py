"""Predeclared CPU NumPy comparisons and XOR training; see PROTOCOL.md."""

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import platform
import random
import sys

import numpy as np


HERE = Path(__file__).resolve().parent


def _load(path, name):
    """Use unique module names; do not collide with other labs' network.py."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


net = _load(HERE / "network.py", "arrays_network_reference")
ad = _load(HERE.parent / "autodiff/engine.py", "arrays_scalar_tape_reference")
manual = _load(HERE.parent / "from_scratch/network.py", "arrays_manual_reference")
CASES = (
    {"name": "d1_h2_seed2", "inputs": 1, "hidden": 2, "seed": 2,
     "examples": (((-0.8,), 0.0), ((0.4,), 1.0), ((1.3,), 1.0))},
    {"name": "d2_h3_seed7", "inputs": 2, "hidden": 3, "seed": 7,
     "examples": (((0.2, -0.7), 1.0), ((1.3, 0.4), 0.0), ((-0.8, 0.6), 1.0))},
    {"name": "d3_h2_seed19", "inputs": 3, "hidden": 2, "seed": 19,
     "examples": (((-0.4, 0.7, 1.1), 0.0), ((0.9, -0.6, 0.3), 1.0),
                  ((1.2, 0.2, -0.8), 1.0), ((-0.7, -0.1, 0.5), 0.0))},
    {"name": "singleton_d2_h3_seed7", "inputs": 2, "hidden": 3, "seed": 7,
     "examples": (((0.2, -0.7), 1.0),)},
)
XOR = (((0.0, 0.0), 0.0), ((0.0, 1.0), 1.0),
       ((1.0, 0.0), 1.0), ((1.0, 1.0), 0.0))
ATOL, RTOL = 1e-12, 1e-10
FD_EPSILON, FD_ATOL, FD_RTOL = 1e-5, 1e-8, 1e-5
TRAIN_SEEDS = (0, 1, 2, 3, 4)
TRAIN_STEPS, LEARNING_RATE = 4000, 0.5
REFERENCE_STEPS = (0, 1, 100, 1000, 4000)


def initial_parameters(inputs, hidden, seed):
    if (type(inputs) is not int or inputs < 1 or type(hidden) is not int
            or hidden < 1 or type(seed) is not int):
        raise ValueError("positive integer dimensions and a nonboolean integer seed required")
    rng = random.Random(seed)
    return ([rng.uniform(-1, 1) / math.sqrt(inputs) for _ in range(inputs * hidden)]
            + [0.0] * hidden
            + [rng.uniform(-1, 1) / math.sqrt(hidden) for _ in range(hidden)] + [0.0])


def _validate_scalar(parameters, inputs, hidden, examples):
    if type(inputs) is not int or inputs < 1 or type(hidden) is not int or hidden < 1:
        raise ValueError("positive integer dimensions required")
    if (not isinstance(parameters, (list, tuple))
            or len(parameters) != inputs * hidden + 2 * hidden + 1
            or not all(ad.finite_number(p) for p in parameters)):
        raise ValueError("invalid scalar parameters")
    if not isinstance(examples, (list, tuple)) or not examples:
        raise ValueError("nonempty scalar examples required")
    for item in examples:
        if (not isinstance(item, (list, tuple)) or len(item) != 2
                or not isinstance(item[0], (list, tuple)) or len(item[0]) != inputs
                or not all(ad.finite_number(x) for x in item[0])
                or not ad.finite_number(item[1]) or item[1] not in (0, 1)):
            raise ValueError("invalid scalar example or target")


def scalar_ad(parameters, inputs, hidden, examples):
    """Independent scalar graph, using the existing engine's reverse traversal."""
    _validate_scalar(parameters, inputs, hidden, examples)
    tape = []
    nodes = [ad.leaf(tape, p) for p in parameters]
    losses, logits = [], []
    offset = inputs * hidden
    for row, target in examples:
        x = [ad.leaf(tape, value) for value in row]
        activations = []
        for j in range(hidden):
            affine = nodes[offset + j]
            for k in range(inputs):
                affine = ad.add(tape, affine, ad.mul(tape, nodes[j * inputs + k], x[k]))
            activations.append(ad.tanh(tape, affine))
        logit = nodes[-1]
        for j in range(hidden):
            logit = ad.add(tape, logit, ad.mul(tape, nodes[offset + hidden + j], activations[j]))
        logits.append(ad.value(tape, logit))
        losses.append(ad.binary_loss(tape, logit, target))
    mean = ad.mean_nodes(tape, losses)
    gradient = ad.backward(tape, mean)
    return {"loss": ad.value(tape, mean), "logits": logits,
            "gradient": [gradient[node] for node in nodes]}


def independent_loss(parameters, inputs, hidden, examples):
    """Python/math forward objective; no array, manual Network, or tape operations."""
    _validate_scalar(parameters, inputs, hidden, examples)
    w = [parameters[j * inputs:(j + 1) * inputs] for j in range(hidden)]
    b = parameters[inputs * hidden:inputs * hidden + hidden]
    v = parameters[inputs * hidden + hidden:-1]
    losses = []
    for x, y in examples:
        affine = [sum(coordinate * weight for coordinate, weight in zip(x, row)) + bias
                  for row, bias in zip(w, b)]
        if not all(math.isfinite(value) for value in affine):
            raise ValueError("nonfinite independent affine intermediate")
        z = sum(weight * math.tanh(a) for weight, a in zip(v, affine)) + parameters[-1]
        if not math.isfinite(z):
            raise ValueError("nonfinite independent logit")
        losses.append(max(z, 0.0) - z * y + math.log1p(math.exp(-abs(z))))
    result = sum(losses) / len(losses)
    if not math.isfinite(result):
        raise ValueError("nonfinite independent mean loss")
    return result


def finite_differences(parameters, inputs, hidden, examples, epsilon=FD_EPSILON):
    _validate_scalar(parameters, inputs, hidden, examples)
    if not ad.finite_number(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    gradient, midpoints, asymmetries = [], [], []
    for coordinate, value in enumerate(parameters):
        upper, lower = list(parameters), list(parameters)
        upper[coordinate], lower[coordinate] = value + epsilon, value - epsilon
        hi, lo = upper[coordinate], lower[coordinate]
        if (not math.isfinite(hi) or not math.isfinite(lo) or hi == value or lo == value):
            raise ValueError("finite-difference perturbation collapsed or became nonfinite")
        span = hi - lo
        if not math.isfinite(span) or span <= 0:
            raise ValueError("invalid finite-difference span")
        estimate = (independent_loss(upper, inputs, hidden, examples)
                    - independent_loss(lower, inputs, hidden, examples)) / span
        if not math.isfinite(estimate):
            raise ValueError("nonfinite finite-difference estimate")
        gradient.append(estimate)
        plus, minus = hi - value, value - lo
        midpoints.append(abs((plus - minus) / 2.0))
        asymmetries.append(abs(plus - minus) / span)
    return {"gradient": gradient, "max_absolute_midpoint_shift": max(midpoints),
            "max_relative_half_step_asymmetry": max(asymmetries)}


def comparison(actual, reference, atol=ATOL, rtol=RTOL):
    if (not isinstance(actual, (list, tuple)) or not isinstance(reference, (list, tuple))
            or not actual or len(actual) != len(reference)
            or not all(ad.finite_number(v) for v in list(actual) + list(reference))):
        raise ValueError("comparison needs equally sized finite nonempty scalar sequences")
    if not ad.finite_number(atol) or atol <= 0 or not ad.finite_number(rtol) or rtol < 0:
        raise ValueError("invalid comparison tolerances")
    absolute = [abs(a - b) for a, b in zip(actual, reference)]
    allowance = [atol + rtol * max(abs(a), abs(b)) for a, b in zip(actual, reference)]
    if not all(math.isfinite(v) and v > 0 for v in allowance):
        raise ValueError("comparison allowance must be positive and finite")
    scaled = [error / limit for error, limit in zip(absolute, allowance)]
    if not all(math.isfinite(v) for v in absolute + scaled):
        raise ValueError("nonfinite comparison discrepancy")
    return {"coordinates": len(actual), "max_absolute_error": max(absolute),
            "max_scaled_error": max(scaled),
            "worst_scaled_index": max(range(len(scaled)), key=scaled.__getitem__),
            "passed": all(v <= 1 for v in scaled)}


def arrays(examples):
    return (np.array([x for x, _ in examples], dtype=np.float64),
            np.array([[y] for _, y in examples], dtype=np.float64))


def gradient_case(case):
    d, h, examples = case["inputs"], case["hidden"], case["examples"]
    parameters = initial_parameters(d, h, case["seed"])
    model = net.pack(parameters, d, h)
    x, y = arrays(examples)
    result = net.loss_and_gradients(model, x, y)
    gradient = net.unpack(result["gradient"])
    reference = scalar_ad(parameters, d, h, examples)
    manual_loss, manual_gradient = manual.Network(d, h, parameters).loss_and_gradients(examples)
    numerical = finite_differences(parameters, d, h, examples)
    updated, _ = net.step(model, x, y, LEARNING_RATE)
    duplicate = net.loss_and_gradients(model, np.concatenate([x, x]), np.concatenate([y, y]))
    permutation = net.loss_and_gradients(model, x[::-1], y[::-1])
    checks = {
        "loss_scalar_ad": comparison([result["loss"]], [reference["loss"]]),
        "logits_scalar_ad": comparison(result["logits"].ravel().tolist(), reference["logits"]),
        "gradient_scalar_ad": comparison(gradient, reference["gradient"]),
        "loss_manual": comparison([result["loss"]], [manual_loss]),
        "gradient_manual": comparison(gradient, manual_gradient),
        "gradient_finite_difference": comparison(gradient, numerical["gradient"], FD_ATOL, FD_RTOL),
        "one_update_scalar_ad": comparison(net.unpack(updated),
            [p - LEARNING_RATE * g for p, g in zip(parameters, reference["gradient"])]),
        "duplicate_loss": comparison([duplicate["loss"]], [result["loss"]]),
        "duplicate_gradient": comparison(net.unpack(duplicate["gradient"]), gradient),
        "permuted_loss": comparison([permutation["loss"]], [result["loss"]]),
        "permuted_gradient": comparison(net.unpack(permutation["gradient"]), gradient),
    }
    return {**case, "parameter_count": len(parameters), "parameters": parameters,
            "array_loss": result["loss"], "array_logits": result["logits"].ravel().tolist(),
            "array_gradient": gradient, "scalar_ad": reference,
            "manual_loss": manual_loss, "manual_gradient": manual_gradient,
            "finite_difference": numerical, "checks": checks}


def hand_cases():
    p = [2.0, -1.0, 0.0, 1.0, 0.0, 3.0, 0.5, -1.0, 2.0, -1.0, 0.25]
    x = np.array([[1, 2, 3], [-2, 0, 1]], dtype=np.float64)
    state = net.forward(net.pack(p, 3, 2), x)
    expected_affine = [0.5, 9.0, -3.5, 0.0]
    expected_logits = [2 * math.tanh(0.5) - math.tanh(9.0) + 0.25,
                       2 * math.tanh(-3.5) + 0.25]
    zero_p = [0.0] * 8 + [2.0, -3.0, 0.0]
    zero_x = np.array([[1, 2, -1], [3, -2, 4]], dtype=np.float64)
    zero_y = np.array([[0], [1]], dtype=np.float64)
    zero = net.loss_and_gradients(net.pack(zero_p, 3, 2), zero_x, zero_y)
    expected_gradient = [-1.0, 2.0, -2.5, 1.5, -3.0, 3.75, 0.0, 0.0, 0.0, 0.0, 0.0]
    return {"affine_parameters": p, "affine_inputs": x.tolist(),
            "affine_expected": expected_affine, "logits_expected": expected_logits,
            "affine_actual": state["affine"].ravel().tolist(),
            "logits_actual": state["logits"].ravel().tolist(),
            "zero_affine_parameters": zero_p, "zero_affine_inputs": zero_x.tolist(),
            "zero_affine_targets": zero_y.tolist(), "loss_expected": math.log(2.0),
            "loss_actual": zero["loss"], "gradient_expected": expected_gradient,
            "gradient_actual": net.unpack(zero["gradient"]),
            "checks": {
                "nonsquare_affine": comparison(state["affine"].ravel().tolist(), expected_affine),
                "nonsquare_logits": comparison(state["logits"].ravel().tolist(), expected_logits),
                "zero_affine_loss": comparison([zero["loss"]], [math.log(2.0)]),
                "zero_affine_gradient": comparison(net.unpack(zero["gradient"]), expected_gradient)}}


def negative_controls():
    case = CASES[2]
    x, y = arrays(case["examples"])
    model = net.pack(initial_parameters(3, 2, case["seed"]), 3, 2)
    calculated = net.loss_and_gradients(model, x, y)
    state = net.forward(model, x)
    dz = (net.sigmoid(state["logits"]) - y) / x.shape[0]
    dh = (dz @ model["W2"].T) * (1.0 - state["hidden"] ** 2)
    missing = comparison(dh[:1].ravel().tolist(), calculated["gradient"]["b1"].ravel().tolist())
    flat = net.unpack(calculated["gradient"])
    averaged_twice = comparison([g / len(x) for g in flat], flat)
    transpose_failed = False
    try:
        x @ model["W1"]
    except ValueError:
        transpose_failed = True
    wrong_shape = (state["logits"] - y.ravel()).shape
    target_rejected = False
    try:
        net.loss_and_gradients(model, x, y.ravel())
    except ValueError:
        target_rejected = True
    return {
        "missing_bias_reduction": {"detected": not missing["passed"], "comparison": missing,
            "wrong": dh[:1].ravel().tolist(), "correct": calculated["gradient"]["b1"].ravel().tolist()},
        "misplaced_transpose": {"detected": transpose_failed, "X_shape": list(x.shape),
                                "W1_shape": list(model["W1"].shape)},
        "double_mean": {"detected": not averaged_twice["passed"], "comparison": averaged_twice,
                        "batch_size": len(x)},
        "wrong_target_broadcast": {"detected": wrong_shape == (len(x), len(x)) and target_rejected,
            "wrong_shape": list(wrong_shape), "required_shape": [len(x), 1],
            "public_API_rejects_rank_one_target": target_rejected}}


def train(seed):
    x, y = arrays(XOR)
    model = net.pack(initial_parameters(2, 4, seed), 2, 4)
    trajectory, references = [], []
    for step_number in range(TRAIN_STEPS + 1):
        result = net.loss_and_gradients(model, x, y)
        if step_number % 500 == 0:
            trajectory.append({"step": step_number, "loss": result["loss"]})
        if step_number in REFERENCE_STEPS:
            flat = net.unpack(model)
            scalar = scalar_ad(flat, 2, 4, XOR)
            loss, gradient = manual.Network(2, 4, flat).loss_and_gradients(XOR)
            actual = net.unpack(result["gradient"])
            references.append({"step": step_number, "checks": {
                "loss_scalar_ad": comparison([result["loss"]], [scalar["loss"]]),
                "gradient_scalar_ad": comparison(actual, scalar["gradient"]),
                "loss_manual": comparison([result["loss"]], [loss]),
                "gradient_manual": comparison(actual, gradient)}})
        if step_number < TRAIN_STEPS:
            # One evaluated gradient, no redundant second backpropagation.
            with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                model = {key: model[key] - LEARNING_RATE * result["gradient"][key] for key in net.KEYS}
            net.validate_model(model)
    probabilities = net.sigmoid(result["logits"])
    correct = int(np.sum((probabilities >= 0.5) == y))
    return {"seed": seed, "steps": TRAIN_STEPS, "learning_rate": LEARNING_RATE,
            "final_loss": result["loss"], "correct_training_cases": correct,
            "training_gate_passed": correct == 4 and result["loss"] < 0.03,
            "probabilities_in_00_01_10_11_order": probabilities.ravel().tolist(),
            "final_parameters": net.unpack(model), "trajectory": trajectory,
            "same_state_references": references}


def run_experiment():
    cases = [gradient_case(case) for case in CASES]
    hand = hand_cases()
    controls = negative_controls()
    training = [train(seed) for seed in TRAIN_SEEDS]
    comparisons = [check for case in cases for check in case["checks"].values()]
    comparisons += list(hand["checks"].values())
    comparisons += [check for run in training for state in run["same_state_references"]
                    for check in state["checks"].values()]
    sources = {name: HERE / name for name in ("network.py", "experiment.py", "test_network.py", "PROTOCOL.md")}
    sources.update({"../autodiff/engine.py": HERE.parent / "autodiff/engine.py",
                    "../from_scratch/network.py": HERE.parent / "from_scratch/network.py"})
    passed_comparisons = sum(check["passed"] for check in comparisons)
    detected_controls = sum(control["detected"] for control in controls.values())
    passed_training = sum(run["training_gate_passed"] for run in training)
    return {"schema": 1,
        "protocol": {"name": "numpy_batched_dense_v1", "dtype": "float64", "device": "CPU",
            "ordinary_atol": ATOL, "ordinary_rtol": RTOL, "finite_difference_epsilon": FD_EPSILON,
            "finite_difference_atol": FD_ATOL, "finite_difference_rtol": FD_RTOL,
            "comparison_rule": "all abs(a-b) <= atol+rtol*max(abs(a),abs(b))",
            "training_seeds": list(TRAIN_SEEDS), "training_steps": TRAIN_STEPS,
            "learning_rate": LEARNING_RATE, "reference_steps": list(REFERENCE_STEPS),
            "training_data": XOR, "training_gate": "4 correct XOR training rows and mean BCE < 0.03",
            "selection": "fixed before execution; no epsilon/seed/budget selection",
            "training_reference_scope": "same array-trained states; no separate scalar trajectory",
            "generalization_claim": "none"},
        "runtime": {"python": platform.python_version(), "implementation": platform.python_implementation(),
                    "numpy": np.__version__, "system": platform.system(), "machine": platform.machine()},
        "source_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sources.items()},
        "gradient_cases": cases, "hand_cases": hand, "negative_controls": controls, "training": training,
        "summary": {"declared_comparison_groups": 148, "actual_comparison_groups": len(comparisons),
                    "passed_comparison_groups": passed_comparisons, "audited_parameter_coordinates": 44,
                    "declared_controls": 4, "detected_controls": detected_controls,
                    "declared_training_runs": 5, "passed_training_runs": passed_training},
        "passed": (len(comparisons) == 148 and passed_comparisons == 148
                   and detected_controls == 4 and passed_training == 5)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--output", type=Path, help="explicitly write the new JSON record")
    group.add_argument("--check", type=Path, nargs="?", const=HERE / "results.json",
                       help="rerun and compare with this record (default: local results.json)")
    args = parser.parse_args()
    try:
        record = run_experiment()
        if args.check:
            saved = json.loads(args.check.read_text())
            if type(saved) is not dict:
                raise ValueError("saved record must be a JSON object")
            # JSON normalization converts immutable fixture tuples into lists.
            current = json.loads(json.dumps(record, allow_nan=False))
            if not record["passed"]:
                print("FAIL: numerical experiment gates did not pass", file=sys.stderr)
                return 1
            if any(saved.get(key) != current[key] for key in ("runtime", "source_sha256")):
                print("FAIL: runtime or source provenance differs from the saved record", file=sys.stderr)
                return 1
            if saved != current:
                print("FAIL: numerical/protocol record differs despite matching provenance", file=sys.stderr)
                return 1
            print("PASS: numerical gates and exact saved record match")
            return 0
        rendered = json.dumps(record, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(rendered)
        else:
            print(rendered, end="")
        return 0 if record["passed"] else 1
    except (OSError, ValueError, FloatingPointError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
