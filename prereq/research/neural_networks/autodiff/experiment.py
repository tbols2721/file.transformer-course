"""Fixed scalar-autodiff comparisons, a shared-path control, and XOR training."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import sys

import engine as ad

# This explicit local reference path also works when the CLI starts elsewhere.
REFERENCE_DIRECTORY = Path(__file__).resolve().parents[1] / "from_scratch"
sys.path.insert(0, str(REFERENCE_DIRECTORY))
from network import Network  # noqa: E402


XOR = (((0.0, 0.0), 0.0), ((0.0, 1.0), 1.0),
       ((1.0, 0.0), 1.0), ((1.0, 1.0), 0.0))
CASES = (
    {"name": "d1_h2_seed2", "inputs": 1, "hidden": 2, "seed": 2,
     "examples": (((-0.8,), 0.0), ((0.4,), 1.0), ((1.3,), 1.0))},
    {"name": "d2_h3_seed7", "inputs": 2, "hidden": 3, "seed": 7,
     "examples": (((0.2, -0.7), 1.0), ((1.3, 0.4), 0.0), ((-0.8, 0.6), 1.0))},
    {"name": "d3_h2_seed19", "inputs": 3, "hidden": 2, "seed": 19,
     "examples": (((-0.4, 0.7, 1.1), 0.0), ((0.9, -0.6, 0.3), 1.0),
                  ((1.2, 0.2, -0.8), 1.0), ((-0.7, -0.1, 0.5), 0.0))},
)
FD_EPSILON = 1e-5
FD_ATOL, FD_RTOL = 1e-8, 1e-5
MANUAL_ATOL, MANUAL_RTOL = 1e-12, 1e-10
TRAIN_SEEDS = (0, 1, 2, 3, 4)
TRAIN_STEPS, LEARNING_RATE = 4000, 0.5
REFERENCE_STEPS = (0, 1, 100, 1000, 4000)


def _dimensions(inputs, hidden):
    if type(inputs) is not int or inputs < 1 or type(hidden) is not int or hidden < 1:
        raise ValueError("input and hidden widths must be positive integers")


def initial_parameters(inputs, hidden, seed):
    _dimensions(inputs, hidden)
    if type(seed) is not int:
        raise ValueError("seed must be an integer, not a boolean")
    rng = random.Random(seed)
    return ([rng.uniform(-1, 1) / math.sqrt(inputs) for _ in range(inputs * hidden)]
            + [0.0] * hidden
            + [rng.uniform(-1, 1) / math.sqrt(hidden) for _ in range(hidden)] + [0.0])


def _validate_model(parameters, inputs, hidden, examples):
    _dimensions(inputs, hidden)
    if (not isinstance(parameters, (list, tuple))
            or len(parameters) != inputs * hidden + 2 * hidden + 1
            or not all(ad.finite_number(number) for number in parameters)):
        raise ValueError("wrong parameter count or nonfinite parameter")
    if not isinstance(examples, (list, tuple)) or not examples:
        raise ValueError("examples must be a nonempty list or tuple")
    for example in examples:
        if (not isinstance(example, (list, tuple)) or len(example) != 2
                or not isinstance(example[0], (list, tuple)) or len(example[0]) != inputs
                or not all(ad.finite_number(number) for number in example[0])
                or not ad.finite_number(example[1]) or example[1] not in (0, 1)):
            raise ValueError("each example needs the declared input width and a numeric binary target")


def mlp_loss_and_gradients(parameters, inputs, hidden, examples):
    """Rebuild a graph and return mean loss, parameter adjoints, logits, node count."""
    _validate_model(parameters, inputs, hidden, examples)
    tape = []
    p = [ad.leaf(tape, number) for number in parameters]
    losses, logits = [], []
    for x, target in examples:
        x_nodes = [ad.leaf(tape, number) for number in x]
        activations = []
        for j in range(hidden):
            products = [ad.mul(tape, p[j * inputs + k], x_nodes[k]) for k in range(inputs)]
            affine = ad.sum_nodes(tape, products + [p[inputs * hidden + j]])
            activations.append(ad.tanh(tape, affine))
        products = [ad.mul(tape, p[inputs * hidden + hidden + j], activations[j])
                    for j in range(hidden)]
        logit = ad.sum_nodes(tape, products + [p[-1]])
        logits.append(ad.value(tape, logit))
        losses.append(ad.binary_loss(tape, logit, target))
    objective = ad.mean_nodes(tape, losses)
    gradient = ad.backward(tape, objective)
    return {"loss": ad.value(tape, objective), "gradient": [gradient[node] for node in p],
            "logits": logits, "tape_nodes": len(tape)}


def independent_loss(parameters, inputs, hidden, examples):
    """Separate scalar expression: no tape, Network.forward, or backward routine."""
    _validate_model(parameters, inputs, hidden, examples)
    parameters = [float(number) for number in parameters]
    input_weights = [parameters[j * inputs:(j + 1) * inputs] for j in range(hidden)]
    biases = parameters[inputs * hidden:inputs * hidden + hidden]
    output_weights = parameters[inputs * hidden + hidden:-1]
    losses = []
    for x, target in examples:
        activations = [math.tanh(sum(w * coordinate for w, coordinate in zip(row, x)) + bias)
                       for row, bias in zip(input_weights, biases)]
        logit = sum(w * activation for w, activation in zip(output_weights, activations)) + parameters[-1]
        loss = max(logit, 0.0) - logit * target + math.log1p(math.exp(-abs(logit)))
        if not ad.finite_number(loss):
            raise ValueError("independent objective produced a nonfinite loss")
        losses.append(loss)
    result = sum(losses) / len(losses)
    if not ad.finite_number(result):
        raise ValueError("independent mean loss is not finite")
    return result


def finite_differences(parameters, inputs, hidden, examples):
    _validate_model(parameters, inputs, hidden, examples)
    estimates = []
    for index, original in enumerate(parameters):
        plus, minus = list(parameters), list(parameters)
        plus[index], minus[index] = original + FD_EPSILON, original - FD_EPSILON
        if (not ad.finite_number(plus[index]) or not ad.finite_number(minus[index])
                or plus[index] == original or minus[index] == original):
            raise ValueError("finite-difference perturbation collapsed or became nonfinite")
        span = plus[index] - minus[index]
        if not ad.finite_number(span) or span <= 0:
            raise ValueError("finite-difference span is invalid")
        derivative = (independent_loss(plus, inputs, hidden, examples)
                      - independent_loss(minus, inputs, hidden, examples)) / span
        if not ad.finite_number(derivative):
            raise ValueError("nonfinite finite-difference estimate")
        estimates.append(derivative)
    return estimates


def comparison(actual, reference, atol=MANUAL_ATOL, rtol=MANUAL_RTOL):
    if (not isinstance(actual, (list, tuple)) or not isinstance(reference, (list, tuple))
            or len(actual) != len(reference) or not actual):
        raise ValueError("comparison requires equally sized nonempty sequences")
    if not ad.finite_number(atol) or atol <= 0 or not ad.finite_number(rtol) or rtol < 0:
        raise ValueError("comparison needs finite positive atol and nonnegative rtol")
    if not all(ad.finite_number(number) for number in list(actual) + list(reference)):
        raise ValueError("comparison requires finite values")
    absolute = [abs(a - b) for a, b in zip(actual, reference)]
    allowances = [atol + rtol * max(abs(a), abs(b)) for a, b in zip(actual, reference)]
    if not all(ad.finite_number(allowance) and allowance > 0 for allowance in allowances):
        raise ValueError("comparison allowances must be positive and finite")
    scaled = [error / allowance for error, allowance in zip(absolute, allowances)]
    if not all(ad.finite_number(number) for number in absolute + scaled):
        raise ValueError("nonfinite comparison discrepancy")
    return {"max_absolute_error": max(absolute), "max_scaled_error": max(scaled),
            "worst_scaled_index": max(range(len(scaled)), key=scaled.__getitem__),
            "within_tolerance": all(error <= 1 for error in scaled)}


def compare_manual(parameters, inputs, hidden, examples, calculated):
    manual_loss, manual_gradient = Network(inputs, hidden, parameters).loss_and_gradients(examples)
    return {"loss": comparison([calculated["loss"]], [manual_loss]),
            "gradient": comparison(calculated["gradient"], manual_gradient)}


def gradient_case(case):
    p = initial_parameters(case["inputs"], case["hidden"], case["seed"])
    calculated = mlp_loss_and_gradients(p, case["inputs"], case["hidden"], case["examples"])
    manual = compare_manual(p, case["inputs"], case["hidden"], case["examples"], calculated)
    numerical = finite_differences(p, case["inputs"], case["hidden"], case["examples"])
    return {**case, "parameter_count": len(p), "parameters": p,
            "loss": calculated["loss"], "tape_nodes": calculated["tape_nodes"],
            "autodiff_gradient": calculated["gradient"], "finite_difference_gradient": numerical,
            "manual_comparison": manual,
            "finite_difference_comparison": comparison(calculated["gradient"], numerical, FD_ATOL, FD_RTOL)}


def shared_graph_control():
    tape = []
    x = ad.leaf(tape, 2)
    square = ad.mul(tape, x, x)
    left = ad.mul(tape, square, ad.leaf(tape, 3))
    right = ad.add(tape, square, x)
    output = ad.add(tape, left, right)
    correct = ad.backward(tape, output)[x]
    # Deliberately wrong: overwriting discards contributions from other edges.
    faulty = [0.0] * len(tape)
    faulty[output] = 1.0
    for node in range(len(tape) - 1, -1, -1):
        for parent, partial in tape[node][1]:
            faulty[parent] = faulty[node] * partial
    control = comparison([faulty[x]], [17.0])
    return {"expression": "3*x*x + (x*x + x), sharing the x*x node", "x": 2.0,
            "value": ad.value(tape, output), "hand_derivative": 17.0,
            "autodiff_derivative": correct, "missing_accumulation_derivative": faulty[x],
            "control_detected": not control["within_tolerance"],
            "correct_matches_hand": correct == 17.0 and ad.value(tape, output) == 18.0}


def probability(logit):
    if logit >= 0:
        return 1 / (1 + math.exp(-logit))
    exponential = math.exp(logit)
    return exponential / (1 + exponential)


def train(seed, steps=TRAIN_STEPS):
    if type(steps) is not int or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    parameters = initial_parameters(2, 4, seed)
    trajectory, checks = [], []
    for step in range(steps + 1):
        calculated = mlp_loss_and_gradients(parameters, 2, 4, XOR)
        if step == 0:
            starting_loss = calculated["loss"]
        if step in REFERENCE_STEPS:
            checks.append({"step": step, **compare_manual(parameters, 2, 4, XOR, calculated)})
        if step % 500 == 0 or step == steps:
            trajectory.append({"step": step, "loss": calculated["loss"]})
        if step < steps:
            parameters = [p - LEARNING_RATE * gradient
                          for p, gradient in zip(parameters, calculated["gradient"])]
            if not all(ad.finite_number(number) for number in parameters):
                raise ValueError("training produced nonfinite parameters")
    probabilities = [probability(logit) for logit in calculated["logits"]]
    return {"seed": seed, "steps": steps, "hidden": 4, "parameter_count": len(parameters),
            "learning_rate": LEARNING_RATE, "starting_loss": starting_loss,
            "final_loss": calculated["loss"], "final_parameters": parameters,
            "probabilities_in_00_01_10_11_order": probabilities,
            "correct_training_cases": sum(int(p >= 0.5) == int(target)
                                          for p, (_, target) in zip(probabilities, XOR)),
            "nodes_per_rebuilt_graph": calculated["tape_nodes"],
            "manual_same_state_checks": checks, "trajectory": trajectory}


def experiment():
    cases = [gradient_case(case) for case in CASES]
    control = shared_graph_control()
    training = [train(seed) for seed in TRAIN_SEEDS]
    here = Path(__file__).resolve().parent
    sources = {"engine.py": here / "engine.py", "experiment.py": here / "experiment.py",
               "../from_scratch/network.py": REFERENCE_DIRECTORY / "network.py"}
    passed = (control["correct_matches_hand"] and control["control_detected"]
              and all(case["finite_difference_comparison"]["within_tolerance"]
                      and case["manual_comparison"]["loss"]["within_tolerance"]
                      and case["manual_comparison"]["gradient"]["within_tolerance"] for case in cases)
              and all(run["correct_training_cases"] == 4 and run["final_loss"] < 0.03
                      and all(check["loss"]["within_tolerance"] and check["gradient"]["within_tolerance"]
                              for check in run["manual_same_state_checks"]) for run in training))
    return {"schema": 1, "protocol": {
        "name": "scalar_reverse_mode_v1", "data": "authored synthetic gradient fixtures and full XOR truth table",
        "parameter_order": "hidden-major input weights, hidden biases, output weights, output bias",
        "manual_atol": MANUAL_ATOL, "manual_rtol": MANUAL_RTOL,
        "finite_difference_epsilon": FD_EPSILON, "finite_difference_atol": FD_ATOL, "finite_difference_rtol": FD_RTOL,
        "comparison_rule": "abs(a-b) <= atol + rtol*max(abs(a),abs(b)) for every coordinate",
        "finite_difference_oracle": "independent scalar expression, no Network or tape calls; actual representable span",
        "training_seeds": TRAIN_SEEDS, "training_steps": TRAIN_STEPS, "learning_rate": LEARNING_RATE,
        "manual_reference_steps": REFERENCE_STEPS,
        "manual_reference_scope": "compare at the same autodiff-trained parameters; no separate manual training trajectory",
        "training_gate": "all 4 XOR training cases correct and final mean BCE < 0.03 in every declared seed",
        "selection": "fixtures, tolerances, seeds, steps, and learning rate fixed before execution",
        "generalization_claim": "none; every XOR input is training data"},
        "runtime": {"python": platform.python_version(), "implementation": platform.python_implementation(),
                    "system": platform.system(), "machine": platform.machine()},
        "source_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sources.items()},
        "gradient_cases": cases, "shared_graph_control": control, "training": training, "passed": passed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        result = experiment()
        rendered = json.dumps(result, indent=2, allow_nan=False)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(rendered)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
