"""Audit explicit neural-network gradients with a fixed finite-difference protocol.

The sweep is diagnostic only: its best epsilon is never selected automatically.
The fixed primary epsilon and negative controls determine the audit's exit code.
No training, library mutation, or external dependencies are involved.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform

from network import Network, binary_loss, finite_number


EPSILONS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)
PRIMARY_EPSILON = 1e-5
ABSOLUTE_TOLERANCE = 1e-8
RELATIVE_TOLERANCE = 1e-5
SIGNAL_FLOOR = 1e-3
CASES = (
    {"name": "d1_h2_seed2", "inputs": 1, "hidden": 2, "seed": 2,
     "examples": (((-0.8,), 0.0), ((0.4,), 1.0), ((1.3,), 1.0))},
    {"name": "d2_h3_seed7", "inputs": 2, "hidden": 3, "seed": 7,
     "examples": (((0.2, -0.7), 1.0), ((1.3, 0.4), 0.0), ((-0.8, 0.6), 1.0))},
    {"name": "d3_h2_seed19", "inputs": 3, "hidden": 2, "seed": 19,
     "examples": (((-0.4, 0.7, 1.1), 0.0), ((0.9, -0.6, 0.3), 1.0),
                  ((1.2, 0.2, -0.8), 1.0), ((-0.7, -0.1, 0.5), 0.0))},
)


def finite_vector(values, name):
    if (not isinstance(values, (list, tuple)) or not values
            or not all(finite_number(value) for value in values)):
        raise ValueError(f"{name} must be a nonempty list or tuple of finite numbers")
    return [float(value) for value in values]


def difference_details(function, parameters, epsilon):
    """Differentiate a scalar function using separate copies of each perturbed point.

    The caller's parameter list is never mutated, including on evaluation failure.
    Evaluation errors identify which coordinate and side were being inspected.
    """
    point = finite_vector(parameters, "parameters")
    if not callable(function):
        raise ValueError("the objective must be callable")
    if (not finite_number(epsilon) or epsilon <= 0
            or not finite_number(2 * epsilon)):
        raise ValueError("epsilon must be finite, positive, and have a finite double")
    derivatives, stencils = [], []
    for index, value in enumerate(point):
        plus, minus = list(point), list(point)
        plus[index], minus[index] = value + epsilon, value - epsilon
        if (not finite_number(plus[index]) or not finite_number(minus[index])
                or plus[index] == value or minus[index] == value):
            raise ValueError(f"epsilon is not representable at coordinate {index}")
        plus_step, minus_step = plus[index] - value, value - minus[index]
        span = plus[index] - minus[index]
        if not math.isfinite(span) or span <= 0:
            raise ValueError(f"nonfinite perturbation span at coordinate {index}")
        stencils.append({"index": index, "plus_step": plus_step, "minus_step": minus_step,
                         "span": span, "midpoint_offset": (plus_step - minus_step) / 2,
                         "relative_step_asymmetry": abs(plus_step - minus_step) / span})
        values = []
        for side, perturbed in (("plus", plus), ("minus", minus)):
            try:
                result = function(perturbed)
            except (ValueError, OverflowError, ZeroDivisionError) as error:
                raise ValueError(f"objective failed at coordinate {index} ({side}): {error}") from error
            if not finite_number(result):
                raise ValueError(f"nonfinite objective at coordinate {index} ({side})")
            values.append(float(result))
        # Use the distance between representable points, rather than assuming
        # their separation equals the nominal 2*epsilon exactly. An asymmetric
        # pair estimates the derivative at its shifted midpoint; expose the shift.
        derivative = (values[0] - values[1]) / span
        if not math.isfinite(derivative):
            raise ValueError(f"nonfinite finite difference at coordinate {index}")
        derivatives.append(derivative)
    return derivatives, stencils


def central_difference(function, parameters, epsilon):
    """Return derivatives; difference_details additionally reports actual stencils."""
    return difference_details(function, parameters, epsilon)[0]


def mean_loss(inputs, hidden, parameters, examples):
    """Evaluate the scalar objective through forward/loss code, without backprop.

    This oracle shares Network.forward and binary_loss with the implementation
    under audit. It tests backward consistency, not independent forward correctness.
    """
    if not isinstance(examples, (list, tuple)) or not examples:
        raise ValueError("examples must be a nonempty list or tuple")
    network = Network(inputs, hidden, parameters)
    total = 0.0
    for example in examples:
        if (not isinstance(example, (list, tuple)) or len(example) != 2
                or not isinstance(example[0], (list, tuple))):
            raise ValueError("each example must contain an input sequence and a target")
        x, target = example
        _, logit = network.forward(x)
        total += binary_loss(logit, target)
    result = total / len(examples)
    if not finite_number(result):
        raise ValueError("nonfinite mean loss")
    return result


def parameter_labels(inputs, hidden):
    return ([f"W[{j},{k}]" for j in range(hidden) for k in range(inputs)]
            + [f"hidden_bias[{j}]" for j in range(hidden)]
            + [f"output_weight[{j}]" for j in range(hidden)] + ["output_bias"])


def compare_gradients(claimed, numerical, labels, atol=ABSOLUTE_TOLERANCE,
                      rtol=RELATIVE_TOLERANCE):
    """Accept a coordinate iff |g-n| <= atol + rtol*max(|g|,|n|)."""
    claimed = finite_vector(claimed, "claimed gradients")
    numerical = finite_vector(numerical, "numerical gradients")
    if len(claimed) != len(numerical) or len(labels) != len(claimed):
        raise ValueError("gradient and label lengths must match")
    if (not finite_number(atol) or atol <= 0
            or not finite_number(rtol) or rtol < 0):
        raise ValueError("atol must be positive and rtol nonnegative, both finite")
    coordinates = []
    for index, (g, n) in enumerate(zip(claimed, numerical)):
        error = abs(g - n)
        allowance = atol + rtol * max(abs(g), abs(n))
        scaled = error / allowance
        if not all(math.isfinite(value) for value in (error, allowance, scaled)):
            raise ValueError("nonfinite gradient comparison")
        coordinates.append({"index": index, "label": labels[index],
                            "claimed": g, "finite_difference": n,
                            "absolute_error": error, "allowed_error": allowance,
                            "scaled_error": scaled})
    worst_absolute = max(coordinates, key=lambda coordinate: coordinate["absolute_error"])
    worst_scaled = max(coordinates, key=lambda coordinate: coordinate["scaled_error"])
    failures = [coordinate["index"] for coordinate in coordinates
                if coordinate["absolute_error"] > coordinate["allowed_error"]]
    return {"parameter_count": len(claimed),
            "max_absolute_error": worst_absolute["absolute_error"],
            "max_scaled_error": worst_scaled["scaled_error"],
            "worst_absolute_coordinate": worst_absolute,
            "worst_scaled_coordinate": worst_scaled,
            "failed_coordinate_indices": failures,
            "within_tolerance": not failures}


def audit_case(case):
    network = Network.initialize(case["inputs"], case["hidden"], case["seed"])
    parameters = list(network.parameters)
    examples = case["examples"]
    labels = parameter_labels(network.inputs, network.hidden)
    loss, analytical = network.loss_and_gradients(examples)
    objective = lambda p: mean_loss(network.inputs, network.hidden, p, examples)
    if objective(parameters) != loss:
        raise ValueError("scalar objective and analytical routine disagree on the starting loss")
    magnitude = max(abs(value) for value in analytical)
    sweep = []
    primary = None
    for epsilon in EPSILONS:
        numerical, stencils = difference_details(objective, parameters, epsilon)
        comparison = compare_gradients(analytical, numerical, labels)
        sweep.append({"epsilon": epsilon, "numerical_gradient": numerical,
                      "stencils": stencils,
                      "max_relative_step_asymmetry": max(s["relative_step_asymmetry"] for s in stencils),
                      "max_absolute_midpoint_offset": max(abs(s["midpoint_offset"]) for s in stencils),
                      **comparison})
        if epsilon == PRIMARY_EPSILON:
            primary = sweep[-1]
    if primary is None:
        raise ValueError("the primary epsilon must occur in the declared sweep")
    controls = []
    for name, faulty in (("reversed_sign", [-value for value in analytical]),
                         ("double_averaging", [value / len(examples) for value in analytical])):
        comparison = compare_gradients(faulty, primary["numerical_gradient"], labels)
        controls.append({"name": name, "epsilon": PRIMARY_EPSILON,
                         "claimed_gradient": faulty, **comparison,
                         "detected": not comparison["within_tolerance"]})
    if network.parameters != parameters:
        raise ValueError("audit changed the source network's parameters")
    return {
        "name": case["name"], "inputs": network.inputs, "hidden": network.hidden,
        "seed": case["seed"], "batch_size": len(examples), "examples": examples,
        "parameter_count": len(parameters), "parameter_labels": labels,
        "parameters": parameters, "starting_mean_loss": loss,
        "analytical_gradient": analytical,
        "max_absolute_analytical_gradient": magnitude,
        "min_absolute_analytical_gradient": min(abs(value) for value in analytical),
        "signal_guard_passed": magnitude >= SIGNAL_FLOOR,
        "primary_check_passed": primary["within_tolerance"],
        "sweep": sweep, "negative_controls": controls,
    }


def audit():
    cases = [audit_case(case) for case in CASES]
    here = Path(__file__).resolve().parent
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (here / "network.py", here / "gradient_audit.py")}
    return {
        "schema": 1,
        "protocol": {
            "name": "dense_tanh_mean_bce_gradient_audit_v1",
            "data_origin": "authored synthetic fixtures; no downloaded or held-out observations",
            "initialization": "Network.initialize(inputs, hidden, seed), no training or parameter edits",
            "epsilons": EPSILONS, "primary_epsilon": PRIMARY_EPSILON,
            "absolute_tolerance": ABSOLUTE_TOLERANCE, "relative_tolerance": RELATIVE_TOLERANCE,
            "criterion": "abs(g-n) <= atol + rtol * max(abs(g),abs(n)) for every coordinate",
            "scaled_error": "abs(g-n) / (atol + rtol * max(abs(g),abs(n)))",
            "signal_floor_on_max_absolute_analytical_gradient": SIGNAL_FLOOR,
            "finite_difference": "(L(theta_plus)-L(theta_minus))/(theta_plus_i-theta_minus_i), using actual representable points",
            "stencil_scope": "nominally centered at theta; actual half-steps and midpoint shifts are recorded; collapsed perturbations are rejected",
            "selection_rule": "No epsilon is selected from the sweep; only fixed primary epsilon gates acceptance.",
            "negative_controls": {"reversed_sign": "replace each analytical gradient g by -g",
                                  "double_averaging": "replace each mean-loss gradient g by g/batch_size"},
            "oracle_scope": "finite differences share forward and binary_loss; no backprop call in perturbed loss evaluation",
            "pass_rule": "all primary checks and signal guards pass, and both controls are detected in every case",
        },
        "runtime": {"python": platform.python_version(), "implementation": platform.python_implementation(),
                    "system": platform.system(), "machine": platform.machine()},
        "source_sha256": hashes,
        "cases": cases,
        "passed": all(case["primary_check_passed"] and case["signal_guard_passed"]
                      and all(control["detected"] for control in case["negative_controls"])
                      for case in cases),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        result = audit()
        rendered = json.dumps(result, indent=2, allow_nan=False)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(rendered)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
