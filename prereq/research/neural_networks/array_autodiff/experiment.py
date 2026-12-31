"""Fixed generic-array and dense-network comparisons declared in PROTOCOL.md."""

import importlib.util
import math
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ad = _load(HERE / "engine.py", "array_reverse_mode_engine")
ref = _load(HERE.parent / "arrays/experiment.py", "array_reverse_mode_references")
scalar = ref.ad
GENERIC = (
    {"name": "shared_tanh_square", "shapes": [(2, 3), (3,), ()],
     "flat": [1, -2, .5, .25, 1.5, -1, .2, -.3, .4, 1.25], "seed": 1.0},
    {"name": "rank3_broadcast", "shapes": [(2, 1, 3), (1, 4, 1), ()],
     "flat": [1, -2, 3, .5, 4, -1, .25, 1, -.5, 2, -.2], "seed": [1, -2, .5, 3]},
    {"name": "nonsquare_matmul_mean", "shapes": [(2, 3), (3, 4), (1, 4)],
     "flat": [1, -2, .5, .25, 1.5, -1, .2, -.5, 1, .3, .7, .4, -.6, 1.2,
              -.8, .9, .1, -.2, .1, -.2, .3, -.4], "seed": [[2], [-1]]},
    {"name": "elementary_chain", "shapes": [(3,)], "flat": [-.8, .3, 1.1], "seed": 1.0},
)


def array_graph(case, flat):
    tape, leaves, offset = ad.Tape(), [], 0
    for shape in case["shapes"]:
        size = math.prod(shape)
        leaves.append(tape.leaf(np.array(flat[offset:offset + size], dtype=np.float64).reshape(shape)))
        offset += size
    if offset != len(flat):
        raise ValueError("flat fixture shape/count mismatch")
    name = case["name"]
    if name == "shared_tanh_square":
        x, b, scale = leaves
        hidden = tape.tanh(tape.mul(tape.add(x, b), scale))
        output = tape.mean(tape.mul(hidden, hidden))
    elif name == "rank3_broadcast":
        a, b, c = leaves
        output = tape.sum(tape.tanh(tape.add(tape.mul(a, b), c)), axis=(0, 2))
    elif name == "nonsquare_matmul_mean":
        a, b, bias = leaves
        output = tape.mean(tape.add(tape.matmul(a, b), bias), axis=1, keepdims=True)
    else:
        x, = leaves
        output = tape.sum(tape.add(tape.sub(tape.log(tape.exp(x)), tape.neg(x)), tape.mul(x, x)))
    return tape, output, leaves


def indexed_reference(case, flat):
    """Separate Python/math forward expression and hand-derived indexed gradients."""
    name = case["name"]
    gradient = [0.0] * len(flat)
    if name == "shared_tanh_square":
        values, scale = [], flat[9]
        for i in range(2):
            for j in range(3):
                index = 3 * i + j
                total = flat[index] + flat[6 + j]
                hidden = math.tanh(total * scale)
                values.append(hidden * hidden)
                derivative = 2 * hidden * (1 - hidden * hidden) / 6
                gradient[index] += derivative * scale
                gradient[6 + j] += derivative * scale
                gradient[9] += derivative * total
        output = [sum(values) / 6]
        objective = output[0]
    elif name == "rank3_broadcast":
        output = [0.0] * 4
        for i in range(2):
            for j in range(4):
                for k in range(3):
                    index = i * 3 + k
                    hidden = math.tanh(flat[index] * flat[6 + j] + flat[10])
                    output[j] += hidden
                    derivative = case["seed"][j] * (1 - hidden * hidden)
                    gradient[index] += derivative * flat[6 + j]
                    gradient[6 + j] += derivative * flat[index]
                    gradient[10] += derivative
        objective = sum(seed * value for seed, value in zip(case["seed"], output))
    elif name == "nonsquare_matmul_mean":
        output = []
        for i in range(2):
            row = []
            for j in range(4):
                row.append(sum(flat[3 * i + k] * flat[6 + 4 * k + j] for k in range(3)) + flat[18 + j])
                derivative = case["seed"][i][0] / 4
                for k in range(3):
                    gradient[3 * i + k] += derivative * flat[6 + 4 * k + j]
                    gradient[6 + 4 * k + j] += derivative * flat[3 * i + k]
                gradient[18 + j] += derivative
            output.append(sum(row) / 4)
        objective = sum(case["seed"][i][0] * output[i] for i in range(2))
    else:
        output = [sum(math.log(math.exp(x)) - (-x) + x * x for x in flat)]
        objective = output[0]
        gradient = [2 + 2 * x for x in flat]
    return {"output_flat": output, "objective": objective, "gradient": gradient}


def scalar_reference(case, flat):
    """Build this scalarization from scalar primitives, never array pullbacks."""
    tape = []
    nodes = [scalar.leaf(tape, value) for value in flat]
    add = lambda a, b: scalar.add(tape, a, b)
    mul = lambda a, b: scalar.mul(tape, a, b)
    constant = lambda number: scalar.leaf(tape, number)
    name = case["name"]
    terms = []
    if name == "shared_tanh_square":
        for i in range(2):
            for j in range(3):
                hidden = scalar.tanh(tape, mul(add(nodes[3 * i + j], nodes[6 + j]), nodes[9]))
                terms.append(mul(hidden, hidden))
        output = scalar.mean_nodes(tape, terms)
    elif name == "rank3_broadcast":
        for j in range(4):
            for i in range(2):
                for k in range(3):
                    hidden = scalar.tanh(tape, add(mul(nodes[3 * i + k], nodes[6 + j]), nodes[10]))
                    terms.append(mul(constant(case["seed"][j]), hidden))
        output = scalar.sum_nodes(tape, terms)
    elif name == "nonsquare_matmul_mean":
        for i in range(2):
            row = []
            for j in range(4):
                products = [mul(nodes[3 * i + k], nodes[6 + 4 * k + j]) for k in range(3)]
                row.append(add(scalar.sum_nodes(tape, products), nodes[18 + j]))
            terms.append(mul(constant(case["seed"][i][0]), scalar.mean_nodes(tape, row)))
        output = scalar.sum_nodes(tape, terms)
    else:
        for node in nodes:
            identity = scalar.log(tape, scalar.exp(tape, node))
            terms.append(add(add(identity, scalar.neg(tape, scalar.neg(tape, node))), mul(node, node)))
        output = scalar.sum_nodes(tape, terms)
    gradient = scalar.backward(tape, output)
    return {"objective": scalar.value(tape, output), "gradient": [gradient[node] for node in nodes]}


def finite_difference(flat, objective, epsilon=1e-5):
    if not ref.ad.finite_number(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    result, shift, asymmetry = [], [], []
    for index, value in enumerate(flat):
        upper, lower = list(flat), list(flat)
        upper[index], lower[index] = value + epsilon, value - epsilon
        hi, lo = upper[index], lower[index]
        if not all(math.isfinite(v) for v in (hi, lo)) or hi == value or lo == value:
            raise ValueError("invalid or collapsed finite-difference stencil")
        span = hi - lo
        high_value, low_value = objective(upper), objective(lower)
        if not math.isfinite(span) or span <= 0 or not all(math.isfinite(v) for v in (high_value, low_value)):
            raise ValueError("nonfinite finite-difference input")
        estimate = (high_value - low_value) / span
        if not math.isfinite(estimate):
            raise ValueError("nonfinite finite-difference estimate")
        result.append(estimate)
        plus, minus = hi - value, value - lo
        shift.append(abs((plus - minus) / 2))
        asymmetry.append(abs(plus - minus) / span)
    return {"gradient": result, "max_absolute_midpoint_shift": max(shift),
            "max_relative_half_step_asymmetry": max(asymmetry)}


def flattened(gradients, leaves):
    return [value for node in leaves for value in gradients[node].ravel().tolist()]


def generic_case(case):
    tape, output, leaves = array_graph(case, case["flat"])
    seed = np.array(case["seed"], dtype=np.float64)
    values = tape.value(output).ravel().tolist()
    objective = sum(a * b for a, b in zip(values, seed.ravel().tolist()))
    gradient = flattened(tape.backward(output, seed), leaves)
    manual = indexed_reference(case, case["flat"])
    reference = scalar_reference(case, case["flat"])
    numerical = finite_difference(case["flat"], lambda flat: indexed_reference(case, flat)["objective"])
    repeat = flattened(tape.backward(output, seed), leaves)
    doubled = flattened(tape.backward(output, np.array(2 * seed, dtype=np.float64)), leaves)
    compare = ref.comparison
    checks = {"output_indexed": compare(values, manual["output_flat"]),
              "objective_scalar_ad": compare([objective], [reference["objective"]]),
              "gradient_manual": compare(gradient, manual["gradient"]),
              "gradient_scalar_ad": compare(gradient, reference["gradient"]),
              "gradient_finite_difference": compare(gradient, numerical["gradient"], 1e-8, 1e-5),
              "repeated_backward": compare(repeat, gradient),
              "doubled_seed": compare(doubled, [2 * value for value in gradient])}
    return {**case, "coordinates": len(case["flat"]), "nodes": tape.size,
            "output_shape": tape.value(output).shape, "output_flat": values,
            "objective": objective, "gradient": gradient, "indexed_reference": manual,
            "scalar_reference": reference, "finite_difference": numerical, "checks": checks}


def dense(parameters, d, h, examples):
    model = ref.net.pack(parameters, d, h)
    x, targets = ref.arrays(examples)
    tape = ad.Tape()
    inputs = tape.leaf(x)
    nodes = [tape.leaf(model[key]) for key in ref.net.KEYS]
    w1, b1, w2, b2 = nodes
    hidden = tape.tanh(tape.add(tape.matmul(inputs, tape.transpose(w1)), b1))
    logits = tape.add(tape.matmul(hidden, w2), b2)
    loss = tape.mean(tape.binary_loss(logits, targets))
    gradient = flattened(tape.backward(loss), nodes)
    return {"loss": float(tape.value(loss)), "logits": tape.value(logits).ravel().tolist(),
            "gradient": gradient}


def network_case(case):
    d, h, examples = case["inputs"], case["hidden"], case["examples"]
    parameters = ref.initial_parameters(d, h, case["seed"])
    actual = dense(parameters, d, h, examples)
    model = ref.net.pack(parameters, d, h)
    x, targets = ref.arrays(examples)
    manual_array = ref.net.loss_and_gradients(model, x, targets)
    array_gradient = ref.net.unpack(manual_array["gradient"])
    scalar_loss, scalar_gradient = ref.manual.Network(d, h, parameters).loss_and_gradients(examples)
    scalar_ad = ref.scalar_ad(parameters, d, h, examples)
    numerical = ref.finite_differences(parameters, d, h, examples)
    updated, _ = ref.net.step(model, x, targets, .5)
    duplicate = dense(parameters, d, h, examples + examples)
    reverse = dense(parameters, d, h, examples[::-1])
    compare = ref.comparison
    checks = {
        "loss_manual_array": compare([actual["loss"]], [manual_array["loss"]]),
        "logits_manual_array": compare(actual["logits"], manual_array["logits"].ravel().tolist()),
        "gradient_manual_array": compare(actual["gradient"], array_gradient),
        "loss_manual_scalar": compare([actual["loss"]], [scalar_loss]),
        "gradient_manual_scalar": compare(actual["gradient"], scalar_gradient),
        "loss_scalar_ad": compare([actual["loss"]], [scalar_ad["loss"]]),
        "logits_scalar_ad": compare(actual["logits"], scalar_ad["logits"]),
        "gradient_scalar_ad": compare(actual["gradient"], scalar_ad["gradient"]),
        "gradient_finite_difference": compare(actual["gradient"], numerical["gradient"], 1e-8, 1e-5),
        "one_update": compare([p - .5 * g for p, g in zip(parameters, actual["gradient"])], ref.net.unpack(updated)),
        "duplicate_loss": compare([duplicate["loss"]], [actual["loss"]]),
        "duplicate_gradient": compare(duplicate["gradient"], actual["gradient"]),
        "reverse_loss": compare([reverse["loss"]], [actual["loss"]]),
        "reverse_gradient": compare(reverse["gradient"], actual["gradient"]),
    }
    return {**case, "parameters": parameters, "parameter_count": len(parameters), "actual": actual,
            "manual_array": {"loss": manual_array["loss"], "gradient": array_gradient,
                             "logits": manual_array["logits"].ravel().tolist()},
            "manual_scalar": {"loss": scalar_loss, "gradient": scalar_gradient},
            "scalar_ad": scalar_ad, "finite_difference": numerical, "checks": checks}


def controls():
    rank3 = indexed_reference(GENERIC[1], GENERIC[1]["flat"])["gradient"][6:10]
    missing_sum = ref.comparison([value / 6 for value in rank3], rank3)
    shared_tape = ad.Tape()
    x = shared_tape.leaf(np.array(3.0, dtype=np.float64))
    shared_output = shared_tape.add(shared_tape.mul(x, x), x)
    correct_shared = float(shared_tape.backward(shared_output)[x])
    # Deliberately faulty tiny reverse traversal: a dictionary drops the second
    # edge to node zero in x*x. Correct tapes preserve repeated edge slots.
    faulty_edges = ((), ((0, 3.0), (0, 3.0)), ((1, 1.0), (0, 1.0)))
    faulty_adjoint = [0.0, 0.0, 1.0]
    for index in (2, 1):
        for parent, factor in dict(faulty_edges[index]).items():
            faulty_adjoint[parent] += faulty_adjoint[index] * factor
    wrong_shared = faulty_adjoint[0]
    shared = ref.comparison([wrong_shared], [correct_shared])
    shape_error = False
    try:
        np.ones((2, 4), dtype=np.float64) @ np.ones((3, 4), dtype=np.float64)
    except ValueError:
        shape_error = True
    mean_gradient = indexed_reference(GENERIC[2], GENERIC[2]["flat"])["gradient"]
    double_mean = ref.comparison([value / 4 for value in mean_gradient], mean_gradient)
    tape, output, _ = array_graph(GENERIC[2], GENERIC[2]["flat"])
    seed_rejected = False
    try:
        tape.backward(output, np.ones((2,), dtype=np.float64))
    except ValueError:
        seed_rejected = True
    return {"broadcast_mean_instead_of_sum": {"detected": not missing_sum["passed"], "comparison": missing_sum},
            "drop_repeated_parent_edge": {"detected": not shared["passed"], "wrong": wrong_shared,
                                          "correct": correct_shared, "comparison": shared},
            "missing_matmul_transpose": {"detected": shape_error, "wrong_shapes": [[2, 4], [3, 4]]},
            "mean_twice": {"detected": not double_mean["passed"], "comparison": double_mean},
            "broadcast_seed": {"detected": seed_rejected, "output_shape": [2, 1], "wrong_seed_shape": [2],
                               "accidental_broadcast_shape": [2, 2]}}


def run_experiment():
    generic = [generic_case(case) for case in GENERIC]
    networks = [network_case(case) for case in ref.CASES]
    wrong = controls()
    checks = [check for case in generic + networks for check in case["checks"].values()]
    passed = sum(check["passed"] for check in checks)
    detected = sum(control["detected"] for control in wrong.values())
    return {"protocol": "array_reverse_mode_v1", "ordinary_atol": 1e-12, "ordinary_rtol": 1e-10,
            "finite_difference_epsilon": 1e-5, "finite_difference_atol": 1e-8, "finite_difference_rtol": 1e-5,
            "generic_cases": generic, "network_cases": networks, "negative_controls": wrong,
            "summary": {"declared_comparison_groups": 84, "actual_comparison_groups": len(checks),
                        "passed_comparison_groups": passed, "generic_leaf_coordinates": 46,
                        "network_parameter_coordinates": 44, "declared_controls": 5, "detected_controls": detected},
            "passed": len(checks) == 84 and passed == 84 and detected == 5}
