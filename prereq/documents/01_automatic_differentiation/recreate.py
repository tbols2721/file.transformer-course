"""Recreate Baydin et al. Tables 2/3 with functional scalar AD and explicit traces.

See SOURCE.md for attribution and PROTOCOL.md for the predeclared experiment.
Only the standard library is used; the course's other AD engine is not imported.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import sys


HERE = Path(__file__).resolve().parent
POINT = (2.0, 5.0)
DIRECTIONS = ((1.0, 0.0), (0.0, 1.0), (2.0, -3.0))
SEEDS = (1.0, -0.5, 0.0)
AD_ATOL, AD_RTOL = 1e-12, 1e-12
FD_ATOL, FD_RTOL, EPSILON = 1e-8, 1e-7, 1e-5
LABELS = ("v-1", "v0", "v1", "v2", "v3", "v4", "v5")
EXPRESSIONS = ("x1", "x2", "log(v-1)", "v-1 * v0", "sin(v0)", "v1 + v2", "v4 - v3")


def number(value):
    """Convert a finite plain int/float to float; booleans are not numbers here."""
    if type(value) not in (int, float):
        raise ValueError("expected a finite int or float, not a boolean")
    try:
        converted = float(value)
    except OverflowError as error:
        raise ValueError("number cannot be represented as a finite float") from error
    if not math.isfinite(converted):
        raise ValueError("nonfinite number")
    return converted


def dual(primal, tangent=0.0):
    return number(primal), number(tangent)


def _pair(pair):
    if type(pair) is not tuple or len(pair) != 2:
        raise ValueError("a dual pair must be a two-item tuple")
    return dual(*pair)


def d_add(left, right):
    a, da = _pair(left)
    b, db = _pair(right)
    return dual(a + b, da + db)


def d_sub(left, right):
    a, da = _pair(left)
    b, db = _pair(right)
    return dual(a - b, da - db)


def d_mul(left, right):
    a, da = _pair(left)
    b, db = _pair(right)
    return dual(a * b, da * b + a * db)


def d_log(pair):
    a, da = _pair(pair)
    if a <= 0:
        raise ValueError("real logarithm requires a positive primal")
    local = number(1.0 / a)
    return dual(math.log(a), local * da)


def d_sin(pair):
    a, da = _pair(pair)
    return dual(math.sin(a), math.cos(a) * da)


def _vector2(values):
    if type(values) not in (list, tuple) or len(values) != 2:
        raise ValueError("expected two finite coordinates in a list or tuple")
    return tuple(number(value) for value in values)


def _point(point):
    x1, x2 = _vector2(point)
    if x1 <= 0:
        raise ValueError("x1 must be positive")
    return x1, x2


def forward_trace(point=POINT, direction=DIRECTIONS[0]):
    """Return all seven paper nodes, with one directional tangent per node."""
    x1, x2 = _point(point)
    dx1, dx2 = _vector2(direction)
    pairs = [dual(x1, dx1), dual(x2, dx2)]
    pairs.append(d_log(pairs[0]))
    pairs.append(d_mul(pairs[0], pairs[1]))
    pairs.append(d_sin(pairs[1]))
    pairs.append(d_add(pairs[2], pairs[3]))
    pairs.append(d_sub(pairs[5], pairs[4]))
    return [{"node": name, "expression": expression, "primal": pair[0], "tangent": pair[1]}
            for name, expression, pair in zip(LABELS, EXPRESSIONS, pairs)]


def paper_tape(point=POINT):
    """A separate scalar forward implementation recording local partials."""
    x1, x2 = _point(point)
    tape = [(x1, ()), (x2, ())]
    tape.append((number(math.log(x1)), ((0, number(1.0 / x1)),)))
    tape.append((number(x1 * x2), ((0, x2), (1, x1))))
    tape.append((number(math.sin(x2)), ((1, number(math.cos(x2))),)))
    tape.append((number(tape[2][0] + tape[3][0]), ((2, 1.0), (3, 1.0))))
    tape.append((number(tape[5][0] - tape[4][0]), ((5, 1.0), (4, -1.0))))
    return tape


def _validate_tape(tape):
    if type(tape) is not list:
        raise ValueError("tape must be a plain list")
    for index, node in enumerate(tape):
        if type(node) is not tuple or len(node) != 2 or type(node[1]) is not tuple:
            raise ValueError("invalid tape record")
        number(node[0])
        for edge in node[1]:
            if (type(edge) is not tuple or len(edge) != 2 or type(edge[0]) is not int
                    or not 0 <= edge[0] < index):
                raise ValueError("parents must be strictly earlier integer indices")
            number(edge[1])


def backward(tape, output, seed=1.0):
    """Fresh adjoints and per-edge updates; duplicates are distinct occurrences."""
    _validate_tape(tape)
    if type(output) is not int or not 0 <= output < len(tape):
        raise ValueError("output must be an existing integer node index")
    seed = number(seed)
    ancestors, pending = set(), [output]
    while pending:
        node = pending.pop()
        if node not in ancestors:
            ancestors.add(node)
            pending.extend(parent for parent, _ in tape[node][1])
    adjoints, updates = [0.0] * len(tape), []
    adjoints[output] = seed
    for child in range(len(tape) - 1, -1, -1):
        if child not in ancestors:
            continue
        for slot, (parent, partial) in enumerate(tape[child][1]):
            before = adjoints[parent]
            contribution = number(adjoints[child] * partial)
            after = number(before + contribution)
            adjoints[parent] = after
            updates.append({"child": child, "parent": parent, "parent_slot": slot,
                            "child_adjoint": adjoints[child], "local_partial": partial,
                            "before": before, "contribution": contribution, "after": after})
    return {"adjoints": adjoints, "updates": updates}


def reverse_trace(point=POINT, seed=1.0):
    tape = paper_tape(point)
    result = backward(tape, 6, seed)
    return {"seed": number(seed), "value": tape[6][0], "gradient": result["adjoints"][:2],
            "nodes": [{"node": name, "expression": expression, "primal": node[0],
                       "adjoint": adjoint}
                      for name, expression, node, adjoint in zip(
                          LABELS, EXPRESSIONS, tape, result["adjoints"])],
            "updates": [{**update, "child": LABELS[update["child"]],
                         "parent": LABELS[update["parent"]]} for update in result["updates"]]}


def scalar_value(point):
    """Numerical oracle: direct math expression, no pairs or reverse tape."""
    x1, x2 = _point(point)
    return number(math.log(x1) + x1 * x2 - math.sin(x2))


def analytical_gradient(point):
    x1, x2 = _point(point)
    return [number(1.0 / x1 + x2), number(x1 - math.cos(x2))]


def analytical_nodes(point, direction, seed):
    """Closed-form node references, independent of the primitive implementations."""
    x1, x2 = _point(point)
    a, b = _vector2(direction)
    seed = number(seed)
    primals = [x1, x2, math.log(x1), x1*x2, math.sin(x2), math.log(x1)+x1*x2,
               math.log(x1)+x1*x2-math.sin(x2)]
    tangents = [a, b, a/x1, a*x2+b*x1, b*math.cos(x2), a/x1+a*x2+b*x1,
                a*(1/x1+x2)+b*(x1-math.cos(x2))]
    adjoints = [seed*(1/x1+x2), seed*(x1-math.cos(x2)), seed, seed, -seed, seed, seed]
    return {"primals": [number(v) for v in primals], "tangents": [number(v) for v in tangents],
            "adjoints": [number(v) for v in adjoints]}


def finite_difference_gradient(point=POINT, epsilon=EPSILON):
    point = _point(point)
    epsilon = number(epsilon)
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    gradient, stencils = [], []
    for coordinate, center in enumerate(point):
        lower = number(center - epsilon)
        upper = number(center + epsilon)
        if not lower < center < upper:
            raise ValueError("finite-difference perturbation collapsed")
        span = number(upper - lower)
        lower_point, upper_point = list(point), list(point)
        lower_point[coordinate], upper_point[coordinate] = lower, upper
        low_value, high_value = scalar_value(lower_point), scalar_value(upper_point)
        gradient.append(number((high_value - low_value) / span))
        minus_step, plus_step = center-lower, upper-center
        stencils.append({"coordinate": coordinate, "center": center, "lower": lower, "upper": upper,
                         "minus_step": minus_step, "plus_step": plus_step, "span": span,
                         "midpoint_offset": (plus_step-minus_step)/2,
                         "lower_value": low_value, "upper_value": high_value})
    return {"gradient": gradient, "stencils": stencils}


def comparison(actual, reference, atol=AD_ATOL, rtol=AD_RTOL):
    if (type(actual) not in (list, tuple) or type(reference) not in (list, tuple)
            or not actual or len(actual) != len(reference)):
        raise ValueError("comparison requires equally sized nonempty sequences")
    actual, reference = [number(v) for v in actual], [number(v) for v in reference]
    atol, rtol = number(atol), number(rtol)
    if atol <= 0 or rtol < 0:
        raise ValueError("atol must be positive and rtol nonnegative")
    absolute = [number(abs(a-b)) for a, b in zip(actual, reference)]
    allowance = [number(atol + rtol*max(abs(a), abs(b))) for a, b in zip(actual, reference)]
    if any(limit <= 0 for limit in allowance):
        raise ValueError("comparison allowance must be positive")
    scaled = [number(error/limit) for error, limit in zip(absolute, allowance)]
    return {"count": len(actual), "max_absolute_error": max(absolute), "max_scaled_error": max(scaled),
            "worst_scaled_coordinate": max(range(len(scaled)), key=scaled.__getitem__),
            "coordinate_passes": [error <= 1 for error in scaled], "passed": all(error <= 1 for error in scaled)}


def dot(left, right):
    a, b = _vector2(left)
    c, d = _vector2(right)
    return number(a*c + b*d)


def wrong_accumulation_control():
    tape = paper_tape(POINT)
    wrong = [0.0] * len(tape)
    wrong[6] = 1.0
    for child in range(len(tape)-1, -1, -1):
        for parent, partial in tape[child][1]:
            wrong[parent] = wrong[child] * partial  # Intentional bug: should accumulate.
    check = comparison(wrong[:2], analytical_gradient(POINT))
    return {"defect": "assignment instead of accumulation", "gradient": wrong[:2],
            "comparison": check, "expected_wrong_gradient": [0.5, 2.0],
            "detected": wrong[:2] == [0.5, 2.0] and not any(check["coordinate_passes"])}


def recreate():
    analytical = analytical_gradient(POINT)
    numerical = finite_difference_gradient()
    forwards = [forward_trace(POINT, direction) for direction in DIRECTIONS]
    reverses = [reverse_trace(POINT, seed) for seed in SEEDS]
    checks = {}
    forward_runs = []
    for index, (direction, trace) in enumerate(zip(DIRECTIONS, forwards)):
        expected = analytical_nodes(POINT, direction, 1)
        checks[f"forward_{index}_primals"] = comparison([node["primal"] for node in trace], expected["primals"])
        checks[f"forward_{index}_tangents"] = comparison([node["tangent"] for node in trace], expected["tangents"])
        checks[f"forward_{index}_analytical"] = comparison([trace[-1]["tangent"]], [dot(analytical, direction)])
        checks[f"forward_{index}_numerical"] = comparison(
            [trace[-1]["tangent"]], [dot(numerical["gradient"], direction)], FD_ATOL, FD_RTOL)
        forward_runs.append({"direction": list(direction), "trace": trace})
    for index, reverse in enumerate(reverses):
        expected = analytical_nodes(POINT, DIRECTIONS[0], reverse["seed"])
        checks[f"reverse_{index}_primals"] = comparison([node["primal"] for node in reverse["nodes"]], expected["primals"])
        checks[f"reverse_{index}_adjoints"] = comparison([node["adjoint"] for node in reverse["nodes"]], expected["adjoints"])
        for direction_index, (direction, trace) in enumerate(zip(DIRECTIONS, forwards)):
            checks[f"duality_{index}_{direction_index}"] = comparison(
                [reverse["seed"] * trace[-1]["tangent"]], [dot(reverse["gradient"], direction)])
    checks["forward_basis_reverse"] = comparison([trace[-1]["tangent"] for trace in forwards[:2]], reverses[0]["gradient"])
    checks["numerical_analytical"] = comparison(numerical["gradient"], analytical, FD_ATOL, FD_RTOL)
    display = {"value": format(reverses[0]["value"], ".3f"),
               "dx1": format(reverses[0]["gradient"][0], ".3f"),
               "dx2": format(reverses[0]["gradient"][1], ".3f")}
    display_passed = display == {"value": "11.652", "dx1": "5.500", "dx2": "1.716"}
    control = wrong_accumulation_control()
    source_files = ("recreate.py", "test_recreate.py", "PROTOCOL.md", "SOURCE.md")
    return {"schema_version": 1,
            "source": {"url": "https://jmlr.org/papers/v18/17-468.html", "tables": [2, 3],
                       "printed_pages": [10, 13], "verified_date": "2026-10-04"},
            "protocol": {"point": list(POINT), "directions": [list(d) for d in DIRECTIONS],
                         "reverse_seeds": list(SEEDS), "ad_atol": AD_ATOL, "ad_rtol": AD_RTOL,
                         "fd_atol": FD_ATOL, "fd_rtol": FD_RTOL, "fd_epsilon": EPSILON,
                         "fd_scalar_evaluations": 4, "node_order": list(LABELS),
                         "comparison_rule": "abs(a-b) <= atol + rtol*max(abs(a),abs(b))",
                         "mixed_numerical_route": "coordinate finite-difference gradient dotted with direction"},
            "runtime": {"python": platform.python_version(), "implementation": platform.python_implementation(),
                        "system": platform.system(), "machine": platform.machine()},
            "source_sha256": {name: hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in source_files},
            "value": reverses[0]["value"], "analytical_gradient": analytical,
            "forward_runs": forward_runs, "reverse_runs": reverses, "finite_difference": numerical,
            "comparisons": checks, "source_display": {"observed": display, "passed": display_passed},
            "negative_control": control,
            "passed": all(check["passed"] for check in checks.values()) and display_passed and control["detected"]}


def check_saved(result, saved):
    if not result["passed"]:
        raise ValueError("one or more mathematical experiment gates failed")
    if type(saved) is not dict:
        raise ValueError("saved evidence must be a JSON object")
    for field in ("runtime", "source_sha256"):
        if result[field] != saved.get(field):
            raise ValueError(f"saved {field} differs; evidence comparison requires the recorded environment and source")
    if result != saved:
        raise ValueError("saved results differ despite matching recorded runtime and source")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with adjacent saved results.json")
    args = parser.parse_args()
    result = recreate()
    if args.check:
        try:
            saved = json.loads((HERE/"results.json").read_text())
            check_saved(result, saved)
        except (OSError, ValueError) as error:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        print("PASS: recreation and saved evidence match")
    else:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
