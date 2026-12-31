"""Execute the fixed exact array-algebra protocol and compare saved evidence."""

import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import platform

import arrays as a

HERE = Path(__file__).resolve().parent


def encode(value):
    if isinstance(value, F):
        return str(value)
    if isinstance(value, (tuple, list)):
        return [encode(x) for x in value]
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    return value


def objective(left, right):
    """Separate scalar expression for the fixed 2x3 times 3x2 fixture."""
    g = (2, -1, 3, 4)
    return sum((g[2*i+j]*sum((left[3*i+k]*right[2*k+j] for k in range(3)), F(0))
                for i in range(2) for j in range(2)), F(0))


def run():
    checks = {}

    def check(name, actual, expected):
        checks[name] = {"actual": encode(actual), "expected": encode(expected), "passed": actual == expected}

    left = a.make((2, 3), [1, 2, 3, 4, 5, 6])
    right = a.make((3, 2), [1, 0, 0, 1, 1, 1])
    upstream = a.make((2, 2), [2, -1, 3, 4])
    bias = a.make((1, 3), [10, 20, 30])
    product = a.matmul(left, right)
    grad_left, grad_right = a.matmul_pullback(left, right, upstream)
    bias_gradient = a.broadcast_pullback(left, bias[0])
    check("product", a.values(product), tuple(map(F, [4, 5, 10, 11])))
    check("left_gradient", a.values(grad_left), tuple(map(F, [2, -1, 1, 3, 4, 7])))
    check("right_gradient", a.values(grad_right), tuple(map(F, [14, 15, 19, 18, 24, 21])))
    check("broadcast_add", a.values(a.add(left, bias)), tuple(map(F, [11, 22, 33, 14, 25, 36])))
    check("bias_gradient", a.values(bias_gradient), tuple(map(F, [5, 7, 9])))
    check("column_sum", a.values(a.sum_axes(left, (0,))), tuple(map(F, [5, 7, 9])))
    check("row_sum", a.values(a.sum_axes(left, (1,))), tuple(map(F, [6, 15])))
    check("keepdims_shape", a.sum_axes(left, (0,), True)[0], (1, 3))
    check("full_mean", a.get(a.mean_axes(left, (0, 1)), ()), F(7, 2))
    transposed = a.transpose(left)
    check("transpose_values", a.values(transposed), tuple(map(F, [1, 4, 2, 5, 3, 6])))
    check("transpose_shares_buffer", transposed[3] is left[3], True)
    check("double_transpose", a.transpose(transposed), left)
    check("materialized_order", a.materialize(transposed), a.make((3, 2), [1, 4, 2, 5, 3, 6]))
    check("reshape_logical_order", a.reshape(transposed, (6,)), a.make((6,), [1, 4, 2, 5, 3, 6]))
    check("empty_reduction", a.sum_axes(a.make((2, 0, 3), []), (1,)), a.make((2, 3), [0]*6))
    check("zero_one_broadcast", a.broadcast_shape((0, 3), (1, 3)), (0, 3))
    check("empty_broadcast_pullback", a.broadcast_pullback(a.make((0, 3), []), (1, 3)), a.make((1, 3), [0]*3))
    check("scalar_broadcast_pullback", a.get(a.broadcast_pullback(left, ()), ()), F(21))
    check("broadcast_adjoint_forward", a.inner(a.broadcast_to(bias, left[0]), left), F(460))
    check("broadcast_adjoint_reverse", a.inner(bias, bias_gradient), F(460))
    da = a.make(left[0], [1, -2, 3, 0, 2, -1])
    db = a.make(right[0], [2, 1, -1, 0, 3, -2])
    differential = a.add(a.matmul(da, right), a.matmul(left, db))
    check("matmul_adjoint_forward", a.inner(upstream, differential), F(62))
    check("matmul_adjoint_reverse", a.inner(da, grad_left)+a.inner(db, grad_right), F(62))
    for side, original, expected in (("left", a.values(left), a.values(grad_left)),
                                      ("right", a.values(right), a.values(grad_right))):
        for h in (F(1, 2), F(1, 1000)):
            for coordinate, target in enumerate(expected):
                plus, minus = list(original), list(original)
                plus[coordinate] += h
                minus[coordinate] -= h
                if side == "left":
                    numerical = (objective(plus, a.values(right))-objective(minus, a.values(right)))/(2*h)
                else:
                    numerical = (objective(a.values(left), plus)-objective(a.values(left), minus))/(2*h)
                check(f"central_{side}_{h}_{coordinate}", numerical, target)
    try:
        a.mean_axes(a.make((2, 0, 3), []), (1,))
    except ValueError:
        mean_rejected = True
    else:
        mean_rejected = False
    check("empty_mean_rejected", mean_rejected, True)
    controls = {
        "missing_broadcast_sum": {"wrong": [1, 2, 3], "correct": [5, 7, 9], "rejected": a.values(bias_gradient) != (F(1), F(2), F(3))},
        "extra_mean_divisor": {"wrong": encode(tuple(x/2 for x in a.values(bias_gradient))), "correct": [5, 7, 9], "rejected": tuple(x/2 for x in a.values(bias_gradient)) != a.values(bias_gradient)},
        "max_axis_rule": {"wrong": [1, 3], "correct": [0, 3], "rejected": a.broadcast_shape((0, 3), (1, 3)) != (1, 3)},
    }
    return {"schema_version": 1, "arithmetic": "exact fractions; immutable element-stride views",
            "runtime": {"python": platform.python_version(), "implementation": platform.python_implementation(),
                        "system": platform.system(), "machine": platform.machine()},
            "source_sha256": {name: hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                              for name in ("arrays.py", "experiment.py", "test_arrays.py", "PROTOCOL.md")},
            "checks": checks, "negative_controls": controls,
            "passed": all(item["passed"] for item in checks.values()) and all(item["rejected"] for item in controls.values())}


def check_saved(actual, saved):
    if not actual["passed"]:
        raise ValueError("a declared mathematical gate or control failed")
    if not isinstance(saved, dict):
        raise ValueError("saved evidence must be an object")
    for key in ("runtime", "source_sha256"):
        if actual[key] != saved.get(key):
            raise ValueError(f"saved {key} differs; inspect evidence before replacing it")
    if actual != saved:
        raise ValueError("saved result differs despite matching runtime and source")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    actual = run()
    if args.check:
        try:
            check_saved(actual, json.loads((HERE/"results.json").read_text(encoding="utf-8")))
        except (OSError, ValueError) as error:
            parser.exit(1, f"FAIL: {error}\n")
        print("PASS: exact array experiment and saved evidence match")
    else:
        print(json.dumps(actual, indent=2))
    return 0 if actual["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
