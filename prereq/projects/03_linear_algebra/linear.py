"""Small exact-rational linear algebra experiments on authored synthetic data.

Only nonempty rectangular lists/tuples of int or Fraction values are accepted.
Floats and booleans are rejected deliberately. This is a teaching reference,
not a floating-point solver or a large-matrix implementation.
"""

import argparse
from fractions import Fraction
import json


def rational(value):
    if type(value) is int or isinstance(value, Fraction):
        return Fraction(value)
    raise ValueError("entries must be integers or Fraction values, not floats or booleans")


def vector(values):
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError("a vector must be a nonempty list or tuple")
    return [rational(value) for value in values]


def matrix(rows):
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError("a matrix must be a nonempty list or tuple of rows")
    result = [vector(row) for row in rows]
    if any(len(row) != len(result[0]) for row in result):
        raise ValueError("matrix rows must have equal nonzero widths")
    return result


def dot(left, right):
    left, right = vector(left), vector(right)
    if len(left) != len(right):
        raise ValueError("dot-product lengths must match")
    return sum((a * b for a, b in zip(left, right)), Fraction(0))


def transpose(rows):
    rows = matrix(rows)
    return [list(column) for column in zip(*rows)]


def matvec(rows, values):
    rows, values = matrix(rows), vector(values)
    if len(rows[0]) != len(values):
        raise ValueError("matrix width must match vector length")
    return [dot(row, values) for row in rows]


def matmul(left, right):
    left, right = matrix(left), matrix(right)
    if len(left[0]) != len(right):
        raise ValueError("left width must match right height")
    columns = transpose(right)
    return [[dot(row, column) for column in columns] for row in left]


def rref(rows):
    """Return a copied reduced row echelon matrix and its pivot column indices."""
    reduced = matrix(rows)
    pivot_row = 0
    pivots = []
    for column in range(len(reduced[0])):
        candidate = next((i for i in range(pivot_row, len(reduced))
                          if reduced[i][column] != 0), None)
        if candidate is None:
            continue
        reduced[pivot_row], reduced[candidate] = reduced[candidate], reduced[pivot_row]
        divisor = reduced[pivot_row][column]
        reduced[pivot_row] = [entry / divisor for entry in reduced[pivot_row]]
        for i in range(len(reduced)):
            if i == pivot_row:
                continue
            factor = reduced[i][column]
            reduced[i] = [entry - factor * pivot
                          for entry, pivot in zip(reduced[i], reduced[pivot_row])]
        pivots.append(column)
        pivot_row += 1
        if pivot_row == len(reduced):
            break
    return reduced, pivots


def solve(rows, targets):
    """Classify Ax=b; return a particular solution and a basis of null(A).

    An inconsistent system has particular=None. Its homogeneous null basis is
    still returned, but it does not turn the inconsistent system into a solution.
    All solution vectors have length equal to A's number of columns.
    """
    rows, targets = matrix(rows), vector(targets)
    if len(rows) != len(targets):
        raise ValueError("matrix height must match target length")
    width = len(rows[0])
    reduced, augmented_pivots = rref([row + [target] for row, target in zip(rows, targets)])
    pivots = [column for column in augmented_pivots if column < width]
    free = [column for column in range(width) if column not in pivots]
    null_basis = []
    for column in free:
        direction = [Fraction(0)] * width
        direction[column] = Fraction(1)
        for i, pivot in enumerate(pivots):
            direction[pivot] = -reduced[i][column]
        null_basis.append(direction)
    inconsistent = width in augmented_pivots
    particular = None
    if not inconsistent:
        particular = [Fraction(0)] * width
        for i, pivot in enumerate(pivots):
            particular[pivot] = reduced[i][-1]
    return {
        "status": "inconsistent" if inconsistent else "unique" if not free else "infinite",
        "rank": len(pivots),
        "pivot_columns": pivots,
        "free_columns": free,
        "particular": particular,
        "null_basis": null_basis,
    }


def least_squares(rows, targets):
    """Full-column-rank least squares via exact normal equations.

    This pedagogical calculation uses Fraction arithmetic. Forming A^T A in
    floating point squares the 2-norm condition number for full-column-rank A;
    this code is not a recommendation to use normal equations numerically.
    """
    rows, targets = matrix(rows), vector(targets)
    if len(rows) != len(targets):
        raise ValueError("matrix height must match target length")
    adjoint = transpose(rows)
    gram = matmul(adjoint, rows)
    rhs = matvec(adjoint, targets)
    solution = solve(gram, rhs)
    if solution["status"] != "unique":
        raise ValueError("least_squares requires linearly independent columns")
    coefficients = solution["particular"]
    fitted = matvec(rows, coefficients)
    residual = [target - prediction for target, prediction in zip(targets, fitted)]
    return {
        "coefficients": coefficients,
        "fitted": fitted,
        "residual": residual,
        "normal_residual": matvec(adjoint, residual),
        "squared_error": dot(residual, residual),
        "normal_matrix": gram,
        "normal_rhs": rhs,
    }


def report():
    design = matrix([[1, 0], [1, 1], [1, 2], [1, 3]])
    observations = vector([1, 2, 2, 4])
    dependent = matrix([[1, 2, -1], [2, 4, -2]])
    unique_matrix = matrix([[1, 0], [0, 1], [1, 1]])
    unique_rhs = vector([2, 3, 5])
    epsilon = Fraction(1, 1_000_000)
    sensitive = matrix([[1, 1], [1, 1 + epsilon]])
    baseline_rhs = vector([2, 2 + epsilon])
    changed_rhs = vector([2, 2 + 2 * epsilon])
    baseline = solve(sensitive, baseline_rhs)["particular"]
    changed = solve(sensitive, changed_rhs)["particular"]
    output_change = max(abs(a - b) for a, b in zip(changed, baseline))
    identity = matrix([[1, 0], [0, 1]])
    identity_base = solve(identity, [1, 1])["particular"]
    identity_changed = solve(identity, [1, 1 + epsilon])["particular"]
    identity_change = max(abs(a - b) for a, b in zip(identity_changed, identity_base))
    return {
        "schema": 1,
        "data_origin": "authored synthetic fixtures; no downloaded observations",
        "arithmetic": "exact Fraction; rational values serialized as strings",
        "regression": {
            "design": design,
            "observations": observations,
            **least_squares(design, observations),
        },
        "projection": {
            "basis_column": vector([1, 2]),
            "target": vector([3, 0]),
            **least_squares([[1], [2]], [3, 0]),
        },
        "systems": {
            "dependent_matrix": dependent,
            "consistent_rhs": vector([3, 6]),
            "consistent": solve(dependent, [3, 6]),
            "inconsistent_rhs": vector([3, 7]),
            "inconsistent": solve(dependent, [3, 7]),
            "unique_matrix": unique_matrix,
            "unique_rhs": unique_rhs,
            "rectangular_unique": solve(unique_matrix, unique_rhs),
        },
        "sensitivity": {
            "matrix": sensitive,
            "epsilon": epsilon,
            "baseline_rhs": baseline_rhs,
            "perturbed_rhs": changed_rhs,
            "baseline_solution": baseline,
            "perturbed_solution": changed,
            "baseline_residual": [b - a for a, b in zip(matvec(sensitive, baseline), baseline_rhs)],
            "perturbed_residual": [b - a for a, b in zip(matvec(sensitive, changed), changed_rhs)],
            "rhs_change_infinity_norm": epsilon,
            "solution_change_infinity_norm": output_change,
            "absolute_amplification_for_this_perturbation": output_change / epsilon,
            "identity_matrix": identity,
            "identity_baseline_solution": identity_base,
            "identity_perturbed_solution": identity_changed,
            "identity_solution_change_infinity_norm": identity_change,
            "identity_absolute_amplification": identity_change / epsilon,
        },
    }


def jsonable(value):
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(jsonable(report()), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
