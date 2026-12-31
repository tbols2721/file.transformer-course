"""Hand-derived cases and algebraic invariants for the small exact reference."""

from copy import deepcopy
from fractions import Fraction as F
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from linear import dot, jsonable, least_squares, matrix, matmul, matvec, report, rref, solve, transpose


class LinearTests(unittest.TestCase):
    def test_hand_products_and_transpose(self):
        a = [[1, 2, -1], [0, 3, 4]]
        b = [[2, 0], [1, -1], [3, 2]]
        self.assertEqual(matvec(a, [2, -1, 3]), [-3, 9])
        self.assertEqual(matmul(a, b), [[1, -4], [15, 5]])
        self.assertEqual(transpose(a), [[1, 0], [2, 3], [-1, 4]])
        self.assertEqual(transpose(transpose(a)), a)
        self.assertEqual(dot([F(1, 3), F(1, 2)], [3, 2]), 2)
        self.assertEqual(matmul([[F(1, 3)]], [[F(3, 2)]]), [[F(1, 2)]])

    def test_rref_swap_skip_and_no_mutation(self):
        original = [[0, 2, 4], [1, 3, 5], [2, 6, 10]]
        before = deepcopy(original)
        reduced, pivots = rref(original)
        # Row 3 is twice row 2; y+2z=0 and x-z=0 remain.
        self.assertEqual(reduced, [[1, 0, -1], [0, 1, 2], [0, 0, 0]])
        self.assertEqual(pivots, [0, 1])
        self.assertEqual(original, before)
        self.assertEqual(rref(reduced), (reduced, pivots))
        self.assertEqual(rref([[0, 2, 4], [0, 0, 0]]),
                         ([[0, 1, 2], [0, 0, 0]], [1]))

    def test_unique_square_and_rectangular(self):
        square = solve([[2, 1], [1, -1]], [5, 1])
        self.assertEqual(square["status"], "unique")
        self.assertEqual(square["particular"], [2, 1])
        self.assertEqual(square["null_basis"], [])
        tall = solve([[1, 0], [0, 1], [1, 1]], [2, 3, 5])
        self.assertEqual(tall["particular"], [2, 3])
        self.assertEqual(tall["status"], "unique")
        self.assertEqual(tall["rank"], 2)
        fractional = solve([[3, 0], [0, 7]], [1, -2])
        self.assertEqual(fractional["particular"], [F(1, 3), F(-2, 7)])

    def test_affine_solution_family_and_nullspace(self):
        a = [[1, 2, -1], [2, 4, -2]]
        b = [3, 6]
        solution = solve(a, b)
        self.assertEqual(solution["status"], "infinite")
        self.assertEqual(solution["rank"], 1)
        self.assertEqual(solution["particular"], [3, 0, 0])
        self.assertEqual(solution["null_basis"], [[-2, 1, 0], [1, 0, 1]])
        self.assertEqual(solution["pivot_columns"], [0])
        self.assertEqual(solution["free_columns"], [1, 2])
        self.assertEqual(matvec(a, solution["particular"]), b)
        for direction in solution["null_basis"]:
            self.assertEqual(matvec(a, direction), [0, 0])
        # x=(3-2s+t,s,t) solves both rows for any real s,t; sample rationals.
        for s, t in ((F(2, 3), F(-5, 7)), (F(-4), F(11))):
            self.assertEqual(matvec(a, [3 - 2 * s + t, s, t]), b)
        skip = solve([[0, 2, 4], [0, 0, 0]], [6, 0])
        self.assertEqual(skip["particular"], [0, 3, 0])
        self.assertEqual(skip["null_basis"], [[1, 0, 0], [0, -2, 1]])

    def test_inconsistent_and_zero_systems(self):
        impossible = solve([[1, 2, -1], [2, 4, -2]], [3, 7])
        self.assertEqual(impossible["status"], "inconsistent")
        self.assertIsNone(impossible["particular"])
        self.assertEqual(impossible["rank"], 1)
        self.assertEqual(impossible["null_basis"], [[-2, 1, 0], [1, 0, 1]])
        self.assertEqual(solve([[1, 0], [0, 1], [1, 1]], [2, 3, 6])["status"], "inconsistent")
        zeros = solve([[0, 0], [0, 0]], [0, 0])
        self.assertEqual(zeros["status"], "infinite")
        self.assertEqual(zeros["rank"], 0)
        self.assertEqual(zeros["particular"], [0, 0])
        self.assertEqual(zeros["null_basis"], [[1, 0], [0, 1]])
        self.assertEqual(solve([[0, 0]], [1])["status"], "inconsistent")

    def test_regression_orthogonality_and_minimization_identity(self):
        a, y = [[1, 0], [1, 1], [1, 2], [1, 3]], [1, 2, 2, 4]
        fit = least_squares(a, y)
        # sum(y)=9, sum(x*y)=18, sum(x)=6, sum(x*x)=14.
        # Solving 4b+6m=9 and 6b+14m=18 gives b=m=9/10.
        self.assertEqual(fit["normal_matrix"], [[4, 6], [6, 14]])
        self.assertEqual(fit["normal_rhs"], [9, 18])
        self.assertEqual(fit["coefficients"], [F(9, 10), F(9, 10)])
        self.assertEqual(fit["residual"], [F(1, 10), F(1, 5), F(-7, 10), F(2, 5)])
        self.assertEqual(fit["squared_error"], F(7, 10))
        self.assertEqual(sum(fit["residual"]), 0)
        self.assertEqual(sum(i * r for i, r in enumerate(fit["residual"])), 0)
        self.assertEqual(fit["normal_residual"], [0, 0])
        for change in ([1, 0], [0, -2], [F(1, 3), F(-2, 5)]):
            candidate = [c + d for c, d in zip(fit["coefficients"], change)]
            error = [target - prediction for target, prediction in zip(y, matvec(a, candidate))]
            displacement = matvec(a, change)
            self.assertEqual(dot(error, error), fit["squared_error"] + dot(displacement, displacement))
            self.assertGreater(dot(error, error), fit["squared_error"])
        exact_fit = least_squares([[1, 0], [1, 1], [1, 2]], [1, 3, 5])
        self.assertEqual(exact_fit["coefficients"], [1, 2])
        self.assertEqual(exact_fit["squared_error"], 0)

    def test_projection_and_pythagorean_identity(self):
        projected = least_squares([[1], [2]], [3, 0])
        # (u dot y)/(u dot u)=3/5; the perpendicular residual is (12/5,-6/5).
        self.assertEqual(projected["coefficients"], [F(3, 5)])
        self.assertEqual(projected["fitted"], [F(3, 5), F(6, 5)])
        self.assertEqual(projected["residual"], [F(12, 5), F(-6, 5)])
        self.assertEqual(dot([1, 2], projected["residual"]), 0)
        self.assertEqual(dot(projected["fitted"], projected["residual"]), 0)
        self.assertEqual(dot(projected["fitted"], projected["fitted"])
                         + projected["squared_error"], 9)

    def test_sensitivity_is_not_solver_roundoff(self):
        e = F(1, 1_000_000)
        a = [[1, 1], [1, 1 + e]]
        base, changed = [2, 2 + e], [2, 2 + 2 * e]
        x = solve(a, base)["particular"]
        xp = solve(a, changed)["particular"]
        self.assertEqual(x, [1, 1])
        self.assertEqual(xp, [0, 2])
        self.assertEqual(matvec(a, x), base)
        self.assertEqual(matvec(a, xp), changed)
        self.assertEqual(max(abs(u - v) for u, v in zip(xp, x)), 1)
        observed = report()["sensitivity"]
        self.assertEqual(observed["absolute_amplification_for_this_perturbation"], 1_000_000)
        self.assertEqual(observed["identity_absolute_amplification"], 1)

    def test_malformed_shapes_types_and_rank_deficiency(self):
        bad_matrices = ([], [[]], [[1], []], [[1, 2], [3]], [1, 2],
                        [[True]], [[1.0]], [[float("nan")]], [["1"]], None)
        for invalid in bad_matrices:
            with self.subTest(matrix=invalid):
                with self.assertRaises(ValueError):
                    matrix(invalid)
                with self.assertRaises(ValueError):
                    rref(invalid)
        for operation in (
                lambda: dot([1], [1, 2]),
                lambda: dot([], []),
                lambda: matvec([[1, 2]], [1]),
                lambda: matvec([[1]], [True]),
                lambda: matmul([[1, 2]], [[3, 4]]),
                lambda: solve([[1], [2]], [1]),
                lambda: solve([[1]], []),
                lambda: solve([[1]], [1.0]),
                lambda: least_squares([[1], [2]], [1]),
                lambda: least_squares([[1, 2], [2, 4]], [3, 6]),
                lambda: least_squares([[1, 2]], [3]),
                lambda: least_squares([[0], [0]], [1, 2])):
            with self.assertRaises(ValueError):
                operation()

    def test_cli_and_committed_results(self):
        here = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as working:
            actual = subprocess.run([sys.executable, "-I", str(here / "linear.py")],
                                    cwd=working, capture_output=True, text=True,
                                    timeout=10, check=True)
        self.assertEqual(actual.stderr, "")
        parsed = json.loads(actual.stdout)
        self.assertEqual(parsed, jsonable(report()))
        self.assertEqual(parsed, json.loads((here / "results.json").read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
