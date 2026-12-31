"""Independent fixtures, identities, domains, and recorded array evidence."""

import copy
from fractions import Fraction as F
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import arrays as a
import experiment

HERE = Path(__file__).resolve().parent


class ArrayTests(unittest.TestCase):
    def test_shape_scalar_empty_and_offsets(self):
        self.assertEqual(a.shape_size(()), 1)
        self.assertEqual(a.shape_size((2, 0, 7)), 0)
        self.assertEqual(a.c_strides((2, 3, 4)), (12, 4, 1))
        self.assertEqual(list(a.indices(())), [()])
        self.assertEqual(list(a.indices((2, 0))), [])
        self.assertEqual(a.get(a.make((), [F(2, 3)]), ()), F(2, 3))
        buffer = tuple(map(F, range(12)))
        view = ((2, 2), (4, 2), 1, buffer)
        self.assertEqual(a.values(view), (F(1), F(3), F(5), F(7)))

    def test_transpose_materialize_and_input_preservation(self):
        source = [1, 2, 3, 4, 5, 6]
        array = a.make((2, 3), source)
        snapshot = copy.deepcopy(array)
        source[0] = 999
        view = a.transpose(array)
        self.assertEqual(view[0:2], ((3, 2), (1, 3)))
        self.assertIs(view[3], array[3])
        self.assertEqual(a.values(view), tuple(map(F, [1, 4, 2, 5, 3, 6])))
        copy_array = a.materialize(view)
        self.assertIsNot(copy_array[3], view[3])
        self.assertEqual(copy_array[1], (2, 1))
        self.assertEqual(a.transpose(view), array)
        self.assertEqual(a.values(a.reshape(view, (2, 3))), a.values(view))
        self.assertEqual(array, snapshot)

    def test_broadcast_and_zero_axis(self):
        row = a.make((1, 3), [2, 3, 4])
        column = a.make((2, 1), [10, 20])
        expanded = a.broadcast_to(row, (2, 3))
        self.assertEqual(expanded[1], (0, 1))
        self.assertIs(expanded[3], row[3])
        self.assertEqual(a.values(a.add(row, column)), tuple(map(F, [12, 13, 14, 22, 23, 24])))
        self.assertEqual(a.values(a.multiply(row, column)), tuple(map(F, [20, 30, 40, 40, 60, 80])))
        self.assertEqual(a.broadcast_shape((0, 3), (1, 3)), (0, 3))
        self.assertEqual(a.values(a.broadcast_to(row, (0, 3))), ())
        self.assertEqual(a.values(a.add(a.make((), [7]), a.make((0, 3), []))), ())

    def test_reductions_empty_axes_and_means(self):
        array = a.make((2, 3), [1, 2, 3, 4, 5, 6])
        self.assertEqual(a.sum_axes(array, (0,)), a.make((3,), [5, 7, 9]))
        self.assertEqual(a.sum_axes(array, (1,), True), a.make((2, 1), [6, 15]))
        self.assertEqual(a.mean_axes(array, (0, 1)), a.make((), [F(7, 2)]))
        self.assertEqual(a.mean_axes(array, ()), array)
        empty = a.make((2, 0, 3), [])
        self.assertEqual(a.sum_axes(empty, (1,)), a.make((2, 3), [0]*6))
        self.assertEqual(a.sum_axes(empty, (0, 1, 2)), a.make((), [0]))
        self.assertEqual(a.mean_axes(empty, (0,)), a.make((0, 3), []))
        with self.assertRaises(ValueError):
            a.mean_axes(empty, (1,))

    def test_broadcast_adjoint_including_empty_fibers(self):
        gradient = a.make((2, 3), [1, 2, 3, 4, 5, 6])
        self.assertEqual(a.broadcast_pullback(gradient, (1, 3)), a.make((1, 3), [5, 7, 9]))
        self.assertEqual(a.broadcast_pullback(gradient, (2, 1)), a.make((2, 1), [6, 15]))
        self.assertEqual(a.broadcast_pullback(gradient, ()), a.make((), [21]))
        self.assertEqual(a.broadcast_pullback(a.make((0, 3), []), (1, 3)), a.make((1, 3), [0]*3))
        for shape in ((), (3,), (1, 3), (2, 1), (2, 3)):
            vector = a.make(shape, list(range(1, a.shape_size(shape)+1)))
            self.assertEqual(a.inner(a.broadcast_to(vector, gradient[0]), gradient),
                             a.inner(vector, a.broadcast_pullback(gradient, shape)))

    def test_matrix_products_hand_values_and_empty_inner(self):
        left = a.make((2, 3), [1, 2, 3, 4, 5, 6])
        right = a.make((3, 2), [1, 0, 0, 1, 1, 1])
        self.assertEqual(a.matmul(left, right), a.make((2, 2), [4, 5, 10, 11]))
        ga, gb = a.matmul_pullback(left, right, a.make((2, 2), [2, -1, 3, 4]))
        self.assertEqual(ga, a.make((2, 3), [2, -1, 1, 3, 4, 7]))
        self.assertEqual(gb, a.make((3, 2), [14, 15, 19, 18, 24, 21]))
        self.assertEqual(a.matmul(a.make((2, 0), []), a.make((0, 3), [])), a.make((2, 3), [0]*6))
        self.assertEqual(a.matmul(a.make((0, 2), []), a.make((2, 3), list(range(6)))), a.make((0, 3), []))

    def test_invalid_representation_and_indices(self):
        for shape in ([2, 3], (True,), (-1,), (2.0,)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                a.make(shape, [])
        for bad in ([True], [1.0], ["1"], [1, 2]):
            with self.subTest(values=bad), self.assertRaises(ValueError):
                a.make((1,), bad)
        for invalid in (((), (), 0, ()), ((2,), (1,), 0, (F(1),)),
                        ((0,), (1,), 2, (F(1),)), ((1,), (-1,), 0, (F(1),)),
                        ((1,), (1,), True, (F(1),)), ((1,), (1,), 0, (1,))):
            with self.subTest(record=invalid), self.assertRaises(ValueError):
                a.validate(invalid)
        array = a.make((2, 2), [1, 2, 3, 4])
        for index in ((0,), (2, 0), (0, -1), (True, 0), [0, 0]):
            with self.subTest(index=index), self.assertRaises(ValueError):
                a.get(array, index)

    def test_invalid_operations(self):
        array = a.make((2, 3), list(range(6)))
        operations = [lambda: a.transpose(array, (0, 0)), lambda: a.transpose(array, (False, 1)),
                      lambda: a.reshape(array, (4,)), lambda: a.broadcast_to(array, (3,)),
                      lambda: a.broadcast_shape((0,), (2,)), lambda: a.sum_axes(array, (1, 1)),
                      lambda: a.sum_axes(array, (-1,)), lambda: a.sum_axes(array, (0,), 1),
                      lambda: a.mean_axes(array, (True,)), lambda: a.matmul(array, array),
                      lambda: a.matmul(a.make((3,), [1, 2, 3]), array),
                      lambda: a.matmul_pullback(array, a.transpose(array), a.make((2,), [1, 1])),
                      lambda: a.inner(array, a.make((6,), list(range(6)))),
                      lambda: a.broadcast_pullback(array, (2, 2))]
        for operation in operations:
            with self.subTest(operation=operation), self.assertRaises(ValueError):
                operation()

    def test_experiment_and_evidence_identity(self):
        actual = experiment.run()
        self.assertTrue(actual["passed"])
        self.assertEqual(len(actual["checks"]), 47)
        self.assertTrue(all(item["rejected"] for item in actual["negative_controls"].values()))
        saved = json.loads((HERE/"results.json").read_text())
        experiment.check_saved(actual, saved)
        self.assertEqual(actual, experiment.run())
        for key in ("runtime", "source_sha256", "passed"):
            altered = copy.deepcopy(saved)
            altered[key] = None
            with self.subTest(key=key), self.assertRaises(ValueError):
                experiment.check_saved(actual, altered)

    def test_cli_from_external_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, "-B", str(HERE/"experiment.py"), "--check"],
                                    cwd=directory, capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, "")
            self.assertEqual(result.stdout, "PASS: exact array experiment and saved evidence match\n")
            result = subprocess.run([sys.executable, "-B", str(HERE/"experiment.py")], cwd=directory,
                                    capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, "")
            self.assertEqual(json.loads(result.stdout), experiment.run())


if __name__ == "__main__":
    unittest.main()
