"""Behavioral contracts and independent numerical checks for the array tape."""

import unittest

import numpy as np

import experiment as exp


ad = exp.ad


def array(value):
    return np.array(value, dtype=np.float64)


class TapeTests(unittest.TestCase):
    def assertArray(self, actual, expected):
        expected = array(expected)
        self.assertIs(type(actual), np.ndarray)
        self.assertEqual(actual.dtype, np.dtype("float64"))
        self.assertEqual(actual.shape, expected.shape)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)

    def test_leaf_contract(self):
        tape = ad.Tape()
        class Subclass(np.ndarray):
            pass
        invalid = [1., [1.], np.float64(1.), np.array([1]), np.array([1.], dtype=np.float32),
                   np.array([1 + 1j]), array([np.nan]), array([np.inf]),
                   np.empty((2, 0), dtype=np.float64), array([1.]).view(Subclass)]
        for value in invalid:
            with self.subTest(value=repr(value)), self.assertRaises(ValueError):
                tape.leaf(value)
        self.assertEqual(tape.size, 0)
        self.assertArray(tape.value(tape.leaf(array(2.))), 2.)

    def test_ownership_noncontiguous_readonly_and_returned_values(self):
        original = np.arange(12, dtype=np.float64).reshape(3, 4)
        source = original[:, ::2]
        source.flags.writeable = False
        tape = ad.Tape()
        node = tape.leaf(source)
        expected = source.copy()
        output = tape.sum(tape.mul(node, node))
        original[:] = -100
        retrieved = tape.value(node)
        self.assertTrue(retrieved.flags.writeable)
        retrieved[:] = 200
        self.assertArray(tape.value(node), expected)
        self.assertArray(tape.backward(output)[node], 2 * expected)

    def test_handles_and_atomic_failed_forward(self):
        tape, other = ad.Tape(), ad.Tape()
        x, foreign = tape.leaf(array([1., 2.])), other.leaf(array([1., 2.]))
        before = tape.size
        for invalid in [foreign, None, 0, ad.Node(-1, tape._owner), ad.Node(True, tape._owner)]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                tape.add(x, invalid)
        self.assertEqual(tape.size, before)
        y = tape.leaf(array([1., 2., 3.]))
        before = tape.size
        with self.assertRaises(ValueError):
            tape.mul(x, y)
        self.assertEqual(tape.size, before)

    def test_shared_parent_and_diamond_accumulate(self):
        tape = ad.Tape()
        x = tape.leaf(array(3.))
        square = tape.mul(x, x)
        output = tape.add(square, x)
        self.assertArray(tape.backward(output)[x], 7.)
        diamond = tape.add(tape.mul(output, output), output)
        self.assertArray(tape.backward(diamond)[x], 175.)

    def test_backward_fresh_arrays_and_signed_seed(self):
        tape = ad.Tape()
        x = tape.leaf(array([2., 3.]))
        output = tape.sum(tape.mul(x, x))
        first = tape.backward(output)
        second = tape.backward(output)
        for node in first:
            self.assertFalse(np.shares_memory(first[node], second[node]))
        first[x][:] = 100
        self.assertArray(second[x], [4., 6.])
        self.assertArray(tape.backward(output, -2.)[x], [-8., -12.])
        self.assertArray(tape.backward(output, 0)[x], [0., 0.])
        self.assertArray(tape.backward(output)[x], [4., 6.])

    def test_seed_exact_shape_and_scalar_distinction(self):
        tape = ad.Tape()
        scalar = tape.leaf(array(2.))
        vector = tape.leaf(array([2.]))
        matrix = tape.leaf(array([[2.], [3.]]))
        self.assertArray(tape.backward(scalar)[scalar], 1.)
        self.assertArray(tape.backward(scalar, 3)[scalar], 3.)
        self.assertArray(tape.backward(scalar, array(-2.))[scalar], -2.)
        for node, seed in [(vector, None), (vector, 1.), (matrix, array([1., 2.])),
                           (scalar, True), (scalar, np.float64(1.)), (scalar, array([1.])),
                           (scalar, float("inf")), (scalar, 10 ** 1000),
                           (vector, np.array([1.], dtype=np.float32)), (vector, array([np.nan]))]:
            with self.subTest(node=node, seed=repr(seed)), self.assertRaises(ValueError):
                tape.backward(node, seed)

    def test_seed_snapshot_and_gradient_independence(self):
        tape = ad.Tape()
        x = tape.leaf(array([[1.], [2.]]))
        y = tape.add(x, x)
        seed = array([[3.], [-4.]])
        gradients = tape.backward(y, seed)
        seed[:] = 100
        self.assertArray(gradients[y], [[3.], [-4.]])
        self.assertArray(gradients[x], [[6.], [-8.]])
        gradients[y][:] = 0
        self.assertArray(gradients[x], [[6.], [-8.]])

    def test_disconnected_nodes_are_zero_and_do_not_propagate(self):
        tape = ad.Tape()
        x = tape.leaf(array(700.))
        unused = tape.exp(x)
        output = tape.leaf(array(2.))
        gradients = tape.backward(output, 1e100)
        self.assertEqual(len(gradients), tape.size)
        self.assertArray(gradients[x], 0.)
        self.assertArray(gradients[unused], 0.)
        self.assertArray(gradients[output], 1e100)

    def test_rank3_broadcast_both_parents_and_scalar(self):
        tape = ad.Tape()
        a = tape.leaf(np.arange(6, dtype=np.float64).reshape(2, 1, 3))
        b = tape.leaf(array([1., 2., 3., 4.]).reshape(1, 4, 1))
        c = tape.leaf(array(.5))
        output = tape.sum(tape.add(tape.mul(a, b), c))
        gradients = tape.backward(output)
        self.assertArray(gradients[a], np.full((2, 1, 3), 10.))
        self.assertArray(gradients[b], np.full((1, 4, 1), 15.))
        self.assertArray(gradients[c], 24.)

    def test_subtraction_unbroadcasts_negative_right_edge(self):
        tape = ad.Tape()
        left = tape.leaf(array([[1.], [2.]]))
        right = tape.leaf(array([3., 4., 5.]))
        output = tape.sub(left, right)
        seed = array([[1., 2., 3.], [4., 5., 6.]])
        gradients = tape.backward(output, seed)
        self.assertArray(gradients[left], [[6.], [15.]])
        self.assertArray(gradients[right], [-5., -7., -9.])

    def test_reduction_nonsquare_axes_keepdims_and_mean_count(self):
        tape = ad.Tape()
        values = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
        x = tape.leaf(values)
        seed = array([2., -1., 4.])
        expected = np.empty((2, 3, 4), dtype=np.float64)
        for j in range(3):
            expected[:, j, :] = seed[j]
        for axes in [(0, 2), (-1, 0), (2, -3)]:
            for keepdims in (False, True):
                with self.subTest(axes=axes, keepdims=keepdims):
                    output = tape.sum(x, axis=axes, keepdims=keepdims)
                    output_mean = tape.mean(x, axis=axes, keepdims=keepdims)
                    shaped_seed = seed.reshape((1, 3, 1)) if keepdims else seed
                    self.assertArray(tape.value(output), np.sum(values, axis=(0, 2), keepdims=keepdims))
                    self.assertArray(tape.backward(output, shaped_seed)[x], expected)
                    self.assertArray(tape.backward(output_mean, shaped_seed)[x], expected / 8)

    def test_identity_and_scalar_reductions(self):
        tape = ad.Tape()
        x = tape.leaf(array([[1., 2.], [3., 4.]]))
        scalar = tape.leaf(array(7.))
        for operation in (tape.sum, tape.mean):
            for keepdims in (False, True):
                output = operation(x, axis=(), keepdims=keepdims)
                self.assertArray(tape.value(output), [[1., 2.], [3., 4.]])
                self.assertArray(tape.backward(output, array([[2., 3.], [4., 5.]]))[x], [[2., 3.], [4., 5.]])
                for axis in (None, ()):
                    output = operation(scalar, axis=axis, keepdims=keepdims)
                    self.assertArray(tape.value(output), 7.)
                    self.assertArray(tape.backward(output)[scalar], 1.)

    def test_axis_validation(self):
        tape = ad.Tape()
        x = tape.leaf(np.ones((2, 3, 4), dtype=np.float64))
        scalar = tape.leaf(array(1.))
        for axis in [True, [0], (0, -3), (1, 1), 3, -4, (False,), np.int64(1)]:
            before = tape.size
            with self.subTest(axis=axis), self.assertRaises(ValueError):
                tape.sum(x, axis=axis)
            self.assertEqual(tape.size, before)
        for axis in (0, -1):
            with self.assertRaises(ValueError):
                tape.mean(scalar, axis=axis)
        for keepdims in (1, None, np.bool_(True)):
            with self.assertRaises(ValueError):
                tape.mean(x, keepdims=keepdims)

    def test_rank2_matmul_indexed_adjoint(self):
        tape = ad.Tape()
        a_values = array([[1., 2., -1.], [.5, -2., 3.]])
        b_values = array([[1., 2., 3., 4.], [-1., .5, 2., 1.], [0., 3., 1., -2.]])
        seed = array([[1., -2., 3., -.5], [.5, 2., -1., 4.]])
        a, b = tape.leaf(a_values), tape.leaf(b_values)
        output = tape.matmul(a, b)
        gradients = tape.backward(output, seed)
        expected_a = [[sum(seed[i, j] * b_values[k, j] for j in range(4)) for k in range(3)] for i in range(2)]
        expected_b = [[sum(a_values[i, k] * seed[i, j] for i in range(2)) for j in range(4)] for k in range(3)]
        self.assertArray(gradients[a], expected_a)
        self.assertArray(gradients[b], expected_b)

    def test_matmul_scope_and_transpose(self):
        tape = ad.Tape()
        x = tape.leaf(array([[1., 2., 3.], [4., 5., 6.]]))
        transposed = tape.transpose(x)
        self.assertArray(tape.value(transposed), [[1., 4.], [2., 5.], [3., 6.]])
        seed = array([[2., 3.], [4., 5.], [6., 7.]])
        self.assertArray(tape.backward(transposed, seed)[x], seed.T)
        for shape in [(3,), (1, 3, 2), (4, 2)]:
            y = tape.leaf(np.ones(shape, dtype=np.float64))
            with self.assertRaises(ValueError):
                tape.matmul(x, y)
            if len(shape) != 2:
                with self.assertRaises(ValueError):
                    tape.transpose(y)

    def test_forward_domains_overflow_and_underflow(self):
        tape = ad.Tape()
        for value in (0., -1., np.nextafter(0., 1.)):
            node = tape.leaf(array(value))
            before = tape.size
            with self.subTest(value=value), self.assertRaises(ValueError):
                tape.log(node)
            self.assertEqual(tape.size, before)
        huge = tape.leaf(array(1e308))
        before = tape.size
        for operation in (lambda: tape.exp(huge), lambda: tape.add(huge, huge), lambda: tape.mul(huge, huge)):
            with self.assertRaises(ValueError):
                operation()
            self.assertEqual(tape.size, before)
        tiny = tape.exp(tape.leaf(array(-1000.)))
        self.assertArray(tape.value(tiny), 0.)
        self.assertArray(tape.backward(tiny)[tiny], 1.)

    def test_backward_overflow_and_recovery(self):
        tape = ad.Tape()
        x = tape.leaf(array(700.))
        output = tape.exp(x)
        good = tape.backward(output)
        with self.assertRaises(ValueError):
            tape.backward(output, 1e100)
        self.assertArray(tape.backward(output)[x], good[x])
        other = tape.leaf(array(1.))
        repeated = tape.add(other, other)
        with self.assertRaises(ValueError):
            tape.backward(repeated, 1e308)

    def test_binary_loss_extremes_and_target_snapshot(self):
        tape = ad.Tape()
        logits = tape.leaf(array([[1000.], [-1000.], [0.]]))
        targets = array([[0.], [1.], [1.]])
        losses = tape.binary_loss(logits, targets)
        targets[:] = 0
        self.assertArray(tape.value(losses), [[1000.], [1000.], [np.log(2.)]])
        self.assertArray(tape.backward(tape.sum(losses))[logits], [[1.], [-1.], [-.5]])

    def test_binary_loss_shape_and_target_validation(self):
        tape = ad.Tape()
        logits = tape.leaf(array([[1.], [2.]]))
        for targets in (array([0., 1.]), array([[0.], [.5]]), array([[0.], [np.inf]]),
                        np.array([[False], [True]]), array([[0., 1.]])):
            before = tape.size
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                tape.binary_loss(logits, targets)
            self.assertEqual(tape.size, before)
        for values in (array([1., 2.]), array([[1., 2.]]), array(1.)):
            invalid = tape.leaf(values)
            with self.assertRaises(ValueError):
                tape.binary_loss(invalid, np.zeros_like(values))

    def test_generic_manual_scalar_and_finite_difference_agreement(self):
        for case in exp.GENERIC:
            with self.subTest(case=case["name"]):
                result = exp.generic_case(case)
                self.assertEqual(len(result["checks"]), 7)
                self.assertTrue(all(check["passed"] for check in result["checks"].values()), result["checks"])

    def test_dense_manual_scalar_and_finite_difference_agreement(self):
        for case in exp.ref.CASES:
            with self.subTest(case=case["name"]):
                result = exp.network_case(case)
                self.assertEqual(len(result["checks"]), 14)
                self.assertTrue(all(check["passed"] for check in result["checks"].values()), result["checks"])

    def test_wrong_controls_are_detected(self):
        wrong = exp.controls()
        self.assertEqual(len(wrong), 5)
        self.assertTrue(all(control["detected"] for control in wrong.values()))

    def test_finite_difference_rejects_invalid_stencils(self):
        for epsilon in (0., -1., float("inf"), float("nan"), True):
            with self.subTest(epsilon=epsilon), self.assertRaises(ValueError):
                exp.finite_difference([1.], lambda x: x[0] ** 2, epsilon)
        with self.assertRaises(ValueError):
            exp.finite_difference([1e100], lambda x: x[0])
        with self.assertRaises(ValueError):
            exp.finite_difference([1.], lambda x: float("nan"))
        result = exp.finite_difference([1.], lambda x: x[0] ** 2)
        self.assertAlmostEqual(result["gradient"][0], 2., places=10)
        self.assertGreaterEqual(result["max_relative_half_step_asymmetry"], 0.)


if __name__ == "__main__":
    unittest.main()
