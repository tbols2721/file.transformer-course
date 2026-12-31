"""Hand/Decimal references, range rejection and preservation contracts."""
from decimal import Decimal, localcontext
import importlib.util
import math
from pathlib import Path
import sys
import unittest

import numpy as np

helper_path = Path(__file__).resolve().with_name("stable_logits.py")
helper_spec = importlib.util.spec_from_file_location("course_stable_logits_tests", helper_path)
helper = importlib.util.module_from_spec(helper_spec)
sys.modules[helper_spec.name] = helper
helper_spec.loader.exec_module(helper)
cross_entropy, stable_logits = helper.cross_entropy, helper.stable_logits


def array(values):
    return np.array(values, dtype=np.float64)


class StableLogitTests(unittest.TestCase):
    def test_rational_probability_hessian(self):
        result = cross_entropy(array([math.log(2), 0, 0]), array([.5, .25, .25]))
        np.testing.assert_allclose(result.normalization.probabilities, [.5, .25, .25], rtol=1e-15, atol=1e-15)
        np.testing.assert_allclose(result.gradient, [0, 0, 0], rtol=1e-15, atol=1e-15)
        np.testing.assert_allclose(result.hessian,
                                   [[.25, -.125, -.125], [-.125, .1875, -.0625],
                                    [-.125, -.0625, .1875]], rtol=1e-15, atol=1e-15)
        self.assertAlmostEqual(result.value, 1.5 * math.log(2), places=14)
        self.assertTrue(result.finite_minimizer_exists)

    def test_independent_decimal_direct_formula(self):
        with localcontext() as context:
            context.prec = 80
            z = [Decimal(-7), Decimal(2), Decimal(0)]
            weights = [x.exp() for x in z]
            total = sum(weights)
            reference_logp = [x - total.ln() for x in z]
            reference_loss = -(reference_logp[0] / 2 + reference_logp[1] / 4 + reference_logp[2] / 4)
        actual = cross_entropy(array([-7, 2, 0]), array([.5, .25, .25]))
        np.testing.assert_allclose(actual.normalization.log_probabilities,
                                   [float(x) for x in reference_logp], rtol=5e-13, atol=5e-13)
        self.assertAlmostEqual(actual.value, float(reference_loss), places=12)

    def test_shift_and_changed_represented_inputs(self):
        z = array([0, 1, 2])
        baseline = stable_logits(z)
        np.testing.assert_array_equal(baseline.log_probabilities,
                                      stable_logits(z + 1000).log_probabilities)
        stored = z + 1e16
        np.testing.assert_array_equal(stored - stored[0], [0, 0, 2])
        reference = stable_logits(array([0, 0, 2]))
        np.testing.assert_array_equal(stable_logits(stored).log_probabilities, reference.log_probabilities)
        self.assertGreater(np.max(np.abs(reference.probabilities - baseline.probabilities)), .05)

    def test_underflow_log_loss_and_attainment(self):
        target_loss = cross_entropy(array([0, -1000]), array([0, 1]))
        self.assertEqual(target_loss.normalization.probabilities[1], 0)
        self.assertEqual(target_loss.normalization.log_probabilities[1], -1000)
        self.assertEqual(target_loss.value, 1000)
        self.assertEqual(target_loss.normalization.exponential_zero_count, 1)
        wrong_certificate = cross_entropy(array([0, -1000]), array([1, 0]))
        np.testing.assert_array_equal(wrong_certificate.gradient, [0, 0])
        self.assertFalse(wrong_certificate.finite_minimizer_exists)

    def test_division_underflow_is_separate(self):
        actual = stable_logits(array([0, 0, -745]))
        self.assertEqual(actual.exponential_zero_count, 0)
        self.assertEqual(actual.probability_zero_count, 1)
        self.assertEqual(actual.probabilities[2], 0)
        self.assertEqual(actual.log_probabilities[2], -745 - math.log(2))

    def test_huge_tie_and_rejected_opposite_range(self):
        actual = stable_logits(array([1e308, 1e308]))
        np.testing.assert_array_equal(actual.probabilities, [.5, .5])
        np.testing.assert_allclose(actual.log_probabilities, [-math.log(2)] * 2, rtol=1e-15, atol=1e-15)
        np.testing.assert_array_equal(array([1e308, 1e308]) - (1e308 + math.log(2)), [0, 0])
        with self.assertRaisesRegex(ValueError, "difference"):
            stable_logits(array([1e308, -1e308]))

    def test_exact_target_representation_and_boundary(self):
        with self.assertRaisesRegex(ValueError, "exactly"):
            cross_entropy(array([0, 0, 0]), array([1 / 3] * 3))
        for target in ([.5, .5, 0], [1, 0, 0], [-0., .5, .5]):
            self.assertFalse(cross_entropy(array([0, 0, 0]), array(target)).finite_minimizer_exists)
        for target in ([-.5, 1.5, 0], [0, 0, 0], [.5, .5], [1, math.inf, 0]):
            with self.assertRaises(ValueError):
                cross_entropy(array([0, 0, 0]), array(target))

    def test_rejections_preserve_values(self):
        masked = np.ma.array([0., 1.], mask=[False, True], dtype=np.float64)
        matrix = np.matrix([[0., 1.]], dtype=np.float64)
        class AlteredArray(np.ndarray):
            pass
        bad = ([0., 1.], array([0, 1]).astype(np.float32), np.array([0, 1]), array([0]),
               array([]), array([[0, 1]]), array([0, math.nan]), array([0, math.inf]),
               masked, matrix, array([0, 1]).view(AlteredArray))
        for value in bad:
            with self.subTest(type=type(value)):
                with self.assertRaises(ValueError):
                    stable_logits(value)

    def test_readonly_noncontiguous_ownership(self):
        backing = array([0, 99, 1, 99, 2, 99])
        view = backing[::2]
        view.setflags(write=False)
        before = backing.copy()
        target = array([.5, .25, .25])
        result = cross_entropy(view, target)
        np.testing.assert_array_equal(backing, before)
        for output in (result.normalization.centered, result.normalization.log_probabilities,
                       result.normalization.probabilities, result.gradient, result.hessian):
            self.assertFalse(np.shares_memory(output, backing))
            self.assertFalse(np.shares_memory(output, target))
        result.normalization.centered[0] = 42
        np.testing.assert_array_equal(backing, before)
        np.testing.assert_array_equal(target, [.5, .25, .25])
        with self.assertRaises(ValueError):
            cross_entropy(view, array([.5, -.5, 1]))
        np.testing.assert_array_equal(backing, before)


if __name__ == "__main__":
    unittest.main()
