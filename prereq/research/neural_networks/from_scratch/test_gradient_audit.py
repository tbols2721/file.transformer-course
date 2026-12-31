"""Independent scalar checks, failure controls, and reproducible audit execution."""

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from gradient_audit import (ABSOLUTE_TOLERANCE, CASES, EPSILONS, PRIMARY_EPSILON,
                            RELATIVE_TOLERANCE, SIGNAL_FLOOR, audit, central_difference, difference_details,
                            compare_gradients, mean_loss)
from network import Network


class GradientAuditTests(unittest.TestCase):
    def test_known_hand_derivatives_and_cubic_truncation(self):
        # f=x²+3xy+2y²; grad=(2x+3y,3x+4y)=(1/4,3/4).
        point = [1.25, -0.75]
        gradient = central_difference(lambda p: p[0]**2 + 3*p[0]*p[1] + 2*p[1]**2,
                                      point, 1e-5)
        for actual, expected in zip(gradient, (0.25, 0.75)):
            self.assertAlmostEqual(actual, expected, delta=2e-10)
        self.assertEqual(point, [1.25, -0.75])
        # For x³, central differences equal 3x²+epsilon² in exact arithmetic.
        numerical = central_difference(lambda p: p[0]**3, [0.75], 1e-3)[0]
        self.assertAlmostEqual(numerical, 3 * 0.75**2 + 1e-6, delta=2e-12)
        # Across the binade boundary at 1, nominal ±epsilon can have unequal
        # representable half-steps. The actual span keeps a linear derivative exact.
        derivative, stencils = difference_details(lambda p: p[0], [1.0], 1e-5)
        self.assertEqual(derivative, [1.0])
        self.assertGreater(stencils[0]["relative_step_asymmetry"], 0.0)

    def test_tolerance_rule_and_obvious_controls(self):
        labels = ["small", "large"]
        claimed, numerical = [0.0, 100.0], [5e-9, 100.0005]
        result = compare_gradients(claimed, numerical, labels)
        self.assertTrue(result["within_tolerance"])
        expected = max(abs(g-n) / (ABSOLUTE_TOLERANCE
                       + RELATIVE_TOLERANCE * max(abs(g), abs(n)))
                       for g, n in zip(claimed, numerical))
        self.assertEqual(result["max_scaled_error"], expected)
        for faulty in ([-0.25, 0.5], [0.25/3, -0.5/3]):
            result = compare_gradients(faulty, [0.25, -0.5], labels)
            self.assertFalse(result["within_tolerance"])
            self.assertEqual(result["failed_coordinate_indices"], [0, 1])
        self.assertTrue(compare_gradients([0.0], [0.0], ["zero"])["within_tolerance"])

    def test_nonfinite_domains_and_unrepresentable_steps_preserve_inputs(self):
        point = [1.0]
        for epsilon in (0, -1, math.nan, math.inf, True, 1e-30, 1e308, 10**308):
            with self.subTest(epsilon=epsilon), self.assertRaises(ValueError):
                central_difference(lambda p: p[0]**2, point, epsilon)
        for bad in ([], [math.nan], [math.inf], [True], [10**400], None):
            with self.assertRaises(ValueError):
                central_difference(lambda p: 1.0, bad, 1e-5)
        for function in (lambda p: math.nan, lambda p: math.inf,
                         lambda p: math.log(-p[0]), lambda p: 1 / 0):
            with self.assertRaises(ValueError):
                central_difference(function, point, 1e-5)
            self.assertEqual(point, [1.0])
        for bad in ([math.nan], [math.inf], [True], []):
            with self.assertRaises(ValueError):
                compare_gradients(bad, [0.0], ["x"])
        for atol, rtol in ((0, 1e-5), (-1, 1e-5), (math.nan, 1e-5), (1e-8, -1)):
            with self.assertRaises(ValueError):
                compare_gradients([0.0], [0.0], ["x"], atol, rtol)
        net = Network.initialize()
        for examples in ((), (((1.0,), 0.0),), (((0.0, 1.0), 2.0),),
                         (((math.nan, 1.0), 0.0),), ((None, 0.0),)):
            with self.assertRaises(ValueError):
                mean_loss(net.inputs, net.hidden, net.parameters, examples)

    def test_fixed_protocol_controls_and_repeatability(self):
        first, second = audit(), audit()
        self.assertEqual(first, second)
        self.assertTrue(first["passed"])
        self.assertEqual(EPSILONS, (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8))
        self.assertEqual(PRIMARY_EPSILON, 1e-5)
        self.assertEqual(len(first["cases"]), 3)
        for declared, actual in zip(CASES, first["cases"]):
            self.assertEqual(actual["seed"], declared["seed"])
            self.assertEqual(actual["parameter_count"], declared["inputs"] * declared["hidden"]
                             + 2 * declared["hidden"] + 1)
            self.assertGreaterEqual(actual["max_absolute_analytical_gradient"], SIGNAL_FLOOR)
            self.assertGreater(actual["min_absolute_analytical_gradient"], 0.0)
            self.assertTrue(actual["primary_check_passed"])
            self.assertEqual([row["epsilon"] for row in actual["sweep"]], list(EPSILONS))
            for control in actual["negative_controls"]:
                self.assertEqual(control["epsilon"], PRIMARY_EPSILON)
                self.assertTrue(control["detected"])
                self.assertGreater(control["max_scaled_error"], 1)

    def test_cli_outside_course_and_saved_results(self):
        here = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, "-B", str(here / "gradient_audit.py")],
                                    cwd=directory, capture_output=True, text=True,
                                    timeout=10, check=True)
        self.assertEqual(result.stderr, "")
        actual = json.loads(result.stdout)
        self.assertEqual(actual, json.loads(json.dumps(audit())))
        saved = json.loads((here.parent / "results/gradient_audit.json").read_text(encoding="utf-8"))
        self.assertEqual(actual["runtime"], saved["runtime"],
                         "recorded runtime differs; exact artifact reproduction is a same-runtime check")
        self.assertEqual(actual["source_sha256"], saved["source_sha256"],
                         "recorded source hashes differ; review and regenerate the audit artifact")
        self.assertEqual(actual, saved)


if __name__ == "__main__":
    unittest.main(verbosity=2)
