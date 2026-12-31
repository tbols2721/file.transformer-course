"""Hand identities, topology failures, independent comparisons, and CLI evidence."""

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import engine as ad
from experiment import (CASES, Network, comparison, finite_differences, gradient_case,
                        initial_parameters, mlp_loss_and_gradients, shared_graph_control, train)


class EngineTests(unittest.TestCase):
    def test_duplicate_edges_and_diamond_accumulation(self):
        tape = []
        x = ad.leaf(tape, 2)
        square = ad.mul(tape, x, x)
        self.assertEqual(tape[square][1], ((x, 2.0), (x, 2.0)))
        self.assertEqual(ad.backward(tape, square)[x], 4)
        left = ad.mul(tape, square, ad.leaf(tape, 3))
        right = ad.add(tape, square, x)
        output = ad.add(tape, left, right)
        self.assertEqual(ad.value(tape, output), 18)
        self.assertEqual(ad.backward(tape, output)[x], 17)
        self.assertTrue(shared_graph_control()["control_detected"])
        self.assertEqual(shared_graph_control()["missing_accumulation_derivative"], 6)

    def test_fresh_adjoint_seeds_and_disconnected_descendants(self):
        tape = []
        x, unrelated = ad.leaf(tape, 2), ad.leaf(tape, 10)
        output = ad.mul(tape, x, x)
        descendant = ad.mul(tape, output, unrelated)
        before = list(tape)
        first, second = ad.backward(tape, output), ad.backward(tape, output)
        self.assertEqual(first, second)
        self.assertIsNot(first, second)
        self.assertEqual(first, [4.0, 0.0, 1.0, 0.0])
        self.assertEqual(ad.backward(tape, output, seed=-0.5), [-2.0, 0.0, -0.5, 0.0])
        self.assertEqual(ad.backward(tape, output, seed=0), [0.0] * len(tape))
        self.assertEqual(ad.backward(tape, x), [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(first[descendant], 0)
        self.assertEqual(tape, before)

    def test_hand_multivariate_and_unary_chain_rules(self):
        tape = []
        x, y = ad.leaf(tape, 2), ad.leaf(tape, 3)
        result = ad.mul(tape, ad.add(tape, x, y), x)  # x²+xy
        gradient = ad.backward(tape, result)
        self.assertEqual(ad.value(tape, result), 10)
        self.assertEqual((gradient[x], gradient[y]), (7, 2))
        tape = []
        x = ad.leaf(tape, 0.3)
        result = ad.log(tape, ad.exp(tape, ad.neg(tape, x)))  # log(exp(-x))=-x
        self.assertAlmostEqual(ad.value(tape, result), -0.3)
        self.assertAlmostEqual(ad.backward(tape, result)[x], -1)
        tape = []
        x = ad.leaf(tape, 0.4)
        result = ad.tanh(tape, ad.mul(tape, x, x))
        self.assertAlmostEqual(ad.backward(tape, result)[x], 0.8 / math.cosh(0.16)**2)

    def test_sum_mean_and_stable_logit_loss(self):
        tape = []
        x, y = ad.leaf(tape, 2), ad.leaf(tape, 5)
        mean = ad.mean_nodes(tape, [x, y, x])
        self.assertEqual(ad.value(tape, mean), 3)
        gradient = ad.backward(tape, mean)
        self.assertEqual((gradient[x], gradient[y]), (2/3, 1/3))
        empty_sum = ad.sum_nodes(tape, [])
        self.assertEqual(ad.value(tape, empty_sum), 0)
        with self.assertRaises(ValueError):
            ad.mean_nodes(tape, [])
        for logit, target, expected_loss, expected_gradient in (
                (1000, 0, 1000, 1), (-1000, 1, 1000, -1),
                (1000, 1, 0, 0), (-1000, 0, 0, 0), (0, 1, math.log(2), -0.5)):
            with self.subTest(logit=logit, target=target):
                local = []
                z = ad.leaf(local, logit)
                loss = ad.binary_loss(local, z, target)
                self.assertEqual(ad.value(local, loss), expected_loss)
                self.assertEqual(ad.backward(local, loss)[z], expected_gradient)

    def test_values_domains_indices_and_overflow_fail(self):
        for number in (True, math.nan, math.inf, "2", None, 10**400):
            with self.assertRaises(ValueError):
                ad.leaf([], number)
        for number in (0, -1):
            tape = []
            with self.assertRaises(ValueError):
                ad.log(tape, ad.leaf(tape, number))
        for operation, number in ((ad.exp, 1000), (ad.log, 5e-324)):
            tape = []
            index = ad.leaf(tape, number)
            with self.assertRaises(ValueError):
                operation(tape, index)
            self.assertEqual(len(tape), 1)
        tape = []
        x = ad.leaf(tape, 1)
        for index in (-1, 1, True, 0.0, None):
            with self.assertRaises(ValueError):
                ad.add(tape, x, index)
        for seed in (True, math.nan, math.inf, "1"):
            with self.assertRaises(ValueError):
                ad.backward(tape, x, seed)
        for target in (True, math.nan, math.inf, -1, 2, "1"):
            with self.assertRaises(ValueError):
                ad.binary_loss(tape, x, target)
        a = ad.mul(tape, x, ad.leaf(tape, 1e200))
        b = ad.mul(tape, a, ad.leaf(tape, 1e100))
        snapshot = list(tape)
        with self.assertRaises(ValueError):
            ad.backward(tape, b, 1e100)
        self.assertEqual(tape, snapshot)

    def test_structural_graph_validation(self):
        bad_tapes = (
            (), [], [[1.0, ()]], [(True, ())], [(math.nan, ())], [(1.0, [])],
            [(1.0, ((0, 1.0),))],  # self edge
            [(1.0, ()), (2.0, ((2, 1.0),))],  # forward edge
            [(1.0, ()), (2.0, ((-1, 1.0),))],
            [(1.0, ()), (2.0, ((True, 1.0),))],
            [(1.0, ()), (2.0, ((0, math.inf),))],
            [(1.0, ()), (2.0, ([0, 1.0],))],
        )
        for tape in bad_tapes:
            with self.subTest(tape=tape), self.assertRaises(ValueError):
                ad.backward(tape, 0)
        # Even an invalid disconnected record is rejected structurally.
        with self.assertRaises(ValueError):
            ad.backward([(1.0, ()), (2.0, ((1, 1.0),))], 0)


class ExperimentTests(unittest.TestCase):
    def test_every_parameter_manual_and_independent_differences(self):
        for case in CASES:
            with self.subTest(case=case["name"]):
                parameters = initial_parameters(case["inputs"], case["hidden"], case["seed"])
                self.assertEqual(parameters, Network.initialize(case["inputs"], case["hidden"], case["seed"]).parameters)
                result = gradient_case(case)
                self.assertTrue(result["manual_comparison"]["loss"]["within_tolerance"])
                self.assertTrue(result["manual_comparison"]["gradient"]["within_tolerance"])
                self.assertTrue(result["finite_difference_comparison"]["within_tolerance"])
                self.assertEqual(len(result["autodiff_gradient"]), result["parameter_count"])

    def test_model_validation_and_rebuilt_graphs(self):
        parameters = initial_parameters(1, 1, 0)
        rows = (((0.2,), 1.0), ((-0.3,), 0.0))
        first = mlp_loss_and_gradients(parameters, 1, 1, rows)
        changed = list(parameters)
        changed[-1] += 0.5
        second = mlp_loss_and_gradients(changed, 1, 1, rows)
        self.assertNotEqual(first["logits"], second["logits"])
        self.assertEqual(first, mlp_loss_and_gradients(parameters, 1, 1, rows))
        self.assertEqual(parameters, initial_parameters(1, 1, 0))
        invalid = (([], 1, 1, rows), (parameters, 0, 1, rows),
                   (parameters, 1, 1, ()), (parameters, 1, 1, (((1, 2), 0),)),
                   (parameters, 1, 1, (((math.nan,), 0),)),
                   (parameters, 1, 1, (((0.2,), True),)))
        for args in invalid:
            with self.assertRaises(ValueError):
                mlp_loss_and_gradients(*args)
            with self.assertRaises(ValueError):
                finite_differences(*args)
        with self.assertRaises(ValueError):
            comparison([math.nan], [0])
        # Finite tolerances can still overflow when the allowance is formed.
        # An infinite denominator must not turn a genuine error into a pass.
        with self.assertRaises(ValueError):
            comparison([2.0], [1.0], atol=1e308, rtol=1e308)

    def test_short_training_repeatability_and_initial_state(self):
        first, second = train(3, steps=20), train(3, steps=20)
        self.assertEqual(first, second)
        self.assertLess(first["final_loss"], first["starting_loss"])
        initial = train(3, steps=0)
        self.assertEqual(initial["final_parameters"], initial_parameters(2, 4, 3))
        for check in first["manual_same_state_checks"]:
            self.assertTrue(check["gradient"]["within_tolerance"])

    def test_external_cli_and_recorded_fixed_experiment(self):
        here = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, "-B", str(here / "experiment.py")],
                                    cwd=directory, capture_output=True, text=True,
                                    timeout=90, check=True)
        self.assertEqual(result.stderr, "")
        actual = json.loads(result.stdout)
        expected = json.loads((here / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(actual["runtime"], expected["runtime"], "recorded runtime differs")
        self.assertEqual(actual["source_sha256"], expected["source_sha256"], "recorded source differs")
        self.assertEqual(actual, expected)
        self.assertTrue(actual["passed"])
        self.assertEqual([run["seed"] for run in actual["training"]], [0, 1, 2, 3, 4])
        for run in actual["training"]:
            self.assertEqual(run["steps"], 4000)
            self.assertEqual(run["correct_training_cases"], 4)
            self.assertLess(run["final_loss"], 0.03)
            self.assertEqual([row["step"] for row in run["manual_same_state_checks"]], [0, 1, 100, 1000, 4000])


if __name__ == "__main__":
    unittest.main(verbosity=2)
