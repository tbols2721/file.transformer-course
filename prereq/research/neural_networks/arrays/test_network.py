"""Numerical tests require NumPy; they are not silently skipped when it is absent."""

import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("arrays_experiment_under_test", HERE / "experiment.py")
lab = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = lab
SPEC.loader.exec_module(lab)
net = lab.net


class BatchedNetworkTests(unittest.TestCase):
    def test_hidden_major_pack_shapes_and_independent_storage(self):
        flat = [float(i) for i in range(11)]
        model = net.pack(flat, 3, 2)
        self.assertEqual(model["W1"].tolist(), [[0, 1, 2], [3, 4, 5]])
        self.assertEqual(model["b1"].tolist(), [[6, 7]])
        self.assertEqual(model["W2"].tolist(), [[8], [9]])
        self.assertEqual(model["b2"].tolist(), [[10]])
        self.assertEqual(net.unpack(model), flat)
        flat[0] = -100
        self.assertEqual(model["W1"][0, 0], 0)
        unpacked = net.unpack(model)
        unpacked[1] = -100
        self.assertEqual(model["W1"][0, 1], 1)

    def test_nonsquare_affine_and_all_hand_gradient_coordinates(self):
        hand = lab.hand_cases()
        self.assertEqual(hand["affine_actual"], [0.5, 9.0, -3.5, 0.0])
        self.assertAlmostEqual(hand["loss_actual"], math.log(2.0), places=14)
        self.assertEqual(hand["gradient_actual"],
                         [-1, 2, -2.5, 1.5, -3, 3.75, 0, 0, 0, 0, 0])
        self.assertTrue(all(check["passed"] for check in hand["checks"].values()))

    def test_every_gradient_and_one_update_against_independent_references(self):
        count = 0
        for case in lab.CASES:
            with self.subTest(case=case["name"]):
                record = lab.gradient_case(case)
                count += record["parameter_count"]
                self.assertEqual(len(record["checks"]), 11)
                self.assertTrue(all(check["passed"] for check in record["checks"].values()), record)
                self.assertEqual(record["checks"]["gradient_scalar_ad"]["coordinates"],
                                 record["parameter_count"])
        self.assertEqual(count, 44)

    def test_stable_extreme_logits_and_binary_domain(self):
        logits = np.array([[-1000], [1000], [-1000], [1000]], dtype=np.float64)
        targets = np.array([[1], [0], [0], [1]], dtype=np.float64)
        np.testing.assert_array_equal(net.binary_losses(logits, targets), [[1000], [1000], [0], [0]])
        np.testing.assert_array_equal(net.sigmoid(logits), [[0], [1], [0], [1]])
        for bad in (targets.ravel(), targets.astype(bool), np.full((4, 1), 0.5),
                    np.ones((4, 4)), np.array([[0], [1], [0], [float("nan")]])):
            with self.subTest(shape=bad.shape, dtype=bad.dtype):
                with self.assertRaises(ValueError):
                    net.binary_losses(logits, bad)

    def test_shape_dtype_and_nonfinite_rejections(self):
        model = net.pack(lab.initial_parameters(3, 2, 19), 3, 2)
        x = np.zeros((4, 3), dtype=np.float64)
        y = np.zeros((4, 1), dtype=np.float64)
        bad_inputs = [x.tolist(), x.ravel(), np.zeros((0, 3)), np.zeros((4, 2)),
                      np.zeros((4, 3, 1)), x.astype(np.float32), x.astype(int),
                      x.astype(bool), x.astype(complex), x.astype(object),
                      np.full((4, 3), np.inf), np.full((4, 3), np.nan)]
        for bad in bad_inputs:
            with self.subTest(input_type=type(bad), shape=getattr(bad, "shape", None)):
                with self.assertRaises(ValueError):
                    net.loss_and_gradients(model, bad, y)
        for bad_y in (y.ravel(), np.zeros((1, 4)), np.zeros((4, 2)), np.zeros((3, 1))):
            with self.assertRaises(ValueError):
                net.loss_and_gradients(model, x, bad_y)
        for key, value in (("W1", np.zeros((3, 2))), ("b1", np.zeros(2)),
                           ("W2", np.zeros((1, 2))), ("b2", np.zeros(())),
                           ("W1", np.full((2, 3), np.inf))):
            malformed = dict(model)
            malformed[key] = value
            with self.assertRaises(ValueError):
                net.loss_and_gradients(malformed, x, y)
        with self.assertRaises(ValueError):
            net.forward({**model, "unused": x}, x)
        for d, h in ((True, 2), (3, False), (0, 2), (3, 0), (3.0, 2)):
            with self.assertRaises(ValueError):
                net.pack([0.0] * 11, d, h)
        for bad in ([0.0] * 10, [True] * 11, [float("inf")] * 11, [10**400] * 11):
            with self.assertRaises(ValueError):
                net.pack(bad, 3, 2)

    def test_no_mutation_and_readonly_noncontiguous_inputs(self):
        model = net.pack(lab.initial_parameters(3, 2, 19), 3, 2)
        x, y = lab.arrays(lab.CASES[2]["examples"])
        x, y = x[::-1], y[::-1]
        original = {key: value.copy() for key, value in model.items()}
        original_x, original_y = x.copy(), y.copy()
        for array in list(model.values()) + [x, y]:
            array.setflags(write=False)
        calculated = net.loss_and_gradients(model, x, y)
        updated, loss = net.step(model, x, y, 0.5)
        self.assertEqual(loss, calculated["loss"])
        for key in net.KEYS:
            np.testing.assert_array_equal(model[key], original[key])
            self.assertFalse(np.shares_memory(updated[key], model[key]))
            self.assertFalse(np.shares_memory(calculated["gradient"][key], model[key]))
        np.testing.assert_array_equal(x, original_x)
        np.testing.assert_array_equal(y, original_y)

    def test_nonfinite_intermediates_and_updates_fail_without_mutation(self):
        model = net.pack([2.0, 0.0, 1.0, 0.0], 1, 1)
        with self.assertRaises(ValueError):
            net.forward(model, np.array([[1e308]], dtype=np.float64))
        model = net.pack([0.0, 0.0, 1.0, 0.0], 1, 1)
        before = net.unpack(model)
        x, y = np.array([[1e308]], dtype=np.float64), np.array([[0]], dtype=np.float64)
        with self.assertRaises(ValueError):
            net.step(model, x, y, 1e308)
        self.assertEqual(net.unpack(model), before)
        for rate in (True, 0, -0.1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                net.step(model, x, y, rate)

    def test_deliberate_negative_controls_are_detected(self):
        controls = lab.negative_controls()
        self.assertEqual(len(controls), 4)
        self.assertTrue(all(control["detected"] for control in controls.values()), controls)
        self.assertEqual(controls["wrong_target_broadcast"]["wrong_shape"], [4, 4])
        self.assertGreater(controls["double_mean"]["comparison"]["max_scaled_error"], 1)
        self.assertGreater(controls["missing_bias_reduction"]["comparison"]["max_scaled_error"], 1)

    def test_finite_difference_stencils_and_comparison_reject_bad_domains(self):
        parameters = [0.0, 0.0, 0.0, 0.0]
        examples = (((1.0,), 0.0),)
        fd = lab.finite_differences(parameters, 1, 1, examples)
        self.assertTrue(lab.comparison(fd["gradient"], [0, 0, 0, 0.5], 1e-8, 1e-5)["passed"])
        self.assertEqual(parameters, [0, 0, 0, 0])
        with self.assertRaises(ValueError):
            lab.finite_differences([1e300, 0, 0, 0], 1, 1, examples)
        for epsilon in (True, 0, math.inf, math.nan):
            with self.assertRaises(ValueError):
                lab.finite_differences(parameters, 1, 1, examples, epsilon)
        for actual, reference, atol, rtol in (([math.nan], [0], 1e-12, 1e-10),
                ([1e308], [1e308], 1e308, 1e308), ([1e308], [-1e308], 1e-12, 0),
                ([0], [0], True, 0), ([], [], 1e-12, 0)):
            with self.assertRaises(ValueError):
                lab.comparison(actual, reference, atol, rtol)

    def test_external_directory_cli_reproducibility_and_provenance_diagnostics(self):
        with tempfile.TemporaryDirectory() as temporary:
            record_path = Path(temporary) / "observed.json"
            base = [sys.executable, "-B", str(HERE / "experiment.py")]
            first = subprocess.run(base + ["--output", str(record_path)], cwd=temporary,
                                   capture_output=True, text=True, check=False)
            self.assertEqual(first.returncode, 0, first.stderr)
            record = json.loads(record_path.read_text())
            self.assertTrue(record["passed"])
            self.assertEqual(record["summary"]["actual_comparison_groups"], 148)
            self.assertEqual(record["summary"]["detected_controls"], 4)
            self.assertEqual(record["summary"]["passed_training_runs"], 5)
            repeated = subprocess.run(base + ["--check", str(record_path)], cwd=temporary,
                                      capture_output=True, text=True, check=False)
            self.assertEqual(repeated.returncode, 0, repeated.stderr)
            self.assertIn("exact saved record match", repeated.stdout)
            record["runtime"]["numpy"] = "deliberately altered provenance"
            record_path.write_text(json.dumps(record))
            wrong = subprocess.run(base + ["--check", str(record_path)], cwd=temporary,
                                   capture_output=True, text=True, check=False)
            self.assertEqual(wrong.returncode, 1)
            self.assertIn("provenance differs", wrong.stderr)


if __name__ == "__main__":
    unittest.main()
