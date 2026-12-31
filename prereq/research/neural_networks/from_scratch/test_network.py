"""Independent numerical, behavioral, failure, and recovery checks for the lab."""

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from network import Network, XOR, binary_loss, checkpoint, gradient_check, restore, sigmoid
from train import experiment


class NetworkTests(unittest.TestCase):
    def test_hand_forward_and_loss(self):
        # d=2,h=1: W=[1,-1], hidden bias=0, output weight=2, output bias=.3.
        net = Network(2, 1, [1.0, -1.0, 0.0, 2.0, 0.3])
        hidden, z = net.forward((1.0, 0.0))
        self.assertEqual(hidden, [math.tanh(1.0)])
        self.assertAlmostEqual(z, 2 * math.tanh(1.0) + 0.3)
        self.assertAlmostEqual(binary_loss(z, 1.0), -math.log(sigmoid(z)))

    def test_gradients_all_parameters_and_batch_average(self):
        examples = (((0.2, -0.7), 1.0), ((1.3, 0.4), 0.0), ((-0.8, 0.6), 1.0))
        for seed in (0, 1, 9):
            net = Network.initialize(hidden=3, seed=seed)
            before = list(net.parameters)
            error, errors = gradient_check(net, examples)
            self.assertEqual(len(errors), 13)
            self.assertLess(error, 2e-8)
            self.assertEqual(net.parameters, before)
            batch_loss, batch_grad = net.loss_and_gradients(examples)
            singles = [net.loss_and_gradients((row,)) for row in examples]
            self.assertAlmostEqual(batch_loss, sum(pair[0] for pair in singles) / 3)
            for i, actual in enumerate(batch_grad):
                self.assertAlmostEqual(actual, sum(pair[1][i] for pair in singles) / 3)
            old_loss = batch_loss
            net.step(examples, 1e-4)
            self.assertLess(net.loss_and_gradients(examples)[0], old_loss)

    def test_numerical_extremes(self):
        for z in (-1000.0, 0.0, 1000.0):
            for y in (0.0, 1.0):
                self.assertTrue(math.isfinite(binary_loss(z, y)))
        self.assertEqual(binary_loss(1000.0, 0.0), 1000.0)
        self.assertEqual(binary_loss(-1000.0, 1.0), 1000.0)
        self.assertAlmostEqual(binary_loss(0.0, 1.0), math.log(2.0))

    def test_zero_initialization_stalls_balanced_xor(self):
        net = Network(2, 4, [0.0] * 17)
        loss, gradient = net.loss_and_gradients(XOR)
        self.assertAlmostEqual(loss, math.log(2))
        self.assertEqual(gradient, [0.0] * 17)
        net.step(XOR, 0.5)
        self.assertEqual(net.parameters, [0.0] * 17)

    def test_training_predeclared_seeds(self):
        for seed in range(5):
            with self.subTest(seed=seed):
                report, _ = experiment(seed=seed)
                self.assertEqual(report["correct_training_cases"], 4)
                self.assertLess(report["final_loss"], 0.03)

    def test_checkpoint_resume_matches_uninterrupted(self):
        full_report, full = experiment(seed=3, steps=300)
        _, prefix = experiment(seed=3, steps=123)
        # Actual JSON round trip, including all state needed by plain batch GD.
        resumed_report, resumed = experiment(steps=177, record=json.loads(json.dumps(prefix)))
        self.assertEqual(resumed, full)
        self.assertEqual(resumed_report["final_loss"], full_report["final_loss"])

    def test_invalid_inputs_and_checkpoint(self):
        net = Network.initialize()
        for data in ((), (((1.0,), 0.0),), (((1.0, math.nan), 0.0),),
                     (((0.0, 1.0), 2.0),), (((0.0, 1.0), True),)):
            with self.assertRaises(ValueError):
                net.loss_and_gradients(data)
        for rate in (0, -1, math.nan, math.inf, True):
            with self.assertRaises(ValueError):
                net.step(XOR, rate)
        for dimensions in ((0, 2), (2, 0), (True, 2)):
            with self.assertRaises(ValueError):
                Network.initialize(*dimensions)
        record = checkpoint(net, 0, 0.5, 0)
        for field, value in (("schema", 2), ("schema", True), ("schema", 1.0),
                             ("task", "other"), ("inputs", 3),
                             ("parameters", [math.nan] * 17),
                             ("parameters", [10**400] * 17), ("completed_steps", -1)):
            with self.assertRaises(ValueError):
                restore(dict(record, **{field: value}))

    def test_cli_external_cwd_and_invalid_checkpoint(self):
        script = Path(__file__).with_name("train.py")
        with tempfile.TemporaryDirectory() as directory:
            saved = Path(directory) / "checkpoint.json"
            command = [sys.executable, str(script), "--steps", "2", "--save", str(saved)]
            result = subprocess.run(command, cwd=directory, capture_output=True,
                                    text=True, timeout=10, check=True)
            self.assertEqual(json.loads(result.stdout)["completed_steps"], 2)
            command = [sys.executable, str(script), "--steps", "3", "--resume", str(saved)]
            result = subprocess.run(command, cwd=directory, capture_output=True,
                                    text=True, timeout=10, check=True)
            self.assertEqual(json.loads(result.stdout)["completed_steps"], 5)
            for invalid in ("[]", "null"):
                saved.write_text(invalid)
                result = subprocess.run(command, cwd=directory, capture_output=True,
                                        text=True, timeout=10)
                self.assertEqual(result.returncode, 2)
                self.assertNotIn("Traceback", result.stderr)
            for rate in ("-1", "nan", "inf", "0"):
                command = [sys.executable, str(script), "--steps", "0", "--learning-rate", rate]
                result = subprocess.run(command, cwd=directory, capture_output=True,
                                        text=True, timeout=10)
                self.assertEqual(result.returncode, 2)
                self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
