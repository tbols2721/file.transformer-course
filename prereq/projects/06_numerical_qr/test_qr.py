"""Contract tests and independent numerical checks for the pedagogical QR."""

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import experiment
import qr


class QRTests(unittest.TestCase):
    def test_small_hand_and_rectangular_factorizations(self):
        for shape in ((1, 1), (1, 3), (3, 1), (4, 3), (3, 4), (3, 3)):
            a = np.arange(1., 1 + np.prod(shape)).reshape(shape)
            q, r = qr.householder_qr(a)
            self.assertEqual(q.shape, (shape[0], min(shape)))
            self.assertEqual(r.shape, (min(shape), shape[1]))
            self.assertTrue(np.array_equal(np.tril(r, -1), np.zeros_like(r)))
            for value in qr.qr_metrics(a, q, r).values():
                self.assertLessEqual(value, 1e-13)
        q, r = qr.householder_qr(np.array([[3.], [4.]]))
        np.testing.assert_allclose(q[:, 0], [-.6, -.8], atol=1e-15, rtol=0)
        np.testing.assert_allclose(r, [[-5.]], atol=1e-15, rtol=0)

    def test_zero_and_dependent_qr_not_rank_decisions(self):
        for a in (np.zeros((2, 4)), np.array([[0., 1.], [0., 2.], [0., 3.]]),
                  np.array([[1., 2.], [2., 4.], [3., 6.]])):
            q, r = qr.householder_qr(a)
            for value in qr.qr_metrics(a, q, r).values():
                self.assertLessEqual(value, 1e-13)
            if a.shape[0] >= a.shape[1]:
                with self.assertRaises(ValueError):
                    qr.least_squares(a, np.ones(a.shape[0]))

    def test_readonly_strides_and_storage_ownership(self):
        base = np.arange(1., 25.).reshape(6, 4)
        original = base.copy()
        a = base[::-2, ::2]
        a.flags.writeable = False
        q, r = qr.householder_qr(a)
        np.testing.assert_array_equal(base, original)
        self.assertFalse(np.shares_memory(q, base))
        self.assertFalse(np.shares_memory(r, base))
        for modified in (False, True):
            qr.gram_schmidt(a, modified=modified)
            np.testing.assert_array_equal(base, original)
        b = np.array([1., 2., 2.])
        b.flags.writeable = False
        hand = experiment.fixtures()["tall_hand"]
        x = qr.least_squares(hand, b)
        np.testing.assert_array_equal(b, [1., 2., 2.])
        self.assertFalse(np.shares_memory(x, b))
        self.assertFalse(np.shares_memory(x, hand))

    def test_representation_shape_and_finiteness_rejections(self):
        bad = ([ [1., 2.] ], np.ones((2, 2), dtype=np.float32), np.ones((2, 2), dtype=np.int64),
               np.ones((2, 2), dtype=np.complex128), np.ones(2), np.ones((2, 0)),
               np.array([[np.nan]]), np.array([[np.inf]]),
               np.ma.array([[3.], [4.]], mask=[[False], [True]]),
               np.array([[3.], [4.]]).view(np.matrix))
        for a in bad:
            with self.subTest(a=repr(a)), self.assertRaises(ValueError):
                qr.householder_qr(a)
        a = np.eye(2)
        for b in ([1., 2.], np.ones((2, 1)), np.ones(3), np.array([1., np.nan]), np.ones(2, dtype=np.float32)):
            with self.assertRaises(ValueError):
                qr.least_squares(a, b)
        with self.assertRaises(ValueError):
            qr.least_squares(np.ones((2, 3)), np.ones(2))
        with self.assertRaises(ValueError):
            qr.gram_schmidt(np.ones((2, 3)))
        with self.assertRaises(ValueError):
            qr.gram_schmidt(np.zeros((3, 2)))

    def test_rank_threshold_policy_and_its_scaling_limitation(self):
        a = np.diag([1., 1e-18])
        b = np.array([1., 1e-18])
        with self.assertRaises(ValueError):
            qr.least_squares(a, b)
        np.testing.assert_allclose(qr.least_squares(a, b, rank_rtol=0), [1., 1.], atol=1e-14, rtol=0)
        # Same algebraic rank, different column scaling: default now accepts.
        np.testing.assert_allclose(qr.least_squares(np.eye(2), np.ones(2)), [1., 1.], atol=1e-14, rtol=0)
        for threshold in (True, np.bool_(False), -1., 1., np.inf, np.nan, "0", 1 + 0j, 10**10000):
            with self.assertRaises(ValueError):
                qr.least_squares(np.eye(2), np.ones(2), threshold)
        with self.assertRaises(ValueError):
            qr.least_squares(np.zeros((2, 2)), np.zeros(2), 0)

    def test_scaled_norm_reflector_sign_and_range_rejection(self):
        for vector, expected in (([3e200, 4e200], 5e200), ([3e-300, 4e-300], 5e-300)):
            self.assertLess(abs(qr.scaled_norm(np.array(vector)) / expected - 1), 1e-14)
        for first in (1., -1.):
            a = np.array([[first], [1e-12]])
            q, r = qr.householder_qr(a)
            self.assertLess(qr.qr_metrics(a, q, r)["relative_reconstruction_fro"], 1e-14)
        with self.assertRaises(ValueError):
            qr.householder_qr(np.array([[1.7e308], [1.7e308]]))
        with self.assertRaises(ValueError):
            qr.scaled_norm(np.array([1.7e308, 1.7e308]))
        with self.assertRaises(ValueError):
            qr.least_squares(np.array([[1e-300]]), np.array([1e300]))
        with self.assertRaisesRegex(ValueError, "underflows to zero"):
            qr.least_squares(np.diag([1e200, 1e190]), np.array([0., 1e-130]))
        with self.assertRaises(ValueError):
            qr.scaled_norm(np.array([1 + 2j]))
        with self.assertRaises(ValueError):
            qr.scaled_norm(np.ma.array([3., 4.], mask=[False, True]))
        with self.assertRaises(ValueError):
            qr.scaled_norm(np.array([[3., 4.]]).view(np.matrix))

    def test_independent_regression_and_zero_target(self):
        a = np.array([[1., -2., 3.], [2., 1., 0.], [-1., 3., 2.], [4., 2., -1.], [0., 1., 1.]])
        b = np.array([1., -2., .5, 4., -1.])
        original, original_b = a.copy(), b.copy()
        x = qr.least_squares(a, b)
        reference = np.linalg.lstsq(a, b, rcond=None)[0]
        np.testing.assert_allclose(x, reference, atol=1e-14, rtol=1e-14)
        self.assertLess(qr.ls_metrics(a, b, x)["normalized_stationarity"], 1e-13)
        np.testing.assert_array_equal(a, original)
        np.testing.assert_array_equal(b, original_b)
        np.testing.assert_array_equal(qr.least_squares(a, np.zeros(5)), np.zeros(3))
        self.assertEqual(qr.ls_metrics(a, np.zeros(5), np.zeros(3))["relative_residual_2"], 0)

    def test_declared_experiment_and_controls(self):
        result = experiment.run()
        self.assertTrue(result["passed"])
        self.assertEqual(len(result["negative_controls"]), 4)
        self.assertTrue(all(item["rejected"] for item in result["negative_controls"].values()))

    def test_evidence_tampering_rejected(self):
        actual = experiment.run()
        experiment.check_saved(actual, copy.deepcopy(actual))
        for key in ("runtime", "source_sha256", "observations", "passed"):
            saved = copy.deepcopy(actual)
            saved[key] = {} if key != "passed" else False
            with self.assertRaises(ValueError):
                experiment.check_saved(actual, saved)
        failed = copy.deepcopy(actual)
        failed["passed"] = False
        with self.assertRaises(ValueError):
            experiment.check_saved(failed, failed)
        with self.assertRaises(ValueError):
            experiment.check_saved(actual, [])

    def test_external_execution_and_saved_result(self):
        here = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as directory:
            output = subprocess.run([sys.executable, "-B", str(here / "experiment.py")], cwd=directory,
                                    check=True, capture_output=True, text=True)
            self.assertEqual(output.stderr, "")
            saved = json.loads((here / "results.json").read_text())
            experiment.check_saved(json.loads(output.stdout), saved)
            check = subprocess.run([sys.executable, "-B", str(here / "experiment.py"), "--check"], cwd=directory,
                                   check=True, capture_output=True, text=True)
            self.assertEqual(check.stderr, "")
            self.assertEqual(check.stdout, "PASS: numerical QR experiment and saved evidence match\n")


if __name__ == "__main__":
    unittest.main()
