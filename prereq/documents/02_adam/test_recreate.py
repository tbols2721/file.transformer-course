"""Hand calculations, state/ownership failures, oracle independence, and controls."""

import copy
import json
import math
import unittest

import numpy as np

import adam
import recreate as study


def array(values):
    return np.array(values, dtype=np.float64)


class AdamTests(unittest.TestCase):
    def test_exact_first_two_steps_and_hand_moments(self):
        optimizer = adam.Adam(array([1., -2., 3.]), alpha=.1, beta1=.5, beta2=.5, epsilon=.5)
        first = optimizer.step(array([2., -1., 0.]))
        np.testing.assert_array_equal(first["m"], [1., -.5, 0.])
        np.testing.assert_array_equal(first["v"], [2., .5, 0.])
        np.testing.assert_array_equal(first["mhat"], [2., -1., 0.])
        np.testing.assert_array_equal(first["vhat"], [4., 1., 0.])
        np.testing.assert_allclose(first["theta"], [23 / 25, -29 / 15, 3.], rtol=0, atol=3e-16)
        second = optimizer.step(array([-1., 2., 0.]))
        np.testing.assert_array_equal(second["m"], [0., .75, 0.])
        np.testing.assert_array_equal(second["v"], [1.5, 2.25, 0.])
        np.testing.assert_array_equal(second["mhat"], [0., 1., 0.])
        np.testing.assert_array_equal(second["vhat"], [2., 3., 0.])
        np.testing.assert_allclose(second["theta"], [23 / 25, -29 / 15 - .1 / (math.sqrt(3) + .5), 3.], rtol=0, atol=3e-16)

    def test_decimal_weighted_history_hand_and_mixed(self):
        for fixture, hand in ((study.HAND, True), (study.MIXED, False)):
            result = study.trace_case(fixture, hand)
            self.assertTrue(all(check["passed"] for check in result["checks"].values()))
            if hand:
                self.assertTrue(result["exact_hand_moments"])

    def test_constant_gradients_corrected_moments_and_zero(self):
        result = study.constant_case()
        self.assertEqual(len(result["checks"]), 12)
        self.assertTrue(all(check["passed"] for check in result["checks"].values()))
        optimizer = adam.Adam(array([4., -2.]))
        for _ in range(5):
            output = optimizer.step(array([0., 0.]))
            np.testing.assert_array_equal(output["theta"], [4., -2.])
        self.assertEqual(optimizer.state_dict()["t"], 5)

    def test_beta_zero_reduces_to_current_gradient(self):
        optimizer = adam.Adam(array([0., 0.]), alpha=.2, beta1=0, beta2=0, epsilon=.5)
        optimizer.step(array([8., -4.]))
        result = optimizer.step(array([-2., 0.]))
        np.testing.assert_array_equal(result["mhat"], [-2., 0.])
        np.testing.assert_array_equal(result["vhat"], [4., 0.])
        np.testing.assert_array_equal(result["update"], [-.16, 0.])

    def test_gradient_reversal_and_zero_after_nonzero_keep_memory(self):
        optimizer = adam.Adam(array([0.]), alpha=.1, beta1=.9, beta2=.9, epsilon=.1)
        optimizer.step(array([2.]))
        reversed_step = optimizer.step(array([-1.]))
        self.assertGreater(reversed_step["mhat"][0], 0.)
        self.assertLess(reversed_step["theta"][0], 0.)
        zero_step = optimizer.step(array([0.]))
        self.assertGreater(zero_step["update"][0], 0.)

    def test_parameter_ownership_and_noncontiguous_readonly(self):
        source = np.arange(6, dtype=np.float64)
        view = source[::2]
        view.flags.writeable = False
        optimizer = adam.Adam(view)
        source[:] = -100
        received = optimizer.parameters
        received[:] = 999
        np.testing.assert_array_equal(optimizer.parameters, [0., 2., 4.])

    def test_gradient_and_result_storage_are_independent(self):
        optimizer = adam.Adam(array([1., 2.]))
        gradient = array([2., -1.])
        result = optimizer.step(gradient)
        saved = optimizer.state_dict()
        gradient[:] = 100
        for key in study.FIELDS:
            result[key][:] = 100
        self.assertEqual(optimizer.state_dict(), saved)
        for left in study.FIELDS:
            for right in study.FIELDS:
                if left != right:
                    self.assertFalse(np.shares_memory(result[left], result[right]))

    def test_parameter_and_gradient_validation(self):
        class Subclass(np.ndarray):
            pass
        invalid = [[1.], 1., array(1.), array([]), array([[1.]]), np.array([1]),
                   np.array([1.], dtype=np.float32), array([np.inf]), array([np.nan]),
                   array([1.]).view(Subclass)]
        for value in invalid:
            with self.subTest(value=repr(value)), self.assertRaises(ValueError):
                adam.Adam(value)
        optimizer = adam.Adam(array([1., 2.]))
        saved = optimizer.state_dict()
        for value in invalid + [array([1.]), array([[1., 2.]])]:
            with self.subTest(value=repr(value)), self.assertRaises(ValueError):
                optimizer.step(value)
            self.assertEqual(optimizer.state_dict(), saved)

    def test_hyperparameter_ranges_and_types(self):
        for key in ("alpha", "beta1", "beta2", "epsilon"):
            for value in (True, float("nan"), float("inf"), 10 ** 1000, "0.1", np.float64(.1)):
                with self.subTest(key=key, value=repr(value)), self.assertRaises(ValueError):
                    adam.Adam(array([1.]), **{key: value})
        for key, values in (("alpha", [0., -1.]), ("epsilon", [0., -1.]), ("beta1", [-.1, 1., 2.]), ("beta2", [-.1, 1., 2.])):
            for value in values:
                with self.assertRaises(ValueError):
                    adam.Adam(array([1.]), **{key: value})

    def test_overflow_step_is_atomic_and_can_recover(self):
        optimizer = adam.Adam(array([1., -1.]))
        optimizer.step(array([.5, -.5]))
        saved = optimizer.state_dict()
        with self.assertRaises(ValueError):
            optimizer.step(array([1e200, 1.]))
        self.assertEqual(optimizer.state_dict(), saved)
        expected = adam.Adam.from_state_dict(saved).step(array([.1, -.2]))
        actual = optimizer.step(array([.1, -.2]))
        for key in study.FIELDS:
            np.testing.assert_array_equal(actual[key], expected[key])

    def test_update_overflow_and_allowed_underflow(self):
        optimizer = adam.Adam(array([1.]), alpha=1e308, beta1=0, beta2=0)
        saved = optimizer.state_dict()
        with self.assertRaises(ValueError):
            optimizer.step(array([10.]))
        self.assertEqual(optimizer.state_dict(), saved)
        tiny = adam.Adam(array([0.]), beta1=0, beta2=0, epsilon=1.)
        result = tiny.step(array([1e-200]))
        self.assertEqual(result["v"][0], 0.)
        self.assertTrue(np.isfinite(result["theta"]).all())

    def test_json_resume_exact_and_export_import_ownership(self):
        optimizer = adam.Adam(array([1., -2., 3.]), alpha=.1, beta1=.5, beta2=.5, epsilon=.5)
        optimizer.step(array(study.HAND["gradients"][0]))
        exported = json.loads(json.dumps(optimizer.state_dict(), allow_nan=False))
        restored = adam.Adam.from_state_dict(exported)
        exported["theta"][0] = -100
        exported["m"][0] = 200
        for gradient in study.HAND["gradients"][1:]:
            optimizer.step(array(gradient))
            restored.step(array(gradient))
        self.assertEqual(optimizer.state_dict(), restored.state_dict())
        outgoing = restored.state_dict()
        outgoing["v"][0] = -1
        self.assertGreaterEqual(restored.state_dict()["v"][0], 0.)

    def test_restore_rejects_invalid_schema_arrays_and_time(self):
        pristine = adam.Adam(array([1., 2.])).state_dict()
        invalid = [None, [], {**pristine, "extra": 0}, {key: value for key, value in pristine.items() if key != "m"}]
        for key, value in (("schema", "another_algorithm"), ("t", True), ("t", -1), ("t", 1.5),
                           ("t", adam.MAX_STEP + 1), ("m", [0.]), ("v", [-1., 0.]),
                           ("m", [1., 0.]), ("v", [1., 0.]), ("theta", [True, 2.]),
                           ("theta", [float("inf"), 2.]), ("m", [[0.], [0.]]), ("alpha", 0.)):
            candidate = copy.deepcopy(pristine)
            candidate[key] = value
            invalid.append(candidate)
        for state in invalid:
            with self.subTest(state=repr(state)), self.assertRaises(ValueError):
                adam.Adam.from_state_dict(state)
        self.assertEqual(adam.Adam.from_state_dict(pristine).state_dict(), pristine)

    def test_counter_limit_is_atomic(self):
        state = adam.Adam(array([1.])).state_dict()
        state["t"] = adam.MAX_STEP
        optimizer = adam.Adam.from_state_dict(state)
        with self.assertRaises(ValueError):
            optimizer.step(array([1.]))
        self.assertEqual(optimizer.state_dict(), state)

    def test_indexed_optimizer_matches_separate_gradient_routes(self):
        initial = study.references.initial_parameters(2, 3, 0)
        actual = study.dense_objective(initial, "array_ad")
        manual = study.dense_objective(initial, "manual_array")
        scalar = study.dense_objective(initial, "manual_scalar")
        self.assertTrue(study.comparison(actual["gradient"], manual["gradient"])["passed"])
        self.assertTrue(study.comparison(actual["gradient"], scalar["gradient"])["passed"])
        optimizer = adam.Adam(array(initial), alpha=.03)
        state = {"theta": list(initial), "m": [0.] * 13, "v": [0.] * 13, "t": 0}
        state = study.indexed_adam_step(state, manual["gradient"])
        step = optimizer.step(array(actual["gradient"]))
        for key in ("theta", "m", "v"):
            self.assertTrue(study.comparison(step[key].tolist(), state[key])["passed"])

    def test_six_wrong_controls_are_detected(self):
        controls = study.negative_controls()
        self.assertEqual(len(controls), 6)
        self.assertTrue(all(control["detected"] for control in controls.values()))
        self.assertEqual(controls["center_second_moment"]["wrong_theta"], [.6])

    def test_comparison_rejects_bad_values(self):
        for actual, expected in (([], []), ([1.], [1., 2.]), ([True], [1.]), ([np.nan], [1.]),
                                 ([1e308], [-1e308]), (array([1.]), [1.])):
            with self.subTest(actual=actual), self.assertRaises(ValueError):
                study.comparison(actual, expected)
        self.assertFalse(study.comparison([0.], [1.])["passed"])
        self.assertTrue(study.comparison([1.], [1.])["passed"])

    def test_evidence_comparison_fails_closed(self):
        actual = {"passed": True, "runtime": {"python": "example"}, "source_sha256": {"adam.py": "abc"}}
        study.check_saved(actual, copy.deepcopy(actual))
        for changed in ({**actual, "passed": False}, {**actual, "runtime": {}}, {**actual, "source_sha256": {}}):
            with self.assertRaises(ValueError):
                study.check_saved(actual, changed)
        with self.assertRaises(ValueError):
            study.check_saved({**actual, "passed": False}, {**actual, "passed": False})


if __name__ == "__main__":
    unittest.main()
