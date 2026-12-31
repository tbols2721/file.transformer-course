"""Independent hand cases and protocol/evidence checks for exact probability."""

import copy
from fractions import Fraction as Q
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import probability as p


class ProbabilityTests(unittest.TestCase):
    def setUp(self):
        self.model = {"a": Q(1, 2), "b": Q(1, 3), "c": Q(1, 6), "d": 0}
        self.x = {"a": -1, "b": 2, "c": 2, "d": 99}
        self.y = {"a": 0, "b": 1, "c": 1, "d": 1}

    def test_event_algebra_conditioning_and_zero_weights(self):
        self.assertEqual(p.probability(self.model, []), 0)
        self.assertEqual(p.probability(self.model, list(self.model)), 1)
        self.assertEqual(p.probability(self.model, ["a", "a", "d"]), Q(1, 2))
        left, right = {"a", "b"}, {"b", "c"}
        self.assertEqual(p.probability(self.model, left), Q(5, 6))
        self.assertEqual(p.probability(self.model, left | right),
                         p.probability(self.model, left)+p.probability(self.model, right)
                         -p.probability(self.model, left & right))
        self.assertEqual(p.conditional_probability(self.model, left, right), Q(2, 3))
        conditioned = p.condition(self.model, {"b", "c", "d"})
        self.assertEqual(conditioned, {"b": Q(2, 3), "c": Q(1, 3), "d": 0})
        self.assertEqual(p.probability(conditioned, {"b"}),
                         p.conditional_probability(self.model, {"b"}, {"b", "c", "d"}))
        self.assertFalse(p.events_independent(self.model, {"a"}, {"b"}))
        self.assertTrue(p.events_independent(self.model, {"d"}, {"a"}))
        for given in (set(), {"d"}):
            with self.assertRaises(ValueError):
                p.condition(self.model, given)
            with self.assertRaises(ValueError):
                p.conditional_probability(self.model, {"a"}, given)

    def test_pushforward_joint_marginal_and_hand_moments(self):
        self.assertEqual(p.pushforward(self.model, self.x), {-1: Q(1, 2), 2: Q(1, 2), 99: 0})
        joint = p.joint_law(self.model, [self.x, self.y])
        self.assertEqual(joint, {(-1, 0): Q(1, 2), (2, 1): Q(1, 2), (99, 1): 0})
        self.assertEqual(p.marginal(joint, 0), p.pushforward(self.model, self.x))
        self.assertEqual(p.marginal(joint, 1), {0: Q(1, 2), 1: Q(1, 2)})
        self.assertEqual(p.expectation(self.model, self.x), Q(1, 2))
        self.assertEqual(p.variance(self.model, self.x), Q(9, 4))
        self.assertEqual(p.covariance(self.model, self.x, self.y), Q(3, 4))
        self.assertEqual(p.covariance(self.model, self.y, self.x), Q(3, 4))
        self.assertEqual(p.covariance(self.model, self.x, self.x), p.variance(self.model, self.x))
        law = p.pushforward(self.model, self.x)
        self.assertEqual(p.expectation(law, {value: value for value in law}), Q(1, 2))
        constant = {outcome: 7 for outcome in self.model}
        self.assertEqual(p.variance(self.model, constant), 0)
        self.assertTrue(p.independent(self.model, [self.x, constant]))
        self.assertFalse(p.independent(self.model, [self.x, self.x]))

    def test_inspection_from_independent_integer_counts(self):
        # A population of 2000 model units: 20 defective, 18 alarms among them;
        # 1980 sound, 99 alarms among them. These are counts, not simulation.
        model = {"defect_alarm": Q(18, 2000), "defect_quiet": Q(2, 2000),
                 "sound_alarm": Q(99, 2000), "sound_quiet": Q(1881, 2000)}
        alarm = {"defect_alarm", "sound_alarm"}
        defect = {"defect_alarm", "defect_quiet"}
        self.assertEqual(p.probability(model, alarm), Q(117, 2000))
        self.assertEqual(p.conditional_probability(model, defect, alarm), Q(18, 117))
        self.assertEqual(p.conditional_probability(model, alarm, defect), Q(9, 10))
        self.assertEqual(p.conditional_probability(model, alarm, set(model)-defect), Q(1, 20))

    def test_pairwise_mutual_and_zero_covariance_counterexamples(self):
        bits = {(0, 0): Q(1, 4), (0, 1): Q(1, 4), (1, 0): Q(1, 4), (1, 1): Q(1, 4)}
        x = {row: row[0] for row in bits}
        y = {row: row[1] for row in bits}
        z = {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 0}
        self.assertTrue(p.independent(bits, [x, y]))
        self.assertTrue(p.independent(bits, [x, z]))
        self.assertTrue(p.independent(bits, [y, z]))
        self.assertTrue(p.pairwise_independent(bits, [x, y, z]))
        self.assertFalse(p.independent(bits, [x, y, z]))
        self.assertNotIn((1, 1, 1), p.joint_law(bits, [x, y, z]))
        model = {-1: Q(1, 3), 0: Q(1, 3), 1: Q(1, 3)}
        x, y = {-1: -1, 0: 0, 1: 1}, {-1: 1, 0: 0, 1: 1}
        self.assertEqual(p.covariance(model, x, y), 0)
        self.assertFalse(p.independent(model, [x, y]))
        self.assertEqual(p.joint_law(model, [x, y])[(0, 0)], Q(1, 3))
        self.assertEqual(p.pushforward(model, x)[0]*p.pushforward(model, y)[0], Q(1, 9))

    def test_finite_record_divisors_and_affine_scaling(self):
        summary = p.sample_summary([1, 2, 4])
        self.assertEqual(summary, {"count": 3, "mean": Q(7, 3), "centered_sum": Q(14, 3),
                                   "empirical_variance": Q(14, 9), "sample_variance": Q(7, 3)})
        self.assertEqual(p.sample_summary([5, 5])["sample_variance"], 0)
        self.assertEqual(p.sample_summary([Q(1, 2), Q(3, 2)])["sample_variance"], Q(1, 2))
        transformed = p.sample_summary([5, 8, 14])  # 3*x+2.
        self.assertEqual(transformed["mean"], 9)
        self.assertEqual(transformed["sample_variance"], 9*summary["sample_variance"])
        empirical = {"first": Q(1, 3), "second": Q(1, 3), "third": Q(1, 3)}
        self.assertEqual(p.variance(empirical, dict(zip(empirical, [1, 2, 4]))), summary["empirical_variance"])

    def test_inputs_are_preserved_and_laws_are_fresh(self):
        model, x, y = copy.deepcopy(self.model), copy.deepcopy(self.x), copy.deepcopy(self.y)
        event = ["a", "b"]
        before = copy.deepcopy((model, x, y, event))
        p.probability(model, event)
        p.conditional_probability(model, event, ["a", "b", "c"])
        copied, conditioned = p.validate_model(model), p.condition(model, event)
        p.pushforward(model, x)
        joint = p.joint_law(model, [x, y])
        p.marginal(joint, 0)
        p.expectation(model, x)
        p.variance(model, x)
        p.covariance(model, x, y)
        p.independent(model, [x, y])
        self.assertEqual((model, x, y, event), before)
        self.assertIsNot(copied, model)
        self.assertIsNot(conditioned, model)
        copied["a"] = 0
        self.assertEqual(model["a"], Q(1, 2))
        with self.assertRaises(ValueError):
            p.condition(model, ["missing"])
        self.assertEqual((model, x, y, event), before)

    def test_invalid_models_events_variables_and_marginals(self):
        for model in ({}, [], {"a": -1, "b": 2}, {"a": Q(1, 2)}, {"a": True},
                      {"a": 1.0}, {"a": "1"}, {"a": float("nan")}, {True: 1}, {1.0: 1}, {(0, False): 1}):
            with self.assertRaises(ValueError):
                p.validate_model(model)
        for event in ("a", None, ["missing"], [["a"]], [True], [1.0]):
            with self.assertRaises(ValueError):
                p.probability(self.model, event)
        for variable in ([], {"a": 0}, {**self.x, "missing": 1}, {**self.x, "a": True},
                         {**self.x, "a": 1.0}, {**self.x, "a": "1"}):
            with self.assertRaises(ValueError):
                p.expectation(self.model, variable)
        for variables in ([], self.x, [self.x]):
            with self.assertRaises(ValueError):
                p.independent(self.model, variables)
        with self.assertRaises(ValueError):
            p.joint_law(self.model, [])
        for law, axis in (({0: 1}, 0), ({(): 1}, 0), ({(0, 1): 1}, True),
                          ({(0, 1): 1}, -1), ({(0, 1): 1}, 2), ({(0, 1): 1}, 0.0),
                          ({(0,): Q(1, 2), (0, 1): Q(1, 2)}, 0), ({("zero", 1): 1}, 0)):
            with self.assertRaises(ValueError):
                p.marginal(law, axis)
        for values in ([], [1], "12", [1, True], [1, 2.0], [1, float("inf")]):
            with self.assertRaises(ValueError):
                p.sample_summary(values)

    def test_safe_exact_json_and_typed_outcomes(self):
        model = {"1": Q(1, 3), 1: Q(1, 3), (1, "1"): Q(1, 3)}
        records = p.law_records(model)
        encoded = json.loads(json.dumps(records))
        self.assertEqual([record["outcome"]["type"] for record in encoded], ["label", "rational", "tuple"])
        self.assertEqual(sum(Q(record["probability"]) for record in encoded), 1)
        self.assertEqual(p.jsonable({"rational": Q(1, 10), "count": 3, "passed": True}),
                         {"rational": "1/10", "count": 3, "passed": True})
        for value in ({Q(1, 2): 1}, 0.1, {"x": float("nan")}):
            with self.assertRaises(ValueError):
                p.jsonable(value)

    def test_protocol_repeatability_and_rejection_controls(self):
        result = p.experiment()
        self.assertEqual(result, p.experiment())
        self.assertTrue(result["passed"])
        self.assertEqual(result["inspection"]["posterior"], "2/13")
        self.assertEqual(result["dice"]["sum_mean"], "7")
        self.assertEqual(result["dice"]["sum_variance"], "35/6")
        self.assertEqual(result["sample"]["sample_variance"], "7/3")
        self.assertEqual(len(result["checks"]), 37)
        self.assertTrue(all(check["passed"] for check in result["checks"].values()))
        self.assertEqual(len(result["negative_controls"]), 3)
        self.assertTrue(all(control["rejected"] for control in result["negative_controls"].values()))
        p.check_saved(result, copy.deepcopy(result))
        for field in ("runtime", "source_sha256"):
            changed = copy.deepcopy(result)
            changed[field] = {}
            with self.assertRaisesRegex(ValueError, field):
                p.check_saved(result, changed)
        changed = copy.deepcopy(result)
        changed["inspection"]["posterior"] = "0"
        with self.assertRaisesRegex(ValueError, "saved result differs"):
            p.check_saved(result, changed)

    def test_cli_and_saved_result_from_an_external_directory(self):
        script = Path(__file__).resolve().with_name("probability.py")
        saved = json.loads(script.with_name("results.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            run = subprocess.run([sys.executable, "-B", str(script)], cwd=directory,
                                 check=True, capture_output=True, text=True)
            p.check_saved(json.loads(run.stdout), saved)
            self.assertEqual(run.stderr, "")
            checked = subprocess.run([sys.executable, "-B", str(script), "--check"], cwd=directory,
                                     check=True, capture_output=True, text=True)
            self.assertEqual(checked.stdout, "PASS: exact probability experiment and saved evidence match\n")
            self.assertEqual(checked.stderr, "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
