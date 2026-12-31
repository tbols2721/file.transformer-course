"""Boundary, ownership, state, and held-out-workflow checks on small fixtures."""

import copy
import json
import math
import unittest
from unittest.mock import patch

import numpy as np

import baselines
import experiment
import learning as learn


class LearningTests(unittest.TestCase):
    def setUp(self):
        self.x, self.y = experiment.fixture()
        self.train = learn.Dataset("train", self.x, self.y)
        self.validation = learn.Dataset("validation", self.x, self.y)
        self.test = learn.Dataset("test", self.x, self.y)

    def candidate(self, name="small", alpha=.01):
        trainer = learn.Trainer(self.train, alpha, epochs=2, batch_size=3)
        experiment.run_to_end(trainer)
        return {"name": name, "checkpoint": trainer.state_dict()}

    def sealed(self):
        return learn.select_candidate(self.train, self.validation, [self.candidate()])

    def test_dataset_contract(self):
        bad = [("unknown", self.x, self.y), ("train", self.x.tolist(), self.y),
               ("train", self.x.astype(np.float32), self.y), ("train", self.x, self.y.ravel()),
               ("train", self.x[:0], self.y[:0]), ("train", self.x, self.y + .25)]
        for args in bad:
            with self.subTest(args=str(type(args[1]))), self.assertRaises(ValueError):
                learn.Dataset(*args)
        for value in (math.nan, math.inf):
            x = self.x.copy()
            x[0, 0] = value
            with self.assertRaises(ValueError):
                learn.Dataset("train", x, self.y)

    def test_dataset_snapshot(self):
        before = self.train.record()
        self.x[:] = 10
        self.y[:] = 0
        returned, labels = self.train.arrays("train")
        returned[:] = 5
        labels[:] = 1
        record = self.train.record()
        record["x"][0][0] = 9
        self.assertEqual(before, self.train.record())
        self.assertEqual(self.train.sha256, learn.digest(before))

    def test_sampling_provenance(self):
        a, b = learn.generate("train", 500, 11), learn.generate("validation", 500, 22)
        self.assertEqual(a.record(), learn.generate("train", 500, 11).record())
        self.assertFalse(set(a.record()["row_ids"]) & set(b.record()["row_ids"]))
        x, y = a.arrays("train")
        self.assertTrue(np.isin(x, learn.COORDINATES).all())
        np.testing.assert_array_equal(y, (x[:, :1] * x[:, 1:] > 0).astype(np.float64))
        self.assertLess(len(set(map(tuple, x.tolist()))), 500)  # repeated values are valid draws
        for count, seed in ((0, 1), (True, 1), (2, -1), (2, False)):
            with self.assertRaises(ValueError):
                learn.generate("train", count, seed)

    def test_training_roles(self):
        for data in (self.validation, self.test):
            with self.assertRaises(ValueError):
                learn.Trainer(data, .01)
            with self.assertRaises(ValueError):
                data.training_batch([0])
        for indices in ([], [0, 0], [True], [-1], [7], (0,)):
            with self.assertRaises(ValueError):
                self.train.training_batch(indices)

    def test_gradient_route(self):
        theta = learn.initial_parameters()
        tape = learn.loss_gradient(theta, self.x, self.y)
        manual = learn.manual_loss_gradient(theta, self.x, self.y)
        self.assertAlmostEqual(tape["loss"], manual["loss"], places=14)
        np.testing.assert_allclose(tape["gradient"], manual["gradient"], atol=1e-12, rtol=1e-10)
        self.assertTrue(all(row["passed"] for row in experiment.fixture_audits()))

    def test_sampler_short_batch(self):
        sampler = learn.EpochSampler(7, 3, 1)
        batches = [sampler.take() for _ in range(3)]
        self.assertEqual(list(map(len, batches)), [3, 3, 1])
        self.assertEqual(sorted(sum(batches, [])), list(range(7)))
        self.assertEqual(sampler.completed_epochs, 1)
        self.assertEqual(sampler.steps_taken, 3)
        sampler.take()
        self.assertEqual(sampler.epoch, 1)
        self.assertEqual(sampler.steps_taken, 4)

    def test_sampler_restore(self):
        sampler = learn.EpochSampler(7, 3, 2)
        sampler.take()
        restored = learn.EpochSampler.from_state_dict(json.loads(learn.canonical(sampler.state_dict())))
        for _ in range(13):
            self.assertEqual(sampler.take(), restored.take())
        self.assertEqual(sampler.state_dict(), restored.state_dict())

    def test_sampler_invalid(self):
        state = learn.EpochSampler(7, 3, 2).state_dict()
        changes = [("cursor", 1), ("cursor", 9), ("epoch", True), ("order", [0] * 7),
                   ("rng_state", [3, [0] * 625, None]), ("schema", "unknown")]
        # All-zero RNG words are a valid Python state; an out-of-range index is not.
        changes[4][1][1][-1] = 625
        for key, value in changes:
            wrong = copy.deepcopy(state)
            wrong[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                learn.EpochSampler.from_state_dict(wrong)

    def test_trainer_budget(self):
        trainer = learn.Trainer(self.train, .01, epochs=2, batch_size=3)
        rows = experiment.run_to_end(trainer)
        self.assertEqual(len(rows), 6)
        self.assertEqual(sum(row["epoch_end"] is not None for row in rows), 2)
        self.assertTrue(learn.audit_coverage(rows, 7, 3, 2))
        self.assertTrue(trainer.done)
        with self.assertRaises(StopIteration):
            trainer.step()

    def test_trainer_restore(self):
        trainer = learn.Trainer(self.train, .01, epochs=3, batch_size=3)
        trainer.step()
        state = json.loads(learn.canonical(trainer.state_dict()))
        restored = learn.Trainer.from_state_dict(state, self.train)
        self.assertEqual(experiment.run_to_end(trainer), experiment.run_to_end(restored))
        self.assertEqual(trainer.state_dict(), restored.state_dict())

    def test_trainer_invalid(self):
        trainer = learn.Trainer(self.train, .01, epochs=2, batch_size=3)
        trainer.step()
        state = trainer.state_dict()
        for key, value in (("dataset_sha256", "wrong"), ("online_count", 1), ("epochs", 0), ("online_sum", -1)):
            wrong = copy.deepcopy(state)
            wrong[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                learn.Trainer.from_state_dict(wrong, self.train)
        with self.assertRaises(ValueError):
            learn.Trainer.from_state_dict(state, self.validation)

    def test_trainer_atomic_failure(self):
        trainer = learn.Trainer(self.train, .01, epochs=2, batch_size=3)
        before = trainer.state_dict()
        with patch.object(learn, "loss_gradient", side_effect=ValueError("deliberate calculation failure")):
            with self.assertRaises(ValueError):
                trainer.step()
        self.assertEqual(before, trainer.state_dict())
        trainer.step()
        self.assertEqual(trainer.state_dict()["optimizer"]["t"], 1)

    def test_selection_completed(self):
        state = learn.Trainer(self.train, .01, epochs=2, batch_size=3).state_dict()
        with self.assertRaises(ValueError):
            learn.select_candidate(self.train, self.validation, [{"name": "unfinished", "checkpoint": state}])
        for candidates in ([], [self.candidate("duplicate"), self.candidate("duplicate")]):
            with self.assertRaises(ValueError):
                learn.select_candidate(self.train, self.validation, candidates)

    def test_selection_validation_only(self):
        candidate = self.candidate()
        for data in (self.train, self.test):
            with self.assertRaises(ValueError):
                learn.select_candidate(self.train, data, [candidate])

    def test_selection_tie_order(self):
        first = self.candidate("first")
        second = {"name": "second", "checkpoint": copy.deepcopy(first["checkpoint"])}
        for candidates in ([first, second], [second, first]):
            chosen = learn.select_candidate(self.train, self.validation, candidates)
            self.assertEqual(chosen.record()["winner"], candidates[0]["name"])
            self.assertEqual(chosen.record()["winner_index"], 0)

    def test_selection_lowest_loss(self):
        candidates = [self.candidate("slow", .003), self.candidate("fast", .03)]
        expected = min(candidates, key=lambda c: learn.evaluate(
            learn.Trainer.from_state_dict(c["checkpoint"], self.train).parameters,
            self.validation, "validation")["metrics"]["mean_bce"])
        chosen = learn.select_candidate(self.train, self.validation, candidates)
        self.assertEqual(chosen.record()["winner"], expected["name"])
        self.assertEqual(chosen.sha256, learn.select_candidate(self.train, self.validation, candidates).sha256)

    def test_selection_snapshot(self):
        candidate = self.candidate()
        chosen = learn.select_candidate(self.train, self.validation, [candidate])
        before = chosen.record()
        candidate["checkpoint"]["optimizer"]["theta"][0] = 999
        chosen.record()["checkpoint"]["optimizer"]["theta"][1] = 777
        chosen.parameters[:] = 123
        self.assertEqual(before, chosen.record())
        with self.assertRaises(ValueError):
            learn.SealedSelection({}, object())

    def test_test_requires_seal_and_once(self):
        calls = []

        def factory():
            calls.append(1)
            return self.test

        evaluator = learn.TestEvaluator(factory)
        with self.assertRaises(ValueError):
            evaluator.evaluate({})
        self.assertEqual(calls, [])
        chosen = self.sealed()
        result = evaluator.evaluate(chosen)
        self.assertEqual(result["selection_sha256"], chosen.sha256)
        with self.assertRaises(ValueError):
            evaluator.evaluate(chosen)
        self.assertEqual(calls, [1])
        self.assertEqual(evaluator.factory_calls, 1)

    def test_test_factory_failure(self):
        calls = []

        def factory():
            calls.append(1)
            raise ValueError("deliberate failed data read")

        evaluator = learn.TestEvaluator(factory)
        chosen = self.sealed()
        for _ in range(2):
            with self.assertRaises(ValueError):
                evaluator.evaluate(chosen)
        self.assertEqual(calls, [1])
        self.assertEqual(evaluator.factory_calls, 1)

    def test_coverage_faults(self):
        rows = experiment.run_to_end(learn.Trainer(self.train, .01, epochs=2, batch_size=3))
        for wrong in (rows[:-1], copy.deepcopy(rows)):
            if len(wrong) == len(rows):
                wrong[0]["indices"][0] = wrong[0]["indices"][1]
            with self.assertRaises(ValueError):
                learn.audit_coverage(wrong, 7, 3, 2)

    def test_hoeffding_contract(self):
        interval = learn.hoeffding_error_interval(0, 738)
        self.assertEqual(interval["lower"], 0)
        self.assertLess(interval["radius"], .05)
        self.assertAlmostEqual(interval["upper"], math.sqrt(math.log(40) / 1476))
        self.assertEqual(learn.hoeffding_error_interval(738, 738)["upper"], 1)
        for args in ((-1, 738), (739, 738), (0, 0), (True, 1), (1, 10, 0), (1, 10, 1)):
            with self.assertRaises(ValueError):
                learn.hoeffding_error_interval(*args)

    def test_baseline_training_and_frequency(self):
        for data in (self.validation, self.test):
            with self.assertRaises(ValueError):
                baselines.fit(data, epochs=2)
        frozen = baselines.fit(self.train, epochs=2, batch_size=3)
        record = json.loads(frozen)
        self.assertEqual(record["constant"]["p"], 4 / 9)
        self.assertEqual(record["affine"]["checkpoint"]["t"], 6)
        scores = baselines.score(frozen, self.test, "test")
        self.assertEqual(scores["constant"]["predictions"], [0.] * 7)
        self.assertEqual(scores["constant"]["metrics"]["error_count"], 3)
        self.assertEqual(record, json.loads(frozen))

    def test_affine_gradient(self):
        theta = np.zeros(3, dtype=np.float64)
        result = baselines.affine_loss_gradient(theta, self.x, self.y)
        dz = (.5 - self.y) / 7
        expected = np.array([sum(float(self.x[i, j] * dz[i, 0]) for i in range(7)) for j in range(2)]
                            + [sum(float(dz[i, 0]) for i in range(7))], dtype=np.float64)
        self.assertAlmostEqual(result["loss"], math.log(2))
        np.testing.assert_allclose(result["gradient"], expected, atol=1e-15)
        with self.assertRaises(ValueError):
            baselines.affine_loss_gradient(np.zeros(2, dtype=np.float64), self.x, self.y)

    def test_defect_controls(self):
        controls = experiment.defect_controls()
        self.assertEqual(len(controls), 8)
        self.assertTrue(all(row["detected"] for row in controls))
        with self.assertRaises(ValueError):
            experiment.compare("nonfinite", [math.nan], [0])
        with self.assertRaises(ValueError):
            experiment.compare("wrong_shape", [0], [0, 0])


if __name__ == "__main__":
    unittest.main()
