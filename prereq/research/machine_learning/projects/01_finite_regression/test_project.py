# Entrypoint shim: compile exact loader bytes; never import its pyc cache.
if "__checked_source_loader__" not in globals():
    import hashlib as _hashlib
    from pathlib import Path as _Path
    import sys as _sys
    from types import ModuleType as _ModuleType
    _loader_path = _Path(__file__).resolve().with_name("source_loader.py")
    _loader_bytes = _loader_path.read_bytes()
    _loader = _ModuleType("_finite_regression_checked_loader")
    _loader.__file__ = str(_loader_path)
    _loader.__checked_source_bytes__ = _loader_bytes
    _loader.__checked_source_sha256__ = _hashlib.sha256(_loader_bytes).hexdigest()
    _sys.modules[_loader.__name__] = _loader
    exec(compile(_loader_bytes, str(_loader_path), "exec", dont_inherit=True), _loader.__dict__)
    if _loader_path.read_bytes() != _loader_bytes:
        raise ValueError("checked loader source changed during bootstrap execution")
    _checked_modules = _loader.bootstrap(__file__)
    if __name__ == "__main__":
        import unittest as _unittest
        _unittest.main(module=_checked_modules["test_project"], verbosity=2)
else:
    """Hand fixtures, strict domains, counted role workflow and development CLI tests."""
    from dataclasses import FrozenInstanceError
    from fractions import Fraction as F
    import json
    from pathlib import Path
    import subprocess
    import sys
    import tempfile
    import unittest
    from unittest.mock import patch
    import numpy as np
    import data
    import models
    import preflight
    import risk
    import workflow
    import runner
    import inventory
    import hashlib
    import os
    import py_compile
    import shutil


    class FiniteRegressionTests(unittest.TestCase):
        def setUp(self):
            self.a = np.array([[1, 0], [1, 1], [1, 2]], dtype=np.float64)
            self.y = np.array([1, 2, 2], dtype=np.float64)
            self.train, self.validation, self.test = preflight.tiny_records()

        def test_exact_hand_QR_and_constant_oracles_not_population_rows(self):
            theta = models.solve_design(self.a, self.y)
            np.testing.assert_allclose(theta, [float(F(7, 6)), .5], atol=1e-14, rtol=0)
            residual = self.y-self.a @ theta
            np.testing.assert_allclose(residual, [-1/6, 1/3, -1/6], atol=1e-14, rtol=0)
            self.assertAlmostEqual(float(residual @ residual), float(F(1, 6)), places=14)
            self.assertAlmostEqual(float(residual @ residual)/3, float(F(1, 18)), places=14)
            mean = sum(F(int(y)) for y in self.y)/3
            self.assertEqual(mean, F(5, 3))
            self.assertEqual(sum((mean-F(int(y)))**2 for y in self.y)/3, F(2, 9))
            with self.assertRaises(ValueError):
                data.dataset("train", [(0, 1), (1, 2), (2, 2)])

        def test_adapter_live_representation_ownership_and_policy(self):
            snapshot = self.a.copy()
            self.a.flags.writeable = False
            models.solve_design(self.a, self.y)
            np.testing.assert_array_equal(self.a, snapshot)
            for a in (self.a.astype(np.float32), np.ma.array(self.a), self.a.view(np.matrix), [[1, 0], [1, 1]],
                      np.empty((0, 2)), np.ones((1, 2)), np.full((3, 2), np.nan)):
                with self.subTest(a=type(a)), self.assertRaises(ValueError):
                    models.solve_design(a, self.y)
            for policy in (True, -1, 1, float("nan"), "0", []):
                with self.subTest(policy=policy), self.assertRaises(ValueError):
                    models.solve_design(snapshot, self.y, policy)
            with self.assertRaises(ValueError):
                models.solve_design(np.ones((3, 2), dtype=np.float64), self.y)
            for a, y in ((np.full((4, 1), 1e308), np.ones(4)),
                         (np.diag([1e-300, 1e-300]), np.array([1e300, 1e300])),
                         (np.diag([1e200, 1e190]), np.array([0., 1e-130]))):
                with self.subTest(boundary=a.tolist()), self.assertRaises(ValueError):
                    models.solve_design(a, y)

        def test_role_support_identity_and_owned_snapshots(self):
            rows = list(self.train.rows); owned = data.Dataset("train", rows); rows.clear()
            self.assertEqual(len(owned.rows), 3)
            with self.assertRaises(FrozenInstanceError):
                owned.rows[0].x = 2
            data.disjoint(self.train, self.validation, self.test)
            self.assertEqual(self.train.rows[0].x, self.test.rows[0].x)
            self.assertEqual(self.train.rows[0].y, self.test.rows[0].y)
            self.assertNotEqual(self.train.rows[0].identifier, self.test.rows[0].identifier)
            for pairs in ([], [(0, 1)], [(1, 2)], [(3, 4)], [(0, 5)], [(True, 0)], [(0, "2")], [(0, np.nan)], [None]):
                with self.subTest(pairs=pairs), self.assertRaises(ValueError):
                    data.dataset("train", pairs)
            for role in ("principal", "invalid", None):
                with self.assertRaises(ValueError):
                    data.dataset(role, [(0, 0)])
            with self.assertRaises(ValueError):
                data.Dataset("train", self.train.rows, "unknown")
            with self.assertRaises(ValueError):
                data.Dataset("train", [self.train.rows[0], self.train.rows[0]])
            with self.assertRaises(ValueError):
                data.Dataset("test", self.train.rows)
            self.assertEqual(data.from_record(self.train.record()), self.train)

        def test_bounded_RAW_and_target_contract_every_boundary(self):
            for raw in (-1e308, -2, 0, 1, 2, 4, 6, 1e308):
                for y in (0, 1, 2, 3, 4):
                    record = risk.bounded_loss(raw, y)
                    self.assertGreaterEqual(record["normalized_loss"], 0)
                    self.assertLessEqual(record["normalized_loss"], 1)
                    self.assertEqual(record["raw"], raw)
            self.assertEqual(risk.bounded_loss(-2, 1)["normalized_loss"], 1/16)
            self.assertEqual(risk.bounded_loss(6, 1)["normalized_loss"], 9/16)
            for bad in (np.inf, -np.inf, np.nan, True, "2", None, 10**400):
                with self.assertRaises(ValueError):
                    risk.bounded_loss(bad, 2)
            for y in (-1, 5, np.inf, np.nan, True, "2"):
                with self.assertRaises(ValueError):
                    risk.bounded_loss(0, y)

        def test_finite_risk_identity_exact_reference_and_zero_mass(self):
            joint = risk.six_point_law()
            result = risk.risk_decomposition(joint, {0: 2, 1: 2, 2: 2, 3: 100})
            self.assertAlmostEqual(result["direct"], float(F(5, 3)), places=14)
            self.assertAlmostEqual(result["noise"], 1, places=14)
            self.assertAlmostEqual(result["excess"], float(F(2, 3)), places=14)
            self.assertLessEqual(result["discrepancy"], 1e-14)
            self.assertFalse(result["rows"][-1]["conditional_defined"])
            self.assertEqual(result["rows"][-1]["mean"], 0)
            self.assertEqual(result["direct"], risk.risk_decomposition(joint, {0: 2, 1: 2, 2: 2, 3: -1e308})["direct"])
            shifted = [(0, 0, .25), (0, 2, .25), (3, 2, .5)]
            row = risk.risk_decomposition(shifted, {0: 1, 3: 2})["rows"][-1]
            self.assertTrue(row["conditional_defined"]); self.assertEqual(row["mean"], 2)
            for law in ([], [(0, 0, .9)], [(0, 0, -1), (1, 1, 2)], [(0, 0, 1), (0, 0, 0)], [(0, np.inf, 1)], [(0, 0, True)]):
                with self.assertRaises(ValueError):
                    risk.finite_law(law)
            with self.assertRaises(ValueError):
                risk.risk_decomposition(joint, {0: 1, 1: 2, 2: np.nan, 3: 0})
            with self.assertRaises(ValueError):
                risk.risk_decomposition([(1, 0, 1)], {True: 0})
            with self.assertRaises(ValueError):
                risk.risk_decomposition([(0, 0, 1)], {0: 1e308})

        def test_bound_arithmetic_and_invalid_premise_parameters(self):
            interval = risk.hoeffding_interval(.25, 738)
            self.assertAlmostEqual(interval["radius"], .049992407649266275, places=15)
            self.assertEqual(risk.hoeffding_interval(0, 1)["lower"], 0)
            self.assertEqual(risk.hoeffding_interval(1, 1)["upper"], 1)
            for average, count, delta in ((-1, 738, .05), (2, 738, .05), (.5, 0, .05), (.5, True, .05), (.5, 2**54, .05), (.5, 738, 0), (.5, 738, 1)):
                with self.assertRaises(ValueError):
                    risk.hoeffding_interval(average, count, delta)

        def test_training_only_candidates_tiny_validation_and_metrics(self):
            candidates = models.fit_candidates(self.train)
            self.assertEqual([m.kind for m in candidates], ["constant", "affine"])
            self.assertEqual(candidates[0].coefficients, (1,))
            np.testing.assert_allclose(candidates[1].coefficients, [0, 1], atol=1e-14, rtol=0)
            values = [models.evaluate(m, self.validation)["mean_clipped_normalized_loss"] for m in candidates]
            self.assertAlmostEqual(values[0], 1/16); self.assertAlmostEqual(values[1], 1/8)
            for forbidden in (self.validation, self.test):
                with self.assertRaises(ValueError):
                    models.fit_candidates(forbidden)
            self.assertEqual(models.raw_fit_diagnostics(candidates[0], self.train)["raw_mse"], float(F(2, 3)))
            with self.assertRaises(ValueError):
                models.fit_candidates(data.dataset("train", [(0, 0), (0, 2)]))

        def test_seal_roundtrip_complete_binding_and_actual_guard_calls(self):
            candidates = models.fit_candidates(self.train)
            seal = workflow.select_and_seal(candidates, self.train, self.validation)
            payload, _, _, selected = workflow.verify_seal(seal)
            self.assertEqual(selected.kind, "constant")
            self.assertEqual(payload["settings"]["refit"], False)
            self.assertEqual(payload["settings"]["randomness"], "none; explicit tiny development records only")
            self.assertEqual(workflow.select_and_seal(candidates, self.train, self.validation), seal)
            calls = []
            gate = workflow.TestGate(lambda: (calls.append(1), self.test)[1])
            with self.assertRaises(ValueError):
                gate.evaluate(None)
            self.assertEqual(calls, [])
            observed = gate.evaluate(seal)
            self.assertEqual(calls, [1])
            self.assertAlmostEqual(observed["metrics"]["mean_clipped_normalized_loss"], float(F(7, 24)))
            with self.assertRaises(ValueError):
                gate.evaluate(seal)
            self.assertEqual(calls, [1])
            with self.assertRaises(ValueError):
                workflow.select_and_seal(candidates, self.train, self.test)

        def test_factory_failure_consumes_access_and_selection_tie_branch(self):
            seal = workflow.select_and_seal(models.fit_candidates(self.train), self.train, self.validation)
            calls = []
            gate = workflow.TestGate(lambda: (calls.append(1), self.validation)[1])
            with self.assertRaises(ValueError):
                gate.evaluate(seal)
            with self.assertRaises(ValueError):
                gate.evaluate(seal)
            self.assertEqual(calls, [1])
            # An explicitly mocked equal-metric control tests exact declaration ties;
            # it is not represented as a measured validation outcome.
            with patch.object(models, "evaluate", return_value={"mean_clipped_normalized_loss": .5}):
                tied = workflow.select_and_seal(models.fit_candidates(self.train), self.train, self.validation)
            self.assertEqual(json.loads(tied.blob)["selected_index"], 0)

        def test_tampered_hash_payload_coefficients_source_and_metrics_rejected(self):
            seal = workflow.select_and_seal(models.fit_candidates(self.train), self.train, self.validation)
            with self.assertRaises(ValueError):
                workflow.verify_seal(workflow.SealedSelection(seal.blob+b" ", seal.sha256))
            for field in ("schema", "selected_index", "sources", "train_fingerprint", "validation_metrics", "candidates"):
                payload = json.loads(seal.blob)
                if field == "schema": payload[field] = 99
                elif field == "selected_index": payload[field] = 1
                elif field == "sources": payload[field][next(iter(payload[field]))] = "0"*64
                elif field == "train_fingerprint": payload[field] = "0"*64
                elif field == "validation_metrics": payload[field][0]["mean_clipped_normalized_loss"] = .9
                elif field == "candidates": payload[field][0]["coefficients"] = [2]
                blob = data.canonical(payload)
                with self.subTest(field=field), self.assertRaises(ValueError):
                    workflow.verify_seal(workflow.SealedSelection(blob, data.digest(blob)))

        def test_preflight_no_random_streams_named_actual_controls(self):
            with patch("random.Random", side_effect=AssertionError("no random streams permitted")):
                record = preflight.run_preflight()
            self.assertFalse(record["principal_streams_generated"])
            self.assertFalse(record["principal_execution_enabled"])
            self.assertTrue(all(record["controls"].values()))
            self.assertTrue(all(record["comparisons"].values()))
            self.assertEqual(record["tiny_development_workflow"]["factory_calls"], 1)
            data.canonical(record)

        def test_external_cwd_CLI_replay_tamper_and_principal_block(self):
            here = Path(__file__).resolve().parent
            with tempfile.TemporaryDirectory() as directory:
                work = Path(directory); evidence = work/"development.json"
                result = subprocess.run([sys.executable, "-B", str(here/"preflight.py"), "--output", str(evidence)], cwd=work, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                checked = subprocess.run([sys.executable, "-B", str(here/"verify.py"), "--check", str(evidence)], cwd=work, capture_output=True, text=True)
                self.assertEqual(checked.returncode, 0, checked.stderr)
                self.assertIn("principal execution remains blocked", checked.stdout)
                original = evidence.read_bytes(); payload = json.loads(original); payload["runtime"]["python"] = "tampered"; evidence.write_bytes(data.canonical(payload))
                altered = evidence.read_bytes()
                refused = subprocess.run([sys.executable, "-B", str(here/"preflight.py"), "--check", str(evidence)], cwd=work, capture_output=True, text=True)
                self.assertNotEqual(refused.returncode, 0); self.assertEqual(evidence.read_bytes(), altered)
                blocked = subprocess.run([sys.executable, "-B", str(here/"experiment.py"), "--principal"], cwd=work, capture_output=True, text=True)
                self.assertEqual(blocked.returncode, 2); self.assertIn("not authorized", blocked.stderr)
                self.assertEqual(sorted(p.name for p in work.iterdir()), ["development.json"])

        def factories(self, calls):
            records = {"train": self.train, "validation": self.validation, "test": self.test}
            def factory(role):
                calls.append(role)
                return records[role]
            return {role: lambda role=role: factory(role) for role in records}

        def test_real_runner_full_record_write_once_replay_and_test_order(self):
            calls = []
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory)/"tiny-development-record.json"
                record = runner.run_development(self.factories(calls), {"train": 3, "validation": 2, "test": 3}, output)
                self.assertEqual(calls, ["train", "validation", "test"])
                self.assertEqual(record["events"], runner.EVENTS)
                self.assertEqual(record["events"].index("all_fit_selection_sealed")+1, record["events"].index("test_factory_completed"))
                self.assertTrue(runner.verify_record(json.loads(output.read_bytes())))
                self.assertEqual(len(record["candidates"]), 2)
                self.assertEqual(record["selected_test"]["selected_kind"], "constant")
                self.assertEqual(record["population_audit"]["raw_risk_fraction"], "8/3")
                self.assertEqual(record["population_audit"]["normalized_clipped_risk_fraction"], "1/6")
                self.assertAlmostEqual(record["selected_test"]["raw_observed_diagnostics_unbounded"]["raw_mse"], 14/3)
                self.assertFalse(record["statistical_scope"]["bound_applies_under_stated_premises"])
                before = output.read_bytes()
                with self.assertRaises(FileExistsError):
                    runner.run_development(self.factories(calls), {"train": 3, "validation": 2, "test": 3}, output)
                self.assertEqual(calls, ["train", "validation", "test"])
                self.assertEqual(output.read_bytes(), before)

        def test_real_runner_affine_failure_preserves_constant_and_no_selection(self):
            calls = []
            bad_train = data.dataset("train", [(0, 0), (0, 2), (0, 0)])
            factories = self.factories(calls)
            factories["train"] = lambda: (calls.append("train"), bad_train)[1]
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory)/"rank-failure.json"
                with self.assertRaises(ValueError):
                    runner.run_development(factories, {"train": 3, "validation": 2, "test": 3}, output)
                record = json.loads(output.read_bytes())
                self.assertEqual(calls, ["train"])
                self.assertEqual(record["failure"]["stage"], "affine_fit")
                self.assertEqual(len(record["candidates"]), 1)
                self.assertEqual(record["candidates"][0]["model"]["kind"], "constant")
                self.assertIsNone(record["seal"]);self.assertIsNone(record["selected_test"])
                self.assertTrue(record["failure_flags"]["fit_failed"])

        def test_real_runner_owned_mutation_and_failed_factory_journals(self):
            original = self.train.fingerprint
            real_affine = models.fit_affine
            def mutating(train):
                model = real_affine(train)
                object.__setattr__(train.rows[0], "y", 2.0)
                return model
            for mode in ("mutation", "test_factory_failure", "nonfinite_serialization"):
                calls = [];factories = self.factories(calls)
                with tempfile.TemporaryDirectory() as directory:
                    output = Path(directory)/"failure.json"
                    if mode == "test_factory_failure":
                        factories["test"] = lambda: (calls.append("test"), self.validation)[1]
                    target, replacement = (models, mutating) if mode == "mutation" else (runner, lambda selected: {"bad": float("nan")})
                    name = "fit_affine" if mode == "mutation" else "population_audit"
                    manager = patch.object(target, name, replacement) if mode != "test_factory_failure" else patch.object(runner, "EVENTS", runner.EVENTS)
                    with manager, self.assertRaises(ValueError):
                        runner.run_development(factories, {"train": 3, "validation": 2, "test": 3}, output)
                    record = json.loads(output.read_bytes())
                    self.assertEqual(record["status"], "failed")
                    self.assertEqual(self.train.fingerprint, original)
                    self.assertEqual(len(record["candidates"]), 1 if mode == "mutation" else 2)
                    if mode == "mutation": self.assertEqual(calls, ["train"])
                    else: self.assertEqual(calls, ["train", "validation", "test"])
                    if mode == "nonfinite_serialization":
                        self.assertIsNotNone(record["selected_test"])
                        self.assertTrue(record["failure_flags"]["serialization_failed"])

        def test_real_runner_complete_custody_tampering_rejected(self):
            with tempfile.TemporaryDirectory() as directory:
                record = runner.run_development(self.factories([]), {"train": 3, "validation": 2, "test": 3}, Path(directory)/"record.json")
                for field in ("candidates", "selected_test", "population_audit", "events", "factory_calls", "statistical_scope", "settings", "approval", "extra", "boolean_loss", "boolean_count", "changed_loss"):
                    changed = json.loads(data.canonical(record))
                    if field == "candidates": changed[field][0]["training_raw"]["raw_sse"] = 99
                    elif field == "selected_test": changed[field]["metrics"]["predictions"][0]["raw"] = 99
                    elif field == "population_audit": changed[field]["raw_risk_fraction"] = "0"
                    elif field == "events": changed[field].reverse()
                    elif field == "factory_calls": changed[field]["test"] = 2
                    elif field == "statistical_scope": changed[field]["not_proved_by_PRNG"] = "iid proved"
                    elif field == "settings": changed[field]["roles"]["test"]["count"] = 4
                    elif field == "approval": changed[field] = {"fake": True}
                    elif field == "boolean_loss": changed["selected_test"]["metrics"]["predictions"][0]["raw"] = True
                    elif field == "boolean_count": changed["factory_calls"]["test"] = True
                    elif field == "changed_loss": changed["settings"]["loss"] = "unrestricted MSE with a bound"
                    else: changed[field] = "added"
                    with self.subTest(field=field), self.assertRaises(ValueError):
                        runner.verify_record(changed)

        def test_actual_generator_only_tiny_nonprincipal_seed_controls(self):
            # Separate generator development control; not any principal constant.
            first = runner.generate_role("train", 2, 88011)
            self.assertEqual(first, runner.generate_role("train", 2, 88011))
            self.assertEqual(len(first.rows), 2)
            for args in (("train", 60, 88011), ("test", 3, 77303), ("train", True, 88011), ("other", 2, 88011), ("train", 2, True)):
                with self.assertRaises(ValueError): runner.generate_role(*args)
            # The principal generator body/seed is deliberately NOT invoked here.

        def test_approval_and_loaded_mismatch_fail_before_random_factory_or_output(self):
            with tempfile.TemporaryDirectory() as directory, patch("random.Random", side_effect=AssertionError("must not generate")):
                output = Path(directory)/"absent.json"
                for receipt in (None, {}, {"schema": 1, "execution_authorized": True}):
                    with self.assertRaises(ValueError): runner.run_principal(receipt, output)
                    self.assertFalse(output.exists())
                synthetic = {"schema": 1, "scope": runner.PRINCIPAL["study_id"], "implementation_accepted": True, "execution_authorized": True,
                             "source_sha256": {}, "plan_sha256": runner.PLAN_SHA256, "settings": runner.PRINCIPAL,
                             "independent_review": {"reviewer": "synthetic invalid control", "path": "absent.md", "sha256": "0"*64}}
                with self.assertRaises(ValueError): runner.run_principal(synthetic, output)
                self.assertFalse(output.exists())
                with patch.dict(runner.LOADED, {"runner.py": "0"*64}):
                    with self.assertRaises(ValueError): runner.run_development(self.factories([]), {"train": 3, "validation": 2, "test": 3}, output)
                self.assertFalse(output.exists())


        def provenance_copy(self, directory):
            root = Path(directory)
            local = root/"research/machine_learning/projects/01_finite_regression"
            local.mkdir(parents=True)
            (root/"WORKSPACE_SCOPE.md").write_text("temporary owned provenance fixture\n")
            for name in inventory.SCIENTIFIC:
                shutil.copyfile(Path(__file__).parent/name, local/name)
            qr = root/"projects/06_numerical_qr/qr.py";qr.parent.mkdir(parents=True)
            shutil.copyfile(models.QR_PATH, qr)
            plan = root/"staging/ml/REMAINING_ML_PLAN.md";plan.parent.mkdir(parents=True)
            shutil.copyfile(runner.PLAN_PATH, plan)
            return local, qr

        def provenance_child(self, local, body):
            prefix = "import sys,json,random,hashlib,types\nfrom pathlib import Path\nsys.path.insert(0,sys.argv[1])\nrandom.Random=lambda *a,**k: (_ for _ in ()).throw(AssertionError('no PRNG allowed'))\n"
            return subprocess.run([sys.executable, "-B", "-c", prefix+body, str(local)], capture_output=True, text=True)

        def test_checked_bytes_ignore_timestamp_QR_and_backend_caches(self):
            for target in ("qr", "risk", "loader"):
                with tempfile.TemporaryDirectory() as directory:
                    local, qr = self.provenance_copy(directory)
                    path = qr if target == "qr" else local/("risk.py" if target == "risk" else "source_loader.py")
                    clean = path.read_bytes()
                    if target == "qr": stale = clean.replace(b'return finite(x, "solution")', b'return finite(-x,"solution")')
                    elif target == "risk": stale = clean.replace(b'/ 16.0', b'/  8.0')
                    else: stale = clean.replace(b'if path.read_bytes() != raw:', b'if path.read_bytes() == raw:')
                    self.assertNotEqual(stale, clean);self.assertEqual(len(stale), len(clean))
                    path.write_bytes(stale);py_compile.compile(str(path), doraise=True)
                    stamp = path.stat();path.write_bytes(clean);os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
                    body = "import models,risk,runner,numpy as np\na=np.array([[1.,0.],[1.,1.],[1.,2.]])\ny=np.array([1.,2.,2.])\nprint(json.dumps({'theta':models.solve_design(a,y).tolist(),'loss':risk.bounded_loss(0.,4.)['normalized_loss'],'executed':runner.__checked_source_loader__.executed_snapshot(),'sources':runner.loaded_snapshot()}))\n"
                    child = self.provenance_child(local, body)
                    self.assertEqual(child.returncode, 0, child.stderr)
                    record = json.loads(child.stdout)
                    np.testing.assert_allclose(record["theta"], [7/6, .5], atol=1e-14, rtol=0)
                    self.assertEqual(record["loss"], 1.0)
                    for key, executed in record["executed"].items(): self.assertEqual(executed, record["sources"][key])

        def test_checked_closure_replaces_preexisting_sysmodules(self):
            with tempfile.TemporaryDirectory() as directory:
                local, _ = self.provenance_copy(directory)
                body = "fake=types.ModuleType('risk');fake.bounded_loss=lambda *a:{'normalized_loss':99};sys.modules['risk']=fake\nimport models,risk,runner,numpy as np\nprint(json.dumps({'fake_reused':risk is fake,'loss':risk.bounded_loss(0.,4.)['normalized_loss'],'closure':len(runner.__checked_source_loader__.executed_snapshot())}))\n"
                child = self.provenance_child(local, body)
                self.assertEqual(child.returncode, 0, child.stderr)
                record = json.loads(child.stdout);self.assertFalse(record["fake_reused"]);self.assertEqual(record["loss"], 1.0)
                self.assertEqual(record["closure"], 12)  # 10 entries + checked loader + QR

        def test_source_change_during_backend_or_loader_exec_rejects(self):
            for target in ("risk.py", "source_loader.py"):
                with tempfile.TemporaryDirectory() as directory:
                    local, _ = self.provenance_copy(directory)
                    path = local/target
                    probe = "\nfrom pathlib import Path as _ProbePath\n_ProbeSelf=_ProbePath(__file__)\n_ProbeBefore=_ProbeSelf.read_bytes()\n_ProbeSelf.write_bytes(_ProbeBefore+b'\\n# deliberate temporary source drift\\n')\n"
                    path.write_text(path.read_text()+probe)
                    body = "try:\n import models\n accepted=True;error=''\nexcept ValueError as failure:\n accepted=False;error=str(failure)\nprint(json.dumps({'accepted':accepted,'error':error}))\n"
                    child = self.provenance_child(local, body)
                    self.assertEqual(child.returncode, 0, child.stderr)
                    record = json.loads(child.stdout);self.assertFalse(record["accepted"]);self.assertIn("source", record["error"])


    if __name__ == "__main__":
        unittest.main(verbosity=2)
