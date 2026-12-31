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
        raise SystemExit(_checked_modules["preflight"].main())
else:
    """Deterministic hand-oracle/control DEVELOPMENT evidence, never principal data."""
    import argparse
    from fractions import Fraction as F
    import json
    import math
    import tempfile
    from pathlib import Path
    import numpy as np
    import data
    import models
    import risk
    import workflow
    import runner


    def rejection(function):
        try:
            function()
        except ValueError:
            return True
        return False


    def tiny_records():
        return (data.dataset("train", [(0, 0), (1, 1), (2, 2)]),
                data.dataset("validation", [(0, 2), (2, 2)]),
                data.dataset("test", [(0, 0), (1, 3), (2, 4)]))


    def source_hashes():
        import inventory
        return inventory.source_hashes()


    def run_preflight():
        a = np.array([[1, 0], [1, 1], [1, 2]], dtype=np.float64)
        y = np.array([1, 2, 2], dtype=np.float64)
        snapshots = [v.copy() for v in (a, y)]
        coefficients = models.solve_design(a, y)
        residual = y - a @ coefficients
        exact_theta, exact_residual = [F(7, 6), F(1, 2)], [F(-1, 6), F(1, 3), F(-1, 6)]
        sse = float(residual @ residual)
        oracle_errors = {"coefficients": float(np.max(np.abs(coefficients - np.array([float(v) for v in exact_theta])))),
                         "residual": float(np.max(np.abs(residual - np.array([float(v) for v in exact_residual])))),
                         "sse": abs(sse - float(F(1, 6)))}
        diagnostic = models.QR.ls_metrics(a, y, coefficients)
        independent = np.linalg.lstsq(a, y, rcond=None)[0]
        expected_constant = sum(F(int(v)) for v in y) / len(y)
        constant_sse = sum((F(int(v)) - expected_constant)**2 for v in y)
        law = risk.six_point_law()
        constant = risk.risk_decomposition(law, {0: 2, 1: 2, 2: 2, 3: 100})
        oracle = risk.risk_decomposition(law, {0: 1, 1: 2, 2: 3, 3: -100})
        train, validation, test = tiny_records()
        candidates = models.fit_candidates(train)
        seal = workflow.select_and_seal(candidates, train, validation)
        calls = []
        gate = workflow.TestGate(lambda: (calls.append("called"), test)[1])
        unsealed = rejection(lambda: gate.evaluate(None)); no_calls = len(calls) == 0
        observed = gate.evaluate(seal)
        second = rejection(lambda: gate.evaluate(seal)); one_call = len(calls) == 1
        failed_calls = []
        failed_gate = workflow.TestGate(lambda: (failed_calls.append("called"), validation)[1])
        failed_first = rejection(lambda: failed_gate.evaluate(seal))
        failed_retry = rejection(lambda: failed_gate.evaluate(seal))
        q, r = models.QR.householder_qr(a)
        wrong_q_absent = np.linalg.solve(r, y[:2])
        no_intercept_slope = float(np.dot(y, a[:, 1]) / np.dot(a[:, 1], a[:, 1]))
        no_intercept_residual = y - no_intercept_slope * a[:, 1]
        no_intercept_sse = float(no_intercept_residual @ no_intercept_residual)
        dependent = np.array([[1, 1], [1, 1], [1, 1]], dtype=np.float64)
        bad_payload = json.loads(seal.blob); bad_payload["selected_index"] = 1
        bad_blob = data.canonical(bad_payload)
        altered_metrics = json.loads(seal.blob); altered_metrics["validation_metrics"][0]["mean_clipped_normalized_loss"] = .9
        metric_blob = data.canonical(altered_metrics)
        wrong_source = json.loads(seal.blob); key = next(iter(wrong_source["sources"])); wrong_source["sources"][key] = "0"*64
        source_blob = data.canonical(wrong_source)
        controls = {
            "exact_local_executed_bytes_match_scientific_inventory": all(source_hashes()[key] == value for key, value in __checked_source_loader__.executed_snapshot().items()),
            "fit_validation_rejected": rejection(lambda: models.fit_candidates(validation)),
            "fit_test_rejected": rejection(lambda: models.fit_candidates(test)),
            "selection_test_rejected": rejection(lambda: workflow.select_and_seal(candidates, train, test)),
            "unsealed_rejected_before_factory": unsealed and no_calls,
            "test_reuse_rejected_one_factory_call": second and one_call,
            "failed_factory_consumes_access_one_call": failed_first and failed_retry and len(failed_calls) == 1,
            "missing_intercept_detected": abs(no_intercept_slope - float(F(6, 5))) <= 1e-14 and abs(no_intercept_sse-float(F(9, 5))) <= 1e-14 and abs(no_intercept_slope - .5) > .1,
            "swapped_coefficients_detected": not np.allclose(a @ coefficients[::-1], a @ coefficients, atol=1e-14, rtol=0),
            "Q_absent_wrong_solve_detected": float(np.max(np.abs(wrong_q_absent - coefficients))) > 1e-14,
            "zero_mass_risk_unchanged": abs(constant["direct"] - risk.risk_decomposition(law, {0: 2, 1: 2, 2: 2, 3: -100})["direct"]) <= 1e-14,
            "negative_mass_rejected": rejection(lambda: risk.finite_law([(0, 0, -1), (1, 1, 2)])),
            "nonunit_mass_rejected": rejection(lambda: risk.finite_law([(0, 0, .9)])),
            "bounded_loss_boundaries": all(0 <= risk.bounded_loss(raw, target)["normalized_loss"] <= 1 for raw in (-2, 0, 2, 4, 6) for target in (0, 2, 4)),
            "unsupported_target_rejected": rejection(lambda: risk.bounded_loss(0, 5)),
            "nonfinite_target_rejected": rejection(lambda: risk.bounded_loss(0, float("nan"))),
            "nonfinite_RAW_rejected_before_clip": rejection(lambda: risk.bounded_loss(float("inf"), 2)),
            "unsupported_population_pair_rejected": rejection(lambda: data.dataset("train", [(0, 1)])),
            "dependent_QR_rejected": rejection(lambda: models.solve_design(dependent, y)),
            "masked_QR_rejected": rejection(lambda: models.solve_design(np.ma.array(a), y)),
            "subclass_QR_rejected": rejection(lambda: models.solve_design(a.view(np.matrix), y)),
            "boolean_rank_policy_rejected": rejection(lambda: models.solve_design(a, y, True)),
            "malformed_rank_policies_rejected": all(rejection(lambda policy=policy: models.solve_design(a, y, policy)) for policy in (-1, 1, float("nan"), "0", [])),
            "finite_input_QR_intermediate_overflow_rejected": rejection(lambda: models.solve_design(np.full((4, 1), 1e308), np.ones(4))),
            "least_squares_scale_ratio_overflow_rejected": rejection(lambda: models.solve_design(np.diag([1e-300, 1e-300]), np.array([1e300, 1e300]))),
            "least_squares_scale_ratio_underflow_rejected": rejection(lambda: models.solve_design(np.diag([1e200, 1e190]), np.array([0.0, 1e-130]))),
            "nonfinite_QR_rejected": rejection(lambda: models.solve_design(np.full_like(a, float("inf")), y)),
            "tampered_sealed_bytes_rejected": rejection(lambda: workflow.verify_seal(workflow.SealedSelection(seal.blob + b" ", seal.sha256))),
            "tampered_chosen_model_rejected": rejection(lambda: workflow.verify_seal(workflow.SealedSelection(bad_blob, data.digest(bad_blob)))),
            "tampered_validation_metric_rejected": rejection(lambda: workflow.verify_seal(workflow.SealedSelection(metric_blob, data.digest(metric_blob)))),
            "tampered_source_binding_rejected": rejection(lambda: workflow.verify_seal(workflow.SealedSelection(source_blob, data.digest(source_blob)))),
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/"tiny-runner-control.json"
            runner_calls = []
            records = {"train": train, "validation": validation, "test": test}
            factories = {role: (lambda role=role: (runner_calls.append(role), records[role])[1]) for role in records}
            complete = runner.run_development(factories, {"train": 3, "validation": 2, "test": 3}, output)
            controls["actual_runner_complete_record_replay"] = runner.verify_record(json.loads(output.read_bytes()))
            before = output.read_bytes()
            try:
                runner.run_development(factories, {"train": 3, "validation": 2, "test": 3}, output)
                exclusive = False
            except FileExistsError:
                exclusive = output.read_bytes() == before and runner_calls == ["train", "validation", "test"]
            controls["actual_runner_exclusive_output_before_factory"] = exclusive
            controls["actual_runner_seals_before_test_factory"] = complete["events"] == runner.EVENTS
            absent = Path(directory)/"must-not-exist.json"
            controls["missing_principal_approval_before_generation_output"] = rejection(lambda: runner.run_principal(None, absent)) and not absent.exists()
            incomplete = Path(directory)/"affine-failure.json"
            bad_train = data.dataset("train", [(0, 0), (0, 2), (0, 0)])
            failed_factories = {**factories, "train": lambda: bad_train}
            failed = rejection(lambda: runner.run_development(failed_factories, {"train": 3, "validation": 2, "test": 3}, incomplete))
            partial = json.loads(incomplete.read_bytes())
            controls["actual_runner_affine_failure_preserves_constant_no_test"] = failed and len(partial["candidates"]) == 1 and partial["seal"] is None and partial["factory_calls"]["test"] == 0
        comparisons = {
            "hand_coefficient_error": oracle_errors["coefficients"] <= 1e-14,
            "hand_residual_error": oracle_errors["residual"] <= 1e-14,
            "hand_SSE_error": oracle_errors["sse"] <= 1e-14,
            "hand_normalized_stationarity": diagnostic["normalized_stationarity"] <= 1e-13,
            "NumPy_independent_coefficients": float(np.max(np.abs(independent-coefficients))) <= 1e-14,
            "caller_arrays_preserved": np.array_equal(a, snapshots[0]) and np.array_equal(y, snapshots[1]),
            "constant_Fraction_oracle": expected_constant == F(5, 3) and constant_sse == F(2, 3),
            "finite_constant_risk": abs(constant["direct"] - float(F(5, 3))) <= 1e-14,
            "finite_oracle_risk": abs(oracle["direct"] - 1.0) <= 1e-14,
            "finite_decomposition": constant["discrepancy"] <= 1e-14 and oracle["discrepancy"] <= 1e-14,
            "zero_mass_convention": constant["rows"][-1]["conditional_defined"] is False and constant["rows"][-1]["mean"] == 0,
            "tiny_validation_selects_constant": observed["selected_kind"] == "constant",
            "tiny_test_mean_reconstructed": abs(observed["metrics"]["mean_clipped_normalized_loss"] - float(F(7, 24))) <= 1e-14,
        }
        record = {"scope": "DEVELOPMENT hand fixtures and tiny controls ONLY; no principal data or performance evidence",
                  "principal_streams_generated": False, "principal_execution_enabled": False,
                  "runtime": workflow.runtime(), "source_sha256": source_hashes(),
                  "executed_source_sha256": __checked_source_loader__.executed_snapshot(),
                  "teaching_browser_sha256": __import__("inventory").teaching_hashes(),
                  "hand_oracle": {"coefficients_fraction": [str(v) for v in exact_theta], "coefficients": coefficients.tolist(),
                                  "residual": residual.tolist(), "sse": sse, "mse": sse/3, "errors": oracle_errors,
                                  "diagnostic": diagnostic, "independent_numpy": independent.tolist(),
                                  "constant_mean_fraction": str(expected_constant), "constant_sse_fraction": str(constant_sse)},
                  "wrong_no_intercept_route": {"slope": no_intercept_slope, "sse": no_intercept_sse, "expected_slope_fraction": "6/5", "expected_sse_fraction": "9/5"},
                  "finite_population_HAND_audit": {"constant": constant, "oracle": oracle},
                  "tiny_development_workflow": {"sealed_sha256": seal.sha256, "result": observed, "factory_calls": len(calls)},
                  "comparisons": comparisons, "controls": controls,
                  "all_development_gates_pass": all(comparisons.values()) and all(controls.values())}
        data.canonical(record)  # strict finite JSON contract
        if not record["all_development_gates_pass"]:
            raise ValueError("a declared development gate/control failed")
        return record


    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        group = parser.add_mutually_exclusive_group()
        group.add_argument("--check", type=Path, help="recompute and compare a development preflight record without modifying it")
        group.add_argument("--output", type=Path, help="explicitly write development evidence; never principal results")
        args = parser.parse_args()
        if args.output and args.output.name in ("results.json", "REPORT.md"):
            parser.error("principal evidence names are prohibited before clearance")
        record = run_preflight()
        if args.check:
            saved = json.loads(args.check.read_text())
            if saved != record:
                raise ValueError("saved development evidence differs in source/runtime/results; not overwritten")
            print("PASS: DEVELOPMENT preflight record matches; principal execution remains blocked")
        else:
            rendered = json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n"
            if args.output:
                args.output.write_text(rendered)
            else:
                print(rendered, end="")
        return 0


    if __name__ == "__main__":
        raise SystemExit(main())
