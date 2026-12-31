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
else:
    """Actual generator/runner/record custody; principal execution remains gated."""
    from fractions import Fraction
    import json
    import math
    from pathlib import Path
    import random
    import data
    import inventory
    import models
    import risk
    import workflow

    PLAN_PATH = models.ROOT / "staging/ml/REMAINING_ML_PLAN.md"
    PLAN_SHA256 = "1dc765ffcf68a9bb7a968e5138ee5b116effeaec7d57af6c9e0fe549ffcf805d"
    PRINCIPAL = {"study_id": "ml01-finite-regression-v1", "purpose": "principal_study",
                 "roles": {"train": {"count": 60, "seed": 77101}, "validation": {"count": 60, "seed": 77202}, "test": {"count": 738, "seed": 77303}},
                 "delta": .05, "loss": "clip finite raw prediction to [0,4], squared error /16",
                 "law": "X uniform {0,1,2}; independent E uniform {-1,+1}; Y=1+X+E",
                 "selection": "validation minimum; exact ties constant then affine; no refit"}
    # Values here are hashes of bytes passed to compile/exec, never hashes merely
    # observed on disk after a cached/imported function was created.
    LOADED = __checked_source_loader__.EXECUTED


    def loaded_snapshot():
        current = inventory.source_hashes()
        __checked_source_loader__.executed_snapshot()
        if any(current.get(p) != h for p, h in LOADED.items()):
            raise ValueError("actual loaded source snapshot differs from disk; restart and re-review")
        return current


    def validate_approval(receipt):
        """Exact public schema/hash workflow verification, not authentication."""
        required = {"schema", "scope", "implementation_accepted", "execution_authorized", "source_sha256", "plan_sha256", "settings", "independent_review"}
        if type(receipt) is not dict or set(receipt) != required or type(receipt["schema"]) is not int or receipt["schema"] != 1:
            raise ValueError("missing or malformed independent principal approval receipt")
        if receipt["scope"] != PRINCIPAL["study_id"] or receipt["implementation_accepted"] is not True or receipt["execution_authorized"] is not True:
            raise ValueError("independent implementation acceptance and separate execution authorization required")
        if data.canonical(receipt["settings"]) != data.canonical(PRINCIPAL) or receipt["plan_sha256"] != PLAN_SHA256 or data.digest(PLAN_PATH.read_bytes()) != PLAN_SHA256:
            raise ValueError("principal plan/settings differ from approved declaration")
        if receipt["source_sha256"] != loaded_snapshot():
            raise ValueError("approval differs from complete actual loaded/current source inventory")
        review = receipt["independent_review"]
        if type(review) is not dict or set(review) != {"reviewer", "path", "sha256"} or type(review["reviewer"]) is not str or not review["reviewer"].strip():
            raise ValueError("independent review identity/path/hash required")
        if type(review["path"]) is not str or type(review["sha256"]) is not str:
            raise ValueError("invalid independent review artifact identity")
        path = (models.ROOT / review["path"]).resolve()
        if not path.is_relative_to(models.ROOT) or not path.is_file() or data.digest(path.read_bytes()) != review["sha256"]:
            raise ValueError("independent review artifact path/hash mismatch")
        return data.digest(data.canonical(receipt))


    def generate_role(role, count, seed, purpose="development_control", *, approval=None):
        """Seeded mechanism. Development never uses principal counts/seeds."""
        if role not in ("train", "validation", "test") or type(count) is not int or type(seed) is not int:
            raise ValueError("declared role/integer count/integer seed required")
        if purpose == "principal_study":
            validate_approval(approval)
            if {"count": count, "seed": seed} != PRINCIPAL["roles"][role]:
                raise ValueError("principal role count/seed differs from approved plan")
        elif purpose != "development_control" or not 1 <= count <= 8 or seed in (77101, 77202, 77303):
            raise ValueError("development generation permits only tiny counts and nonprincipal seeds")
        rng = random.Random(seed)
        rows = []
        for i in range(count):
            x, e = rng.randrange(3), (-1 if rng.randrange(2) == 0 else 1)
            rows.append(data.Row(f"{role}:{purpose}:seed-{seed}:row-{i}", x, 1+x+e))
        return data.Dataset(role, rows, purpose)


    def population_audit(selected):
        """Post-test audit of recorded floating predictions under the finite law."""
        rows, exact_raw, exact_normalized = [], Fraction(0), Fraction(0)
        for x in (0, 1, 2):
            raw = models.predict_raw(selected, x)
            fraction = Fraction.from_float(raw)
            clipped = min(Fraction(4), max(Fraction(0), fraction))
            for e in (-1, 1):
                y = 1+x+e
                exact_raw += (fraction-y)**2 / 6
                exact_normalized += (clipped-y)**2 / 96
                rows.append({"x": x, "y": y, "mass_fraction": "1/6", **risk.bounded_loss(raw, y)})
        return {"timing": "after selected-model test; never fit/selection input",
                "estimand": "exact rational finite-law risks of recorded float-evaluated predictions; not exact real coefficient evaluation",
                "raw_risk_fraction": str(exact_raw), "normalized_clipped_risk_fraction": str(exact_normalized),
                "raw_risk_float": data.number(float(exact_raw), "population raw risk"),
                "normalized_clipped_risk_float": data.number(float(exact_normalized), "population clipped risk"),
                "floating_loss_enumeration_mean": math.fsum(r["normalized_loss"] for r in rows)/6, "rows": rows}


    def owned(value, role, purpose, count):
        value = data.require_role(value, role)
        if value.purpose != purpose or len(value.rows) != count:
            raise ValueError("factory role purpose/count mismatch")
        copy = data.from_record(json.loads(data.canonical(value.record())))
        return copy, copy.fingerprint


    def unchanged(dataset, fingerprint):
        if dataset.fingerprint != fingerprint:
            raise ValueError("owned dataset unexpectedly mutated")


    def statistical_scope(settings, metric):
        return {"bound_applies_under_stated_premises": settings["purpose"] == "principal_study",
                "conditions": "condition on ALL fit/selection/randomness; fixed declared clipped [0,1] loss; fresh independent iid test from unchanged ideal law",
                "not_proved_by_PRNG": "seeded records are deterministic; distinct seeds and identities do not prove iid independence",
                "not_covered": "unrestricted MSE, refitting, reused tests, multiple-model comparisons, finite-class training PAC",
                "hoeffding_arithmetic": risk.hoeffding_interval(metric["mean_clipped_normalized_loss"], metric["count"], settings["delta"])}


    EVENTS = ["train_factory_completed", "constant_fit_completed", "affine_fit_completed", "validation_factory_completed", "all_fit_selection_sealed", "test_factory_completed", "selected_test_completed", "record_complete"]


    def _run(settings, factories, output, approval=None):
        """Common real runner; only guarded entry points construct settings."""
        approval_hash = validate_approval(approval) if settings["purpose"] == "principal_study" else None
        loaded = loaded_snapshot()
        # Reserve exclusively before factories. Preserve owned partial journal on
        # every failure; never replace an existing output or retune/reseed.
        handle = Path(output).open("xb")
        record = {"schema": 1, "status": "running", "scope": settings["purpose"], "settings": settings,
                  "source_sha256": loaded, "executed_source_sha256": __checked_source_loader__.executed_snapshot(), "runtime": workflow.runtime(), "approval": approval, "approval_sha256": approval_hash,
                  "events": [], "datasets": {}, "candidates": [], "seal": None, "selected_test": None,
                  "population_audit": None, "statistical_scope": None,
                  "factory_calls": {"train": 0, "validation": 0, "test": 0}, "failure": None,
                  "failure_flags": {"fit_failed": False, "test_failed": False, "serialization_failed": False}}
        stage = "reservation"
        last_committed = None

        def checkpoint():
            nonlocal last_committed
            blob = data.canonical(record)+b"\n"
            handle.seek(0);handle.write(blob);handle.truncate();handle.flush()
            last_committed = blob

        def obtain(role):
            if loaded_snapshot() != loaded:
                raise ValueError("source inventory changed immediately before role factory")
            record["factory_calls"][role] += 1;checkpoint()
            value, fingerprint = owned(factories[role](), role, settings["purpose"], settings["roles"][role]["count"])
            record["datasets"][role] = value.record();record["events"].append(f"{role}_factory_completed");checkpoint()
            return value, fingerprint

        def current_phase():
            if loaded_snapshot() != loaded:
                raise ValueError("actual loaded/current scientific source changed before execution phase")

        def candidate_record(model, dataset, fingerprint):
            # Separate owned snapshots for each diagnostic/reference computation;
            # a mutation in one cannot contaminate the next method's input.
            raw_copy, raw_hash = owned(dataset, dataset.role, settings["purpose"], len(dataset.rows))
            bounded_copy, bounded_hash = owned(dataset, dataset.role, settings["purpose"], len(dataset.rows))
            current_phase();raw = models.raw_fit_diagnostics(model, raw_copy);unchanged(raw_copy, raw_hash)
            current_phase();bounded = models.evaluate(model, bounded_copy);unchanged(bounded_copy, bounded_hash)
            unchanged(dataset, fingerprint)
            return {"model": model.record(), "training_raw": raw, "training_bounded": bounded}

        try:
            checkpoint()
            stage = "training_generation";train, train_hash = obtain("train")
            stage = "constant_fit";current_phase();fit_copy, fit_hash = owned(train, "train", settings["purpose"], len(train.rows))
            constant = models.fit_constant(fit_copy);unchanged(fit_copy, fit_hash);unchanged(train, train_hash)
            record["candidates"].append(candidate_record(constant, train, train_hash))
            record["events"].append("constant_fit_completed");checkpoint()
            stage = "affine_fit";current_phase();fit_copy, fit_hash = owned(train, "train", settings["purpose"], len(train.rows))
            affine = models.fit_affine(fit_copy);unchanged(fit_copy, fit_hash);unchanged(train, train_hash)
            record["candidates"].append(candidate_record(affine, train, train_hash))
            record["events"].append("affine_fit_completed");checkpoint()
            stage = "validation_generation";validation, validation_hash = obtain("validation")
            stage = "selection";current_phase();seal = workflow.select_and_seal((constant, affine), train, validation)
            unchanged(train, train_hash);unchanged(validation, validation_hash)
            record["seal"] = {"sha256": seal.sha256, "payload": json.loads(seal.blob)}
            record["events"].append("all_fit_selection_sealed");checkpoint()
            def test_factory():
                value, fingerprint = obtain("test");data.disjoint(train, validation, value)
                test_factory.value, test_factory.fingerprint = value, fingerprint
                return value
            stage = "selected_test";current_phase();record["selected_test"] = workflow.TestGate(test_factory).evaluate(seal)
            unchanged(test_factory.value, test_factory.fingerprint)
            unchanged(train, train_hash);unchanged(validation, validation_hash)
            record["events"].append("selected_test_completed");checkpoint()
            stage = "posttest_population_audit";current_phase();record["population_audit"] = population_audit(workflow.verify_seal(seal)[3])
            record["statistical_scope"] = statistical_scope(settings, record["selected_test"]["metrics"])
            stage = "serialization";record["status"] = "complete";record["events"].append("record_complete");checkpoint()
            return record
        except Exception as error:
            record["status"] = "failed"
            record["failure"] = {"stage": stage, "type": type(error).__name__, "message": str(error), "policy": "stop; preserve completed state; no fallback, reseed or retry"}
            record["failure_flags"]["fit_failed"] = stage in ("constant_fit", "affine_fit")
            record["failure_flags"]["test_failed"] = stage == "selected_test"
            record["failure_flags"]["serialization_failed"] = stage == "serialization"
            try:
                checkpoint()
            except (ValueError, TypeError, OverflowError):
                # Invalid later state cannot destroy the last finite committed
                # journal. Retain its completed candidates and append failure.
                if last_committed is None:
                    raise
                fallback = json.loads(last_committed)
                fallback["status"] = "failed"
                fallback["failure"] = record["failure"]
                fallback["failure_flags"] = record["failure_flags"]
                fallback["failure_flags"]["serialization_failed"] = True
                handle.seek(0);handle.write(data.canonical(fallback)+b"\n");handle.truncate();handle.flush()
            raise
        finally:
            handle.close()


    def development_settings(counts):
        if type(counts) is not dict or set(counts) != {"train", "validation", "test"} or any(type(n) is not int or not 1 <= n <= 8 for n in counts.values()):
            raise ValueError("development accepts only tiny 1..8 counts")
        return {"study_id": "tiny-injected-development-control", "purpose": "development_control",
                    "roles": {role: {"count": count, "seed": None} for role, count in counts.items()},
                    "delta": .05, "loss": PRINCIPAL["loss"], "law": "fixed explicit supported controls, not iid samples", "selection": PRINCIPAL["selection"]}


    def run_development(factories, counts, output):
        if type(factories) is not dict or set(factories) != {"train", "validation", "test"} or not all(callable(f) for f in factories.values()):
            raise ValueError("three explicit tiny role factories required")
        return _run(development_settings(counts), factories, output)


    def run_principal(receipt, output):
        validate_approval(receipt)  # before output reservation/factories
        receipt = json.loads(data.canonical(receipt))  # owned approval state
        factories = {role: (lambda role=role: generate_role(role, **PRINCIPAL["roles"][role], purpose="principal_study", approval=receipt)) for role in PRINCIPAL["roles"]}
        return _run(json.loads(data.canonical(PRINCIPAL)), factories, output, receipt)


    def verify_record(record):
        """Full stored-data replay; never regenerates a role stream."""
        fields = {"schema", "status", "scope", "settings", "source_sha256", "executed_source_sha256", "runtime", "approval", "approval_sha256", "events", "datasets", "candidates", "seal", "selected_test", "population_audit", "statistical_scope", "factory_calls", "failure", "failure_flags"}
        if type(record) is not dict or set(record) != fields or type(record["schema"]) is not int or record["schema"] != 1 or record["status"] != "complete" or record["source_sha256"] != loaded_snapshot() or record["runtime"] != workflow.runtime():
            raise ValueError("complete exact-schema record/current source/runtime required")
        settings = record["settings"]
        if record["executed_source_sha256"] != __checked_source_loader__.executed_snapshot():
            raise ValueError("record bytes actually compiled/executed differ from current checked closure")
        if type(settings) is not dict or set(settings) != {"study_id", "purpose", "roles", "delta", "loss", "law", "selection"} or type(settings["roles"]) is not dict or set(settings["roles"]) != {"train", "validation", "test"}:
            raise ValueError("invalid full settings schema")
        if record["scope"] != settings["purpose"] or settings["purpose"] not in ("development_control", "principal_study"):
            raise ValueError("record scope/settings mismatch")
        if settings["purpose"] == "principal_study" and data.canonical(settings) != data.canonical(PRINCIPAL):
            raise ValueError("principal record settings differ")
        if settings["purpose"] == "principal_study":
            if validate_approval(record["approval"]) != record["approval_sha256"]:
                raise ValueError("record approval custody differs")
        elif record["approval"] is not None or record["approval_sha256"] is not None:
            raise ValueError("development record cannot claim principal approval")
        if settings["purpose"] == "development_control":
            try:
                expected_settings = development_settings({role: values["count"] for role, values in settings["roles"].items()})
            except (KeyError, TypeError) as error:
                raise ValueError("malformed development role settings") from error
            if data.canonical(settings) != data.canonical(expected_settings):
                raise ValueError("development settings differ from declared fixed controls")
        if type(record["datasets"]) is not dict or set(record["datasets"]) != {"train", "validation", "test"} or type(record["seal"]) is not dict or set(record["seal"]) != {"payload", "sha256"}:
            raise ValueError("invalid dataset/seal custody schema")
        payload = record["seal"]["payload"]
        seal = workflow.SealedSelection(data.canonical(payload), record["seal"]["sha256"])
        _, train, validation, selected = workflow.verify_seal(seal)
        test = data.from_record(record["datasets"]["test"])
        if train.record() != record["datasets"]["train"] or validation.record() != record["datasets"]["validation"]:
            raise ValueError("record and sealed role data differ")
        for value in (train, validation, test):
            owned(value, value.role, settings["purpose"], settings["roles"][value.role]["count"])
        data.disjoint(train, validation, test)
        candidates = models.fit_candidates(train)
        expected_candidates = [{"model": c.record(), "training_raw": models.raw_fit_diagnostics(c, train), "training_bounded": models.evaluate(c, train)} for c in candidates]
        expected_test = workflow.TestGate(lambda: test).evaluate(seal)
        if data.canonical(record["candidates"]) != data.canonical(expected_candidates) or data.canonical(record["selected_test"]) != data.canonical(expected_test) or data.canonical(record["population_audit"]) != data.canonical(population_audit(selected)):
            raise ValueError("full model/data/prediction/metric/population custody differs")
        if record["failure"] is not None or data.canonical(record["failure_flags"]) != data.canonical({"fit_failed": False, "test_failed": False, "serialization_failed": False}) or data.canonical(record["factory_calls"]) != data.canonical({"train": 1, "validation": 1, "test": 1}) or record["events"] != EVENTS:
            raise ValueError("successful record has invalid failure/factory/event envelope")
        if data.canonical(record["statistical_scope"]) != data.canonical(statistical_scope(settings, expected_test["metrics"])):
            raise ValueError("statistical scope/bound arithmetic differs")
        return True
