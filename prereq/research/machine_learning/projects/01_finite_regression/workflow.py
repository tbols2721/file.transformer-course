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
    """Fully bound development selection and counted one-use test workflow."""
    from dataclasses import dataclass
    import json
    import platform
    import sys
    from pathlib import Path
    import numpy as np
    import data
    import models
    from data import canonical, digest, require_role, disjoint
    from risk import hoeffding_interval


    def source_binding():
        import inventory
        return inventory.source_hashes()


    def runtime():
        return {"python": platform.python_version(), "numpy": np.__version__, "system": platform.system(), "machine": platform.machine()}


    @dataclass(frozen=True)
    class SealedSelection:
        blob: bytes
        sha256: str


    def select_and_seal(candidates, train, validation):
        train, validation = require_role(train, "train"), require_role(validation, "validation")
        disjoint(train, validation)
        if train.purpose != validation.purpose:
            raise ValueError("fit/selection dataset purposes differ")
        if type(candidates) not in (tuple, list) or len(candidates) != 2 or any(type(c) is not models.FittedModel for c in candidates):
            raise ValueError("selection requires both completed validated candidates")
        # Recompute training-only candidates to reject stale, swapped or edited fit state.
        expected = models.fit_candidates(train)
        if [c.record() for c in candidates] != [c.record() for c in expected]:
            raise ValueError("candidates do not match the declared training-only fit and source policy")
        metrics = [models.evaluate(c, validation) for c in candidates]
        selected_index = min(range(2), key=lambda i: (metrics[i]["mean_clipped_normalized_loss"], i))
        payload = {"schema": 1, "scope": train.purpose, "train": train.record(), "validation": validation.record(),
                   "train_fingerprint": train.fingerprint, "validation_fingerprint": validation.fingerprint,
                   "candidates": [c.record() for c in candidates], "validation_metrics": metrics, "selected_index": selected_index,
                   "settings": {"candidate_order": ["constant", "affine"], "tie": "exact minimum then declaration order",
                                "features": ["intercept", "raw_x"], "preprocessing": "identity; no fitted transform",
                                "clip": [0.0, 4.0], "loss": "clipped squared error /16", "refit": False,
                                "randomness": "none; explicit tiny development records only" if train.purpose == "development_control" else "declared distinct role seeds; ideal law and PRNG limitations recorded in study plan"},
                   "sources": source_binding(), "executed_sources": __checked_source_loader__.executed_snapshot(), "runtime": runtime()}
        blob = canonical(payload)
        return SealedSelection(blob, digest(blob))


    def verify_seal(seal):
        if type(seal) is not SealedSelection or type(seal.blob) is not bytes or type(seal.sha256) is not str:
            raise ValueError("a valid sealed selection is required before test access")
        if digest(seal.blob) != seal.sha256:
            raise ValueError("sealed bytes/hash mismatch")
        try:
            payload = json.loads(seal.blob)
            if canonical(payload) != seal.blob or payload["sources"] != source_binding() or payload["runtime"] != runtime():
                raise ValueError("sealed canonical/source/runtime binding mismatch")
            train, validation = data.from_record(payload["train"]), data.from_record(payload["validation"])
            candidates = tuple(models.from_record(c) for c in payload["candidates"])
            recomputed = select_and_seal(candidates, train, validation)
            if recomputed.blob != seal.blob:
                raise ValueError("sealed fit/selection/metrics/schema differs from complete recomputation")
        except (KeyError, TypeError, json.JSONDecodeError, OverflowError) as error:
            raise ValueError("malformed sealed selection") from error
        return payload, train, validation, candidates[payload["selected_index"]]


    class TestGate:
        """A failed factory consumes access too; no retry can expose a second test."""
        def __init__(self, factory):
            if not callable(factory):
                raise ValueError("test factory must be callable")
            self._factory, self._used = factory, False

        def evaluate(self, seal):
            if self._used:
                raise ValueError("test gate has already been consumed")
            payload, train, validation, selected = verify_seal(seal)
            self._used = True
            test = require_role(self._factory(), "test")
            if test.purpose != train.purpose:
                raise ValueError("test purpose differs from sealed fit/selection purpose")
            disjoint(train, validation, test)
            metric = models.evaluate(selected, test)
            return {"scope": "development_control_test; not principal or iid performance evidence" if test.purpose == "development_control" else "principal selected-model test; conditional statistical premises are separately recorded",
                    "sealed_sha256": seal.sha256, "selected_kind": selected.kind, "metrics": metric,
                    "raw_observed_diagnostics_unbounded": models.raw_fit_diagnostics(selected, test),
                    "illustrative_interval_arithmetic_only": hoeffding_interval(metric["mean_clipped_normalized_loss"], len(test.rows)),
                    "train_rows": len(train.rows), "validation_rows": len(validation.rows)}
