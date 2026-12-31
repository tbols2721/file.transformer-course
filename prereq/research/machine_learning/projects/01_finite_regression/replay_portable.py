"""Inspect the retained package, or explicitly replay stored data with --replay.

The unchanged native verifier requires historical root-relative plan/review
paths. This additive wrapper supplies identical local evidence in a disposable
root-shaped tree. It never rewrites source, records or approvals, and never
regenerates a sampled role. This is a reviewed workflow, not a security sandbox.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from types import ModuleType

SCIENCE = {
    "PROTOCOL.md": "45d2804d57d1fd4374805b9686bceb5bd891a5c9f608a5ba8e59f8e642306e3f",
    "accepted_qr/qr.py": "16420c045026df107607f8b10985b84e2d2cc132e0ca6e7ee82e741a368bfd1f",
    "data.py": "c2aec9ae72b8610eb1d3dfd512970213df7636111674182fcfc39a65815fd5d8",
    "experiment.py": "556128455caf2dbd8c2e23bb9edefeabac08fdfa41513838de9ffbcf844f88e0",
    "inventory.py": "75629c92084d4536dc49b08baad0c69d9c1991a5148dfa0d0e10c099d618f1de",
    "models.py": "470e97524c313b5d17f0e9fdc5303c536bcc7e6e92ab15f72327978dc2f1f868",
    "preflight.py": "151119e5db62427b1a82646235832456a2bbc543e57347654bf6ba9c8ed8c1a3",
    "risk.py": "49c2aa4dad59b27940119d06fe6d9f64137532a07987b38d374cdae2bec28876",
    "runner.py": "9115ee5fdf0d060885549f3becadacf6f7a2c5d2e57a8b88fa3efa0de0af746a",
    "source_loader.py": "e936309dcb37c7610a281323394dce2b16f13911fc694a2793e22deb8cbd6a19",
    "test_project.py": "8d3311faa440aac1ad7f0def5bbc9a542cdca10169bbfd7e398b694920ab1cd0",
    "verify.py": "b6b732ceb2b9907d0352257829a9822ca07ae61259a24b810adb23bff9736b9b",
    "workflow.py": "67f454c6d5a70c323e081e2edfdbf4678fc7eb9ddd4cfea12c9970b3387b7c15",
}
EVIDENCE = {
    "results.json": "09d3da46bb3691c3d4ac7c52cb619d8ae440e886e03dd7ad571da0a65884c376",
    "SCIENTIFIC_SOURCE_INVENTORY.json": "6b103ab94c16acbe1e659057998c9c14b1cf24206b1829355927e892afa0405e",
    "provenance/REMAINING_ML_PLAN.md.txt": "1dc765ffcf68a9bb7a968e5138ee5b116effeaec7d57af6c9e0fe549ffcf805d",
    "provenance/SCIENTIFIC_IMPLEMENTATION_CLEARANCE.md.txt": "8782e69794793bdda9adcedf08a7d7e2c14d4c51952c6a1d629061953826210c",
    "provenance/ROOT_EXECUTION_RELEASE_RECORD.json": "63a826010906fd5473c50b8c0a0147f3fbad4d5a975ef2a5edd52f2dde594b4f",
    "provenance/PRINCIPAL_EXECUTION_APPROVAL.json": "4b4041ab72a8407522c09a4887feede278440235b48507d01f1f1f629e5c2bab",
    "provenance/FIRST_PRINCIPAL_EXECUTION.json": "d3f18ef073c8f49687f5a32aaa1615701182a4136d28efa6d21af73dce4c2ebd",
    "provenance/RESULTS_ACCEPTANCE.md.txt": "1fdc7f26d32a65c37a90772bfe8747cc9c2c454d55f65b46d87b284090ffa5af",
    "provenance/results-evidence.json": "ca98188bfee34c2e1f5e5e0c28f35195559af73b5935d4a935e6105c3f3d68b7",
}
EXPECTED = {**SCIENCE, **EVIDENCE}


def inspect_package(base=None):
    """Capture and hash-pin package-local bytes; inspection executes no backend."""
    base = Path(__file__).resolve().parent if base is None else Path(base).resolve()
    captured = {}
    for name, expected in EXPECTED.items():
        raw = (base / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("retained package hash mismatch: " + name)
        captured[name] = raw
    record = json.loads(captured["results.json"])
    inventory = json.loads(captured["SCIENTIFIC_SOURCE_INVENTORY.json"])
    if record["source_sha256"] != SCIENCE or inventory["source_sha256"] != SCIENCE:
        raise ValueError("scientific source namespace differs")
    if record["approval"] != json.loads(captured["provenance/PRINCIPAL_EXECUTION_APPROVAL.json"]):
        raise ValueError("copied original approval differs from retained approval")
    return base, captured, record


@contextmanager
def checked_backend(captured):
    """Run unchanged compiled sources using ONLY captured local evidence copies."""
    counters = {"forbidden_generation_calls": 0}

    def forbidden(*args, **kwargs):
        counters["forbidden_generation_calls"] += 1
        raise RuntimeError("learner replay forbids PRNG/role generation and study execution")

    previous_random = random.Random
    names = ("data", "risk", "models", "inventory", "workflow", "runner", "preflight",
             "experiment", "verify", "test_project", "accepted_finite_regression_qr",
             "_finite_regression_portable_checked_loader")
    previous_modules = {name: sys.modules.get(name) for name in names}
    try:
        random.Random = forbidden
        with TemporaryDirectory(prefix="ml01-stored-replay-") as temporary:
            root = Path(temporary)
            # A synthetic discovery marker, not a copy/claim of workspace authority.
            (root / "WORKSPACE_SCOPE.md").write_text("Disposable stored-data replay root marker.\n")
            project = root / "research/machine_learning/projects/01_finite_regression"
            project.mkdir(parents=True)
            for name in SCIENCE:
                destination = root / "projects/06_numerical_qr/qr.py" if name == "accepted_qr/qr.py" else project / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(captured[name])
            paths = {
                "staging/ml/REMAINING_ML_PLAN.md": "provenance/REMAINING_ML_PLAN.md.txt",
                "staging/ml/first_module/reviews/SCIENTIFIC_IMPLEMENTATION_CLEARANCE.md": "provenance/SCIENTIFIC_IMPLEMENTATION_CLEARANCE.md.txt",
            }
            for historical, local in paths.items():
                destination = root / historical
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(captured[local])
            loader_path = project / "source_loader.py"
            raw = captured["source_loader.py"]
            loader = ModuleType("_finite_regression_portable_checked_loader")
            loader.__file__ = str(loader_path)
            loader.__checked_source_bytes__ = raw
            loader.__checked_source_sha256__ = SCIENCE["source_loader.py"]
            sys.modules[loader.__name__] = loader
            exec(compile(raw, str(loader_path), "exec", dont_inherit=True), loader.__dict__)
            if loader_path.read_bytes() != raw:
                raise ValueError("temporary checked loader drift")
            modules = loader.bootstrap(project / "experiment.py")
            # These runtime guards do not alter any frozen file. The verifier's
            # deterministic stored-data refits and calculations remain unchanged.
            for name in ("generate_role", "run_principal", "run_development", "_run"):
                setattr(modules["runner"], name, forbidden)
            yield modules, counters
            loader.checked_current()
            if counters["forbidden_generation_calls"]:
                raise ValueError("a forbidden generation entry was attempted")
    finally:
        random.Random = previous_random
        for name, old in previous_modules.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="explicit full stored-data replay; never regenerate sampled roles")
    args = parser.parse_args(argv)
    base, captured, record = inspect_package()
    if args.replay:
        with checked_backend(captured) as (modules, counters):
            modules["runner"].verify_record(record)
            print("PASS: full unchanged verifier replay from stored data; no streams generated")
            print("Runtime:", json.dumps(modules["workflow"].runtime(), sort_keys=True))
            print("Forbidden generation calls:", counters["forbidden_generation_calls"])
    else:
        print("PASS: retained package hashes inspected; no backend calculation or stream generation")
        print("Recorded runtime:", json.dumps(record["runtime"], sort_keys=True))
    _, after, _ = inspect_package(base)
    if after != captured:
        raise ValueError("package bytes changed during learner inspection/replay")
    print("Selected:", record["selected_test"]["selected_kind"], "validation minimum; no refit")
    print("Retained results SHA256:", EVIDENCE["results.json"])
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, json.JSONDecodeError) as error:
        print("BLOCKED: " + str(error), file=sys.stderr)
        raise SystemExit(2)
