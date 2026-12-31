"""Read-only relocation candidate, separate review required; default inspects only.

Keep the five scientific files and journal byte-identical. Only the receipt's
historical path metadata is preserved for comparison; no file is rewritten and
no symlink or original staging directory is required. --replay calls the
unchanged approved collector and compares the complete observation.
"""
import argparse
import hashlib
from pathlib import Path
from types import ModuleType

EXPECTED = {
    "svd.py": "7a0c730ceafd2d8c1f046f1bc10fd0e17450cd96b26a88ec94e66541959d4fb3",
    "test_svd_development.py": "a1aa45b232f57e71448a8983fd83c7fb005113a06912aff2ad3da1ac3f27680c",
    "fixtures.py": "f639301eb268ad421c942002b35493ff6b0834deb4be2dd37388edd44ffeda27",
    "PROTOCOL.md": "1858116e563264bc4273f3f7fe6cc3cda8be8642078b019d00253100c97baaa8",
    "experiment.py": "8fe45d29e3900c0b1d8ad5b0801de7e30d7b1684672015876560a05fe91fcd20",
    "results.json": "8a0031991c6e4b8e46e29f0c66dfc1f01cd25a7ef1fb4366e64711095178acdf",
}
APPROVAL = "dee1ef8ce64ed6a578ccd0ca3dbc4bdfb762dbaa7d93be9209f0289f3d70a026"
ACCEPTANCE = "72a668ae8351498c92284f3104c0a8be218906e87951900cc8b704dd0c3a78a3"


def inspect_package(base):
    for name, expected in EXPECTED.items():
        if hashlib.sha256((base / name).read_bytes()).hexdigest() != expected:
            raise ValueError("accepted package bytes differ: " + name)
    receipt_path = base / "evidence/project07-prestudy-approval.json"
    accepted_path = base / "evidence/project07-results-acceptance.json"
    if hashlib.sha256(receipt_path.read_bytes()).hexdigest() != APPROVAL:
        raise ValueError("copied original approval bytes differ")
    if hashlib.sha256(accepted_path.read_bytes()).hexdigest() != ACCEPTANCE:
        raise ValueError("copied original results acceptance bytes differ")
    runner_path = base / "experiment.py"
    source = runner_path.read_bytes()
    # Recheck immediately before compiling the unchanged approved runner bytes.
    if hashlib.sha256(source).hexdigest() != EXPECTED["experiment.py"]:
        raise ValueError("runner changed during inspection")
    runner = ModuleType("project07_portable_unchanged_runner")
    runner.__file__ = str(runner_path)
    exec(compile(source, str(runner_path), "exec"), runner.__dict__)
    receipt = runner.approval(receipt_path)
    record = runner.read_record(base / "results.json")
    runner.preflight(receipt)  # Source/plan binding only; no fixture import.
    if runner.digest(record["observation"]) != record["observation_sha256"]:
        raise ValueError("observation seal differs")
    historical = dict(receipt, path=record["approval"]["path"])
    if historical != record["approval"]:
        raise ValueError("receipt differs beyond its historical path metadata")
    return runner, record, historical


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="explicit read-only full replay after relocation-tool acceptance")
    args = parser.parse_args(argv)
    base = Path(__file__).resolve().parent
    runner, record, receipt = inspect_package(base)
    if args.replay:
        observed = runner.collect(receipt)
        if runner.canonical(observed) != runner.canonical(record["observation"]):
            raise ValueError("entire observation differs; original journal remains untouched")
        print("Portable read-only entire observation replay matched:", observed["counts"])
        return 0 if observed["all_gates_passed"] else 1
    print("Byte-identical accepted package verified; inspection only, no decomposition.")
    print("Recorded outcomes: 76 accepted, 12 unresolved, 8 range rejections; 909/909 groups.")
    print("Historical receipt path retained as metadata only; no original staging path required.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
