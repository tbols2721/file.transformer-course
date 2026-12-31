"""On a machine without the cloud lessons' packages, skip their tests and say why.

The AWS, enterprise, Bedrock and application lessons run offline: AWS is replaced by the moto
mock and by botocore's Stubber, and Terraform files are parsed with python-hcl2. Their tests
therefore need the packages named in NEEDS, which requirements.txt pins. The DGX Spark's
environment does not have them (installing boto3 there would change another installed package).
Without this file the tests of those four folders fail on such a machine with
`ModuleNotFoundError`, which says nothing about the lessons.

With this file, each test module of a folder whose packages are missing is reported as one
skip whose reason names the missing packages. On a machine that has the packages, this file
changes nothing: the modules are collected in the usual way.

`CLOUD_TESTS_PRETEND_MISSING` (a comma-separated list of import names) exists only so that
`test_cloud_conftest.py` can exercise the skip on a machine that has everything installed.

This file does a second job: one lesson's modules at a time. Each lesson folder here is written
to be run from inside itself, so its files have short names (`evals.py`, `harness.py`,
`offline.py`, `cost.py`, `make_figures.py`), and its tests put the folder on `sys.path` and write
`import evals`. Elsewhere in the repository `evals` is a package (`code/evals`), and two lesson
folders here have their own `offline.py`. A pytest session imports every test file into one
process, and in one process a name means one module. Without care, `from evals import harness`
in `code/evals/suite` finds the Bedrock lesson's `evals.py`, and the whole run stops at
collection.

So a lesson's modules are present only while that lesson's test file is being imported and
while its tests run (`enter` and `leave`, below). When the window closes, the lesson's modules
are taken out of `sys.modules`, its folders are taken off `sys.path`, and any module of the
rest of the repository that had the same name is put back. The lesson's own module objects are
kept, and the same objects come back when its tests run.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent

# lesson folder -> import names its tests need (the import name of python-hcl2 is hcl2, of PyYAML is yaml)
NEEDS = {
    "aws": ("boto3", "moto"),
    "enterprise": ("boto3", "moto", "hcl2", "yaml"),
    "bedrock": ("boto3", "hcl2"),
    "app": ("boto3", "moto", "hcl2", "yaml"),
}
PIP_NAME = {"hcl2": "python-hcl2", "yaml": "PyYAML"}


def is_installed(name: str) -> bool:
    """True if `import name` would find a package, without importing it."""
    pretend = {part.strip() for part in os.environ.get("CLOUD_TESTS_PRETEND_MISSING", "").split(",")}
    if name in pretend:
        return False
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def missing_packages(folder: str) -> list[str]:
    """The packages of NEEDS[folder] that are not installed, by the name pip knows them under."""
    return [PIP_NAME.get(name, name) for name in NEEDS.get(folder, ()) if not is_installed(name)]


def lesson_folder(path: Path) -> str | None:
    """The first folder below code/cloud that holds `path`, or None if it is not below code/cloud."""
    try:
        parts = Path(path).resolve().relative_to(HERE).parts
    except ValueError:
        return None
    return parts[0] if len(parts) > 1 else None


def skip_reason(folder: str, missing: list[str]) -> str:
    return (f"the tests of code/cloud/{folder} need {', '.join(missing)}, not installed on this machine; "
            "requirements.txt pins the versions. The lesson is not checked here.")


class MissingPackages(pytest.Module):
    """Stands in for a test module that cannot be imported here; collecting it reports one skip."""

    reason = ""

    def collect(self):
        pytest.skip(self.reason, allow_module_level=True)


def pytest_pycollect_makemodule(module_path, parent):
    folder = lesson_folder(Path(module_path))
    if folder not in NEEDS:
        return None
    missing = missing_packages(folder)
    if not missing:
        return None
    module = MissingPackages.from_parent(parent, path=module_path)
    module.reason = skip_reason(folder, missing)
    return module


# ---------------------------------------------------------------- one lesson's modules at a time
CLOUD_PREFIX = str(HERE) + os.sep                  # anything below code/cloud
CODE_PREFIX = str(HERE.parent) + os.sep            # anything below code/
KEEP = ("conftest", "cloud_conftest")              # never moved: pytest and the tests of this file hold them
SAVED: dict[str, dict] = {}                        # lesson folder -> {"modules": {name: module}, "path": [entries]}


def local_names() -> set[str]:
    """Every name that `import name` can mean somewhere below code/cloud: a file name.py or a folder name."""
    names: set[str] = set()
    for path in HERE.rglob("*.py"):
        if "__pycache__" in path.parts or path.name.startswith("test_"):
            continue
        names.add(path.stem)
        if path.parent != HERE:
            names.add(path.parent.name)
    return names - set(KEEP)


LOCAL_NAMES = local_names()


def file_of(module) -> str:
    """Where a module was loaded from; for a folder imported without __init__.py, the folder with a trailing separator."""
    try:
        file = getattr(module, "__file__", None)
        if file:
            return os.path.abspath(file)
        folders = list(getattr(module, "__path__", ()) or ())
        return os.path.abspath(folders[0]) + os.sep if folders else ""
    except Exception:                              # a module object that does not behave like one
        return ""


def belongs_to_a_lesson(name: str, module) -> bool:
    """True for a module loaded from below code/cloud, except test files and the names in KEEP."""
    top = name.split(".")[0]
    if top in KEEP or top.startswith("test_"):
        return False
    return file_of(module).startswith(CLOUD_PREFIX)


def enter(folder: str) -> dict:
    """Open the window of one lesson folder. Returns the modules that were moved out of the way."""
    hidden = {}
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] in LOCAL_NAMES:
            file = file_of(module)
            if file.startswith(CODE_PREFIX) and not file.startswith(CLOUD_PREFIX):
                hidden[name] = sys.modules.pop(name)       # the rest of the repository's module of that name
    saved = SAVED.setdefault(folder, {"modules": {}, "path": []})
    sys.modules.update(saved["modules"])
    for entry in reversed(saved["path"]):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    return hidden


def leave(folder: str, hidden: dict) -> None:
    """Close the window: keep the lesson's modules and path entries aside, put the hidden modules back."""
    saved = SAVED.setdefault(folder, {"modules": {}, "path": []})
    for name, module in list(sys.modules.items()):
        if belongs_to_a_lesson(name, module):
            saved["modules"][name] = sys.modules.pop(name)
    mine = [entry for entry in sys.path if entry and os.path.abspath(entry).startswith(CLOUD_PREFIX)]
    for entry in mine:
        while entry in sys.path:
            sys.path.remove(entry)
    saved["path"] = list(dict.fromkeys(mine + saved["path"]))   # order kept, each entry once
    for name, module in hidden.items():
        sys.modules.setdefault(name, module)


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector):
    """Importing a lesson's test file happens inside that lesson's window."""
    folder = lesson_folder(collector.path) if isinstance(collector, pytest.Module) else None
    if folder is None:
        return (yield)
    hidden = enter(folder)
    try:
        return (yield)
    finally:
        leave(folder, hidden)


@pytest.fixture(autouse=True, scope="module")
def one_lessons_modules_at_a_time(request):
    """Running a lesson's tests happens inside that lesson's window."""
    folder = lesson_folder(request.path)
    if folder is None:
        yield
        return
    hidden = enter(folder)
    try:
        yield
    finally:
        leave(folder, hidden)
