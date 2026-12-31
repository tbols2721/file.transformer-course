"""Tests of code/cloud/conftest.py.

Two jobs are tested: missing packages become one explained skip per test module, and one lesson's
modules are present only while that lesson's tests are imported or run.
"""
from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

spec = importlib.util.spec_from_file_location("cloud_conftest", HERE / "conftest.py")
cloud_conftest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cloud_conftest)


def run_pytest(folder: str, pretend_missing: str, *extra: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1")
    env["CLOUD_TESTS_PRETEND_MISSING"] = pretend_missing
    return subprocess.run(
        [sys.executable, "-B", "-m", "pytest", f"code/cloud/{folder}", "-q", "-rs", "-p", "no:cacheprovider", *extra],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)


def test_every_lesson_folder_named_in_needs_exists_and_has_tests():
    for folder in cloud_conftest.NEEDS:
        assert list((HERE / folder).glob("test_*.py")), folder


def test_lesson_folder_is_the_first_folder_below_code_cloud():
    assert cloud_conftest.lesson_folder(HERE / "aws" / "test_aws_steps.py") == "aws"
    assert cloud_conftest.lesson_folder(HERE / "app" / "notesqa" / "x.py") == "app"
    assert cloud_conftest.lesson_folder(HERE / "test_cloud_conftest.py") is None
    assert cloud_conftest.lesson_folder(ROOT / "code" / "transformer.py") is None


def test_missing_packages_uses_the_names_pip_knows(monkeypatch):
    # is_installed is replaced, so the answer does not depend on what this machine has
    monkeypatch.setattr(cloud_conftest, "is_installed", lambda name: name not in ("hcl2", "yaml"))
    assert cloud_conftest.missing_packages("app") == ["python-hcl2", "PyYAML"]
    assert cloud_conftest.missing_packages("aws") == []


def test_is_installed_reads_the_pretend_list_and_the_real_machine(monkeypatch):
    monkeypatch.setenv("CLOUD_TESTS_PRETEND_MISSING", "json, yaml")
    assert not cloud_conftest.is_installed("json")            # installed everywhere, declared missing
    monkeypatch.setenv("CLOUD_TESTS_PRETEND_MISSING", "")
    assert cloud_conftest.is_installed("json")
    assert not cloud_conftest.is_installed("a_package_that_does_not_exist_anywhere")


def test_a_folder_whose_package_is_missing_is_skipped_with_the_reason():
    """With boto3 declared missing, the Bedrock lesson's test module is one skip, and nothing fails."""
    result = run_pytest("bedrock", "boto3")
    out = result.stdout + result.stderr
    # pytest ends with status 5 when no test was collected: the folder's only test module was skipped whole
    assert result.returncode == 5, out
    assert "1 skipped" in out and "passed" not in out and "failed" not in out and "error" not in out.lower(), out
    # a machine that really lacks more of the folder's packages names them too: "need boto3, python-hcl2, not installed"
    assert "need boto3" in out and "not installed on this machine" in out, out


def test_a_folder_that_does_not_need_the_missing_package_is_still_collected():
    """python-hcl2 is not in the AWS lesson's list, so declaring it missing skips nothing there.

    Collection only: the AWS lesson's own tests run once, in their own folder, not a second time here.
    """
    really_missing = cloud_conftest.missing_packages("aws")
    if really_missing:
        pytest.skip(f"{', '.join(really_missing)} not installed here, so the AWS lesson's tests are skipped for a real reason")
    result = run_pytest("aws", "hcl2", "--collect-only")
    out = result.stdout + result.stderr
    assert result.returncode == 0, out
    assert "test_aws_steps.py::" in out and "not installed on this machine" not in out, out


# ---------------------------------------------------------------- one lesson's modules at a time
def run_pytest_on(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    env.pop("CLOUD_TESTS_PRETEND_MISSING", None)
    return subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", *args],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)


def test_local_names_holds_the_names_that_clash_elsewhere():
    """The Bedrock lesson's evals.py and the application lesson's harness.py share names with code/evals."""
    assert {"evals", "harness", "offline", "make_figures", "cost", "policy"} <= cloud_conftest.LOCAL_NAMES
    assert "conftest" not in cloud_conftest.LOCAL_NAMES and "test_cloud_conftest" not in cloud_conftest.LOCAL_NAMES
    assert (ROOT / "code" / "evals").is_dir() and (ROOT / "code" / "evals" / "harness.py").is_file()


def test_enter_and_leave_swap_a_name_and_put_it_back(tmp_path, monkeypatch):
    """A module of the rest of the repository named like a lesson file is hidden inside the window and back after it."""
    import types
    outside = types.ModuleType("evals")
    outside.__file__ = str(ROOT / "code" / "evals" / "harness.py")          # loaded from code/, not from code/cloud
    inside = types.ModuleType("evals")
    inside.__file__ = str(HERE / "bedrock" / "evals.py")                    # the lesson's file of the same name
    entry = str(HERE / "bedrock")
    monkeypatch.setitem(sys.modules, "evals", outside)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != entry])
    monkeypatch.setattr(cloud_conftest, "SAVED", {})

    hidden = cloud_conftest.enter("bedrock")
    assert hidden["evals"] is outside and "evals" not in sys.modules        # the name is free for the lesson
    assert all(name.split(".")[0] in cloud_conftest.LOCAL_NAMES for name in hidden)
    sys.modules["evals"] = inside                                           # what `import evals` does in the lesson's test
    sys.path.insert(0, entry)
    cloud_conftest.leave("bedrock", hidden)
    assert sys.modules["evals"] is outside and entry not in sys.path        # the rest of the repository has its name back

    hidden = cloud_conftest.enter("bedrock")                                # the lesson's tests run later
    assert sys.modules["evals"] is inside and sys.path[0] == entry          # the same module object, the same folder
    cloud_conftest.leave("bedrock", hidden)
    assert sys.modules["evals"] is outside and entry not in sys.path


def test_no_lesson_module_is_left_outside_its_window():
    """This file is not in a lesson folder, so while it runs no lesson's module or folder may be present."""
    left = sorted(name for name, module in list(sys.modules.items()) if cloud_conftest.belongs_to_a_lesson(name, module))
    assert left == [], left
    on_path = [entry for entry in sys.path if entry and os.path.abspath(entry).startswith(cloud_conftest.CLOUD_PREFIX)]
    assert on_path == [], on_path


def test_the_bedrock_lesson_and_the_evals_suite_are_collected_in_one_session():
    """The fault this guards against: `from evals import harness` found code/cloud/bedrock/evals.py."""
    for order in (("code/cloud/bedrock", "code/evals/suite/test_adapter.py"),
                  ("code/evals/suite/test_adapter.py", "code/cloud/bedrock")):
        result = run_pytest_on("--collect-only", *order)
        out = result.stdout + result.stderr
        assert result.returncode == 0, out                        # a collection error ends pytest with a nonzero status
        assert not re.search(r"\d+ errors?\b", out) and "test_adapter.py::" in out, out


def test_the_application_lesson_gets_its_own_harness_after_the_evals_code_ran():
    """code/evals/harness.py and code/cloud/app/harness.py: the application lesson's fixture must get its own."""
    if cloud_conftest.missing_packages("app"):
        pytest.skip("the application lesson's packages are not installed here")
    result = run_pytest_on("code/evals/suite/test_adapter.py", "code/cloud/app/test_app_units.py",
                           "-k", "test_adapter or worker_reports_only_the_failed_records")
    out = result.stdout + result.stderr
    assert result.returncode == 0, out
    assert not re.search(r"\d+ (failed|errors?)\b", out) and re.search(r"\d+ passed", out), out
