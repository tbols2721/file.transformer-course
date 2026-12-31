#!/usr/bin/env python3
"""Record real Terraform CLI transcripts for the Terraform-from-zero lesson.

Every scenario copies this folder's examples/, modules/ and environments/ into a
fresh temporary directory and runs the Terraform CLI there. Nothing is written
into the repository except the transcripts under --out. The rules:

* Only plan/apply/destroy/state/import/test with providers that touch nothing
  outside the temporary directory: hashicorp/local, hashicorp/random and the
  built-in terraform_data. The AWS configurations are only formatted,
  initialised with -backend=false and validated; validate contacts no AWS API.
* Dummy AWS variables are set for every command, and the shared AWS config and
  credentials files point at an empty file, so no real credentials can be read.
* TF_CLI_CONFIG_FILE points at an empty file so a personal ~/.terraformrc does
  not change behaviour. Set TF_PLUGIN_CACHE_DIR to reuse provider downloads.

Usage:
    python code/cloud/terraform/tf_record.py --list
    python code/cloud/terraform/tf_record.py --scenario first_run --out work/day0/terraform/transcripts
    python code/cloud/terraform/tf_record.py --scenario all --out DIR

Importing this module runs nothing.
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
COPY_DIRS = ("examples", "modules", "environments")

# The AWS-provider configurations: fmt, init -backend=false and validate only.
VALIDATE_ONLY = (
    "modules/secure_bucket",
    "examples/11_two_buckets",
    "examples/12_aws_vpc_bucket_role",
    "examples/13_s3_backend",
    "examples/14_secrets",
    "environments/dev",
    "environments/stage",
    "environments/prod",
)


def safe_env(workdir: Path, extra: dict | None = None) -> dict:
    """Environment for every terraform command: dummy AWS, empty CLI config."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("AWS_", "TF_VAR_", "TF_CLI_ARGS"))}
    empty = workdir / ".empty_config"
    empty.touch()
    env.update({
        "AWS_ACCESS_KEY_ID": "testing",
        "AWS_SECRET_ACCESS_KEY": "testing",
        "AWS_DEFAULT_REGION": "us-east-1",
        "AWS_EC2_METADATA_DISABLED": "true",
        "AWS_CONFIG_FILE": str(empty),
        "AWS_SHARED_CREDENTIALS_FILE": str(empty),
        "TF_CLI_CONFIG_FILE": str(empty),
        "CHECKPOINT_DISABLE": "1",
        "TF_INPUT": "0",
    })
    env.pop("TF_DATA_DIR", None)
    if extra:
        env.update(extra)
    return env


# ---- scenarios -----------------------------------------------------------------
# Each step is a tuple. ("cd", path) changes example; ("tf", label, args) runs
# terraform; ("sh", label, argv) runs a plain command; ("edit", file, old, new)
# edits a file; ("swap", stage) replaces the *.tf files with a stage's files;
# ("rm", file) deletes; ("env", {...}) sets TF_VAR_ variables; ("console",
# label, expr, args) pipes one expression into terraform console; ("lock_race",
# label) runs two applies at once.
SCENARIOS: dict[str, list[tuple]] = {
    "first_run": [
        ("cd", "examples/01_first_run"),
        ("tf", "init", ["init", "-no-color"]),
        ("sh", "lockfile", ["cat", ".terraform.lock.hcl"]),
        ("tf", "validate", ["validate", "-no-color"]),
        ("tf", "plan", ["plan", "-no-color"]),
        ("tf", "apply", ["apply", "-auto-approve", "-no-color"]),
        ("sh", "cat_greeting", ["cat", "out/greeting.txt"]),
        ("tf", "state_list", ["state", "list"]),
        ("tf", "state_show", ["state", "show", "-no-color", "local_file.greeting"]),
        ("sh", "cat_state", ["cat", "terraform.tfstate"]),
        ("tf", "plan_no_changes", ["plan", "-no-color", "-detailed-exitcode"]),
        ("edit", "main.tf", '"Hello, ${random_pet.name.id}!\\n"', '"Goodbye, ${random_pet.name.id}!\\n"'),
        ("tf", "plan_replace", ["plan", "-no-color", "-detailed-exitcode", "-out=tfplan"]),
        ("tf", "show_json_actions", ["show", "-json", "tfplan"]),
        ("tf", "apply_saved", ["apply", "-no-color", "tfplan"]),
        ("rm", "out/greeting.txt"),
        ("tf", "plan_refresh_only", ["plan", "-refresh-only", "-no-color"]),
        ("tf", "plan_after_drift", ["plan", "-no-color"]),
        ("tf", "apply_after_drift", ["apply", "-auto-approve", "-no-color"]),
        ("tf", "graph", ["graph"]),
        ("tf", "destroy", ["destroy", "-auto-approve", "-no-color"]),
        ("sh", "ls_after", ["ls", "-A"]),
    ],
    "fmt_demo": [
        ("cd", "examples/01_first_run"),
        ("edit", "main.tf", "  length = 2\n", "  length=2\n"),
        ("tf", "fmt_check_fails", ["fmt", "-check", "-diff", "-no-color"]),
        ("tf", "fmt_fix", ["fmt"]),
        ("tf", "fmt_check_passes", ["fmt", "-check"]),
    ],
    "blocks_tour": [
        ("cd", "examples/02_blocks_tour"),
        ("tf", "init", ["init", "-no-color"]),
        ("tf", "validate", ["validate", "-no-color"]),
        ("tf", "apply", ["apply", "-auto-approve", "-no-color"]),
        ("tf", "output", ["output", "-no-color"]),
        ("tf", "graph", ["graph"]),
        ("tf", "bad_variable", ["plan", "-no-color", "-var", "environment=qa"]),
        ("tf", "destroy", ["destroy", "-auto-approve", "-no-color"]),
    ],
    "count_vs_for_each": [
        ("cd", "examples/03_count_vs_for_each"),
        ("tf", "init", ["init", "-no-color"]),
        ("tf", "apply", ["apply", "-auto-approve", "-no-color"]),
        ("tf", "state_list", ["state", "list"]),
        ("tf", "plan_remove_alpha", ["plan", "-no-color", "-var", 'names=["beta","gamma"]']),
    ],
    "lifecycle": [
        ("cd", "examples/04_lifecycle"),
        ("tf", "init", ["init", "-no-color"]),
        ("tf", "apply", ["apply", "-auto-approve", "-no-color"]),
        ("tf", "plan_cbd", ["plan", "-no-color", "-var", "generation=2"]),
        ("tf", "plan_prevent", ["plan", "-no-color", "-var", "precious_generation=2"]),
        ("tf", "plan_ignore", ["plan", "-no-color", "-var", "note=second"]),
        ("tf", "destroy_blocked", ["destroy", "-auto-approve", "-no-color"]),
        ("edit", "main.tf", "    prevent_destroy = true\n", "    prevent_destroy = false\n"),
        ("tf", "destroy", ["destroy", "-auto-approve", "-no-color"]),
    ],
    "refactor": [
        ("cd", "examples/05_refactor/live"),
        ("swap", "examples/05_refactor/1_before"),
        ("tf", "init", ["init", "-no-color"]),
        ("tf", "apply_before", ["apply", "-auto-approve", "-no-color"]),
        ("swap", "examples/05_refactor/2_moved"),
        ("tf", "plan_moved", ["plan", "-no-color"]),
        ("tf", "apply_moved", ["apply", "-auto-approve", "-no-color"]),
        ("tf", "state_list_moved", ["state", "list"]),
        ("swap", "examples/05_refactor/3_removed"),
        ("tf", "plan_removed", ["plan", "-no-color"]),
        ("tf", "apply_removed", ["apply", "-auto-approve", "-no-color"]),
        ("tf", "state_list_removed", ["state", "list"]),
        ("sh", "file_still_there", ["cat", "out/report.txt"]),
        ("swap", "examples/05_refactor/4_import"),
        ("tf", "plan_import", ["plan", "-no-color"]),
        ("tf", "apply_import", ["apply", "-auto-approve", "-no-color"]),
        ("tf", "state_show_import", ["state", "show", "-no-color", "random_string.adopted"]),
        ("tf", "state_rm", ["state", "rm", "random_string.adopted"]),
        ("tf", "state_list_empty", ["state", "list"]),
    ],
    "precedence": [
        ("cd", "examples/06_precedence"),
        ("tf", "init", ["init", "-no-color"]),
        ("env", {"TF_VAR_color": "from-env"}),
        ("console", "1_cli", "var.color", ["-var", "color=from-cli"]),
        ("console", "2_cli_twice", "var.color", ["-var", "color=first", "-var", "color=second"]),
        ("console", "3_auto_b", "var.color", []),
        ("rm", "b.auto.tfvars"),
        ("console", "4_auto_a", "var.color", []),
        ("rm", "a.auto.tfvars"),
        ("console", "5_tfvars_json", "var.color", []),
        ("rm", "terraform.tfvars.json"),
        ("console", "6_tfvars", "var.color", []),
        ("rm", "terraform.tfvars"),
        ("console", "7_env", "var.color", []),
        ("env", {"TF_VAR_color": None}),
        ("console", "8_default", "var.color", []),
    ],
    "sensitive": [
        ("cd", "examples/15_sensitive/1_in_state"),
        ("tf", "init_in_state", ["init", "-no-color"]),
        ("tf", "apply_in_state", ["apply", "-auto-approve", "-no-color"]),
        ("tf", "output_hidden", ["output", "-no-color"]),
        ("sh", "grep_state_in_state", ["grep", '"result"', "terraform.tfstate"]),
        ("cd", "examples/15_sensitive/2_ephemeral"),
        ("sh", "mkdir_out", ["mkdir", "-p", "out"]),
        ("tf", "init_ephemeral", ["init", "-no-color"]),
        ("tf", "apply_ephemeral", ["apply", "-auto-approve", "-no-color"]),
        ("sh", "token_length", ["cat", "out/token_length.txt"]),
        ("sh", "grep_state_ephemeral", ["grep", "-n", "random_password", "terraform.tfstate"]),
        ("sh", "grep_result_ephemeral", ["grep", "-c", '"result"', "terraform.tfstate"]),
        ("cd", "examples/15_sensitive/3_misuse"),
        ("tf", "init_misuse", ["init", "-no-color"]),
        ("tf", "validate_misuse", ["validate", "-no-color"]),
    ],
    "lock": [
        ("cd", "examples/07_lock"),
        ("tf", "init", ["init", "-no-color"]),
        ("lock_race", "race"),
        ("tf", "apply_with_timeout", ["apply", "-auto-approve", "-no-color", "-lock-timeout=30s", "-var", "run=3"]),
    ],
    "tests": [
        ("cd", "examples/08_tests"),
        ("tf", "init", ["init", "-no-color"]),
        ("tf", "test", ["test", "-no-color"]),
        ("sh", "ls_after", ["ls", "-A"]),
    ],
    "cycle": [
        ("cd", "examples/09_cycle"),
        ("tf", "init", ["init", "-no-color"]),
        ("tf", "validate", ["validate", "-no-color"]),
    ],
    "version_pin": [
        ("cd", "examples/10_version_pin"),
        ("tf", "init", ["init", "-no-color"]),
    ],
    "validate_aws": [
        step for path in VALIDATE_ONLY for step in (
            ("cd", path),
            ("tf", "init_" + path.replace("/", "_"), ["init", "-backend=false", "-no-color"]),
            ("tf", "validate_" + path.replace("/", "_"), ["validate", "-no-color"]),
        )
    ],
}


def normalise(text: str, root: Path) -> str:
    """Replace the temporary directory with a stable placeholder."""
    text = text.replace(str(root.resolve()), "<tmp>").replace(str(root), "<tmp>")
    text = text.replace(f"{getpass.getuser()}@{socket.gethostname()}", "<user>@<host>")
    cache = os.environ.get("TF_PLUGIN_CACHE_DIR")
    if cache:
        text = text.replace(cache, "<plugin-cache>")
    return text


def transcript(argv: list[str], proc: subprocess.CompletedProcess, root: Path,
               stdin: str | None = None) -> str:
    shown = " ".join(_quote(a) for a in argv)
    head = f"$ {shown}\n" if stdin is None else f"$ echo '{stdin.strip()}' | {shown}\n"
    body = normalise(proc.stdout + proc.stderr, root)
    if body and not body.endswith("\n"):
        body += "\n"
    return f"{head}{body}[exit code {proc.returncode}]\n"


def _quote(arg: str) -> str:
    return f"'{arg}'" if any(c in arg for c in ' "[]{}$') else arg


def run_scenario(name: str, out: Path, terraform: str = "terraform") -> list[Path]:
    """Run one scenario in a fresh temporary copy; return transcript paths."""
    steps = SCENARIOS[name]
    dest = out / name
    dest.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    tf_vars: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="tf-lesson-") as tmp:
        root = Path(tmp)
        for d in COPY_DIRS:
            if (HERE / d).exists():
                shutil.copytree(HERE / d, root / d)
        cwd = root
        n = 0

        def env():
            extra = {k: v for k, v in tf_vars.items() if v is not None}
            return safe_env(root, extra)

        def save(label: str, text: str):
            nonlocal n
            n += 1
            path = dest / f"{n:02d}_{label}.txt"
            path.write_text(text)
            written.append(path)

        for step in steps:
            kind = step[0]
            if kind == "cd":
                cwd = root / step[1]
                cwd.mkdir(parents=True, exist_ok=True)
            elif kind == "swap":
                for old in cwd.glob("*.tf"):
                    old.unlink()
                for new in (root / step[1]).glob("*.tf"):
                    shutil.copy(new, cwd / new.name)
            elif kind == "edit":
                f = cwd / step[1]
                text = f.read_text()
                if step[2] not in text:
                    raise SystemExit(f"edit target not found in {f}: {step[2]!r}")
                f.write_text(text.replace(step[2], step[3], 1))
            elif kind == "rm":
                (cwd / step[1]).unlink()
            elif kind == "env":
                tf_vars.update(step[1])
            elif kind == "tf":
                argv = [terraform, *step[2]]
                proc = subprocess.run(argv, cwd=cwd, env=env(), capture_output=True,
                                      text=True, timeout=600)
                text = transcript(["terraform", *step[2]], proc, root)
                if step[1] == "show_json_actions" and proc.returncode == 0:
                    text = _summarise_plan_json(proc.stdout)
                save(step[1], text)
            elif kind == "sh":
                proc = subprocess.run(step[2], cwd=cwd, env=env(), capture_output=True,
                                      text=True, timeout=60)
                save(step[1], transcript(step[2], proc, root))
            elif kind == "console":
                argv = [terraform, "console", *step[3]]
                proc = subprocess.run(argv, cwd=cwd, env=env(), input=step[2] + "\n",
                                      capture_output=True, text=True, timeout=120)
                envline = "".join(f"{k}={v} " for k, v in tf_vars.items() if v is not None)
                text = transcript(["terraform", "console", *step[3]], proc, root, stdin=step[2])
                save("console_" + step[1], (f"# environment: {envline.strip() or '(no TF_VAR_)'}\n") + text)
            elif kind == "lock_race":
                save(step[1], _lock_race(terraform, cwd, env(), root))
            else:
                raise SystemExit(f"unknown step {kind}")
    return written


def _summarise_plan_json(stdout: str) -> str:
    """Reduce `terraform show -json tfplan` to the address and actions of each change."""
    plan = json.loads(stdout)
    lines = ["$ terraform show -json tfplan   # reduced to resource_changes[].address and .change.actions"]
    for rc in plan.get("resource_changes", []):
        lines.append(f"{rc['address']}: {rc['change']['actions']}")
    lines.append(f"format_version: {plan.get('format_version')}")
    lines.append(f"terraform_version: {plan.get('terraform_version')}")
    return "\n".join(lines) + "\n[exit code 0]\n"


def _lock_race(terraform: str, cwd: Path, env: dict, root: Path) -> str:
    """Start one slow apply, then a second apply while the first holds the lock."""
    first_argv = ["apply", "-auto-approve", "-no-color", "-var", "run=1"]
    second_argv = ["apply", "-auto-approve", "-no-color", "-var", "run=2"]
    first = subprocess.Popen([terraform, *first_argv], cwd=cwd, env=env, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    # Wait until the first apply has created its lock file.
    lock = cwd / ".terraform.tfstate.lock.info"
    for _ in range(200):
        if lock.exists():
            break
        time.sleep(0.05)
    second = subprocess.run([terraform, *second_argv], cwd=cwd, env=env, text=True,
                            capture_output=True, timeout=120)
    out1, _ = first.communicate(timeout=120)
    p1 = subprocess.CompletedProcess(first_argv, first.returncode, out1, "")
    return ("# terminal A (started first)\n" + transcript(["terraform", *first_argv], p1, root)
            + "\n# terminal B (started while A was running)\n"
            + transcript(["terraform", *second_argv], second, root))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list scenario names")
    ap.add_argument("--scenario", help="scenario name or 'all'")
    ap.add_argument("--out", help="directory for transcripts")
    ap.add_argument("--terraform", default=shutil.which("terraform") or "terraform")
    a = ap.parse_args(argv)
    if a.list or not a.scenario:
        print("\n".join(SCENARIOS))
        return 0
    if not a.out:
        ap.error("--out is required with --scenario")
    out = Path(a.out).resolve()
    if out == HERE or HERE in out.parents:
        ap.error("write transcripts outside code/cloud/terraform")
    if not shutil.which(a.terraform):
        print("terraform not found on PATH", file=sys.stderr)
        return 2
    names = list(SCENARIOS) if a.scenario == "all" else [a.scenario]
    version = subprocess.run([a.terraform, "version"], capture_output=True, text=True).stdout
    out.mkdir(parents=True, exist_ok=True)
    (out / "terraform_version.txt").write_text(version)
    for name in names:
        paths = run_scenario(name, out, a.terraform)
        print(f"{name}: {len(paths)} transcripts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
