"""tf_check.py -- run `terraform fmt -check`, `init -backend=false` and `validate` on every
root configuration in terraform/, in a temporary copy OUTSIDE the repository.

Nothing here contacts AWS: `init -backend=false` skips the S3 backend, and `validate`
reads no credentials. `init` does download the providers from the public Terraform
Registry, so it needs the network. The dummy AWS environment is set anyway, so even a
mistake could not use real credentials.

    python code/cloud/enterprise/tf_check.py            # all roots, prints a transcript
    python code/cloud/enterprise/tf_check.py --json out.json

Importing this module has no side effects.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOTS = [
    "bootstrap/account_baseline",
    "bootstrap/ci_identity",
    "organization",
    "environments/dev",
    "environments/stage",
    "environments/prod",
]


def terraform_env(plugin_cache: Path) -> dict:
    sys.path.insert(0, str(HERE))
    import ent_env

    env = dict(os.environ)
    saved = dict(os.environ)
    try:
        env.update(ent_env.install_dummy_aws_env())
    finally:
        os.environ.clear()
        os.environ.update(saved)
    env["TF_PLUGIN_CACHE_DIR"] = str(plugin_cache)
    env["TF_IN_AUTOMATION"] = "1"
    env["CHECKPOINT_DISABLE"] = "1"
    env.pop("AWS_PROFILE", None)
    return env


def run(cmd: list[str], cwd: Path, env: dict) -> dict:
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=600)
    return {"cmd": " ".join(cmd), "cwd": str(cwd.name), "rc": p.returncode,
            "out": (p.stdout + p.stderr).strip()}


def check_all(terraform: str = "terraform", plugin_cache: Path | None = None) -> list[dict]:
    work = Path(tempfile.mkdtemp(prefix="ent_tf_"))
    env_cache = os.environ.get("TF_PLUGIN_CACHE_DIR")
    cache = plugin_cache or (Path(env_cache) if env_cache else work / "plugin-cache")
    cache.mkdir(parents=True, exist_ok=True)
    shutil.copytree(HERE / "terraform", work / "terraform")
    shutil.copytree(HERE / "app", work / "app", ignore=shutil.ignore_patterns("__pycache__"))
    env = terraform_env(cache)
    results = [run([terraform, "version"], work, env),
               run([terraform, "fmt", "-check", "-recursive", "-diff"], work / "terraform", env)]
    for root in ROOTS:
        d = work / "terraform" / root
        results.append(run([terraform, "init", "-backend=false", "-input=false", "-no-color"], d, env))
        results.append(run([terraform, "validate", "-no-color"], d, env))
        results[-1]["root"] = root
    shutil.rmtree(work, ignore_errors=True)
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--plugin-cache")
    a = ap.parse_args()
    results = check_all(plugin_cache=Path(a.plugin_cache) if a.plugin_cache else None)
    for r in results:
        if r["cmd"].endswith("init -backend=false -input=false -no-color") and r["rc"] == 0:
            print(f"$ (in {r['cwd']}) {r['cmd']}  -> rc 0")
            continue
        print(f"$ (in {r['cwd']}) {r['cmd']}  -> rc {r['rc']}")
        if r["out"]:
            print(r["out"])
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=1))
    return 0 if all(r["rc"] == 0 for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
