"""Section 8: variables, outputs and environments with the REAL Terraform CLI, on a configuration that
uses only the built-in terraform_data resource. No provider is downloaded; nothing outside a temp folder changes."""
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP.parent / "terraform"))               # the Terraform lesson's recorder
from tf_record import safe_env                                  # dummy AWS variables, empty CLI config

if shutil.which("terraform") is None:
    print("terraform is not installed: read the recorded transcript in the lesson instead")
    raise SystemExit(0)

UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")

with tempfile.TemporaryDirectory(prefix="notesqa-rehearsal-") as tmp:
    work = Path(tmp) / "rehearsal"
    shutil.copytree(APP / "rehearsal", work)
    env = safe_env(work)

    def tf(*args, show=True, keep=None):
        done = subprocess.run(["terraform", *args], cwd=work, env=env, capture_output=True, text=True, timeout=300)
        text = UUID.sub("<uuid>", (done.stdout + done.stderr)).strip()
        lines = [line for line in text.splitlines() if keep is None or any(k in line for k in keep)]
        print(f"$ terraform {' '.join(args)}    (exit {done.returncode})")
        if show:
            print("\n".join("  " + line for line in lines))
        return done.returncode

    tf("fmt", "-check")
    tf("init", "-input=false", "-no-color", keep=["successfully"])
    tf("validate", "-no-color")
    tf("plan", "-input=false", "-no-color", "-var-file=dev.tfvars", keep=["will be created", "Plan:", "+ function_settings",
                                                                          "+ queue_visibility_timeout", "+ name", "+ timeout"])
    tf("apply", "-input=false", "-no-color", "-auto-approve", "-var-file=dev.tfvars", keep=["Apply complete"])
    tf("output", "-no-color")
    tf("plan", "-input=false", "-no-color", "-var-file=prod.tfvars", keep=["will be updated in-place", "->", "Plan:"])
    tf("plan", "-input=false", "-no-color", "-var-file=dev.tfvars", "-var", "lambda_timeout_seconds=60",
       keep=["Error", "must finish", "lambda_timeout_seconds"])
    tf("destroy", "-input=false", "-no-color", "-auto-approve", "-var-file=dev.tfvars", keep=["Destroy complete"])
    tf("state", "list")
    print("files left by terraform:", sorted(p.name for p in work.iterdir() if p.name not in
                                             {"main.tf", "dev.tfvars", "prod.tfvars", ".empty_config"}))
