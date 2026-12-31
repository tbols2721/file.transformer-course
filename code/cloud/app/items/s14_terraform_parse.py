"""Section 8: read the Terraform configuration as data. Parsed with python-hcl2; NOT planned or applied."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # code/cloud/app, where the package lives
import tfparse

cfg = tfparse.load_dir()
print("parsed, not planned, not applied:", ", ".join(cfg["files"]))
print()
for filename, names in cfg["files"].items():
    if names:
        print(f"{filename:<13}{len(names):>2} resources: " + ", ".join(n.replace("aws_", "") for n in names))
print()
print(f"{len(cfg['resources'])} resources, {len(cfg['data'])} data sources, {len(cfg['variables'])} variables, "
      f"{len(cfg['locals'])} locals, {len(cfg['outputs'])} outputs")

print()
print("variables without a default (each environment file must set them):")
required = sorted(name for name, body in cfg["variables"].items() if "default" not in body)
for env in ("dev", "prod"):
    values = tfparse.load_tfvars(tfparse.TF_DIR / "envs" / f"{env}.tfvars")
    missing = [name for name in required if name not in values]
    print(f"  {env}: sets {sorted(values)}")
    print(f"       missing required: {missing or 'none'}")

dev = tfparse.load_tfvars(tfparse.TF_DIR / "envs" / "dev.tfvars")
prod = tfparse.load_tfvars(tfparse.TF_DIR / "envs" / "prod.tfvars")
print("what differs between dev and prod:", {k: (dev[k], prod[k]) for k in dev if dev[k] != prod[k]})

print()
fn = cfg["resources"]["aws_lambda_function.api"]
print("aws_lambda_function.api, argument by argument:")
for key, value in fn.items():
    print(f"  {key:<32}{value}")

print()
results = tfparse.checks(cfg)
for name, passed, detail in results:
    print(f"  {'PASS' if passed else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
print(f"{sum(p for _, p, _ in results)} of {len(results)} checks pass")
