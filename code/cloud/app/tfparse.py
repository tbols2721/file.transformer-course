"""tfparse.py -- read the lesson's Terraform files as data, with python-hcl2.

Parsing proves the files are syntactically valid HCL and lets tests check the
wiring (which role a function uses, which queue a mapping reads). It does NOT
prove that the AWS provider accepts every argument: only ``terraform validate``
with the provider installed can do that, and this lesson never downloads it.

Importing this module has no side effects.
"""
from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TF_DIR = HERE / "terraform"
REFERENCE = re.compile(r"\b(var|local)\.([a-z_][a-z0-9_]*)")
RESOURCE_REF = re.compile(r"\b(aws_[a-z0-9_]+)\.([a-z_][a-z0-9_]*)")


def unquote(value):
    """python-hcl2 keeps the quotes of string literals; remove them."""
    if isinstance(value, str) and len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1]
    return value


def clean(value):
    if isinstance(value, dict):
        return {unquote(k): clean(v) for k, v in value.items() if k != "__is_block__"}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return unquote(value)


def load_dir(directory: Path = TF_DIR) -> dict:
    """Parse every *.tf file. Returns {"files": {...}, "resources": {...}, "variables": {...}, ...}."""
    import hcl2
    out = {"files": {}, "resources": {}, "data": {}, "variables": {}, "outputs": {}, "locals": {}, "text": ""}
    for path in sorted(directory.glob("*.tf")):
        text = path.read_text()
        out["text"] += text
        parsed = clean(hcl2.loads(text))
        names = []
        for block in parsed.get("resource", []):
            for rtype, bodies in block.items():
                for name, body in bodies.items():
                    out["resources"][f"{rtype}.{name}"] = body
                    names.append(f"{rtype}.{name}")
        for block in parsed.get("data", []):
            for rtype, bodies in block.items():
                for name, body in bodies.items():
                    out["data"][f"{rtype}.{name}"] = body
        for kind, key in (("variable", "variables"), ("output", "outputs")):
            for block in parsed.get(kind, []):
                out[key].update(block)
        for block in parsed.get("locals", []):
            out["locals"].update(block)
        out["files"][path.name] = names
    return out


def load_tfvars(path: Path) -> dict:
    import hcl2
    return clean(hcl2.loads(path.read_text()))


def first(body: dict, block: str) -> dict:
    """The first nested block of that name, or {}."""
    value = body.get(block) or [{}]
    return value[0] if isinstance(value, list) else value


def checks(cfg: dict) -> list[tuple[str, bool, str]]:
    """Wiring and safety checks a reviewer would make by eye. Each is (name, passed, detail)."""
    res, text = cfg["resources"], cfg["text"]
    used_vars = {name for kind, name in REFERENCE.findall(text) if kind == "var"}
    used_locals = {name for kind, name in REFERENCE.findall(text) if kind == "local"}
    refs = {f"{t}.{n}" for t, n in RESOURCE_REF.findall(text)}
    functions = {k: v for k, v in res.items() if k.startswith("aws_lambda_function.")}
    alarms = {k: v for k, v in res.items() if k.startswith("aws_cloudwatch_metric_alarm.")}
    routes = res["aws_apigatewayv2_route.routes"]
    stage = res["aws_apigatewayv2_stage.default"]
    queue = res["aws_sqs_queue.jobs"]
    mapping = res["aws_lambda_event_source_mapping.jobs"]
    policies = {k: str(v) for k, v in res.items() if k.startswith("aws_iam_role_policy.")}
    results = [
        ("every var.X is declared", used_vars <= set(cfg["variables"]), f"{len(used_vars)} used"),
        ("every declared variable is used", set(cfg["variables"]) <= used_vars, f"{len(cfg['variables'])} declared"),
        ("every local.X is defined", used_locals <= set(cfg["locals"]), f"{len(used_locals)} used"),
        ("every aws_ reference points at a declared resource",
         all(r in res or f"{r}" in cfg["data"] for r in refs), f"{len(refs)} references"),
        ("each function has its own role",
         len({f["role"] for f in functions.values()}) == len(functions), f"{len(functions)} functions"),
        ("each function has a log group with retention",
         all(f"aws_cloudwatch_log_group.{k.split('.')[1]}" in res and
             "retention_in_days" in res[f"aws_cloudwatch_log_group.{k.split('.')[1]}"] for k in functions), ""),
        ("function timeout comes from the validated variable",
         all("var.lambda_timeout_seconds" in str(f["timeout"]) for f in functions.values()), "< 30 s"),
        ("the API function has reserved concurrency", "reserved_concurrent_executions" in functions["aws_lambda_function.api"], ""),
        ("the table bills per request", res["aws_dynamodb_table.main"]["billing_mode"] == "PAY_PER_REQUEST", ""),
        ("the bucket blocks all public access",
         all(res["aws_s3_bucket_public_access_block.documents"][k] is True for k in
             ("block_public_acls", "block_public_policy", "ignore_public_acls", "restrict_public_buckets")), ""),
        ("the queue has a dead-letter queue", "aws_sqs_queue.jobs_dlq" in str(queue.get("redrive_policy", "")), "maxReceiveCount 5"),
        ("queue visibility timeout is 6 x the function timeout",
         str(queue["visibility_timeout_seconds"]).replace(" ", "") == "${6*var.lambda_timeout_seconds}", ""),
        ("the worker reports partial batch failures",
         mapping.get("function_response_types") == ["ReportBatchItemFailures"], ""),
        ("every route requires a JWT", routes["authorization_type"] == "JWT", ""),
        ("the stage throttles requests", "throttling_rate_limit" in first(stage, "default_route_settings"), ""),
        ("payload format is 2.0", res["aws_apigatewayv2_integration.api"]["payload_format_version"] == "2.0", ""),
        ("no IAM statement uses a wildcard action",
         not any(re.search(r"'[a-z0-9-]+:\*'|'\*'\]|Action': '\*'", p) for p in policies.values()), f"{len(policies)} policies"),
        ("alarms exist for 5xx answers, function errors, degraded answers, the DLQ and queue age",
         len(alarms) == 5, ", ".join(sorted(k.split(".")[1] for k in alarms))),
        ("no access key appears in any file", not re.search(r"AKIA|aws_secret_access_key|aws_access_key_id", text), ""),
    ]
    return results
