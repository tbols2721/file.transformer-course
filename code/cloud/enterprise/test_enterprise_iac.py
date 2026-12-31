"""Infrastructure files: every .tf parses, security properties hold, workflows are safe,
the cost worksheet multiplies correctly, and (when allowed) terraform validate passes."""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
from decimal import Decimal
from pathlib import Path

import hcl2
import pytest
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
TF = HERE / "terraform"
WF = HERE / "workflows"
TF_FILES = sorted(TF.rglob("*.tf"))

import cost_worksheet as cw  # noqa: E402
import ent_env  # noqa: E402


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    if not os.environ.get("TF_ONLINE"):
        ent_env.block_network(monkeypatch)


def norm(value):
    """python-hcl2 8.x keeps HCL string quotes and adds __is_block__/__comments__ markers;
    remove both so tests read plain values."""
    if isinstance(value, dict):
        return {norm(k): norm(v) for k, v in value.items() if k not in ("__is_block__", "__comments__")}
    if isinstance(value, list):
        return [norm(v) for v in value]
    if isinstance(value, str) and len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1]
    return value


def parse(path: Path) -> dict:
    with path.open() as f:
        return norm(hcl2.load(f))


def all_blocks(kind: str):
    for path in TF_FILES:
        for block in parse(path).get(kind, []):
            yield path, block


def strip(s):
    return s.strip('"') if isinstance(s, str) else s


def test_expected_layout():
    expected = {
        "bootstrap/account_baseline/main.tf", "bootstrap/ci_identity/main.tf", "organization/main.tf",
        "modules/storage/main.tf", "modules/qa_service/main.tf", "modules/operations/main.tf",
        "modules/org_guardrails/main.tf", "environments/dev/main.tf", "environments/stage/main.tf",
        "environments/prod/main.tf",
    }
    have = {str(p.relative_to(TF)) for p in TF_FILES}
    assert expected <= have
    assert len(TF_FILES) >= 30


@pytest.mark.parametrize("path", TF_FILES, ids=lambda p: str(p.relative_to(TF)))
def test_every_tf_file_parses(path):
    assert isinstance(parse(path), dict)


def test_environments_share_identical_code():
    files = ["main.tf", "variables.tf", "outputs.tf", "providers.tf", "versions.tf"]
    for name in files:
        texts = {(TF / "environments" / env / name).read_text() for env in ("dev", "stage", "prod")}
        assert len(texts) == 1, f"{name} differs between environments"


def test_tfvars_parse_and_use_listed_model_ids():
    for env in ("dev", "stage", "prod"):
        v = parse(TF / "environments" / env / "terraform.tfvars")
        assert strip(v["environment"]) == env
        assert re.fullmatch(r"\d{12}", strip(v["account_id"]))
        assert strip(v["inference_profile_id"]).startswith("us.")
        assert strip(v["inference_profile_id"]).endswith(strip(v["foundation_model_id"]))


def test_backend_uses_native_locking_and_encryption():
    for env in ("dev", "stage", "prod"):
        text = (TF / "environments" / env / f"{env}.s3.tfbackend").read_text()
        cfg = norm(hcl2.loads(text))
        assert cfg["use_lockfile"] is True and cfg["encrypt"] is True
        assert "dynamodb_table" not in cfg


def test_state_bucket_is_versioned_encrypted_private():
    doc = parse(TF / "bootstrap/account_baseline/main.tf")
    resources = {}
    for r in doc["resource"]:
        for rtype, named in r.items():
            for name, body in named.items():
                resources[(rtype, name)] = body
    assert resources[("aws_s3_bucket_versioning", "state")]["versioning_configuration"][0]["status"] == "Enabled"
    pab = resources[("aws_s3_bucket_public_access_block", "state")]
    assert all(pab[k] is True for k in ("block_public_acls", "block_public_policy",
                                        "ignore_public_acls", "restrict_public_buckets"))
    sse = resources[("aws_s3_bucket_server_side_encryption_configuration", "state")]
    assert sse["rule"][0]["apply_server_side_encryption_by_default"][0]["sse_algorithm"] == "aws:kms"
    assert resources[("aws_kms_key", "state")]["enable_key_rotation"] is True


def _policy_documents():
    for path, block in all_blocks("data"):
        for name, body in block.get("aws_iam_policy_document", {}).items():
            yield path, name, body


def test_no_identity_policy_allows_every_action_on_everything():
    """The only "*" resources allowed are key policies (where "*" means this key) and
    statements with a short, explicit action list."""
    for path, name, body in _policy_documents():
        for st in body.get("statement", []):
            actions = st.get("actions", [])
            assert "*" not in actions, f"{path}:{name} allows every action"
            if st.get("effect", "Allow") == "Allow" and st.get("resources") == ["*"]:
                assert path.parent.name in {"storage", "account_baseline"} or len(actions) <= 2, (path, name, st)


def test_oidc_trust_policies_pin_aud_and_sub_with_stringequals():
    found = 0
    for path, name, body in _policy_documents():
        for st in body.get("statement", []):
            if st.get("actions") != ["sts:AssumeRoleWithWebIdentity"]:
                continue
            found += 1
            conds = {c["variable"]: c for c in st["condition"]}
            aud = conds["${local.issuer_host}:aud"]
            sub = conds["${local.issuer_host}:sub"]
            assert aud["test"] == "StringEquals" and aud["values"] == ["sts.amazonaws.com"]
            assert sub["test"] == "StringEquals", "use exact subjects, not wildcards"
            assert all("*" not in v for v in sub["values"])
    assert found == 3  # plan, drift, apply (for_each)


def test_http_route_always_requires_authorization():
    text = (TF / "modules/qa_service/main.tf").read_text()
    assert 'authorization_type = var.jwt_issuer == "" ? "AWS_IAM" : "JWT"' in text
    assert '"NONE"' not in text
    assert 'payload_format_version = "2.0"' in text  # the provider default is 1.0


def test_dynamodb_table_settings():
    text = (TF / "modules/storage/main.tf").read_text()
    for needle in ('billing_mode = "PAY_PER_REQUEST"', 'attribute_name = "expires_at"',
                   "kms_key_arn = aws_kms_key.app.arn", "enable_key_rotation     = true"):
        assert needle in text


def test_lambda_handler_and_env_match_code():
    text = (TF / "modules/qa_service/main.tf").read_text()
    assert 'handler                        = "qa_handler.handler"' in text
    for var in ("TABLE_NAME", "MODEL_ID", "MAX_TOKENS", "HISTORY_TTL_DAYS", "GUARDRAIL_ID", "GUARDRAIL_VERSION"):
        assert f"{var} " in text and var in (HERE / "app/qa_handler.py").read_text()


# ------------------------------------------------------------------ workflows
WORKFLOWS = sorted(WF.glob("*.yml"))
KEY_PATTERNS = [re.compile(p) for p in (r"AKIA[0-9A-Z]{16}", r"ASIA[0-9A-Z]{16}",
                                        r"aws-access-key-id", r"aws-secret-access-key",
                                        r"AWS_SECRET_ACCESS_KEY", r"AWS_ACCESS_KEY_ID", r"secrets\.")]


def test_workflows_not_active_here():
    assert ".github" not in WF.parts
    assert {p.name for p in WORKFLOWS} == {"terraform-plan.yml", "terraform-apply.yml", "drift-detect.yml"}


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_workflow_parses_and_is_keyless(path):
    text = path.read_text()
    doc = yaml.safe_load(text)
    assert doc["permissions"] == {"id-token": "write", "contents": "read"}
    for rx in KEY_PATTERNS:
        assert not rx.search(text), f"{path.name} mentions {rx.pattern}"
    steps = [s for job in doc["jobs"].values() for s in job["steps"]]
    creds = [s for s in steps if str(s.get("uses", "")).startswith("aws-actions/configure-aws-credentials@")]
    assert creds and all("role-to-assume" in s["with"] for s in creds)


def test_apply_jobs_use_environments_in_order():
    doc = yaml.safe_load((WF / "terraform-apply.yml").read_text())
    jobs = doc["jobs"]
    assert [jobs[j]["environment"] for j in ("dev", "stage", "prod")] == ["dev", "stage", "prod"]
    assert jobs["stage"]["needs"] == "dev" and jobs["prod"]["needs"] == "stage"
    assert doc["concurrency"]["cancel-in-progress"] is False
    # PyYAML reads the bare key `on` as True
    triggers = doc.get("on", doc.get(True))
    assert triggers["push"]["branches"] == ["main"]


def test_plan_runs_on_pull_requests_only():
    doc = yaml.safe_load((WF / "terraform-plan.yml").read_text())
    triggers = doc.get("on", doc.get(True))
    assert set(triggers) == {"pull_request"}
    assert "-detailed-exitcode" in (WF / "terraform-plan.yml").read_text()


def test_codeowners_last_match_rules():
    lines = [l.split() for l in (HERE / "repo_examples/CODEOWNERS").read_text().splitlines()
             if l.strip() and not l.startswith("#")]
    patterns = [l[0] for l in lines]
    assert patterns[0] == "*" and "/terraform/environments/prod/" in patterns
    prod = [l for l in lines if l[0] == "/terraform/environments/prod/"][0]
    assert "@acme/security-team" in prod


# ------------------------------------------------------------------ cost worksheet
def test_cost_worksheet_arithmetic():
    prices = {k: Decimal("1") for k in cw.PRICE_KEYS}
    w = cw.Workload(requests_per_day=10, model_calls_per_request=1, input_tokens_per_call=1000,
                    output_tokens_per_call=100, days=30)
    est = cw.estimate(w, prices)
    by = {l.item: l for l in est.lines}
    assert by["Bedrock input tokens"].quantity == Decimal(300000)
    assert by["Bedrock input tokens"].cost == Decimal("0.3000")      # 300,000 / 1M x 1
    assert by["Lambda compute"].quantity == Decimal("187.5")         # 300 x 2.5 s x 0.25 GB


def test_example_prices_reproduce_lesson_total():
    p = cw.load_prices(HERE / "prices_example_us_east_1_2026-12-08.json")
    assert cw.estimate(cw.Workload(), p).total.quantize(Decimal("0.01")) == Decimal("59.95")


def test_template_refuses_until_filled():
    with pytest.raises(ValueError, match="fill in"):
        cw.load_prices(HERE / "prices_template.json")


@pytest.mark.skipif(shutil.which("terraform") is None, reason="terraform CLI not installed")
@pytest.mark.parametrize("application", ["qa", "qa-stage"])
def test_budget_filter_evaluates_to_the_cost_allocation_tag(tmp_path, application):
    """Evaluate the actual HCL expression with no provider, backend or AWS access."""
    import subprocess
    text = (TF / "modules/operations/main.tf").read_text()
    expression = re.search(r'values\s*=\s*\[(.+)\]', text[text.index('name   = "TagKeyValue"'):]).group(1)
    (tmp_path / "main.tf").write_text('variable "application_tag" { default = ' + json.dumps(application) + ' }\n')
    config = tmp_path / "cli.tfrc"
    config.write_text('disable_checkpoint = true\n')
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AWS_", "TF_"))}
    env.update(TF_CLI_CONFIG_FILE=str(config), CHECKPOINT_DISABLE="1", OMP_NUM_THREADS="4")
    result = subprocess.run(["terraform", "console"], cwd=tmp_path, env=env, input=expression + "\n",
                            capture_output=True, text=True, timeout=20, check=True)
    assert json.loads(result.stdout) == "user:Application$" + application


# ------------------------------------------------------------------ terraform validate
@pytest.mark.skipif(shutil.which("terraform") is None, reason="terraform CLI not installed")
@pytest.mark.skipif(os.environ.get("TF_ONLINE") != "1",
                    reason="set TF_ONLINE=1: terraform init downloads providers from the public registry")
def test_terraform_fmt_and_validate():
    import tf_check

    results = tf_check.check_all()
    bad = [r for r in results if r["rc"] != 0]
    assert not bad, json.dumps(bad, indent=1)[:4000]
    assert sum("Success! The configuration is valid." in r["out"] for r in results) == len(tf_check.ROOTS)


def test_lambda_reaches_foundation_model_only_through_the_profile():
    """The foundation-model statement must carry the bedrock:InferenceProfileArn condition."""
    doc = parse(TF / "modules" / "qa_service" / "main.tf")
    policies = {name: body for block in doc["data"]
                for name, body in block.get("aws_iam_policy_document", {}).items()}
    statements = {st.get("sid"): st for st in policies["lambda"]["statement"]}
    fm = statements["FoundationModelOnlyViaProfile"]
    conditions = fm["condition"] if isinstance(fm["condition"], list) else [fm["condition"]]
    assert any(c["variable"] == "bedrock:InferenceProfileArn" and c["test"] == "ArnEquals" for c in conditions)
    assert statements["InvokeThroughProfile"]["actions"] == ["bedrock:InvokeModel"]


def _baseline_statements(document: str) -> dict:
    doc = parse(TF / "bootstrap" / "account_baseline" / "main.tf")
    policies = {name: body for block in doc["data"]
                for name, body in block.get("aws_iam_policy_document", {}).items()}
    return {st["sid"]: st for st in policies[document]["statement"]}


def test_plan_role_denies_item_log_and_object_version_reads():
    deny = _baseline_statements("plan_limits")
    data = deny["NoDataPlaneReads"]
    assert data["effect"] == "Deny" and data["resources"] == ["*"]
    assert set(data["actions"]) == {
        "secretsmanager:GetSecretValue",
        "dynamodb:GetItem", "dynamodb:BatchGetItem", "dynamodb:Query", "dynamodb:Scan",
        "dynamodb:PartiQLSelect", "dynamodb:GetRecords", "sqs:ReceiveMessage",
        "logs:GetLogEvents", "logs:FilterLogEvents", "logs:StartQuery", "logs:GetQueryResults",
        "logs:GetLogRecord", "logs:StartLiveTail",
    }
    objects = deny["NoObjectReadsOutsideState"]
    assert objects["effect"] == "Deny" and objects["actions"] == ["s3:GetObject", "s3:GetObjectVersion"]
    assert objects["not_resources"] == ["${aws_s3_bucket.state.arn}/*"]
    # Terraform reads the function with lambda:GetFunction, so the deny must not name it.
    assert not any(a.startswith("lambda:") for a in data["actions"])


def test_apply_role_uses_only_real_api_gateway_actions_and_scoped_kms():
    apply = _baseline_statements("apply")
    names = apply["ServicesWithoutNameScoping"]["actions"]
    # API Gateway's IAM actions for these APIs are the five HTTP verbs; it has no TagResource.
    assert sorted(a for a in names if a.startswith("apigateway:")) == [
        "apigateway:DELETE", "apigateway:GET", "apigateway:PATCH", "apigateway:POST", "apigateway:PUT"]
    key = apply["AppKeyViaDynamoDBAndLambda"]
    assert set(key["actions"]) == {"kms:CreateGrant", "kms:Encrypt", "kms:Decrypt",
                                   "kms:GenerateDataKey*", "kms:ReEncrypt*"}
    assert "kms:DescribeKey" in names
    condition = key["condition"][0] if isinstance(key["condition"], list) else key["condition"]
    assert condition["test"] == "StringEquals" and condition["variable"] == "kms:ViaService"
    assert condition["values"] == ["dynamodb.${var.region}.amazonaws.com", "lambda.${var.region}.amazonaws.com"]
    # Data-key and grant actions are never allowed without the kms:ViaService condition.
    for sid, st in apply.items():
        if sid != "AppKeyViaDynamoDBAndLambda":
            assert not {"kms:CreateGrant", "kms:Encrypt", "kms:Decrypt"} & set(st.get("actions", [])), sid


def test_lambda_timeout_stays_below_http_api_limit():
    doc = parse(TF / "modules" / "qa_service" / "variables.tf")
    var = next(v["timeout_seconds"] for v in doc["variable"] if "timeout_seconds" in v)
    assert var["default"] < 30
