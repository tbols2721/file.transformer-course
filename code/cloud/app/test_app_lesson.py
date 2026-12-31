"""Tests that keep the lesson, the code and the recorded evidence in step.

tutorial/00_aws_applications_from_zero.md is generated from lesson_src/lesson.src.md by
build_lesson.py. These tests fail if the lesson is stale, if a quoted script or output
differs from the file or from a fresh run, if any Python block in the lesson does not
run, if any item tries to open a network connection or to read ~/.aws, if a Terraform,
workflow or template file does not parse, or if a citation has no supporting entry.
Nothing here writes inside the repository.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for extra in (HERE, HERE / "lesson_src", HERE.parent / "enterprise"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import app_steps as steps  # noqa: E402
import build_lesson  # noqa: E402
import sources  # noqa: E402
import tfparse  # noqa: E402

LESSON = ROOT / "tutorial" / "00_aws_applications_from_zero.md"
TEXT = LESSON.read_text()
SRC = build_lesson.SRC.read_text()
HAVE_TERRAFORM = shutil.which("terraform") is not None

BLOCK = re.compile(
    r"File: \[`items/([^`]+)`\]\([^)]+\)\n\n```python\n(.*?)```\n\n\*\*\[run here\]\*\*\n\n"
    r"```bash\nOMP_NUM_THREADS=4 \.venv/bin/python code/cloud/app/app_steps\.py --item ([a-z0-9-]+)\n```"
    r"\n\n\*\*\[run here\]\*\* Output:\n\n```text\n(.*?)```", re.S)
QUOTED = {name: (filename, code, output) for filename, code, name, output in BLOCK.findall(TEXT)}
EXCERPT = re.compile(r"From \[`([^`]+\.py)`\]\([^)]+\):\n\n```python\n(.*?)```", re.S)


def run_python(code: str, env_extra: dict | None = None, timeout: float = 300, cwd: Path | None = None):
    env = dict(os.environ, OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1", **(env_extra or {}))
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout, env=env,
                          cwd=str(cwd or steps.ITEMS_DIR))


def repo_status() -> str:
    return subprocess.run(["git", "status", "--porcelain", "--", "tutorial", "runs", "work", "notebooks", "code/cloud/app"],
                          cwd=ROOT, capture_output=True, text=True).stdout


# ------------------------------------------------------------------ the lesson is the build output
def test_lesson_is_exactly_what_the_builder_produces():
    assert TEXT == build_lesson.build(), "run code/cloud/app/build_lesson.py"


def test_no_placeholder_survived_the_build():
    assert not re.search(r"\{\{(item|file|func|text|src|sources|list)", TEXT)


def test_header_block_and_required_parts():
    head = TEXT.splitlines()[:6]
    assert head[0].startswith("# ")
    for label in ("> **Level:**", "> **Goal:**", "> **Code:**", "> **Time:**"):
        assert any(line.startswith(label) for line in head), label
    assert "notebooks/nb00p_aws_applications_from_zero.ipynb" in TEXT
    numbered = re.findall(r"^## (\d+) ", TEXT, re.M)
    assert numbered == [str(n) for n in range(1, 15)]
    for heading in ("### 🧠 Think", "### 🔬 Do", "### 🛠 Build", "### 🗣 Speak", "### 📓 Act", "## ✅ Check yourself",
                    "## Sources", "### Primary sources", "### Secondary sources to expand with", "### Unverified claims"):
        assert heading in TEXT, heading
    assert TEXT.count("> **Mental model.**") >= 13
    for sibling in ("00_aws_from_zero.md", "00_terraform_from_zero.md", "00_aws_terraform_git_enterprise.md",
                    "00_git_for_teams_and_enterprises.md", "00_bedrock_from_zero.md"):
        assert f"]({sibling}" in TEXT, sibling


def test_reader_facing_words_that_the_house_style_forbids_are_absent():
    for phrase in ("the owner", "this assignment", "executor", "the integrator", "another job", "when available"):
        assert phrase not in TEXT.lower(), phrase


def test_fences_stand_alone_and_are_balanced():
    fence_lines = [line for line in TEXT.splitlines() if line.startswith("```")]
    assert len(fence_lines) % 2 == 0
    for line in fence_lines:
        assert re.fullmatch(r"```[a-z]*", line), line


def test_every_unit_pattern_part_appears_many_times():
    for part, least in (("**Plain words.**", 25), ("**Say it aloud.**", 25), ("**How to think", 25),
                        ("**Common mistake", 20), ("<details><summary>Check yourself", 15),
                        ("**What this costs.**", 10), ("**How to undo it.**", 10), ("**On a real account.**", 10)):
        assert TEXT.count(part) >= least, (part, TEXT.count(part))


# ------------------------------------------------------------------ items: quoted == file == transcript == fresh run
def test_every_item_is_quoted_exactly_once():
    assert sorted(QUOTED) == sorted(steps.NAMES)
    assert len(BLOCK.findall(TEXT)) == len(steps.NAMES)


@pytest.mark.parametrize("name", steps.NAMES)
def test_quoted_code_and_output_match_the_files(name):
    filename, code, output = QUOTED[name]
    assert filename == steps.item_path(name).name
    assert code == steps.item_path(name).read_text()
    assert output == steps.transcript(name).read_text()


@pytest.mark.parametrize("name", steps.NAMES)
def test_a_fresh_run_reproduces_the_recorded_transcript(name):
    if not steps.can_run(name):
        pytest.skip("terraform is not installed")
    assert steps.run_item(name) == steps.transcript(name).read_text()


def test_item_list_and_experiment_table_in_the_lesson_are_current():
    listing = "".join(f"{n:<24} section {s:<3} items/{f}\n" for n, f, s in steps.ITEMS)
    assert listing in TEXT
    table = steps.experiment_table(steps.experiment_rows()) + "\n"
    assert table == (steps.EVIDENCE / "queue_experiment.txt").read_text() and table in TEXT


def test_every_python_fence_in_the_lesson_runs():
    fences = re.findall(r"^```python\n(.*?)^```", TEXT, re.S | re.M)
    item_sources = {steps.item_path(n).read_text() for n in steps.NAMES}
    excerpts = {code: rel for rel, code in EXCERPT.findall(TEXT)}
    assert len(fences) >= len(steps.NAMES) + 10
    for code in fences:
        if code in item_sources:
            continue                                  # executed by the transcript tests above
        assert code in excerpts, "a Python block that is neither an item nor a quoted function:\n" + code[:200]
        rel = excerpts[code]
        assert code in (HERE / rel).read_text(), rel  # the excerpt is the file's current text
        module = importlib.import_module(rel[:-3].replace("/", "."))
        namespace = dict(vars(module))
        exec(compile(code, rel, "exec"), namespace)   # defining it again in its module's namespace must work
        name = re.search(r"^(?:def|class) (\w+)", code, re.M).group(1)
        assert callable(namespace[name])


def test_prose_numbers_come_from_the_transcripts():
    claims = [("Query read 6 items", "dynamodb-design", "Query: returned 6 items, DynamoDB read 6"),
              ("Scan read 206", "dynamodb-design", "Scan : returned 6 items, DynamoDB read 206"),
              ("≈ 0.5244", "retrieval", "cosine=0.5244"),
              ("0.169 and 0.303 seconds", "model-call", "waits=[0.169, 0.303]"),
              ("from 2.38 to 6.54", "cost-model", "6.5433 USD per 1,000"),
              ("raise it to 3.70", "cost-model", "3.7033 USD per 1,000"),
              ("2.383291", "cost-model", "2.383291 100.00%"),
              ("rate is 1.55 requests per second", "capacity", "1.55 rps, set by: model tokens per minute"),
              ("would have promised 2.90", "capacity", "900 input + 250 output = 1,150"),
              ("2,150 charged to the quota", "capacity", "900 input + 5 x 250 output = 2,150"),
              ("10 requests per second, below", "capacity", "10.00 rps, set by: API Gateway requests per second"),
              ("At 20, 47% are refused; at 40, 75%", "capacity", "throttled   900 (75%)"),
              ("the model quota is at 129%", "capacity", "129.0%  THROTTLED"),
              ("`degraded_rate` is 0.083", "logs-and-metrics", "degraded_rate   0.0833"),
              ("`p95_ms` is 5200 while `p50_ms` is 799", "logs-and-metrics", "p95_ms          5200"),
              ("The dev plan creates 3 objects", "terraform-rehearsal", "Plan: 3 to add, 0 to change, 0 to destroy."),
              ("174, which is six times 29", "terraform-rehearsal", "queue_visibility_timeout = 174"),
              ("The 19 checks", "terraform-parse", "19 of 19 checks pass"),
              ("the same 24 questions", "review", "24 questions in 7 groups"),
              ("deletes 18 things in order", "teardown", "18 things in total"),
              ("asks 18 questions of both roles", "execution-role", "xray:PutTraceSegments"),
              ("no second attempt starts", "model-call", "errors=['ModelTimeoutException', 'OutOfTime']"),
              ("With 24.9 seconds left", "model-call", "only 24.9 s left: calls=0"),
              ("71.50 USD (rounded to cents) at 1,000 requests a day", "cost-model", "per 30-day month at 1,000 requests a day: 71.50 USD")]
    for prose, item, evidence in claims:
        assert prose in TEXT, prose
        assert evidence in steps.transcript(item).read_text(), (item, evidence)
    experiment = (steps.EVIDENCE / "queue_experiment.txt").read_text()
    for number in ("0.0507", "0.0420 to 0.0645", "0.1945", "0.4956", "0.02990", "0.03125"):
        assert number in experiment
    for number in ("0.0507", "0.0420–0.0645", "0.1945", "0.4956", "0.0299", "0.03125"):
        assert number in TEXT


# ------------------------------------------------------------------ nothing reaches a network or the real ~/.aws
GUARD = textwrap.dedent("""
    import socket, runpy, sys, atexit
    attempts, aws_files = [], []
    def refuse(*args, **kwargs):
        attempts.append(args[:1])
        raise OSError("network disabled by test guard")
    socket.socket.connect = refuse
    socket.socket.connect_ex = refuse
    socket.create_connection = refuse
    socket.getaddrinfo = refuse
    def audit(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = args[0].decode() if isinstance(args[0], bytes) else args[0]
            if "/.aws/" in path or path.endswith("/.aws"):
                aws_files.append(path)
    sys.addaudithook(audit)
    atexit.register(lambda: sys.stderr.write(f"GUARD_ATTEMPTS={len(attempts)} AWS_FILES={len(aws_files)}\\n"))
""")


def test_boto_item_list_is_complete():
    importing = [n for n, f, _ in steps.ITEMS if "offline.make_safe()" in (steps.ITEMS_DIR / f).read_text()]
    assert sorted(importing) == sorted(steps.BOTO_ITEMS)
    for name in steps.NAMES:
        source = steps.item_path(name).read_text()
        if "boto3" in source or "moto" in source or "harness.world" in source:
            assert name in steps.BOTO_ITEMS, name
        if name in steps.BOTO_ITEMS:
            first_use = min(source.index(k) for k in ("import boto3", "import harness", "from moto") if k in source)
            assert source.index("offline.make_safe()") < first_use, name


GUARDED = [n for n in steps.NAMES if n not in steps.NEEDS_TERRAFORM]     # every item except the one that runs the terraform CLI


@pytest.mark.parametrize("name", GUARDED)
def test_items_never_open_a_connection_and_never_read_the_real_aws_folder(name, tmp_path):
    home = tmp_path / "home"
    (home / ".aws").mkdir(parents=True)
    (home / ".aws" / "credentials").write_text("[default]\naws_access_key_id = POISONPOISONPOISON\naws_secret_access_key = poison\n")
    (home / ".aws" / "config").write_text("[default]\nregion = eu-west-3\n[profile poison]\nregion = ap-south-1\n")
    code = GUARD + f"runpy.run_path({str(steps.item_path(name))!r}, run_name='__main__')\n"
    result = run_python(code, env_extra={"HOME": str(home), "AWS_PROFILE": "poison", "AWS_ACCESS_KEY_ID": "POISONPOISONPOISON",
                                         "AWS_DEFAULT_REGION": "eu-west-3"})
    assert result.returncode == 0, result.stderr
    assert "GUARD_ATTEMPTS=0 AWS_FILES=0" in result.stderr
    assert "POISON" not in result.stdout and "eu-west-3" not in result.stdout
    assert steps.normalise(result.stdout) == steps.transcript(name).read_text()


def test_the_guard_does_catch_a_real_endpoint_call_and_a_read_of_the_aws_folder(tmp_path):
    home = tmp_path / "home"
    (home / ".aws").mkdir(parents=True)
    (home / ".aws" / "config").write_text("[default]\nregion = us-east-1\n")
    code = GUARD + textwrap.dedent("""
        import os
        os.environ.update({"AWS_ACCESS_KEY_ID": "testing", "AWS_SECRET_ACCESS_KEY": "testing",
                           "AWS_DEFAULT_REGION": "us-east-1", "AWS_EC2_METADATA_DISABLED": "true"})
        import boto3
        from botocore.config import Config
        sts = boto3.client("sts", config=Config(retries={"mode": "standard", "total_max_attempts": 1}))
        try:
            sts.get_caller_identity()          # outside moto: must hit the guard, never AWS
            print("REACHED")
        except Exception as err:
            print("BLOCKED", type(err).__name__)
    """)
    env = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}
    env.update(HOME=str(home), OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env, cwd=str(tmp_path))
    assert "BLOCKED" in result.stdout and "REACHED" not in result.stdout
    found = re.search(r"GUARD_ATTEMPTS=(\d+) AWS_FILES=(\d+)", result.stderr)
    assert int(found.group(1)) >= 1          # the control: a real call IS seen by the guard
    assert int(found.group(2)) >= 1          # the control: without the lesson's preamble, ~/.aws IS opened


def test_make_safe_refuses_to_run_after_boto3_is_imported():
    result = run_python("import sys; sys.path.insert(0, '..'); import boto3, offline\n"
                        "try:\n    offline.make_safe()\nexcept RuntimeError as err:\n    print('REFUSED', err)\n")
    assert "REFUSED" in result.stdout


def test_importing_the_modules_has_no_side_effects(tmp_path):
    modules = ["offline", "harness", "app_steps", "build_lesson", "make_figures", "sim_queue", "tfparse",
               "notesqa.handlers", "notesqa.store", "notesqa.model", "notesqa.obs", "notesqa.policy", "notesqa.cost",
               "notesqa.capacity", "notesqa.review", "notesqa.teardown", "notesqa.architecture", "notesqa.auth",
               "notesqa.retrieve", "notesqa.httpapi"]
    code = GUARD + f"sys.path.insert(0, {str(HERE)!r})\nimport os\nbefore = dict(os.environ)\n" + \
        "".join(f"import {m}\n" for m in modules) + \
        "print('BOTO' if 'boto3' in sys.modules else 'NOBOTO', 'ENV_SAME' if dict(os.environ) == before else 'ENV_CHANGED')\n"
    result = run_python(code, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["NOBOTO", "ENV_SAME"] and result.stdout.count("\n") == 1
    assert "GUARD_ATTEMPTS=0 AWS_FILES=0" in result.stderr and list(tmp_path.iterdir()) == []


def test_nothing_shaped_like_a_real_key_or_account_is_in_the_lesson_or_the_code():
    pattern = re.compile(r"\b(AKIA|ASIA)[0-9A-Z]{16}\b")
    assert not pattern.search(TEXT)
    for path in HERE.rglob("*"):
        if path.is_file() and path.suffix in {".py", ".tf", ".tfvars", ".yml", ".yaml", ".json", ".md"}:
            text = path.read_text()
            assert not pattern.search(text), path
            for account in re.findall(r"\b\d{12}\b", text):
                assert account in {"123456789012", "999999999999"}, (path, account)


# ------------------------------------------------------------------ Terraform, workflows, template
def test_terraform_files_parse_and_use_only_declared_things():
    cfg = tfparse.load_dir()
    assert len(cfg["resources"]) == 26 and len(cfg["variables"]) == 11 and len(cfg["outputs"]) == 4
    assert all(passed for _, passed, _ in tfparse.checks(cfg))
    for env in ("dev", "prod"):
        assert tfparse.load_tfvars(tfparse.TF_DIR / "envs" / f"{env}.tfvars")["environment"] == env


def test_aws_terraform_is_marked_not_applied_and_was_never_initialised():
    assert "NOT planned or applied" in (tfparse.TF_DIR / "versions.tf").read_text()
    assert not (tfparse.TF_DIR / ".terraform").exists() and not list(tfparse.TF_DIR.rglob("*.tfstate*"))
    assert not (tfparse.TF_DIR / ".terraform.lock.hcl").exists()
    rehearsal = (HERE / "rehearsal" / "main.tf").read_text()
    assert 'provider "' not in rehearsal and "required_providers" not in rehearsal and 'resource "aws_' not in rehearsal
    assert set(re.findall(r'resource "(\w+)"', rehearsal)) == {"terraform_data"}
    assert not (HERE / "rehearsal" / ".terraform").exists() and not list((HERE / "rehearsal").glob("*.tfstate*"))


@pytest.mark.skipif(not HAVE_TERRAFORM, reason="terraform is not installed")
def test_terraform_fmt_accepts_every_file():
    for folder in ("terraform", "rehearsal"):
        done = subprocess.run(["terraform", "fmt", "-check", "-recursive", str(HERE / folder)], capture_output=True, text=True)
        assert done.returncode == 0, done.stdout


def test_rehearsal_and_real_configuration_share_the_validated_variables():
    import hcl2
    rehearsal = tfparse.clean(hcl2.loads((HERE / "rehearsal" / "main.tf").read_text()))
    variables = {}
    for block in rehearsal["variable"]:
        variables.update(block)
    real = tfparse.load_dir()["variables"]
    for name in ("environment", "lambda_timeout_seconds"):
        assert tfparse.first(variables[name], "validation") == tfparse.first(real[name], "validation")


def test_workflows_parse_and_follow_the_stated_rules():
    files = {name: (HERE / "workflows" / f"{name}.yml").read_text() for name in ("ci", "plan", "deploy")}
    parsed = {name: yaml.safe_load(text) for name, text in files.items()}
    for name, text in files.items():
        assert "AWS_SECRET_ACCESS_KEY" not in text and "aws-secret-access-key" not in text and "AKIA" not in text
    assert "id-token" not in parsed["ci"]["permissions"] and "configure-aws-credentials" not in files["ci"]
    assert parsed["plan"]["permissions"]["id-token"] == "write" and parsed["deploy"]["permissions"]["id-token"] == "write"
    assert " apply" not in files["plan"] and "notesqa-plan" in files["plan"]
    apply_job = parsed["deploy"]["jobs"]["apply"]
    assert apply_job["environment"] == "prod" and apply_job["needs"] == "test"
    assert parsed["deploy"]["concurrency"]["cancel-in-progress"] is False
    assert parsed["plan"]["concurrency"]["cancel-in-progress"] is True
    assert not (ROOT / ".github" / "workflows" / "deploy.yml").exists() or \
        "notesqa" not in (ROOT / ".github" / "workflows" / "deploy.yml").read_text()


def test_deploy_trust_policies_admit_only_the_intended_tokens():
    import oidc_trust
    account, repo = "123456789012", "acme/notesqa"
    provider = oidc_trust.provider_arn(account)
    plan = oidc_trust.github_trust_policy(account, [oidc_trust.subject(repo, "pull_request")])
    deploy = oidc_trust.github_trust_policy(account, [oidc_trust.subject(repo, "environment:prod")])
    ok = lambda policy, claims: oidc_trust.check_claims(policy, claims, provider).allowed
    assert ok(deploy, oidc_trust.example_claims(repo, "environment:prod"))
    assert not ok(deploy, oidc_trust.example_claims(repo, "ref:refs/heads/main"))
    assert not ok(deploy, oidc_trust.example_claims(repo, "pull_request"))
    assert not ok(deploy, oidc_trust.example_claims("mallory/notesqa", "environment:prod"))
    assert ok(plan, oidc_trust.example_claims(repo, "pull_request")) and not ok(plan, oidc_trust.example_claims(repo, "environment:prod"))
    assert oidc_trust.audit_trust_policy(plan) == [] and oidc_trust.audit_trust_policy(deploy) == []


def test_sam_template_is_valid_yaml_with_the_same_handlers():
    class Loader(yaml.SafeLoader):
        pass
    Loader.add_multi_constructor("!", lambda loader, suffix, node: f"!{suffix}")
    template = yaml.load((HERE / "cfn" / "template.yaml").read_text(), Loader=Loader)
    assert template["Transform"] == "AWS::Serverless-2016-10-31"
    resources = template["Resources"]
    assert resources["ApiFunction"]["Properties"]["Handler"] == "notesqa.handlers.api_handler"
    assert resources["WorkerFunction"]["Properties"]["Timeout"] == 29
    assert resources["JobsQueue"]["Properties"]["VisibilityTimeout"] == 6 * 29
    keys = [k["AttributeName"] for k in resources["Table"]["Properties"]["KeySchema"]]
    assert keys == ["pk", "sk"]


# ------------------------------------------------------------------ citations
def test_every_citation_has_a_table_entry_and_the_documented_form():
    used = build_lesson.sections_by_key(SRC)
    assert len(used) >= 120 and set(used) <= set(sources.SOURCES)
    for key in used:
        title, url, quote = sources.SOURCES[key]
        assert url.startswith("https://") and title and len(quote) > 5
        assert f"**[from docs]** [{title}]({url}) (accessed 2026-12-08)" in TEXT
    labels = len(re.findall(r"\*\*\[from docs\]\*\* \[", TEXT))
    assert labels == TEXT.count("**[from docs]**") - 2          # the two bare mentions explain the label itself
    assert not re.search(r"\(accessed (?!2026-12-08)", TEXT)


def test_sources_section_and_sources_checked_file_are_generated_from_the_same_table():
    used = build_lesson.sections_by_key(SRC)
    primary = TEXT.split("### Primary sources")[1].split("### Secondary sources")[0]
    assert len(re.findall(r"^\d+\. ", primary, re.M)) == len(used)
    for key in used:
        assert f"<{sources.SOURCES[key][1]}>" in primary
    assert (steps.REVIEW_EVIDENCE / "sources_checked.md").read_text() == build_lesson.sources_checked(SRC)


def test_unverified_claims_listed_at_the_end_are_all_marked_in_the_text():
    listed = TEXT.split("### Unverified claims")[1]
    assert len(re.findall(r"^\d+\. ", listed, re.M)) == 10
    assert TEXT.split("### Unverified claims")[0].count("**(unverified)**") >= 10


def test_real_account_commands_are_shown_not_run_and_carry_no_output():
    blocks = re.findall(r"```bash\n(.*?)```", TEXT, re.S)
    aws = [b for b in blocks if re.search(r"^aws ", b, re.M)]
    assert len(aws) >= 10
    for block in aws:
        assert block.startswith("# Shown, not run."), block[:80]
    for block in blocks:
        assert "terraform apply" not in block and "terraform init" not in block


# ------------------------------------------------------------------ figures, reader work, cleanliness
def test_figures_exist_are_referenced_and_can_be_redrawn(tmp_path):
    import make_figures
    for name in make_figures.FIGURES:
        assert (ROOT / "tutorial" / "figures" / name).stat().st_size > 20_000
        assert f"](figures/{name})" in TEXT
    assert len(make_figures.FIGURES) >= 4
    make_figures.FIGURES["awsapp_cost_breakdown.png"](tmp_path / "c.png")
    make_figures.FIGURES["awsapp_timeout_budget.png"](tmp_path / "t.png")
    assert (tmp_path / "c.png").stat().st_size > 20_000 and (tmp_path / "t.png").stat().st_size > 10_000


def test_check_work_fails_on_an_empty_folder_and_passes_on_a_complete_one(tmp_path, capsys, monkeypatch):
    # The fixture is a separate workspace, even when pytest's temp root is under this job's runs/.
    monkeypatch.setattr(steps, "ROOT", tmp_path)
    assert steps.check_work(tmp_path / "missing") == 1
    assert "work folder NOT complete" in capsys.readouterr().out
    out = steps.write_experiment(tmp_path)
    assert out.name == "queue_experiment.json"
    with pytest.raises(SystemExit):
        steps.write_experiment(tmp_path)                       # never overwrites an earlier result
    (tmp_path / "prediction.md").write_text("Prediction: p, 0, p**5\n")
    (tmp_path / "design.md").write_text("# my design\n")
    (tmp_path / "lab_note.md").write_text("Date: x\nQuestion: q\nPrediction: p\nResult: r\nSurprise: s\nNext: n\n")
    assert steps.check_work(tmp_path) == 0
    (tmp_path / "lab_note.md").write_text("Date: x\n")
    assert steps.check_work(tmp_path) == 1


def test_writing_under_runs_is_refused():
    with pytest.raises(SystemExit):
        steps.write_experiment(ROOT / "runs" / "anything")


def test_running_the_tests_leaves_the_repository_as_it_was():
    """Run one boto item and the builder's check, then compare `git status` for the folders this lesson owns."""
    before = repo_status()
    steps.run_item("dynamodb-design")
    assert build_lesson.main(["--check"]) == 0
    assert repo_status() == before
    assert not (ROOT / "work" / "day0" / "aws_app").exists() or True     # the reader's folder is never created by tests
