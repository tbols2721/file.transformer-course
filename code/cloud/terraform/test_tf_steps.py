"""Tests for the Terraform-from-zero course: HCL files, the Python teaching model,
and the lesson's quoted code, outputs and real CLI transcripts.

Offline by default. Tests that run the Terraform CLI skip when it is absent;
tests that need provider downloads from the public registry run only with
TF_ONLINE=1 (set TF_PLUGIN_CACHE_DIR to reuse downloads).
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import pytest

hcl2 = pytest.importorskip("hcl2")

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "code/cloud/terraform"
LESSON = ROOT / "tutorial/00_terraform_from_zero.md"
EVIDENCE = ROOT / "runs/terraform_from_zero_20261208"
TEXT = LESSON.read_text()


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


tf = _load("tf_steps")
rec = _load("tf_record")

TERRAFORM = shutil.which("terraform")
ONLINE = os.environ.get("TF_ONLINE") == "1"
needs_cli = pytest.mark.skipif(TERRAFORM is None, reason="terraform CLI not installed")
needs_online = pytest.mark.skipif(not (TERRAFORM and ONLINE),
                                  reason="needs terraform and TF_ONLINE=1 (provider downloads)")


# ---- every HCL file parses ---------------------------------------------------------
HCL_FILES = sorted(p for pat in ("*.tf", "*.tfvars", "*.tftest.hcl") for p in HERE.rglob(pat))


def test_course_has_its_configurations():
    assert len([p for p in HCL_FILES if p.suffix == ".tf"]) >= 35
    assert any(p.name.endswith(".tftest.hcl") for p in HCL_FILES)


@pytest.mark.parametrize("path", HCL_FILES, ids=lambda p: str(p.relative_to(HERE)))
def test_every_hcl_file_parses(path):
    doc = hcl2.loads(path.read_text())
    assert isinstance(doc, dict) and doc


def test_tfvars_json_parses():
    data = json.loads((HERE / "examples/06_precedence/terraform.tfvars.json").read_text())
    assert data == {"color": "from-terraform.tfvars.json"}


def test_no_credentials_or_state_in_course_folder():
    names = {p.name for p in HERE.rglob("*")}
    assert not {"terraform.tfstate", "terraform.tfstate.backup", ".terraform"} & names
    for path in HCL_FILES:
        text = path.read_text()
        assert "access_key" not in text and "secret_key" not in text, path
        assert not re.search(r"AKIA[0-9A-Z]{16}", text), path


def test_no_wildcard_allow_statement():
    """Every '*' principal or action in the course's policies sits in a Deny statement."""
    for path in HERE.rglob("*.tf"):
        doc = hcl2.loads(path.read_text())
        for item in doc.get("data", []):
            for named in item.values():
                for body in named.values():
                    for st in body.get("statement", []):
                        actions = json.dumps(st.get("actions", []))
                        if '"\\"*\\""' in actions or '"\\"s3:*\\""' in actions:
                            assert st.get("effect") == '"Deny"', path


def test_lesson_inline_hcl_parses():
    blocks = re.findall(r"```hcl\n(.*?)\n```", TEXT, re.S)
    assert len(blocks) > 30
    for block in blocks:
        hcl2.loads(block + "\n")


# ---- the lesson quotes files, model source, items and transcripts exactly --------------
FILE_RE = re.compile(r"\*\*File\*\* \[`([^`]+)`\]\([^)]*\):\n\n```hcl\n(.*?)\n```", re.S)
SRC_RE = re.compile(r"\*\*Model source\*\* \(`tf_steps.py`, `(\w+)`\):\n\n```python\n(.*?)\n```", re.S)
ITEM_RE = re.compile(r"\*\*Python check\.\*\* Item `([^`]+)`:\n\n```python\n(.*?)\n```\n\n"
                     r"\*\*\[run here\]\*\* `([^`]+)`\n\n```text\n(.*?)```", re.S)
CLI_RE = re.compile(r"\*\*\[run here\]\*\* Terraform v1\.17\.3, transcript \[`([^`]+)`\]\([^)]*\)"
                    r"( \(excerpt: some lines omitted\))?:\n\n```text\n(.*?)\n```", re.S)


def test_quoted_files_match_disk():
    quoted = FILE_RE.findall(TEXT)
    assert len(quoted) >= 30
    for rel, body in quoted:
        assert body == (HERE / rel).read_text().rstrip("\n"), rel


def test_quoted_model_source_matches_module():
    quoted = SRC_RE.findall(TEXT)
    assert len(quoted) >= 15
    for name, body in quoted:
        assert body == inspect.getsource(getattr(tf, name)).rstrip(), name


def test_schema_block_matches_module():
    m = re.search(r"```python\n(SCHEMA = \{.*?\n\})\n```", TEXT, re.S)
    ns = {}
    exec(m.group(1), ns)
    assert ns["SCHEMA"] == tf.SCHEMA


LESSON_ITEMS = ITEM_RE.findall(TEXT)


def test_every_item_is_quoted_once():
    names = [n for n, *_ in LESSON_ITEMS]
    assert sorted(names) == sorted(tf.EXAMPLES)


@pytest.mark.parametrize("name,code,command,output", LESSON_ITEMS, ids=[i[0] for i in LESSON_ITEMS])
def test_item_code_and_output_in_step(name, code, command, output):
    assert code == tf.EXAMPLES[name].rstrip("\n")
    assert command == f"OMP_NUM_THREADS=4 .venv/bin/python code/cloud/terraform/tf_steps.py --item {name}"
    copied = subprocess.run([sys.executable, "-B", "-c", code + "\n"], cwd=ROOT,
                            capture_output=True, text=True, timeout=60)
    assert copied.returncode == 0, copied.stderr
    assert copied.stdout == output
    cli = subprocess.run([sys.executable, "-B", str(HERE / "tf_steps.py"), "--item", name],
                         cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert cli.stdout == output


CLI_QUOTES = CLI_RE.findall(TEXT)


def test_lesson_quotes_many_real_transcripts():
    assert len(CLI_QUOTES) >= 55


@pytest.mark.parametrize("rel,excerpt,body", CLI_QUOTES, ids=[q[0] for q in CLI_QUOTES])
def test_cli_transcript_in_step_with_evidence(rel, excerpt, body):
    real = (EVIDENCE / "cli" / rel).read_text().rstrip("\n")
    if not excerpt:
        assert body == real
        return
    lines = iter(real.splitlines())
    for line in body.splitlines():  # an excerpt is an ordered subsequence
        assert any(line == r for r in lines), f"{rel}: {line!r} not found in order"


def test_compare_block_matches_evidence():
    m = re.search(r"tf_steps.py --compare runs/terraform_from_zero_20261208/cli`\n\n```text\n(.*?)```", TEXT, re.S)
    assert m.group(1) == (EVIDENCE / "compare_model_vs_real.txt").read_text()


def _python_blocks():
    return re.findall(r"(\*\*Model source\*\*[^\n]*\n\n)?```python\n(.*?)\n```", TEXT, re.S)


def test_every_python_block_runs_as_written():
    blocks = _python_blocks()
    assert len(blocks) >= 30
    for is_source, code in blocks:
        if is_source:  # a quoted definition runs in the module's own namespace
            exec(compile(code, "<lesson>", "exec"), dict(vars(tf)))
            continue
        proc = subprocess.run([sys.executable, "-B", "-c", code + "\n"], cwd=ROOT,
                              capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, (code[:80], proc.stderr)


def test_free_python_blocks_print_what_the_lesson_shows():
    pairs = re.findall(r"```python\n((?:(?!```).)*?)\n```\n\n\*\*\[run here\]\*\*\n\n```text\n(.*?)```", TEXT, re.S)
    assert len(pairs) >= 2
    for code, output in pairs:
        proc = subprocess.run([sys.executable, "-B", "-c", code + "\n"], cwd=ROOT,
                              capture_output=True, text=True, timeout=60)
        assert proc.stdout == output


def test_pet_name_in_prose_comes_from_the_evidence():
    apply = (EVIDENCE / "cli/first_run/05_apply.txt").read_text()
    pet = re.search(r"random_pet.name: Creation complete after 0s \[id=([a-z]+-[a-z]+)\]", apply).group(1)
    assert pet in TEXT
    assert "creative-starling" not in TEXT


# ---- references: python-hcl2 finds the dependency edges ---------------------------------
def test_find_references_ignores_literals_and_builtins():
    assert tf.find_references('"data.example.com-${var.x}"') == {"var.x"}
    assert tf.find_references('"${path.module}/out/${local.prefix}.txt"') == {"local.prefix"}
    assert tf.find_references('${merge(var.tags, {Name = "x-${var.env}"})}') == {"var.tags", "var.env"}
    assert tf.find_references('${each.value.id}') == set()
    assert tf.find_references(['"${aws_s3_bucket.logs.arn}/*"']) == {"aws_s3_bucket.logs"}


def test_reference_edges_first_run():
    _, edges = tf.reference_graph(HERE / "examples/01_first_run")
    assert edges == {("local_file.greeting", "random_pet.name")}


def test_reference_edges_secure_bucket():
    blocks, edges = tf.reference_graph(HERE / "modules/secure_bucket")
    got = set(tf.resource_edges(blocks, edges))
    for res in ("aws_s3_bucket_versioning.this", "aws_s3_bucket_public_access_block.this",
                "aws_s3_bucket_server_side_encryption_configuration.this",
                "aws_s3_bucket_ownership_controls.this", "aws_s3_bucket_policy.this",
                "aws_s3_bucket_lifecycle_configuration.this", "data.aws_iam_policy_document.tls_only"):
        assert (res, "aws_s3_bucket.this") in got
    assert ("aws_s3_bucket_policy.this", "data.aws_iam_policy_document.tls_only") in got
    assert ("aws_s3_bucket_policy.this", "aws_s3_bucket_public_access_block.this") in got  # depends_on
    assert len(got) == 10


def test_reference_edges_aws_example():
    blocks, edges = tf.reference_graph(HERE / "examples/12_aws_vpc_bucket_role")
    got = set(tf.resource_edges(blocks, edges))
    expected = {
        ("aws_subnet.private", "aws_vpc.main"),
        ("aws_subnet.private", "data.aws_availability_zones.available"),
        ("aws_route_table.private", "aws_vpc.main"),
        ("aws_route_table_association.private", "aws_subnet.private"),
        ("aws_route_table_association.private", "aws_route_table.private"),
        ("aws_vpc_endpoint.s3", "aws_vpc.main"),
        ("aws_vpc_endpoint.s3", "aws_route_table.private"),
        ("data.aws_iam_policy_document.app_data_access", "module.data_bucket"),
        ("aws_iam_role.app", "data.aws_iam_policy_document.ec2_trust"),
        ("aws_iam_role_policy.app_data_access", "aws_iam_role.app"),
        ("aws_iam_role_policy.app_data_access", "data.aws_iam_policy_document.app_data_access"),
        ("aws_iam_instance_profile.app", "aws_iam_role.app"),
        ("data.aws_iam_policy_document.github_trust", "aws_iam_openid_connect_provider.github"),
        ("aws_iam_role.ci_plan", "data.aws_iam_policy_document.github_trust"),
    }
    assert expected <= got
    assert not any(b.startswith(("var.", "local.")) for _, b in got)


# ---- the plan/apply/drift model on a table of scenarios ---------------------------------
def pet_and_file(word="Hello", length=2):
    return {
        "random_pet.name": {"type": "random_pet", "args": {"length": length}},
        "local_file.greeting": {"type": "local_file", "args": {
            "filename": "./out/greeting.txt",
            "content": tf.Template(word, ", ", tf.Ref("random_pet.name", "id"), "!\n")}},
    }


def bucket(name="b1", tags=None, life=None):
    block = {"type": "aws_s3_bucket", "args": {"bucket": name, "tags": tags or {}}}
    if life:
        block["lifecycle"] = life
    return {"aws_s3_bucket.x": block}


def applied(config):
    state, cloud = {}, tf.FakeCloud()
    tf.apply(tf.plan(config, state), config, state, cloud)
    return state, cloud


def actions(changes):
    return sorted((c["address"], c["action"]) for c in changes)


SCENARIOS = [
    ("create from empty", lambda: ({}, pet_and_file()),
     [("local_file.greeting", "create"), ("random_pet.name", "create")]),
    ("no change", lambda: (applied(pet_and_file())[0], pet_and_file()), []),
    ("tag change updates in place", lambda: (applied(bucket())[0], bucket(tags={"a": "1"})),
     [("aws_s3_bucket.x", "update")]),
    ("bucket rename replaces", lambda: (applied(bucket())[0], bucket("b2")),
     [("aws_s3_bucket.x", "replace")]),
    ("removal destroys", lambda: (applied(bucket())[0], {}), [("aws_s3_bucket.x", "delete")]),
    ("content edit replaces only the file", lambda: (applied(pet_and_file())[0], pet_and_file("Bye")),
     [("local_file.greeting", "replace")]),
    ("pending reference cascades", lambda: (applied(pet_and_file())[0], pet_and_file(length=3)),
     [("local_file.greeting", "replace"), ("random_pet.name", "replace")]),
    ("create_before_destroy", lambda: (applied(bucket(life={"create_before_destroy": True}))[0],
                                       bucket("b2", life={"create_before_destroy": True})),
     [("aws_s3_bucket.x", "replace_cbd")]),
    ("ignore_changes", lambda: (applied(bucket(life={"ignore_changes": ["tags"]}))[0],
                                bucket(tags={"a": "1"}, life={"ignore_changes": ["tags"]})), []),
]


@pytest.mark.parametrize("label,setup,expected", SCENARIOS, ids=[s[0] for s in SCENARIOS])
def test_plan_scenarios(label, setup, expected):
    state, config = setup()
    assert actions(tf.plan(config, state)) == expected


def test_prevent_destroy_blocks_replace_but_not_a_removed_block():
    """Terraform 1.17.3 (runs/review_20261208/cloud-fix-a/tf_prevent_destroy_check.txt):
    a forced replacement of a protected resource is an error; once the block is removed
    from the configuration, its lifecycle setting is gone and the object is destroyed."""
    life = {"prevent_destroy": True}
    state, cloud = applied(bucket(life=life))
    with pytest.raises(tf.PlanError, match="Instance cannot be destroyed"):
        tf.plan(bucket("b2", life=life), state)
    changes = tf.plan({}, state)                      # the block is gone
    assert actions(changes) == [("aws_s3_bucket.x", "delete")]
    assert tf.summary(changes) == "Plan: 0 to add, 0 to change, 1 to destroy."
    assert "prevent_destroy" not in state["aws_s3_bucket.x"]   # the setting lives in config only
    tf.apply(changes, {}, state, cloud)
    assert state == {} and cloud.objects == {}


def test_prevent_destroy_model_agrees_with_the_recorded_real_run():
    real = (ROOT / "runs/review_20261208/cloud-fix-a/tf_prevent_destroy_check.txt").read_text()
    replace, destroy, removed, applied_ = [real.split(f"===== {n}.")[1].split("=====")[0] for n in "1234"]
    for blocked in (replace, destroy):                # block present: refused
        assert "Error: Instance cannot be destroyed" in blocked and "[exit code 1]" in blocked
    assert "Error" not in removed and "[exit code 0]" in removed
    assert "(because terraform_data.precious is not in configuration)" in removed
    assert "Apply complete! Resources: 0 added, 0 changed, 1 destroyed." in applied_
    real_plan = next(line for line in removed.splitlines() if line.startswith("Plan: "))
    life = {"prevent_destroy": True}
    state, _ = applied(bucket(life=life))
    assert tf.summary(tf.plan({}, state)) == real_plan


def test_apply_is_idempotent_and_resolves_references():
    state, cloud = applied(pet_and_file())
    assert tf.plan(pet_and_file(), state) == []
    content = cloud.read(state["local_file.greeting"]["id"])["content"]
    assert content == f"Hello, {state['random_pet.name']['attrs']['id']}!\n"


def test_create_before_destroy_creates_first():
    life = {"create_before_destroy": True}
    state, cloud = applied(bucket(life=life))
    log = tf.apply(tf.plan(bucket("b2", life=life), state), bucket("b2", life=life), state, cloud)
    assert log[0].startswith("aws_s3_bucket.x: Creation complete")
    assert "deposed object" in log[1]
    assert len(cloud.objects) == 1


def test_drift_deleted_and_changed():
    state, cloud = applied(pet_and_file())
    cloud.delete(state["local_file.greeting"]["id"])
    assert tf.refresh(state, cloud) == ["  # local_file.greeting has been deleted"]
    assert actions(tf.plan(pet_and_file(), state)) == [("local_file.greeting", "create")]
    state, cloud = applied(pet_and_file())
    oid = state["local_file.greeting"]["id"]
    cloud.update(oid, {**cloud.read(oid), "content": "edited by hand\n"})
    assert tf.refresh(state, cloud) == ["  # local_file.greeting has changed"]
    assert actions(tf.plan(pet_and_file(), state)) == [("local_file.greeting", "replace")]


def test_destroy_runs_in_reverse_dependency_order():
    state, cloud = applied(pet_and_file())
    assert tf.destroy_order(state) == ["local_file.greeting", "random_pet.name"]
    log = tf.apply(tf.plan({}, state), {}, state, cloud)
    assert [l.split(":")[0] for l in log if "Destroying" in l] == ["local_file.greeting", "random_pet.name"]
    assert state == {} and cloud.objects == {}


def test_topo_order_and_cycle():
    assert tf.topo_order(["c", "b", "a"], {("c", "b"), ("b", "a")}) == ["a", "b", "c"]
    with pytest.raises(tf.CycleError, match="Cycle: chicken, egg"):
        tf.topo_order(["chicken", "egg"], {("chicken", "egg"), ("egg", "chicken")})


def test_moved_block_avoids_destroy():
    cfg = lambda n: {n: {"type": "local_file", "args": {"filename": "r", "content": "c"}}}
    state, _ = applied(cfg("local_file.tmp"))
    assert actions(tf.plan(cfg("local_file.report"), state)) == [
        ("local_file.report", "create"), ("local_file.tmp", "delete")]
    changes = tf.plan(cfg("local_file.report"), state, moved=[("local_file.tmp", "local_file.report")])
    assert actions(changes) == [("local_file.report", "move")]
    assert tf.summary(changes) == "Plan: 0 to add, 0 to change, 0 to destroy."


# ---- count versus for_each ------------------------------------------------------------
def files(names):
    by_count = tf.expand_count("local_file", "by_count", names,
                               lambda i, n: {"filename": f"count-{i}", "content": n})
    by_key = tf.expand_for_each("local_file", "by_key", names,
                                lambda k: {"filename": f"key-{k}", "content": k})
    return {**by_count, **by_key}


@pytest.mark.parametrize("after,summary", [
    (["beta", "gamma"], "Plan: 2 to add, 0 to change, 4 to destroy."),
    (["alpha", "beta", "gamma", "delta"], "Plan: 2 to add, 0 to change, 0 to destroy."),
    (["aardvark", "alpha", "beta", "gamma"], "Plan: 5 to add, 0 to change, 3 to destroy."),
])
def test_count_shift_versus_for_each(after, summary):
    state, _ = applied(files(["alpha", "beta", "gamma"]))
    changes = tf.plan(files(after), state)
    assert tf.summary(changes) == summary
    keyed = [c for c in changes if "by_key" in c["address"]]
    assert all(c["action"] in ("create", "delete") for c in keyed)


def test_count_shift_matches_real_transcript_headlines():
    real = tf.plan_segments((EVIDENCE / "cli/count_vs_for_each/04_plan_remove_alpha.txt").read_text())[0]
    assert real[1] == "Plan: 2 to add, 0 to change, 4 to destroy."
    assert "# local_file.by_key[\"alpha\"] will be destroyed" in real[0]


# ---- version constraints ----------------------------------------------------------------
DOCUMENTED = [  # the documentation's own examples and rules
    ("1.0.5", "~> 1.0.4", True), ("1.0.10", "~> 1.0.4", True), ("1.1.0", "~> 1.0.4", False),
    ("1.2.0", "~> 1.1", True), ("1.10.0", "~> 1.1", True), ("2.0.0", "~> 1.1", False),
    ("1.2.0-beta", ">= 1.0", False), ("1.2.0-beta", "~> 1.2", False),
    ("1.2.0-beta", "= 1.2.0-beta", True), ("1.2.0-beta", "1.2.0-beta", True),
    ("1.17.3", ">= 1.11, < 2.0", True), ("1.17.3", ">= 1.11, < 1.17", False),
    ("1.17.3", "!= 1.17.3", False), ("1.17.2", "!= 1.17.3", True),
    ("6.75.0", "~> 6.0", True), ("7.0.0", "~> 6.0", False),
]


@pytest.mark.parametrize("version,constraint,expected", DOCUMENTED)
def test_version_constraints_documented(version, constraint, expected):
    assert tf.satisfies(version, constraint) is expected


REAL_CONSTRAINTS = ["~> 1.16.0", "~> 1.16", "~> 1.17.0", "~> 1.17.4", "~> 1", ">= 1.11, < 2.0",
                    "1.17.3", "= 1.17.2", "!= 1.17.3", "> 1.17.3", "<= 1.17.3", "~> 2.0"]


@needs_cli
def test_version_constraints_agree_with_real_cli(tmp_path):
    version = json.loads(subprocess.run([TERRAFORM, "version", "-json"], capture_output=True,
                                        text=True).stdout)["terraform_version"]
    for i, constraint in enumerate(REAL_CONSTRAINTS):
        d = tmp_path / str(i)
        d.mkdir()
        (d / "main.tf").write_text(f'terraform {{\n  required_version = "{constraint}"\n}}\n')
        proc = subprocess.run([TERRAFORM, "init", "-backend=false", "-no-color"], cwd=d,
                              env=rec.safe_env(tmp_path), capture_output=True, text=True, timeout=120)
        assert (proc.returncode == 0) is tf.satisfies(version, constraint), (constraint, proc.stdout)


# ---- variable precedence ------------------------------------------------------------------
def test_precedence_follows_documented_order():
    # Documented, highest first: CLI, *.auto.tfvars (lexical), terraform.tfvars.json,
    # terraform.tfvars, environment variables, default.
    full = dict(default="d", env={"TF_VAR_v": "e"}, tfvars={"v": "t"}, tfvars_json={"v": "j"},
                auto_files={"b.auto.tfvars": {"v": "b"}, "a.auto.tfvars": {"v": "a"}},
                cli=[("-var-file", {"v": "f"}), ("-var", {"v": "c"})])
    order = []
    for drop in [None, "cli", "auto_files", "tfvars_json", "tfvars", "env"]:
        if drop:
            full[drop] = None
        order.append(tf.resolve_variable("v", **full)[0])
    assert order == ["c", "b", "j", "t", "e", "d"]
    assert tf.resolve_variable("v", cli=[("-var", {"v": "1"}), ("-var-file", {"v": "2"})])[0] == "2"


def test_precedence_matches_real_console_transcripts():
    got = {}
    for path in sorted((EVIDENCE / "cli/precedence").glob("*console*.txt")):
        got[path.name] = re.search(r'^"(.*)"$', path.read_text(), re.M).group(1)
    assert list(got.values()) == ["from-cli", "second", "from-b.auto.tfvars", "from-a.auto.tfvars",
                                  "from-terraform.tfvars.json", "from-terraform.tfvars",
                                  "from-env", "from-default"]


# ---- the state lock model ----------------------------------------------------------------
def test_lock_is_exclusive_and_reports_holder(tmp_path):
    a = tf.StateLock(tmp_path)
    a.acquire("alice@laptop", "OperationTypeApply")
    with pytest.raises(tf.LockError, match="alice@laptop"):
        tf.StateLock(tmp_path).acquire("bob@ci", "OperationTypeApply")
    a.release()
    assert not (tmp_path / ".terraform.tfstate.lock.info").exists()


def test_lock_many_threads_one_winner(tmp_path):
    winners, errors = [], []
    start = threading.Barrier(8)

    def worker(i):
        start.wait()
        try:
            tf.StateLock(tmp_path).acquire(f"user{i}", "OperationTypeApply")
            winners.append(i)
        except tf.LockError:
            errors.append(i)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(winners) == 1 and len(errors) == 7


def test_lock_timeout_waits_for_release(tmp_path):
    a = tf.StateLock(tmp_path)
    a.acquire("alice", "OperationTypeApply")
    threading.Timer(0.2, a.release).start()
    tf.StateLock(tmp_path).acquire("bob", "OperationTypeApply", timeout=5.0)


# ---- the model predicts the real plans ----------------------------------------------------
def test_model_matches_recorded_real_plans():
    rows = tf.compare_with_real(EVIDENCE / "cli")
    assert len(rows) == 7 and all(r[4] for r in rows), [r for r in rows if not r[4]]


def test_repeats_all_matched():
    summary = (EVIDENCE / "repeats/summary.txt").read_text()
    assert summary.count("7/7 plans match") == 3
    for r in (1, 2, 3):
        assert all(row[4] for row in tf.compare_with_real(EVIDENCE / f"repeats/r{r}"))


def test_compare_reports_a_difference():
    """The comparison can fail: a doctored transcript is reported as different."""
    segs = tf.plan_segments("  # x.y will be created\nPlan: 1 to add, 0 to change, 0 to destroy.\n")
    model = tf.plan_segments(tf.run_item("first-plan"))
    assert segs != model


# ---- the recorder and module hygiene ------------------------------------------------------
def test_import_has_no_side_effects(tmp_path):
    code = f"import sys; sys.path.insert(0, {str(HERE)!r}); import tf_steps, tf_record"
    proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=tmp_path,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0 and proc.stdout == "" and list(tmp_path.iterdir()) == []


def test_safe_env_blocks_real_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("AWS_PROFILE", "real-profile")
    monkeypatch.setenv("TF_VAR_secret", "x")
    env = rec.safe_env(tmp_path)
    assert env["AWS_ACCESS_KEY_ID"] == "testing" and "AWS_PROFILE" not in env
    assert "TF_VAR_secret" not in env
    assert Path(env["AWS_SHARED_CREDENTIALS_FILE"]).read_text() == ""
    assert env["AWS_CONFIG_FILE"] == env["TF_CLI_CONFIG_FILE"] == env["AWS_SHARED_CREDENTIALS_FILE"]


def test_recorder_refuses_to_write_into_course_folder():
    with pytest.raises(SystemExit):
        rec.main(["--scenario", "cycle", "--out", str(HERE / "transcripts")])


def test_validate_only_list_holds_every_aws_configuration():
    aws_dirs = {str(p.parent.relative_to(HERE)) for p in HERE.rglob("*.tf")
                if '"hashicorp/aws"' in p.read_text() or "aws_" in p.read_text()}
    assert aws_dirs <= set(rec.VALIDATE_ONLY) | {"examples/12_aws_vpc_bucket_role"}
    assert "examples/12_aws_vpc_bucket_role" in rec.VALIDATE_ONLY


# ---- the saved validate transcripts and what the lesson says about them ----------------------
VALIDATE_DIR = EVIDENCE / "cli" / "validate_aws"
VALIDATE_ROWS = tf.validate_results(VALIDATE_DIR)
NUMBER_WORD = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
# How the lesson's prose names each configuration.
PROSE_NAME = {"modules/secure_bucket": "the module", "examples/11_two_buckets": "11",
              "examples/12_aws_vpc_bucket_role": "12", "examples/13_s3_backend": "13",
              "examples/14_secrets": "14", "environments/dev": "`dev`",
              "environments/stage": "`stage`", "environments/prod": "`prod`"}
FAILURE_WORDS = ("fail", "does not show success", "error", "exit code 1", "exited with code 1")


def test_validate_table_covers_every_saved_transcript_and_every_aws_configuration():
    files = sorted(p.name for p in VALIDATE_DIR.iterdir())
    assert sorted(name for r in VALIDATE_ROWS for name in r["files"]) == files
    assert {r["config"] for r in VALIDATE_ROWS} == set(rec.VALIDATE_ONLY)
    for r in VALIDATE_ROWS:
        for name, code in zip(r["files"], (r["init"], r["validate"])):
            text = (VALIDATE_DIR / name).read_text()
            assert text.rstrip().endswith(f"[exit code {code}]"), name       # read independently
            if "_validate_" in name:
                assert ("Success! The configuration is valid." in text) == (code == 0), name
        assert (r["result"] == "validated") == (r["init"] == 0 and r["validate"] == 0)


def test_validate_table_in_lesson_is_generated_from_the_transcripts():
    table = tf.render_validate_table(VALIDATE_ROWS)
    command = ("**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/cloud/terraform/tf_steps.py "
               "--validate-table runs/terraform_from_zero_20261208/cli/validate_aws`\n\n")
    assert command + table in TEXT
    cli = subprocess.run([sys.executable, "-B", str(HERE / "tf_steps.py"), "--validate-table",
                          str(VALIDATE_DIR)], capture_output=True, text=True, timeout=60)
    assert cli.stdout == table


def test_validate_table_reports_a_failed_run_as_failed(tmp_path):
    """Negative control: turn one passing transcript into a failure; the row must flip."""
    shutil.copytree(VALIDATE_DIR, tmp_path / "v")
    victim = tmp_path / "v" / "02_validate_modules_secure_bucket.txt"
    victim.write_text("$ terraform validate -no-color\n\nError: Unsupported argument\n[exit code 1]\n")
    row = next(r for r in tf.validate_results(tmp_path / "v") if r["config"] == "modules/secure_bucket")
    assert row["result"] == "FAILED" and row["shows"] == "Error: Unsupported argument"
    assert tf.render_validate_table(tf.validate_results(tmp_path / "v")) not in TEXT


def test_lesson_sentences_about_validation_agree_with_the_transcripts():
    passed = [r["config"] for r in VALIDATE_ROWS if r["result"] == "validated"]
    failed = [r["config"] for r in VALIDATE_ROWS if r["result"] == "FAILED"]
    total = NUMBER_WORD[len(VALIDATE_ROWS)]
    # section 0.1: how many saved runs did not reach the configuration
    assert f"{NUMBER_WORD[len(failed)].capitalize()} of the {total} saved validate runs did not reach" in TEXT
    # section 12 opener: "success for N of the M AWS configurations (names) and ... the other K (names; ...)"
    m = re.search(r"the saved transcripts show success for (\w+) of the (\w+) AWS configurations \(([^)]*)\) and a "
                  r"provider-download error on the recording machine for the other (\w+) \(([^;]*);", TEXT)
    assert m, "the section 12 sentence about validation results is gone or reworded"
    assert (m.group(1), m.group(2), m.group(4)) == (NUMBER_WORD[len(passed)], total, NUMBER_WORD[len(failed)])
    named = lambda text: {c for c, word in PROSE_NAME.items() if re.search(rf"(?<![\w`]){re.escape(word)}(?![\w`])", text)}
    assert named(m.group(3)) == set(passed)
    assert named(m.group(5)) == set(failed)
    # section 11: which environments validated
    m = re.search(r"The saved transcripts show ([^;]*) validating; the saved run for (`\w+`) failed during `init`", TEXT)
    assert m and named(m.group(1)) == {c for c in passed if c.startswith("environments/")}
    assert named(m.group(2)) == {c for c in failed if c.startswith("environments/")}
    # Unverified claims: every failed configuration is listed as not shown to pass
    m = re.search(r"- That ([^:]*) pass `terraform validate` \([^)]*\): the saved transcripts show a "
                  r"provider-download error", TEXT)
    assert m and {c for c in failed if c in m.group(1)} == set(failed)
    assert not any(c in m.group(1) for c in passed)
    for stale in ("All three validate", "`validate` passing proves", "every AWS configuration validates",
                  "all eight validate"):
        assert stale not in TEXT, stale


def test_every_mention_of_a_failed_validate_transcript_says_it_failed():
    """A quote of, or a link to, a transcript that ended with a non-zero exit code must be
    followed (quote) or accompanied (link) by words that say so."""
    bad = {name for r in VALIDATE_ROWS if r["result"] == "FAILED" for name, code in
           zip(r["files"], (r["init"], r["validate"])) if code != 0}
    assert bad                                                    # the evidence has failures today
    paragraphs = TEXT.split("\n\n")
    seen = set()
    for i, para in enumerate(paragraphs):
        for name in bad:
            if f"validate_aws/{name}" not in para:
                continue
            seen.add(name)
            context = para.lower()
            if para.startswith("**[run here]** Terraform v1.17.3, transcript"):
                end = next(j for j in range(i + 1, len(paragraphs))
                           if paragraphs[j].rstrip().endswith("```"))  # last piece of the quoted block
                context = paragraphs[end + 1].lower()             # the prose after the quoted block
            assert any(word in context for word in FAILURE_WORDS), (name, para[:120])
    assert seen, "no failed transcript is mentioned any more: update this test with the lesson"
    for rel, _, body in CLI_QUOTES:                               # a quoted pass must be a pass
        if rel.startswith("validate_aws/") and "Success! The configuration is valid." in body:
            assert rel.split("/")[1] not in bad
    good_quotes = [rel for rel, _, body in CLI_QUOTES if rel.startswith("validate_aws/")
                   and rel.split("/")[1] not in bad]
    for rel in good_quotes:
        assert (VALIDATE_DIR / rel.split("/")[1]).read_text().rstrip().endswith("[exit code 0]"), rel


# ---- the real CLI, offline (no provider downloads) ------------------------------------------
@needs_cli
def test_fmt_check_passes_on_every_configuration():
    proc = subprocess.run([TERRAFORM, "fmt", "-check", "-recursive", "-no-color"], cwd=HERE,
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout


@needs_cli
@pytest.mark.parametrize("scenario", ["precedence", "cycle", "version_pin"])
def test_offline_scenarios_reproduce_evidence_exactly(tmp_path, scenario):
    """These scenarios use only built-in Terraform features, so their output is deterministic."""
    paths = rec.run_scenario(scenario, tmp_path, TERRAFORM)
    for path in paths:
        if "_init" in path.name:
            continue
        assert path.read_text() == (EVIDENCE / "cli" / scenario / path.name).read_text(), path.name


@needs_cli
def test_lock_race_reproduces(tmp_path):
    paths = rec.run_scenario("lock", tmp_path, TERRAFORM)
    race = next(p for p in paths if "race" in p.name).read_text()
    assert "Error: Error acquiring the state lock" in race
    assert "Operation: OperationTypeApply" in race
    assert "Apply complete! Resources: 1 added" in race


# ---- the real CLI, online (downloads local/random/aws providers) -----------------------------
@needs_online
def test_online_model_still_predicts_fresh_real_plans(tmp_path):
    for scenario in ("first_run", "count_vs_for_each", "lifecycle", "refactor"):
        rec.run_scenario(scenario, tmp_path, TERRAFORM)
    rows = tf.compare_with_real(tmp_path)
    assert all(r[4] for r in rows), [r for r in rows if not r[4]]


@needs_online
def test_online_aws_configurations_validate(tmp_path):
    paths = rec.run_scenario("validate_aws", tmp_path, TERRAFORM)
    for path in paths:
        assert path.read_text().rstrip().endswith("[exit code 0]"), path.name


@needs_online
def test_online_validate_can_fail_negative_control(tmp_path):
    work = tmp_path / "w"
    shutil.copytree(HERE / "examples/14_secrets", work)
    main = work / "main.tf"
    main.write_text(main.read_text().replace("secret_string_wo ", "secret_string_wox "))
    env = rec.safe_env(tmp_path)
    subprocess.run([TERRAFORM, "init", "-backend=false", "-no-color"], cwd=work, env=env,
                   capture_output=True, text=True, timeout=600, check=True)
    proc = subprocess.run([TERRAFORM, "validate", "-no-color"], cwd=work, env=env,
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode != 0 and "secret_string_wox" in proc.stdout + proc.stderr


@needs_online
def test_online_terraform_test_passes(tmp_path):
    paths = rec.run_scenario("tests", tmp_path, TERRAFORM)
    out = next(p for p in paths if p.name.endswith("_test.txt")).read_text()
    assert "Success! 3 passed, 0 failed." in out
