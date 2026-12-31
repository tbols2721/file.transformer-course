"""Tests for the "AWS from zero" Day 0 course (tutorial/00_aws_from_zero.md).

They keep the lesson's quoted scripts and transcripts identical to the item files
and to fresh runs, check the ARN parser, the policy evaluator, the CIDR arithmetic,
the Lambda handler and the cost estimator against independent tables, and prove
that no item can reach a real AWS endpoint or read the real ~/.aws directory.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import ipaddress
import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LESSON = ROOT / "tutorial" / "00_aws_from_zero.md"
EVIDENCE = ROOT / "runs" / "aws_from_zero_20261208"
TEXT = LESSON.read_text()

spec = importlib.util.spec_from_file_location("aws_steps", HERE / "aws_steps.py")
steps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(steps)

BLOCK = re.compile(
    r"File: \[`items/([^`]+)`\]\([^)]+\)\n\n```python\n(.*?)```\n\n\*\*\[run here\]\*\*\n\n"
    r"```bash\nOMP_NUM_THREADS=4 \.venv/bin/python code/cloud/aws/aws_steps\.py --item ([a-z0-9-]+)\n```"
    r"\n\n\*\*\[run here\]\*\* Output:\n\n```text\n(.*?)```", re.S)
QUOTED = {name: (filename, code, output) for filename, code, name, output in BLOCK.findall(TEXT)}
BOTO_ITEMS = [n for n, f, _ in steps.ITEMS if "import boto3" in (steps.ITEMS_DIR / f).read_text()]


def run_python(code: str, env_extra: dict | None = None, timeout: float = 120) -> subprocess.CompletedProcess:
    env = dict(os.environ, OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1", **(env_extra or {}))
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          timeout=timeout, env=env, cwd=str(steps.ITEMS_DIR))


def load_item(name: str) -> dict:
    """Execute a pure-Python item and return its namespace (its prints are discarded)."""
    namespace: dict = {"__name__": "item"}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(steps.item_path(name).read_text(), name, "exec"), namespace)
    return namespace


# --------------------------------------------------------------- transcripts
def test_every_item_is_quoted_once_in_order():
    # The lesson may teach items in a different order from the file numbers (2.2 before 2.3).
    assert sorted(QUOTED) == sorted(steps.NAMES)
    assert len(BLOCK.findall(TEXT)) == len(steps.NAMES)


@pytest.mark.parametrize("name", steps.NAMES)
def test_quoted_code_and_output_match_item_and_fresh_run(name):
    filename, code, output = QUOTED[name]
    path = steps.item_path(name)
    assert filename == path.name
    assert code == path.read_text(), "the lesson's code differs from the item file"
    saved = steps.transcript_path(name).read_text()
    assert output == saved, "the lesson's output differs from the saved transcript"
    fresh = steps.run_item(name)
    assert steps.normalise(fresh) == steps.normalise(saved)


def test_every_python_fence_in_the_lesson_runs():
    fences = re.findall(r"^```python\n(.*?)^```", TEXT, re.S | re.M)
    item_sources = {steps.item_path(n).read_text() for n in steps.NAMES}
    assert fences
    for code in fences:
        if code in item_sources:
            continue          # already executed by the transcript test
        result = run_python(code)
        assert result.returncode == 0, result.stderr


def test_boto_items_start_with_the_safety_preamble_before_boto3():
    for name in BOTO_ITEMS:
        source = steps.item_path(name).read_text()
        before = source.split("import boto3")[0]
        for needle in ['"AWS_ACCESS_KEY_ID": "testing"', '"AWS_SECRET_ACCESS_KEY": "testing"',
                       '"AWS_CONFIG_FILE": EMPTY', '"AWS_SHARED_CREDENTIALS_FILE": EMPTY',
                       '"AWS_EC2_METADATA_DISABLED": "true"', 'os.environ.pop("AWS_PROFILE", None)']:
            assert needle in before, (name, needle)
        assert "mock_aws(" in source, name


def test_no_item_contains_something_shaped_like_a_real_key():
    pattern = re.compile(r"\b(AKIA|ASIA)[0-9A-Z]{16}\b")
    for name in steps.NAMES:
        source = steps.item_path(name).read_text()
        assert not pattern.search(source), name
    assert not pattern.search(TEXT.replace("AKIAIOSFODNN7EXAMPLE", ""))


def test_error_gallery_lines_quoted_in_the_lesson_are_real():
    gallery = subprocess.run([sys.executable, str(HERE / "mock_error_gallery.py")], capture_output=True,
                             text=True, timeout=120, env=dict(os.environ, OMP_NUM_THREADS="4"))
    assert gallery.returncode == 0, gallery.stderr
    saved = (EVIDENCE / "mock_error_gallery.txt").read_text()
    assert steps.normalise(gallery.stdout) == steps.normalise(saved)
    for message in ["Cannot delete entity, must delete policies first.",
                    "The bucket you tried to delete is not empty",
                    "has dependencies and cannot be deleted.",
                    "The CIDR '10.0.0.0/8' is invalid.",
                    "The specified queue does not exist.",
                    "Requested resource not found",
                    "The role defined for the function cannot be assumed by Lambda.",
                    "The specified log group does not exist.",
                    "Principal inside an identity-based policy: accepted by the mock (no error)"]:
        assert message in saved and message in TEXT, message


# ------------------------------------------------------------------ no network
GUARD = textwrap.dedent("""
    import socket, runpy, sys
    attempts = []
    def refuse(*args, **kwargs):
        attempts.append(args[:1])
        raise OSError("network disabled by test guard")
    socket.socket.connect = refuse
    socket.socket.connect_ex = refuse
    socket.create_connection = refuse
    socket.getaddrinfo = refuse
    import atexit
    atexit.register(lambda: sys.stderr.write(f"GUARD_ATTEMPTS={len(attempts)}\\n"))
""")


@pytest.mark.parametrize("name", BOTO_ITEMS)
def test_items_never_open_a_network_connection(name):
    code = GUARD + f"runpy.run_path({str(steps.item_path(name))!r}, run_name='__main__')\n"
    result = run_python(code)
    assert result.returncode == 0, result.stderr
    assert "GUARD_ATTEMPTS=0" in result.stderr


def test_the_guard_does_catch_a_real_endpoint_call():
    code = GUARD + textwrap.dedent("""
        import os
        os.environ.update({"AWS_ACCESS_KEY_ID": "testing", "AWS_SECRET_ACCESS_KEY": "testing",
                           "AWS_DEFAULT_REGION": "us-east-1", "AWS_EC2_METADATA_DISABLED": "true",
                           "AWS_CONFIG_FILE": os.devnull, "AWS_SHARED_CREDENTIALS_FILE": os.devnull})
        import boto3
        from botocore.config import Config
        sts = boto3.client("sts", config=Config(retries={"mode": "standard", "total_max_attempts": 1}))
        try:
            sts.get_caller_identity()          # outside moto: must hit the guard, never AWS
            print("REACHED")
        except Exception as err:
            print("BLOCKED", type(err).__name__)
    """)
    result = run_python(code)
    assert "BLOCKED" in result.stdout and "REACHED" not in result.stdout
    attempts = int(re.search(r"GUARD_ATTEMPTS=(\d+)", result.stderr).group(1))
    assert attempts >= 1


def test_real_aws_directory_is_never_read(tmp_path):
    fake_home = tmp_path / "home"
    (fake_home / ".aws").mkdir(parents=True)
    (fake_home / ".aws" / "credentials").write_text(
        "[default]\naws_access_key_id = POISONPOISONPOISON\naws_secret_access_key = poison\n")
    (fake_home / ".aws" / "config").write_text("[default]\nregion = eu-west-3\n[profile poison]\n")
    result = run_python(steps.item_path("who-am-i").read_text(),
                        env_extra={"HOME": str(fake_home), "AWS_PROFILE": "poison",
                                   "AWS_ACCESS_KEY_ID": "POISONPOISONPOISON"})
    assert result.returncode == 0, result.stderr
    assert "POISON" not in result.stdout
    assert "access key id: testing" in result.stdout
    assert "Region: us-east-1" in result.stdout
    assert "profiles defined there: []" in result.stdout


# ------------------------------------------------------- credential precedence
PRECEDENCE = textwrap.dedent("""
    import os
    import boto3
    def show(label, session):
        creds = session.get_credentials()      # resolves credentials locally; sends nothing
        print(label, creds.method, creds.access_key)
    show("env_keys+AWS_PROFILE", boto3.Session())
    show("env_keys+profile_name", boto3.Session(profile_name="prod"))
    os.environ.pop("AWS_PROFILE")
    show("env_keys+default_profile", boto3.Session())
    os.environ["AWS_PROFILE"] = "prod"
    del os.environ["AWS_ACCESS_KEY_ID"], os.environ["AWS_SECRET_ACCESS_KEY"]
    show("AWS_PROFILE_only", boto3.Session())
""")


def test_credential_precedence_env_keys_vs_named_profile(tmp_path):
    """Section 4.2: environment keys beat AWS_PROFILE and the default profile;
    boto3.Session(profile_name=...) beats environment keys. Fake keys, temporary
    files, the socket guard on: the SDK resolves credentials without any request."""
    home = tmp_path / "home"
    home.mkdir()
    config, credentials = tmp_path / "config", tmp_path / "credentials"
    config.write_text("[profile prod]\nregion = eu-west-1\n")
    credentials.write_text("[prod]\naws_access_key_id = PRODFAKEKEY\naws_secret_access_key = x\n"
                           "[default]\naws_access_key_id = DEFAULTFAKE\naws_secret_access_key = x\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}
    env.update(OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1", HOME=str(home),
               AWS_CONFIG_FILE=str(config), AWS_SHARED_CREDENTIALS_FILE=str(credentials),
               AWS_EC2_METADATA_DISABLED="true", AWS_DEFAULT_REGION="us-east-1",
               AWS_ACCESS_KEY_ID="ENVFAKEKEY", AWS_SECRET_ACCESS_KEY="x", AWS_PROFILE="prod")
    result = subprocess.run([sys.executable, "-c", GUARD + PRECEDENCE], capture_output=True, text=True,
                            timeout=120, env=env, cwd=str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert "GUARD_ATTEMPTS=0" in result.stderr
    assert result.stdout.splitlines() == [
        "env_keys+AWS_PROFILE env ENVFAKEKEY",
        "env_keys+profile_name shared-credentials-file PRODFAKEKEY",
        "env_keys+default_profile env ENVFAKEKEY",
        "AWS_PROFILE_only shared-credentials-file PRODFAKEKEY",
    ]


def test_credential_precedence_item_agrees_with_the_lesson_sentences():
    saved = (EVIDENCE / "items" / "credential-precedence.txt").read_text().splitlines()
    assert saved[1].endswith("-> shared-credentials-file arn:aws:iam::123456789012:user/prod-user")
    assert saved[2].endswith("-> env arn:aws:iam::123456789012:user/dev-user")
    assert saved[3].endswith("-> shared-credentials-file arn:aws:iam::123456789012:user/prod-user")
    assert not re.search(r"\b(AKIA|ASIA)[0-9A-Z]{16}\b", "\n".join(saved))   # keys are never printed
    assert "Environment keys beat the AWS_PROFILE variable. A profile named in code beats environment keys." in TEXT
    assert "test_credential_precedence_env_keys_vs_named_profile" in TEXT


# ------------------------------------------------------------------ ARN parser
ARN_CASES = [
    ("arn:aws:iam::123456789012:user/johndoe", "iam", "", "123456789012", "user", "johndoe"),
    ("arn:aws:iam::123456789012:user/division/subdivision/ana", "iam", "", "123456789012", "user",
     "division/subdivision/ana"),
    ("arn:aws:sns:us-east-1:123456789012:example-sns-topic-name", "sns", "us-east-1", "123456789012",
     None, "example-sns-topic-name"),
    ("arn:aws:ec2:us-east-1:123456789012:vpc/vpc-0e9801d129EXAMPLE", "ec2", "us-east-1",
     "123456789012", "vpc", "vpc-0e9801d129EXAMPLE"),
    ("arn:aws:s3:::amzn-s3-demo-bucket", "s3", "", "", "bucket", "amzn-s3-demo-bucket"),
    ("arn:aws:lambda:us-east-1:123456789012:function:my-function:PROD", "lambda", "us-east-1",
     "123456789012", "function", "my-function:PROD"),
    ("arn:aws-cn:s3:::cn-bucket/key", "s3", "", "", "object", "cn-bucket/key"),
    ("arn:aws:sts::123456789012:assumed-role/lesson-analyst/ada", "sts", "", "123456789012",
     "assumed-role", "lesson-analyst/ada"),
    ("arn:aws:logs:us-east-1:123456789012:log-group:/lesson/trainer:*", "logs", "us-east-1",
     "123456789012", "log-group", "/lesson/trainer:*"),
]


@pytest.mark.parametrize("arn,service,region,account,rtype,rid", ARN_CASES)
def test_arn_parser_documented_formats(arn, service, region, account, rtype, rid):
    parse_arn = load_item("arn-parser")["parse_arn"]
    fields = parse_arn(arn)
    assert (fields["service"], fields["region"], fields["account"],
            fields["resource_type"], fields["resource_id"]) == (service, region, account, rtype, rid)


def test_arn_parser_s3_bucket_and_key_and_partition():
    parse_arn = load_item("arn-parser")["parse_arn"]
    fields = parse_arn("arn:aws:s3:::amzn-s3-demo-bucket/photos/cat.png")
    assert fields["bucket"] == "amzn-s3-demo-bucket" and fields["key"] == "photos/cat.png"
    assert parse_arn("arn:aws-us-gov:iam::123456789012:role/x")["partition"] == "aws-us-gov"


@pytest.mark.parametrize("bad", ["aws:s3:::missing-prefix", "arn:aws:s3", "arn::s3:::b", "arn:aws:iam::1:",
                                 ""])
def test_arn_parser_rejects_malformed(bad):
    parse_arn = load_item("arn-parser")["parse_arn"]
    with pytest.raises(ValueError):
        parse_arn(bad)


# ------------------------------------------------------------ policy evaluator
B = "arn:aws:s3:::data"
ALLOW_ALL_S3 = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": "s3:*",
                                                         "Resource": B + "/*"}]}
DENY_DELETE = {"Version": "2012-10-17", "Statement": {"Effect": "Deny", "Action": "s3:DeleteObject",
                                                      "Resource": B + "/*"}}
TAGGED = {"Version": "2012-10-17", "Statement": [{
    "Effect": "Allow", "Action": "s3:GetObject", "Resource": B + "/*",
    "Condition": {"StringEquals": {"aws:PrincipalTag/team": ["ml", "infra"]},
                  "Bool": {"aws:SecureTransport": "true"}}}]}
LIKE = {"Version": "2012-10-17", "Statement": [{
    "Effect": "Allow", "Action": "s3:Get?bject", "Resource": B + "/runs/*",
    "Condition": {"StringLike": {"s3:prefix": "runs/2026-*"},
                  "NumericLessThan": {"s3:max-keys": "100"}}}]}
TLS = {"aws:SecureTransport": "true"}

EVAL_CASES = [
    ([ALLOW_ALL_S3], "s3:GetObject", B + "/x", {}, "ALLOW"),
    ([ALLOW_ALL_S3, DENY_DELETE], "s3:DeleteObject", B + "/x", {}, "EXPLICIT DENY"),    # deny beats allow
    ([DENY_DELETE, ALLOW_ALL_S3], "s3:DeleteObject", B + "/x", {}, "EXPLICIT DENY"),    # order irrelevant
    ([ALLOW_ALL_S3, DENY_DELETE], "s3:GetObject", B + "/x", {}, "ALLOW"),
    ([ALLOW_ALL_S3], "s3:GetObject", "arn:aws:s3:::other/x", {}, "IMPLICIT DENY"),
    ([], "s3:GetObject", B + "/x", {}, "IMPLICIT DENY"),                               # default deny
    ([ALLOW_ALL_S3], "S3:GETOBJECT", B + "/x", {}, "ALLOW"),                           # actions ignore case
    ([ALLOW_ALL_S3], "s3:GetObject", "arn:aws:s3:::DATA/x", {}, "IMPLICIT DENY"),      # ARNs keep case
    ([TAGGED], "s3:GetObject", B + "/x", {"aws:PrincipalTag/team": "infra", **TLS}, "ALLOW"),  # OR of values
    ([TAGGED], "s3:GetObject", B + "/x", {"aws:PrincipalTag/team": "web", **TLS}, "IMPLICIT DENY"),
    ([TAGGED], "s3:GetObject", B + "/x", {"aws:PrincipalTag/team": "ml",
                                         "aws:SecureTransport": "false"}, "IMPLICIT DENY"),  # AND
    ([TAGGED], "s3:GetObject", B + "/x", TLS, "IMPLICIT DENY"),                        # missing key
    ([LIKE], "s3:GetObject", B + "/runs/a", {"s3:prefix": "runs/2026-12", "s3:max-keys": "10"}, "ALLOW"),
    ([LIKE], "s3:GetObject", B + "/runs/a", {"s3:prefix": "runs/2025-12", "s3:max-keys": "10"},
     "IMPLICIT DENY"),
    ([LIKE], "s3:GetObject", B + "/runs/a", {"s3:prefix": "runs/2026-12", "s3:max-keys": "500"},
     "IMPLICIT DENY"),
    ([LIKE], "s3:GetObjects", B + "/runs/a", {"s3:prefix": "runs/2026-12", "s3:max-keys": "1"},
     "IMPLICIT DENY"),                                                                  # ? is one char
]


@pytest.mark.parametrize("policies,action,resource,context,expected", EVAL_CASES)
def test_policy_evaluator_table(policies, action, resource, context, expected):
    evaluate = load_item("policy-evaluator")["evaluate"]
    assert evaluate(policies, action, resource, context) == expected


def test_policy_evaluator_refuses_unknown_operators():
    evaluate = load_item("policy-evaluator")["evaluate"]
    policy = {"Statement": [{"Effect": "Allow", "Action": "s3:*", "Resource": "*",
                             "Condition": {"IpAddress": {"aws:SourceIp": "10.0.0.0/8"}}}]}
    with pytest.raises(ValueError):
        evaluate([policy], "s3:GetObject", B + "/x", {"aws:SourceIp": "10.1.1.1"})


@pytest.mark.parametrize("operator,value,actual,expected", [
    ("Bool", "true", "true", "ALLOW"),
    ("StringEquals", "Ada", "Ada", "ALLOW"),
    ("StringEquals", "Ada", "ada", "IMPLICIT DENY"),
    ("StringLike", "Ada*", "Ada-lab", "ALLOW"),
    ("StringLike", "Ada*", "ada-lab", "IMPLICIT DENY"),
    ("NumericLessThan", "10", "9", "ALLOW"),
])
def test_condition_key_case_does_not_change_value_rules(operator, value, actual, expected):
    evaluate = load_item("policy-evaluator")["evaluate"]
    policy = {"Statement": {"Effect": "Allow", "Action": "s3:*", "Resource": "*",
                            "Condition": {operator: {"AWS:ExampleKey": value}}}}
    assert evaluate([policy], "s3:GetObject", B, {"aws:examplekey": actual}) == expected


def test_packaged_lambda_source_is_tested_locally():
    import zipfile
    ns = load_item("lambda-deploy-mock")
    with zipfile.ZipFile(io.BytesIO(ns["package"])) as archive:
        deployed = {}
        exec(archive.read("app.py"), deployed)
    assert deployed["handler"]({"Records": [{}, {}]}, None) == {"ok": True, "records": 2}
    assert deployed["handler"]({}, None) == {"ok": True, "records": 0}


@pytest.mark.parametrize("child", ["subnet", "internet_gateway"])
def test_teardown_refuses_unowned_children_before_any_delete(child):
    ns = load_item("inventory-teardown")
    with ns["mock_aws"]():
        ns["create_lesson_resources"]()
        ec2 = ns["boto3"].client("ec2")
        found = ns["inventory"]()
        if child == "subnet":
            resource = ec2.describe_subnets(Filters=[{"Name": "vpc-id", "Values": found["vpcs"]}])["Subnets"][0]["SubnetId"]
        else:
            resource = ec2.describe_internet_gateways(Filters=[
                {"Name": "attachment.vpc-id", "Values": found["vpcs"]}])["InternetGateways"][0]["InternetGatewayId"]
        ec2.delete_tags(Resources=[resource], Tags=ns["TAGS"])
        for dry_run in (True, False):
            with pytest.raises(ValueError, match="unowned"):
                ns["teardown"](found, dry_run=dry_run)
        assert ns["inventory"]() == found
        instance = ec2.describe_instances(InstanceIds=found["ec2_instances"])["Reservations"][0]["Instances"][0]
        assert instance["State"]["Name"] == "running"


@pytest.mark.parametrize("dependency", ["route_table", "security_group", "vpc_endpoint"])
def test_teardown_refuses_full_network_dependencies(dependency):
    ns = load_item("inventory-teardown")
    with ns["mock_aws"]():
        ns["create_lesson_resources"]()
        ec2 = ns["boto3"].client("ec2")
        found = ns["inventory"]()
        vpc = found["vpcs"][0]
        if dependency == "route_table":
            ec2.create_route_table(VpcId=vpc)
        elif dependency == "security_group":
            ec2.create_security_group(VpcId=vpc, GroupName="other", Description="other")
        else:
            ec2.create_vpc_endpoint(VpcId=vpc, VpcEndpointType="Gateway",
                                    ServiceName="com.amazonaws.us-east-1.s3")
        with pytest.raises(ValueError, match="unsupported dependency"):
            ns["teardown"](found, dry_run=False)
        assert ns["inventory"]() == found


def test_teardown_prints_and_executes_the_same_complete_plan(capsys):
    ns = load_item("inventory-teardown")
    with ns["mock_aws"]():
        ns["create_lesson_resources"]()
        found = ns["inventory"]()
        preview = ns["teardown"](found)
        output = capsys.readouterr().out
        assert len(output.splitlines()) == len(preview)
        operations = [operation for _, operation, _ in preview]
        assert operations.count("delete_object") == 2
        assert "delete_subnet" in operations and "delete_internet_gateway" in operations
        assert "delete_role_policy" in operations
        assert ns["inventory"]() == found  # dry run made no changes
        assert ns["teardown"](found, dry_run=False) == preview
        assert all(not names for names in ns["inventory"]().values())
        assert ns["boto3"].client("s3").list_buckets()["Buckets"][0]["Name"] == "someone-elses-bucket-123456789012"


def test_inventory_propagates_unreadable_s3_tags(monkeypatch):
    from botocore.exceptions import ClientError
    ns = load_item("inventory-teardown")
    with ns["mock_aws"]():
        s3 = ns["boto3"].client("s3")
        s3.create_bucket(Bucket="unreadable-bucket")
        original = ns["boto3"].client
        def denied(**kwargs):
            raise ClientError({"Error": {"Code": "AccessDenied", "Message": "denied"}}, "GetBucketTagging")
        monkeypatch.setattr(s3, "get_bucket_tagging", denied)
        monkeypatch.setattr(ns["boto3"], "client", lambda name: s3 if name == "s3" else original(name))
        with pytest.raises(ClientError, match="AccessDenied"):
            ns["inventory"]()


def test_inventory_follows_later_resource_and_tag_pages(monkeypatch):
    from botocore.stub import Stubber
    from datetime import datetime, timezone
    ns = load_item("inventory-teardown")
    with ns["mock_aws"]():
        clients = {s: ns["boto3"].client(s) for s in ("s3", "ec2", "iam", "lambda", "dynamodb", "sqs")}
        stubs = {s: Stubber(c) for s, c in clients.items()}
        def reply(service, method, response, params):
            stubs[service].add_response(method, response, params)
        reply("s3", "list_buckets", {"Buckets": [], "ContinuationToken": "next"}, {})
        reply("s3", "list_buckets", {"Buckets": [{"Name": "tagged"}]}, {"ContinuationToken": "next"})
        reply("s3", "get_bucket_tagging", {"TagSet": ns["TAGS"]}, {"Bucket": "tagged"})
        filters = [{"Name": "tag:Project", "Values": ["aws-from-zero"]}]
        reply("ec2", "describe_instances", {"Reservations": []}, {"Filters": filters + [
            {"Name": "instance-state-name", "Values": ["pending", "running", "stopping", "stopped", "shutting-down"]}]})
        reply("ec2", "describe_vpcs", {"Vpcs": [], "NextToken": "next"}, {"Filters": filters})
        reply("ec2", "describe_vpcs", {"Vpcs": [{"VpcId": "vpc-tagged"}]}, {"Filters": filters, "NextToken": "next"})
        fn_arn = "arn:aws:lambda:us-east-1:123456789012:function:tagged"
        reply("lambda", "list_functions", {"Functions": [], "NextMarker": "next"}, {})
        reply("lambda", "list_functions", {"Functions": [{"FunctionName": "tagged", "FunctionArn": fn_arn}]}, {"Marker": "next"})
        reply("lambda", "list_tags", {"Tags": {"Project": "aws-from-zero"}}, {"Resource": fn_arn})
        table_arn = "arn:aws:dynamodb:us-east-1:123456789012:table/tagged"
        reply("dynamodb", "list_tables", {"TableNames": [], "LastEvaluatedTableName": "first"}, {})
        reply("dynamodb", "list_tables", {"TableNames": ["tagged"]}, {"ExclusiveStartTableName": "first"})
        reply("dynamodb", "describe_table", {"Table": {"TableArn": table_arn}}, {"TableName": "tagged"})
        reply("dynamodb", "list_tags_of_resource", {"Tags": [], "NextToken": "next"}, {"ResourceArn": table_arn})
        reply("dynamodb", "list_tags_of_resource", {"Tags": ns["TAGS"]}, {"ResourceArn": table_arn, "NextToken": "next"})
        queue = "https://sqs.us-east-1.amazonaws.com/123456789012/tagged"
        reply("sqs", "list_queues", {"NextToken": "next"}, {"MaxResults": 1000})
        reply("sqs", "list_queues", {"QueueUrls": [queue]}, {"MaxResults": 1000, "NextToken": "next"})
        reply("sqs", "list_queue_tags", {"Tags": {"Project": "aws-from-zero"}}, {"QueueUrl": queue})
        reply("iam", "list_roles", {"Roles": [], "IsTruncated": True, "Marker": "next"}, {})
        role = {"Path": "/", "RoleName": "tagged", "RoleId": "R" * 16,
                "Arn": "arn:aws:iam::123456789012:role/tagged", "CreateDate": datetime(2026, 12, 8, tzinfo=timezone.utc)}
        reply("iam", "list_roles", {"Roles": [role], "IsTruncated": False}, {"Marker": "next"})
        reply("iam", "list_role_tags", {"Tags": [], "IsTruncated": True, "Marker": "next"}, {"RoleName": "tagged"})
        reply("iam", "list_role_tags", {"Tags": ns["TAGS"], "IsTruncated": False}, {"RoleName": "tagged", "Marker": "next"})
        with contextlib.ExitStack() as stack:
            for stub in stubs.values():
                stack.enter_context(stub)
            monkeypatch.setattr(ns["boto3"], "client", clients.__getitem__)
            assert ns["inventory"]() == {"ec2_instances": [], "vpcs": ["vpc-tagged"], "s3": ["tagged"],
                                         "lambda": ["tagged"], "dynamodb": ["tagged"], "sqs": [queue], "iam_roles": ["tagged"]}
            for stub in stubs.values():
                stub.assert_no_pending_responses()


def test_policy_evaluator_is_labelled_a_teaching_model():
    source = steps.item_path("policy-evaluator").read_text()
    assert "TEACHING MODEL" in source and "NOT AWS's full logic" in source
    assert "teaching model, not AWS's evaluator" in TEXT


def test_cloudtrail_bucket_policy_carries_source_arn_on_both_statements():
    """Section 9.2: the official CloudTrail bucket policy puts aws:SourceArn on both statements."""
    source = steps.item_path("cloudtrail").read_text()
    assert source.count('"aws:SourceArn": TRAIL_ARN') == 2
    saved = (EVIDENCE / "items" / "cloudtrail.txt").read_text()
    arn = "arn:aws:cloudtrail:us-east-1:123456789012:trail/lesson-trail"
    assert f"AWSCloudTrailAclCheck aws:SourceArn = {arn}" in saved
    assert f"AWSCloudTrailWrite aws:SourceArn = {arn}" in saved
    assert "policy names this trail: True" in saved
    assert "One thing is missing from the item" not in TEXT and "lacks the recommended" not in TEXT


# --------------------------------------------------------------- CIDR and VPC
@pytest.mark.parametrize("prefix", range(16, 29))
def test_cidr_sizes_and_aws_usable(prefix):
    net = ipaddress.ip_network(f"10.0.0.0/{prefix}")
    assert net.num_addresses == 2 ** (32 - prefix)
    assert net.num_addresses - 5 == 2 ** (32 - prefix) - 5


def test_cidr_hand_answers_in_lesson():
    assert ipaddress.ip_network("10.0.2.0/28").num_addresses - 5 == 11
    assert not ipaddress.ip_network("10.0.2.0/28").overlaps(ipaddress.ip_network("10.0.2.16/28"))
    assert ipaddress.ip_network("10.0.0.0/23").overlaps(ipaddress.ip_network("10.0.1.0/24"))
    assert 2 ** (32 - 26) - 5 == 59
    assert len(list(ipaddress.ip_network("10.0.0.0/16").subnets(new_prefix=24))) == 256
    out = (EVIDENCE / "items" / "cidr-arithmetic.txt").read_text()
    assert "usable by your machines: 251" in out
    assert "['10.0.1.0', '10.0.1.1', '10.0.1.2', '10.0.1.3', '10.0.1.255']" in out
    assert "(251 free addresses)" in (EVIDENCE / "items" / "vpc-build.txt").read_text()


# ---------------------------------------------------------------- Lambda handler
def test_lambda_handler_decodes_keys_and_handles_edge_cases():
    ns = load_item("lambda-handler-local")
    handler, context = ns["handler"], ns["FakeContext"]()
    event = {"Records": [
        {"s3": {"bucket": {"name": "b"}, "object": {"key": "red+flower.jpg", "size": 7}}},
        {"s3": {"bucket": {"name": "b"}, "object": {"key": "a%2Bb.txt"}}},
        {"s3": {"bucket": {"name": "c"}, "object": {"key": "plain.txt", "size": 0}}}]}
    result = handler(event, context)
    assert result["request_id"] == "local-test-0001"
    assert result["objects"] == [{"bucket": "b", "key": "red flower.jpg", "bytes": 7},
                                 {"bucket": "b", "key": "a+b.txt", "bytes": 0},
                                 {"bucket": "c", "key": "plain.txt", "bytes": 0}]
    assert handler({}, context)["objects"] == []
    json.dumps(result)                    # the return value must be JSON-serialisable


# ---------------------------------------------------------------- cost estimator
def test_cost_estimator_arithmetic_and_hand_calculation():
    ns = load_item("cost-estimator")
    lines, missing = ns["estimate"](ns["usage"], ns["PRICES"])
    cost = {name: round(c, 2) for name, _, _, c in lines}
    assert cost == {"nat_gateway_hours": 32.85, "public_ipv4_hours": 3.65, "nat_gateway_gb": 2.25,
                    "lambda_requests": 0.20, "lambda_gb_seconds": 0.0}
    assert round(sum(cost.values()), 2) == 38.95
    assert missing == ["s3_standard_gb_months"]
    assert ns["lambda_gb_seconds"](2_000_000, 0.3, 512) == pytest.approx(300_000)
    # The check-yourself answer: double the traffic.
    four = {"lambda_requests": 4_000_000, "lambda_gb_seconds": ns["lambda_gb_seconds"](4_000_000, 0.3, 512)}
    lines4, _ = ns["estimate"](four, ns["PRICES"])
    got = {n: round(c, 2) for n, _, _, c in lines4}
    assert got == {"lambda_requests": 0.60, "lambda_gb_seconds": 3.33}


def test_every_price_is_sourced_and_dated():
    prices = load_item("cost-estimator")["PRICES"]
    for name, entry in prices.items():
        assert entry["source"].startswith("https://aws.amazon.com/"), name
        if entry["usd_per_unit"] is not None:
            assert entry["read"] == "2026-12-08" and entry["note"], name


def test_module_estimator_agrees_with_item_and_floors_at_zero():
    item = load_item("cost-estimator")
    cases = [{"lambda_requests": r, "nat_gateway_gb": g} for r in (0, 999_999, 1_000_001, 5e6)
             for g in (0, 1, 1000)]
    for usage in cases:
        assert steps.estimate(usage, item["PRICES"]) == item["estimate"](usage, item["PRICES"])
        for _, _, billable, cost in steps.estimate(usage, item["PRICES"])[0]:
            assert billable >= 0 and cost >= 0


def test_estimate_cli_writes_refuses_runs_and_overwrite(tmp_path, monkeypatch):
    # Test against an isolated repository root, including its protected runs/.
    monkeypatch.setattr(steps, "ROOT", tmp_path)
    out = tmp_path / "w"
    prices, usage = EVIDENCE / "example_prices.json", EVIDENCE / "example_usage.json"
    target = steps.write_estimate(prices, usage, out)
    saved = json.loads(target.read_text())
    assert saved["total_usd"] == 38.95
    assert saved["sensitivity"]["1.0"]["largest"] == "nat_gateway_hours"
    assert (out / "estimate.md").read_text() == (EVIDENCE / "estimate.md").read_text()
    with pytest.raises(SystemExit):
        steps.write_estimate(prices, usage, out)
    with pytest.raises(SystemExit):
        steps.write_estimate(prices, usage, tmp_path / "runs" / "should_not_exist")
    assert not (tmp_path / "runs" / "should_not_exist").exists()


def test_check_work_fails_fresh_rejects_copy_and_accepts_own(tmp_path, monkeypatch):
    monkeypatch.setattr(steps, "ROOT", tmp_path)
    work = tmp_path / "aws"
    assert steps.check_work(work)                                   # fresh clone: not done
    work.mkdir()
    (work / "prices.json").write_bytes((EVIDENCE / "example_prices.json").read_bytes())
    (work / "usage.json").write_text((EVIDENCE / "example_usage.json").read_text())
    steps.write_estimate(work / "prices.json", work / "usage.json", work)
    problems = steps.check_work(work)
    assert any("byte copy" in p for p in problems)
    own = json.loads((EVIDENCE / "example_prices.json").read_text())
    own["nat_gateway_hours"].update(usd_per_unit=0.05, read="2026-12-09", note="my Region")
    (work / "prices.json").write_text(json.dumps(own, indent=1))
    assert any("does not match" in p for p in steps.check_work(work))  # stale estimate
    (work / "estimate.json").unlink()
    steps.write_estimate(work / "prices.json", work / "usage.json", work)
    assert steps.check_work(work) == []
    own["public_ipv4_hours"]["source"] = "https://example.com/blog"
    (work / "prices.json").write_text(json.dumps(own))
    assert any("official" in p for p in steps.check_work(work))


@pytest.mark.parametrize("corrupt", ["lines", "missing", "sensitivity", "markdown", "total"])
def test_check_work_rejects_inconsistent_evidence(tmp_path, corrupt):
    prices = {name: {"usd_per_unit": 1, "source": "https://aws.amazon.com/s3/pricing/",
                     "read": "2026-12-08"} for name in ("a", "b", "c")}
    usage = {"a": 1, "b": 1, "c": 1, "unpriced": 1}
    result, markdown = steps.render_estimate(usage, prices)
    if corrupt == "lines":
        result["lines"] = []
    elif corrupt == "missing":
        result["missing"] = []
    elif corrupt == "sensitivity":
        result["sensitivity"] = {}
    elif corrupt == "total":
        result["total_usd"] = 999999
    else:
        markdown = "USD 999999\n"
    for name, data in [("prices", prices), ("usage", usage), ("estimate", result)]:
        (tmp_path / f"{name}.json").write_text(json.dumps(data))
    (tmp_path / "estimate.md").write_text(markdown)
    assert any("does not match" in p for p in steps.check_work(tmp_path))


# ------------------------------------------------------------------ module, CLI
def test_import_has_no_side_effects():
    result = run_python(f"import importlib.util as u; s = u.spec_from_file_location('m', {str(HERE / 'aws_steps.py')!r});"
                        "m = u.module_from_spec(s); s.loader.exec_module(m)")
    assert result.returncode == 0 and result.stdout == "" and result.stderr == ""
    result = run_python(f"import runpy; runpy.run_path({str(HERE / 'mock_error_gallery.py')!r}, run_name='lib')")
    assert result.returncode == 0 and result.stdout == ""


def test_cli_list_matches_lesson():
    listing = subprocess.run([sys.executable, str(HERE / "aws_steps.py"), "--list"], capture_output=True,
                             text=True, check=True).stdout
    assert listing in TEXT


# ---------------------------------------------------------------- lesson shape
SECTIONS = ["1 What a cloud provider sells", "2 Accounts, Regions and names",
            "3 Identity and Access Management", "4 How you talk to AWS", "5 Storage: Amazon S3",
            "6 Compute", "7 Networking", "8 Databases and messaging", "9 Observability and audit",
            "10 Cost", "11 A security baseline", "12 The Well-Architected pillars",
            "13 For ML readers", "14 Clean-up discipline"]


def test_lesson_sections_and_per_unit_pattern():
    for title in SECTIONS:
        assert re.search(rf"^## {re.escape(title)}", TEXT, re.M), title
    units = re.split(r"^### (?=\d+\.\d+ )", TEXT, flags=re.M)[1:]
    assert len(units) >= 30
    for unit in units:
        unit = re.split(r"^## ", unit, flags=re.M)[0]
        head = unit.split("\n")[0]
        for label in ["**Plain words.**", "**Say it aloud.**", "**How to think.**", "**Worked example.**",
                      "**Python check.**", "**Common mistake.**", "**Check yourself.**"]:
            assert label in unit, (head, label)
        assert "<details><summary>Worked solution</summary>" in unit, head
    for top in ["## 11 ", "## 12 ", "## 13 ", "## 14 "]:
        unit = TEXT.split(top)[1].split("\n## ")[0]
        for label in ["**Plain words.**", "**Say it aloud.**", "**How to think.**", "**Check yourself.**"]:
            assert label in unit, (top, label)


def test_header_thread_blocks_sources_and_sibling_links():
    assert TEXT.startswith("# Day 0 course: AWS from zero, one service at a time, in Python\n")
    for field in ["> **Level:**", "> **Goal:**", "> **Code:**", "> **Time:**"]:
        assert field in TEXT
    for heading in ["### 🧠 Think: the question behind this chapter", "### 🔬 Do: an experiment, end to end",
                    "### 🛠 Build: the artefact", "### 🗣 Speak: explain it out loud",
                    "### 📓 Act: the researcher's log", "## ✅ Check yourself", "## Sources",
                    "### Primary sources", "### Secondary sources to expand with", "### Unverified claims"]:
        assert heading in TEXT, heading
    for sibling in ["00_git_for_teams_and_enterprises.md", "00_terraform_from_zero.md",
                    "00_aws_terraform_git_enterprise.md"]:
        assert f"]({sibling})" in TEXT, sibling
    think = TEXT.split("### 🧠 Think")[1].split("\n## ")[0]
    assert "Prediction: ____" in think and "84%" not in think


def test_every_from_docs_link_is_dated_and_in_sources_checked():
    checked = (EVIDENCE / "sources_checked.md").read_text()
    checked += (steps.REVIEW_EVIDENCE / "sources_checked.md").read_text()
    links = re.findall(r"\*\*\[from docs\]\*\* \[[^\]]+\]\((\S+?)\) \(accessed 2026-12-08\)", TEXT)
    assert len(links) > 100
    for url in set(links):
        assert f"<{url}>" in checked, url
        assert "NOT MATCHED" not in checked
    primary = TEXT.split("### Primary sources")[1].split("### Secondary")[0]
    for url in set(links):
        assert f"<{url}>" in primary, url


def test_no_cli_command_in_the_lesson_claims_output():
    # aws CLI commands appear only in bash fences, never followed by an invented output block.
    for match in re.finditer(r"```bash\n((?:aws [^\n]*\n)+)```\n\n(```text)?", TEXT):
        assert match.group(2) is None, match.group(1)


def test_forbidden_reader_facing_words_absent():
    for word in ["the owner", "this assignment", "executor", "the integrator", "another job", "when available"]:
        assert word not in TEXT.lower(), word
