"""Case tables for the two teaching models: SCP evaluation and OIDC trust checking."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ent_env  # noqa: E402
import oidc_trust as ot  # noqa: E402
import org_model as om  # noqa: E402


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    ent_env.block_network(monkeypatch)


ORG = om.example_organization()
WIDE = om.WIDEST_POLICY_DEMO_ONLY
DEV_ENGINEER = {
    "Version": "2012-10-17",
    "Statement": [
        {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject", "bedrock:InvokeModel"], "Resource": "*"},
        {"Effect": "Deny", "Action": "s3:DeleteBucket", "Resource": "*"},
    ],
}
USE1 = {"aws:RequestedRegion": "us-east-1"}
EUW1 = {"aws:RequestedRegion": "eu-west-1"}

SCP_CASES = [
    # account, identity policy, action, context, slr, allowed, reason fragment
    ("dev", WIDE, "s3:CreateBucket", USE1, False, True, "every SCP level allows"),
    ("dev", WIDE, "s3:CreateBucket", EUW1, False, False, "AllowedRegionsOnly at ou:Workloads"),
    ("dev", WIDE, "iam:CreateRole", EUW1, False, True, "every SCP level allows"),  # NotAction exempts iam
    ("dev", WIDE, "cloudtrail:StopLogging", USE1, False, False, "ProtectCloudTrail"),
    ("prod", WIDE, "organizations:LeaveOrganization", USE1, False, False, "DenyLeaveOrg at root"),
    ("dev", DEV_ENGINEER, "s3:PutObject", USE1, False, True, "every SCP level allows"),
    ("dev", DEV_ENGINEER, "s3:DeleteBucket", USE1, False, False, "explicit Deny in the identity policy"),
    ("dev", DEV_ENGINEER, "ec2:RunInstances", USE1, False, False, "identity policy does not allow"),
    ("sandbox-alice", WIDE, "bedrock:InvokeModel", EUW1, False, True, "every SCP level allows"),
    ("sandbox-alice", WIDE, "ec2:RunInstances", USE1, False, False, "no SCP at ou:Sandbox allows"),
    ("management", WIDE, "cloudtrail:StopLogging", USE1, False, True, "SCPs do not apply"),
    ("dev", WIDE, "cloudtrail:StopLogging", USE1, True, True, "SCPs do not apply"),
    ("log-archive", WIDE, "cloudtrail:DeleteTrail", USE1, False, False, "ProtectCloudTrail at ou:Security"),
]


@pytest.mark.parametrize("acct,policy,action,ctx,slr,allowed,fragment", SCP_CASES)
def test_scp_cases(acct, policy, action, ctx, slr, allowed, fragment):
    d = om.evaluate(ORG.find(acct), policy, action, ctx, service_linked_role=slr)
    assert d.allowed is allowed, str(d)
    assert fragment in d.reason, str(d)


def test_scp_never_grants():
    """Removing FullAWSAccess from an account level denies everything there."""
    org = om.example_organization()
    dev = org.find("dev")
    dev.scps = []
    d = om.evaluate(dev, WIDE, "s3:GetObject", USE1)
    assert not d.allowed and "no SCP at account:dev" in d.reason


def test_action_matching_is_case_insensitive():
    assert om.action_matches("S3:Get*", "s3:getobject")
    assert not om.action_matches("s3:Get*", "s3:PutObject")


def test_unknown_condition_operator_refuses_to_guess():
    org = om.example_organization()
    org.scps.append({"Name": "X", "Statement": [{"Effect": "Deny", "Action": "*", "Resource": "*",
                                               "Condition": {"IpAddress": {"aws:SourceIp": "10.0.0.0/8"}}}]})
    with pytest.raises(NotImplementedError):
        om.evaluate(org.find("dev"), WIDE, "s3:GetObject", USE1)


# ------------------------------------------------------------------- OIDC
ACCT = "111122223333"
PROVIDER = ot.provider_arn(ACCT)
APPLY_PROD = ot.github_trust_policy(ACCT, ["repo:acme/platform-infra:environment:prod"])
APPLY_PROD_IMMUTABLE = ot.github_trust_policy(
    ACCT, ["repo:acme@123456/platform-infra@456789:environment:prod"])
PLAN = ot.github_trust_policy(ACCT, ["repo:acme/platform-infra:pull_request"])
ORG_WILDCARD = ot.github_trust_policy(ACCT, ["repo:acme/*"], operator="StringLike")
ANY_REPO = ot.github_trust_policy(ACCT, ["repo:*"], operator="StringLike")
NO_SUB = {"Version": "2012-10-17", "Statement": [{
    "Effect": "Allow", "Principal": {"Federated": PROVIDER}, "Action": "sts:AssumeRoleWithWebIdentity",
    "Condition": {"StringEquals": {"token.actions.githubusercontent.com:aud": "sts.amazonaws.com"}}}]}

OIDC_CASES = [
    ("prod env job", APPLY_PROD, ot.example_claims(), True),
    ("PR job asks for apply role", APPLY_PROD, ot.example_claims(sub_suffix="pull_request"), False),
    ("other repo, prod env", APPLY_PROD, ot.example_claims(repo="acme/sandbox-toy"), False),
    ("wrong audience", APPLY_PROD, ot.example_claims(aud="https://github.com/acme"), False),
    ("PR job asks for plan role", PLAN, ot.example_claims(sub_suffix="pull_request"), True),
    ("push to main asks for plan role", PLAN, ot.example_claims(sub_suffix="ref:refs/heads/main"), False),
    ("org wildcard lets any acme repo in", ORG_WILDCARD, ot.example_claims(repo="acme/intern-experiment"), True),
    ("repo:* lets a stranger in", ANY_REPO, ot.example_claims(repo="mallory/evil"), True),
    ("no sub lets a stranger in", NO_SUB, ot.example_claims(repo="mallory/evil"), True),
    ("case matters", APPLY_PROD, ot.example_claims(repo="ACME/platform-infra"), False),
    ("new repo, immutable sub vs old-form policy", APPLY_PROD,
     ot.example_claims(owner_id=123456, repo_id=456789), False),
    ("new repo, immutable sub vs immutable policy", APPLY_PROD_IMMUTABLE,
     ot.example_claims(owner_id=123456, repo_id=456789), True),
    ("repo recreated with same name gets a new ID", APPLY_PROD_IMMUTABLE,
     ot.example_claims(owner_id=123456, repo_id=999001), False),
]


@pytest.mark.parametrize("label,policy,claims,allowed", OIDC_CASES, ids=[c[0] for c in OIDC_CASES])
def test_oidc_cases(label, policy, claims, allowed):
    assert ot.check_claims(policy, claims, PROVIDER).allowed is allowed


def test_oidc_other_provider_refused():
    other = "arn:aws:iam::999999999999:oidc-provider/token.actions.githubusercontent.com"
    assert not ot.check_claims(APPLY_PROD, ot.example_claims(), other).allowed


def test_string_like_semantics():
    assert ot.string_like("repo:acme/*", "repo:acme/x:ref:refs/heads/main")
    assert ot.string_like("a?c", "abc") and not ot.string_like("a?c", "ac")
    assert not ot.string_like("repo:acme/*", "repo:ACME/x")
    assert ot.string_like("repo:a.b/*", "repo:a.b/c") and not ot.string_like("repo:a.b/*", "repo:aXb/c")


AUDIT_CASES = [
    (APPLY_PROD, []),
    (PLAN, []),
    (ORG_WILDCARD, ["matches every repository in acme"]),
    (ANY_REPO, ["does not pin the organization"]),
    (NO_SUB, ["no sub condition"]),
    (ot.github_trust_policy(ACCT, ["repo:acme/platform-infra:*"], operator="StringLike"),
     ["matches every branch"]),
    (ot.github_trust_policy(ACCT, ["repo:acme/*"]), ["StringEquals treats '*' literally"]),
]


@pytest.mark.parametrize("policy,expected", AUDIT_CASES)
def test_audit(policy, expected):
    findings = ot.audit_trust_policy(policy)
    assert len(findings) == len(expected), findings
    for frag, f in zip(expected, findings):
        assert frag in f


def test_iam_save_time_check_catches_little():
    assert ot.iam_save_time_check(NO_SUB) is not None
    assert ot.iam_save_time_check(ot.github_trust_policy(ACCT, ["*"], operator="StringLike")) is not None
    assert ot.iam_save_time_check(ANY_REPO) is None          # passes IAM, still wide open
    assert ot.audit_trust_policy(ANY_REPO)                    # ...which the audit flags
    assert ot.iam_save_time_check(APPLY_PROD_IMMUTABLE) is None
    assert ot.audit_trust_policy(APPLY_PROD_IMMUTABLE) == []
