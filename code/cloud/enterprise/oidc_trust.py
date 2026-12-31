"""oidc_trust.py -- a TEACHING MODEL of how AWS STS checks a GitHub Actions OIDC token
against an IAM role's trust policy, plus an auditor for the common mistakes.

What the real flow does (cited in the lesson): a GitHub Actions job asks GitHub
for a signed OpenID Connect token; the job sends it to AWS STS
AssumeRoleWithWebIdentity; STS verifies the signature against the registered
identity provider and then evaluates the role's trust policy, whose conditions
compare token claims such as ``aud`` and ``sub``.

This module models only the last step: given the claims (already verified) and a
trust policy, does some Allow statement match? It understands the
``StringEquals`` and ``StringLike`` operators on keys of the form
``token.actions.githubusercontent.com:<claim>``. It does not verify signatures,
expiry, or any other operator. Importing it has no side effects.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

GITHUB_ISSUER_HOST = "token.actions.githubusercontent.com"
WEB_IDENTITY_ACTION = "sts:AssumeRoleWithWebIdentity"


def _as_list(value) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def string_like(pattern: str, value: str) -> bool:
    """IAM StringLike: case-sensitive; '*' = any run of characters (even empty), '?' = one."""
    regex = "".join(".*" if c == "*" else "." if c == "?" else re.escape(c) for c in pattern)
    return re.fullmatch(regex, value, flags=re.DOTALL) is not None


def _claim_name(condition_key: str) -> str | None:
    prefix = GITHUB_ISSUER_HOST + ":"
    return condition_key[len(prefix):] if condition_key.startswith(prefix) else None


@dataclass
class Result:
    allowed: bool
    reason: str

    def __str__(self) -> str:
        return f"{'ALLOW' if self.allowed else 'REFUSE'}  {self.reason}"


def _statement_matches(stmt: dict, claims: dict, provider_arn: str) -> tuple[bool, str]:
    if stmt.get("Effect") != "Allow":
        return False, "statement is not an Allow"
    if WEB_IDENTITY_ACTION not in _as_list(stmt.get("Action")):
        return False, f"statement does not allow {WEB_IDENTITY_ACTION}"
    federated = _as_list((stmt.get("Principal") or {}).get("Federated"))
    if provider_arn not in federated:
        return False, "token's identity provider is not the statement's Federated principal"
    for operator, pairs in (stmt.get("Condition") or {}).items():
        for key, expected in pairs.items():
            claim = _claim_name(key)
            if claim is None:
                return False, f"teaching model does not evaluate key {key}"
            actual = claims.get(claim)
            if actual is None:
                return False, f"claim '{claim}' missing from token"
            wanted = [str(v) for v in _as_list(expected)]
            if operator == "StringEquals":
                ok = str(actual) in wanted
            elif operator == "StringLike":
                ok = any(string_like(p, str(actual)) for p in wanted)
            else:
                return False, f"teaching model does not evaluate {operator}"
            if not ok:
                return False, f"{operator} {claim}: {actual!r} not in {wanted}"
    return True, "all conditions hold"


def check_claims(trust_policy: dict, claims: dict, provider_arn: str) -> Result:
    """Would STS let a token with these claims assume the role? (teaching model)"""
    reasons = []
    for i, stmt in enumerate(_as_list(trust_policy.get("Statement"))):
        ok, why = _statement_matches(stmt, claims, provider_arn)
        if ok:
            return Result(True, f"statement {i}: {why}")
        reasons.append(f"statement {i}: {why}")
    return Result(False, "; ".join(reasons) or "no statements")


def audit_trust_policy(trust_policy: dict) -> list[str]:
    """Return a list of findings; an empty list means no known mistake was found."""
    findings = []
    for i, stmt in enumerate(_as_list(trust_policy.get("Statement"))):
        if stmt.get("Effect") != "Allow":
            continue
        cond = stmt.get("Condition") or {}
        flat = {(op, k): _as_list(v) for op, pairs in cond.items() for k, v in pairs.items()}
        aud = [v for (op, k), vs in flat.items() if k.endswith(":aud") for v in vs]
        subs = [(op, v) for (op, k), vs in flat.items() if k.endswith(":sub") for v in vs]
        if not aud:
            findings.append(f"statement {i}: no aud condition")
        elif any(v != "sts.amazonaws.com" for v in aud):
            findings.append(f"statement {i}: aud is not sts.amazonaws.com")
        if not subs:
            findings.append(f"statement {i}: no sub condition -- ANY GitHub repository could assume this role")
        for op, v in subs:
            if op == "StringEquals" and "*" in v:
                findings.append(f"statement {i}: StringEquals treats '*' literally in {v!r}")
            if op != "StringLike":
                continue
            m = re.fullmatch(r"repo:([^/:]*)/([^:]*):?(.*)", v)
            if v.startswith("*") or m is None or "*" in (m.group(1) if m else "*"):
                findings.append(f"statement {i}: sub {v!r} does not pin the organization -- any GitHub user could match")
            elif "*" in m.group(2):
                findings.append(f"statement {i}: sub {v!r} matches every repository in {m.group(1)}")
            elif m.group(3) in ("*", "") or m.group(3).endswith("*"):
                findings.append(f"statement {i}: sub {v!r} matches every branch, tag, environment and pull request")
    return findings


def github_trust_policy(account_id: str, subjects: list[str], operator: str = "StringEquals") -> dict:
    """Build the trust policy shape GitHub and AWS document for Actions OIDC."""
    condition: dict = {"StringEquals": {f"{GITHUB_ISSUER_HOST}:aud": "sts.amazonaws.com"}}
    condition.setdefault(operator, {})[f"{GITHUB_ISSUER_HOST}:sub"] = (
        subjects if len(subjects) > 1 else subjects[0])
    return {
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Principal": {"Federated": provider_arn(account_id)},
            "Action": WEB_IDENTITY_ACTION,
            "Condition": condition,
        }],
    }


def provider_arn(account_id: str) -> str:
    return f"arn:aws:iam::{account_id}:oidc-provider/{GITHUB_ISSUER_HOST}"


def subject(repo: str, suffix: str, owner_id: int | None = None, repo_id: int | None = None) -> str:
    """The token's ``sub``. Older repositories: ``repo:OWNER/REPO:<suffix>``. Repositories
    created (or renamed/transferred) after 2026-07-15, or opted in, use the immutable form
    ``repo:OWNER@OWNER-ID/REPO@REPO-ID:<suffix>`` (GitHub OIDC reference)."""
    owner, name = repo.split("/")
    if owner_id is not None and repo_id is not None:
        return f"repo:{owner}@{owner_id}/{name}@{repo_id}:{suffix}"
    return f"repo:{owner}/{name}:{suffix}"


def iam_save_time_check(trust_policy: dict) -> str | None:
    """IAM refuses to save a GitHub OIDC trust policy whose ``sub`` condition is missing,
    null, or solely a wildcard (IAM User Guide, OIDC role page). Returns the refusal or None.
    Note how little this catches: ``repo:*`` passes it and is still wide open."""
    for stmt in _as_list(trust_policy.get("Statement")):
        if stmt.get("Effect") != "Allow":
            continue
        values = [v for pairs in (stmt.get("Condition") or {}).values()
                  for k, vs in pairs.items() if k == f"{GITHUB_ISSUER_HOST}:sub" for v in _as_list(vs)]
        if not values or any(v is None or set(str(v)) <= {"*", "?"} for v in values):
            return "IAM would refuse this trust policy: sub condition missing or only a wildcard"
    return None


def example_claims(repo: str = "acme/platform-infra", sub_suffix: str = "environment:prod",
                   owner_id: int | None = None, repo_id: int | None = None, **extra) -> dict:
    """Claims shaped like a GitHub Actions OIDC token (values invented for the lesson)."""
    owner = repo.split("/")[0]
    claims = {
        "iss": f"https://{GITHUB_ISSUER_HOST}",
        "aud": "sts.amazonaws.com",
        "sub": subject(repo, sub_suffix, owner_id, repo_id),
        "repository": repo,
        "repository_owner": owner,
        "ref": "refs/heads/main",
        "event_name": "push",
    }
    claims.update(extra)
    return claims
