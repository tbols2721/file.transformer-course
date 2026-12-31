"""policy.py -- a small IAM policy checker for Bedrock requests, and ARN builders.

A TEACHING MODEL of identity-based policy evaluation in one account. It knows:

* ``Effect`` Allow / Deny, ``Action`` and ``Resource`` with the wildcards ``*``
  (any run of characters) and ``?`` (one character);
* the condition operators ``StringEquals``, ``StringLike``, ``ArnEquals`` and
  ``ArnLike`` on single-valued keys (``arn_match`` says what the ARN pair models);
* the decision rule: an explicit Deny wins; otherwise one Allow is enough;
  otherwise the request is denied (the implicit deny).

It does NOT model service control policies, permissions boundaries, session
policies, resource-based policies, ``NotAction`` / ``NotResource``, policy
variables or multi-valued condition keys. AWS's real evaluation has all of
those; use this checker to reason about a policy, never to prove one safe.

``invoke_requests()`` lists what one Converse call through a cross-Region
inference profile asks IAM for: the profile, and the foundation model in each
Region the profile can route to.

Importing this module has no side effects.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

ACCOUNT = "111122223333"            # a documentation account ID, not a real account


# ---------------------------------------------------------------------- ARNs
def foundation_model_arn(region: str, model_id: str) -> str:
    """Foundation models belong to AWS, so the account field is empty."""
    return f"arn:aws:bedrock:{region}::foundation-model/{model_id}"


def inference_profile_arn(region: str, account: str, profile_id: str) -> str:
    return f"arn:aws:bedrock:{region}:{account}:inference-profile/{profile_id}"


def guardrail_arn(region: str, account: str, guardrail_id: str) -> str:
    return f"arn:aws:bedrock:{region}:{account}:guardrail/{guardrail_id}"


def knowledge_base_arn(region: str, account: str, kb_id: str) -> str:
    return f"arn:aws:bedrock:{region}:{account}:knowledge-base/{kb_id}"


def split_arn(arn: str) -> dict:
    """arn:partition:service:region:account:resource -> a dictionary of the six fields."""
    parts = arn.split(":", 5)
    if len(parts) != 6 or parts[0] != "arn":
        raise ValueError(f"not an ARN: {arn!r}")
    return dict(zip(("prefix", "partition", "service", "region", "account", "resource"), parts))


# ------------------------------------------------------------------ matching
def wildcard_match(pattern: str, value: str, ignore_case: bool = False) -> bool:
    """IAM-style match: ``*`` is any run of characters, ``?`` is exactly one."""
    regex = "".join(".*" if ch == "*" else "." if ch == "?" else re.escape(ch) for ch in pattern)
    return re.fullmatch(regex, value, re.IGNORECASE if ignore_case else 0) is not None


def _as_list(value) -> list:
    return value if isinstance(value, list) else [value]


def action_matches(pattern: str, action: str) -> bool:
    """Action names are not case sensitive; wildcards are allowed."""
    return wildcard_match(pattern, action, ignore_case=True)


def arn_match(pattern: str, value: str) -> bool:
    """``ArnEquals`` / ``ArnLike`` as the IAM operator page describes them.

    "Case-sensitive matching of the ARN. Each of the six colon-delimited components
    of the ARN is checked separately and each can include multi-character match
    wildcards (*) or single-character match wildcards (?). The ArnEquals and ArnLike
    condition operators behave identically." (reference_policies_elements_condition_operators.html,
    read 2026-12-08.)

    Both strings are split at the first five colons, so the sixth component (the
    resource) keeps any colons of its own, such as the ``:0`` at the end of a model ID.
    A wildcard therefore never matches across a component boundary. A value that is
    not an ARN (fewer than six components) never matches. Not modelled: policy
    variables, multi-valued keys (``ForAnyValue`` / ``ForAllValues``), ``...IfExists``,
    and the negated forms ``ArnNotEquals`` / ``ArnNotLike``.
    """
    want, got = pattern.split(":", 5), value.split(":", 5)
    if len(want) != 6 or len(got) != 6:
        return False
    return all(wildcard_match(w, g) for w, g in zip(want, got))


_OPERATORS = {
    "StringEquals": lambda want, got: want == got,                   # exact, case sensitive, no wildcards
    "StringLike": lambda want, got: wildcard_match(want, got),       # case sensitive, * and ?
    "ArnEquals": arn_match,                                          # per component, case sensitive, * and ?
    "ArnLike": arn_match,                                            # identical to ArnEquals
}


def condition_holds(condition: dict | None, context: dict) -> tuple[bool, str]:
    """Every operator block must hold; a key missing from the request makes it fail."""
    for operator, tests in (condition or {}).items():
        if operator not in _OPERATORS:
            raise ValueError(f"this checker does not model the condition operator {operator!r}")
        for key, wanted in tests.items():
            if key not in context:
                return False, f"condition key {key} is not in the request"
            if not any(_OPERATORS[operator](w, context[key]) for w in _as_list(wanted)):
                return False, f"{operator} {key}: request has {context[key]!r}"
    return True, "condition holds" if condition else "no condition"


# ---------------------------------------------------------------- evaluation
@dataclass(frozen=True)
class Request:
    action: str
    resource: str
    context: dict = field(default_factory=dict)


@dataclass
class Decision:
    allowed: bool
    reason: str                      # "explicit deny", "allow" or "implicit deny"
    statement: str | None            # the Sid (or index) of the statement that decided
    trace: list[str]

    def __str__(self) -> str:
        verdict = "ALLOW" if self.allowed else "DENY "
        by = f" by {self.statement}" if self.statement else ""
        return f"{verdict} ({self.reason}{by})"


def evaluate(policy: dict, request: Request) -> Decision:
    """Decide one request against one identity-based policy document."""
    trace, allow_by, deny_by = [], None, None
    for i, stmt in enumerate(_as_list(policy["Statement"])):
        sid = stmt.get("Sid", f"statement {i}")
        if "NotAction" in stmt or "NotResource" in stmt:
            raise ValueError("this checker does not model NotAction or NotResource")
        if not any(action_matches(p, request.action) for p in _as_list(stmt["Action"])):
            trace.append(f"{sid}: action does not match")
            continue
        if not any(wildcard_match(p, request.resource) for p in _as_list(stmt["Resource"])):
            trace.append(f"{sid}: action matches, resource does not")
            continue
        ok, why = condition_holds(stmt.get("Condition"), request.context)
        if not ok:
            trace.append(f"{sid}: action and resource match, but {why}")
            continue
        trace.append(f"{sid}: applies with Effect {stmt['Effect']}")
        if stmt["Effect"] == "Deny" and deny_by is None:
            deny_by = sid
        elif stmt["Effect"] == "Allow" and allow_by is None:
            allow_by = sid
    if deny_by:
        return Decision(False, "explicit deny", deny_by, trace)
    if allow_by:
        return Decision(True, "allow", allow_by, trace)
    return Decision(False, "implicit deny", None, trace)


# ----------------------------------------------------- Bedrock request sets
def project_arn(region: str, account: str, project_id: str = "*") -> str:
    """ARN of a Bedrock project. ``*`` means every project in the account and Region.

    The Converse reference says the call needs permission "on both the inference
    target and the project". The ID of the default project is not documented on
    the pages this lesson cites, so the examples use ``project/*`` and say so.
    """
    return f"arn:aws:bedrock:{region}:{account}:project/{project_id}"


def invoke_requests(profile_id: str, source_region: str, routed_regions: list[str],
                    account: str = ACCOUNT, streaming: bool = False,
                    project_id: str | None = "default-project-id") -> list[Request]:
    """What IAM is asked when Converse runs through a geographic inference profile.

    The profile ID is ``<prefix>.<model id>``; the foundation model's ID is the
    part after the first dot. The call needs permission on the profile, on the
    foundation model in every Region the profile may route to, and on the
    project. ``streaming=True`` is ConverseStream, which uses a different action.
    ``project_id`` is a placeholder name; pass ``None`` to leave the project out.
    """
    action = "bedrock:InvokeModelWithResponseStream" if streaming else "bedrock:InvokeModel"
    model_id = profile_id.split(".", 1)[1]
    profile = inference_profile_arn(source_region, account, profile_id)
    requests = [Request(action, profile)]
    requests += [Request(action, foundation_model_arn(region, model_id),
                         {"bedrock:InferenceProfileArn": profile}) for region in routed_regions]
    if project_id is not None:
        requests.append(Request(action, project_arn(source_region, account, project_id)))
    return requests


def least_privilege_policy(profile_id: str, source_region: str, routed_regions: list[str],
                           account: str = ACCOUNT, streaming: bool = False,
                           project_id: str | None = "*") -> dict:
    """Allow invoking one model through one profile, and nothing else in Bedrock."""
    actions = ["bedrock:InvokeModel"] + (["bedrock:InvokeModelWithResponseStream"] if streaming else [])
    model_id = profile_id.split(".", 1)[1]
    profile = inference_profile_arn(source_region, account, profile_id)
    first = [profile] + ([project_arn(source_region, account, project_id)] if project_id else [])
    return {"Version": "2012-10-17", "Statement": [
        {"Sid": "InvokeThroughProfile", "Effect": "Allow", "Action": actions, "Resource": first},
        {"Sid": "ModelOnlyViaProfile", "Effect": "Allow", "Action": actions,
         "Resource": [foundation_model_arn(r, model_id) for r in routed_regions],
         # The key's type is ARN in the service authorization reference, and the IAM
         # operator page recommends ARN operators for ARN values.
         "Condition": {"ArnEquals": {"bedrock:InferenceProfileArn": profile}}}]}


def check_all(policy: dict, requests: list[Request]) -> list[tuple[Request, Decision]]:
    return [(r, evaluate(policy, r)) for r in requests]


def audit(policy: dict) -> list[str]:
    """Plain-language warnings about statements that grant more than one application needs."""
    warnings = []
    for i, stmt in enumerate(_as_list(policy["Statement"])):
        if stmt.get("Effect") != "Allow":
            continue
        sid = stmt.get("Sid", f"statement {i}")
        for action in _as_list(stmt["Action"]):
            if action in ("*", "bedrock:*"):
                warnings.append(f"{sid}: Action {action!r} allows every Bedrock operation, "
                                "including deleting guardrails and changing logging")
        for resource in _as_list(stmt["Resource"]):
            if resource == "*":
                warnings.append(f"{sid}: Resource '*' allows every model, profile and guardrail in every Region")
            elif "foundation-model/*" in resource:
                warnings.append(f"{sid}: {resource} allows every foundation model, including the most expensive")
    return warnings
