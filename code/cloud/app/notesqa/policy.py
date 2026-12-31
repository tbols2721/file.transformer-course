"""policy.py -- least-privilege execution roles, and a small evaluator to check them.

``api_role_policy`` and ``worker_role_policy`` build the two permission policies
action by action and resource by resource. ``evaluate`` is a TEACHING MODEL of
IAM's decision for one identity-based policy in one account: an explicit Deny
wins, then an Allow, otherwise the request is denied by default. It understands
``*`` and ``?`` wildcards and the ``StringEquals`` / ``StringLike`` /
``ForAllValues:StringLike`` condition operators used here. It does not model
resource-based policies, permissions boundaries or service control policies.

Importing this module has no side effects.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Actions for which the Service Authorization Reference lists no resource type: a policy can only
# name them with "Resource": "*". Active tracing needs these two (section 10.3).
NO_RESOURCE_TYPE = frozenset({"xray:PutTraceSegments", "xray:PutTelemetryRecords"})

TRUST_POLICY = {"Version": "2012-10-17", "Statement": [{
    "Effect": "Allow", "Principal": {"Service": "lambda.amazonaws.com"}, "Action": "sts:AssumeRole"}]}


@dataclass(frozen=True)
class Names:
    account: str = "123456789012"
    region: str = "us-east-1"
    table: str = "notesqa-dev"
    queue: str = "notesqa-dev-jobs"
    api_function: str = "notesqa-dev-api"
    worker_function: str = "notesqa-dev-worker"
    profile: str = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    profile_regions: tuple = ("us-east-1", "us-east-2", "us-west-2")

    @property
    def table_arn(self) -> str:
        return f"arn:aws:dynamodb:{self.region}:{self.account}:table/{self.table}"

    @property
    def queue_arn(self) -> str:
        return f"arn:aws:sqs:{self.region}:{self.account}:{self.queue}"

    @property
    def profile_arn(self) -> str:
        return f"arn:aws:bedrock:{self.region}:{self.account}:inference-profile/{self.profile}"

    def log_arn(self, function: str) -> str:
        return f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/lambda/{function}:*"

    def model_arns(self) -> list[str]:
        base = self.profile.split(".", 1)[1]          # drop the "us." routing prefix
        return [f"arn:aws:bedrock:{r}::foundation-model/{base}" for r in self.profile_regions]


def _logs(n: Names, function: str) -> dict:
    return {"Sid": "WriteOwnLogs", "Effect": "Allow",
            "Action": ["logs:CreateLogStream", "logs:PutLogEvents"], "Resource": n.log_arn(function)}


def _bedrock(n: Names) -> list[dict]:
    return [
        {"Sid": "InvokeThroughProfile", "Effect": "Allow", "Action": "bedrock:InvokeModel",
         "Resource": [n.profile_arn, f"arn:aws:bedrock:{n.region}:{n.account}:project/*"]},
        {"Sid": "FoundationModelOnlyViaProfile", "Effect": "Allow", "Action": "bedrock:InvokeModel",
         "Resource": n.model_arns(),
         "Condition": {"StringEquals": {"bedrock:InferenceProfileArn": n.profile_arn}}},
    ]


def api_role_policy(n: Names = Names()) -> dict:
    """What the API function may do: read and write items, send to the queue, call one model, log, trace."""
    return {"Version": "2012-10-17", "Statement": [
        _logs(n, n.api_function),
        {"Sid": "ItemsInOneTable", "Effect": "Allow",
         "Action": ["dynamodb:GetItem", "dynamodb:PutItem", "dynamodb:Query"], "Resource": n.table_arn},
        {"Sid": "SendJobs", "Effect": "Allow", "Action": "sqs:SendMessage", "Resource": n.queue_arn},
        *_bedrock(n),
        {"Sid": "SendTraces", "Effect": "Allow",            # the API function has Active tracing on
         "Action": sorted(NO_RESOURCE_TYPE), "Resource": "*"},
    ]}


def worker_role_policy(n: Names = Names()) -> dict:
    """What the worker may do: take jobs off the queue, read and update items, call one model, log."""
    return {"Version": "2012-10-17", "Statement": [
        _logs(n, n.worker_function),
        {"Sid": "ItemsInOneTable", "Effect": "Allow",
         "Action": ["dynamodb:GetItem", "dynamodb:Query", "dynamodb:UpdateItem"], "Resource": n.table_arn},
        {"Sid": "ConsumeJobs", "Effect": "Allow",
         "Action": ["sqs:ReceiveMessage", "sqs:DeleteMessage", "sqs:GetQueueAttributes"], "Resource": n.queue_arn},
        *_bedrock(n),
    ]}


# ------------------------------------------------------------------ the evaluator
def as_list(value) -> list:
    return value if isinstance(value, list) else [value]


def wildcard_match(pattern: str, text: str, ignore_case: bool = False) -> bool:
    """IAM wildcards: '*' is any run of characters (even none), '?' is exactly one."""
    regex = "".join(".*" if c == "*" else "." if c == "?" else re.escape(c) for c in pattern)
    return re.fullmatch(regex, text, re.IGNORECASE | re.DOTALL if ignore_case else re.DOTALL) is not None


def condition_holds(condition: dict, context: dict) -> bool:
    for operator, pairs in condition.items():
        for key, expected in pairs.items():
            actual = context.get(key)
            if operator == "StringEquals":
                ok = actual is not None and actual in as_list(expected)
            elif operator == "StringLike":
                ok = actual is not None and any(wildcard_match(p, actual) for p in as_list(expected))
            elif operator == "ForAllValues:StringLike":
                ok = all(any(wildcard_match(p, v) for p in as_list(expected)) for v in as_list(actual or []))
            else:
                raise ValueError(f"condition operator {operator} is not modelled")
            if not ok:
                return False
    return True


def statement_applies(statement: dict, action: str, resource: str, context: dict) -> bool:
    if not any(wildcard_match(a, action, ignore_case=True) for a in as_list(statement["Action"])):
        return False          # action names are not case-sensitive
    if not any(wildcard_match(r, resource) for r in as_list(statement["Resource"])):
        return False          # resource ARNs are case-sensitive
    return condition_holds(statement.get("Condition", {}), context)


def evaluate(policy: dict, action: str, resource: str, context: dict | None = None) -> tuple[str, str]:
    """Return (decision, reason): 'Deny' if any Deny applies, else 'Allow' if any Allow applies,
    else 'Deny' by default (called an implicit deny)."""
    context = context or {}
    matching = [s for s in as_list(policy["Statement"]) if statement_applies(s, action, resource, context)]
    for statement in matching:
        if statement["Effect"] == "Deny":
            return "Deny", f"explicit deny in {statement.get('Sid', '(no Sid)')}"
    for statement in matching:
        if statement["Effect"] == "Allow":
            return "Allow", f"allowed by {statement.get('Sid', '(no Sid)')}"
    return "Deny", "implicit deny: no statement allows it"


def lint(policy: dict) -> list[str]:
    """Findings a reviewer would raise: wildcard actions, wildcard resources, service-wide grants."""
    findings = []
    for statement in as_list(policy["Statement"]):
        if statement["Effect"] != "Allow":
            continue
        sid = statement.get("Sid", "(no Sid)")
        for action in as_list(statement["Action"]):
            if action == "*" or action.endswith(":*"):
                findings.append(f"{sid}: wildcard action {action}")
        only_unscoped = all(action in NO_RESOURCE_TYPE for action in as_list(statement["Action"]))
        for resource in as_list(statement["Resource"]):
            if resource == "*" and not only_unscoped:   # '*' is the only choice for actions with no resource type
                findings.append(f"{sid}: resource is '*'")
    return findings
