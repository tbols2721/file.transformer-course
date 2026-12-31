"""org_model.py -- a TEACHING MODEL of AWS Organizations and service control policies.

It answers one question: "may this principal in this account call this action?"
when the only inputs are (1) the service control policies (SCPs) attached on the
path from the organization root to the account and (2) the principal's IAM
identity policy.

Rules it implements (from the AWS Organizations and IAM documentation, cited in
the lesson):

* An explicit Deny in any SCP on the path, or in the identity policy, wins.
* An SCP never grants anything. At EVERY level of the path (root, each OU, the
  account itself) at least one attached SCP must Allow the action; otherwise
  the action is implicitly denied by that level.
* Inside those limits, the identity policy must Allow the action.
* SCPs do not apply to principals in the management account, nor to
  service-linked roles.

Deliberately left out (so do not use this to decide a real access question):
resource-based policies, resource control policies (RCPs), permissions
boundaries, session policies, most condition operators, NotResource, ARNs with
partial wildcards, and the rest of the real evaluation engine. Use the IAM
policy simulator or IAM Access Analyzer on a real account for real answers.

Importing this module has no side effects.
"""
from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field


# --------------------------------------------------------------------------- tree
@dataclass
class Node:
    """A root, an organizational unit (OU) or an account in the organization tree."""

    name: str
    kind: str  # "root" | "ou" | "account"
    parent: "Node | None" = None
    scps: list[dict] = field(default_factory=list)
    children: list["Node"] = field(default_factory=list)
    management: bool = False  # True only for the management account

    def add(self, name: str, kind: str, management: bool = False) -> "Node":
        child = Node(name=name, kind=kind, parent=self, management=management)
        self.children.append(child)
        return child

    def path(self) -> list["Node"]:
        """Nodes from the root down to this node, root first."""
        out: list[Node] = []
        node: Node | None = self
        while node is not None:
            out.append(node)
            node = node.parent
        return list(reversed(out))

    def find(self, name: str) -> "Node":
        if self.name == name:
            return self
        for child in self.children:
            try:
                return child.find(name)
            except KeyError:
                pass
        raise KeyError(name)

    def render(self, indent: int = 0) -> str:
        """An indented picture of the tree with the SCP names at each node."""
        names = ",".join(p.get("Name", "?") for p in self.scps) or "-"
        tag = " (management)" if self.management else ""
        lines = [f"{'  ' * indent}{self.kind}:{self.name}{tag}  SCPs=[{names}]"]
        for child in self.children:
            lines.append(child.render(indent + 1))
        return "\n".join(lines)


# ------------------------------------------------------------------ statements
FULL_AWS_ACCESS = {
    "Name": "FullAWSAccess",
    "Version": "2012-10-17",
    "Statement": [{"Effect": "Allow", "Action": "*", "Resource": "*"}],
}


def _as_list(value) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def action_matches(pattern: str, action: str) -> bool:
    """IAM action matching: case-insensitive, '*' and '?' wildcards."""
    return fnmatch.fnmatchcase(action.lower(), pattern.lower())


def _condition_holds(condition: dict | None, context: dict) -> bool:
    """Supports StringEquals and StringNotEquals on single-valued context keys.

    A key absent from the request context makes StringEquals false and
    StringNotEquals true; this mirrors IAM for these two operators without the
    ...IfExists variants. Any other operator raises, so the model never
    silently pretends to understand a condition.
    """
    if not condition:
        return True
    for operator, pairs in condition.items():
        for key, expected in pairs.items():
            allowed = [str(v) for v in _as_list(expected)]
            actual = context.get(key)
            if operator == "StringEquals":
                if actual is None or str(actual) not in allowed:
                    return False
            elif operator == "StringNotEquals":
                if actual is not None and str(actual) in allowed:
                    return False
            else:
                raise NotImplementedError(f"teaching model does not evaluate {operator}")
    return True


def statement_applies(stmt: dict, action: str, context: dict) -> bool:
    """True if this statement covers the action (Action/NotAction) and its condition holds."""
    if "Action" in stmt:
        covered = any(action_matches(p, action) for p in _as_list(stmt["Action"]))
    elif "NotAction" in stmt:
        covered = not any(action_matches(p, action) for p in _as_list(stmt["NotAction"]))
    else:
        covered = False
    return covered and _condition_holds(stmt.get("Condition"), context)


def _effects(policy: dict, action: str, context: dict) -> set[str]:
    return {s["Effect"] for s in _as_list(policy.get("Statement")) if statement_applies(s, action, context)}


# ------------------------------------------------------------------ evaluation
@dataclass
class Decision:
    allowed: bool
    reason: str

    def __str__(self) -> str:
        return f"{'ALLOW' if self.allowed else 'DENY '}  {self.reason}"


def evaluate(account: Node, identity_policy: dict, action: str,
             context: dict | None = None, service_linked_role: bool = False) -> Decision:
    """Decide one request. See the module docstring for what is and is not modelled."""
    if account.kind != "account":
        raise ValueError("evaluate() takes an account node")
    context = context or {}
    scps_apply = not account.management and not service_linked_role
    if scps_apply:
        # 1. explicit deny anywhere on the path
        for node in account.path():
            for scp in node.scps:
                if "Deny" in _effects(scp, action, context):
                    return Decision(False, f"explicit Deny in SCP {scp.get('Name')} at {node.kind}:{node.name}")
    if "Deny" in _effects(identity_policy, action, context):
        return Decision(False, "explicit Deny in the identity policy")
    if scps_apply:
        # 2. every level must allow
        for node in account.path():
            if not any("Allow" in _effects(scp, action, context) for scp in node.scps):
                return Decision(False, f"no SCP at {node.kind}:{node.name} allows {action} (implicit deny)")
    # 3. the identity policy must grant it
    if "Allow" in _effects(identity_policy, action, context):
        why = "SCPs do not apply" if not scps_apply else "every SCP level allows it"
        return Decision(True, f"identity policy allows it and {why}")
    return Decision(False, "identity policy does not allow it (implicit deny)")


def example_organization() -> Node:
    """The reference layout used in the lesson, with three SCPs."""
    deny_leave = {
        "Name": "DenyLeaveOrg",
        "Version": "2012-10-17",
        "Statement": [{"Effect": "Deny", "Action": "organizations:LeaveOrganization", "Resource": "*"}],
    }
    protect_trail = {
        "Name": "ProtectCloudTrail",
        "Version": "2012-10-17",
        "Statement": [{"Effect": "Deny",
                       "Action": ["cloudtrail:StopLogging", "cloudtrail:DeleteTrail"],
                       "Resource": "*"}],
    }
    region_lock = {
        "Name": "AllowedRegionsOnly",
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Deny",
            "NotAction": ["iam:*", "organizations:*", "sts:*", "budgets:*", "support:*"],
            "Resource": "*",
            "Condition": {"StringNotEquals": {"aws:RequestedRegion": ["us-east-1", "us-west-2"]}},
        }],
    }
    sandbox_allowlist = {
        "Name": "SandboxServices",
        "Version": "2012-10-17",
        "Statement": [{"Effect": "Allow",
                       "Action": ["s3:*", "lambda:*", "dynamodb:*", "bedrock:*", "logs:*",
                                  "cloudwatch:*", "iam:*", "sts:*"],
                       "Resource": "*"}],
    }
    root = Node("r-root", "root", scps=[FULL_AWS_ACCESS, deny_leave])
    root.add("management", "account", management=True)
    security = root.add("Security", "ou")
    security.scps = [FULL_AWS_ACCESS, protect_trail]
    for name in ("log-archive", "security-tooling"):
        security.add(name, "account").scps = [FULL_AWS_ACCESS]
    infra = root.add("Infrastructure", "ou")
    infra.scps = [FULL_AWS_ACCESS, protect_trail]
    infra.add("shared-services", "account").scps = [FULL_AWS_ACCESS]
    sandbox = root.add("Sandbox", "ou")
    sandbox.scps = [sandbox_allowlist]
    sandbox.add("sandbox-alice", "account").scps = [FULL_AWS_ACCESS]
    workloads = root.add("Workloads", "ou")
    workloads.scps = [FULL_AWS_ACCESS, protect_trail, region_lock]
    for name in ("dev", "stage", "prod"):
        workloads.add(name, "account").scps = [FULL_AWS_ACCESS]
    return root


# The broadest possible identity policy. It exists here ONLY to show that SCPs cap
# even it; never attach a policy like this to a real role or user.
WIDEST_POLICY_DEMO_ONLY = {
    "Version": "2012-10-17",
    "Statement": [{"Effect": "Allow", "Action": "*", "Resource": "*"}],
}


if __name__ == "__main__":  # pragma: no cover - demo
    org = example_organization()
    print(org.render())
