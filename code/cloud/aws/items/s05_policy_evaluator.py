# A TEACHING MODEL of IAM policy evaluation for one account and
# identity-based policies only. It is NOT AWS's full logic: it ignores
# SCPs, RCPs, permissions boundaries, session policies, resource-based
# policies, NotAction/NotResource, policy variables and most operators.
import re


def as_list(value):
    return value if isinstance(value, list) else [value]


def wildcard_match(pattern, text, ignore_case=False):
    """'*' matches any run of characters, '?' matches one character."""
    regex = "".join(".*" if c == "*" else "." if c == "?" else re.escape(c)
                    for c in pattern)
    flags = re.IGNORECASE if ignore_case else 0
    return re.fullmatch(regex, text, flags) is not None


def condition_holds(condition, context):
    """Every operator block must hold (AND); any listed value may match (OR)."""
    context = {key.casefold(): value for key, value in context.items()}
    for operator, pairs in condition.items():
        for key, wanted in pairs.items():
            key = key.casefold()         # IAM condition-key names ignore case; values do not
            if key not in context:       # a missing key never satisfies these operators
                return False
            actual, wanted = context[key], as_list(wanted)
            if operator == "StringEquals":
                ok = any(actual == w for w in wanted)
            elif operator == "StringLike":
                ok = any(wildcard_match(w, actual) for w in wanted)
            elif operator == "Bool":
                ok = any(str(actual).lower() == str(w).lower() for w in wanted)
            elif operator == "NumericLessThan":
                ok = any(float(actual) < float(w) for w in wanted)
            else:
                raise ValueError(f"operator not in this teaching model: {operator}")
            if not ok:
                return False
    return True


def statement_applies(statement, action, resource, context):
    return (any(wildcard_match(a, action, ignore_case=True)    # actions ignore case
                for a in as_list(statement["Action"]))
            and any(wildcard_match(r, resource)                 # ARNs keep case
                    for r in as_list(statement["Resource"]))
            and condition_holds(statement.get("Condition", {}), context))


def evaluate(policies, action, resource, context=None):
    """Return 'EXPLICIT DENY', 'ALLOW' or 'IMPLICIT DENY' (the default)."""
    context = context or {}
    matching = [s for p in policies for s in as_list(p["Statement"])
                if statement_applies(s, action, resource, context)]
    if any(s["Effect"] == "Deny" for s in matching):
        return "EXPLICIT DENY"           # step 1: any matching Deny wins
    if any(s["Effect"] == "Allow" for s in matching):
        return "ALLOW"                   # step 2: otherwise a matching Allow
    return "IMPLICIT DENY"               # step 3: nothing matched: denied by default


BUCKET = "arn:aws:s3:::lesson-data-123456789012"
reader = {"Version": "2012-10-17", "Statement": [
    {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"],
     "Resource": BUCKET + "/runs/*"},
    {"Effect": "Allow", "Action": "s3:ListBucket", "Resource": BUCKET}]}
guard = {"Version": "2012-10-17", "Statement": [
    {"Effect": "Deny", "Action": "s3:*", "Resource": [BUCKET, BUCKET + "/*"],
     "Condition": {"Bool": {"aws:SecureTransport": "false"}}}]}
tls = {"aws:SecureTransport": "true"}

cases = [
    ("s3:GetObject", BUCKET + "/runs/a.json", tls),
    ("S3:getobject", BUCKET + "/runs/a.json", tls),
    ("s3:GetObject", BUCKET + "/secrets/key.txt", tls),
    ("s3:DeleteObject", BUCKET + "/runs/a.json", tls),
    ("s3:GetObject", BUCKET + "/runs/a.json", {"aws:SecureTransport": "false"}),
    ("s3:GetObject", BUCKET + "/RUNS/a.json", tls),
]
for action, resource, context in cases:
    decision = evaluate([reader, guard], action, resource, context)
    print(f"{decision:<14} {action:<16} {resource.split(':::')[1]}"
          f"  TLS={context['aws:SecureTransport']}")
