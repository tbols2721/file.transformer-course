import json

policy_text = """
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "ListOnlyTheLessonBucket",
      "Effect": "Allow",
      "Action": "s3:ListBucket",
      "Resource": "arn:aws:s3:::lesson-data-123456789012"
    },
    {
      "Sid": "ReadWriteObjectsUnderRuns",
      "Effect": "Allow",
      "Action": ["s3:GetObject", "s3:PutObject"],
      "Resource": "arn:aws:s3:::lesson-data-123456789012/runs/*"
    },
    {
      "Sid": "DenyAnyRequestWithoutTLS",
      "Effect": "Deny",
      "Action": "s3:*",
      "Resource": ["arn:aws:s3:::lesson-data-123456789012",
                   "arn:aws:s3:::lesson-data-123456789012/*"],
      "Condition": {"Bool": {"aws:SecureTransport": "false"}}
    }
  ]
}
"""


def as_list(value):
    return value if isinstance(value, list) else [value]


def read_aloud(statement):
    verb = "allows" if statement["Effect"] == "Allow" else "denies"
    actions = " and ".join(as_list(statement["Action"]))
    resources = " and ".join(as_list(statement["Resource"]))
    sentence = f"This statement {verb} {actions} on {resources}"
    for operator, pairs in statement.get("Condition", {}).items():
        for key, value in pairs.items():
            sentence += f", only when {key} {operator} {value!r}"
    return sentence + "."


policy = json.loads(policy_text)        # a policy is JSON text; parse it first
print("Version:", policy["Version"])
for number, statement in enumerate(policy["Statement"], start=1):
    print(f"{number}. [{statement.get('Sid', 'no Sid')}]")
    print("  ", read_aloud(statement))
