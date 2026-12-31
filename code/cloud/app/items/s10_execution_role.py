"""Section 6: the two execution roles, least privilege, checked request by request."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # code/cloud/app, where the package lives
from notesqa import policy

n = policy.Names()
api, worker = policy.api_role_policy(n), policy.worker_role_policy(n)
print(json.dumps(api, indent=1))

via_profile = {"bedrock:InferenceProfileArn": n.profile_arn}
other_table = n.table_arn.replace("notesqa-dev", "payroll")
requests = [
    ("dynamodb:Query", n.table_arn, {}),
    ("dynamodb:PutItem", n.table_arn, {}),
    ("dynamodb:UpdateItem", n.table_arn, {}),
    ("dynamodb:Scan", n.table_arn, {}),
    ("dynamodb:DeleteTable", n.table_arn, {}),
    ("dynamodb:Query", other_table, {}),
    ("sqs:SendMessage", n.queue_arn, {}),
    ("sqs:ReceiveMessage", n.queue_arn, {}),
    ("sqs:DeleteMessage", n.queue_arn, {}),
    ("bedrock:InvokeModel", n.profile_arn, {}),
    ("bedrock:InvokeModel", n.model_arns()[1], via_profile),
    ("bedrock:InvokeModel", n.model_arns()[1], {}),
    ("bedrock:InvokeModelWithResponseStream", n.profile_arn, {}),
    ("logs:PutLogEvents", n.log_arn(n.api_function), {}),
    ("logs:PutLogEvents", n.log_arn(n.worker_function), {}),
    ("xray:PutTraceSegments", "*", {}),
    ("s3:GetObject", "arn:aws:s3:::notesqa-dev-documents-123456789012/users/user-ada/x.txt", {}),
    ("iam:PassRole", f"arn:aws:iam::{n.account}:role/admin", {}),
]
print()
print(f"{'action':<40}{'resource (shortened)':<46}{'api role':<10}{'worker role'}")
for action, resource, context in requests:
    short = resource.split(":", 5)[-1][:36] + (" +profile" if context else "")
    a, w = policy.evaluate(api, action, resource, context)[0], policy.evaluate(worker, action, resource, context)[0]
    print(f"{action:<40}{short:<46}{a:<10}{w}")

print()
print("why:", policy.evaluate(api, "dynamodb:Scan", n.table_arn))
print("why:", policy.evaluate(worker, "sqs:SendMessage", n.queue_arn))
print("lint, api role   :", policy.lint(api) or "no findings")
print("lint, worker role:", policy.lint(worker) or "no findings")

lazy = {"Version": "2012-10-17", "Statement": [
    {"Sid": "EverythingDynamo", "Effect": "Allow", "Action": "dynamodb:*", "Resource": "*"}]}
print("lint, lazy policy:", policy.lint(lazy))
print("lazy policy lets the function delete the payroll table:", policy.evaluate(lazy, "dynamodb:DeleteTable", other_table)[0])
