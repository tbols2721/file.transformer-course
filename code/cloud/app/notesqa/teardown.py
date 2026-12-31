"""teardown.py -- find everything the service created, delete it in order, prove it is gone.

Every resource carries the tag Project=<project>, and its name starts with
<project>-. ``inventory`` lists what exists; ``teardown`` deletes in an order
that respects dependencies (the thing that points before the thing pointed at);
``inventory`` again is the proof.

The functions take a dict of boto3 clients, so the lesson runs them against moto.
Importing this module has no side effects.
"""
from __future__ import annotations

ORDER = ["event source mappings", "api", "functions", "alarms", "queues", "log groups",
         "bucket objects", "buckets", "tables", "role policies", "roles"]


def inventory(c: dict, project: str) -> dict[str, list[str]]:
    """Every resource whose name starts with the project name, grouped by kind."""
    prefix = f"{project}-"
    found: dict[str, list[str]] = {kind: [] for kind in ORDER}
    functions = [f["FunctionName"] for page in c["lambda"].get_paginator("list_functions").paginate()
                 for f in page["Functions"] if f["FunctionName"].startswith(prefix)]
    found["functions"] = functions
    for name in functions:
        for page in c["lambda"].get_paginator("list_event_source_mappings").paginate(FunctionName=name):
            found["event source mappings"] += [m["UUID"] for m in page["EventSourceMappings"]]
    if "apigatewayv2" in c:          # optional: the lesson's mock run has no API Gateway client
        found["api"] = [a["ApiId"] for a in c["apigatewayv2"].get_apis().get("Items", []) if a["Name"].startswith(prefix)]
    found["alarms"] = [a["AlarmName"] for page in c["cloudwatch"].get_paginator("describe_alarms").paginate(
        AlarmNamePrefix=prefix) for a in page["MetricAlarms"]]
    found["queues"] = c["sqs"].list_queues(QueueNamePrefix=prefix).get("QueueUrls", [])
    found["log groups"] = [g["logGroupName"] for page in c["logs"].get_paginator("describe_log_groups").paginate(
        logGroupNamePrefix=f"/aws/lambda/{prefix}") for g in page["logGroups"]]
    buckets = [b["Name"] for b in c["s3"].list_buckets()["Buckets"] if b["Name"].startswith(prefix)]
    found["buckets"] = buckets
    for bucket in buckets:
        for page in c["s3"].get_paginator("list_object_versions").paginate(Bucket=bucket):
            for entry in page.get("Versions", []) + page.get("DeleteMarkers", []):
                found["bucket objects"].append(f"{bucket}/{entry['Key']}@{entry['VersionId']}")
    found["tables"] = [t for page in c["dynamodb"].get_paginator("list_tables").paginate()
                       for t in page["TableNames"] if t.startswith(prefix)]
    roles = sorted(r["RoleName"] for page in c["iam"].get_paginator("list_roles").paginate()
                   for r in page["Roles"] if r["RoleName"].startswith(prefix))     # sorted: the listing order is not fixed
    found["roles"] = roles
    for role in roles:
        found["role policies"] += [f"{role}/{p}" for p in c["iam"].list_role_policies(RoleName=role)["PolicyNames"]]
    return found


def count(found: dict[str, list[str]]) -> int:
    return sum(len(items) for items in found.values())


def teardown(c: dict, project: str, log=print) -> None:
    """Delete everything ``inventory`` finds, in ORDER."""
    found = inventory(c, project)
    for uuid in found["event source mappings"]:
        c["lambda"].delete_event_source_mapping(UUID=uuid)
    for api_id in found["api"]:
        c["apigatewayv2"].delete_api(ApiId=api_id)
    for name in found["functions"]:
        c["lambda"].delete_function(FunctionName=name)
    if found["alarms"]:
        c["cloudwatch"].delete_alarms(AlarmNames=found["alarms"])
    for url in found["queues"]:
        c["sqs"].delete_queue(QueueUrl=url)
    for group in found["log groups"]:
        c["logs"].delete_log_group(logGroupName=group)
    for entry in found["bucket objects"]:
        bucket, rest = entry.split("/", 1)
        key, version = rest.rsplit("@", 1)
        c["s3"].delete_object(Bucket=bucket, Key=key, VersionId=version)
    for bucket in found["buckets"]:
        c["s3"].delete_bucket(Bucket=bucket)
    for table in found["tables"]:
        c["dynamodb"].delete_table(TableName=table)
    for entry in found["role policies"]:
        role, policy = entry.split("/", 1)
        c["iam"].delete_role_policy(RoleName=role, PolicyName=policy)
    for role in found["roles"]:
        c["iam"].delete_role(RoleName=role)
    for kind in ORDER:
        if found[kind]:
            log(f"deleted {len(found[kind]):>2}  {kind}")
