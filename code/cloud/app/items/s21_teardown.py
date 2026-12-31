"""Section 13: delete everything in dependency order, then prove nothing is left. All in moto."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # code/cloud/app, where the package lives
import offline

offline.make_safe()     # dummy keys, empty config files, no metadata lookup: BEFORE boto3 is imported

from botocore.exceptions import ClientError
from moto import mock_aws

import harness
from notesqa import teardown

with mock_aws():
    c = harness.clients()
    harness.deploy_in_moto(c)

    before = teardown.inventory(c, "notesqa")
    print("before:")
    for kind in teardown.ORDER:
        if before[kind]:
            sample = before[kind][0].split("/")[-1][:44]
            print(f"   {len(before[kind]):>2}  {kind:<22} e.g. {sample}")
    print(f"   {teardown.count(before)} things in total")

    print()
    print("what happens if you delete in the wrong order:")
    for label, call in (("role before its policy", lambda: c["iam"].delete_role(RoleName="notesqa-dev-api")),
                        ("bucket before its objects", lambda: c["s3"].delete_bucket(
                            Bucket="notesqa-dev-documents-123456789012"))):
        try:
            call()
        except ClientError as err:
            print(f"   {label}: {err.response['Error']['Code']} - {err.response['Error']['Message']}")

    print()
    teardown.teardown(c, "notesqa", log=lambda line: print("  ", line))

    after = teardown.inventory(c, "notesqa")
    print()
    print("after :", {kind: len(items) for kind, items in after.items() if items} or "nothing left",
          f"({teardown.count(after)} things)")
    tagged = c["lambda"].list_functions()["Functions"]
    print("second look, by a different route: functions", len(tagged), "| tables",
          len(c["dynamodb"].list_tables()["TableNames"]), "| queues", len(c["sqs"].list_queues().get("QueueUrls", [])),
          "| buckets", len(c["s3"].list_buckets()["Buckets"]), "| roles", len(c["iam"].list_roles()["Roles"]))
    teardown.teardown(c, "notesqa", log=lambda line: print("  ", line))
    print("running teardown a second time deletes nothing and raises nothing: it is idempotent")
