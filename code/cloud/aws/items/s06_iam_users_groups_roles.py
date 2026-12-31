# --- Safety preamble (section 4.3): dummy keys, empty config files, no real AWS ---
import atexit
import os
import tempfile

fd, EMPTY = tempfile.mkstemp(prefix="aws-lesson-")   # a new, empty temporary file
os.close(fd)
atexit.register(os.remove, EMPTY)                    # delete it when Python exits
os.environ.update({
    "AWS_ACCESS_KEY_ID": "testing",
    "AWS_SECRET_ACCESS_KEY": "testing",
    "AWS_DEFAULT_REGION": "us-east-1",
    "AWS_EC2_METADATA_DISABLED": "true",
    "AWS_CONFIG_FILE": EMPTY,
    "AWS_SHARED_CREDENTIALS_FILE": EMPTY,
})
os.environ.pop("AWS_PROFILE", None)
os.environ.pop("AWS_SESSION_TOKEN", None)
# --- end of preamble ---

import json

import boto3
from moto import mock_aws

with mock_aws():
    iam = boto3.client("iam")

    # A group holds permissions; users join groups. A group is not a principal.
    iam.create_group(GroupName="lesson-readers")
    iam.put_group_policy(
        GroupName="lesson-readers", PolicyName="read-lesson-bucket",
        PolicyDocument=json.dumps({"Version": "2012-10-17", "Statement": [{
            "Effect": "Allow", "Action": "s3:GetObject",
            "Resource": "arn:aws:s3:::lesson-data-123456789012/*"}]}))
    user = iam.create_user(UserName="ada")["User"]
    iam.add_user_to_group(GroupName="lesson-readers", UserName="ada")
    print("user ARN :", user["Arn"])
    print("ada's groups:", [g["GroupName"] for g in
                            iam.list_groups_for_user(UserName="ada")["Groups"]])

    # A role has no password and no keys. Its TRUST policy says who may assume it.
    trust = {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow",
        "Principal": {"AWS": "arn:aws:iam::123456789012:root"},
        "Action": "sts:AssumeRole"}]}
    role = iam.create_role(RoleName="lesson-analyst",
                           AssumeRolePolicyDocument=json.dumps(trust),
                           MaxSessionDuration=3600)["Role"]
    # Its PERMISSIONS policy says what the role may do once assumed.
    iam.put_role_policy(
        RoleName="lesson-analyst", PolicyName="list-lesson-bucket",
        PolicyDocument=json.dumps({"Version": "2012-10-17", "Statement": [{
            "Effect": "Allow", "Action": "s3:ListBucket",
            "Resource": "arn:aws:s3:::lesson-data-123456789012"}]}))
    print("role ARN :", role["Arn"])
    print("trusted principal:",
          role["AssumeRolePolicyDocument"]["Statement"][0]["Principal"])
    print("role inline policies:",
          iam.list_role_policies(RoleName="lesson-analyst")["PolicyNames"])
    print("ada's access keys:",
          iam.list_access_keys(UserName="ada")["AccessKeyMetadata"])
