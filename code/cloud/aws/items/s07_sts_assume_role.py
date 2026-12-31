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
from datetime import datetime, timezone

import boto3
from moto import mock_aws

with mock_aws():
    iam = boto3.client("iam")
    trust = {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow",
        "Principal": {"AWS": "arn:aws:iam::123456789012:root"},
        "Action": "sts:AssumeRole"}]}
    role_arn = iam.create_role(RoleName="lesson-analyst",
                               AssumeRolePolicyDocument=json.dumps(trust))["Role"]["Arn"]

    sts = boto3.client("sts")
    print("before:", sts.get_caller_identity()["Arn"])
    response = sts.assume_role(RoleArn=role_arn,
                               RoleSessionName="ada-reading-logs",
                               DurationSeconds=900)       # 15 minutes
    creds = response["Credentials"]
    print("fields  :", sorted(creds))
    print("key id starts with:", creds["AccessKeyId"][:4])
    minutes_left = (creds["Expiration"] - datetime.now(timezone.utc)).total_seconds() / 60
    print(f"expires in about {round(minutes_left)} minutes")
    print("assumed-role ARN:", response["AssumedRoleUser"]["Arn"])

    # A new client that signs requests with the temporary credentials:
    as_role = boto3.client("sts",
                           aws_access_key_id=creds["AccessKeyId"],
                           aws_secret_access_key=creds["SecretAccessKey"],
                           aws_session_token=creds["SessionToken"])
    print("after :", as_role.get_caller_identity()["Arn"])
