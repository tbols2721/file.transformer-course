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

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from moto import mock_aws

with mock_aws():
    s3 = boto3.client("s3")

    # 1. The generic way: catch ClientError and read the error code.
    try:
        s3.get_object(Bucket="no-such-bucket-for-lesson", Key="a.txt")
    except ClientError as err:
        error = err.response["Error"]
        print("message:", err)
        print("code   :", error["Code"])
        print("HTTP   :", err.response["ResponseMetadata"]["HTTPStatusCode"])

    # 2. The typed way: the client exposes one exception class per error code.
    s3.create_bucket(Bucket="lesson-errors-123456789012")
    try:
        s3.get_object(Bucket="lesson-errors-123456789012", Key="missing.txt")
    except s3.exceptions.NoSuchKey as err:
        print("typed  :", type(err).__name__, "->", err.response["Error"]["Code"])

    # 3. A parameter error is caught BEFORE any request is sent.
    try:
        s3.get_object(Bucket="lesson-errors-123456789012")      # Key missing
    except Exception as err:
        print("local  :", type(err).__name__)
        for line in str(err).splitlines():
            print("        ", line)

    s3.delete_bucket(Bucket="lesson-errors-123456789012")

# Retries: how many attempts a client makes on throttling or 5xx errors.
patient = boto3.client("s3", config=Config(
    retries={"mode": "standard", "total_max_attempts": 3}))
print("retry config:", patient.meta.config.retries)
