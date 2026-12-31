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
from urllib.parse import parse_qs, urlsplit

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from moto import mock_aws

BUCKET = "lesson-data-123456789012"

with mock_aws():
    s3 = boto3.client("s3")
    s3.create_bucket(Bucket=BUCKET)
    s3.put_object(Bucket=BUCKET, Key="share/report.pdf", Body=b"%PDF-1.4 demo")

    # 1. Block Public Access: four switches, all on.
    s3.put_public_access_block(Bucket=BUCKET, PublicAccessBlockConfiguration={
        "BlockPublicAcls": True, "IgnorePublicAcls": True,
        "BlockPublicPolicy": True, "RestrictPublicBuckets": True})
    print("block public access:",
          s3.get_public_access_block(Bucket=BUCKET)["PublicAccessBlockConfiguration"])

    # 2. Encryption at rest, stated explicitly (real S3 already applies SSE-S3).
    s3.put_bucket_encryption(Bucket=BUCKET, ServerSideEncryptionConfiguration={
        "Rules": [{"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}]})
    rule = s3.get_bucket_encryption(Bucket=BUCKET)["ServerSideEncryptionConfiguration"]["Rules"][0]
    print("default encryption:", rule["ApplyServerSideEncryptionByDefault"]["SSEAlgorithm"])

    # 3. A bucket policy (resource-based) that refuses any request without TLS.
    policy = {"Version": "2012-10-17", "Statement": [{
        "Sid": "DenyInsecureTransport", "Effect": "Deny", "Principal": "*",
        "Action": "s3:*",
        "Resource": [f"arn:aws:s3:::{BUCKET}", f"arn:aws:s3:::{BUCKET}/*"],
        "Condition": {"Bool": {"aws:SecureTransport": "false"}}}]}
    s3.put_bucket_policy(Bucket=BUCKET, Policy=json.dumps(policy))
    stored = json.loads(s3.get_bucket_policy(Bucket=BUCKET)["Policy"])
    print("bucket policy statement:", stored["Statement"][0]["Sid"])
    try:                                  # boto3 uses HTTPS, so real S3 would accept this
        s3.put_object(Bucket=BUCKET, Key="share/second.txt", Body=b"hello")
        print("second put: accepted")
    except ClientError as err:
        print("second put refused by the mock:", err.response["Error"]["Code"])

    # 4. Lifecycle: move logs to Standard-IA after 30 days, delete after 365.
    s3.put_bucket_lifecycle_configuration(Bucket=BUCKET, LifecycleConfiguration={
        "Rules": [{"ID": "age-out-logs", "Status": "Enabled",
                   "Filter": {"Prefix": "logs/"},
                   "Transitions": [{"Days": 30, "StorageClass": "STANDARD_IA"}],
                   "Expiration": {"Days": 365}}]})
    for r in s3.get_bucket_lifecycle_configuration(Bucket=BUCKET)["Rules"]:
        print("lifecycle:", r["ID"], r["Transitions"][0], "expire after",
              r["Expiration"]["Days"], "days")

    # 5. A presigned URL: signed locally with your credentials, no request sent.
    params = {"Bucket": BUCKET, "Key": "share/report.pdf"}
    default_url = s3.generate_presigned_url("get_object", Params=params, ExpiresIn=3600)
    print("default client, query keys:", sorted(parse_qs(urlsplit(default_url).query)))
    signer = boto3.client("s3", config=Config(signature_version="s3v4"))
    url = signer.generate_presigned_url("get_object", Params=params, ExpiresIn=3600)
    parts = urlsplit(url)
    query = parse_qs(parts.query)
    print("host :", parts.netloc)
    print("path :", parts.path)
    print("SigV4 query keys:", sorted(query))
    print("expires in seconds:", query["X-Amz-Expires"][0])
    print("algorithm:", query["X-Amz-Algorithm"][0])

    # Clean up: remove the policy first, then the object, then the bucket.
    s3.delete_bucket_policy(Bucket=BUCKET)
    s3.delete_object(Bucket=BUCKET, Key="share/report.pdf")
    s3.delete_bucket(Bucket=BUCKET)
