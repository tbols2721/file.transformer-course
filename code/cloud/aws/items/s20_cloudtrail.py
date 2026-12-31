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

ACCOUNT = "123456789012"
BUCKET = f"lesson-trail-{ACCOUNT}"
TRAIL_ARN = f"arn:aws:cloudtrail:us-east-1:{ACCOUNT}:trail/lesson-trail"

with mock_aws():
    s3 = boto3.client("s3")
    trail = boto3.client("cloudtrail")

    # CloudTrail writes log files into a bucket whose policy lets it do so.
    # aws:SourceArn on both statements: the CloudTrail service may use this
    # bucket only on behalf of this one trail (the confused-deputy guard).
    s3.create_bucket(Bucket=BUCKET)
    policy = {
        "Version": "2012-10-17", "Statement": [
            {"Sid": "AWSCloudTrailAclCheck", "Effect": "Allow",
             "Principal": {"Service": "cloudtrail.amazonaws.com"},
             "Action": "s3:GetBucketAcl", "Resource": f"arn:aws:s3:::{BUCKET}",
             "Condition": {"StringEquals": {"aws:SourceArn": TRAIL_ARN}}},
            {"Sid": "AWSCloudTrailWrite", "Effect": "Allow",
             "Principal": {"Service": "cloudtrail.amazonaws.com"},
             "Action": "s3:PutObject",
             "Resource": f"arn:aws:s3:::{BUCKET}/AWSLogs/{ACCOUNT}/*",
             "Condition": {"StringEquals": {"s3:x-amz-acl": "bucket-owner-full-control",
                                            "aws:SourceArn": TRAIL_ARN}}}]}
    s3.put_bucket_policy(Bucket=BUCKET, Policy=json.dumps(policy))
    stored = json.loads(s3.get_bucket_policy(Bucket=BUCKET)["Policy"])
    for statement in stored["Statement"]:
        print(statement["Sid"], "aws:SourceArn =",
              statement["Condition"]["StringEquals"]["aws:SourceArn"])

    created = trail.create_trail(Name="lesson-trail", S3BucketName=BUCKET,
                                 IsMultiRegionTrail=True,
                                 EnableLogFileValidation=True)
    trail.start_logging(Name="lesson-trail")
    print("trail ARN:", created["TrailARN"])
    print("policy names this trail:", created["TrailARN"] == TRAIL_ARN)
    print("multi-Region:", created["IsMultiRegionTrail"],
          "| log file validation:", created["LogFileValidationEnabled"])
    print("logging now:", trail.get_trail_status(Name="lesson-trail")["IsLogging"])

    # Event history: the API you would use to ask "who did what, when?"
    try:
        page = trail.lookup_events(LookupAttributes=[
            {"AttributeKey": "EventName", "AttributeValue": "DeleteBucket"}], MaxResults=5)
        print("DeleteBucket events:", len(page["Events"]))
    except NotImplementedError as err:   # raised by the mock, never by real AWS
        print("mock limitation:", err)

    trail.stop_logging(Name="lesson-trail")
    trail.delete_trail(Name="lesson-trail")
    s3.delete_bucket_policy(Bucket=BUCKET)
    s3.delete_bucket(Bucket=BUCKET)
    print("trails left:", trail.describe_trails()["trailList"])
