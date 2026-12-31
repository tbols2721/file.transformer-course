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
from moto import mock_aws

BUCKET = "lesson-data-123456789012"       # bucket names are global: add something unique

with mock_aws():
    s3 = boto3.client("s3")

    # 1. Create the bucket and wait until it exists.
    s3.create_bucket(Bucket=BUCKET)       # us-east-1 needs no LocationConstraint
    s3.get_waiter("bucket_exists").wait(Bucket=BUCKET)
    print("buckets:", [b["Name"] for b in s3.list_buckets()["Buckets"]])

    # 2. Put five objects. The "/" is part of each key, nothing more.
    for key in ["runs/2026-12-08/loss.csv", "runs/2026-12-08/config.json",
                "runs/2026-12-09/loss.csv", "notes.txt", "data/train.txt"]:
        s3.put_object(Bucket=BUCKET, Key=key, Body=f"contents of {key}\n".encode())

    # 3. List with a paginator, two keys per page, to see the pages.
    paginator = s3.get_paginator("list_objects_v2")
    for number, page in enumerate(
            paginator.paginate(Bucket=BUCKET, PaginationConfig={"PageSize": 2}), 1):
        print(f"page {number}:", [obj["Key"] for obj in page.get("Contents", [])])

    # 4. "Folders" are a listing trick: a prefix plus a delimiter.
    view = s3.list_objects_v2(Bucket=BUCKET, Prefix="runs/", Delimiter="/")
    print("common prefixes under runs/:", [p["Prefix"] for p in view["CommonPrefixes"]])

    # 5. Get one object back.
    with s3.get_object(Bucket=BUCKET, Key="notes.txt")["Body"] as body:
        print("notes.txt says:", body.read().decode().strip())

    # 6. Versioning: overwrite keeps the old bytes; delete adds a marker.
    s3.put_bucket_versioning(Bucket=BUCKET,
                             VersioningConfiguration={"Status": "Enabled"})
    s3.put_object(Bucket=BUCKET, Key="notes.txt", Body=b"second version\n")
    s3.delete_object(Bucket=BUCKET, Key="notes.txt")
    listing = s3.list_object_versions(Bucket=BUCKET, Prefix="notes.txt")
    print("versions of notes.txt:", len(listing.get("Versions", [])),
          "| delete markers:", len(listing.get("DeleteMarkers", [])))
    print("plain listing still shows notes.txt?",
          any(o["Key"] == "notes.txt"
              for o in s3.list_objects_v2(Bucket=BUCKET).get("Contents", [])))

    # 7. Clean up: delete every version and marker, then the empty bucket.
    for page in s3.get_paginator("list_object_versions").paginate(Bucket=BUCKET):
        for item in page.get("Versions", []) + page.get("DeleteMarkers", []):
            s3.delete_object(Bucket=BUCKET, Key=item["Key"], VersionId=item["VersionId"])
    s3.delete_bucket(Bucket=BUCKET)
    print("buckets after clean-up:", s3.list_buckets()["Buckets"])
