"""Section 4: S3 for whole documents, with a key design that gives one prefix per user and month."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # code/cloud/app, where the package lives
import offline

offline.make_safe()     # dummy keys, empty config files, no metadata lookup: BEFORE boto3 is imported

import boto3
from moto import mock_aws

from notesqa import store

uploads = [("user-ada", "2026-11-03T09:15:00Z", "Attention Notes (v2).txt"),
           ("user-ada", "2026-12-05T20:30:00Z", "lambda cold starts.txt"),
           ("user-bo", "2026-12-06T11:00:00Z", "résumé.txt")]
for user, created, filename in uploads:
    print(f"{filename!r:<28} -> {store.document_key(user, created, filename)}")

with mock_aws():
    s3 = boto3.client("s3")
    bucket = "notesqa-dev-documents-123456789012"
    s3.create_bucket(Bucket=bucket)
    for user, created, filename in uploads:
        store.put_document(s3, bucket, user, created, filename, f"text of {filename}".encode())
    print()
    print("ada, all months :", store.list_documents(s3, bucket, "user-ada"))
    print("ada, 2026/12    :", store.list_documents(s3, bucket, "user-ada", "2026/12"))
    print("bo              :", store.list_documents(s3, bucket, "user-bo"))
    print("nobody          :", store.list_documents(s3, bucket, "user-zz"))
    key = store.list_documents(s3, bucket, "user-ada", "2026/11")[0]
    head = s3.head_object(Bucket=bucket, Key=key)
    print("metadata        :", head["Metadata"], head["ContentLength"], "bytes")
    try:
        s3.put_object(Bucket=bucket, Key="users/user-bo/x.txt", Body=b"x", Metadata={"original-name": "résumé.txt"})
    except Exception as err:
        print("non-ASCII metadata:", type(err).__name__, "-", str(err).splitlines()[1].strip())
    for user, _, _ in uploads:
        for key in store.list_documents(s3, bucket, user):
            s3.delete_object(Bucket=bucket, Key=key)
    s3.delete_bucket(Bucket=bucket)
    print("buckets left    :", s3.list_buckets()["Buckets"])
