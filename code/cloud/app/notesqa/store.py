"""store.py -- one DynamoDB table designed from the access patterns, and S3 keys.

The table has a partition key ``pk`` and a sort key ``sk``. Three kinds of item
share it; the key tells them apart:

    pk = USER#<user>   sk = NOTE#<created>#<note_id>     one note
    pk = USER#<user>   sk = ANSWER#<idempotency key>     one stored answer
    pk = USER#<user>   sk = JOB#<job_id>                 one asynchronous job

Every question the service asks of its data is then a GetItem or a Query on
one partition, never a Scan.

The functions take a boto3 DynamoDB *Table resource* (or an S3 client) as their
first argument, so tests pass a moto-backed one. Importing has no side effects.
"""
from __future__ import annotations

import hashlib
import re
from decimal import Decimal

TABLE_NAME = "notesqa"
KEY_SCHEMA = [{"AttributeName": "pk", "KeyType": "HASH"}, {"AttributeName": "sk", "KeyType": "RANGE"}]
ATTRIBUTES = [{"AttributeName": "pk", "AttributeType": "S"}, {"AttributeName": "sk", "AttributeType": "S"}]

ACCESS_PATTERNS = [
    # (question the service asks, operation, key condition)
    ("store one note", "PutItem", "pk = USER#u, sk = NOTE#<created>#<id>"),
    ("list a user's notes, newest first", "Query", "pk = USER#u AND begins_with(sk, NOTE#), descending"),
    ("a user's notes from one month", "Query", "pk = USER#u AND begins_with(sk, NOTE#2026-12)"),
    ("has this request been answered already?", "GetItem", "pk = USER#u, sk = ANSWER#<key>"),
    ("store an answer exactly once", "PutItem + condition", "attribute_not_exists(pk)"),
    ("read one job's status", "GetItem", "pk = USER#u, sk = JOB#<id>"),
    ("finish a job exactly once", "UpdateItem + condition", "#s <> DONE"),
]


def create_table(dynamodb, name: str = TABLE_NAME):
    """Create the table with on-demand billing. ``dynamodb`` is a boto3 resource."""
    table = dynamodb.create_table(TableName=name, KeySchema=KEY_SCHEMA, AttributeDefinitions=ATTRIBUTES,
                                  BillingMode="PAY_PER_REQUEST")
    table.wait_until_exists()
    return table


def user_pk(user_id: str) -> str:
    return f"USER#{user_id}"


def note_id_for(user_id: str, created: str, text: str) -> str:
    """A short, repeatable identifier: the same note stored twice gets the same ID."""
    return hashlib.sha256(f"{user_id}|{created}|{text}".encode()).hexdigest()[:10]


def put_note(table, user_id: str, created: str, title: str, text: str) -> dict:
    """Store one note. ``created`` is an ISO-8601 UTC timestamp, so sort keys sort by time."""
    note_id = note_id_for(user_id, created, text)
    item = {"pk": user_pk(user_id), "sk": f"NOTE#{created}#{note_id}", "type": "note",
            "note_id": note_id, "created": created, "title": title, "text": text}
    table.put_item(Item=item)
    return item


def query_notes(table, user_id: str, prefix: str = "", newest_first: bool = True, limit: int | None = None) -> dict:
    """One Query on one partition. Returns items plus the counts DynamoDB reports."""
    from boto3.dynamodb.conditions import Key
    kwargs = {"KeyConditionExpression": Key("pk").eq(user_pk(user_id)) & Key("sk").begins_with(f"NOTE#{prefix}"),
              "ScanIndexForward": not newest_first}
    if limit:
        kwargs["Limit"] = limit
    items, scanned, pages = [], 0, 0
    while True:
        page = table.query(**kwargs)
        items += page["Items"]
        scanned += page["ScannedCount"]
        pages += 1
        if "LastEvaluatedKey" not in page or (limit and len(items) >= limit):
            break
        kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]
    return {"items": items, "scanned": scanned, "pages": pages}


def scan_notes_of(table, user_id: str) -> dict:
    """The WRONG way to list one user's notes: read every item, then filter. For comparison only."""
    from boto3.dynamodb.conditions import Attr
    kwargs = {"FilterExpression": Attr("pk").eq(user_pk(user_id)) & Attr("type").eq("note")}
    items, scanned, pages = [], 0, 0
    while True:
        page = table.scan(**kwargs)
        items += page["Items"]
        scanned += page["ScannedCount"]
        pages += 1
        if "LastEvaluatedKey" not in page:
            break
        kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]
    return {"items": items, "scanned": scanned, "pages": pages}


# ------------------------------------------------------------------ idempotent answers
def get_answer(table, user_id: str, idempotency_key: str) -> dict | None:
    return table.get_item(Key={"pk": user_pk(user_id), "sk": f"ANSWER#{idempotency_key}"}).get("Item")


def put_answer_once(table, user_id: str, idempotency_key: str, answer: dict, expires_at: int) -> bool:
    """Store the answer only if no answer exists for this key. True if this call stored it."""
    from botocore.exceptions import ClientError
    item = {"pk": user_pk(user_id), "sk": f"ANSWER#{idempotency_key}", "type": "answer",
            "answer": answer, "expires_at": expires_at}
    try:
        table.put_item(Item=item, ConditionExpression="attribute_not_exists(pk)")
        return True
    except ClientError as err:
        if err.response["Error"]["Code"] == "ConditionalCheckFailedException":
            return False
        raise


# ------------------------------------------------------------------ asynchronous jobs
def put_job(table, user_id: str, job_id: str, question: str, created: str) -> dict:
    item = {"pk": user_pk(user_id), "sk": f"JOB#{job_id}", "type": "job", "job_id": job_id,
            "question": question, "created": created, "status": "PENDING", "attempts": 0}
    table.put_item(Item=item, ConditionExpression="attribute_not_exists(pk)")
    return item


def get_job(table, user_id: str, job_id: str) -> dict | None:
    # Recovery and duplicate suppression must see completed writes in this Region.
    return table.get_item(Key={"pk": user_pk(user_id), "sk": f"JOB#{job_id}"}, ConsistentRead=True).get("Item")


def count_attempt(table, user_id: str, job_id: str) -> int:
    """Add one to the job's attempt counter (an atomic counter: NOT idempotent, on purpose)."""
    out = table.update_item(Key={"pk": user_pk(user_id), "sk": f"JOB#{job_id}"},
                            UpdateExpression="ADD attempts :one", ExpressionAttributeValues={":one": 1},
                            ReturnValues="UPDATED_NEW")
    return int(out["Attributes"]["attempts"])


def finish_job_once(table, user_id: str, job_id: str, answer: dict) -> bool:
    """Mark the job DONE only if it is not DONE yet. True if this call finished it."""
    from botocore.exceptions import ClientError
    try:
        table.update_item(Key={"pk": user_pk(user_id), "sk": f"JOB#{job_id}"},
                          UpdateExpression="SET #s = :done, answer = :a",
                          ConditionExpression="attribute_exists(pk) AND #s <> :done",
                          ExpressionAttributeNames={"#s": "status"},
                          ExpressionAttributeValues={":done": "DONE", ":a": answer})
        return True
    except ClientError as err:
        if err.response["Error"]["Code"] == "ConditionalCheckFailedException":
            return False
        raise


def plain(value):
    """Turn DynamoDB's Decimal numbers back into int or float so json.dumps works."""
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [plain(v) for v in value]
    return value


def to_dynamo(value):
    """Turn floats into Decimal, which the DynamoDB resource interface requires."""
    if isinstance(value, float):
        return Decimal(str(value))
    if isinstance(value, dict):
        return {k: to_dynamo(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_dynamo(v) for v in value]
    return value


# ------------------------------------------------------------------ S3 document keys
SAFE = re.compile(r"[^a-z0-9._-]+")


def document_key(user_id: str, created: str, filename: str) -> str:
    """users/<user>/documents/<yyyy>/<mm>/<created>_<safe file name>

    The user comes first so one prefix lists one user's documents and one IAM
    condition can fence a user in. The date parts give short listings by month.
    """
    safe_name = SAFE.sub("-", filename.lower())
    safe_name = re.sub(r"-*\.+-*", ".", safe_name)            # no "..", no "-." or ".-"
    safe_name = re.sub(r"-{2,}", "-", safe_name).strip("-.") or "document"
    stamp = created.replace(":", "").replace("-", "")
    return f"users/{user_id}/documents/{created[:4]}/{created[5:7]}/{stamp}_{safe_name}"


def put_document(s3, bucket: str, user_id: str, created: str, filename: str, data: bytes) -> str:
    key = document_key(user_id, created, filename)
    from urllib.parse import quote
    s3.put_object(Bucket=bucket, Key=key, Body=data, ContentType="text/plain; charset=utf-8",
                  Metadata={"original-name": quote(filename)})     # S3 metadata must be ASCII
    return key


def list_documents(s3, bucket: str, user_id: str, month: str = "") -> list[str]:
    """Keys under one user's prefix, optionally one month given as 'YYYY/MM'."""
    prefix = f"users/{user_id}/documents/" + (f"{month}/" if month else "")
    keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        keys += [obj["Key"] for obj in page.get("Contents", [])]
    return keys
