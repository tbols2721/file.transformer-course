"""Section 4: one DynamoDB table designed from the access patterns, exercised in the mock."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # code/cloud/app, where the package lives
import offline

offline.make_safe()     # dummy keys, empty config files, no metadata lookup: BEFORE boto3 is imported

import boto3
from botocore.exceptions import ClientError
from moto import mock_aws

import harness
from notesqa import store

print("access patterns -> operations")
for question, operation, key in store.ACCESS_PATTERNS:
    print(f"  {question:<42}{operation:<24}{key}")

with mock_aws():
    table = store.create_table(boto3.resource("dynamodb"), "notesqa-dev")
    for created, title, text in harness.SAMPLE_NOTES:
        store.put_note(table, "user-ada", created, title, text)
    for n in range(200):                                   # 200 notes that belong to 20 other users
        store.put_note(table, f"user-{n % 20:02d}", f"2026-10-{n % 28 + 1:02d}T00:00:{n % 60:02d}Z",
                       f"filler {n}", f"filler text {n}")
    print()
    print("items in the table:", table.scan(Select="COUNT")["Count"])

    newest = store.query_notes(table, "user-ada", limit=3)
    print("Query, newest three :", [item["sk"][5:25] + " " + item["title"] for item in newest["items"]])
    december = store.query_notes(table, "user-ada", prefix="2026-12")
    print("Query, December only:", [item["title"] for item in december["items"]])

    by_query = store.query_notes(table, "user-ada")
    by_scan = store.scan_notes_of(table, "user-ada")
    print(f"Query: returned {len(by_query['items'])} items, DynamoDB read {by_query['scanned']}")
    print(f"Scan : returned {len(by_scan['items'])} items, DynamoDB read {by_scan['scanned']}")

    print()
    answer = {"answer": "4000 steps", "usage": {"input_tokens": 212, "output_tokens": 18}}
    print("store answer, first time :", store.put_answer_once(table, "user-ada", "k-001", answer, 1796810400))
    print("store answer, second time:", store.put_answer_once(table, "user-ada", "k-001", {"answer": "other"}, 0))
    print("what is stored           :", store.plain(store.get_answer(table, "user-ada", "k-001")["answer"]))
    try:
        table.put_item(Item={"pk": "USER#user-ada", "sk": "ANSWER#k-001"},
                       ConditionExpression="attribute_not_exists(pk)")
    except ClientError as err:
        print("the raw error            :", err)

    store.put_job(table, "user-ada", "job-1", "What is a cold start?", "2026-12-08T10:00:00Z")
    print("finish job, first time   :", store.finish_job_once(table, "user-ada", "job-1", {"answer": "A"}))
    print("finish job, second time  :", store.finish_job_once(table, "user-ada", "job-1", {"answer": "B"}))
    print("job status and answer    :", {k: store.get_job(table, "user-ada", "job-1")[k] for k in ("status", "answer")})
