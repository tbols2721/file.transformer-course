import json
from urllib.parse import unquote_plus


def handler(event, context):
    """Lambda entry point: called once per event, returns a JSON-able value.

    This one receives an S3 "object created" notification and reports
    each new object's bucket, key and size.
    """
    report = []
    for record in event.get("Records", []):
        bucket = record["s3"]["bucket"]["name"]
        key = unquote_plus(record["s3"]["object"]["key"])   # keys arrive URL-encoded
        size = record["s3"]["object"].get("size", 0)
        report.append({"bucket": bucket, "key": key, "bytes": size})
    return {"request_id": context.aws_request_id, "objects": report}


class FakeContext:
    """The two context attributes this handler uses, with made-up values."""
    aws_request_id = "local-test-0001"

    def get_remaining_time_in_millis(self):
        return 30_000


sample_event = {"Records": [{
    "eventSource": "aws:s3",
    "eventName": "ObjectCreated:Put",
    "s3": {"bucket": {"name": "lesson-data-123456789012"},
           "object": {"key": "runs/2026-12-08/loss+curve%281%29.csv", "size": 2048}}}]}

result = handler(sample_event, FakeContext())     # a plain Python call: no AWS at all
print(json.dumps(result, indent=2))
print("empty event ->", handler({}, FakeContext()))
