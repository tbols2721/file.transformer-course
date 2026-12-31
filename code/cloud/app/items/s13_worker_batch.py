"""Section 7: the worker as Lambda calls it: a batch of SQS records in, the failed ones reported back."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # code/cloud/app, where the package lives
import offline

offline.make_safe()     # dummy keys, empty config files, no metadata lookup: BEFORE boto3 is imported

import json

import harness
from harness import converse_ok
from notesqa import handlers, store

script = [converse_ok("A cold start is the setup before the first invocation (note 1).", 190, 20),
          converse_ok("The message is delivered again (note 1).", 185, 12)]

with harness.world(script) as w:
    w.call("POST", "/jobs", {"question": "What is a cold start?"}, request_id="req-0001")
    w.sqs.send_message(QueueUrl=w.queue_url, MessageBody=json.dumps({"user_id": harness.USER, "job_id": "no-such-job"}))
    w.call("POST", "/jobs", {"question": "What happens after the visibility timeout?"}, request_id="req-0002")

    messages = w.sqs.receive_message(QueueUrl=w.queue_url, AttributeNames=["All"], MaxNumberOfMessages=10)["Messages"]
    event = harness.sqs_event(messages)
    record = dict(event["Records"][0], messageId="<message id>", receiptHandle="<receipt handle>", md5OfBody="<md5>")
    print("one record of the event:")
    print(json.dumps(record, indent=1))

    result = handlers.worker_handler(event, harness.FakeContext(function_name="notesqa-dev-worker"))
    failed = {f["itemIdentifier"] for f in result["batchItemFailures"]}
    print()
    print("records in the batch :", len(event["Records"]))
    print("failures reported    :", len(failed), "-> position in the batch:",
          [i for i, r in enumerate(event["Records"]) if r["messageId"] in failed])
    for line in w.deps.lines[-3:]:
        entry = json.loads(line)
        print("   log:", {k: entry[k] for k in ("outcome", "error", "receive_count")})

    # What the event source mapping does next: delete the successes, leave the failure to be delivered again.
    for m in messages:
        if m["MessageId"] not in failed:
            w.sqs.delete_message(QueueUrl=w.queue_url, ReceiptHandle=m["ReceiptHandle"])
        else:
            w.sqs.change_message_visibility(QueueUrl=w.queue_url, ReceiptHandle=m["ReceiptHandle"], VisibilityTimeout=0)
    left = w.sqs.receive_message(QueueUrl=w.queue_url, AttributeNames=["All"]).get("Messages", [])
    print("left on the queue    :", [(json.loads(m["Body"])["job_id"], "receive count " +
                                      m["Attributes"]["ApproximateReceiveCount"]) for m in left])
    done = [j for j in w.table.scan()["Items"] if j.get("type") == "job"]
    print("job statuses         :", sorted(j["status"] for j in done))

    print("reporting disabled + normal return: retries 0 records (even the failed record)")
    print("escaping exception or invocation timeout: retries all", len(event["Records"]), "records")
    print("deployment batch_size: 1; this larger batch only demonstrates the response format")
