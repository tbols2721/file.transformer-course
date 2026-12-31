"""Section 7: a queue between the API and a worker. At-least-once delivery, an idempotent consumer, a DLQ."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # code/cloud/app, where the package lives
import offline

offline.make_safe()     # dummy keys, empty config files, no metadata lookup: BEFORE boto3 is imported

import json

import harness
from harness import converse_ok
from notesqa import handlers, store

GOOD = converse_ok("A cold start is the setup before the first invocation (note 1).", 190, 20)


def receive(w):
    return w.sqs.receive_message(QueueUrl=w.queue_url, AttributeNames=["All"], MaxNumberOfMessages=10).get("Messages", [])


def timeout_expires(w, message):
    """Stand in for waiting 30 seconds: make the message visible again now."""
    w.sqs.change_message_visibility(QueueUrl=w.queue_url, ReceiptHandle=message["ReceiptHandle"], VisibilityTimeout=0)


with harness.world([GOOD, GOOD, GOOD], max_receive_count=3) as w:
    accepted = w.call("POST", "/jobs", {"question": "What is a cold start?"}, request_id="req-0001")
    job_id = w.body(accepted)["job_id"]
    print("POST /jobs ->", accepted["statusCode"], accepted["body"])

    # Delivery 1: the worker does the job, then dies before it can delete the message.
    first = receive(w)[0]
    print("delivery 1: receive count", first["Attributes"]["ApproximateReceiveCount"],
          "| outcome:", handlers.process_job(w.deps, harness.USER, job_id, harness.FakeContext()))
    print("            while hidden, a second consumer sees", len(receive(w)), "messages")
    timeout_expires(w, first)                      # ...the worker never deleted it

    # Delivery 2: the same message again. The idempotent worker notices the job is DONE.
    second = receive(w)[0]
    print("delivery 2: receive count", second["Attributes"]["ApproximateReceiveCount"],
          "| same message id:", second["MessageId"] == first["MessageId"],
          "| outcome:", handlers.process_job(w.deps, harness.USER, job_id, harness.FakeContext()))
    w.sqs.delete_message(QueueUrl=w.queue_url, ReceiptHandle=second["ReceiptHandle"])
    job = store.get_job(w.table, harness.USER, job_id)
    print("            job status:", job["status"], "| times the work was done:", int(job["attempts"]),
          "| model calls used: 1 of 3")

    # A consumer that is NOT idempotent does the work on every delivery.
    store.put_job(w.table, harness.USER, "naive-job", "What is a cold start?", "2026-12-08T10:00:00Z")
    for delivery in (1, 2):
        store.count_attempt(w.table, harness.USER, "naive-job")                # no "is it done already?" check
        handlers.answer_question(w.deps, harness.USER, "What is a cold start?", harness.FakeContext())
    print("naive consumer, 2 deliveries: times the work was done:",
          int(store.get_job(w.table, harness.USER, "naive-job")["attempts"]), "| model calls used: 2 more")

    # A poison message: it can never be processed. After 3 receives the queue moves it to the DLQ.
    w.sqs.send_message(QueueUrl=w.queue_url, MessageBody="this is not JSON")
    for attempt in range(1, 6):
        messages = receive(w)
        if not messages:
            print(f"poison message: receive {attempt} returns nothing; the source queue is empty")
            break
        result = handlers.worker_handler(harness.sqs_event(messages), harness.FakeContext())
        print(f"poison message: receive {attempt}, count {messages[0]['Attributes']['ApproximateReceiveCount']},"
              f" failures reported: {len(result['batchItemFailures'])}")
        timeout_expires(w, messages[0])
    dead = w.sqs.receive_message(QueueUrl=w.dlq_url).get("Messages", [])
    print("dead-letter queue holds:", [m["Body"] for m in dead])
