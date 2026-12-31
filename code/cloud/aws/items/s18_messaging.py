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

def matches(pattern, event):
    """Teaching model of the simplest event patterns: every key in the
    pattern must be present, and its value must be one of the listed values."""
    for key, wanted in pattern.items():
        if key not in event:
            return False
        if isinstance(wanted, dict):
            if not isinstance(event[key], dict) or not matches(wanted, event[key]):
                return False
        elif event[key] not in wanted:
            return False
    return True


with mock_aws():
    sqs = boto3.client("sqs")
    sns = boto3.client("sns")
    events = boto3.client("events")

    # 1. SQS: a queue holds messages until a consumer deletes them.
    queue_url = sqs.create_queue(QueueName="lesson-jobs")["QueueUrl"]
    queue_arn = sqs.get_queue_attributes(QueueUrl=queue_url, AttributeNames=["QueueArn"])[
        "Attributes"]["QueueArn"]
    attrs = sqs.get_queue_attributes(QueueUrl=queue_url, AttributeNames=[
        "VisibilityTimeout", "MessageRetentionPeriod"])["Attributes"]
    print("queue defaults:", attrs)

    sqs.send_message(QueueUrl=queue_url, MessageBody=json.dumps({"job": "train", "seed": 1}))
    got = sqs.receive_message(QueueUrl=queue_url, MaxNumberOfMessages=1)["Messages"]
    print("received:", got[0]["Body"])
    again = sqs.receive_message(QueueUrl=queue_url).get("Messages", [])
    print("received again while invisible:", len(again))
    sqs.delete_message(QueueUrl=queue_url, ReceiptHandle=got[0]["ReceiptHandle"])

    # 2. SNS: a topic copies each published message to every subscriber.
    topic_arn = sns.create_topic(Name="lesson-run-finished")["TopicArn"]
    sns.subscribe(TopicArn=topic_arn, Protocol="sqs", Endpoint=queue_arn)
    sns.publish(TopicArn=topic_arn, Message="run 42 finished", Subject="done")
    envelope = json.loads(sqs.receive_message(QueueUrl=queue_url)["Messages"][0]["Body"])
    print("from SNS via SQS:", envelope["Type"], "|", envelope["Message"])
    sqs.purge_queue(QueueUrl=queue_url)

    # 3. EventBridge: a rule matches events by pattern and sends them to targets.
    events.put_rule(Name="lesson-failed-runs", EventPattern=json.dumps({
        "source": ["lesson.trainer"], "detail": {"status": ["FAILED"]}}))
    events.put_targets(Rule="lesson-failed-runs",
                       Targets=[{"Id": "to-queue", "Arn": queue_arn}])
    pattern = json.loads(events.describe_rule(Name="lesson-failed-runs")["EventPattern"])
    for status in ("FAILED", "SUCCEEDED"):
        event = {"source": "lesson.trainer", "detail-type": "run",
                 "detail": {"run": 7, "status": status}}
        print(f"status {status:<9} matches the rule: {matches(pattern, event)}")
    print("rule targets:", [t["Id"] for t in
                            events.list_targets_by_rule(Rule="lesson-failed-runs")["Targets"]])

    # Clean up.
    events.remove_targets(Rule="lesson-failed-runs", Ids=["to-queue"])
    events.delete_rule(Name="lesson-failed-runs")
    sns.delete_topic(TopicArn=topic_arn)
    sqs.delete_queue(QueueUrl=queue_url)
    print("queues left:", sqs.list_queues().get("QueueUrls", []))
