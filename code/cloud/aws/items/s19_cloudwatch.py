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

import time
from datetime import datetime, timedelta, timezone

import boto3
from moto import mock_aws

with mock_aws():
    cw = boto3.client("cloudwatch")
    logs = boto3.client("logs")

    # 1. A custom metric: namespace + name + dimensions identify it.
    now = datetime.now(timezone.utc)
    for minutes_ago, loss in [(3, 2.4), (2, 2.1), (1, 1.9)]:
        cw.put_metric_data(Namespace="Lesson/Training", MetricData=[{
            "MetricName": "TrainLoss", "Dimensions": [{"Name": "Run", "Value": "42"}],
            "Timestamp": now - timedelta(minutes=minutes_ago), "Value": loss}])
    stats = cw.get_metric_statistics(
        Namespace="Lesson/Training", MetricName="TrainLoss",
        Dimensions=[{"Name": "Run", "Value": "42"}],
        StartTime=now - timedelta(minutes=10), EndTime=now,
        Period=600, Statistics=["Minimum", "Maximum", "SampleCount"])
    point = stats["Datapoints"][0]
    print("metric over 10 minutes: min", point["Minimum"], "max", point["Maximum"],
          "samples", point["SampleCount"])

    # 2. An alarm watches one metric and changes state when a threshold is crossed.
    cw.put_metric_alarm(
        AlarmName="lesson-loss-not-falling", Namespace="Lesson/Training",
        MetricName="TrainLoss", Dimensions=[{"Name": "Run", "Value": "42"}],
        Statistic="Minimum", Period=300, EvaluationPeriods=3,
        Threshold=2.5, ComparisonOperator="GreaterThanThreshold",
        TreatMissingData="missing")
    alarm = cw.describe_alarms(AlarmNames=["lesson-loss-not-falling"])["MetricAlarms"][0]
    print("new alarm state:", alarm["StateValue"])
    cw.set_alarm_state(AlarmName="lesson-loss-not-falling", StateValue="ALARM",
                       StateReason="manual test of the alarm path")
    alarm = cw.describe_alarms(AlarmNames=["lesson-loss-not-falling"])["MetricAlarms"][0]
    print("after a manual test:", alarm["StateValue"])

    # 3. Logs: a log group holds streams; a stream holds timestamped events.
    logs.create_log_group(logGroupName="/lesson/trainer")
    logs.put_retention_policy(logGroupName="/lesson/trainer", retentionInDays=14)
    logs.create_log_stream(logGroupName="/lesson/trainer", logStreamName="run-42")
    millis = int(time.time() * 1000)
    logs.put_log_events(logGroupName="/lesson/trainer", logStreamName="run-42", logEvents=[
        {"timestamp": millis, "message": "step 100 loss 2.10"},
        {"timestamp": millis + 1, "message": "ERROR out of memory at step 150"},
        {"timestamp": millis + 2, "message": "step 200 loss 1.90"}])
    group = logs.describe_log_groups(logGroupNamePrefix="/lesson")["logGroups"][0]
    print("log group:", group["logGroupName"], "| retention days:", group["retentionInDays"])
    found = logs.filter_log_events(logGroupName="/lesson/trainer", filterPattern="ERROR")
    print("lines matching ERROR:", [e["message"] for e in found["events"]])

    # Clean up.
    cw.delete_alarms(AlarmNames=["lesson-loss-not-falling"])
    logs.delete_log_group(logGroupName="/lesson/trainer")
