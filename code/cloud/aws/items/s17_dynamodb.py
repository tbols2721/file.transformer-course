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

from decimal import Decimal

import boto3
from boto3.dynamodb.conditions import Key
from moto import mock_aws

with mock_aws():
    dynamodb = boto3.resource("dynamodb")        # the resource interface: plain Python values
    table = dynamodb.create_table(
        TableName="lesson-runs",
        KeySchema=[{"AttributeName": "experiment", "KeyType": "HASH"},   # partition key
                   {"AttributeName": "run_id", "KeyType": "RANGE"}],     # sort key
        AttributeDefinitions=[{"AttributeName": "experiment", "AttributeType": "S"},
                              {"AttributeName": "run_id", "AttributeType": "S"}],
        BillingMode="PAY_PER_REQUEST")           # on-demand: pay per read and write
    table.wait_until_exists()
    print("table status:", table.table_status, "| billing:",
          table.billing_mode_summary["BillingMode"])

    runs = [("tiny-gpt", "2026-12-08T10:00", "2.31"), ("tiny-gpt", "2026-12-08T11:00", "2.05"),
            ("tiny-gpt", "2026-12-09T09:30", "1.98"), ("bpe", "2026-12-08T12:00", "0.00")]
    for experiment, run_id, loss in runs:
        table.put_item(Item={"experiment": experiment, "run_id": run_id,
                             "loss": Decimal(loss)})       # numbers go in as Decimal

    item = table.get_item(Key={"experiment": "tiny-gpt",
                               "run_id": "2026-12-08T11:00"})["Item"]
    print("get_item:", item)

    # Query: one page from one partition, with sort keys in a range.
    december_8 = table.query(KeyConditionExpression=Key("experiment").eq("tiny-gpt")
                             & Key("run_id").begins_with("2026-12-08"))
    print("query returned", december_8["Count"], "items:",
          [i["run_id"] for i in december_8["Items"]])

    # Scan: one page (up to 1 MB). All four items fit here; larger tables need pagination.
    everything = table.scan()
    print("scan read", everything["ScannedCount"], "items")

    try:
        table.put_item(Item={"experiment": "bpe", "run_id": "x", "loss": 0.5})
    except TypeError as err:
        print("TypeError:", err)

    table.delete()
    print("tables left:", list(dynamodb.tables.all()))
