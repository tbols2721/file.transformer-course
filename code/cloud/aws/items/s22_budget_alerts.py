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

ACCOUNT = "123456789012"

with mock_aws():
    budgets = boto3.client("budgets", region_name="us-east-1")
    budgets.create_budget(
        AccountId=ACCOUNT,
        Budget={"BudgetName": "lesson-monthly-20-usd",
                "BudgetLimit": {"Amount": "20", "Unit": "USD"},
                "TimeUnit": "MONTHLY", "BudgetType": "COST"},
        NotificationsWithSubscribers=[
            {"Notification": {"NotificationType": "ACTUAL",       # money already spent
                              "ComparisonOperator": "GREATER_THAN",
                              "Threshold": 50, "ThresholdType": "PERCENTAGE"},
             "Subscribers": [{"SubscriptionType": "EMAIL", "Address": "me@example.com"}]},
            {"Notification": {"NotificationType": "FORECASTED",   # predicted month end
                              "ComparisonOperator": "GREATER_THAN",
                              "Threshold": 100, "ThresholdType": "PERCENTAGE"},
             "Subscribers": [{"SubscriptionType": "EMAIL", "Address": "me@example.com"}]}])

    budget = budgets.describe_budgets(AccountId=ACCOUNT)["Budgets"][0]
    print("budget:", budget["BudgetName"], budget["BudgetLimit"], budget["TimeUnit"])
    for n in budgets.describe_notifications_for_budget(
            AccountId=ACCOUNT, BudgetName="lesson-monthly-20-usd")["Notifications"]:
        print(f"  alert when {n['NotificationType']} spend > {n['Threshold']:.0f}% of the limit")

    budgets.delete_budget(AccountId=ACCOUNT, BudgetName="lesson-monthly-20-usd")
    print("budgets left:", budgets.describe_budgets(AccountId=ACCOUNT).get("Budgets", []))
