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

session = boto3.Session()
creds = session.get_credentials()        # walk the credential provider chain
print("credentials found by provider:", creds.method)
print("access key id:", creds.access_key)
print("Region:", session.region_name)
config_file = session._session.get_config_variable("config_file")
print("config file is the empty temp file:", config_file == EMPTY)
print("profiles defined there:", session.available_profiles)

with mock_aws():
    identity = boto3.client("sts").get_caller_identity()
    print("Account:", identity["Account"])
    print("Arn    :", identity["Arn"])
    print("UserId :", identity["UserId"])
