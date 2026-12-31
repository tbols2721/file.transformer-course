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

import shutil

import boto3
from moto import mock_aws

FOLDER = tempfile.mkdtemp(prefix="aws-lesson-")      # holds this item's own two files
atexit.register(shutil.rmtree, FOLDER, True)         # delete the folder when Python exits
CONFIG, CREDENTIALS = os.path.join(FOLDER, "config"), os.path.join(FOLDER, "credentials")


def who(session):
    """Return (provider that supplied the credentials, ARN the mock sees)."""
    creds = session.get_credentials()
    return creds.method, session.client("sts").get_caller_identity()["Arn"]


with mock_aws():
    # Two IAM users in the mock account, each with its own access key.
    # The keys exist only inside the mock. The item never prints them.
    iam = boto3.client("iam")
    key = {}
    for name in ("dev-user", "prod-user"):
        iam.create_user(UserName=name)
        key[name] = iam.create_access_key(UserName=name)["AccessKey"]

    # A shared credentials file with one profile, [prod], holding prod-user's key.
    with open(CREDENTIALS, "w") as handle:
        handle.write("[prod]\n"
                     f"aws_access_key_id = {key['prod-user']['AccessKeyId']}\n"
                     f"aws_secret_access_key = {key['prod-user']['SecretAccessKey']}\n")
    with open(CONFIG, "w") as handle:
        handle.write("[profile prod]\nregion = us-east-1\n")
    os.environ.update({"AWS_CONFIG_FILE": CONFIG, "AWS_SHARED_CREDENTIALS_FILE": CREDENTIALS})
    print("profiles in the temporary files:", boto3.Session().available_profiles)

    # Case 1: the profile is chosen by the AWS_PROFILE variable. No keys in the environment.
    del os.environ["AWS_ACCESS_KEY_ID"], os.environ["AWS_SECRET_ACCESS_KEY"]
    os.environ["AWS_PROFILE"] = "prod"
    print("1. AWS_PROFILE=prod, no environment keys      ->", *who(boto3.Session()))

    # Case 2: the same, plus dev-user's keys left in the environment.
    os.environ.update({"AWS_ACCESS_KEY_ID": key["dev-user"]["AccessKeyId"],
                       "AWS_SECRET_ACCESS_KEY": key["dev-user"]["SecretAccessKey"]})
    print("2. AWS_PROFILE=prod, dev keys in environment  ->", *who(boto3.Session()))

    # Case 3: the same environment, but the code names the profile.
    print("3. Session(profile_name='prod'), same shell   ->",
          *who(boto3.Session(profile_name="prod")))
