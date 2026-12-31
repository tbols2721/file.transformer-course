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

import io
import json
import zipfile

import boto3
from moto import mock_aws

HANDLER_SOURCE = '''
def handler(event, context):
    return {"ok": True, "records": len(event.get("Records", []))}
'''

# A deployment package is a .zip file holding your code.
buffer = io.BytesIO()
with zipfile.ZipFile(buffer, "w") as archive:
    archive.writestr("app.py", HANDLER_SOURCE)
package = buffer.getvalue()

# Test the exact source stored in the zip; section 6.2 tests a different handler.
with zipfile.ZipFile(io.BytesIO(package)) as archive:
    namespace = {}
    exec(archive.read("app.py"), namespace)
sample_event = {"Records": [{}]}
assert namespace["handler"](sample_event, None) == {"ok": True, "records": 1}
assert namespace["handler"]({}, None) == {"ok": True, "records": 0}
print("packaged handler:", namespace["handler"](sample_event, None))

with mock_aws():
    iam = boto3.client("iam")
    trust = {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow", "Principal": {"Service": "lambda.amazonaws.com"},
        "Action": "sts:AssumeRole"}]}
    role_arn = iam.create_role(RoleName="lesson-lambda-role",
                               AssumeRolePolicyDocument=json.dumps(trust))["Role"]["Arn"]

    lam = boto3.client("lambda")
    fn = lam.create_function(
        FunctionName="lesson-report-new-objects",
        Runtime="python3.13",
        Role=role_arn,                   # the execution role the function runs as
        Handler="app.handler",           # file app.py, function handler
        Code={"ZipFile": package},
        Timeout=30, MemorySize=256,
        Tags={"Project": "aws-from-zero"})
    print("function ARN:", fn["FunctionArn"])
    config = lam.get_function_configuration(FunctionName="lesson-report-new-objects")
    for field in ("Runtime", "Handler", "Timeout", "MemorySize", "CodeSize"):
        print(f"{field:>10}: {config[field]}")
    print("role:", config["Role"].split(":")[-1])

    lam.delete_function(FunctionName="lesson-report-new-objects")
    print("functions left:", lam.list_functions()["Functions"])
