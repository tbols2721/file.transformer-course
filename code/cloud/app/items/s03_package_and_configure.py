"""Section 2: package the function as a .zip, check it against the limits, create it in the mock."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # code/cloud/app, where the package lives
import offline

offline.make_safe()     # dummy keys, empty config files, no metadata lookup: BEFORE boto3 is imported

import io
import json
import zipfile

import boto3
from moto import mock_aws

from notesqa import policy

APP = Path(__file__).resolve().parents[1]

# 1. The deployment package: the notesqa/ folder at the root of a .zip file.
buffer = io.BytesIO()
with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in sorted((APP / "notesqa").glob("*.py")):
        archive.write(path, f"notesqa/{path.name}")
package = buffer.getvalue()
with zipfile.ZipFile(io.BytesIO(package)) as archive:
    names = archive.namelist()
    unzipped = sum(info.file_size for info in archive.infolist())
print(f"files in the zip: {len(names)}, first three: {names[:3]}")
print(f"zipped   {len(package):>9,} bytes   limit  50 MB = {50 * 1024 * 1024:,} bytes")
print(f"unzipped {unzipped:>9,} bytes   limit 250 MB = {250 * 1024 * 1024:,} bytes")

# 2. Configuration that is not code: environment variables (4 KB in total).
variables = {"PROJECT": "notesqa", "ENVIRONMENT": "dev", "TABLE_NAME": "notesqa-dev", "QUEUE_URL": "https://sqs.us-east-1.amazonaws.com/123456789012/notesqa-dev-jobs",
             "MODEL_ID": "us.anthropic.claude-haiku-4-5-20251001-v1:0", "MAX_TOKENS": "300"}
env_bytes = sum(len(k) + len(v) for k, v in variables.items())
print(f"environment variables: {len(variables)} names, {env_bytes} bytes of the 4,096 allowed")

# 3. Create the function in the mock and read its configuration back.
with mock_aws():
    iam = boto3.client("iam")
    role_arn = iam.create_role(RoleName="notesqa-dev-api", AssumeRolePolicyDocument=json.dumps(
        policy.TRUST_POLICY))["Role"]["Arn"]
    lam = boto3.client("lambda")
    lam.create_function(
        FunctionName="notesqa-dev-api", Runtime="python3.13", Role=role_arn,
        Handler="notesqa.handlers.api_handler",        # file notesqa/handlers.py, function api_handler
        Code={"ZipFile": package}, Timeout=29, MemorySize=512,
        Environment={"Variables": variables}, Tags={"Project": "notesqa"})
    config = lam.get_function_configuration(FunctionName="notesqa-dev-api")
    for name in ("Runtime", "Handler", "Timeout", "MemorySize", "Architectures"):
        print(f"{name:>13}: {config[name]}")
    print(f"{'Environment':>13}: {sorted(config['Environment']['Variables'])}")
    lam.delete_function(FunctionName="notesqa-dev-api")
    iam.delete_role(RoleName="notesqa-dev-api")
    print("functions left:", lam.list_functions()["Functions"], " roles left:", iam.list_roles()["Roles"])
