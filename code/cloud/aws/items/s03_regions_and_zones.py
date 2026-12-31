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
# Region lists come from data files installed with botocore: no network call.
print("partitions:", session.get_available_partitions())
ec2_regions = session.get_available_regions("ec2")
print("EC2 Regions known to this botocore:", len(ec2_regions))
print("first five:", ec2_regions[:5])
print("IAM, regional endpoints only:", session.get_available_regions("iam"))
print("IAM, including global:",
      session.get_available_regions("iam", allow_non_regional=True))

with mock_aws():                         # fake AWS, inside this process only
    ec2 = boto3.client("ec2", region_name="us-east-1")
    zones = ec2.describe_availability_zones()["AvailabilityZones"]
    for z in zones[:3]:
        print(z["ZoneName"], z["ZoneId"], z["State"])
    print("zones in the mock's us-east-1:", len(zones))
