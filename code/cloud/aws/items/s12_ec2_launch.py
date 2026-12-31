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

USER_DATA = """#!/bin/bash
echo "hello from user data" > /var/tmp/hello.txt
"""

# The mock leaves out AWS managed policies unless you ask for them:
with mock_aws(config={"iam": {"load_aws_managed_policies": True}}):
    ec2 = boto3.client("ec2")
    iam = boto3.client("iam")

    # 1. Pick an AMI (the disk image). The mock ships a small fake catalogue.
    image = ec2.describe_images(Owners=["amazon"])["Images"][0]
    print("AMI architecture:", image["Architecture"], "| root device:", image["RootDeviceType"])

    # 2. A security group with NO inbound rules: nothing can connect in.
    vpc_id = ec2.describe_vpcs()["Vpcs"][0]["VpcId"]          # the default VPC
    sg_id = ec2.create_security_group(GroupName="lesson-no-inbound",
                                      Description="no inbound rules",
                                      VpcId=vpc_id)["GroupId"]
    sg = ec2.describe_security_groups(GroupIds=[sg_id])["SecurityGroups"][0]
    print("inbound rules:", sg["IpPermissions"])
    print("outbound rules:", [(r["IpProtocol"], r["IpRanges"][0]["CidrIp"])
                              for r in sg["IpPermissionsEgress"]])

    # 3. An instance profile carries a role onto the machine (no keys on disk).
    trust = {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow", "Principal": {"Service": "ec2.amazonaws.com"},
        "Action": "sts:AssumeRole"}]}
    iam.create_role(RoleName="lesson-ec2-role",
                    AssumeRolePolicyDocument=json.dumps(trust))
    iam.attach_role_policy(RoleName="lesson-ec2-role",
                           PolicyArn="arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore")
    iam.create_instance_profile(InstanceProfileName="lesson-ec2-profile")
    iam.add_role_to_instance_profile(InstanceProfileName="lesson-ec2-profile",
                                     RoleName="lesson-ec2-role")

    # 4. Launch one instance: image, type, network rule, role, startup script, tags.
    reservation = ec2.run_instances(
        ImageId=image["ImageId"], InstanceType="t3.micro", MinCount=1, MaxCount=1,
        SecurityGroupIds=[sg_id],
        IamInstanceProfile={"Name": "lesson-ec2-profile"},
        UserData=USER_DATA,
        MetadataOptions={"HttpTokens": "required"},          # IMDSv2 only
        TagSpecifications=[{"ResourceType": "instance",
                            "Tags": [{"Key": "Project", "Value": "aws-from-zero"}]}])
    instance_id = reservation["Instances"][0]["InstanceId"]
    ec2.get_waiter("instance_running").wait(InstanceIds=[instance_id])

    described = ec2.describe_instances(InstanceIds=[instance_id])
    inst = described["Reservations"][0]["Instances"][0]
    print("id starts with:", instance_id[:2], "| type:", inst["InstanceType"])
    print("state:", inst["State"]["Name"], "| zone:", inst["Placement"]["AvailabilityZone"])
    print("profile:", inst["IamInstanceProfile"]["Arn"].split(":")[-1])
    print("IMDS tokens:", inst["MetadataOptions"]["HttpTokens"])
    print("tags:", inst["Tags"])

    # 5. Stop paying: terminate, then wait until it is gone.
    ec2.terminate_instances(InstanceIds=[instance_id])
    ec2.get_waiter("instance_terminated").wait(InstanceIds=[instance_id])
    final = ec2.describe_instances(InstanceIds=[instance_id])
    print("after terminate:", final["Reservations"][0]["Instances"][0]["State"]["Name"])
