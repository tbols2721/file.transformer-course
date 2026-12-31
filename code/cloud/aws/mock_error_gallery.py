"""Error gallery: provoke the common mistakes of the lesson against moto and print
each error message. The lesson's "Common mistake" paragraphs quote these lines.

Run from the repository root:
    OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/mock_error_gallery.py
Importing this file does nothing; only running it does.
"""


def main():
    import atexit
    import json
    import os
    import tempfile

    fd, empty = tempfile.mkstemp(prefix="aws-lesson-")
    os.close(fd)
    atexit.register(os.remove, empty)
    os.environ.update({"AWS_ACCESS_KEY_ID": "testing", "AWS_SECRET_ACCESS_KEY": "testing",
                       "AWS_DEFAULT_REGION": "us-east-1", "AWS_EC2_METADATA_DISABLED": "true",
                       "AWS_CONFIG_FILE": empty, "AWS_SHARED_CREDENTIALS_FILE": empty})
    os.environ.pop("AWS_PROFILE", None)
    os.environ.pop("AWS_SESSION_TOKEN", None)

    import boto3
    from moto import mock_aws

    def show(label, call):
        try:
            call()
            print(f"{label}: accepted by the mock (no error)")
        except Exception as err:          # print whatever the mock raises
            print(f"{label}: {err}")

    with mock_aws():
        iam, s3, ec2 = boto3.client("iam"), boto3.client("s3"), boto3.client("ec2")
        trust = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow",
                 "Principal": {"Service": "ec2.amazonaws.com"}, "Action": "sts:AssumeRole"}]}
        iam.create_role(RoleName="r", AssumeRolePolicyDocument=json.dumps(trust))
        iam.put_role_policy(RoleName="r", PolicyName="p", PolicyDocument=json.dumps(
            {"Version": "2012-10-17", "Statement": [
                {"Effect": "Allow", "Action": "s3:GetObject", "Resource": "*"}]}))
        show("delete a role that still has a policy", lambda: iam.delete_role(RoleName="r"))
        show("Principal inside an identity-based policy", lambda: iam.put_role_policy(
            RoleName="r", PolicyName="q", PolicyDocument=json.dumps(
                {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Principal": "*",
                 "Action": "s3:GetObject", "Resource": "*"}]})))
        s3.create_bucket(Bucket="lesson-del-123456789012")
        s3.put_object(Bucket="lesson-del-123456789012", Key="k", Body=b"x")
        show("delete a bucket that still has objects",
             lambda: s3.delete_bucket(Bucket="lesson-del-123456789012"))
        show("bucket name with capitals and underscore",
             lambda: s3.create_bucket(Bucket="Lesson_Data"))
        vpc = ec2.create_vpc(CidrBlock="10.0.0.0/16")["Vpc"]["VpcId"]
        ec2.create_subnet(VpcId=vpc, CidrBlock="10.0.1.0/24")
        show("delete a VPC that still has a subnet", lambda: ec2.delete_vpc(VpcId=vpc))
        show("VPC larger than /16", lambda: ec2.create_vpc(CidrBlock="10.0.0.0/8"))
        show("second subnet with the same CIDR",
             lambda: ec2.create_subnet(VpcId=vpc, CidrBlock="10.0.1.0/24"))
        show("queue that does not exist",
             lambda: boto3.client("sqs").get_queue_url(QueueName="nope"))
        show("table that does not exist",
             lambda: boto3.resource("dynamodb").Table("nope").get_item(Key={"pk": "x"}))
        show("Lambda with a role that does not exist", lambda: boto3.client("lambda").create_function(
            FunctionName="f", Runtime="python3.13", Handler="a.h", Code={"ZipFile": b"x"},
            Role="arn:aws:iam::123456789012:role/missing"))
        show("log group that does not exist", lambda: boto3.client("logs").put_retention_policy(
            logGroupName="/x", retentionInDays=14))


if __name__ == "__main__":
    main()
