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
from botocore.exceptions import ClientError
from botocore.paginate import Paginator
from moto import mock_aws

TAG_KEY, TAG_VALUE = "Project", "aws-from-zero"
TAGS = [{"Key": TAG_KEY, "Value": TAG_VALUE}]


def create_lesson_resources():
    """Make a reduced fixture; this is not the full vpc-build network."""
    s3, ec2, iam = boto3.client("s3"), boto3.client("ec2"), boto3.client("iam")
    s3.create_bucket(Bucket="lesson-data-123456789012")
    s3.put_bucket_tagging(Bucket="lesson-data-123456789012", Tagging={"TagSet": TAGS})
    s3.put_bucket_versioning(Bucket="lesson-data-123456789012",
                             VersioningConfiguration={"Status": "Enabled"})
    for body in (b"v1", b"v2"):
        s3.put_object(Bucket="lesson-data-123456789012", Key="notes.txt", Body=body)
    s3.create_bucket(Bucket="someone-elses-bucket-123456789012")      # NOT tagged

    vpc = ec2.create_vpc(CidrBlock="10.0.0.0/16", TagSpecifications=[
        {"ResourceType": "vpc", "Tags": TAGS}])["Vpc"]["VpcId"]
    subnet = ec2.create_subnet(VpcId=vpc, CidrBlock="10.0.1.0/24", TagSpecifications=[
        {"ResourceType": "subnet", "Tags": TAGS}])["Subnet"]["SubnetId"]
    igw = ec2.create_internet_gateway(TagSpecifications=[
        {"ResourceType": "internet-gateway", "Tags": TAGS}])["InternetGateway"]["InternetGatewayId"]
    ec2.attach_internet_gateway(InternetGatewayId=igw, VpcId=vpc)
    image = ec2.describe_images(Owners=["amazon"])["Images"][0]["ImageId"]
    ec2.run_instances(ImageId=image, InstanceType="t3.micro", MinCount=1, MaxCount=1,
                      SubnetId=subnet, TagSpecifications=[
                          {"ResourceType": "instance", "Tags": TAGS}])

    trust = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow",
             "Principal": {"Service": "lambda.amazonaws.com"}, "Action": "sts:AssumeRole"}]}
    role_arn = iam.create_role(RoleName="lesson-lambda-role", Tags=TAGS,
                               AssumeRolePolicyDocument=json.dumps(trust))["Role"]["Arn"]
    iam.put_role_policy(RoleName="lesson-lambda-role", PolicyName="inline",
                        PolicyDocument=json.dumps({"Version": "2012-10-17", "Statement": [{
                            "Effect": "Allow", "Action": "s3:GetObject",
                            "Resource": "arn:aws:s3:::lesson-data-123456789012/*"}]}))
    package = io.BytesIO()
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("app.py", "def handler(event, context):\n    return 1\n")
    boto3.client("lambda").create_function(
        FunctionName="lesson-fn", Runtime="python3.13", Role=role_arn,
        Handler="app.handler", Code={"ZipFile": package.getvalue()},
        Tags={TAG_KEY: TAG_VALUE})
    boto3.client("dynamodb").create_table(
        TableName="lesson-runs", BillingMode="PAY_PER_REQUEST", Tags=TAGS,
        KeySchema=[{"AttributeName": "pk", "KeyType": "HASH"}],
        AttributeDefinitions=[{"AttributeName": "pk", "AttributeType": "S"}])
    boto3.client("sqs").create_queue(QueueName="lesson-jobs", tags={TAG_KEY: TAG_VALUE})


def has_tag(tags):
    return {"Key": TAG_KEY, "Value": TAG_VALUE} in tags


def all_items(client, operation, result_key, **kwargs):
    """Collect every page before a caller makes any deletion."""
    paginator = client.get_paginator(operation)
    return [item for page in paginator.paginate(**kwargs) for item in page.get(result_key, [])]


def table_tags(client, arn):
    # boto3 has no generated paginator for this operation. Its documented
    # NextToken contract still fits botocore's Paginator.
    paginator = Paginator(client.list_tags_of_resource,
                          {"input_token": "NextToken", "output_token": "NextToken",
                           "result_key": "Tags"},
                          client.meta.service_model.operation_model("ListTagsOfResource"))
    return [tag for page in paginator.paginate(ResourceArn=arn) for tag in page.get("Tags", [])]


def inventory():
    """Find tagged roots of the supported types; regional clients use one Region."""
    s3, ec2, iam = boto3.client("s3"), boto3.client("ec2"), boto3.client("iam")
    found = {"ec2_instances": [], "vpcs": [], "s3": [], "lambda": [],   # deletion order
             "dynamodb": [], "sqs": [], "iam_roles": []}
    for bucket in all_items(s3, "list_buckets", "Buckets"):
        try:
            if has_tag(s3.get_bucket_tagging(Bucket=bucket["Name"])["TagSet"]):
                found["s3"].append(bucket["Name"])
        except ClientError as err:       # S3 has no modeled NoSuchTagSet exception class
            if err.response["Error"]["Code"] != "NoSuchTagSet":
                raise                   # unreadable tags are not evidence of no tag
    tag_filter = [{"Name": f"tag:{TAG_KEY}", "Values": [TAG_VALUE]}]
    for page in ec2.get_paginator("describe_instances").paginate(Filters=tag_filter + [
            {"Name": "instance-state-name", "Values": ["pending", "running", "stopping",
                                                       "stopped", "shutting-down"]}]):
        found["ec2_instances"] += [i["InstanceId"] for r in page["Reservations"]
                                   for i in r["Instances"]]
    found["vpcs"] = [v["VpcId"] for v in all_items(ec2, "describe_vpcs", "Vpcs", Filters=tag_filter)]
    lam = boto3.client("lambda")
    for fn in all_items(lam, "list_functions", "Functions"):
        if lam.list_tags(Resource=fn["FunctionArn"])["Tags"].get(TAG_KEY) == TAG_VALUE:
            found["lambda"].append(fn["FunctionName"])
    ddb = boto3.client("dynamodb")
    for name in all_items(ddb, "list_tables", "TableNames"):
        arn = ddb.describe_table(TableName=name)["Table"]["TableArn"]
        if has_tag(table_tags(ddb, arn)):
            found["dynamodb"].append(name)
    sqs = boto3.client("sqs")
    for url in all_items(sqs, "list_queues", "QueueUrls", MaxResults=1000):
        if sqs.list_queue_tags(QueueUrl=url).get("Tags", {}).get(TAG_KEY) == TAG_VALUE:
            found["sqs"].append(url)
    for role in all_items(iam, "list_roles", "Roles"):
        if has_tag(all_items(iam, "list_role_tags", "Tags", RoleName=role["RoleName"])):
            found["iam_roles"].append(role["RoleName"])
    return found


def deletion_plan(found):
    """Validate ownership and collect all operations without changing resources.

    Only the reduced fixture is supported. Custom VPC dependencies are refused,
    even if tagged. Defaults disappear with their VPC. Bucket contents and role
    policies belong to the tagged parent and are listed individually below.
    """
    if found != inventory():
        raise ValueError("inventory changed; inspect it again before teardown")
    s3, ec2, iam = boto3.client("s3"), boto3.client("ec2"), boto3.client("iam")
    plan = []

    def add(service, operation, **params):
        plan.append((service, operation, params))

    if found["ec2_instances"]:
        add("ec2", "terminate_instances", InstanceIds=found["ec2_instances"])
    for vpc in found["vpcs"]:
        only = [{"Name": "vpc-id", "Values": [vpc]}]
        checks = [
            ("describe_vpc_endpoints", "VpcEndpoints", lambda r: True),
            ("describe_route_tables", "RouteTables",
             lambda r: not any(a.get("Main") for a in r.get("Associations", []))),
            ("describe_security_groups", "SecurityGroups", lambda r: r["GroupName"] != "default"),
            ("describe_network_acls", "NetworkAcls", lambda r: not r["IsDefault"]),
            ("describe_nat_gateways", "NatGateways", lambda r: r["State"] != "deleted"),
            ("describe_network_interfaces", "NetworkInterfaces",
             lambda r: r.get("Attachment", {}).get("InstanceId") not in found["ec2_instances"]),
        ]
        for operation, key, unsupported in checks:
            # DescribeNatGateways calls its filter argument Filter (singular).
            args = {"Filter" if key == "NatGateways" else "Filters": only}
            if any(unsupported(r) for r in all_items(ec2, operation, key, **args)):
                raise ValueError(f"{vpc}: unsupported dependency in {key}; no deletion performed")
        for igw in all_items(ec2, "describe_internet_gateways", "InternetGateways", Filters=[
                {"Name": "attachment.vpc-id", "Values": [vpc]}]):
            if not has_tag(igw.get("Tags", [])):
                raise ValueError(f"unowned internet gateway: {igw['InternetGatewayId']}")
            add("ec2", "detach_internet_gateway", InternetGatewayId=igw["InternetGatewayId"], VpcId=vpc)
            add("ec2", "delete_internet_gateway", InternetGatewayId=igw["InternetGatewayId"])
        for subnet in all_items(ec2, "describe_subnets", "Subnets", Filters=only):
            if not has_tag(subnet.get("Tags", [])):
                raise ValueError(f"unowned subnet: {subnet['SubnetId']}")
            add("ec2", "delete_subnet", SubnetId=subnet["SubnetId"])
        add("ec2", "delete_vpc", VpcId=vpc)
    for bucket in found["s3"]:
        # Materialise pages before deleting: mutating during pagination can skip entries.
        pages = list(s3.get_paginator("list_object_versions").paginate(Bucket=bucket))
        for page in pages:
            for item in page.get("Versions", []) + page.get("DeleteMarkers", []):
                add("s3", "delete_object", Bucket=bucket, Key=item["Key"], VersionId=item["VersionId"])
        add("s3", "delete_bucket", Bucket=bucket)
    for name in found["lambda"]:
        add("lambda", "delete_function", FunctionName=name)
    for name in found["dynamodb"]:
        add("dynamodb", "delete_table", TableName=name)
    for url in found["sqs"]:
        add("sqs", "delete_queue", QueueUrl=url)
    for role in found["iam_roles"]:                     # roles last: others used them
        for policy in all_items(iam, "list_role_policies", "PolicyNames", RoleName=role):
            add("iam", "delete_role_policy", RoleName=role, PolicyName=policy)
        for attached in all_items(iam, "list_attached_role_policies", "AttachedPolicies", RoleName=role):
            add("iam", "detach_role_policy", RoleName=role, PolicyArn=attached["PolicyArn"])
        add("iam", "delete_role", RoleName=role)
    return plan


def teardown(found, dry_run=True):
    """Validate the entire plan before any mutation; dry run is the default."""
    plan = deletion_plan(found)
    for service, operation, params in plan:
        print("would call" if dry_run else "plan to call", f"{service}.{operation}",
              json.dumps(params, sort_keys=True))
    if dry_run:
        return plan
    clients = {service: boto3.client(service) for service, _, _ in plan}
    for service, operation, params in plan:
        getattr(clients[service], operation)(**params)
        if operation == "terminate_instances":
            clients[service].get_waiter("instance_terminated").wait(**params)
    return plan


with mock_aws():
    create_lesson_resources()
    found = inventory()
    print("inventory:", {kind: len(names) for kind, names in found.items()})
    teardown(found)                                     # dry run: a plan, no deletes
    teardown(found, dry_run=False)
    print("inventory after:", {kind: len(names) for kind, names in inventory().items()})
    print("untagged bucket untouched:",
          [b["Name"] for b in boto3.client("s3").list_buckets()["Buckets"]])
