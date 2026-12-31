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

TAGS = [{"Key": "Project", "Value": "aws-from-zero"}]


def tagged(resource_type):
    return [{"ResourceType": resource_type, "Tags": TAGS}]


with mock_aws():
    ec2 = boto3.client("ec2")

    # 1. The VPC: your private address space, 10.0.0.0/16.
    vpc_id = ec2.create_vpc(CidrBlock="10.0.0.0/16",
                            TagSpecifications=tagged("vpc"))["Vpc"]["VpcId"]

    # 2. Two subnets in one Availability Zone.
    public_id = ec2.create_subnet(VpcId=vpc_id, CidrBlock="10.0.1.0/24",
                                  AvailabilityZone="us-east-1a",
                                  TagSpecifications=tagged("subnet"))["Subnet"]["SubnetId"]
    private_id = ec2.create_subnet(VpcId=vpc_id, CidrBlock="10.0.2.0/24",
                                   AvailabilityZone="us-east-1a",
                                   TagSpecifications=tagged("subnet"))["Subnet"]["SubnetId"]

    # 3. An internet gateway, attached to the VPC.
    igw_id = ec2.create_internet_gateway(
        TagSpecifications=tagged("internet-gateway"))["InternetGateway"]["InternetGatewayId"]
    ec2.attach_internet_gateway(InternetGatewayId=igw_id, VpcId=vpc_id)

    # 4. The public route table sends 0.0.0.0/0 to the gateway. That route
    #    is what makes the subnet "public".
    public_rt = ec2.create_route_table(
        VpcId=vpc_id, TagSpecifications=tagged("route-table"))["RouteTable"]["RouteTableId"]
    ec2.create_route(RouteTableId=public_rt, DestinationCidrBlock="0.0.0.0/0",
                     GatewayId=igw_id)
    ec2.associate_route_table(RouteTableId=public_rt, SubnetId=public_id)

    # 5. The private route table has only the local route. A gateway
    #    endpoint lets the private subnet reach S3 without the internet.
    private_rt = ec2.create_route_table(
        VpcId=vpc_id, TagSpecifications=tagged("route-table"))["RouteTable"]["RouteTableId"]
    ec2.associate_route_table(RouteTableId=private_rt, SubnetId=private_id)
    endpoint = ec2.create_vpc_endpoint(VpcId=vpc_id, VpcEndpointType="Gateway",
                                       ServiceName="com.amazonaws.us-east-1.s3",
                                       TagSpecifications=tagged("vpc-endpoint"),
                                       RouteTableIds=[private_rt])["VpcEndpoint"]

    # 6. A security group that admits HTTPS only from inside the VPC.
    sg_id = ec2.create_security_group(GroupName="lesson-https-internal",
                                      Description="HTTPS from inside the VPC",
                                      TagSpecifications=tagged("security-group"),
                                      VpcId=vpc_id)["GroupId"]
    ec2.authorize_security_group_ingress(GroupId=sg_id, IpPermissions=[{
        "IpProtocol": "tcp", "FromPort": 443, "ToPort": 443,
        "IpRanges": [{"CidrIp": "10.0.0.0/16", "Description": "inside the VPC"}]}])

    # Print the network as a tree, reading everything back from the API.
    vpc = ec2.describe_vpcs(VpcIds=[vpc_id])["Vpcs"][0]
    print(f"VPC {vpc['CidrBlock']}")
    for subnet in sorted(ec2.describe_subnets(Filters=[{"Name": "vpc-id", "Values": [vpc_id]}])
                         ["Subnets"], key=lambda s: s["CidrBlock"]):
        table = ec2.describe_route_tables(Filters=[
            {"Name": "association.subnet-id", "Values": [subnet["SubnetId"]]}])["RouteTables"][0]
        kind = "public " if subnet["SubnetId"] == public_id else "private"
        print(f"  {kind} subnet {subnet['CidrBlock']} in {subnet['AvailabilityZone']}"
              f" ({subnet['AvailableIpAddressCount']} free addresses)")
        for route in table["Routes"]:
            destination = route.get("DestinationCidrBlock") or "S3 prefix list"
            gateway = route.get("GatewayId", "")
            target = ("local" if gateway == "local" else
                      "internet gateway" if gateway.startswith("igw-") else
                      "S3 gateway endpoint" if gateway.startswith("vpce-") else gateway)
            print(f"      route {destination:<15} -> {target}")
    print("  S3 gateway endpoint:", endpoint["VpcEndpointType"], endpoint["ServiceName"])
    rule = ec2.describe_security_groups(GroupIds=[sg_id])["SecurityGroups"][0]["IpPermissions"][0]
    print(f"  security group: allow tcp {rule['FromPort']} from {rule['IpRanges'][0]['CidrIp']}")
