def parse_arn(arn):
    """Split an Amazon Resource Name into its documented fields.

    Format: arn:partition:service:region:account-id:resource
    The resource part is one of: resource-id, resource-type/resource-id,
    or resource-type:resource-id. S3 is special: "bucket/key".
    """
    parts = arn.split(":", 5)            # at most 6 pieces; the resource may contain ":"
    if len(parts) != 6 or parts[0] != "arn":
        raise ValueError(f"not an ARN: {arn!r}")
    _, partition, service, region, account, resource = parts
    if not partition or not service or not resource:
        raise ValueError(f"missing partition, service or resource: {arn!r}")
    fields = {"partition": partition, "service": service,
              "region": region, "account": account,
              "resource_type": None, "resource_id": resource}
    if service == "s3":                  # arn:aws:s3:::bucket or arn:aws:s3:::bucket/key
        bucket, _, key = resource.partition("/")
        fields.update(resource_type="bucket" if not key else "object",
                      resource_id=resource, bucket=bucket, key=key or None)
        return fields
    cut = [i for i in (resource.find("/"), resource.find(":")) if i != -1]
    if cut:                              # split at whichever separator comes first
        i = min(cut)
        fields.update(resource_type=resource[:i], resource_id=resource[i + 1:])
    return fields


examples = [
    "arn:aws:iam::123456789012:user/johndoe",
    "arn:aws:sns:us-east-1:123456789012:example-sns-topic-name",
    "arn:aws:ec2:us-east-1:123456789012:vpc/vpc-0e9801d129EXAMPLE",
    "arn:aws:s3:::amzn-s3-demo-bucket/photos/cat.png",
    "arn:aws:lambda:us-east-1:123456789012:function:my-function:PROD",
]
for arn in examples:
    f = parse_arn(arn)
    print(arn)
    print(f"  service={f['service']} region={f['region'] or '(none)'} "
          f"account={f['account'] or '(none)'}")
    print(f"  type={f['resource_type']} id={f['resource_id']}")

try:
    parse_arn("aws:s3:::missing-prefix")
except ValueError as err:
    print("ValueError:", err)
