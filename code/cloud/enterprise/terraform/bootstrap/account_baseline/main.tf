# bootstrap/account_baseline -- applied ONCE in each workload account (dev, stage, prod),
# by a person with an Identity Center admin session, before any pipeline exists.
#
# It creates what every later stack needs and cannot create for itself:
#   * the S3 bucket (+ KMS key) that holds this account's Terraform state
#   * the two roles the pipeline will use in this account:
#       terraform-plan   read-only, assumed by the CI plan role
#       terraform-apply  can change the application's resources, assumed by the CI apply role
#
# Chicken-and-egg: this stack cannot keep its own state in a bucket it has not created yet.
# It starts with local state (no backend block), and after the first apply you uncomment
# backend.tf.example's block and run `terraform init -migrate-state` (see the lesson, Part 3).
#
# Teaching configuration: syntax-checked with `terraform validate`; never planned or applied here.

terraform {
  required_version = ">= 1.10"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = {
      ManagedBy   = "terraform"
      Stack       = "bootstrap-account-baseline"
      Environment = var.environment
      Owner       = "platform-team"
    }
  }
}

data "aws_caller_identity" "current" {}
data "aws_partition" "current" {}

locals {
  account_id   = data.aws_caller_identity.current.account_id
  state_bucket = "tfstate-${var.org_prefix}-${var.environment}-${local.account_id}"
  app_prefix   = "qa-${var.environment}"
}

# ---------------------------------------------------------------- state encryption key
resource "aws_kms_key" "state" {
  description             = "Encrypts Terraform state for ${var.environment}"
  enable_key_rotation     = true
  deletion_window_in_days = 30
}

resource "aws_kms_alias" "state" {
  name          = "alias/terraform-state-${var.environment}"
  target_key_id = aws_kms_key.state.key_id
}

# ---------------------------------------------------------------- state bucket
resource "aws_s3_bucket" "state" {
  bucket = local.state_bucket
  lifecycle {
    prevent_destroy = true # deleting state orphans every resource it tracks
  }
}

resource "aws_s3_bucket_versioning" "state" {
  bucket = aws_s3_bucket.state.id
  versioning_configuration {
    status = "Enabled" # every state write keeps the previous version: your undo
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "state" {
  bucket = aws_s3_bucket.state.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm     = "aws:kms"
      kms_master_key_id = aws_kms_key.state.arn
    }
    bucket_key_enabled = true
  }
}

resource "aws_s3_bucket_public_access_block" "state" {
  bucket                  = aws_s3_bucket.state.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_ownership_controls" "state" {
  bucket = aws_s3_bucket.state.id
  rule {
    object_ownership = "BucketOwnerEnforced"
  }
}

data "aws_iam_policy_document" "state_bucket" {
  statement {
    sid     = "DenyInsecureTransport"
    effect  = "Deny"
    actions = ["s3:*"]
    resources = [
      aws_s3_bucket.state.arn,
      "${aws_s3_bucket.state.arn}/*",
    ]
    principals {
      type        = "*"
      identifiers = ["*"]
    }
    condition {
      test     = "Bool"
      variable = "aws:SecureTransport"
      values   = ["false"]
    }
  }
}

resource "aws_s3_bucket_policy" "state" {
  bucket = aws_s3_bucket.state.id
  policy = data.aws_iam_policy_document.state_bucket.json
}

# ---------------------------------------------------------------- shared policy pieces
# What both roles need to use the backend: list the bucket, read the state,
# read/write/delete the .tflock lock file, and use the KMS key.
data "aws_iam_policy_document" "state_read_and_lock" {
  statement {
    sid       = "ListStateBucket"
    actions   = ["s3:ListBucket"]
    resources = [aws_s3_bucket.state.arn]
  }
  statement {
    sid       = "ReadState"
    actions   = ["s3:GetObject"]
    resources = ["${aws_s3_bucket.state.arn}/*"]
  }
  statement {
    sid       = "LockFile"
    actions   = ["s3:PutObject", "s3:DeleteObject"]
    resources = ["${aws_s3_bucket.state.arn}/*.tflock"]
  }
  statement {
    sid       = "StateKey"
    actions   = ["kms:Decrypt", "kms:Encrypt", "kms:GenerateDataKey", "kms:DescribeKey"]
    resources = [aws_kms_key.state.arn]
  }
}

data "aws_iam_policy_document" "state_write" {
  statement {
    sid       = "WriteState"
    actions   = ["s3:PutObject"]
    resources = ["${aws_s3_bucket.state.arn}/*.tfstate"]
  }
}

# ---------------------------------------------------------------- terraform-plan role
data "aws_iam_policy_document" "trust_plan" {
  statement {
    actions = ["sts:AssumeRole", "sts:TagSession"]
    principals {
      type        = "AWS"
      identifiers = var.ci_read_role_arns # the plan and drift roles in shared services, nothing else
    }
  }
}

resource "aws_iam_role" "plan" {
  name                 = "terraform-plan"
  assume_role_policy   = data.aws_iam_policy_document.trust_plan.json
  max_session_duration = 3600
}

# Plan must be able to READ every resource it manages. ReadOnlyAccess is broad, so we
# remove the data-plane reads a plan never needs: secret values, table items (through the
# item API, PartiQL and table streams), queue messages, log events (direct reads, Logs
# Insights queries and live tail), and objects or object versions outside the state bucket.
# Every action name below was looked up in the Service Authorization Reference on 2026-12-08.
# A deny list is never complete: lambda:GetFunction stays allowed because Terraform needs it
# to read the function, and ReadOnlyAccess still allows data reads in services this
# application does not use (for example ssm:Get*, kinesis:Get*). See the lesson, section 4.5.
resource "aws_iam_role_policy_attachment" "plan_readonly" {
  role       = aws_iam_role.plan.name
  policy_arn = "arn:${data.aws_partition.current.partition}:iam::aws:policy/ReadOnlyAccess"
}

data "aws_iam_policy_document" "plan_limits" {
  source_policy_documents = [data.aws_iam_policy_document.state_read_and_lock.json]
  statement {
    sid    = "NoDataPlaneReads"
    effect = "Deny"
    actions = [
      "secretsmanager:GetSecretValue",
      "dynamodb:GetItem",
      "dynamodb:BatchGetItem",
      "dynamodb:Query",
      "dynamodb:Scan",
      "dynamodb:PartiQLSelect", # a SELECT statement reads items too
      "dynamodb:GetRecords",    # item images from a table stream
      "sqs:ReceiveMessage",
      "logs:GetLogEvents",
      "logs:FilterLogEvents",
      "logs:StartQuery", # Logs Insights
      "logs:GetQueryResults",
      "logs:GetLogRecord",
      "logs:StartLiveTail",
    ]
    resources = ["*"]
  }
  statement {
    sid           = "NoObjectReadsOutsideState"
    effect        = "Deny"
    actions       = ["s3:GetObject", "s3:GetObjectVersion"]
    not_resources = ["${aws_s3_bucket.state.arn}/*"]
  }
}

resource "aws_iam_role_policy" "plan" {
  name   = "state-and-limits"
  role   = aws_iam_role.plan.id
  policy = data.aws_iam_policy_document.plan_limits.json
}

# ---------------------------------------------------------------- terraform-apply role
data "aws_iam_policy_document" "trust_apply" {
  statement {
    actions = ["sts:AssumeRole", "sts:TagSession"]
    principals {
      type        = "AWS"
      identifiers = [var.ci_apply_role_arn]
    }
  }
}

resource "aws_iam_role" "apply" {
  name                 = "terraform-apply"
  assume_role_policy   = data.aws_iam_policy_document.trust_apply.json
  max_session_duration = 3600
}

# Least privilege for apply: only the services the application uses, and where the
# service supports it, only resources whose names start with the application prefix.
data "aws_iam_policy_document" "apply" {
  source_policy_documents = [
    data.aws_iam_policy_document.state_read_and_lock.json,
    data.aws_iam_policy_document.state_write.json,
  ]
  statement {
    sid     = "AppNamedResources"
    actions = ["lambda:*", "dynamodb:*", "logs:*", "sns:*", "cloudwatch:*"]
    resources = [
      "arn:${data.aws_partition.current.partition}:lambda:${var.region}:${local.account_id}:function:${local.app_prefix}-*",
      "arn:${data.aws_partition.current.partition}:dynamodb:${var.region}:${local.account_id}:table/${local.app_prefix}-*",
      "arn:${data.aws_partition.current.partition}:logs:${var.region}:${local.account_id}:log-group:/aws/lambda/${local.app_prefix}-*",
      "arn:${data.aws_partition.current.partition}:logs:${var.region}:${local.account_id}:log-group:/aws/apigateway/${local.app_prefix}-*",
      "arn:${data.aws_partition.current.partition}:sns:${var.region}:${local.account_id}:${local.app_prefix}-*",
      "arn:${data.aws_partition.current.partition}:cloudwatch:${var.region}:${local.account_id}:alarm:${local.app_prefix}-*",
    ]
  }
  statement {
    sid = "ServicesWithoutNameScoping"
    # API Gateway HTTP API IDs and new KMS key IDs are generated, so names cannot scope them.
    # API Gateway has no IAM action named TagResource or UntagResource. The Service
    # Authorization Reference (Amazon API Gateway Management V2, read 2026-12-08) authorises
    # the TagResource operation with apigateway:PATCH, POST and PUT, UntagResource with
    # apigateway:DELETE and PATCH, and GetTags with apigateway:GET, on the Tags resource
    # (/tags/<resource ARN>). The five verbs below therefore already cover tagging.
    actions = [
      "apigateway:GET", "apigateway:POST", "apigateway:PUT", "apigateway:PATCH",
      "apigateway:DELETE",
      "kms:CreateKey", "kms:CreateAlias", "kms:DeleteAlias", "kms:DescribeKey",
      "kms:EnableKeyRotation", "kms:GetKeyPolicy", "kms:GetKeyRotationStatus",
      "kms:ListResourceTags", "kms:PutKeyPolicy", "kms:ScheduleKeyDeletion", "kms:TagResource",
      "logs:DescribeLogGroups", "logs:CreateLogDelivery", "logs:GetLogDelivery",
      "logs:UpdateLogDelivery", "logs:DeleteLogDelivery", "logs:ListLogDeliveries",
      "logs:PutResourcePolicy", "logs:DescribeResourcePolicies", # HTTP API access logging
      "budgets:ModifyBudget", "budgets:ViewBudget",
      "lambda:GetLayerVersion", "sns:ListTopics",
    ]
    resources = ["*"]
  }
  statement {
    # The table and the function's environment variables use the application's customer
    # managed KMS key. DynamoDB uses the key "on behalf of the principal who makes the
    # selection" and needs Encrypt, Decrypt, ReEncrypt*, GenerateDataKey*, DescribeKey and
    # CreateGrant (DynamoDB developer guide, "encryption usage notes"); Lambda needs
    # CreateGrant and Encrypt to configure the key and Decrypt to read the variables back
    # (Lambda developer guide, "configuration-envvars-encryption"). kms:DescribeKey is in the
    # statement above. The key ID does not exist before the first apply, so the resource is
    # "*" and kms:ViaService limits the use to requests those two services make for this
    # role: the role cannot call these actions on a key directly.
    # Read from the two pages on 2026-12-08; never exercised against an AWS account.
    sid = "AppKeyViaDynamoDBAndLambda"
    actions = [
      "kms:CreateGrant", "kms:Encrypt", "kms:Decrypt", "kms:GenerateDataKey*", "kms:ReEncrypt*",
    ]
    resources = ["arn:${data.aws_partition.current.partition}:kms:${var.region}:${local.account_id}:key/*"]
    condition {
      test     = "StringEquals"
      variable = "kms:ViaService"
      values   = ["dynamodb.${var.region}.amazonaws.com", "lambda.${var.region}.amazonaws.com"]
    }
  }
  statement {
    sid = "AppRolesOnly"
    actions = [
      "iam:CreateRole", "iam:DeleteRole", "iam:GetRole", "iam:TagRole", "iam:UntagRole",
      "iam:PutRolePolicy", "iam:DeleteRolePolicy", "iam:GetRolePolicy", "iam:ListRolePolicies",
      "iam:ListAttachedRolePolicies", "iam:ListInstanceProfilesForRole", "iam:UpdateAssumeRolePolicy",
    ]
    resources = ["arn:${data.aws_partition.current.partition}:iam::${local.account_id}:role/${local.app_prefix}-*"]
  }
  statement {
    sid       = "PassAppRolesToLambdaOnly"
    actions   = ["iam:PassRole"]
    resources = ["arn:${data.aws_partition.current.partition}:iam::${local.account_id}:role/${local.app_prefix}-*"]
    condition {
      test     = "StringEquals"
      variable = "iam:PassedToService"
      values   = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role_policy" "apply" {
  name   = "deploy-qa-app"
  role   = aws_iam_role.apply.id
  policy = data.aws_iam_policy_document.apply.json
}
