# modules/qa_service -- the request path: HTTP API -> Lambda -> (DynamoDB, Bedrock).
#
# Security choices, each answering a row of the lesson's threat model:
#   * the route requires authorization (IAM signatures by default, or a JWT authorizer);
#     it is never NONE
#   * stage-level throttling caps request rate (cost runaway, abuse)
#   * reserved concurrency caps how many Lambda copies run at once (cost runaway)
#   * the function's role can call exactly one model family, one table, its own log group
#   * logs are encrypted with the application's KMS key and expire

terraform {
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
    archive = {
      source  = "hashicorp/archive"
      version = "~> 2.4"
    }
  }
}

data "aws_caller_identity" "current" {}
data "aws_region" "current" {}

locals {
  function_name = "${var.name_prefix}-ask"
  region        = data.aws_region.current.region
  account_id    = data.aws_caller_identity.current.account_id
  # Converse through a cross-Region inference profile needs permission on the profile AND on
  # the foundation model in every Region the profile may route to (Bedrock user guide,
  # "Prerequisites for inference profiles"). The Converse API reference adds that the
  # permission is also checked on the Bedrock "project" (the account's default project when
  # the request names none); project/* keeps that to this account and Region.
  profile_arn = "arn:aws:bedrock:${local.region}:${local.account_id}:inference-profile/${var.inference_profile_id}"
  profile_resources = [
    local.profile_arn,
    "arn:aws:bedrock:${local.region}:${local.account_id}:project/*",
  ]
  foundation_model_resources = [
    for r in var.inference_profile_regions : "arn:aws:bedrock:${r}::foundation-model/${var.foundation_model_id}"
  ]
}

# ---------------------------------------------------------------- package the code
data "archive_file" "lambda" {
  type        = "zip"
  source_dir  = var.source_dir
  output_path = "${path.root}/.build/${local.function_name}.zip"
  excludes    = ["__pycache__"]
}

# ---------------------------------------------------------------- logs
resource "aws_cloudwatch_log_group" "lambda" {
  name              = "/aws/lambda/${local.function_name}"
  retention_in_days = var.log_retention_days
  kms_key_id        = var.kms_key_arn
}

resource "aws_cloudwatch_log_group" "api_access" {
  name              = "/aws/apigateway/${var.name_prefix}-http"
  retention_in_days = var.log_retention_days
  kms_key_id        = var.kms_key_arn
}

# ---------------------------------------------------------------- execution role
data "aws_iam_policy_document" "lambda_trust" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [local.account_id]
    }
  }
}

resource "aws_iam_role" "lambda" {
  name               = "${var.name_prefix}-ask-role"
  assume_role_policy = data.aws_iam_policy_document.lambda_trust.json
}

data "aws_iam_policy_document" "lambda" {
  statement {
    sid       = "OwnLogGroupOnly"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.lambda.arn}:*"]
  }
  statement {
    sid       = "ConversationTable"
    actions   = ["dynamodb:GetItem", "dynamodb:PutItem"]
    resources = [var.table_arn]
  }
  statement {
    sid       = "TableKeyThroughDynamoDBOnly"
    actions   = ["kms:Decrypt", "kms:Encrypt", "kms:GenerateDataKey", "kms:DescribeKey"]
    resources = [var.kms_key_arn]
    condition {
      test     = "StringEquals"
      variable = "kms:ViaService"
      values   = ["dynamodb.${local.region}.amazonaws.com"]
    }
  }
  statement {
    sid       = "InvokeThroughProfile"
    actions   = ["bedrock:InvokeModel"] # Converse; add InvokeModelWithResponseStream for ConverseStream
    resources = local.profile_resources
  }
  statement {
    # The foundation model in each routed Region, but only for calls made through the profile
    # (condition key bedrock:InferenceProfileArn, Bedrock user guide "Prerequisites for inference profiles").
    # The Service Authorization Reference gives this key the type ARN, so the operator is an
    # ARN operator. The value has no wildcard, so ArnEquals matches this one profile only.
    sid       = "FoundationModelOnlyViaProfile"
    actions   = ["bedrock:InvokeModel"]
    resources = local.foundation_model_resources
    condition {
      test     = "ArnEquals"
      variable = "bedrock:InferenceProfileArn"
      values   = [local.profile_arn]
    }
  }
  dynamic "statement" {
    for_each = var.guardrail_arn == "" ? [] : [var.guardrail_arn]
    content {
      sid       = "UseOneGuardrail"
      actions   = ["bedrock:ApplyGuardrail"]
      resources = [statement.value]
    }
  }
}

resource "aws_iam_role_policy" "lambda" {
  name   = "least-privilege"
  role   = aws_iam_role.lambda.id
  policy = data.aws_iam_policy_document.lambda.json
}

# ---------------------------------------------------------------- function
resource "aws_lambda_function" "ask" {
  function_name                  = local.function_name
  role                           = aws_iam_role.lambda.arn
  runtime                        = var.python_runtime
  handler                        = "qa_handler.handler"
  filename                       = data.archive_file.lambda.output_path
  source_code_hash               = data.archive_file.lambda.output_base64sha256
  memory_size                    = var.memory_mb
  timeout                        = var.timeout_seconds
  reserved_concurrent_executions = var.reserved_concurrency
  kms_key_arn                    = var.kms_key_arn # encrypts environment variables at rest

  environment {
    variables = {
      TABLE_NAME        = var.table_name
      MODEL_ID          = var.inference_profile_id
      MAX_TOKENS        = tostring(var.max_tokens)
      HISTORY_TTL_DAYS  = tostring(var.history_ttl_days)
      GUARDRAIL_ID      = var.guardrail_id
      GUARDRAIL_VERSION = var.guardrail_version
    }
  }

  logging_config {
    log_format = "Text"
    log_group  = aws_cloudwatch_log_group.lambda.name
  }

  depends_on = [aws_iam_role_policy.lambda]
}

# ---------------------------------------------------------------- HTTP API
resource "aws_apigatewayv2_api" "http" {
  name          = "${var.name_prefix}-http"
  protocol_type = "HTTP"
}

resource "aws_apigatewayv2_integration" "ask" {
  api_id                 = aws_apigatewayv2_api.http.id
  integration_type       = "AWS_PROXY"
  integration_uri        = aws_lambda_function.ask.invoke_arn
  payload_format_version = "2.0"
}

resource "aws_apigatewayv2_authorizer" "jwt" {
  count            = var.jwt_issuer == "" ? 0 : 1
  api_id           = aws_apigatewayv2_api.http.id
  name             = "${var.name_prefix}-jwt"
  authorizer_type  = "JWT"
  identity_sources = ["$request.header.Authorization"]
  jwt_configuration {
    issuer   = var.jwt_issuer
    audience = var.jwt_audience
  }
}

resource "aws_apigatewayv2_route" "ask" {
  api_id             = aws_apigatewayv2_api.http.id
  route_key          = "POST /ask"
  target             = "integrations/${aws_apigatewayv2_integration.ask.id}"
  authorization_type = var.jwt_issuer == "" ? "AWS_IAM" : "JWT"
  authorizer_id      = var.jwt_issuer == "" ? null : aws_apigatewayv2_authorizer.jwt[0].id
}

resource "aws_apigatewayv2_stage" "default" {
  api_id      = aws_apigatewayv2_api.http.id
  name        = "$default"
  auto_deploy = true

  default_route_settings {
    throttling_rate_limit  = var.throttle_rate_per_second
    throttling_burst_limit = var.throttle_burst
  }

  access_log_settings {
    destination_arn = aws_cloudwatch_log_group.api_access.arn
    format = jsonencode({
      requestId = "$context.requestId"
      ip        = "$context.identity.sourceIp"
      route     = "$context.routeKey"
      status    = "$context.status"
      latencyMs = "$context.responseLatency"
    })
  }
}

resource "aws_lambda_permission" "api" {
  statement_id  = "AllowHttpApiInvoke"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.ask.function_name
  principal     = "apigateway.amazonaws.com"
  source_arn    = "${aws_apigatewayv2_api.http.execution_arn}/*/*/ask"
}
