data "aws_iam_policy_document" "lambda_trust" {
  statement {
    effect  = "Allow"
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "api" {
  name               = "${local.name}-api"
  assume_role_policy = data.aws_iam_policy_document.lambda_trust.json
}

resource "aws_iam_role" "worker" {
  name               = "${local.name}-worker"
  assume_role_policy = data.aws_iam_policy_document.lambda_trust.json
}

resource "aws_iam_role_policy" "api" {
  name = "permissions"
  role = aws_iam_role.api.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid      = "WriteOwnLogs"
        Effect   = "Allow"
        Action   = ["logs:CreateLogStream", "logs:PutLogEvents"]
        Resource = "${aws_cloudwatch_log_group.api.arn}:*"
      },
      {
        Sid      = "ItemsInOneTable"
        Effect   = "Allow"
        Action   = ["dynamodb:GetItem", "dynamodb:PutItem", "dynamodb:Query"]
        Resource = aws_dynamodb_table.main.arn
      },
      {
        Sid      = "SendJobs"
        Effect   = "Allow"
        Action   = "sqs:SendMessage"
        Resource = aws_sqs_queue.jobs.arn
      },
      {
        Sid      = "InvokeThroughProfile"
        Effect   = "Allow"
        Action   = "bedrock:InvokeModel"
        Resource = [local.profile_arn, "arn:aws:bedrock:${var.region}:${local.account_id}:project/*"]
      },
      {
        Sid       = "FoundationModelOnlyViaProfile"
        Effect    = "Allow"
        Action    = "bedrock:InvokeModel"
        Resource  = local.model_arns
        Condition = { StringEquals = { "bedrock:InferenceProfileArn" = local.profile_arn } }
      },
      {
        # Active tracing (lambda.tf) sends segments to X-Ray. These two actions have no resource type.
        Sid      = "SendTraces"
        Effect   = "Allow"
        Action   = ["xray:PutTelemetryRecords", "xray:PutTraceSegments"]
        Resource = "*"
      },
    ]
  })
}

resource "aws_iam_role_policy" "worker" {
  name = "permissions"
  role = aws_iam_role.worker.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid      = "WriteOwnLogs"
        Effect   = "Allow"
        Action   = ["logs:CreateLogStream", "logs:PutLogEvents"]
        Resource = "${aws_cloudwatch_log_group.worker.arn}:*"
      },
      {
        Sid      = "ItemsInOneTable"
        Effect   = "Allow"
        Action   = ["dynamodb:GetItem", "dynamodb:Query", "dynamodb:UpdateItem"]
        Resource = aws_dynamodb_table.main.arn
      },
      {
        Sid      = "ConsumeJobs"
        Effect   = "Allow"
        Action   = ["sqs:ReceiveMessage", "sqs:DeleteMessage", "sqs:GetQueueAttributes"]
        Resource = aws_sqs_queue.jobs.arn
      },
      {
        Sid      = "InvokeThroughProfile"
        Effect   = "Allow"
        Action   = "bedrock:InvokeModel"
        Resource = [local.profile_arn, "arn:aws:bedrock:${var.region}:${local.account_id}:project/*"]
      },
      {
        Sid       = "FoundationModelOnlyViaProfile"
        Effect    = "Allow"
        Action    = "bedrock:InvokeModel"
        Resource  = local.model_arns
        Condition = { StringEquals = { "bedrock:InferenceProfileArn" = local.profile_arn } }
      },
    ]
  })
}
