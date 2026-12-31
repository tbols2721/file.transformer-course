resource "aws_cloudwatch_log_group" "api" {
  name              = "/aws/lambda/${local.name}-api"
  retention_in_days = var.log_retention_days
}

resource "aws_cloudwatch_log_group" "worker" {
  name              = "/aws/lambda/${local.name}-worker"
  retention_in_days = var.log_retention_days
}

resource "aws_lambda_function" "api" {
  function_name    = "${local.name}-api"
  role             = aws_iam_role.api.arn
  runtime          = "python3.13"
  handler          = "notesqa.handlers.api_handler"
  filename         = data.archive_file.package.output_path
  source_code_hash = data.archive_file.package.output_base64sha256
  timeout          = var.lambda_timeout_seconds
  memory_size      = 512
  publish          = true

  reserved_concurrent_executions = var.api_reserved_concurrency

  environment {
    variables = {
      PROJECT     = var.project
      ENVIRONMENT = var.environment
      TABLE_NAME  = aws_dynamodb_table.main.name
      QUEUE_URL   = aws_sqs_queue.jobs.url
      MODEL_ID    = var.model_id
      MAX_TOKENS  = "300"
    }
  }

  tracing_config {
    mode = "Active"
  }

  depends_on = [aws_cloudwatch_log_group.api, aws_iam_role_policy.api]
}

resource "aws_lambda_alias" "api_live" {
  name             = "live"
  function_name    = aws_lambda_function.api.function_name
  function_version = aws_lambda_function.api.version
}

resource "aws_lambda_function" "worker" {
  function_name    = "${local.name}-worker"
  role             = aws_iam_role.worker.arn
  runtime          = "python3.13"
  handler          = "notesqa.handlers.worker_handler"
  filename         = data.archive_file.package.output_path
  source_code_hash = data.archive_file.package.output_base64sha256
  timeout          = var.lambda_timeout_seconds
  memory_size      = 512

  environment {
    variables = {
      PROJECT     = var.project
      ENVIRONMENT = var.environment
      TABLE_NAME  = aws_dynamodb_table.main.name
      MODEL_ID    = var.model_id
      MAX_TOKENS  = "300"
    }
  }

  depends_on = [aws_cloudwatch_log_group.worker, aws_iam_role_policy.worker]
}

resource "aws_lambda_event_source_mapping" "jobs" {
  event_source_arn        = aws_sqs_queue.jobs.arn
  function_name           = aws_lambda_function.worker.arn
  batch_size              = 1
  function_response_types = ["ReportBatchItemFailures"]

  scaling_config {
    maximum_concurrency = 5
  }
}
