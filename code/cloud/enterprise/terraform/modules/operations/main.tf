# modules/operations -- the alerts that tell a person something is wrong or expensive.
#
#   SNS topic (KMS-encrypted)  <- CloudWatch alarms and the AWS Budgets alert publish here
#   alarms: Lambda errors, Lambda throttles, Bedrock throttles, high model latency
#   budget: monthly cost limit for resources tagged Application=<app>, alert at 80 % actual
#           and 100 % forecast

terraform {
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

data "aws_caller_identity" "current" {}

resource "aws_sns_topic" "alerts" {
  name              = "${var.name_prefix}-alerts"
  kms_master_key_id = var.kms_key_arn
}

data "aws_iam_policy_document" "alerts" {
  statement {
    sid     = "AlarmsAndBudgetsPublish"
    actions = ["sns:Publish"]
    principals {
      type        = "Service"
      identifiers = ["cloudwatch.amazonaws.com", "budgets.amazonaws.com"]
    }
    resources = [aws_sns_topic.alerts.arn]
    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [data.aws_caller_identity.current.account_id]
    }
  }
}

resource "aws_sns_topic_policy" "alerts" {
  arn    = aws_sns_topic.alerts.arn
  policy = data.aws_iam_policy_document.alerts.json
}

resource "aws_sns_topic_subscription" "email" {
  count     = var.alert_email == "" ? 0 : 1
  topic_arn = aws_sns_topic.alerts.arn
  protocol  = "email" # the recipient must click the confirmation link
  endpoint  = var.alert_email
}

# ---------------------------------------------------------------- alarms
locals {
  alarms = {
    lambda-errors = {
      namespace   = "AWS/Lambda"
      metric      = "Errors"
      statistic   = "Sum"
      threshold   = 1
      dimensions  = { FunctionName = var.function_name }
      description = "The handler raised an unhandled error"
    }
    lambda-throttles = {
      namespace   = "AWS/Lambda"
      metric      = "Throttles"
      statistic   = "Sum"
      threshold   = 1
      dimensions  = { FunctionName = var.function_name }
      description = "Reserved concurrency reached: requests are being refused"
    }
    bedrock-throttles = {
      namespace   = "AWS/Bedrock"
      metric      = "InvocationThrottles"
      statistic   = "Sum"
      threshold   = 5
      dimensions  = { ModelId = var.model_metric_id }
      description = "Bedrock is throttling this model; check quotas and maxTokens"
    }
    bedrock-latency = {
      namespace   = "AWS/Bedrock"
      metric      = "InvocationLatency"
      statistic   = "Average"
      threshold   = var.latency_alarm_ms
      dimensions  = { ModelId = var.model_metric_id }
      description = "Average model latency is above the agreed limit"
    }
  }
}

resource "aws_cloudwatch_metric_alarm" "this" {
  for_each            = local.alarms
  alarm_name          = "${var.name_prefix}-${each.key}"
  alarm_description   = each.value.description
  namespace           = each.value.namespace
  metric_name         = each.value.metric
  statistic           = each.value.statistic
  dimensions          = each.value.dimensions
  period              = 300
  evaluation_periods  = 1
  threshold           = each.value.threshold
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alerts.arn]
  ok_actions          = [aws_sns_topic.alerts.arn]
}

# ---------------------------------------------------------------- budget
resource "aws_budgets_budget" "monthly" {
  name         = "${var.name_prefix}-monthly"
  budget_type  = "COST"
  limit_amount = var.monthly_budget_usd
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  cost_filter {
    name   = "TagKeyValue"
    values = [format("user:Application$%s", var.application_tag)]
  }

  notification {
    comparison_operator       = "GREATER_THAN"
    threshold                 = 80
    threshold_type            = "PERCENTAGE"
    notification_type         = "ACTUAL"
    subscriber_sns_topic_arns = [aws_sns_topic.alerts.arn]
  }

  notification {
    comparison_operator       = "GREATER_THAN"
    threshold                 = 100
    threshold_type            = "PERCENTAGE"
    notification_type         = "FORECASTED"
    subscriber_sns_topic_arns = [aws_sns_topic.alerts.arn]
  }
}
