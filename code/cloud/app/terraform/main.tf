data "aws_caller_identity" "current" {}

locals {
  name          = "${var.project}-${var.environment}"
  account_id    = data.aws_caller_identity.current.account_id
  profile_arn   = "arn:aws:bedrock:${var.region}:${local.account_id}:inference-profile/${var.model_id}"
  base_model    = join(".", slice(split(".", var.model_id), 1, length(split(".", var.model_id))))
  model_arns    = [for r in var.model_regions : "arn:aws:bedrock:${r}::foundation-model/${local.base_model}"]
  alarm_actions = var.alarm_topic_arn == "" ? [] : [var.alarm_topic_arn]
}

# Preserve the package prefix in each ZIP member; keep the output outside notesqa/.
data "archive_file" "package" {
  type        = "zip"
  output_path = "${path.module}/build/notesqa.zip"

  dynamic "source" {
    for_each = fileset("${path.module}/../notesqa", "*.py")
    content {
      content  = file("${path.module}/../notesqa/${source.value}")
      filename = "notesqa/${source.value}"
    }
  }
}
