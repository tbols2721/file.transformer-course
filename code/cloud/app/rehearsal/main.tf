# A rehearsal of the real configuration's wiring. It uses only terraform_data, which is built
# into Terraform: no provider is downloaded and nothing outside this folder is touched.
terraform {
  required_version = ">= 1.10"
}

variable "environment" {
  description = "Which copy of the service this is."
  type        = string

  validation {
    condition     = contains(["dev", "prod"], var.environment)
    error_message = "environment must be dev or prod."
  }
}

variable "lambda_timeout_seconds" {
  description = "Function timeout. Must stay below the HTTP API's 30-second integration limit."
  type        = number
  default     = 29

  validation {
    condition     = var.lambda_timeout_seconds < 30
    error_message = "The API function must finish before API Gateway gives up at 30 seconds."
  }
}

variable "api_reserved_concurrency" {
  description = "Upper bound on simultaneous API invocations."
  type        = number
  default     = 20
}

locals {
  name = "notesqa-${var.environment}"
}

resource "terraform_data" "table" {
  input = {
    name                = local.name
    billing_mode        = "PAY_PER_REQUEST"
    deletion_protection = var.environment == "prod"
  }
}

resource "terraform_data" "queue" {
  input = {
    name                       = "${local.name}-jobs"
    visibility_timeout_seconds = 6 * var.lambda_timeout_seconds
    max_receive_count          = 5
  }
}

resource "terraform_data" "api_function" {
  input = {
    name                 = "${local.name}-api"
    timeout              = var.lambda_timeout_seconds
    reserved_concurrency = var.api_reserved_concurrency
    table_name           = terraform_data.table.output.name
    queue_name           = terraform_data.queue.output.name
  }
}

output "function_settings" {
  description = "What the function would be given."
  value       = terraform_data.api_function.output
}

output "queue_visibility_timeout" {
  description = "Six times the function timeout."
  value       = terraform_data.queue.output.visibility_timeout_seconds
}
