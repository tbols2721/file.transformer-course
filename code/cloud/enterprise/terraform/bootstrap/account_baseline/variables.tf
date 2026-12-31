variable "region" {
  description = "Region for the state bucket and the application"
  type        = string
  default     = "us-east-1"
}

variable "environment" {
  description = "shared (the shared-services account), dev, stage or prod"
  type        = string
  validation {
    condition     = contains(["shared", "dev", "stage", "prod"], var.environment)
    error_message = "environment must be shared, dev, stage or prod."
  }
}

variable "org_prefix" {
  description = "Short lowercase company prefix used in globally unique names (S3 bucket)"
  type        = string
}

variable "ci_read_role_arns" {
  description = "ARNs of the GitHub Actions plan and drift roles in the shared-services account"
  type        = list(string)
}

variable "ci_apply_role_arn" {
  description = "ARN of the GitHub Actions apply role for THIS environment"
  type        = string
}
