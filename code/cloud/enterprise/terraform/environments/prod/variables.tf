variable "region" {
  type    = string
  default = "us-east-1"
}

variable "environment" {
  type = string
}

variable "account_id" {
  description = "The 12-digit account this environment lives in"
  type        = string
}

variable "terraform_role_arn" {
  description = "terraform-plan or terraform-apply in this account (set by the workflow)"
  type        = string
}

variable "application" {
  type    = string
  default = "qa"
}

variable "repository" {
  type = string
}

variable "cost_center" {
  type = string
}

variable "inference_profile_id" {
  description = "Copied from `aws bedrock list-inference-profiles`; see the lesson, Part 5"
  type        = string
}

variable "foundation_model_id" {
  type = string
}

variable "inference_profile_regions" {
  type = list(string)
}

variable "guardrail_id" {
  type    = string
  default = ""
}

variable "guardrail_version" {
  type    = string
  default = ""
}

variable "guardrail_arn" {
  type    = string
  default = ""
}

variable "reserved_concurrency" {
  type = number
}

variable "throttle_rate_per_second" {
  type = number
}

variable "throttle_burst" {
  type = number
}

variable "jwt_issuer" {
  type    = string
  default = ""
}

variable "jwt_audience" {
  type    = list(string)
  default = []
}

variable "alert_email" {
  type    = string
  default = ""
}

variable "monthly_budget_usd" {
  type = string
}
