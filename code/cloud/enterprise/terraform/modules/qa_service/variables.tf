variable "name_prefix" {
  type = string
}

variable "source_dir" {
  description = "Folder holding qa_handler.py and bedrock_app.py"
  type        = string
}

variable "kms_key_arn" {
  type = string
}

variable "table_name" {
  type = string
}

variable "table_arn" {
  type = string
}

variable "inference_profile_id" {
  description = "Inference profile ID copied from `aws bedrock list-inference-profiles` (never guessed)"
  type        = string
}

variable "foundation_model_id" {
  description = "The model ID inside that profile (the profile's models[].modelArn ends with it)"
  type        = string
}

variable "inference_profile_regions" {
  description = "Every Region the profile may route to (from the profile's models list)"
  type        = list(string)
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

variable "python_runtime" {
  description = "A Lambda Python runtime identifier from the Lambda runtimes page"
  type        = string
  default     = "python3.13"
}

variable "memory_mb" {
  type    = number
  default = 256
}

variable "timeout_seconds" {
  description = "Lambda timeout. Keep it below the HTTP API's 30-second maximum integration timeout, so the function can answer (even with an error) before API Gateway gives up."
  type        = number
  default     = 25
  validation {
    condition     = var.timeout_seconds >= 3 && var.timeout_seconds < 30
    error_message = "timeout_seconds must be from 3 to 29: the HTTP API integration timeout is at most 30 seconds."
  }
}

variable "reserved_concurrency" {
  description = "Maximum simultaneous executions; a hard cost ceiling"
  type        = number
  default     = 5
}

variable "max_tokens" {
  type    = number
  default = 512
}

variable "history_ttl_days" {
  type    = number
  default = 7
}

variable "log_retention_days" {
  type    = number
  default = 30
}

variable "throttle_rate_per_second" {
  type    = number
  default = 5
}

variable "throttle_burst" {
  type    = number
  default = 10
}

variable "jwt_issuer" {
  description = "Issuer URL of your identity provider; empty = require IAM (SigV4) signatures"
  type        = string
  default     = ""
}

variable "jwt_audience" {
  type    = list(string)
  default = []
}
