variable "project" {
  description = "Short name that starts every resource name."
  type        = string
  default     = "notesqa"
}

variable "environment" {
  description = "Which copy of the service this is."
  type        = string

  validation {
    condition     = contains(["dev", "prod"], var.environment)
    error_message = "environment must be dev or prod."
  }
}

variable "region" {
  description = "AWS Region for every resource."
  type        = string
  default     = "us-east-1"
}

variable "model_id" {
  description = "Inference profile ID for the primary model. List real IDs; never guess one."
  type        = string
}

variable "model_regions" {
  description = "Regions the inference profile can route to. Each needs a foundation-model ARN in the role."
  type        = list(string)
}

variable "jwt_issuer" {
  description = "Issuer URL of the identity provider whose tokens the API accepts."
  type        = string
}

variable "jwt_audience" {
  description = "Client IDs the tokens must be made for."
  type        = list(string)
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
  description = "Upper bound on simultaneous API invocations: a cost and blast-radius limit."
  type        = number
  default     = 20
}

variable "log_retention_days" {
  description = "Days to keep function logs."
  type        = number
  default     = 30
}

variable "alarm_topic_arn" {
  description = "SNS topic that receives alarm notifications. Empty means no notification."
  type        = string
  default     = ""
}
