variable "name_prefix" {
  type = string
}

variable "kms_key_arn" {
  type = string
}

variable "function_name" {
  type = string
}

variable "model_metric_id" {
  description = "The ModelId dimension value Bedrock publishes for your calls (check the AWS/Bedrock metrics in CloudWatch after the first call)"
  type        = string
}

variable "latency_alarm_ms" {
  type    = number
  default = 10000
}

variable "alert_email" {
  type    = string
  default = ""
}

variable "monthly_budget_usd" {
  description = "Monthly cost limit for this application, as a string, e.g. \"25\""
  type        = string
}

variable "application_tag" {
  description = "Value of the Application cost allocation tag (activate the tag in the payer account first)"
  type        = string
}
