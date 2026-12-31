variable "name_prefix" {
  description = "Prefix for every name, e.g. qa-dev"
  type        = string
}

variable "key_deletion_window_days" {
  description = "Days between scheduling and actual KMS key deletion (7-30)"
  type        = number
  default     = 30
}

variable "point_in_time_recovery" {
  description = "Continuous backups of the table (costs extra; on in prod)"
  type        = bool
  default     = false
}

variable "deletion_protection" {
  description = "Refuse table deletion until this is set false (on in prod)"
  type        = bool
  default     = false
}
