variable "bucket_name" {
  description = "Globally unique S3 bucket name."
  type        = string

  validation {
    condition     = can(regex("^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$", var.bucket_name))
    error_message = "Use 3-63 lowercase letters, digits, dots or hyphens, starting and ending with a letter or digit."
  }
}

variable "force_destroy" {
  description = "Allow terraform destroy to delete a bucket that still holds objects. Keep false outside throwaway tests."
  type        = bool
  default     = false
}

variable "kms_key_arn" {
  description = "Customer managed KMS key for SSE-KMS. Null means SSE-S3 (AES256)."
  type        = string
  default     = null
}

variable "noncurrent_days" {
  description = "Days to keep old object versions before S3 expires them."
  type        = number
  default     = 90
}

variable "tags" {
  description = "Extra tags for the bucket."
  type        = map(string)
  default     = {}
}
