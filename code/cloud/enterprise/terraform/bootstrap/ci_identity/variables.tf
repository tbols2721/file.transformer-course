variable "region" {
  type    = string
  default = "us-east-1"
}

variable "github_owner" {
  description = "GitHub organization or user that owns the infrastructure repository"
  type        = string
}

variable "github_repo" {
  description = "Infrastructure repository name, without the owner"
  type        = string
}

variable "github_owner_id" {
  description = "Numeric owner ID, for the immutable sub format (leave empty for the older format)"
  type        = string
  default     = ""
}

variable "github_repo_id" {
  description = "Numeric repository ID, for the immutable sub format (leave empty for the older format)"
  type        = string
  default     = ""
}

variable "workload_account_ids" {
  description = "Map of environment name to AWS account ID, e.g. { dev = \"123456789007\" }"
  type        = map(string)
  validation {
    condition     = alltrue([for id in values(var.workload_account_ids) : can(regex("^[0-9]{12}$", id))])
    error_message = "Every account ID must be 12 digits."
  }
}
