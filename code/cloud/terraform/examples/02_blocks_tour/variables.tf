# Input variables: the parameters of this configuration.
variable "environment" {
  description = "Short environment name used in file names."
  type        = string
  default     = "dev"

  validation {
    condition     = contains(["dev", "stage", "prod"], var.environment)
    error_message = "The environment must be dev, stage or prod."
  }
}

variable "owners" {
  description = "People who own this configuration."
  type        = list(string)
  default     = ["ada", "grace"]
}
