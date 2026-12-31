# Example 08: a small module with its own tests in tests/.
terraform {
  required_version = ">= 1.11, < 2.0"

  required_providers {
    local = {
      source  = "hashicorp/local"
      version = "~> 2.9"
    }
  }
}

variable "environment" {
  type = string

  validation {
    condition     = contains(["dev", "stage", "prod"], var.environment)
    error_message = "The environment must be dev, stage or prod."
  }
}

locals {
  filename = "${path.module}/out/${var.environment}.txt"
}

resource "local_file" "marker" {
  filename        = local.filename
  content         = "environment=${var.environment}\n"
  file_permission = "0644"
}

output "filename" {
  value = local_file.marker.filename
}
