# A tiny child module: it writes one greeting file.
terraform {
  required_version = ">= 1.11"

  required_providers {
    local = {
      source  = "hashicorp/local"
      version = ">= 2.5"
    }
  }
}

variable "name" {
  description = "Who to greet."
  type        = string
}

variable "directory" {
  description = "Directory to write the greeting file into."
  type        = string
}

resource "local_file" "this" {
  filename        = "${var.directory}/greeting-${var.name}.txt"
  content         = "Hello, ${var.name}.\n"
  file_permission = "0644"
}

output "path" {
  description = "Path of the greeting file."
  value       = local_file.this.filename
}
