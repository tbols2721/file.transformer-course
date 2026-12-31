# Stage 1: a file under its first, poorly chosen name.
terraform {
  required_version = ">= 1.11, < 2.0"

  required_providers {
    local = {
      source  = "hashicorp/local"
      version = "~> 2.9"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.9"
    }
  }
}

resource "local_file" "tmp" {
  filename        = "${path.module}/out/report.txt"
  content         = "quarterly report\n"
  file_permission = "0644"
}
