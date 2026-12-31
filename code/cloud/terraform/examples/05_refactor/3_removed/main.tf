# Stage 3: stop managing the file, but keep the file on disk.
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

removed {
  from = local_file.report

  lifecycle {
    destroy = false
  }
}
