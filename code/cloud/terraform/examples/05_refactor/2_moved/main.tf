# Stage 2: rename the resource without destroying the file.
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

resource "local_file" "report" {
  filename        = "${path.module}/out/report.txt"
  content         = "quarterly report\n"
  file_permission = "0644"
}

# The moved block tells Terraform the object at the old address is now
# the object at the new address. Without it, the plan destroys and recreates.
moved {
  from = local_file.tmp
  to   = local_file.report
}
