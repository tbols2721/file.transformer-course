# Stage 1: a managed random_password. Its result is stored in state.
terraform {
  required_version = ">= 1.11, < 2.0"

  required_providers {
    random = {
      source  = "hashicorp/random"
      version = "~> 3.9"
    }
  }
}

resource "random_password" "db" {
  length  = 20
  special = false
}

# sensitive hides the value in CLI output. It does not keep it out of state.
output "db_password" {
  value     = random_password.db.result
  sensitive = true
}
