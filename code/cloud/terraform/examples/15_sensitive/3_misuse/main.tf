# Stage 3: a mistake. An ordinary argument cannot hold an ephemeral value.
terraform {
  required_version = ">= 1.11, < 2.0"

  required_providers {
    random = {
      source  = "hashicorp/random"
      version = "~> 3.9"
    }
  }
}

ephemeral "random_password" "db" {
  length  = 20
  special = false
}

resource "terraform_data" "leak" {
  input = ephemeral.random_password.db.result
}
