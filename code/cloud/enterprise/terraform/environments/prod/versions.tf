terraform {
  required_version = ">= 1.10" # S3 native locking (use_lockfile) needs 1.10 or later
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
    archive = {
      source  = "hashicorp/archive"
      version = "~> 2.4"
    }
  }

  # Partial configuration: the values live in <env>.s3.tfbackend and are passed with
  #   terraform init -backend-config=<env>.s3.tfbackend
  # because a backend block cannot read variables.
  backend "s3" {}
}
