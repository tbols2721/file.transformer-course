# Example 13: remote state in S3 with S3-native locking (use_lockfile).
# Validate with "terraform init -backend=false"; a real init needs the
# bucket to exist and credentials that can read and write the key.
terraform {
  required_version = ">= 1.11, < 2.0"

  backend "s3" {
    bucket       = "example-org-terraform-state"
    key          = "network/dev/terraform.tfstate"
    region       = "us-east-1"
    encrypt      = true
    use_lockfile = true
  }

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

provider "aws" {
  region = "us-east-1"
}

output "backend_note" {
  value = "state lives in s3://example-org-terraform-state/network/dev/terraform.tfstate"
}
