# Example 11: a root configuration that calls the secure_bucket module twice.
# Validate only: planning or applying it needs a real AWS account.
terraform {
  required_version = ">= 1.11, < 2.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

variable "region" {
  type    = string
  default = "us-east-1"
}

variable "name_prefix" {
  description = "Prefix that makes bucket names globally unique, e.g. your account alias."
  type        = string
}

# No credentials here. The provider finds them in the environment,
# a named profile, or an assumed role at run time.
provider "aws" {
  region = var.region

  default_tags {
    tags = {
      ManagedBy = "terraform"
      Project   = "terraform-from-zero"
    }
  }
}

module "logs" {
  source = "../../modules/secure_bucket"

  bucket_name     = "${var.name_prefix}-logs"
  noncurrent_days = 30
}

module "artifacts" {
  source = "../../modules/secure_bucket"

  bucket_name = "${var.name_prefix}-artifacts"
  tags        = { DataClass = "internal" }
}

output "bucket_arns" {
  value = {
    logs      = module.logs.arn
    artifacts = module.artifacts.arn
  }
}
