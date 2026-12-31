# NOT planned or applied by this lesson. Parsed with python-hcl2 and formatted with `terraform fmt` only.
terraform {
  required_version = ">= 1.10"

  # State lives in S3, one bucket and key per environment, given at init time:
  #   terraform init -backend-config=envs/prod.s3.tfbackend
  # Without a backend block the state would be a local file, which a CI runner throws away after each job.
  backend "s3" {}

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
}

provider "aws" {
  region = var.region

  default_tags {
    tags = {
      Project     = var.project
      Environment = var.environment
      ManagedBy   = "terraform"
    }
  }
}
