# environments/stage: one root configuration per environment, each with its own
# state file (backend key) and its own variable values.
terraform {
  required_version = ">= 1.11, < 2.0"

  backend "s3" {
    bucket       = "example-org-terraform-state"
    key          = "app/stage/terraform.tfstate"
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

variable "name_prefix" {
  type = string
}

variable "noncurrent_days" {
  type = number
}

provider "aws" {
  region = "us-east-1"

  default_tags {
    tags = {
      Environment = "stage"
      ManagedBy   = "terraform"
    }
  }
}

module "data" {
  source = "../../modules/secure_bucket"

  bucket_name     = "${var.name_prefix}-stage-data"
  noncurrent_days = var.noncurrent_days
}
