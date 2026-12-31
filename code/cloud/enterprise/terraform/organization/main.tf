# organization -- the organization's own stack, applied from the management account by the
# platform team only (CODEOWNERS makes them the required reviewers of this folder).
# Teaching configuration: syntax-checked with `terraform validate`; never planned or applied here.

terraform {
  required_version = ">= 1.10"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
  backend "s3" {}
}

provider "aws" {
  region = "us-east-1"
  default_tags {
    tags = {
      ManagedBy = "terraform"
      Stack     = "organization"
      Owner     = "platform-team"
    }
  }
}

variable "workloads_ou_id" {
  type = string
}

module "guardrails" {
  source          = "../modules/org_guardrails"
  workloads_ou_id = var.workloads_ou_id
  # us-east-1 is the home Region; us-east-2 and us-west-2 are destinations of the
  # us. inference profile used by the application.
  allowed_regions = ["us-east-1", "us-east-2", "us-west-2"]
}
