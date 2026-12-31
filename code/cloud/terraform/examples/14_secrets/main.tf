# Example 14: keep a generated secret out of plan and state files.
# Validate only. Do not apply: it creates billable AWS resources.
terraform {
  required_version = ">= 1.11, < 2.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.9"
    }
  }
}

provider "aws" {
  region = "us-east-1"
}

# An ephemeral resource: Terraform never writes its result to plan or state.
ephemeral "random_password" "api_token" {
  length  = 32
  special = false
}

resource "aws_secretsmanager_secret" "api_token" {
  name = "example/api-token"
}

# A write-only argument (secret_string_wo) accepts the ephemeral value.
# Terraform sends it to AWS and does not store it. Bump the version
# number to send a new value.
resource "aws_secretsmanager_secret_version" "api_token" {
  secret_id                = aws_secretsmanager_secret.api_token.id
  secret_string_wo         = ephemeral.random_password.api_token.result
  secret_string_wo_version = 1
}
