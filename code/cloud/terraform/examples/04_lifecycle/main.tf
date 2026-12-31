# Example 04: the lifecycle meta-argument on resources that touch nothing
# outside this directory.
terraform {
  required_version = ">= 1.11, < 2.0"

  required_providers {
    random = {
      source  = "hashicorp/random"
      version = "~> 3.9"
    }
  }
}

variable "generation" {
  type    = string
  default = "1"
}

variable "precious_generation" {
  type    = string
  default = "1"
}

variable "note" {
  type    = string
  default = "first"
}

# create_before_destroy: make the replacement first, then remove the old one.
resource "random_id" "blue_green" {
  byte_length = 4
  keepers = {
    generation = var.generation
  }

  lifecycle {
    create_before_destroy = true
  }
}

# prevent_destroy: any plan that would destroy this instance is an error.
resource "random_id" "precious" {
  byte_length = 4
  keepers = {
    generation = var.precious_generation
  }

  lifecycle {
    prevent_destroy = true
  }
}

# ignore_changes: changes to input made outside review do not create a diff.
resource "terraform_data" "tolerant" {
  input = var.note

  lifecycle {
    ignore_changes = [input]
  }
}
