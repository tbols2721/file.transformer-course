# Stage 4: adopt an object that already exists with an import block.
terraform {
  required_version = ">= 1.11, < 2.0"

  required_providers {
    local = {
      source  = "hashicorp/local"
      version = "~> 2.9"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.9"
    }
  }
}

# random_string supports import: the import ID is the string itself.
import {
  to = random_string.adopted
  id = "made-by-hand"
}

resource "random_string" "adopted" {
  length  = 12
  special = true
}
