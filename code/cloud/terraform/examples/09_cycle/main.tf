# Example 09: a dependency cycle. Each value refers to the other, so
# there is no order in which Terraform can create them.
terraform {
  required_version = ">= 1.11, < 2.0"
}

resource "terraform_data" "chicken" {
  input = terraform_data.egg.output
}

resource "terraform_data" "egg" {
  input = terraform_data.chicken.output
}
