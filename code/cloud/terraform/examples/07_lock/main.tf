# Example 07: a slow apply that holds the state lock for a few seconds.
# terraform_data is built into Terraform; local-exec runs "sleep" here only.
terraform {
  required_version = ">= 1.11, < 2.0"
}

variable "run" {
  type    = string
  default = "1"
}

resource "terraform_data" "slow" {
  input = var.run

  provisioner "local-exec" {
    command = "sleep 6"
  }
}
