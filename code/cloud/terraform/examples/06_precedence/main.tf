# Example 06: where does var.color come from? No providers are needed.
terraform {
  required_version = ">= 1.11, < 2.0"
}

variable "color" {
  type    = string
  default = "from-default"
}

output "color" {
  value = var.color
}
