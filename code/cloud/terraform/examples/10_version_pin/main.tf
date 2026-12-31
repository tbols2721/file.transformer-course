# Example 10: a configuration pinned to an older Terraform series.
terraform {
  required_version = "~> 1.16.0"
}

output "hello" {
  value = "this needs Terraform 1.16.x"
}
