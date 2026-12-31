# Example 03: the same three files made with count and with for_each.
# Remove "alpha" from var.names and compare the two plans.
terraform {
  required_version = ">= 1.11, < 2.0"

  required_providers {
    local = {
      source  = "hashicorp/local"
      version = "~> 2.9"
    }
  }
}

variable "names" {
  type    = list(string)
  default = ["alpha", "beta", "gamma"]
}

# count: instances are numbered 0, 1, 2. The number is the identity.
resource "local_file" "by_count" {
  count           = length(var.names)
  filename        = "${path.module}/out/count-${count.index}.txt"
  content         = "${var.names[count.index]}\n"
  file_permission = "0644"
}

# for_each: instances are keyed "alpha", "beta", "gamma". The key is the identity.
resource "local_file" "by_key" {
  for_each        = toset(var.names)
  filename        = "${path.module}/out/key-${each.key}.txt"
  content         = "${each.key}\n"
  file_permission = "0644"
}
