# Example 01: the first real run. It uses only the local and random
# providers, so it costs nothing and needs no cloud account.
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

# A random two-word name such as "lucky-gopher".
resource "random_pet" "name" {
  length = 2
}

# A file whose content refers to the pet name. The reference
# random_pet.name.id is an implicit dependency: the pet comes first.
resource "local_file" "greeting" {
  filename        = "${path.module}/out/greeting.txt"
  content         = "Hello, ${random_pet.name.id}!\n"
  file_permission = "0644"
}

output "greeting_path" {
  value = local_file.greeting.filename
}

output "pet" {
  value = random_pet.name.id
}
