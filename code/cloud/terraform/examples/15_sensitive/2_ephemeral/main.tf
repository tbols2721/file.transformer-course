# Stage 2: an ephemeral random_password. Plan and state never hold it.
terraform {
  required_version = ">= 1.11, < 2.0"

  required_providers {
    random = {
      source  = "hashicorp/random"
      version = "~> 3.9"
    }
  }
}

ephemeral "random_password" "db" {
  length  = 20
  special = false
}

# A provisioner may use an ephemeral value. Here it only proves the value
# exists during apply by writing its length to a local file.
resource "terraform_data" "consumer" {
  input = "rotate-1"

  provisioner "local-exec" {
    command = "printf '%s' \"$TOKEN\" | wc -c > out/token_length.txt"
    environment = {
      TOKEN = ephemeral.random_password.db.result
    }
  }
}
