# Local values: names for expressions used more than once.
locals {
  prefix      = "tour-${var.environment}"
  owner_count = length(var.owners)
}

# A resource: something Terraform creates, updates and destroys.
resource "local_file" "readme" {
  filename        = "${path.module}/out/${local.prefix}-README.txt"
  content         = "Owners (${local.owner_count}): ${join(", ", var.owners)}\n"
  file_permission = "0644"
}

# A data source: something Terraform only reads. It reads the file the
# resource wrote, so it depends on local_file.readme.
data "local_file" "readme_back" {
  filename = local_file.readme.filename
}

# A module call: reuse the configuration in ../../modules/greeting.
module "greeting" {
  source = "../../modules/greeting"

  name      = var.owners[0]
  directory = "${path.module}/out"
}
