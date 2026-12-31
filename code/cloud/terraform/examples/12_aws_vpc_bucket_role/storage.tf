module "data_bucket" {
  source = "../../modules/secure_bucket"

  bucket_name = "${var.name_prefix}-${var.environment}-data"
}
