# One root module per environment. dev, stage and prod contain the SAME main.tf; only
# terraform.tfvars and the .tfbackend file differ. Promotion = the same code, new inputs.

locals {
  name_prefix = "${var.application}-${var.environment}"
}

module "storage" {
  source                 = "../../modules/storage"
  name_prefix            = local.name_prefix
  point_in_time_recovery = var.environment == "prod"
  deletion_protection    = var.environment == "prod"
}

module "service" {
  source                    = "../../modules/qa_service"
  name_prefix               = local.name_prefix
  source_dir                = "${path.root}/../../../app"
  kms_key_arn               = module.storage.kms_key_arn
  table_name                = module.storage.table_name
  table_arn                 = module.storage.table_arn
  inference_profile_id      = var.inference_profile_id
  foundation_model_id       = var.foundation_model_id
  inference_profile_regions = var.inference_profile_regions
  guardrail_id              = var.guardrail_id
  guardrail_version         = var.guardrail_version
  guardrail_arn             = var.guardrail_arn
  reserved_concurrency      = var.reserved_concurrency
  throttle_rate_per_second  = var.throttle_rate_per_second
  throttle_burst            = var.throttle_burst
  jwt_issuer                = var.jwt_issuer
  jwt_audience              = var.jwt_audience
}

module "operations" {
  source             = "../../modules/operations"
  name_prefix        = local.name_prefix
  kms_key_arn        = module.storage.kms_key_arn
  function_name      = module.service.function_name
  model_metric_id    = var.inference_profile_id
  alert_email        = var.alert_email
  monthly_budget_usd = var.monthly_budget_usd
  application_tag    = var.application
}
