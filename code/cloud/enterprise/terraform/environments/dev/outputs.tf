output "api_endpoint" {
  value = module.service.api_endpoint
}

output "function_name" {
  value = module.service.function_name
}

output "table_name" {
  value = module.storage.table_name
}

output "alerts_topic_arn" {
  value = module.operations.alerts_topic_arn
}
