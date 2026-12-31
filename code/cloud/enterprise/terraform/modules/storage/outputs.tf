output "kms_key_arn" {
  value = aws_kms_key.app.arn
}

output "table_name" {
  value = aws_dynamodb_table.conversations.name
}

output "table_arn" {
  value = aws_dynamodb_table.conversations.arn
}
