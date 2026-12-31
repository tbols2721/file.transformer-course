output "state_bucket" {
  description = "Put this in environments/<env>/<env>.s3.tfbackend as bucket"
  value       = aws_s3_bucket.state.bucket
}

output "state_kms_key_arn" {
  description = "Put this in the .tfbackend file as kms_key_id"
  value       = aws_kms_key.state.arn
}

output "plan_role_arn" {
  value = aws_iam_role.plan.arn
}

output "apply_role_arn" {
  value = aws_iam_role.apply.arn
}
