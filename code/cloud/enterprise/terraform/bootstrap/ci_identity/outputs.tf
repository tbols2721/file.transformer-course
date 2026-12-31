output "oidc_provider_arn" {
  value = aws_iam_openid_connect_provider.github.arn
}

output "plan_role_arn" {
  description = "Store as the GitHub repository variable AWS_PLAN_ROLE_ARN (not a secret)"
  value       = aws_iam_role.plan.arn
}

output "drift_role_arn" {
  description = "Store as the repository variable AWS_DRIFT_ROLE_ARN"
  value       = aws_iam_role.drift.arn
}

output "apply_role_arns" {
  description = "Store each as the environment variable AWS_APPLY_ROLE_ARN of the matching GitHub environment"
  value       = { for env, role in aws_iam_role.apply : env => role.arn }
}
