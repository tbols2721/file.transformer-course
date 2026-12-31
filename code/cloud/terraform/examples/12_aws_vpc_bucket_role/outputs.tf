output "vpc_id" {
  value = aws_vpc.main.id
}

output "private_subnet_ids" {
  value = [for s in aws_subnet.private : s.id]
}

output "data_bucket" {
  value = module.data_bucket.id
}

output "app_role_arn" {
  value = aws_iam_role.app.arn
}

output "ci_role_arn" {
  value = aws_iam_role.ci_plan.arn
}
