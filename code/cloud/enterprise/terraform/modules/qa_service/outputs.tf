output "api_endpoint" {
  value = aws_apigatewayv2_api.http.api_endpoint
}

output "api_id" {
  value = aws_apigatewayv2_api.http.id
}

output "function_name" {
  value = aws_lambda_function.ask.function_name
}

output "lambda_log_group" {
  value = aws_cloudwatch_log_group.lambda.name
}
