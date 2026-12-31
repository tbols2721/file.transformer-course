environment              = "prod"
model_id                 = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
model_regions            = ["us-east-1", "us-east-2", "us-west-2"]
jwt_issuer               = "https://cognito-idp.us-east-1.amazonaws.com/us-east-1_EXAMPLE"
jwt_audience             = ["example-app-client-id"]
api_reserved_concurrency = 20
log_retention_days       = 90
