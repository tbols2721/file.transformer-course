# Placeholder account IDs (123456789007 etc.) -- replace with your own.
environment               = "dev"
account_id                = "123456789007"
repository                = "acme/platform-infra"
cost_center               = "cc-1234"
inference_profile_id      = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
foundation_model_id       = "anthropic.claude-haiku-4-5-20251001-v1:0"
inference_profile_regions = ["us-east-1", "us-east-2", "us-west-2"]
reserved_concurrency      = 2
throttle_rate_per_second  = 2
throttle_burst            = 5
monthly_budget_usd        = "20"
