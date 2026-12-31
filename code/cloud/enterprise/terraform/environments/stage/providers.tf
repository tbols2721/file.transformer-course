# The pipeline's OIDC role (in the shared-services account) is the caller. The provider
# then assumes terraform-plan or terraform-apply in THIS environment's account, chosen by
# the workflow through -var="terraform_role_arn=...".
provider "aws" {
  region              = var.region
  allowed_account_ids = [var.account_id] # refuse to run against any other account

  assume_role {
    role_arn     = var.terraform_role_arn
    session_name = "terraform-${var.environment}"
  }

  default_tags {
    tags = {
      Application = var.application
      Environment = var.environment
      ManagedBy   = "terraform"
      Repository  = var.repository
      CostCenter  = var.cost_center
    }
  }
}
