# modules/org_guardrails -- service control policies (SCPs) for the Workloads OU.
# Applied from the management account (or an account delegated to manage policies).
#
# Remember what an SCP is: a ceiling, never a grant. Each statement below is a Deny,
# because AWS keeps FullAWSAccess attached by default and we only carve things out.
# SCPs do not affect the management account or service-linked roles.

terraform {
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

data "aws_iam_policy_document" "workloads" {
  statement {
    sid       = "DenyLeavingTheOrganization"
    effect    = "Deny"
    actions   = ["organizations:LeaveOrganization"]
    resources = ["*"]
  }
  statement {
    sid       = "ProtectTheOrganizationTrail"
    effect    = "Deny"
    actions   = ["cloudtrail:StopLogging", "cloudtrail:DeleteTrail", "cloudtrail:UpdateTrail"]
    resources = ["*"]
  }
  statement {
    sid    = "DenyOutsideApprovedRegions"
    effect = "Deny"
    # Global services are exempt because their API calls are not tied to your Regions.
    not_actions = [
      "iam:*", "organizations:*", "sts:*", "support:*", "budgets:*", "ce:*",
      "cloudfront:*", "route53:*", "health:*", "account:*",
    ]
    resources = ["*"]
    condition {
      test     = "StringNotEquals"
      variable = "aws:RequestedRegion"
      values   = var.allowed_regions
    }
  }
}

resource "aws_organizations_policy" "workloads" {
  name        = "workloads-guardrails"
  description = "Deny leaving the org, tampering with CloudTrail, and Regions outside the approved list"
  type        = "SERVICE_CONTROL_POLICY"
  content     = data.aws_iam_policy_document.workloads.minified_json
}

resource "aws_organizations_policy_attachment" "workloads" {
  policy_id = aws_organizations_policy.workloads.id
  target_id = var.workloads_ou_id
}
