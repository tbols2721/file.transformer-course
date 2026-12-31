# bootstrap/ci_identity -- applied ONCE in the shared-services account.
#
# Creates the GitHub Actions OIDC identity provider and the roles GitHub jobs assume
# with short-lived tokens. No AWS access key is ever stored in GitHub.
#
#   gha-terraform-plan           trusted for pull_request jobs of the infra repository;
#                                may only assume terraform-plan in each workload account
#   gha-terraform-drift          trusted for jobs on the main branch (the scheduled drift check);
#                                same read-only hop as the plan role
#   gha-terraform-apply-<env>    trusted only for jobs running in the GitHub environment <env>;
#                                may only assume terraform-apply in that environment's account
#
# Teaching configuration: syntax-checked with `terraform validate`; never planned or applied here.

terraform {
  required_version = ">= 1.10"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = {
      ManagedBy = "terraform"
      Stack     = "bootstrap-ci-identity"
      Owner     = "platform-team"
    }
  }
}

locals {
  issuer_host = "token.actions.githubusercontent.com"
  # The token's sub claim. Repositories created after 2026-07-15 (or renamed, transferred,
  # or opted in) use the immutable form repo:OWNER@OWNER-ID/REPO@REPO-ID:...; older ones use
  # repo:OWNER/REPO:... . Set github_owner_id and github_repo_id to use the immutable form.
  repo_subject = (
    var.github_repo_id == ""
    ? "repo:${var.github_owner}/${var.github_repo}"
    : "repo:${var.github_owner}@${var.github_owner_id}/${var.github_repo}@${var.github_repo_id}"
  )
}

resource "aws_iam_openid_connect_provider" "github" {
  url            = "https://${local.issuer_host}"
  client_id_list = ["sts.amazonaws.com"] # the token's aud claim
}

# ---------------------------------------------------------------- plan role
data "aws_iam_policy_document" "trust_plan" {
  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]
    principals {
      type        = "Federated"
      identifiers = [aws_iam_openid_connect_provider.github.arn]
    }
    condition {
      test     = "StringEquals"
      variable = "${local.issuer_host}:aud"
      values   = ["sts.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "${local.issuer_host}:sub"
      values   = ["${local.repo_subject}:pull_request"]
    }
  }
}

resource "aws_iam_role" "plan" {
  name                 = "gha-terraform-plan"
  assume_role_policy   = data.aws_iam_policy_document.trust_plan.json
  max_session_duration = 3600
}

data "aws_iam_policy_document" "plan_hop" {
  statement {
    actions   = ["sts:AssumeRole", "sts:TagSession"]
    resources = [for id in values(var.workload_account_ids) : "arn:aws:iam::${id}:role/terraform-plan"]
  }
}

resource "aws_iam_role_policy" "plan_hop" {
  name   = "assume-terraform-plan"
  role   = aws_iam_role.plan.id
  policy = data.aws_iam_policy_document.plan_hop.json
}

# ---------------------------------------------------------------- drift role
# Scheduled workflows run on the default branch, so their sub ends in :ref:refs/heads/main.
data "aws_iam_policy_document" "trust_drift" {
  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]
    principals {
      type        = "Federated"
      identifiers = [aws_iam_openid_connect_provider.github.arn]
    }
    condition {
      test     = "StringEquals"
      variable = "${local.issuer_host}:aud"
      values   = ["sts.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "${local.issuer_host}:sub"
      values   = ["${local.repo_subject}:ref:refs/heads/main"]
    }
  }
}

resource "aws_iam_role" "drift" {
  name                 = "gha-terraform-drift"
  assume_role_policy   = data.aws_iam_policy_document.trust_drift.json
  max_session_duration = 3600
}

resource "aws_iam_role_policy" "drift_hop" {
  name   = "assume-terraform-plan"
  role   = aws_iam_role.drift.id
  policy = data.aws_iam_policy_document.plan_hop.json # same read-only hop as the plan role
}

# ---------------------------------------------------------------- apply roles, one per environment
data "aws_iam_policy_document" "trust_apply" {
  for_each = var.workload_account_ids
  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]
    principals {
      type        = "Federated"
      identifiers = [aws_iam_openid_connect_provider.github.arn]
    }
    condition {
      test     = "StringEquals"
      variable = "${local.issuer_host}:aud"
      values   = ["sts.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "${local.issuer_host}:sub"
      values   = ["${local.repo_subject}:environment:${each.key}"]
    }
  }
}

resource "aws_iam_role" "apply" {
  for_each             = var.workload_account_ids
  name                 = "gha-terraform-apply-${each.key}"
  assume_role_policy   = data.aws_iam_policy_document.trust_apply[each.key].json
  max_session_duration = 3600
}

data "aws_iam_policy_document" "apply_hop" {
  for_each = var.workload_account_ids
  statement {
    actions   = ["sts:AssumeRole", "sts:TagSession"]
    resources = ["arn:aws:iam::${each.value}:role/terraform-apply"]
  }
}

resource "aws_iam_role_policy" "apply_hop" {
  for_each = var.workload_account_ids
  name     = "assume-terraform-apply-${each.key}"
  role     = aws_iam_role.apply[each.key].id
  policy   = data.aws_iam_policy_document.apply_hop[each.key].json
}
