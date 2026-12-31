variable "region" {
  type    = string
  default = "us-east-1"
}

variable "environment" {
  type    = string
  default = "dev"
}

variable "name_prefix" {
  description = "Prefix that makes bucket names globally unique."
  type        = string
}

variable "vpc_cidr" {
  type    = string
  default = "10.20.0.0/16"
}

variable "github_repository" {
  description = "owner/name of the GitHub repository allowed to assume the CI role."
  type        = string
}
