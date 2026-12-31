variable "workloads_ou_id" {
  description = "ID of the Workloads organizational unit, e.g. ou-abcd-11111111"
  type        = string
}

variable "allowed_regions" {
  description = "Regions workloads may use. A cross-Region inference profile routes to several Regions: list every destination Region it uses."
  type        = list(string)
}
