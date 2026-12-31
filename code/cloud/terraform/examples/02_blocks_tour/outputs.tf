# Output values: what this configuration reports back.
output "readme_bytes" {
  description = "Length of the README content read back by the data source."
  value       = length(data.local_file.readme_back.content)
}

output "greeting_file" {
  description = "The file the greeting module wrote."
  value       = module.greeting.path
}
