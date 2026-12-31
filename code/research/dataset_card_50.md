---
task_categories:
- text-generation
tags:
- synthetic
---
# Cyclic-token smoke-test data (draft documentation)
## Construction
Input tokens are arange(length) modulo vocabulary size, repeated across batch;
targets are input plus one modulo vocabulary size. Config fixes both sizes.
## Provenance and rights
Generated token IDs, no scraped text or personal data; source-code rights are separate.
## Splits
No held-out split: this is intentionally a memorization diagnostic.
## Intended use and limitations
Test optimizer plumbing. Repeated examples cannot establish language generalization.
## Maintenance
Record generator source hash and config with every result. No Hub upload was performed.
