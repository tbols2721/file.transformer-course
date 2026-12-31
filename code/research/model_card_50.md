---
library_name: pytorch
tags:
- educational
---
# Lab GPT evidence harness (draft; no weights released)
## Model details
Chapter 19 causal decoder with RMSNorm, RoPE, GQA and SwiGLU.
## Intended use
Learning implementation and testing research-code changes.
## Out-of-scope use
Claims about language quality, deployment or scaling from the synthetic smoke test.
## Training and data
Chapter 50 uses generated cyclic token IDs; config and seeds are in smoke.json.
## Evaluation
Ten-update memorization check, causal-prefix invariant and cache comparison.
## Limitations
No held-out language benchmark, safety evaluation or distributed validation.
## Provenance and licensing
Copied source hashes in upstream.json; license decision pending. No DOI claimed.
