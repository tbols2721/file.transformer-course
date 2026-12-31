# Chapter 58 JSONL schema, version 1.0

Each UTF-8 line is one JSON object, never a partial object. The task registry is JSON
(or YAML through safe_load) mapping task names to file, scorer, count, version and
SHA-256 of the exact JSONL bytes. Paths are relative to the registry.

| Field | Type | Contract |
|---|---|---|
| id | string | Unique within a task; stable across model runs |
| task | string | Registry task name |
| version | string | Dataset/prompt/scoring contract version |
| split | string | `test` here; do not use these rows for training |
| prompt | nonempty string | Exact user message; adapter renders chat template |
| references | list of strings | Accepted answers; empty only for constraint tasks |
| metadata | object | Provenance, operation/kind, source and sampling group |
| metadata.group | string | Independent resampling unit when items share a source/template |
| metadata.constraints | object | Strictly named checks; unknown keys are errors |
| metadata.source | string | Repository-relative explainer path, paper QA only |
| metadata.source_sha256 | string | Digest of explainer at authoring time |
| metadata.evidence | string | Supplied source excerpt; not a hidden reference |
| metadata.author | string | Attribution and human-review status |

Arithmetic additionally has expression, operation, four choices, and zero-based gold
index. These fields allow alternate response formats without inventing a second
problem set. The main prompt permits a short scratchpad and requires a FINAL line.

Human review is pending. These are authored teaching evals, not public benchmark
reproductions or certified item banks. A changed reference is a dataset revision,
not an invisible scoring repair. Commit item and scorer versions together.

Per-item response records contain id, item digest, response text, token count,
finish reason, error, score, metadata and optional constraint checks. Cache records
store the full response, keyed by model/deployment identity, complete item,
generation parameters and adapter version. Greedy cache keys additionally include
the ordered batch context; partially cached greedy batches are retried whole. Scorers rerun when cached responses
are reused. Reports preserve failures in the denominator.
