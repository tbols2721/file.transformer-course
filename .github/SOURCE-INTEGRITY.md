# Offline integrity gate
The workflow checks tracked UTF-8 first-party text selected by explicit paths:
- `.github/`
- `code/*.py`
- `interactive/`
- `README.md`
- `PIPELINE.md`
- `PUBLIC_EDITION.md`
- `paper/PDF-REVIEW.json`
- `paper/PDF-MANIFEST.tsv`
- `paper/README.md`
- `courses/README.md`
It parses Python AST, JSON/notebook structure, TOML and shell syntax; recognizes
a limited set of high-confidence credential formats with values withheld.
It validates declared PDF manifest paths, HTTPS source URL shape, SHA-256 syntax, duplicate references, and review-to-manifest hash, size and source consistency. It does not read or hash PDF bytes or fetch URLs.
It does not execute or import examples, run GPU/model training, access cloud
services, download dependencies, validate YAML semantics, or scan complete
commit history. It does not inspect binary PDFs or third-party shelves and is
not a complete secret scanner or vulnerability assessment. For binary updates,
review source attribution and recorded hashes separately before publication.
Historical material, permissions and licensing are unchanged.
