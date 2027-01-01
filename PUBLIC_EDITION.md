# Public edition

This fresh-history edition keeps original authored course lessons, reference code, clean notebook sources, synthetic figures and interactive exercises. The private source repository and all its commits remain separate.

## Deliberate omissions

- Private learner work, run evidence, agent prompts, session transcripts, account and machine identifiers, and unrelated research data.
- Unreviewed PDFs, private session transcripts, ambiguous/generated course material, compiled artifacts and full upstream code mirrors. The [paper shelf](paper/README.md) and [course reference shelf](courses/README.md) include selected third-party material with the owner’s confirmed redistribution permission; existing source notices remain unchanged.
- Saved notebook outputs, operational results, model/checkpoint binaries, external datasets and unclear sample images. Some original exercises require separate authorized inputs.
- Four machine-specific operational chapters are replaced with portable lessons. Cross-chapter section links to those chapters point to the portable overview.

The original course did not have a root license. This edition does not declare a new one. Any existing third-party notices apply to their corresponding content.

## Verification

Historical figures and measurements in the explanatory text are prior reported results, not a new benchmark. The release's verification record below distinguishes the offline checks completed on this edition from full original suite tests and external-resource work not repeated.

- Course hub tests: 43 passed, 2 skipped.
- Link gate (strict in-tutorial anchors): 6,449 main local paths and 6,071 prerequisite local paths checked, 0 missing targets and 0 broken in-tutorial anchors. One author-copy folder reference remains explicitly classified as not imported by the original checker.
- Thread audit: 146 lessons, mean 97.2. Four portable machine-specific replacement lessons do not retain the original five-block scoring structure.
- CPU core Transformer and prerequisite tests: 23 passed.
- Prerequisite interactive visualization math/page tests: 99 passed.
- The full original CPU suite, externally sourced material, model downloads, live cloud operations, real GPUs and browser integration were not run as part of this public edition review. Some exercises/tests refer to omitted private/reference artifacts and need separate adaptations or authorized inputs.

No repository license was invented. Source files and diagrams retain original authorship; metadata, stored execution outputs and personal identifiers have been removed where reviewed. The release is not a guarantee that every historical result was reproduced or every scenario works on every machine.

## Reference material verification

350 PDF paths (347 distinct file hashes) were checked against the original recorded SHA-256 and source URLs, inspected non-executingly for PDF structures and embedded/external actions, and checked for personal metadata and non-link annotations. Seventeen initially flagged copies were separately reviewed: 14 original copies and three repaired copies. Repaired pages rendered pixel-identically, with attribution preserved; see [review details and source hashes](paper/PDF-REVIEW.json). The review does not certify PDF-reader safety. The selected course reference shelf was screened for personal/local path and credential patterns, referenced images were decoded, and the course directory was scanned for secrets. This is a static review, not a malware-proof guarantee. No claims about previously omitted material, source licenses, or complete offline availability are made.
