# Failed pre-study runner draft: development preservation

This archive is development-only evidence, not a principal report, results,
approval, or numerical study. The old runner SHA-256 is
`a2cc4dfceaaa81f9463f271a391a1193e56ba3cf909c75b7193b7655c0c6cd93`.

The author had begun correcting the runner before receiving the archive request.
Therefore `experiment.py` here was copied from the primary reviewer's independently
retained byte-identical source,
`staging/math/reviews/project07-runner-before-preflight-fix.py.txt`, and its old
hash was verified before writing this archive. The four core candidate files
remain unchanged and frozen.

The primary finding receipt is
`staging/math/reviews/project07-runner-draft-findings.json`, verified SHA-256
`252ccab405594a01a9f12123f266346e976c67c6a30b7f2f65805f41a75d9e8d`.
It independently reproduced three defects using mocks only:

- An unstructured receipt containing a marker and dummy hashes was accepted.
- An outer collection exception left an empty reserved output, losing prior
  hypothetical observations.
- A mutating method stub saw successive input values 0 then 1 because attempts
  reused the same input array.

No principal fixture inventory or decomposition was executed. The corrected
runner must use structured source/plan preflight before imports/decomposition,
incremental preserved observations and a failure envelope, and independently
fresh input copies with pre-call hashes. This old draft is retained unchanged
while those fixes receive separate review.
