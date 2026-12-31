# Archived failed pre-study candidate: zero-cutoff truncation

Preserved 2026-10-04 solely as development failure evidence. This is not a
principal study, principal REPORT, result artifact, or clearance record.

The failed candidate was not archived before correction. Its exact four file
bytes were reconstructed from the author's explicit correction patches by
reversing only those patches in memory. Every reconstructed SHA-256 matched the
previous candidate's independently recorded hash before any archive write.
`fixtures.py` was copied unchanged. The new four candidate files in the parent
directory were read only and remain frozen and byte-identical.

| Archived original filename | Verified previous SHA-256 |
| --- | --- |
| svd.py | 8a713d2eb3a206b5665dbea4aa908feb089a706c7978a46c27255001ae8d1915 |
| PROTOCOL.md | 077c94eb5dc780cbdbaba99170dcabd20f6903901a300e1aa44ed42df950d1ef |
| test_svd_development.py | 8709c6092fa6f24dbe1a9f6b3d0d54ce888b204024996594a7d0429cce2b5d66 |
| fixtures.py | f639301eb268ad421c942002b35493ff6b0834deb4be2dd37388edd44ffeda27 |

The diagnostic has two orthogonal columns `(1,1,1,1,0)` and
`(0,0,0,0,nextafter(0,1))`. In the archived implementation, `svd_direct` with
`truncate_rtol=0` recovers raw scales `[2,5e-324]`, returns `[2,0]`, drops index
1, and reports `accepted=True`. The rounded quotient of the positive smallest
subnormal by 2 is zero. This is an unauthorized positive-mode drop at a zero
cutoff. The old 19-method development suite passes while missing this defect.

From the repository root, the following commands exercise only this archived
development diagnostic and old unit suite:

```bash
.venv/bin/python -B staging/math/project07/prestudy_failures/truncate_zero/reproduce_failure.py
.venv/bin/python -B staging/math/project07/prestudy_failures/truncate_zero/test_svd_development.py
```

The reproduction verifies all four archive hashes before importing the archived
source. It asserts the failed behavior, which deliberately differs from the
correct contract, and prints exact hexadecimal raw and returned floats. A
successful diagnostic run confirms the historical defect, not correctness.
The corrected parent candidate uses exact stored-float rational comparisons
and includes two additional development methods. Its independent review remains
separate from this preservation record.
