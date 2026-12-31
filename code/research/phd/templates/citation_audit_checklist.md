# Citation audit checklist (before any submission or public release)

<!-- PhD research 5 §P5.9. Copy to work/phd/citation_audit_checklist.md and tick each line
with the date and the evidence (a command output, a file, a page). Run the tool first:
  .venv/bin/python code/research/phd/cite_tool.py audit DRAFT.md --bib work/phd/references.bib --strict
-->

Draft: {{FILL: path}} · Bibliography: {{FILL: path}} · Date: {{FILL: YYYY-MM-DD}}

## A. Every citation resolves (machine-checkable)
- [ ] `audit --strict` exits 0: no unresolved keys, no entry without an identifier (eprint, DOI or URL).
- [ ] No title mismatch: every identifier resolves to the paper the entry names (the invented-reference test).
- [ ] No duplicate: one entry per work; preprint and published version merged, eprint kept.
- [ ] No retracted, withdrawn or corrected work cited without saying so (Crossref `updated-by`, arXiv withdrawal notice).
- [ ] No unused entries, or each one is deliberate (`\nocite`).

## B. Versions and dates (machine-assisted)
- [ ] Every arXiv citation pins the version you read (`arXiv:YYMM.NNNNNvN`), or the latest version was re-read.
- [ ] Version drift resolved: where a newer version exists, you read the diff and your sentence still holds.
- [ ] Venue and year verified on the proceedings page for every published-version entry not backed by a DOI.
- [ ] Every URL-only source has an access date (`urldate`); every web page you depend on is archived.

## C. Software, data and models (by hand)
- [ ] Every software package that produced a number is cited with its version (release tag or Zenodo version DOI).
- [ ] Every model is cited with its repository revision (full commit hash), not just its name.
- [ ] Every dataset is cited with its version or revision, its licence, and its documentation (datasheet or card).
- [ ] The paper that introduced each package or dataset is cited if its authors ask for that (CITATION.cff, README).

## D. Claims match sources (by hand; the expensive part)
- [ ] Each sentence that attributes a claim has a locator in the verification log (§, Table, Figure).
- [ ] Each such claim was checked against the cited text itself, not a secondary summary or an abstract alone.
- [ ] The scope of each claim matches the source (model sizes, data, regime, metric); no hedge was dropped.
- [ ] Where you cite a secondary source for a primary result, you say so ("as reported by").

## E. Fairness and norms (by hand)
- [ ] The closest competing work is cited and described accurately, including results that cut against yours.
- [ ] Concurrent work inside the venue's window is acknowledged even though comparison is not required.
- [ ] Self-citations are relevant to the sentence they support, and there are no more than the argument needs.
- [ ] No text recycled from your own earlier papers without disclosure; quoted text is in quotation marks.
- [ ] Any LLM assistance is disclosed per the venue's policy, and no reference was accepted from an LLM unverified.

Sign-off: {{FILL: name, date, and the audit report file kept with the submission}}
