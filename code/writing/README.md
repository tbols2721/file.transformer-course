# Writing: Day 0 course tools

Three parts take you from sentences to a published research paper.
Run commands from the repository root with `.venv/bin/python`.
All checks run on the CPU without package installation.
Reader work belongs in `work/writing/`.
Author examples belong in `runs/research/reference/writing/partN/`.
Tools refuse report outputs anywhere under `runs/`.
A checker offers evidence for review, not proof of good writing.
Read each course part before interpreting its checker warnings.

## Part 1: Grammar and style

Read [Writing 1](../../tutorial/00_writing_1_grammar_and_style.md).

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/writing/prose_lint.py paper/attention_is_all_you_need.txt --stats
bash code/writing/drills/drill.sh 1
bash code/writing/drills/drill.sh 1 --check
bash code/writing/drills/drill.sh 1 --solution
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/writing -q -p no:cacheprovider
```

The linter returns 1 above `--max-flags` (default 10), 0 otherwise, and 2 for invalid inputs.
Markdown fences and inline code are excluded; quoted prose and table cells are included.
Plain text retains PDF extraction noise. TeX extraction is deliberately approximate.
Passive matches include adjectival false positives and miss nonstandard constructions.
A significance cue in the same sentence only suppresses a prompt; it does not validate a test.
The drill checker checks completion and a written justification, not semantic correctness.
Compare with the model answer and obtain critique before claiming mastery.

## Part 2: The research paper — structure and every section

Read [Writing 2](../../tutorial/00_writing_2_the_research_paper.md). Start with the
[section templates](templates/paper_sections/) and study the
[complete capstone paper](templates/paper_sections/worked_capstone_paper.md).
Write your own draft under `work/writing/`; copying the example does not
satisfy the completion gate.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/writing/paper_check.py work/writing/paper_draft.md
OMP_NUM_THREADS=4 .venv/bin/python code/writing/paper_check.py --check
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/writing -q -p no:cacheprovider
```

`paper_check.py` reads Markdown or basic LaTeX and reports missing, duplicate, or
misordered sections; abstract length; contributions; substantive limitations;
object references; result units/intervals; and first-use acronym definitions.
Ordinary audits accept `--order` and `--abstract-min/--abstract-max`. The fixed
`--check` gate always reads the reader draft, requires at most three flags, and
rejects detected copies of the worked paper. Exit 0 means that threshold passes;
exit 1 means failure (invalid CLI usage may exit 2).

Reports default to `work/writing/paper_check.md`. Outputs beneath
`runs/` are refused, including symlink aliases. Markdown images
need an immediately following `Figure N:` caption; tables need `Table N:` captions
and numeric headers such as `Loss (nats/character)`. Captions do not replace
narrative references. The checker supports basic TeX sections and labeled floats,
not arbitrary macros or included files. Its warnings are heuristic: a clean report
does not establish factual accuracy, design validity, originality, or publication
readiness. Explain legitimate residual flags in the research log.

## Part 3: From draft to published

Read [Writing 3](../../tutorial/00_writing_3_from_draft_to_published.md).

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/writing/figure_check.py --demo --out work/writing/figures
OMP_NUM_THREADS=4 .venv/bin/python code/writing/figure_check.py code/data/plot_curves.py
OMP_NUM_THREADS=4 .venv/bin/python code/writing/submission_check.py --check
OMP_NUM_THREADS=4 .venv/bin/python code/writing/submission_check.py work/writing/submission/draft.tex --pdf work/writing/submission/paper.pdf --identity 'Your Full Name'
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/writing -q -p no:cacheprovider
```

The done-when fails until the reader's `work/writing/submission/`
contains one substantive draft, a `.bib`, and at least two distinct referenced
figures without detected defects. Reports default to
`work/writing/submission_check.md`; reference outputs are refused.
Exit codes: 0 = no detected issues, 1 = findings, 2 = invalid invocation/input.
Use `--non-anonymous` for a public version; `--max-pages` limits TOTAL PDF pages,
not the venue's counted content pages. The draft parser does not expand TeX
macros or `\input` trees; BibTeX crossref inheritance requires manual resolution.

Figure script inspection is static and never executes the supplied script.
Saved-image semantics are unknown without captured artist sidecars; DPI is only
metadata, so inspect effective resolution and final placement. `--demo` uses
archived Chapter 39 observations when present and explicitly labelled constructed
data otherwise. `--program` rerenders Chapter 36 and 49 archives; `--timeline`
prints the chapter's constructed plan around the documented CVPR date.
Templates: rebuttal response, camera-ready checklist, thesis chapter and caption
contract (the latter also includes an uncompiled LaTeX package example).
