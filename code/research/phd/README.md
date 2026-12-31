# `code/research/phd/`: code for the PhD research primer and course

Scripts, tests and reader templates for `tutorial/00_primer_phd_research.md` and the five parts
`tutorial/00_phd_research_{1..5}_*.md`. All scripts run on CPU. Citation lookups use the network unless `--offline` selects cached records; tests run offline with
`OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/research/phd -q -p no:cacheprovider`.
Your work goes to `work/phd/`; author reference artefacts live under
`runs/research/reference/phd/partN/`, and no script writes there. Each part appends its own section below.

## Primer and Part 1: what a PhD is (`tutorial/00_primer_phd_research.md`, `tutorial/00_phd_research_1_what_a_phd_is.md`)

- `milestones.py` (one file, standard library only):
  - `styles` lists three programme archetypes compiled from fetched handbooks (`us-cs`: Stanford CS
    gates + CMU MLD five-year length; `uk-dphil`: Oxford CS terms, transfer/confirmation, QAA viva;
    `eu-ch`: ETH Zurich ordinance). Every milestone row carries its source URL or "(my estimate)".
  - `plan --start YYYY-MM-DD --style STYLE [--part-time]` writes `work/phd/plan.md`: the
    application year (negative months), the dated timeline, yearly reviews, and a decisions section
    with blanks only you can fill. Refuses `--out` under `runs/` and refuses to
    overwrite without `--force`.
  - `check [PATH]` is Part 1's done-when: fails while blanks remain, if the timeline was hand-edited
    (the header fingerprints it), if the route is not apply/self-directed/lab/not-now, if fewer than
    two handbook URLs are listed, if the opportunity-cost arithmetic is wrong, or if the file is a
    byte copy of `runs/research/reference/phd/part1/plan.md`.
  - `simulate` / `calibrate` run Part 1's experiment: a Monte Carlo of milestone slips (my
    estimates) and the slip scale that reproduces an official median time to degree.
  - `reading` copies `templates/thesis_reading.md` to `work/phd/primer/thesis_reading.md`;
    `check-reading` is the primer's done-when (one-sentence, at most 45-word statements; k/n
    coverage consistent with the contributions counted; not a copy of the reference sheet).
- `templates/statement_of_purpose.md`, `templates/advisor_email.md`: `{{SLOT}}` templates for
  `code/research/render_template.py`, with the fetched programme guidance they follow.
- `test_phd_1.py`: date arithmetic, style sourcing, plan fingerprints, part-time scaling, both
  done-when checks failing fresh and passing after simulated reader work, copy refusal, simulation
  determinism and its zero-slip control, template slots, and the two chapters' contracts (named
  researcher blocks, mental-model boxes, substantive abstracts, Check-yourself
  items, resolving links).
- Reference: `runs/research/reference/phd/primer/thesis_reading.md` (the author's filled sheet for
  Sutskever 2013) and `runs/research/reference/phd/part1/` (filled plan, `simulate`/`calibrate`
  outputs, `styles` listing).

## Part 4: a self-directed PhD (`tutorial/00_phd_research_4_a_self_directed_phd.md`)

- `self_phd_plan.py`: validates your plan (`work/phd/self_phd.yaml`), writes the dated plan
  with gates to `work/phd/self_phd_plan.md`, checks gate evidence with `--check`
  (`--gate G0` is the chapter's done-when; `--as-of DATE` judges what is due), and runs the chapter's
  gate-slip experiment with `--simulate` (optionally `--calibrate FILE` of your own planned/actual pairs).
  `--init` copies the templates into `work/phd/` without overwriting. Refuses `--out` under
  `runs/research/reference/`; `--out -` prints to stdout.
- `templates/self_phd.yaml` (plan: thesis, three projects, compute jobs, advisor substitutes, gates G0–G7
  with evidence paths), `templates/thesis_statement.md`, `templates/annual_review.md`.
- `test_phd_4.py`: 20 tests (month arithmetic, budget arithmetic, validation, reference-plan
  reproducibility, the reference guard, the done-when failing on a fresh clone and passing after reader
  work, staleness, copy detection, the simulation's determinism and invariances).
- Reference: `runs/research/reference/phd/part4/` holds the worked-example config, its generated plan,
  the filled thesis statement and the simulation output.

## Part 2: the craft of doctoral research (`tutorial/00_phd_research_2_the_craft_of_doctoral_research.md`)

- `lit_map.py`: a topic and link map of `paper/explainers/*.md` (the current explainer set; `_index_*` skipped).
  `build` parses each header (title, authors, year, arXiv id, library folder, chapters) and every link
  to another explainer or library PDF, clusters TF-IDF keywords with seeded spherical k-means, and writes
  `work/phd/lit_map.{json,md,dot,png}` (the JSON records a SHA-256 of the explainers read).
  An edge means "this explainer links to that one", labelled backward/forward/same-year by publication
  year; it is not a bibliography citation. `experiment` measures adjusted Rand index and purity of keyword
  clusters and link (spectral) clusters against the curated folders over seeds, with a permutation null
  (`cluster_agreement.{json,txt}`). `check` is the chapter's done-when: a map built from the current
  explainers, a filled `literature_review.md` (>= 12 rows from >= 3 clusters, each with a locator and a
  relation) and a filled `research_proposal.md` in `work/phd/`, neither a byte copy of the author's worked example. `build` and `experiment` refuse
  `--out` under `runs/`; `check` only reads. numpy + matplotlib only (no Graphviz needed;
  the `.dot` file is for readers who install it).
- `templates/literature_review.md`, `templates/research_proposal.md` (ends with the Heilmeier questions),
  `templates/weekly_advisor_meeting.md`. Placeholders are `{{FILL: ...}}`; `check` rejects any left over.
- `test_phd_2.py`: 15 tests, all but two on a generated six-explainer fixture (header and link parsing, PDF-link
  resolution, edge dedupe and direction, ARI known values, k-means determinism, outputs, the reference
  guard, the done-when failing on an empty directory and on raw templates and passing after filling, map
  staleness); the remaining two check that the author's reference example is complete and that a byte copy of it is refused.
- Reference: `runs/research/reference/phd/part2/` holds the author's lit map over the real library,
  the cluster-agreement output, and a filled literature review and proposal (a worked example on
  short-versus-long learning-rate screens).

## Part 3: PhD research in AI (`tutorial/00_phd_research_3_phd_research_in_ai.md`)

- `review_form.py`: a structured NeurIPS-2026-style review from a YAML/JSON you fill.
  `init [PATH]` writes a blank skeleton (default `work/phd/review.yaml`; refuses to overwrite).
  `PATH --check` writes nothing and lists every missing or invalid field (scores out of scale, strengths,
  weaknesses and claims without a §/Table/Figure locator, weaknesses without severity or resolution,
  questions without a score condition, rubric scores without a quote, a reject-side score without a major
  weakness), a stale or missing render, and long passages copied from the author's reference review; it is
  the chapter's done-when. `PATH [--out OUT]` renders Markdown (default `work/phd/review.md`, with
  the input's SHA-256 embedded; `--out -` prints to stdout). `recall OBJECTIONS.yaml` runs the chapter's
  experiment: objection recall of a review against a published critique, per coder, with a Wilson 95%
  interval and the between-coder range; refuses a byte copy of the author's `objections.yaml`. Refuses to write under `runs/`.
- `templates/paper_review.md` (the form by hand), `templates/rebuttal.md` (author-response planning, with
  fetched per-venue rules; answer patterns live in `code/research/review_response_template.md`),
  `templates/conference_calendar.md` (deadlines by month with official URLs, read 2026-10-06; verify each year).
- `test_phd_3.py`: 29 tests (skeleton fails, complete review passes, render staleness, JSON input, ten
  single-defect cases, reject-needs-major, the reference guard, default reader paths, copy detection,
  recall and Wilson arithmetic, recall's copy refusal, reference completeness, template contracts, chapter structure, the practice-gate framing of the recall threshold, the calibration-width reference and its quoted Wilson rows).
- Reference: `runs/research/reference/phd/part3/` holds the worked review of Jain & Wallace (2019)
  (`review.yaml`, `review.md`), its coded objections from Wiegreffe & Pinter (2019) (`objections.yaml`,
  `recall.txt`), a hypothetical rebuttal example, the compute arithmetic (`compute.txt`), and the interval-width tables for the recall practice gate (`calibration_width/`).

## Part 5: citations and sources (`tutorial/00_phd_research_5_citations_and_sources.md`)

- `cite_tool.py` (standard library; `graph` imports `lit_map.py` for the offline fallback, `--pdf-check` uses
  `pdftotext` if installed, CITATION.cff parsing uses PyYAML if present). Global flags: `--root`, `--cache`
  (default `work/phd/cite_cache.json`), `--offline` (cache only; also `CITE_TOOL_OFFLINE=1`).
  - `resolve ID…|--from FILE|--bib FILE`: arXiv ids (new/old scheme, versions, URLs, arXiv DOIs), DOIs (Crossref,
    then DataCite), `title:TITLE|AUTHOR` (lists every same-title record), `github:owner/repo@tag`,
    `hf:org/model@rev`, `hf-dataset:org/name@rev`. Adds Semantic Scholar's venue to arXiv records and fetches
    the published DOI's own record; flags retractions/corrections (Crossref `updated-by`) and arXiv withdrawals.
    Spaces requests (arXiv 3 s) and backs off on HTTP 429; `S2_API_KEY` and `CITE_TOOL_MAILTO` are honoured.
  - `bib [--from sources.txt] [--style bibtex|biblatex] [--out]`: stable keys (first author + year of the first
    public version + first title word), preprint/published dedupe keeping `eprint`, software/dataset/model
    entries with versions, revisions and access dates. A venue reported only by Semantic Scholar stays a
    preprint (`@misc`, "not verified") until a `| booktitle=…; year=…; verified=URL` override in `sources.txt`
    records what you checked; `key=` and `author=` overrides exist for software deposits with bad metadata.
  - `graph SEED [--library] [--pdf-check] [--local]`: Semantic Scholar backward/forward counts and a ranked
    reference table; `--library` tests every explainer link against the linking paper's reference list
    (shares with Wilson intervals by link direction); `--pdf-check` searches source PDFs for unconfirmed
    targets' titles. Falls back to explainer links when the API is unreachable. Writes `cite_graph.{md,json}`.
  - `audit FILE… [--bib B] [--strict] [--out]`: keys, arXiv ids/URLs, DOIs and explainer links in Markdown or
    LaTeX; reports unresolved, title mismatch (invented-reference signature), duplicates, version drift,
    unpinned multi-version preprints, retractions and unused entries. Default `work/phd/cite_audit.md`.
  - `check`: the done-when (>= 15 `.bib` entries resolving against the cache with matching titles; a
    `related_work.md` with >= 3 prose paragraphs, >= 8 distinct keys all in the `.bib`, no placeholders, and
    not a copy of the author's draft). Every write path refuses `runs/`.
- `templates/related_work.md` (taxonomy table, three paragraphs, verification log),
  `templates/citation_audit_checklist.md` (blocks A–E: resolution, versions, artefacts, claims, fairness).
- `test_phd_5.py`: 39 tests, offline (a guard fails any network call; API responses are canned): identifier
  parsing, arXiv Atom parsing, cache reuse, DataCite name repair, title lookalikes, dedupe and keys,
  unverified-venue handling, biblatex types, the audit's seven classes, the reference guard, graph fallback,
  the library citation check, the done-when failing fresh / passing after reader work / catching shortcuts and
  copies, offline reproducibility of the reference `.bib`, templates, and the chapter contract.
- Reference: `runs/research/reference/phd/part5/` holds the author's `sources.txt`, `cite_cache.json`,
  `references.bib` (24 entries for the Part 4 capstone), `related_work.md` and its audit, `cite_graph.{md,json}`
  for the Transformer seed with the library experiment, `cite_audit.md` (Chapter 55), and the invented-reference
  demo (`demo_invented.bib`, `demo_draft.md`, `demo_audit.md`).
