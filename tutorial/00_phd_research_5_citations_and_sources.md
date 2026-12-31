# PhD research 5: Citations and sources at the doctoral level

> **Level:** 401. PhD research course, Part 5 of 5. Assumes the [PhD research primer](00_primer_phd_research.md) and Parts [1](00_phd_research_1_what_a_phd_is.md)–[4](00_phd_research_4_a_self_directed_phd.md); uses [Part 2 §P2.2](00_phd_research_2_the_craft_of_doctoral_research.md#p22-literature-mastery-search-maps-and-the-hundred-paper-year) (the explainer map) and §P2.8–P2.9 (authorship, misconduct), [Part 3 §P3.1](00_phd_research_3_phd_research_in_ai.md#p31-how-the-field-runs-arxiv-first-conferences-as-the-archive) (arXiv and venues) and [Part 4 §P4.12](00_phd_research_4_a_self_directed_phd.md#p412-a-complete-worked-example-for-this-reader) (the three capstone projects). Chapters 47, 50, 52, 54, 55, 63 and 64 are linked by section, not repeated.
> **Goal:** Treat every citation as a claim you can be asked to defend: trace a claim to its primary source and check it against the cited text; resolve any source to a persistent identifier and a specific version; find retractions, withdrawals and lookalike records before they reach your paper; build a reading list from a citation graph and know what the graph is not; keep a bibliography you can regenerate from identifiers, including software, data and models; know the documented rules on plagiarism, citation manipulation and AI-generated references; read citation metrics with their documented limits; write a related-work section by taxonomy; and audit a draft's citations with a tool before anyone else does.
> **Code:** [`cite_tool.py`](../code/research/phd/cite_tool.py) (`resolve`, `bib`, `graph`, `audit`, `check`), [`test_phd_5.py`](../code/research/phd/test_phd_5.py); templates [`related_work.md`](../code/research/phd/templates/related_work.md), [`citation_audit_checklist.md`](../code/research/phd/templates/citation_audit_checklist.md); author reference in `runs/research/reference/phd/part5/` (local/historical artifact omitted).
> **Time:** about 10 hours: 4 reading, 1 for the claim trace in §P5.1, 1 for the experiment in §P5.4, 3 for your bibliography and related-work draft, 1 for the audit and critique.

---

Parts 1–4 described the degree, the craft, the field and your route through it. This part is about the smallest unit of scholarly accountability. A reviewer, an examiner or a hiring committee reads your citations as evidence of two things: whether each borrowed claim is true in the form you state it, and whether you know the field well enough to place your work in it fairly. Both are checked, increasingly by tools as well as people.

Two definitions. A **citation** is a pointer from a sentence in your text to a specific source, so a reader can find it and check what you said it says. A **reference** is the bibliographic record the pointer resolves to: authors, title, venue, year, identifier, version. A citation without a resolvable reference is decoration. A reference that resolves to a different version of the paper, or to a different paper, is worse: it looks like evidence and is not.

Labels: **[from docs]** facts were fetched on 2026-10-06 from the URL given (recheck before acting; policies change yearly); **[run here]** commands ran on the x86 laptop CPU with network access, output pasted; **(my estimate)** marks judgment; **(unverified)** anything not checked. API counts (citations, versions) are dated measurements of one index and will have moved by the time you run the same command. Your work goes to `work/phd/`; the author's artefacts are in `runs/research/reference/phd/part5/`, and `cite_tool.py` refuses to write there.

### 🧠 Think: the question behind this chapter

The question: **when a source links to another source, how often is that link a citation**? Part 2 warned that its explainer map's edges are curated "see also" links, not reference-list entries (§P2.2). Every literature tool makes some such substitution: Connected Papers draws similarity, Google Scholar's "Cited by" depends on what its crawler parsed, a blog's "as shown by" may point at a paper that shows something narrower. Simkin and Roychowdhury (2002) asked a sharper version from the way misprints propagate through reference lists. **[from docs]** "Our estimate is only about 20% of citers read the original" ([arXiv cond-mat/0212043](https://arxiv.org/abs/cond-mat/0212043)): one estimate, one model of copying, physics papers; a hypothesis about your field, not a fact about it.

The common belief **(my estimate)**: a careful author's "what came before" link is almost always a citation and a "what came after" link almost never is. §P5.4 measures both for this program's 134 explainers (157 since the research-craft shelf) against Semantic Scholar's reference lists, then checks the index against the PDFs.

Prediction: ____ % of the explainers' backward-in-time links appear in the linking paper's own reference list, and ____ % of the forward-in-time links do (write both in your log before continuing).

## P5.1 What a citation claims

> **Mental model**
>
> ```text
> your sentence ──cites──► source S, version v, locator §x
>       claim C               says C' (scope, conditions, hedges)
> sound citation:  C ⊆ C'  and you read S itself (not a summary of S)
> ```
>
> **Model:** A citation is a factual assertion of yours: "S, version v, at §x, supports this sentence as worded." You can be wrong about it in the same ways you can be wrong about a measurement.
> **Misconception replaced:** "Citing a paper hands responsibility for the claim to its authors."
> **Do now:** Pick one cited sentence in your own notes and write next to it the section or table of the source that supports it. If you cannot, you have not read that part.

**What a citation can claim.** Citations do different jobs, and each job has a different standard of proof. A **priority** citation says "S did this first"; it needs a search of what came before S. A **support** citation says "S's evidence backs this sentence"; it needs the sentence to match the scope of S's evidence. A **method** citation says "we did what S describes"; it needs the version and any deviation stated. A **resource** citation (code, data, model) says "this artefact, this version, produced our numbers"; it needs a pinned identifier (§P5.6). A **contrast** citation says "S found otherwise"; it needs S described in a form its authors would accept. Write the job down when you add a citation; the job tells you what to check.

**Primary, secondary, tertiary.** A **primary source** reports the evidence itself: the paper whose experiment produced the number. A **secondary source** reports or interprets primary sources: a survey, a textbook, a blog, another paper's related-work section, an explainer in this repository. A **tertiary source** indexes or summarises secondary ones: an encyclopedia, a leaderboard aggregator, an LLM's answer. Cite the primary source for a result and read it before you cite it. When you rely on a secondary source's reading, say so: "as reported by". Chapter 52 states the same rule for literature reviews ([§52.4](52_your_research_project.md#524-do-the-literature-review-as-an-adversarial-search): "Cite the original result rather than a search summary").

**Citation laundering and claim drift.** **Citation laundering** is the process by which a claim acquires authority by being cited through intermediaries until nobody in the chain has checked the original. **Claim drift** is what laundering does to content: each restatement drops a qualifier, rounds a number or widens a scope, so the final sentence says more than the source. Neither requires bad faith. Both are prevented the same way: trace the chain back and compare the last link's wording with the first link's evidence.

### A real chain, traced through this program

The chain starts in Chapter 19's scaling table and ends in the Chinchilla paper. **[run here]**

```bash
grep -oH "rule of thumb from Chapter 12.11: ~20 tokens per parameter" tutorial/19_build_a_modern_gpt.md
grep -oH "refined the compute-optimal balance to roughly \*\*20 training tokens per parameter\*\*" tutorial/12_after_the_paper.md
grep -oH "This is the origin of the familiar rule of thumb" paper/explainers/hoffmann_chinchilla_2203.15556.md
pdftotext -layout paper/03_pretraining_and_scaling/hoffmann_chinchilla_2203.15556.pdf - | grep -ci "per parameter"
```

```text
tutorial/19_build_a_modern_gpt.md:rule of thumb from Chapter 12.11: ~20 tokens per parameter
tutorial/12_after_the_paper.md:refined the compute-optimal balance to roughly **20 training tokens per parameter**
paper/explainers/hoffmann_chinchilla_2203.15556.md:This is the origin of the familiar rule of thumb
0
```

The last command needs `pdftotext` and the Chinchilla PDF, which is not tracked: fetch it with `python3 paper/download_papers.py --only 03_pretraining_and_scaling`, or without it check the count on [arXiv 2203.15556v1](https://arxiv.org/abs/2203.15556v1).

Three links: Chapter 19 cites Chapter 12.11; Chapter 12.11 attributes "roughly 20 training tokens per parameter" to Hoffmann et al. (2022); the explainer derives 20 from the Chinchilla run itself (70B parameters, 1.4T tokens). The paper never uses the phrase "per parameter" (count 0). Its abstract says "for every doubling of model size the number of training tokens should also be doubled", and two tables give projections whose ratios you can check. **[run here]**, token counts typed from Table 3 (Approach 1) and Table A3 (Approaches 2 and 3):

```bash
.venv/bin/python - <<'EOF'
params = [0.4e9, 1e9, 10e9, 67e9, 175e9, 280e9, 520e9, 1e12, 10e12]
a1 = [8.0e9, 20.2e9, 205.1e9, 1.5e12, 3.7e12, 5.9e12, 11.0e12, 21.2e12, 216.2e12]
a2 = [7.7e9, 20.0e9, 219.5e9, 1.7e12, 4.3e12, 7.1e12, 13.4e12, 26.5e12, 292.0e12]
a3 = [9.2e9, 27.1e9, 410.1e9, 4.1e12, 12.0e12, 20.1e12, 43.5e12, 94.1e12, 1425.5e12]
print("params     A1    A2    A3   (training tokens per parameter)")
for n, x, y, z in zip(params, a1, a2, a3):
    print(f"{n:9.1e} {x/n:5.1f} {y/n:5.1f} {z/n:6.1f}")
print("Chinchilla itself: 1.4e12 / 70e9 =", 1.4e12 / 70e9)
print("Table A3, Approach 3, 175B row: 6*N*D =", f"{6*175e9*12.0e12:.3g}", "vs printed 1.26e+24")
EOF
```

```text
params     A1    A2    A3   (training tokens per parameter)
  4.0e+08  20.0  19.2   23.0
  1.0e+09  20.2  20.0   27.1
  1.0e+10  20.5  21.9   41.0
  6.7e+10  22.4  25.4   61.2
  1.8e+11  21.1  24.6   68.6
  2.8e+11  21.1  25.4   71.8
  5.2e+11  21.2  25.8   83.7
  1.0e+12  21.2  26.5   94.1
  1.0e+13  21.6  29.2  142.6
Chinchilla itself: 1.4e12 / 70e9 = 20.0
Table A3, Approach 3, 175B row: 6*N*D = 1.26e+25 vs printed 1.26e+24
```

What the trace shows:

1. **The number is real but narrower than the rule.** "About 20" describes Approach 1 at every size (20.0–22.4) and Approach 2 at small sizes. Approach 3, the parametric fit, implies 23 at 400M and 143 at 10T. "Chinchilla found 20 tokens per parameter" drops the approach, the size range and the disagreement between the paper's own methods. Chapter 12.11 keeps one hedge ("a compute-budget heuristic under that study's assumptions"), the explainer another ("approximate and recipe-dependent"); Chapter 19's table cell keeps neither. Claim drift in three steps, each locally reasonable.
2. **Later work disputes part of the source.** **[from docs]** A replication of the third approach reports estimates "inconsistent with their first two estimation methods" and "implausibly narrow confidence intervals" ([Besiroglu et al. 2024, arXiv 2404.10102](https://arxiv.org/abs/2404.10102)). Only forward search (§P5.4) finds this.
3. **Opening the table finds what summaries miss.** The Approach 3 row for 175B prints 1.26e+24 FLOPs; $C \approx 6ND$ (Chapter 8.14) gives 1.26e+25, and the row sits between 1.71e+24 (67B) and 3.52e+25 (280B), so the exponent looks like a typo (my reading; the token counts are unaffected).

The practical rule, with provenance: cite Hoffmann et al. (2022), Table 3, Approach 1, for "about 20 tokens per parameter from 0.4B to 10T parameters under that study's setup", and cite Besiroglu et al. (2024) wherever you rely on the parametric fit. Repeat this trace on one claim in your own notes.

### Verifying a cited claim against the cited text

A procedure that takes about ten minutes per claim (my estimate):

1. **Find the passage** in the version you cite; record the locator (§, Table, Figure, page). Not found in fifteen minutes means unsupported until you find it.
2. **Quote it** exactly, with the locator, before paraphrasing.
3. **Compare scope**: models, data, sizes, metric, regime, seeds. Your sentence may not be wider than the evidence.
4. **Compare hedges**: "suggests", "in our setting", "on average" are part of the claim.
5. **Check the version** (§P5.3) and **what came after** (one forward search for "replication", "revisiting", "comment").
6. **Log it** in the related-work template's verification log: key, locator, version read, full text or abstract only, date.

A citation checked only against an abstract is allowed in a draft and never in a submission. Chapter 63's reproducibility audit applies the same discipline to numbers ([§63.6](63_evaluating_research_claims.md#636-reproducibility-audits-execute-the-evidence-chain)); this procedure applies it to words.

## P5.2 Identifiers: finding and resolving a source

> **Mental model**
>
> ```text
> title ─(search: many candidates)─► identifier ─(resolver)─► record ─► version ─► text
>   "Attention Is All You Need"        arXiv:1706.03762v5         one paper, one version
> a title is a search query; an identifier is an address
> ```
>
> **Model:** Every source you cite should be reachable from a persistent identifier that names one work, and from a version number that names one text of it.
> **Misconception replaced:** "The title is enough to find a paper."
> **Do now:** Run `cite_tool.py resolve` on three sources from your notes and look at what each record says that you did not know.

**What actually happens, step by step.** You meet a source, find its identifier, resolve it to a record from the registry that issued it, record the version you read, and cache the record so the bibliography can be rebuilt. The identifiers that matter in AI:

**arXiv identifiers.** **[from docs]** "The canonical form of identifiers from January 2015 (1501) is arXiv:YYMM.NNNNN"; "The identifier arXiv:YYMM.numbervV provides a complete and unique citation for an arXiv article. Without the version number (e.g. arXiv:YYMM.number), the identifier refers to the most recent version of the article" ([arXiv identifier](https://info.arxiv.org/help/arxiv_identifier.html)). Older papers use the scheme `archive/YYMMNNN`, for example `hep-th/9901001` ([services page](https://info.arxiv.org/help/arxiv_identifier_for_services.html)) or Hirsch's `physics/0508025`.

**DOIs.** **[from docs]** "A DOI is a unique number made up of a prefix and a suffix separated by a forward slash"; "Persistence is a function of organizations, not of technology" ([doi.org](https://www.doi.org/the-identifier/what-is-a-doi/)). In this part's bibliography, journal, ACL and ACM DOIs resolved through **Crossref** and Zenodo DOIs through **DataCite**, two registration agencies. arXiv too: "All articles submitted to arXiv are automatically assigned DOIs that correspond to their arXiv ID", of the form `10.48550/arXiv.2202.01037`, and "Replacing an article with a new version will not generate a new DOI" ([arXiv DOI](https://info.arxiv.org/help/doi.html)). So `10.48550/arXiv.1706.03762` and `arXiv:1706.03762` name the same preprint, while `10.18653/v1/N19-1423` (BERT at NAACL) names the published version, a different object.

**Venue pages.** **[from docs]** PMLR "publishes machine learning research papers presented at conferences and workshops", one volume per event, such as "Volume 235 Proceedings of ICML 2024" ([PMLR](https://proceedings.mlr.press/)); OpenReview hosts, depending on the venue, "accepted papers, with their reviews, comments" ([about](https://openreview.net/about)); the ACL Anthology says "Our primary supported format is BibTeX" ([FAQ](https://aclanthology.org/faq/)). For a published version without a DOI, the venue page is the authority for name, year and pages.

### Where the metadata comes from

| Service | What it is for | Access **[from docs]** |
|---|---|---|
| arXiv API | preprint records, latest version, author-supplied DOI | "make no more than one request every three seconds" ([terms](https://info.arxiv.org/help/api/tou.html)) |
| Crossref REST API | Crossref DOIs; title search; retractions | "No sign-up is required"; a `mailto` puts you in the "Polite" pool ([REST API](https://www.crossref.org/documentation/retrieve-metadata/rest-api/), [access](https://www.crossref.org/documentation/retrieve-metadata/rest-api/access-and-authentication/)) |
| DataCite REST API | DataCite DOIs: arXiv, Zenodo, data, software | answered without a key in this part's runs (my observation) |
| doi.org content negotiation | any DOI as BibTeX or CSL-JSON via an `Accept` header | "Making a content negotiated request requires the use of a HTTP header, "Accept"" ([docs](https://citation.doi.org/docs.html)) |
| Semantic Scholar Graph API | references, citations, venues | unauthenticated endpoints are "rate-limited to 1000 requests per second shared among all unauthenticated users" ([API](https://www.semanticscholar.org/product/api)) |
| OpenAlex | an open catalogue of works | "you can make basic queries with no key at all"; a free key "raises your daily budget 10×" ([auth](https://help.openalex.org/api/authentication/)) |
| Google Scholar | broad search and "Cited by" | "click "Cited by" to see newer papers that referenced them"; "we're unable to provide bulk access" ([help](https://scholar.google.com/intl/en/scholar/help.html)) |
| Connected Papers | a similarity graph around one paper | "Connected Papers is not a citation tree"; similarity "is based on the concepts of Co-citation and Bibliographic Coupling" ([about](https://www.connectedpapers.com/about)) |
| DBLP | computer-science venue records | served a bot-check page to scripts here on 2026-10-06; use a browser |

Two terms from the Connected Papers row. **Co-citation**: two papers are related if later papers often cite both. **Bibliographic coupling**: two papers are related if their reference lists overlap. Both measure similarity of position in the graph, which is why a Connected Papers neighbour may never cite your seed.

### Resolving with `cite_tool.py`

[`cite_tool.py`](../code/research/phd/cite_tool.py) wraps these services with the standard library only. `resolve` takes arXiv ids (new or old scheme, with or without a version, or a URL), DOIs, `title:` queries, `github:owner/repo@tag` and `hf:org/model@revision`, fetches only what is not already in the cache `work/phd/cite_cache.json`, and prints one line per record. For arXiv records it adds the venue Semantic Scholar reports and, if a published DOI is known, fetches that DOI's own record too.

**[run here]** (in a fresh directory, so every record was fetched):

```bash
.venv/bin/python code/research/phd/cite_tool.py resolve 1706.03762 1810.04805v1 physics/0508025 \
    10.48550/arXiv.2203.15556 "title:Attention Is All You Need|Vaswani" 2412.17866 \
    "doi:10.1016/S0140-6736(97)11096-0"
```

```text
arxiv:1706.03762  Vaswani et al. 2017  "Attention Is All You Need"  [latest v7; venue per Semantic Scholar: Neural Information Processing Systems]
arxiv:1810.04805  Devlin et al. 2018  "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"  [latest v2, cited v1; venue per Semantic Scholar: North American Chapter of the Association for Computational Linguistics; doi 10.18653/v1/n19-1423]
arxiv:physics/0508025  Hirsch 2005  "An index to quantify an individual's scientific research output"  [latest v5; venue per Semantic Scholar: Proc. Natl. Acad. Sci. USA; doi 10.1073/pnas.0507655102]
arxiv:2203.15556  Hoffmann et al. 2022  "Training Compute-Optimal Large Language Models"  [latest v1; venue per Semantic Scholar: Advances in Neural Information Processing Systems 35; doi 10.52202/068431-2176]
arxiv:1706.03762  Vaswani et al. 2017  "Attention Is All You Need"  [latest v7; venue per Semantic Scholar: Neural Information Processing Systems]
    same title: arxiv:1706.03762 (2017, preprint, arxiv-api)
    same title: doi:10.65215/mdcm8z23 (2025, posted-content, Shenzhen Medical Academy of Research and Translation)
    same title: doi:10.65215/nxvz2v36 (2025, posted-content, Shenzhen Medical Academy of Research and Translation)
    same title: doi:10.65215/pc26a033 (2025, posted-content, Shenzhen Medical Academy of Research and Translation)
    same title: doi:10.65215/r5bs2d54 (2025, posted-content, Shenzhen Medical Academy of Research and Translation)
    same title: doi:10.65215/ysbyhc05 (2025, posted-content, Shenzhen Medical Academy of Research and Translation)
arxiv:2412.17866  Toner-Rodgers 2024  "Artificial Intelligence, Scientific Discovery, and Product Innovation"  [latest v2; FLAG: withdrawn-or-retracted (arXiv comment)]
doi:10.1016/s0140-6736(97)11096-0  Wakefield et al. 1998  "RETRACTED: Ileal-lymphoid-nodular hyperplasia, non-specific colitis, and pervasive developmental disorder in children"  [journal-article; FLAG: RETRACTED; FLAG: corrected]
resolved 7 of 7; cache: 9 records
```

Read the output as a researcher:

- **The arXiv DOI collapsed into the arXiv id**: one work, one cache entry.
- **The Transformer paper is at v7**, the text this program quotes; Chapter 21 records a 41.0 versus 41.8 inconsistency that "survives in arXiv v7". If you cite a number from an earlier version, name that version (§P5.3).
- **A title search is ambiguous even for the most famous title in the field.** Crossref, queried with the title and first author, returned five 2025 `posted-content` records under the DOI prefix 10.65215 (Crossref names the registrant as Shenzhen Medical Academy of Research and Translation) with the same title and author list; one, fetched in full, spells the sixth author's family name `N.Gomez`. The tool picked the 2017 arXiv record because it prefers the earliest arXiv match, and printed every lookalike. Citing one would point readers at a 2025 copy. A title is a search query; an identifier is an address.
- **Two records carry flags** (a withdrawal and a retraction, §P5.3), shown at resolution time, before either reaches a bibliography.

**Preprint versus peer-reviewed.** A preprint is posted, not reviewed (Part 3 [§P3.1](00_phd_research_3_phd_research_in_ai.md#p31-how-the-field-runs-arxiv-first-conferences-as-the-archive)). Cite the published version when one exists, keep the arXiv id as `eprint` so readers get the free text, and say "preprint" when an important claim rests on an unreviewed result.

## P5.3 Versions, errata, retractions and withdrawals

> **Mental model**
>
> ```text
> v1 ── v2 ── v3 (latest)        each version permanent; an unversioned link follows the latest
>   └── published version (DOI)  may differ from every arXiv version
> correction / erratum / retraction / withdrawal = new record that points at the old one
> ```
>
> **Model:** A paper is a sequence of texts plus the notices attached to them. Your citation must name the text you read and must not ignore the notices.
> **Misconception replaced:** "A paper is a fixed document."
> **Do now:** For the three papers you cite most, open the arXiv abstract page and read the version history.

**Versions.** **[from docs]** arXiv: "Once made public, each version of a work is considered a permanent part of the scientific record and may not be removed", and "Authors can cite each version with the full identifier that includes the version number" ([versions](https://info.arxiv.org/help/versions.html)). Versions are not cosmetic. The experiment in §P5.4 found one link from an older paper to a newer one that is nonetheless a real citation: the reference list of Leviathan et al. (first posted November 2022, latest v2) includes Chen et al. (February 2023), presumably added in the later version (my inference from the dates). A claim you cite from v1 may be gone or reversed in v3: pin the version you read, and read the change when a newer one appears.

**Errata and revisions.** **[from docs]** The ACL Anthology: "An erratum clarifies errors made in the original scholarly work"; "A revision is a versioned replacement"; both "remain available and linked on the website" ([corrections](https://aclanthology.org/info/corrections/)). Cite the version you used; mention an erratum that touches your claim.

**Withdrawals.** **[from docs]** arXiv: "A withdrawal creates a new version of the paper marked as withdrawn", and "Previous versions will still be accessible, including the full text" ([withdraw](https://info.arxiv.org/help/withdraw.html)), which is why withdrawn preprints go on being cited. An AI-adjacent case: **[from docs]** on 16 May 2025 MIT said it "has no confidence in the veracity of the research" in the preprint "Artificial Intelligence, Scientific Discovery, and Product Innovation" and asked "that the paper be marked as withdrawn from arXiv" ([MIT Economics](https://economics.mit.edu/news/assuring-accurate-research-record)); the record now shows v2 "Withdrawn by arXiv administrators due to concerns about the validity of the data and incomplete Institutional Review Board requirements" ([arXiv 2412.17866](https://arxiv.org/abs/2412.17866)). `resolve` flags it, as the transcript above shows.

**Retractions.** **[from docs]** COPE (the Committee on Publication Ethics): retraction "might be warranted if there is clear evidence of major errors, irregularities in the data or images, or any form of misrepresentation", and "The purpose of retraction is to correct the literature and ensure its integrity, not to punish the authors" ([archived guidelines](https://web.archive.org/web/20251226144658/https://publicationethics.org/guidance/guideline/retraction-guidelines); the live site refused the fetch). In September 2023 "the Retraction Watch database has been acquired by Crossref and made a public resource" ([Crossref](https://www.crossref.org/blog/news-crossref-and-retraction-watch/)); in Crossref's API, retractions from it "are identified by a source field, which can have a value of publisher or retraction-watch" ([docs](https://www.crossref.org/documentation/retrieve-metadata/retraction-watch/)). The database does "not aim for comprehensiveness in expressions of concern (EOCs) or corrections" ([guide](https://retractionwatch.com/retraction-watch-database-user-guide/)), and on publisher pages "the presence of Crossmark itself is not a guarantee" ([Crossmark](https://www.crossref.org/services/crossmark/)).

`cite_tool.py` reads Crossref's `updated-by` list (where the Wakefield record's 2004 correction and 2010 retraction appear with `source: retraction-watch`) and arXiv's comment field. Neither covers an unregistered retraction, a conference paper without a DOI, or a result refuted in a later paper without any notice; forward search (§P5.4) covers the last. Cite a retracted or withdrawn work only to discuss it, with the notice, never as support.

## P5.4 Reading with the citation graph

> **Mental model**
>
> ```text
>            older ◄── backward (its reference list) ── SEED ── forward (who cites it) ──► newer
> reading list = seed's strongest ancestors + filtered descendants + one survey + the disputes
> a "see also" link, a similarity edge and a citation are three different things
> ```
>
> **Model:** The citation graph tells you who claims to build on whom; it does not tell you who read whom or who is right. Use it to find candidates, then read.
> **Misconception replaced:** "The most-cited references are the most important ones to read."
> **Do now:** Run `cite_tool.py graph` on the seed paper of your current project.

**Backward and forward search.** **Backward search** reads a seed's reference list for the work it builds on; **forward search** reads the papers that cite the seed, for work that builds on, tests or disputes it. Part 2 introduced both as snowballing ([§P2.2](00_phd_research_2_the_craft_of_doctoral_research.md#p22-literature-mastery-search-maps-and-the-hundred-paper-year)); here you run them against a citation index. **[from docs]** Semantic Scholar's API defines the two directions exactly: `/citations` fetches "the papers that cite this paper (i.e. papers in whose bibliography this paper appears)" and `/references` fetches "the papers cited by this paper (i.e. appearing in this paper's bibliography)" ([API specification](https://api.semanticscholar.org/graph/v1/swagger.json)).

### A reading list from one seed: the Transformer paper

**[run here]** (the author's run; your counts will be larger):

```bash
.venv/bin/python code/research/phd/cite_tool.py graph 1706.03762 --library --pdf-check
```

The first part of the output (full file (local/historical artifact omitted)):

```text
Seed: **Attention is All you Need** (arXiv 1706.03762; Neural Information Processing Systems, 2017). Source: Semantic Scholar Graph API, fetched 2026-10-06. Counts are a dated measurement of one index.

| measure | value |
|---|---:|
| citations (forward) | 195467 |
| influential citations | 20871 |
| references (backward), per index | 41 |
| references returned with titles | 41 |
| references with an arXiv id | 30 |

## Backward: the 15 most-cited references

| # | year | citations | in library | title |
|---:|---:|---:|---|---|
| 1 | 2015 | 240992 | yes | Deep Residual Learning for Image Recognition |
| 2 | 2014 | 171883 | yes | Adam: A Method for Stochastic Optimization |
| 3 | 1997 | 111123 | yes | Long Short-Term Memory |
| 4 | 2014 | 44513 | yes | Dropout: a simple way to prevent neural networks from overfitting |
| 5 | 2015 | 32117 | yes | Rethinking the Inception Architecture for Computer Vision |
| 6 | 2014 | 30133 | yes | Neural Machine Translation by Jointly Learning to Align and Translate |
| 7 | 2014 | 27742 |  | Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation |
| 8 | 2014 | 22456 | yes | Sequence to Sequence Learning with Neural Networks |
...
## Forward: a sample of 100 citing papers (as the API orders them)

Years in the sample: 2026–2027. A forward list this large must be filtered (by query, venue, year or influence) before it is a reading list.
```

How to turn that into a reading list, and what each number means:

1. **Check the index against the paper.** The index lists 41 references; the paper's bibliography ends at [40] (**[run here]** `grep -oE "^\s*\[[0-9]+\]" paper/attention_is_all_you_need.txt | tail -1` prints `[40]`). For a seed you will read closely, the PDF's list is the authority.
2. **Rank backward references by the job they do in the seed, not by citation count.** The top two, ResNet and Adam, supply components (residual connections, the optimizer). The problem is defined by Bahdanau et al., Sutskever et al. and the GNMT system, ranked 6th, 8th and 15th. Label each reference problem, baseline, component, data or evaluation before choosing what to read.
3. **Forward search needs a filter.** Nobody reads 195,467 citing papers; the API's first 100 were all from 2026–2027, which reflects only its ordering. Filter by your question's words, by venue or by the "influential" subset. **[from docs]** Semantic Scholar assigns influence with "a machine-learning model analyzing a number of factors including the number of citations to a publication, and the surrounding context for each", which "relies on our access to the full-text of the citing paper" ([FAQ](https://www.semanticscholar.org/faq)): a ranking aid, not a quality judgment.
4. **Seminal versus recent.** Seminal papers define what later work assumes: read them in full once. Recent papers define the current state: read them at the depth your question needs (Chapter 47's three passes, [§47.2](47_how_research_works.md#472-a-paper-is-an-argument-with-a-navigation-system)). A workable mix **(my estimate)**: three to five ancestors, five to ten filtered descendants, one survey, and every paper that disputes the seed.
5. **Surveys** give you a curated reference list but are secondary sources with their own selection. arXiv's CS categories now require review articles to have passed peer review first (Part 3 §P3.1 quotes the policy), so check a recent survey's venue: the speculative-decoding survey cited in §P5.9 was published in Findings of ACL 2024 (DOI 10.18653/v1/2024.findings-acl.456).

### 🔬 Do: an experiment, end to end

**Hypothesis.** A curated link between explainers is a weak proxy for a citation: backward-in-time links are mostly real citations, same-year links often are not, and forward-in-time links almost never are.

**Prediction.** Your two numbers from 🧠 Think.

**Design.** Unit: one explainer link A → B where both papers have arXiv ids. Variable: link direction by publication year (backward, same-year, forward, as Part 2 labels them). Measurement: is B in A's reference list according to Semantic Scholar (one batch call for every library paper with an arXiv id)? Control for the index's own errors: for every link the index did *not* confirm, search the text of A's PDF in the library for B's title (`--pdf-check`, which needs `pdftotext`). Metric: share of links confirmed, with a Wilson 95% interval. The interval treats links as independent draws, which they are not (links cluster by explainer author and topic), so read it as a lower bound on uncertainty. Variance sources: the library's contents (it grows), the index's coverage, and the title-matching rule of the PDF check.

**Command (§P5.4):** `.venv/bin/python code/research/phd/cite_tool.py graph 1706.03762 --library --pdf-check` → `work/phd/cite_graph.md` (network/cache + PDFs required). **[run here]:**

```text
103 of 106 arXiv papers in the library have reference lists in the index.

| explainer link direction | links checked | in the source's reference list | share | Wilson 95% |
|---|---:|---:|---:|---|
| backward | 133 | 112 | 0.8421 | 0.7707–0.8943 |
| same-year | 71 | 35 | 0.493 | 0.38–0.6066 |
| forward | 126 | 1 | 0.0079 | 0.0014–0.0436 |

Real within-library citation pairs: 670; with an explainer link: 148.

Unconfirmed links checked against the source PDF's text (target title found = the index missed a real citation):

| direction | unconfirmed | PDFs searched | title found in PDF |
|---|---:|---:|---:|
| backward | 21 | 21 | 1 |
| same-year | 36 | 35 | 0 |
```

The run read 134 explainers (SHA-256 prefix `ef81e5ae0e0f` in `cite_graph.json`); the library grows, so record yours. (It now holds 157; this measurement was not rerun.)

**Results table template** for your log:

| direction | links | confirmed | share | Wilson 95% | unconfirmed found in PDF | my prediction |
|---|---:|---:|---:|---|---:|---:|
| backward | | | | | | |
| same-year | | | | | | |
| forward | | | | | — | |

**Analysis questions.**

1. 84% of backward links are real citations, and the PDF check found only 1 of the 21 unconfirmed ones in the source text (`guo_deepseek_r1_2501.12948 → deepseek_v3_2412.19437`). What are the other 20? Open three and decide whether each explainer link is a "related" link, a link to a later version of an idea, or a citation the PDF check missed because the reference used a different title.
2. Half the same-year links are not citations. Why would two papers from the same year link without citing? (Concurrent work, §P5.7.)
3. The one confirmed forward link is Leviathan et al. → Chen et al. What does it tell you about citing a paper's reference list without naming its version?
4. 670 real within-library citation pairs exist and 148 of them carry an explainer link. What does that ratio say about using the explainer map (Part 2) as a substitute for backward search?
5. Of the 54 library papers whose reference lists contain the Transformer paper, only 2 explainers link to it (a line in `cite_graph.md`). Which is the better map of influence?

**What would change my mind.** Had the PDF check found most unconfirmed backward links in the source texts, the 84% would mostly measure index failure and the true share would be higher. It found 1 of 21. A forward share above a few percent in your library calls for checking later versions before concluding anything.

## P5.5 Reference management: a bibliography you can regenerate

> **Mental model**
>
> ```text
> sources.txt (identifiers + hand-verified overrides)
>      │ cite_tool.py resolve      ─► cite_cache.json (records, dated)
>      │ cite_tool.py bib          ─► references.bib (stable keys, one entry per work)
>      ▼ LaTeX/Pandoc cites keys   ─► audit before submission
> ```
>
> **Model:** The bibliography is a build artefact. The source of truth is a list of identifiers plus the few facts you verified by hand.
> **Misconception replaced:** "A .bib file is a document I curate by pasting entries into it."
> **Do now:** Create `work/phd/sources.txt` with five identifiers and build a `.bib` from it.

**BibTeX in one paragraph.** A **BibTeX** file is a list of entries, each with a type (`@article`, `@inproceedings`, `@misc`, …), a **citation key** your manuscript uses (`\cite{vaswani2017attention}` in LaTeX, `[@vaswani2017attention]` in Pandoc Markdown) and fields. **biblatex** reads the same files with more types and fields. **[from docs]** In biblatex, `eprint` is "The electronic identifier of an online publication", arXiv entries use `eprinttype = {arxiv}` and `eprintclass`, "archiveprefix is treated as an alias for eprinttype", and `urldate` is "The access date of the address specified in the url field" ([biblatex manual](https://mirrors.ctan.org/macros/latex/contrib/biblatex/doc/biblatex.pdf)). Chapter 52 shows one checked entry ([§52.4](52_your_research_project.md#524-do-the-literature-review-as-an-adversarial-search)); this section makes the whole file reproducible.

**Keys.** A key must be unique, stable and readable. `cite_tool.py` uses first author's family name + year of the **first public version** + first significant title word (`vaswani2017attention`, `devlin2018bert`), so the key survives later publication; collisions get `a`, `b` suffixes. **[from docs]** Better BibTeX for Zotero also generates keys "in a deterministic way" and changes to its pattern "only affect items created/changed after you changed the pattern" ([Better BibTeX](https://retorque.re/zotero-better-bibtex/citing/)).

### The preprint–published duplicate

A common bibliography defect is two entries for one work: its preprint and published paper, cited under different keys. `bib` merges records that share an arXiv id and its published DOI, or the same normalised title and first author, prefers the published fields and keeps the `eprint`. **[run here]**:

```bash
.venv/bin/python code/research/phd/cite_tool.py --offline \
    --cache runs/research/reference/phd/part5/cite_cache.json \
    bib 2401.07851v1 10.18653/v1/2024.findings-acl.456 --out -
```

```text
note: merged doi:10.18653/v1/2024.findings-acl.456 into arxiv:2401.07851 (same work)
% Generated by code/research/phd/cite_tool.py bib on 2026-10-06 from 2 records -> 1 entries after dedupe.
% Each entry's first comment line lists the identifiers it resolves from.

% arxiv:2401.07851, doi:10.18653/v1/2024.findings-acl.456
@inproceedings{xia2024unlocking,
  title = {Unlocking Efficiency in Large Language Model Inference: A Comprehensive Survey of Speculative Decoding},
  author = {Xia, Heming and Yang, Zhe and Dong, Qingxiu and Wang, Peiyi and Li, Yongqi and Ge, Tao and Liu, Tianyu and Li, Wenjie and Sui, Zhifang},
  year = {2024},
  booktitle = {Findings of the Association for Computational Linguistics ACL 2024},
  pages = {7655--7671},
  doi = {10.18653/v1/2024.findings-acl.456},
  eprint = {2401.07851},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL},
  url = {https://arxiv.org/abs/2401.07851v1},
  note = {arXiv version v1 consulted},
}
```

One entry retains both identifiers and the version read. Both cached versions date to 2024. When years differ, the published year belongs in `year`, while the key remains stable.

### Metadata disagrees with itself

Every index makes errors, and some errors are systematic. Three found while building this part's bibliography:

- **Semantic Scholar's `year` is the paper's first year, not the venue's.** **[run here]** over the reference cache: of 14 arXiv papers with both a Semantic Scholar record and a Crossref-registered published version, the two years agree for 9.

```bash
.venv/bin/python - <<'EOF'
import json
c = json.load(open("runs/research/reference/phd/part5/cite_cache.json"))["records"]
rows = []
for r in c.values():
    d = c.get("doi:" + str(r.get("published_doi")))
    s2 = (r.get("s2") or {}).get("year")
    if r["kind"] == "arxiv" and s2 and d and d.get("crossref_type") in ("journal-article", "proceedings-article"):
        rows.append((r["arxiv"], r["year"], s2, d["year"]))
print(f"pairs: {len(rows)}; S2 year == published year: {sum(s == p for *_, s, p in rows)}")
for aid, a, s, p in sorted(rows):
    if s != p:
        print(f"  {aid}: arXiv v1 {a}, S2 {s}, Crossref {p}")
EOF
```

```text
pairs: 14; S2 year == published year: 9
  1709.06560: arXiv v1 2017, S2 2017, Crossref 2018
  1803.09010: arXiv v1 2018, S2 2018, Crossref 2021
  1810.03993: arXiv v1 2018, S2 2018, Crossref 2019
  2107.06499: arXiv v1 2021, S2 2021, Crossref 2022
  cond-mat/0212043: arXiv v1 2002, S2 2002, Crossref 2024
```

  Pairing Semantic Scholar's venue name with its year would have put Datasheets for Datasets in a 2018 Communications of the ACM (Crossref: 2021). The tool therefore never emits a venue from Semantic Scholar alone: such a paper stays an `@misc` preprint with a note "venue and year not verified" until you check the proceedings page and record the result in `sources.txt` (below).
- **Crossref can be wrong too.** The last row: Simkin and Roychowdhury's paper appeared in *Complex Systems* volume 14 (the arXiv journal reference says "Complex Syst. 14 (2003) 269-274"), but its Crossref record, registered in 2024, gives 2024 as the publication date. A DOI deposited long after publication can carry the deposit date.
- **Author-supplied fields are unchecked.** Hirsch's arXiv record carries the journal reference `Proc.Nat.Acad.Sci.46:16569,2005`; Crossref gives volume 102, issue 46. The author typed the issue where the volume goes.

The rule that follows: identifiers come from registries; venue, year and pages come from the venue's own page when the registries disagree or are silent; you record what you checked.

### `sources.txt`, overrides and the reproducible `.bib`

`sources.txt` lists one identifier per line, with `#` comments, and an optional `| field=value; …` part for facts you verified by hand. From the author's file (`sources.txt` (local/historical artifact omitted)):

```text
2211.17192 | booktitle=Proceedings of the 40th International Conference on Machine Learning; year=2023; volume=202; pages=19274-19286; publisher=PMLR; verified=https://proceedings.mlr.press/v202/leviathan23a.html
2401.07851                     # Xia et al.: survey of speculative decoding (arXiv record)
10.18653/v1/2024.findings-acl.456   # ... and its published version: Findings of ACL 2024 (merged into one entry)
```

Semantic Scholar reported Leviathan et al. at ICML with the year 2022; the PMLR page says volume 202, 2023, so the override records 2023 and the URL that says so. The survey's DOI shows "Findings of the Association for Computational Linguistics ACL 2024", where Semantic Scholar's venue field said "Annual Meeting of the Association for Computational Linguistics", a different track. **[run here]**:

```bash
.venv/bin/python code/research/phd/cite_tool.py resolve --from work/phd/sources.txt
.venv/bin/python code/research/phd/cite_tool.py bib      # reads sources.txt, writes work/phd/references.bib
```

For the author's file the second command printed eight `note: merged doi:… into arxiv:… (same work)` lines and then:

```text
wrote work/phd/references.bib: 24 entries from 27 identifiers (8 merge notes, 0 unresolved)
```

27 identifiers, 24 works, 8 published versions merged into their preprints (five fetched automatically from arXiv or Semantic Scholar DOIs, three listed by hand). The result is `references.bib` (local/historical artifact omitted). Rebuilding it offline from the cache reproduces it byte for byte apart from the date line; a test checks that.

**Reference managers.** **[from docs]** Zotero can "Add Item by Identifier" for "ISBN, DOI, PubMed ID, arXiv ID, or ADS Bibcode" ([Zotero](https://www.zotero.org/support/adding_items_to_zotero)) and "uses the the [sic] title, DOI, and ISBN fields to determine duplicates" ([duplicates](https://www.zotero.org/support/duplicate_detection)); JabRef can "Fetch complete bibliographic information based on identifiers such as ISBN, DOI, PubMed-ID and arXiv-ID" ([JabRef](https://docs.jabref.org/)). Whether either merges a preprint with its differently dated published version is untested here (unverified); try it on your library. If you export from one, run `cite_tool.py resolve --bib references.bib` once, then `audit`.

## P5.6 Citing software, data and models

> **Mental model**
>
> ```text
> number in your table ◄── code @ release tag / version DOI
>                       ◄── model @ full commit hash
>                       ◄── dataset @ revision + licence + datasheet
> "we used vLLM and Qwen" names a moving target; a hash names a thing
> ```
>
> **Model:** Every artefact that produced a number is a source and is cited at the version that produced it.
> **Misconception replaced:** "Software and models are tools, not citations."
> **Do now:** For the last result you logged, write the version or commit of every package, model and dataset involved.

**Why.** **[from docs]** The FORCE11 Software Citation Principles: "Software should be considered a legitimate and citable product of research", and citations "should facilitate identification of, and access to, the specific version of software that was used" ([FORCE11 copy of Smith, Katz & Niemeyer 2016](https://force11.org/info/software-citation-principles-published-2016/); the paper is *PeerJ Computer Science* 2:e86, [doi:10.7717/peerj-cs.86](https://doi.org/10.7717/peerj-cs.86), whose site refused scripted fetches). The NeurIPS checklist asks whether you "cite the creators and respect the license" of existing assets and says "Remember to state which version of the asset you're using" ([checklist](https://neurips.cc/public/guides/PaperChecklist)). Release norms for your own artefacts: Part 3 [§P3.11](00_phd_research_3_phd_research_in_ai.md#p311-open-source-and-artifact-norms).

**Software.** Three mechanisms, in order of preference:

1. **The authors' requested citation.** **[from docs]** A `CITATION.cff` file at a repository's root lets owners say "how you would like them to cite your work"; GitHub then shows a "Cite this repository" link and notes the result is "a software citation (that is, @software type in BibTeX rather than @article)" ([GitHub docs](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-citation-files)). Some projects ask for a paper instead: scikit-learn asks for "Scikit-learn: Machine Learning in Python, Pedregosa et al., JMLR 12, pp. 2825-2830, 2011" ([scikit-learn](https://scikit-learn.org/stable/about.html#citing-scikit-learn)). Do both when you used a specific release: the paper for the method, the release for the code.
2. **A version DOI.** **[from docs]** With Zenodo's GitHub integration, "new releases from the repository will be automatically ingested and archived" ([Zenodo](https://help.zenodo.org/docs/github/enable-repository/)); on first publication Zenodo registers "a DOI representing the specific version of your record" and "a DOI representing all of the versions", which it calls "Version DOIs and Concept DOIs" ([Zenodo support](https://support.zenodo.org/help/en-gb/1-upload-deposit/97-what-is-doi-versioning)). Cite the version DOI for results; the concept DOI only for "this project in general". The author's bibliography cites lm-evaluation-harness v0.4.13 by its version DOI `10.5281/zenodo.22214970`, whose DataCite record names the concept DOI `10.5281/zenodo.5371628`. That record also shows why you check: all 30 creators had their full name in the family-name field, and several are GitHub handles. The `sources.txt` line therefore overrides the author list by hand.
3. **A release tag.** Without a DOI, cite the repository URL at the tag and the access date: `github:vllm-project/vllm@v0.31.0` resolves through the GitHub API to the release page and its date (2026-10-05).

**Entry types.** **[from docs]** In biblatex, `@software` is "Computer software. The standard styles will treat this entry type as an alias for @misc", and `@dataset` is "A data set or a similar collection of (mostly) raw data" with version, DOI and `urldate` among its fields ([biblatex manual](https://mirrors.ctan.org/macros/latex/contrib/biblatex/doc/biblatex.pdf)). `cite_tool.py bib --style biblatex` emits both; the default BibTeX style emits `@misc` with `version`, `howpublished` and an access note.

**Models.** A model name is not a version. **[from docs]** The Hugging Face Hub downloads "the latest version from the main branch" unless you pass a `revision`, and "When using the commit hash, it must be the full-length hash" ([download guide](https://huggingface.co/docs/huggingface_hub/guides/download)). Cite the repository at that hash: `hf:org/model@<hash>` becomes a `/tree/<hash>` URL with the revision in `howpublished`. Model cards may carry "The developers' preferred citation for this model. This is often a paper" ([annotated card](https://huggingface.co/docs/hub/model-card-annotated)); cite it too.

**Data.** Cite the dataset's version or revision, licence and documentation. **[from docs]** Gebru et al. "propose that every dataset be accompanied with a datasheet that documents its motivation, composition, collection process, recommended uses, and so on" ([arXiv 1803.09010](https://arxiv.org/abs/1803.09010)); Mitchell et al. recommend "that released models be accompanied by documentation detailing their performance characteristics" ([arXiv 1810.03993](https://arxiv.org/abs/1810.03993)). Chapter 55 covers both ([§55.6](55_safety_alignment_and_responsible_research.md#556-documentation-model-cards-datasheets-system-cards)) and licences ([§55.5](55_safety_alignment_and_responsible_research.md#555-responsible-data-licences-consent-pii-and-memorization)).

**Web pages.** Record `urldate`, and archive any page your argument depends on. COPE's pages refused this part's fetches, so its citations here use Internet Archive copies.

## P5.7 Citation ethics and norms

> **Mental model**
>
> ```text
> credit owed:   words (quote) · ideas (cite) · your own earlier text (disclose) · code/data (version)
> credit abused: cartels · coercion · padding · honorary authorship · invented references
> ```
>
> **Model:** Citation is how a field pays for ideas. Withholding payment is plagiarism; counterfeiting it is manipulation; both are documented and enforced.
> **Misconception replaced:** "Ethics is about not copying text; citations are a formality."
> **Do now:** Find the closest competing paper to your project and write one sentence describing it that its authors would sign.

**Plagiarism and self-plagiarism.** Part 2 gives ORI's definition: plagiarism is "the appropriation of another person's ideas, processes, results, or words without giving appropriate credit" ([§P2.9](00_phd_research_2_the_craft_of_doctoral_research.md#p29-research-ethics-definitions-people-and-data)). "Ideas" matters: paraphrasing an argument without citing it is plagiarism even if no sentence matches. **[from docs]** ORI's guide defines self-plagiarism as reusing "previously disseminated content" and passing it off "as a "new" product without letting the reader know that this material has appeared previously" ([ORI](https://ori.hhs.gov/plagiarism-13)), and notes "Self-Plagiarism is NOT considered research misconduct in accordance to 42 CFR 93" ([guide](https://ori.hhs.gov/avoiding-plagiarism-self-plagiarism-and-other-questionable-writing-practices-guide-ethical-writing)). Not misconduct under that regulation; still grounds for desk rejection under dual-submission rules. A blog post that becomes a workshop paper and then a conference paper is normal in ML if each version says where the earlier one appeared and the venue's archival rules allow it (Part 3 §P3.1).

**Citing competitors fairly.** Cite the closest work even when it weakens your novelty, describe it at its strongest, and do not cite only your own group (my summary of reviewing practice; Part 3 [§P3.5](00_phd_research_3_phd_research_in_ai.md#p35-what-reviewers-actually-check)). Venues limit what reviewers can demand for recent work. **[from docs]** ICLR 2026: "We consider papers contemporaneous if they are published within the last two months" and "authors are not required to compare to papers solely on arXiv" ([reviewer guide](https://iclr.cc/Conferences/2026/ReviewerGuide)); NeurIPS 2026: papers "that appeared online after March 1st, 2026 will generally be considered "contemporaneous"" ([handbook](https://neurips.cc/Conferences/2026/MainTrackHandbook)); ICML 2026 uses two months before the deadline ([instructions](https://icml.cc/Conferences/2026/ReviewerInstructions)), where ICML 2025 used four ([2025](https://icml.cc/Conferences/2025/ReviewerInstructions)). "Not required" is not "should not": one sentence acknowledging concurrent work costs nothing, and it is what many of §P5.4's same-year links record.

**Citation manipulation.** **[from docs]** COPE defines "coercive citation manipulation" as citation "made a condition for having an article accepted in a journal", and a "citation manipulation cartel" as journals collaborating "to boost the impact factor of the respective journals by mutually increasing citations"; it also lists "Excessive citation of an author's research by the author" as a means of increasing citations (2019; [archived copy](https://web.archive.org/web/20230120132256/https://publicationethics.org/citation-manipulation-discussion-document)). These are measured. **[from docs]** Wilhite and Fong analysed "6672 responses" from researchers in economics, sociology, psychology and business; "86% of our respondents view coercion as inappropriate" yet "the majority (57%) still say they would add superfluous citations" (Science 335:542–543, 2012; [PDF copy](https://glaserr.missouri.edu/vitpub/teaching/3700s12/Science_Coercive_Citations_542.full.pdf)). Retraction Watch reported that in June 2025 "Twenty journals lost their impact factors … for excessive self-citation and citation stacking" ([Retraction Watch](https://retractionwatch.com/2025/06/18/clarivate-impact-factor-suppression-list-2025-self-citation-stacking/); Clarivate's pages did not load). In ML, a reviewer who asks you to cite the reviewer's own papers is the same pattern; tell the area chair rather than comply (my advice).

**The Matthew effect.** **[from docs]** Merton (1968): it "may serve to heighten the visibility of contributions to science by scientists of acknowledged standing and to reduce the visibility of contributions by authors who are less well known" (Science 159:56–63; [Crossref record](https://api.crossref.org/works/10.1126/science.159.3810.56)). Ranking search results by citations amplifies it. So: when two papers made the same contribution, cite both, including the less famous earlier one; and make your own work findable (Part 4 §P4.6).

**Honorary and ghost authorship.** Authorship is a citation of a person; Part 2 gives the criteria ([§P2.8](00_phd_research_2_the_craft_of_doctoral_research.md#p28-collaboration-and-authorship)). An **honorary** (guest, gift) author is listed without meeting them; a **ghost** author meets them and is not listed. **[from docs]** ICMJE: "all who meet the four criteria should be identified as authors", and "Chatbots (such as ChatGPT) should not be listed as authors because they cannot be responsible for the accuracy, integrity, and originality of the work" ([ICMJE](https://www.icmje.org/recommendations/browse/roles-and-responsibilities/defining-the-role-of-authors-and-contributors.html)).

### AI-generated text and invented references

Language models produce plausible references that do not exist, or real identifiers attached to the wrong paper. Venues now treat this as the author's misconduct, not the tool's. **[from docs]**

- NeurIPS 2025: "authors are responsible for the entire content of the paper, including all text, figures, and references"; unacceptable is "using references generated by an LLM without conducting the due diligence to verify correctness, existence and appropriateness" ([policy](https://neurips.cc/Conferences/2025/LLM)). NeurIPS 2026 adds: "There have been many cases of hallucinated citations in literature review, which violates the NeurIPS Code of Conduct" ([handbook](https://neurips.cc/Conferences/2026/MainTrackHandbook)).
- ICLR 2026: "Any use of an LLM must be disclosed"; an LLM-produced "substantial falsehood, instance of plagiarism, or misrepresentation" is "a Code of Ethics violation on the part of the paper's authors" ([policy](https://blog.iclr.cc/2025/08/26/policies-on-large-language-model-usage-at-iclr-2026/)), and papers with "hallucinated references" are desk-rejected ([November 2025](https://blog.iclr.cc/2025/11/19/iclr-2026-response-to-llm-generated-papers-and-reviews/)).
- ICML 2026: "authors must take full responsibility for all content in their paper, including any content generated by AI tools" ([call for papers](https://icml.cc/Conferences/2026/CallForPapers)).

Third-party counts differ by source. GPTZero reported "50 submissions included at least one obvious hallucitation" after scanning "300 out of 20,000" ICLR 2026 submissions ([GPTZero](https://gptzero.me/news/iclr-2026/)) and "100 Hallucinated Citations … Across 53 NeurIPS Papers" among "4841 of the 5290 papers accepted" at NeurIPS 2025 ([GPTZero](https://gptzero.me/news/neurips/)); The Decoder counted "51 scientific papers" ([The Decoder](https://the-decoder.com/over-100-fake-citations-slip-through-peer-review-at-top-ai-conference/)). These are detector-company and press counts, not audited statistics. ACL's policy page returned 404 (unverified).

What an invented reference looks like to a tool. The author's demo bibliography (local/historical artifact omitted) holds four entries of the kinds an unchecked draft produces: one sound entry, one plausible title attached to a real arXiv id, one plausible title with no identifier, and one retracted paper cited as support. **[run here]**:

```bash
mkdir -p work/phd
cp -n runs/research/reference/phd/part5/demo_draft.md work/phd/demo_draft.md
cp -n runs/research/reference/phd/part5/demo_invented.bib work/phd/demo_invented.bib
.venv/bin/python code/research/phd/cite_tool.py --offline \
    --cache runs/research/reference/phd/part5/cite_cache.json \
    audit work/phd/demo_draft.md \
    --bib work/phd/demo_invented.bib --out work/phd/demo_audit.md --strict; echo "exit $?"
```

```text
wrote work/phd/demo_audit.md: 0 identifiers, 5 keys, 0 works; unresolved 2, mismatch 1, duplicates 0, drift 0, unpinned 0, retracted 2, unused 0
exit 1
```

From the report (local/historical artifact omitted):

```text
- demo_draft.md:5 key `kaplan2020scaling` is not in demo_invented.bib
- bib `chen2021seedvar` has no identifier (eprint, doi or url) to resolve
- bib `smith2023screens`: title "Learning-Rate Screens Mislead Small Transformers" but arxiv:2306.12345 is "The Effect of Noise on the Emergence of Continuous Norms and its Evolu" (similarity 0.21): wrong identifier or invented reference
- bib `wakefield1998ileal`: RETRACTED
- bib `wakefield1998ileal`: corrected
```

The mismatch line is the signature to look for: a real identifier, so a link checker passes it, attached to a title that belongs to nothing. Only resolving the identifier and comparing titles catches it.

## P5.8 Citation metrics and their misuse

> **Mental model**
>
> ```text
> count  ──normalise by field, year, type──► comparable within a field, never across
> metric ──used as a target──► gamed (Goodhart)        read the work; count only to triage
> ```
>
> **Model:** A citation count measures attention in one index over one window. It is evidence about visibility, weak evidence about influence, and almost no evidence about correctness.
> **Misconception replaced:** "A high h-index means good research."
> **Do now:** Compute your h-index by hand from a list of counts, then write one sentence on what it cannot tell a reader.

**Definitions.** **[from docs]** Hirsch defined "$h$, defined as the number of papers with citation number higher or equal to $h$" ([arXiv physics/0508025](https://arxiv.org/abs/physics/0508025)); Google Scholar's h5-index is the h-index "of only those of its articles that were published in the last five complete calendar years" ([Scholar Metrics](https://scholar.google.com/intl/en/scholar/metrics.html)). The **Journal Impact Factor** is "a ratio between citations and recent citable items published", counting "current year citations to the source items published in that journal during the previous two years" ([Clarivate](https://clarivate.com/academia-government/essays/impact-factor/)).

A worked example with two hypothetical records. **[run here]**:

```bash
.venv/bin/python - <<'EOF'
import statistics as st
a = [41, 23, 9, 9, 6, 3, 2, 1, 0, 0]          # researcher A: ten papers, citation counts (hypothetical)
b = [400, 2, 1, 1, 0, 0]                      # researcher B: one hit, five quiet papers (hypothetical)
def h_index(c):
    return sum(1 for i, x in enumerate(sorted(c, reverse=True), 1) if x >= i)
for name, c in (("A", a), ("B", b)):
    print(f"{name}: papers {len(c)}, total {sum(c)}, mean {st.mean(c):.1f}, median {st.median(c)}, h {h_index(c)}")
print("A's top paper, field mean 12.0 ->", round(41 / 12.0, 2), "| same count, field mean 85.0 ->", round(41 / 85.0, 2))
EOF
```

```text
A: papers 10, total 94, mean 9.4, median 4.5, h 5
B: papers 6, total 404, mean 67.3, median 1.0, h 2
A's top paper, field mean 12.0 -> 3.42 | same count, field mean 85.0 -> 0.48
```

B has four times A's citations and less than half A's h-index; B's mean says a typical paper gets 67 citations, the median says one. Each summary answers a different question. **Field normalisation** divides a count by the mean count of papers of the same field, year and type: 41 citations is 3.42 times the norm in a field averaging 12 and half the norm in one averaging 85, so raw counts do not compare across fields. Counts also depend on the index and the date: the Transformer's 195,467 is Semantic Scholar's number on 2026-10-06.

**The documented consensus on use.** **[from docs]**

- DORA (San Francisco Declaration on Research Assessment, from a meeting on "December 16, 2012"), general recommendation: "Do not use journal-based metrics, such as Journal Impact Factors, as a surrogate measure of the quality of individual research articles, to assess an individual scientist's contributions, or in hiring, promotion, or funding decisions" ([DORA](https://sfdora.org/read/)).
- The Leiden Manifesto (Hicks, Wouters, Waltman, de Rijcke, Rafols, Nature 520:429–431, 2015; [site](http://www.leidenmanifesto.org/)) gives ten principles, among them "1. Quantitative evaluation should support qualitative, expert assessment", "6. Account for variation by field in publication and citation practices", "8. Avoid misplaced concreteness and false precision" and "9. Recognize the systemic effects of assessment and indicators" (principle titles from a [secondary copy](https://researchimpact.ca/archived/the-leiden-manifesto-for-research-metrics/); the Nature text is paywalled).
- **Goodhart's law**, in the wording usually attributed to Marilyn Strathern (1997, European Review 5(3):305–321): "When a measure becomes a target, it ceases to be a good measure." The record is confirmed via Crossref; the sentence only via [Wikipedia's quotation](https://en.wikipedia.org/wiki/Goodhart%27s_law), not Strathern's text (unverified against the original). §P5.7's manipulation evidence is the law at work.

**What hiring committees actually read.** **[from docs]** The Computing Research Association's memo (adopted February 2015): "Sheer numbers of publications (or derivative bibliometrics) should not be a primary basis for hiring or promotion"; "Evaluate candidates on the basis of the contributions in their top one or two publications" ([CRA](https://cra.org/resources/best-practice-memos/incentivizing-quality-and-impact-evaluating-scholarship-in-hiring-tenure-and-promotion/)). Labs state their criteria in job postings (Part 3 [§P3.14](00_phd_research_3_phd_research_in_ai.md#p314-do-i-need-a-phd-for-a-top-lab); Part 4 [§P4.11](00_phd_research_4_a_self_directed_phd.md#p411-the-portfolio-and-how-labs-read-it)). The common thread **(my reading)**: someone opens your best one or two pieces of work and checks whether the claims hold. A related-work section that misdescribes the nearest paper, or one preprint cited three ways, tells an expert more about you than your count does.

## P5.9 Writing a related-work section

> **Mental model**
>
> ```text
> question ─► taxonomy (3–5 groups, each = a question prior work answers)
>          ─► one paragraph per group: established · how papers differ · boundary · our relation
>          ─► gap sentence = what no group answers = your contribution
> ```
>
> **Model:** A related-work section is an argument that your question is open and worth answering, built from groups of prior work, not a list of papers.
> **Misconception replaced:** "Related work shows I have read a lot; one sentence per paper."
> **Do now:** Write the taxonomy table for your project before writing any prose.

**What actually happens, step by step.** Start from the research question (Part 2 §P2.1) and the candidates from your search log and graph (§P5.4). Group them by the question each answers, not by venue or year; three to five groups suit a conference paper (my estimate). Each group gets one paragraph in four moves: what it established, with its strongest result stated precisely; how its papers differ; the boundary of what they show; how your work relates (extends, tests, contradicts, applies). End on the gap. Chapter 54 covers the prose ([§54.6](54_communicating_like_a_researcher.md#546-writing-for-other-researchers)), Chapter 50 the note it goes into ([§50.4](50_producing_public_work.md#504-the-arxiv-note-or-workshop-paper-make-an-argument-not-a-costume)).

**The taxonomy for this reader's thesis.** Part 4's worked thesis has three projects: learning-rate decisions under seed variance (P1), speculative decoding on the Spark (P2), evaluation protocol and ranking reversals (P3). From the author's `related_work.md` (local/historical artifact omitted):

| group | the question it answers | what it leaves open |
|---|---|---|
| Variance in reported comparisons | How much do seeds, data order and tuning move a reported result? | how often a paired learning-rate decision at 10M parameters reverses |
| Decisions from small proxies | Can small runs choose settings for larger ones? | the seed variance of the small-run decision itself |
| Speculative decoding | When does drafting and verifying tokens speed up decoding? | session-to-session stability on a unified-memory workstation |
| Evaluation protocol | How much do judge order, prompt format and scoring change a ranking? | protocol-induced reversals compared with item-resampling reversals |

The draft merges the first two groups into one paragraph because P1 needs both; every claim was checked against the abstract of the version cited, as the file's verification log records row by row (before submission, each row needs the full text and a locator). Its third paragraph, with Pandoc keys from the reference `references.bib` (local/historical artifact omitted):

> **Evaluation protocol as a source of ranking changes.** Using a strong language model as a judge reaches over 80% agreement with human preferences in one study, which also documents position, verbosity and self-enhancement biases [@zheng2023judging]. Position bias alone can decide a comparison: with ChatGPT as the evaluator, changing the order in which responses appear let Vicuna-13B beat ChatGPT on 66 of 80 tested queries [@wang2023large]. Format and scoring choices matter as much as judges. Meaning-preserving changes to prompt formatting produced differences of up to 76 accuracy points for LLaMA-2-13B in few-shot settings, leading the authors to recommend reporting a range across formats [@sclar2023quantifying]; minor perturbations to multiple-choice benchmarks, such as the order of choices or the method of answer selection, moved leaderboard rankings by up to 8 positions [@alzahrani2024benchmarks]. Variance across training seeds has also been estimated for many benchmarks [@madaan2024quantifying], and the maintainers of a widely used evaluation harness have codified lessons for reproducible evaluation [@biderman2024lessons]; we pin that harness at release v0.4.13 [@lmeval2026]. What these studies do not provide is a comparison, for small models served locally, between the ranking reversals caused by pre-registered protocol changes and those caused by resampling items under a fixed protocol. Our third project measures both and releases the evaluation with documentation in the form of a datasheet [@gebru2018datasheets].

Notice what the paragraph does. Every number is the source's own, with its scope ("for LLaMA-2-13B in few-shot settings", "in one study"). Contrasting work is described at its strongest (judges reach 80% agreement *and* have biases). The software is cited at its version in the sentence it supports. It ends on what is missing, and the missing thing is one project. "What these studies do not provide" is scoped by the search log; the first paragraph says "none that we found" for the same reason. "X et al. also studied Y" with nothing after it does none of this.

**Build it with Pandoc.** The draft cites keys the way Pandoc's citeproc expects, so it renders with the bibliography (Pandoc is not installed on this machine; command not run here; (unverified)):

```bash
pandoc work/phd/related_work.md --citeproc --bibliography work/phd/references.bib -o work/phd/related_work.html
```

## P5.10 Auditing your citations before submission

> **Mental model**
>
> ```text
> draft + .bib ──audit──► unresolved · title mismatch · duplicates · version drift · unpinned · retracted · unused
>      fix the machine-checkable classes first; then the checklist's by-hand classes (claims, fairness)
> ```
>
> **Model:** A citation audit is the reproducibility check for your references: run it on every draft, keep the report with the submission.
> **Misconception replaced:** "If it compiles without `?` marks, the bibliography is fine."
> **Do now:** Run `audit` on the last document you wrote that contains links to papers.

**The checklist.** [`templates/citation_audit_checklist.md`](../code/research/phd/templates/citation_audit_checklist.md) has five blocks: A, every citation resolves; B, versions and dates; C, software, data and models; D, claims match sources (§P5.1's procedure, the expensive part); E, fairness and norms (§P5.7). The tool covers A and most of B; C–E are yours.

**What `audit` checks.** It reads Markdown or LaTeX, finds citation keys (`\cite{…}`, `\citep{…}`, `[@key]`), arXiv ids and URLs, DOIs and explainer links, resolves them through the cache, and with `--bib` checks every entry. Seven classes: **unresolved**, **title mismatch**, **duplicates**, **version drift** (an old pinned version, two versions in one document, a year matching no version), **unpinned** (an unversioned link to a multi-version paper), **retracted** and **unused**. `--strict` exits 1 on unresolved, mismatch, duplicates or retractions, so it can gate a build. Output defaults to `work/phd/cite_audit.md` and never goes under `runs/`.

**An audit of an existing chapter.** Chapter 55 links papers as plain arXiv URLs and explainer links, as most chapters here do. **[run here]**:

```bash
.venv/bin/python code/research/phd/cite_tool.py audit tutorial/55_safety_alignment_and_responsible_research.md
```

```text
wrote work/phd/cite_audit.md: 43 identifiers, 0 keys, 28 works; unresolved 0, mismatch 0, duplicates 0, drift 0, unpinned 22, retracted 0, unused 0
```

From the report (local/historical artifact omitted): every identifier resolves, there are no duplicates or retractions, and 22 of the 28 works are unpinned multi-version preprints, for example:

```text
- 55_safety_alignment_and_responsible_research.md:79 `arxiv.org/abs/2105.14111` has no version; it now resolves to v7 (updated 2023-01-09); pin the version you read
- 55_safety_alignment_and_responsible_research.md:300 `arxiv.org/abs/1803.09010` has no version; it now resolves to v8 (updated 2021-12-01); pin the version you read
```

and 17 notes: 6 Crossref-registered published versions that could replace the preprint (DPO and InstructGPT at NeurIPS, Datasheets in Communications of the ACM, and others) and 11 venues reported only by Semantic Scholar. A tutorial chapter may link the latest text on purpose; in a paper, each unpinned link is a sentence whose support may have changed since you read it. The audit does not decide; it lists every decision you have not made yet.

**Your own draft.** The author's related-work draft against its bibliography, **[run here]**. The command is written for your files in `work/phd/`. To replay the author's run before you have a draft, put `--cache runs/research/reference/phd/part5/cite_cache.json` after `--offline` and point `audit` and `--bib` at `runs/research/reference/phd/part5/related_work.md` and `runs/research/reference/phd/part5/references.bib`; keep `--out` under `work/phd/`. That replay prints the same counts:

```bash
.venv/bin/python code/research/phd/cite_tool.py --offline audit work/phd/related_work.md \
    --bib work/phd/references.bib --out work/phd/related_work_audit.md --strict; echo "exit $?"
```

```text
wrote work/phd/related_work_audit.md: 0 identifiers, 42 keys, 0 works; unresolved 0, mismatch 0, duplicates 0, drift 0, unpinned 0, retracted 0, unused 0
exit 0
```

with six notes: four preprints whose Semantic-Scholar venue is not yet verified, and two venue years (Leviathan et al. 2023, Wang et al. 2024) that differ from the first arXiv year, correctly, since one was checked on the PMLR page and the other comes from the ACL Anthology DOI. Clearing the four is the next task.

### 🛠 Build: the artefact

Your artefact is a verified bibliography and a related-work draft for your own project, under `work/phd/` (your directory; the reference stays untouched):

```bash
cp code/research/phd/templates/related_work.md work/phd/related_work.md
cp code/research/phd/templates/citation_audit_checklist.md work/phd/citation_audit_checklist.md
$EDITOR work/phd/sources.txt         # >= 15 identifiers: papers, plus the software, models and data you use
.venv/bin/python code/research/phd/cite_tool.py resolve --from work/phd/sources.txt
.venv/bin/python code/research/phd/cite_tool.py bib
# verify venues on proceedings pages; add "| booktitle=...; year=...; verified=URL" lines; rerun bib
# write the taxonomy, three paragraphs and the verification log in related_work.md
.venv/bin/python code/research/phd/cite_tool.py audit work/phd/related_work.md --bib work/phd/references.bib --strict
.venv/bin/python code/research/phd/cite_tool.py check
```

**Done when** `cite_tool.py check` prints two `PASS` lines and exits 0. It requires `work/phd/references.bib` with at least 15 entries, each naming an identifier (eprint, DOI or URL) that is in `work/phd/cite_cache.json` and whose title matches the cached record; and `work/phd/related_work.md` with at least 3 prose paragraphs of 40 or more words, at least 8 distinct citation keys, every key present in your `.bib`, no template placeholder, and less than half of its five-word phrases shared with the author's draft. It fails on a fresh clone, because none of those files exist.

**[run here]** On a fresh copy of the repository (this part's files, no `work/phd/`):

```text
FAIL  missing work/phd/references.bib
FAIL  missing work/phd/related_work.md
FAIL  missing work/phd/cite_cache.json
```

After a simulated reader wrote a `sources.txt` of their own (18 identifiers for an evaluation project), resolved it online, built the `.bib`, and wrote three paragraphs in their own words:

```text
PASS  references.bib: 17 entries, all resolve against work/phd/cite_cache.json
PASS  related_work.md: 3 paragraphs, 11 distinct citations, all in references.bib
```

(18 identifiers, 17 entries: the ACL DOI merged into its preprint.) With the author's draft copied over theirs (exit 1):

```text
FAIL  related_work.md cites keys not in references.bib: besiroglu2024chinchilla, cai2024medusa, chen2023accelerating, hoffmann2022training, kwon2023efficient, leviathan2022fast, li2024eagle, lmeval2026, melis2017state, nemotron35lightning, wortsman2023small, xia2024unlocking, yang2022tensor
FAIL  related_work.md: 100% of its 5-word phrases copy the author's reference draft; write your own
```

Add one line to `work/chapters/README.md` (local/historical artifact omitted): "phd: `sources.txt`, `references.bib`, `related_work.md`, `cite_audit.md`; done when `cite_tool.py check` exits 0." The tests **[run here]**:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/research/phd/test_phd_5.py -q -p no:cacheprovider
```

```text
.......................................                                  [100%]
39 passed in 0.13s
```

The tests never touch the network: API responses are canned fixtures, and a guard fails any test that tries to fetch.

### 🗣 Speak: explain it out loud

1. **2-minute script** (claim → why → evidence → caveat). Claim: "In this program's explainer library, about 84% of backward links are real citations and under 1% of forward links are; curated links are a usable but lossy map of the citation graph." Why: a reading list built from links inherits their errors. Evidence: 112 of 133 backward links confirmed in Semantic Scholar's reference lists (Wilson 95% 0.77–0.89), 1 of 126 forward links, and a PDF check that found 1 of 21 unconfirmed backward links in the source text. Caveat: one index, one library, links are not independent draws, and title matching in PDFs misses abbreviated references.
2. **Whiteboard, from memory.** Draw a seed paper with its references to the left and its citations to the right; mark a co-citation pair and a bibliographic-coupling pair; then draw the preprint → versions → published-version chain with the DOI, the arXiv DOI and the notices attached.
3. **Abstract (150 words, paper voice), about the measured result.** Model: "Literature maps built from curated 'related' links are often treated as citation graphs. We measured the overlap for a library of 134 paper explainers, 106 with arXiv identifiers. For each link between two arXiv papers we checked whether the target appears in the source paper's reference list as indexed by Semantic Scholar, and for unconfirmed links we searched the source PDF's text for the target's title. Of links pointing backward in time, 112 of 133 (84%, Wilson 95% interval 77–89%) were real citations; same-year links, 35 of 71 (49%); forward links, 1 of 126, explained by a later version of the source paper. The PDF search recovered 1 of 21 unconfirmed backward links, so index errors explain little of the gap. The library's links covered 148 of 670 real within-library citations. Curated links are a usable proxy for backward citation and a poor substitute for systematic backward search." Rewrite it with your numbers.
4. **Reviewer follow-up questions.**
   - "Why trust Semantic Scholar's reference lists at all?" *I do not trust them blindly: the PDF check is the control, and for the seed I compared the index's 41 references with the paper's 40.*
   - "Isn't checking every citation against the full text impractical?" *About ten minutes per claim, twenty claims in a related-work section: an afternoon, against finding the error in review.*
   - "If a tool verifies references, why does it matter whether an LLM drafted them?" *The tool checks that an identifier exists and matches a title, not that the paper says what my sentence says. Venues hold me responsible for that whatever wrote the first draft.*

### 📓 Act: the researcher's log

Add an entry to `work/phd/log.md` ([`research_log_template.md`](../code/research/research_log_template.md) format):

- **Date** (with timezone) · **Question:** how often is an explainer link a real citation? · **Prediction:** your two numbers from 🧠 Think · **Setup:** `cite_tool.py graph <seed> --library --pdf-check`, the library's SHA-256 prefix from `cite_graph.json`, the date · **Result:** the three shares with Wilson intervals and the PDF-check counts · **Surprise** · **Prediction score:** met / failed / unresolved · **Decision:** one change to how you build reading lists · **Next:** the first entry in your `sources.txt` whose venue you have not verified.

Open questions this part leaves: How far has $C \approx 6ND$ drifted from its source ([Kaplan explainer](../paper/explainers/kaplan_scaling_laws_2001.08361.md), Chapter 8.14)? Which of the Transformer paper's 40 references would you still read today ([Transformer explainer](../paper/explainers/attention_is_all_you_need_1706.03762.md), Chapter 21)? Do curated links behave differently when someone else writes them: rerun the experiment when the research-craft shelf (`paper/09_research_craft/`, when present) and the cited-in-lessons shelf (`paper/10_cited_in_chapters/`, when present) are complete, and compare. How many of your own unpinned links changed between the version you read and the latest ([speculative-decoding explainer](../paper/explainers/leviathan_speculative_decoding_2211.17192.md) for a two-version example)?

**Submit for critique.** Paste your log entry, abstract, results table and your three related-work paragraphs into Claude or Codex with [`critique_prompt.md`](../code/research/critique_prompt.md) and [`rubric.md`](../code/research/rubric.md); add the line "Also check every attributed claim in the paragraphs against the cited paper's abstract and list any sentence whose scope is wider than its source." Record the critique and your three-line response (agree / disagree with evidence / next step). Then send one paragraph to an author of the closest paper you cite, with one question about whether you described their work fairly.

## Troubleshooting and FAQ

| Symptom or question | Cause | What to do |
|---|---|---|
| `UNRESOLVED arXiv API: HTTP 429` | arXiv's limit is one request every three seconds, across all your machines | Wait a few minutes and rerun; the tool batches ids and resumes from the cache |
| `note: Semantic Scholar unreachable (HTTP 429 …)` | The unauthenticated pool is shared by everyone | Rerun later; `graph` falls back to explainer links; an API key goes in `S2_API_KEY` |
| A DOI resolves on doi.org but not in the tool | The DOI belongs to an agency other than Crossref or DataCite (e.g. mEDRA) | Use `curl -LH "Accept: application/x-bibtex" https://doi.org/<doi>` and add the entry by hand, with the DOI |
| `check`: `title does not match` | The identifier in your entry points at another paper, or you edited the title | Resolve the identifier and compare; if your title is right, the identifier is wrong |
| `check`: `is not in the cache` | You wrote or exported the entry without resolving it | `cite_tool.py resolve --bib work/phd/references.bib` (online) |
| `bib` gives `@misc` with "venue and year not verified" | Only Semantic Scholar reported a venue | Check the proceedings page, add `| booktitle=…; year=…; verified=URL` to the line in `sources.txt` |
| "May I cite a paper I only read the abstract of?" | — | In a draft, marked as such in the verification log; in a submission, read the relevant section first |
| "Must I cite arXiv-only papers?" | — | If they are the closest work, yes, and say they are preprints; reviewers cannot require comparisons inside the venue's contemporaneous window (§P5.7) |

## ✅ Check yourself

1. What is the difference between a citation and a reference, and which one can be wrong without anyone noticing? *(A citation is the pointer from your sentence; a reference is the record it resolves to. Both can be wrong silently: a reference that resolves to a different version or paper looks like evidence, and a citation whose sentence is wider than the source looks like support.)*
2. Trace the "20 tokens per parameter" claim to its source and state it at the source's scope. *(Hoffmann et al. 2022 never say "per parameter"; their Table 3, Approach 1, implies about 20–22 tokens per parameter from 0.4B to 10T parameters; Approach 3 implies 23 rising to about 143; a replication disputes Approach 3.)*
3. What do `arXiv:1706.03762`, `arXiv:1706.03762v5` and `10.48550/arXiv.1706.03762` each identify? *(The work at its latest version; version 5 exactly; the same work as the first, through arXiv's DataCite DOI, which also follows the latest version.)*
4. Why did a title search for "Attention Is All You Need" with the author's name return 2025 records, and what is the rule that follows? *(Crossref holds several 2025 posted-content records with that title and author list under another registrant's prefix; title search returns lookalikes. Resolve from identifiers; treat titles as queries.)*
5. Why does `cite_tool.py` not use Semantic Scholar's venue and year together? *(Its year is the paper's first year: of 14 papers checked, 5 had a published year that differed, e.g. Datasheets for Datasets 2018 vs Communications of the ACM 2021. Venue years come from Crossref or the proceedings page.)*
6. How do you cite a model and a software package so that a reader gets the same artefact? *(Model: repository plus full commit hash. Software: version DOI if one exists (Zenodo), else the release tag with an access date, plus the paper the authors ask you to cite.)*
7. Name two forms of citation manipulation COPE defines and one documented measurement of coercion. *(Coercive citation as a condition of acceptance; citation cartels between journals; excessive self-citation. Wilhite & Fong: of 6,672 survey respondents, 86% viewed coercion as inappropriate yet 57% said they would add superfluous citations.)*
8. What does the audit's "title mismatch" class catch that a link checker cannot? *(A real identifier attached to a title that is not the paper's, the usual form of an invented reference; the identifier resolves, so a link checker passes it.)*

## Sources

Every **[from docs]** quotation above links its page inline, first fetched 2026-10-06. The entries below were opened again on 2026-12-08, and each quoted phrase was found there word for word. Bibliographic records (authors, venue, volume, pages) were checked against Crossref or the arXiv API on the same day.

**Primary sources**

1. arXiv help pages: identifier scheme, <https://info.arxiv.org/help/arxiv_identifier.html>; versions, <https://info.arxiv.org/help/versions.html>; withdrawals, <https://info.arxiv.org/help/withdraw.html>; DOIs, <https://info.arxiv.org/help/doi.html>; API terms of use, <https://info.arxiv.org/help/api/tou.html>. Accessed 2026-12-08. Support §P5.2, §P5.3 and the troubleshooting table.
2. DOI Foundation, "What is a DOI?". <https://www.doi.org/the-identifier/what-is-a-doi/>. Accessed 2026-12-08. Supports §P5.2.
3. Semantic Scholar, "Academic Graph API". <https://www.semanticscholar.org/product/api>. Accessed 2026-12-08. Supports the rate-limit row in §P5.2.
4. Crossref, "Retraction Watch" documentation. <https://www.crossref.org/documentation/retrieve-metadata/retraction-watch/>. ACL Anthology, "Corrections". <https://aclanthology.org/info/corrections/>. Accessed 2026-12-08. Support §P5.3.
5. Hoffmann, J., et al. (2022). Training Compute-Optimal Large Language Models. arXiv:2203.15556v1 (PDF read 2026-12-08: no occurrence of "per parameter"; Table 3 and Table A3 token counts as typed in §P5.1; the 175-billion row of Table A3 prints 1.26e+24). Besiroglu, T., Erdil, E., Barnett, M., and You, J. (2024). Chinchilla Scaling: A replication attempt. arXiv:2404.10102v2. Support §P5.1.
6. Simkin, M. V., and Roychowdhury, V. P. (2003). Read before you cite! *Complex Systems* 14(3):269–274; arXiv:cond-mat/0212043v1. The arXiv abstract carries the quoted sentence; the Crossref record (doi:10.25088/ComplexSystems.14.3.269) gives the 2024 deposit date discussed in §P5.5. Supports 🧠 Think and §P5.5.
7. Hirsch, J. E. (2005). An index to quantify an individual's scientific research output. *Proceedings of the National Academy of Sciences* 102(46):16569–16572. <https://doi.org/10.1073/pnas.0507655102>; arXiv:physics/0508025v5. Supports §P5.5 and §P5.8.
8. Merton, R. K. (1968). The Matthew Effect in Science. *Science* 159(3810):56–63. <https://doi.org/10.1126/science.159.3810.56>. Crossref record checked; the quoted sentence is from the 2026-10-06 reading. Supports §P5.7.
9. Wilhite, A. W., and Fong, E. A. (2012). Coercive Citation in Academic Publishing. *Science* 335(6068):542–543. <https://doi.org/10.1126/science.1212540>. Crossref record checked; the quoted figures are from the PDF copy read on 2026-10-06. Supports §P5.7.
10. Hicks, D., Wouters, P., Waltman, L., de Rijcke, S., and Rafols, I. (2015). Bibliometrics: The Leiden Manifesto for research metrics. *Nature* 520(7548):429–431. <https://doi.org/10.1038/520429a>. Crossref record checked. Supports §P5.8.
11. San Francisco Declaration on Research Assessment (DORA). <https://sfdora.org/read/>. Computing Research Association, "Incentivizing Quality and Impact: Evaluating Scholarship in Hiring, Tenure, and Promotion" (adopted February 2015). <https://cra.org/resources/best-practice-memos/incentivizing-quality-and-impact-evaluating-scholarship-in-hiring-tenure-and-promotion/>. Google Scholar Metrics, <https://scholar.google.com/intl/en/scholar/metrics.html>. Clarivate, essay on the Journal Impact Factor, <https://clarivate.com/academia-government/essays/impact-factor/>. Accessed 2026-12-08. Support §P5.8.
12. International Committee of Medical Journal Editors, "Defining the Role of Authors and Contributors". <https://www.icmje.org/recommendations/browse/roles-and-responsibilities/defining-the-role-of-authors-and-contributors.html>. Accessed 2026-12-08. Supports §P5.7.
13. Venue policies: NeurIPS 2025 LLM policy, <https://neurips.cc/Conferences/2025/LLM>; NeurIPS 2026 Main Track Handbook, <https://neurips.cc/Conferences/2026/MainTrackHandbook>; NeurIPS Paper Checklist Guidelines, <https://neurips.cc/public/guides/PaperChecklist>; ICLR 2026 Reviewer Guide, <https://iclr.cc/Conferences/2026/ReviewerGuide>; ICLR blog, 26 August 2025, <https://blog.iclr.cc/2025/08/26/policies-on-large-language-model-usage-at-iclr-2026/>; ICML 2026 Call for Papers, <https://icml.cc/Conferences/2026/CallForPapers>; ICML Reviewer Instructions 2026 and 2025 (two months and four months for concurrent work), <https://icml.cc/Conferences/2026/ReviewerInstructions>, <https://icml.cc/Conferences/2025/ReviewerInstructions>. Accessed 2026-12-08. Support §P5.6 and §P5.7.
14. Software, data and models: Smith, A. M., Katz, D. S., Niemeyer, K. E., and the FORCE11 Software Citation Working Group (2016). Software citation principles. *PeerJ Computer Science* 2:e86. <https://doi.org/10.7717/peerj-cs.86> (read in the FORCE11 copy). GitHub Docs, "About CITATION files", <https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-citation-files>. Zenodo support, DOI versioning page, <https://support.zenodo.org/help/en-gb/1-upload-deposit/97-what-is-doi-versioning>. Hugging Face Hub, "Download files from the Hub", <https://huggingface.co/docs/huggingface_hub/guides/download>. Gebru, T., et al. (2021). Datasheets for datasets. *Communications of the ACM* 64(12):86–92, <https://doi.org/10.1145/3458723>; arXiv:1803.09010v8. Mitchell, M., et al. (2019). Model Cards for Model Reporting. FAT* '19, <https://doi.org/10.1145/3287560.3287596>; arXiv:1810.03993v2. Accessed 2026-12-08. Support §P5.6.
15. Reference managers and search: Zotero, "Duplicate Detection", <https://www.zotero.org/support/duplicate_detection> (the doubled "the" is on the page); Google Scholar help, <https://scholar.google.com/intl/en/scholar/help.html>. Accessed 2026-12-08. Support §P5.2 and §P5.5.
16. arXiv record 2412.17866v2 (withdrawn by arXiv administrators; comment field read through the arXiv API on 2026-12-08). Supports §P5.3.

**Secondary sources to expand with**

- Booth, W. C., Colomb, G. G., Williams, J. M., Bizup, J., and FitzGerald, W. T. *The Craft of Research*. University of Chicago Press. Sources, claims and evidence in general research writing.
- Garfield, E. (1955). Citation indexes for science. *Science* 122(3159):108–111. The origin of citation indexing.
- Small, H. (1973), on co-citation, and Kessler, M. M. (1963), on bibliographic coupling: the two measures behind the Connected Papers row in §P5.2.
- Committee on Publication Ethics (COPE) guidance pages, read live in a browser, for retraction and citation-manipulation cases.

**Unverified claims**

- Not opened again on 2026-12-08, so still dated 2026-10-06: the COPE pages (the Internet Archive copies could not be fetched by this tool), the MIT Economics statement, the Crossref REST and Crossmark pages, OpenAlex, Connected Papers, the biblatex manual, Better BibTeX, JabRef, the Zotero "adding items" page, the Zenodo GitHub page, the Hugging Face annotated model card, scikit-learn's citation request, ORI's two pages, Retraction Watch, GPTZero and The Decoder.
- The ten Leiden principles are quoted from a secondary copy, and Strathern's sentence from Wikipedia's quotation, as §P5.8 already says.
- API counts (195,467 citations and the tables in §P5.4) are measurements dated 2026-10-06 and were not rerun.

Next: [Chapter 64: AI research as science →](64_ai_research_as_science.md)
