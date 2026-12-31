# Paper review (NeurIPS-style form)

Use with PhD research 3, §P3.6–P3.7 (`tutorial/00_phd_research_3_phd_research_in_ai.md`).

Two ways to fill this in:

1. **Structured (recommended).** Generate the YAML version of this form, fill it, check it, render it:

   ```bash
   .venv/bin/python code/research/phd/review_form.py init work/phd/review.yaml
   .venv/bin/python code/research/phd/review_form.py work/phd/review.yaml --check
   .venv/bin/python code/research/phd/review_form.py work/phd/review.yaml   # -> work/phd/review.md
   ```

2. **By hand.** Copy this file to `work/phd/review_by_hand.md` and replace every `___`.

Your work goes in `work/phd/`, never in `runs/research/reference/` (the author's worked review lives there: compare with it after you finish, not before).

The field names and scales follow the NeurIPS 2026 review form in the Main Track Handbook, fetched 2026-10-06 (https://neurips.cc/Conferences/2026/MainTrackHandbook; §P3.5 cites it). The 2025 form used the same scales. Venues change their forms every year; when you review for a real venue, use its current form, not this one.

---

## 0. Before you write (not sent to authors)

- Paper, authors, arXiv id, venue of record: ___
- What I read (sections, appendix, code?): ___
- What I did not check: ___
- Conflict of interest (collaborator, same institution, personal relationship)? ___
- Venue LLM policy for reviewers, and how I complied: ___
- Time spent: ___ hours

## 1. Summary

In your own words, what does the paper claim and how does it support the claim? Do not judge here. If the authors would not recognize their paper in this paragraph, rewrite it. (≥ 60 words)

___

## 1b. Contribution type

NeurIPS 2026 asks authors to declare one of General, Theory, Use-Inspired, Concept & Feasibility, Negative Results; the form is the same for all, but the criteria are read differently per type. Declared type: ___

## 2. Strengths and weaknesses

Every point carries a locator (§, Table, Figure, Equation, Algorithm, Appendix). Mark each weakness **major** (changes whether the main claim is supported) or **minor**, and say what evidence or edit would resolve it.

**Strengths**

- S1: ___ (locator: ___)
- S2: ___ (locator: ___)

**Weaknesses**

- W1 [major/minor]: ___ (locator: ___) Resolved by: ___
- W2 [major/minor]: ___ (locator: ___) Resolved by: ___

## 3. Ratings

| Field | Scale | Your score |
|---|---|---|
| Quality | 4 excellent · 3 good · 2 fair · 1 poor | ___ |
| Clarity | 4 excellent · 3 good · 2 fair · 1 poor | ___ |
| Significance | 4 excellent · 3 good · 2 fair · 1 poor | ___ |
| Originality | 4 excellent · 3 good · 2 fair · 1 poor | ___ |
| Overall | 6 Strong Accept · 5 Accept · 4 Borderline accept · 3 Borderline reject · 2 Reject · 1 Strong Reject | ___ |
| Confidence | 5 absolutely certain · 4 confident, not absolutely certain · 3 fairly confident · 2 willing to defend, likely missed central parts · 1 educated guess | ___ |

## 4. Questions for the authors

Ask only questions whose answers could change your assessment, and say how.

- Q1: ___ My score would change if: ___

## 5. Limitations

Have the authors adequately addressed the limitations and potential negative societal impact? (yes/no) ___ Comment: ___

## 6. Ethics

Flag for ethics review? (yes/no) ___ Reason: ___

## 7. Justification of the overall score

The two or three facts that decide your score, and what would move it. (≥ 60 words)

___

## 8. Reviewer's working tables (this tutorial's additions; keep them, venues rarely ask for them)

**Claims and evidence**

| # | Claim (quote) | Locator | Evidence | Verdict: supported / partly supported / unsupported / not testable as stated |
|---|---|---|---|---|
| C1 | ___ | ___ | ___ | ___ |
| C2 | ___ | ___ | ___ | ___ |

**Checklist items you verified yourself** (answers: yes / no / partly / n/a)

| Item | Answer | Locator or reason |
|---|---|---|
| Claims match results | ___ | ___ |
| Limitations | ___ | ___ |
| Theory assumptions and proofs | ___ | ___ |
| Experimental result reproducibility | ___ | ___ |
| Open access to data and code | ___ | ___ |
| Experimental setting details | ___ | ___ |
| Statistical significance (error bars, variance source) | ___ | ___ |
| Compute resources | ___ | ___ |

**The paper against the critique rubric** (`code/research/rubric.md`; no quote, no score)

| Dimension | Level 1–5 | Quoted sentence or number |
|---|---|---|
| Claim precision | ___ | ___ |
| Design validity | ___ | ___ |
| Evidence and analysis | ___ | ___ |
| Communication | ___ | ___ |
| Next-step quality | ___ | ___ |
