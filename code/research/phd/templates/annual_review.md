# Annual review {{N}} — {{NAME}}

Period: {{FROM_DATE}} to {{TO_DATE}} · written: {{DATE}} · external reviewer: {{REVIEWER_NAME}}

Copy to `work/phd/annual_review_N.md` (N = 1 at month 12, 2 at month 24). This replaces the
committee meeting a PhD student has every year: you write it, an outside reader responds in
section 9, and the gate passes only when that response is in the file. Every claim links to evidence.

## 1. What I said I would do (from the plan of a year ago)

{{PLANNED}}

(Paste the gate and project rows for this period from `self_phd_plan.md`, unedited.)

## 2. What happened, with evidence

| Planned item | Status (done / narrowed / dropped / late) | Evidence link | Note |
|---|---|---|---|
| {{ITEM}} | {{STATUS}} | {{LINK}} | {{NOTE}} |

## 3. Gate status

```text
{{CHECK_OUTPUT}}
```

(Paste the full output of `self_phd_plan.py --check` run today.)

## 4. Public outputs this year

| Output | Where (URL) | Type (post / repo / preprint / workshop / journal / PR / review) | External response |
|---|---|---|---|
| {{OUTPUT}} | {{URL}} | {{TYPE}} | {{RESPONSE}} |

## 5. Feedback received and what I changed

{{FEEDBACK}}

(From `feedback_ledger.md`: the three most consequential critiques, and for each: agree / disagree with
evidence / what changed. A year with no critique that changed anything is a finding.)

## 6. Skills matrix, then and now

| Skill | 12 months ago | Now | Evidence link |
|---|---|---|---|
| Think | {{THINK_THEN}} | {{THINK_NOW}} | {{THINK_LINK}} |
| Do | {{DO_THEN}} | {{DO_NOW}} | {{DO_LINK}} |
| Build | {{BUILD_THEN}} | {{BUILD_NOW}} | {{BUILD_LINK}} |
| Speak | {{SPEAK_THEN}} | {{SPEAK_NOW}} | {{SPEAK_LINK}} |
| Act | {{ACT_THEN}} | {{ACT_NOW}} | {{ACT_LINK}} |

## 7. Compute and time actually spent

| Resource | Planned | Spent | Note |
|---|---:|---:|---|
| Spark-hours | {{SPARK_PLANNED}} | {{SPARK_SPENT}} | {{SPARK_NOTE}} |
| Cloud USD | {{CLOUD_PLANNED}} | {{CLOUD_SPENT}} | {{CLOUD_NOTE}} |
| Research hours per week (average) | {{HOURS_PLANNED}} | {{HOURS_SPENT}} | {{HOURS_NOTE}} |

Overrun ratio this year (actual / planned months, per gate): {{OVERRUN}}. Add these pairs to your
calibration file and rerun `--simulate --calibrate` before replanning.

## 8. The thesis statement now

{{THESIS_NOW}}

(Current sentence, the diff from last year's, and why it changed. Unchanged is allowed; say why.)

## 9. External reviewer's response

External reviewer: {{REVIEWER_NAME}}, {{REVIEWER_CONTEXT}}

{{REVIEWER_RESPONSE}}

(Their words, pasted with permission, answering: Is the progress real? Is the next year's plan
credible? What is the weakest piece of evidence? An AI critique is useful input but does not fill this
section.)

## 10. Next twelve months

{{NEXT_YEAR}}

(Changes to gates, projects or dates; regenerate the plan and record the new config hash. If month 18
falls in this window, state which evidence the decision memo will use.)
