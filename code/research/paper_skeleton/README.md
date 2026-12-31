# Filled Chapter 49 note skeleton: evidence pending

Content is the Chapter 49 compute-allocation reproduction protocol, recovered
from `runs/codex_ch49_prompt.md`. The chapter, `runs/49/` and `49_scaling_frontier.png` now supply the source evidence; this template has not imported their results. No measured result is invented. This is
not a submission-ready paper; replacing the missing evidence requires the real
Chapter 49 run records, not estimated numbers.

From this directory, [expected; unverified without pdflatex]:

```bash
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../../../runs/50 main.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../../../runs/50 main.tex
```

The portable `article` scaffold needs no downloaded venue style. For submission,
start a separate copy from the actual venue/year template and move the content;
check anonymization, page limits, supplementary files and bibliography there.
[from docs] NeurIPS style/preprint guidance:
https://nips.cc/Conferences/2025/CallForPapers
[from docs] ICLR template and submission guidance:
https://iclr.cc/Conferences/2026/AuthorGuide

Release gate: verified table, regenerated figure, complete methods, honest
abstract, all authors' approval, rights review and venue-specific checks.
