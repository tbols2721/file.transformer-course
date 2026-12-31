# Question funnel: use before running

Generate thirty candidates across lab GPT, Spark quantization and DDP. Budget one hour;
record actual elapsed time rather than claiming a timer you did not use.

Score I/F/N/T from 0 to 3 as subjective ordinal judgments, not probabilities.
I: interesting — who changes a decision? 0 nobody, 1 personal setting, 2 reusable boundary, 3 consequential mechanism.
F: feasible — 0 unavailable resources, 1 major dependency, 2 bounded but unmeasured, 3 existing local path.
N: informative if negative — 0 ambiguous, 1 hard to interpret, 2 narrower useful boundary, 3 changes a decision either way.
T: two-week scope — 0 exceeds cap, 1 substantial unknowns, 2 needs pilot, 3 first result already executable.
Product I*F*N*T is a discussion aid. A zero is a veto. Do not average away an unavailable resource.
Tie-break: independent failure modes, one immediate baseline, one hardware question, one correctness question.

Before promotion:
- Name the baseline and strongest competing explanation.
- Fix the comparison axis: tokens, updates, wall time, or quality.
- Define the endpoint, repeats, failure condition and stop rule.
- Check related work before claiming novelty.
- Pilot memory and duration on available resources.
- If cloud is essential, obtain a live all-in quote and explicit approval; $50 is a ceiling, not a price claim.
- Write the negative-result paragraph now. If empty, redesign.
