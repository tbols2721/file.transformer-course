---
marp: true
title: Four L40S GPUs did less useful work per second than two
paginate: true
---
# A small GPT did not weak-scale monotonically
29,913 → 50,682 → 39,556 training tokens/s
Archived cumulative rates; 1 → 2 → 4 L40S GPUs.
Speaker: independent experiment audit; no new GPU run.
<!-- 0:00–1:00: State workload and decision, not a general hardware verdict. -->
---
# What was held fixed?
9,482,112 parameters; per-rank batch 8; length 128; accumulation 1.
Global tokens/update: 1,024 → 2,048 → 4,096.
Weak scaling changes total work. It does not match training-token budgets.
<!-- 1:00–2:30: Draw one replica per rank and one gradient reduction. -->
---
# The observation
![width:900px](../../tutorial/figures/50_ddp_scaling.png)
Single run per count. Dashed ideal line is a reference, not a measurement.
<!-- 2:30–4:30: Read both axes and the cumulative-vs-interval comparison. -->
---
# What the logs cannot establish
No repeated timing trials. No bottleneck trace. No time-to-validation target.
Four-rank final training loss is not a fair quality comparison at equal updates.
<!-- 4:30–6:00: Explain each caveat's consequence for a decision. -->
---
# Reproduce the arithmetic
`OMP_NUM_THREADS=4 .venv/bin/python code/research/analyze_scaling_50.py`
Inputs: `runs/multigpu/ddp-{1,2,4}.txt`; output: `runs/50/scaling.json`.
<!-- 6:00–7:30: Show one raw line and how tokens/s becomes efficiency. -->
---
# Next test and decision
Repeat timings with synchronized windows and alternate launch order.
Profile the slower case before blaming communication or topology.
Use this result to choose the next experiment, not to rank GPU products.
<!-- 7:30–9:00: State predicted outcomes; 9:00–10:00: questions. -->
