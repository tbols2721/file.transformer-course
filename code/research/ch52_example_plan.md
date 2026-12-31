# Project: How much evaluation changes a small-model ranking
Status: proposed empirical study; simulation completed; novelty unverified.
Owner / start / review: reader / choose start date / W4.
Question: For two fixed training recipes of a roughly 10M-parameter lab GPT,
how often does the sign of their held-out nats/token difference change when
whole held-out documents are subsampled, and how does this compare with
variation across paired training seeds?
Pitch: determine whether the next unit of compute should fund more training
replicates or more evaluation documents before choosing a recipe.
Gap: the local BLEU-reporting paper establishes measurement sensitivity,
not this decoder/document/seed variance decomposition. Current literature
search must still rule out an already answered version of the question.
Primary outcome: mean paired baseline-minus-treatment loss, nats/token,
at the final fixed-token checkpoint. Practical target: 0.01 nats/token
(design assumption, not a measured effect). Secondary: conditional ranking
reversal rates across document samples, always with a reference uncertainty.
Replication: ten training-seed pairs provisionally, same seed/data order within
pair; document resampling is conditional evaluation uncertainty, not new training.
Controls: same architecture, tokenizer, data manifest, optimizer except the LR
schedule scale, token budget, evaluation positions and tuning allowance.
Data: reader-owned or licensed document-separated prose; train/validation/test
split by source document before tokenization. Hash IDs and exact bytes. No
training on test documents; no paper-text windows represented as independent docs.
Pilot: three pairs, LR 0.001 baseline versus 0.0005 treatment; these are proposed
values, not recommendations from evidence. Check loss denominator, checkpoint
loading, full-batch versus chunked evaluation equality, runtime and variance.
Stop: metric identity fails, documents overlap, missing completed checkpoints,
or feasible confidence intervals cannot decide the useful effect.

| Week | Concrete delivery |
|---|---|
| W1 | Pitch, local ten-paper table, current citation search, data permission check |
| W2 | Three pilot pairs, runtime and variance ranges, primary contrast freeze |
| W3 | First main pairs; full per-document loss/count records |
| W4 | More pairs; go only if correct evaluation and feasible precision |
| W5 | Remaining new seeds; no changing the recipe to chase a sign |
| W6 | Finish ten pairs or report smaller completed design with reason |
| W7 | Paired differences, seed interval, nested document sensitivity plot |
| W8 | Document versus token-window resampling; second disjoint source audit |
| W9 | Draft with mock review; replace universal recommendations with scoped ones |
| W10 | Fresh-checkout smoke test; exact aggregate reproduction; checkpoint manifest |
| W11 | Request one design critique and one independent reproduction attempt |
| W12 | Versioned note + repo + short thread; response ledger |

Budget (my estimate; unverified): pilot/setup 2 Spark-hours; main 5; analysis
and ablation evaluation 2; reproducibility 1; contingency 2; ceiling 12.
Main arithmetic assumes ten pairs × two arms × 0.25 Spark-hours per run.
This is a reader proposal, not authoring authorization. Spark jobs must be
checkpointed into <=10-minute segments under flock + timeout. Authoring used
zero GPU time; authoring allowance is <=30 minutes total. If a pilot projects
overrun, reduce scope before collecting the confirmatory sample, or stop.
Record allocated, elapsed and remaining hours at each run, including failures.
Cloud: none planned; do not create a paid instance from this plan.
W4 pivot: if seed noise dominates, quantify that limit and stop promising a
cheap evaluation-only remedy. If only one seed is affordable, narrow the claim
to those checkpoints and make the conditional nature explicit.
Publication: empirical note only after real model measurements. Until then,
publishable artifact is the transparent planning simulation, labelled synthetic.
