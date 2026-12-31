# Expected figure sketches — no model measurements

A. Paired seed differences (baseline loss - treatment loss)
  x: training seed; y: nats/token; horizontal zero reference
  dots: observed paired differences; separate mean + seed uncertainty panel
  Question: is the comparison consistent across independently trained pairs?

B. Conditional evaluation sensitivity
  x: number of held-out documents sampled; y: ranking reversal frequency
  curves: separate checkpoint pairs; bands: resampling Monte Carlo uncertainty
  reference: full held-out score with its own population-uncertainty caveat
  Question: does cheap partial evaluation regularly reverse this reference?

C. Resource decision
  x: cumulative Spark-hours; y: uncertainty width in the primary contrast
  separate lines: add training pairs / evaluate more documents
  Question: which allocation reduces uncertainty within this measured regime?

Do not draw invented effect curves. Generate panels only from measured records;
if the study stops, show the measured feasibility boundary instead.
