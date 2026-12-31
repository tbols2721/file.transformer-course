# Reproduction plan: {{title}}

- Date and author:
- Claim, expressed as an observable comparison:
- Paper/version, section, figure or table, source URL:
- Kind: execution repeat / numerical match / conclusion test / scaled trend.
- Figure to reproduce (axes, units, comparison, expected direction):
- Prediction recorded before seeing results:
- Scale-down mapping (paper -> ours): data, tokenizer, model, context,
  optimizer, schedule, batch, precision, hardware, metric.
- Invariants that preserve the mechanism:
- Changed assumptions that may invalidate the comparison:
- Dataset provenance, rights, hashes, train/validation/test split unit:
- Grid and seeds; separate data and initialization random generators:
- Arithmetic: N; D = steps * batch * context * accumulation * world_size;
  unique tokens; repeated token presentations; approximate C = 6ND.
- Budget: pilot, each job, total, CPU time, GPU time, cloud quote/time:
- GPU lock, timeout, failure behavior, stop rule:
- Success criteria for the scientific claim:
- Completion criteria for the artifact, even if the claim fails:
- What we will NOT reproduce:
- Evaluation protocol and selection policy; final untouched test:
- Uncertainty: evaluation sampling versus retraining variation:
- Discrepancy priority and one next discriminating experiment:
- Exact commands, environment, expected output files:
- Publication wording and license/provenance review:
