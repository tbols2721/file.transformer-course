# One-page research hygiene checklist

## Before spending compute
- [ ] State one answerable question, a numerical prediction, and what would change your mind.
- [ ] Locate related evidence; separate cited results from your own measurements.
- [ ] Save the pitch, design, code/data hashes and a timestamped pre-registration.
- [ ] Name trivial, strong-known and method-ablated baselines; explain overlaps.
- [ ] Fix data split, tokenizer, metric, endpoint, seeds, tuning budget and comparison axis.
- [ ] Define timeout, failure handling, total cost ceiling and a decision rule.

## While running
- [ ] Pilot correctness and artifacts before interpreting quality.
- [ ] Preserve every trial, failure, resolved config and raw output.
- [ ] Keep evaluation separate from training RNG; pair deliberate randomness.
- [ ] Log deviations before rerunning; never overwrite inconvenient evidence.

## Before claiming
- [ ] Read raw examples, then the full table, then the figure.
- [ ] Recompute the result from saved records; show all arms and units.
- [ ] Name the unit behind uncertainty; do not count correlated tokens as new runs.
- [ ] Separate screening from confirmation; label unrun replication as expected.
- [ ] Make each sentence's scope no broader than its evidence.
- [ ] State the most plausible alternative explanation and the next test.

## Before sharing
- [ ] Make the commands, provenance, figure and limitations easy to find.
- [ ] Review the claim and answer the strongest objection in writing.
- [ ] Check permissions for data/assets; disclose what was and was not executed.
- [ ] Keep a versioned write-up and correction log; record a real URL only after posting.
- [ ] Archive the negative result and stop rule even when the project is closed.
