# Local performance PR plan (unsubmitted)

Question: can a proposed row-softmax change reduce synchronized execution time
without breaking numerical or layout behavior on the target workload?
The supplied baseline/candidate are a decomposed PyTorch softmax and the existing
PyTorch softmax implementation. This is a harness rehearsal, not a novel upstream
optimization. Replace both callables with pinned upstream base and patch versions
before using the harness to support an upstream PR.

- Fix base SHA, patch/diff hash, compiler, device, driver, dtype and inputs.
- Keep a correctness gate before timing. Include large finite logits, constant
  rows, strided layouts, non-power-of-two widths, and project-defined mask cases.
- Use a float64 reference where meaningful; justify absolute/relative tolerance.
- Warm both implementations, alternate pair order, retain individual samples.
- Separate compile/cold latency from warm latency; synchronize GPU boundaries.
- Add an end-to-end workload where profiling identifies this operation as relevant.
- Record regressions; do not select only favorable shapes.

| Device / shape / dtype | Base ms | Patch ms | Paired speedup | Error | Status |
|---|---|---|---|---|---|
| CPU rehearsal | fill from bench.json | fill | fill | fill | measured locally |
| Spark, real patch | not measured | not measured | not measured | not measured | expected procedure only |

Spark procedure: inspect uptime and nvidia-smi; defer if busy. Sync scripts under
~/file.transformer/code/research. Use the shared venv, OMP_NUM_THREADS=4, and
flock -n .gpu.lock timeout 300 ... from ~/file.transformer. Each job stays below
ten minutes and total chapter GPU time below thirty minutes. No cloud work.
The author ran no Spark job for this chapter.
