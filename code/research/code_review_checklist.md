# Review your research PR
- [ ] State the behavioral change and the scientific claim it enables.
- [ ] Separate imported code, mechanical moves and changed mathematics.
- [ ] Trace one batch from source through target shift to scalar loss.
- [ ] Check shapes, dtypes, devices, masking and loss denominators.
- [ ] Check optimizer updates, gradient accumulation and tied parameters.
- [ ] Inspect a failing negative control, not only a green smoke test.
- [ ] Check seed, environment, config, data and source hashes in the run record.
- [ ] Run from an unrelated working directory after installing the package.
- [ ] Reproduce a figure from raw observations; reject stale hand-entered tables.
- [ ] Check train/validation separation and compute-budget matching.
- [ ] Explain what resume restores and what it does not restore.
- [ ] Review dependencies, paths, credentials, licensing and data permissions.
- [ ] Write one alternative explanation and a discriminating experiment.
- [ ] Inspect the final diff as a reviewer; record limitations in the README.

Reviewer note: claim / evidence / failure case / requested change / disposition.
