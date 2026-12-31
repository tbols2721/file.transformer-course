# Sixty Linux drills

From the repository root:

```bash
bash code/day0/linux/drills/drill.sh 1
bash code/day0/linux/drills/drill.sh 1 --solution
```

The first command describes a task and creates its workspace. Work in the printed
workspace, then invoke the runner by its absolute path with `1 --check`.
`--solution` prints commands; it does not execute them. The catalog is the complete
task/check/solution/provenance source. Solutions assume fresh workspaces; preserve
old attempts and choose another `LINUX_DRILL_ROOT` below `work/day0/linux/` to retry.

Checks do not solve tasks. Exit 0 means that the artifact satisfies the finite
predicate, exit 1 means a failed check, and exit 2 means invalid input or a bounded
runner failure. This executes trusted authored checks with your user authority;
it is not an untrusted-code sandbox. Explanation tasks require a one-line answer
but mastery also requires explaining the mechanism and a counterexample aloud.

`../check_all.py` executes reference solutions in a disposable owned tree, then
checks all 60. It is author verification, not a learner score. The pytest suite
requires blank states to fail, reference solutions to pass, and wrong/removed
artifacts to fail again. Numbered workspace symlinks and roots outside the course
run directory are refused.

## Provenance

All prose is newly written. These exercises adapt mechanisms/contracts from the
OpenAI-built course imported from file.oai as prereq/linux:

- labs/01_bash: input/status/publication discipline in the runner and tests.
- labs/02_inventory: drills 05–08 and 43 use pathname identity, NUL framing and
  observation-versus-storage distinctions.
- labs/03_descriptors/PROTOCOL.md: drills 03, 08 and 24 use returned read bytes,
  retained references and environment/exec boundaries.
- labs/04_job_control/PROTOCOL.md: drills 25–28 adapt collection, foreground versus
  continuation, bounded lifetime and owned coordination. The original protocol is
  deeper; this is not its complete PTY fixture implementation.
- projects/01_mini_shell and projects/02_terminal: drills 31 and 30.
- assessments/01_bash.md: drills 04, 17, 18, 21, 22, 29 and 32 adapt prediction and
  shell-state boundaries, not the original exercise prose.
- networking/units/05, 08, 10 and networking/ssh/keys_host_identity_agents.md:
  drills 45–48, 51–56 and 60 adapt endpoint ownership and diagnosis discipline.

See each catalog entry for its precise source. No imported source was changed,
no historical receipt was relabelled as a new execution, and none of these small
checks establishes acceptance of the full imported course.
