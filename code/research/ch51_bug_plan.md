# PyTorch #130861: local diagnosis and proposed test addition

Issue: https://github.com/pytorch/pytorch/issues/130861
Status at fetch: open; comments and linked PRs indicate overlapping work.
Do not open a competing PR without checking their current state.

Measured package: torch 2.14.1+cpu, build commit
5c4886908584029761b579af026dcfb627c84070.
Run: OMP_NUM_THREADS=4 .venv/bin/python code/research/ch51_repro.py

The issue's essential contract is user-source attribution in print_readable.
Our adaptation uses nested modules, matching source snippets from a real .py file.
A numerical equality assertion passes with tracing disabled, ordinary recording,
and the forward-only prototype. It therefore cannot guard the reported contract.
Ordinary recording retains both source lines in raw stacks but displays neither.
The prototype displays both. See runs/51/repro.json.

Proposed patch direction, not a validated upstream fix:
- Preserve raw node stacks; select a useful user frame at readable-code formatting.
- Inspect torch/fx/graph.py::_parse_stack_trace and TracerBase frame filtering.
- Evaluate a filter at the readable printer rather than deleting metadata globally.
- Use the existing forward-only flag only as a diagnostic intervention. Do not
  change its default globally on the evidence of this small case.

Proposed test addition to the existing FX test class (locate current class on main):
trace nested modules from a real source file with record_stack_traces=True;
assert the readable graph includes both relevant forward source lines; separately
assert traced/eager output equality. The source assertion currently fails locally.
Add cases for helper functions, custom tracers, missing source, Windows-style
paths, nested modules, and existing export metadata before proposing a fix.

Prototype patch at the local experiment boundary:
    tracer.record_stack_traces = True
+   tracer._record_forward_stack_traces_only = True

This proves frame choice matters; it does not establish API compatibility.
A useful contribution may be tests or reproduction evidence on an existing PR.
