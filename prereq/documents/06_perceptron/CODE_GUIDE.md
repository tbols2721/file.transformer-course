# Reconstruct the alpha mechanism, then read its evidence

Use the [full tutorial](TUTORIAL.md), [eight-event hand walkthrough](WORKED_TRACE.md), [24 exercises](EXERCISES.md) and [all solutions](SOLUTIONS.md) before the runner. These calculations teach the rule; actual implementation and retained results provide separate evidence. The original staged teaching files and their dated source-only wording remain preserved.

Read Bank and State (not included in public edition) first. Bank owns an m-by-d tuple of sensory origins, one threshold per association cell and two binary membership rows. State owns m exact rational values and a cursor. Fraction/int/canonical rational strings are accepted, floating values and booleans are refused. A cell shared by two source sets still has one value. The four-cell hand bank uses d=3; the local study uses m=16, d=6. Neither size is a privileged fixture requirement in the generic core.

Read `activity` next: it computes each signed dot product and the declared greater-than-or-equal threshold bit. `free_readout` sums old values only where raw activity and source membership both transmit. A positive unique winner predicts; zero/nonpositive maxima and ties abstain. Trace `transition` in order: old activity/readout, externally forced response, complementary inhibition over the **whole bank**, actual activity, one alpha increment per owned cell, new State, source counts and totals. It returns a new complete object rather than changing the old one.

Recreate event 1 on paper before reading its code. Origins are `(1,0,0),(0,1,0),(1,1,0),(0,0,1)` and thresholds one. Source sets are `{0,2}` and `{1,2}`. At x=(1,0,1), initial values `(1/2,1,1/4,2)` give raw `(1,0,1,1)` and old scores `(3/4,1/4)`, already correct for teacher 0. Forced source 0 gives actual `(1,0,1,0)` and new values `(3/2,1,5/4,2)`. Cell 2 gains once, and cell 3 gains zero despite raw activity. This is a designed calculation, not a newly executed observation.

The following source-inspected reading example uses actual public API names. Predict every field before executing it as separate practice; it supplies no promised stdout or new recorded-study result. For separate ordinary practice, start a standard project Python REPL **from the development directory** (without isolated `-I`, since ordinary current-directory imports are intended):

```text
cd /home/learner/file.oai/staging/paper06_perceptron/development
/home/learner/file.oai/.venv/bin/python -B
```

```python-stage
from model import Bank, State, transition, event_record
bank = Bank(((1,0,0), (0,1,0), (1,1,0), (0,0,1)),
            (1,1,1,1), ((1,0,1,0), (0,1,1,0)))
old = State(bank, ("1/2", "1", "1/4", "2"))
event = transition(bank, old, (1,0,1), 0)
record = event_record(event)
# Predict every field from the hand calculation before inspecting record.
```

The generic calls need no agent approval, release or evidence allowlist. Keep separate practice outputs in a new ordinary location; do not overwrite immutable experiment records. The immutable 25-trajectory evidence protocol is separate from permission-free learner practice. No modern signed-mistake perceptron implementation is claimed by this API.

Then read `diagnostic`, which computes an immutable-state free observation without reinforcement; exact serialization helpers; and `checkpoint/restore`, which require the caller's exact nonempty schedule identity. Equal checkpoint values restore fresh valid objects; the caller still owns its schedule length and data-role claims. Accepted writer/readback evidence does not authenticate an external biological or statistical provenance.

Next read the new runner (not included in public edition): explicit family/policy content bindings; old/free/complete/commit ordering; saved snapshot metrics; original completed result before resumed suffix; and separate active-resume custody. metrics.py (not included in public edition) defines denominators, with null covered error when coverage is zero. control_predictions.py (not included in public edition) derives fixed-arm expectations without calling the model. factories.py (not included in public edition) shows the actual fixed family and prescribed stored-map construction; its source is not a command to resample that experiment.

The frozen protocol (not included in public edition) retains its pre-execution filename/status wording as dated scientific source. The later original attempt (not included in public edition), first handoff (not included in public edition), stored-only acceptance (not included in public edition) and current report (not included in public edition) state what actually happened. Read the report's all-five and per-class tables before choosing an individual map in a visualization.

No fresh principal run or read-only replay is requested here. Stored original/resumed records were independently compared without a new restore. The lightweight extractor (not included in public edition) copies existing records only; its source freeze (not included in public edition) and first projection receipt (not included in public edition) identify every consumed leaf. It is not a model evaluator or an additional scientific run. Recording and resource provenance follow the mathematics rather than becoming the learner's first prerequisite.
