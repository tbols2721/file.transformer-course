# Six-month OSS tracker

This is a proposed personal plan, not a release schedule or merge forecast.
Choose one primary project and one subsystem. Re-score monthly.

| Month | Work to attempt | Evidence to keep | Gate before expanding scope |
|---|---|---|---|
| 1 | Build, trace a call path, reproduce an issue | SHA, environment, baseline tests, minimal repro | Explain the contract and run tests unaided |
| 2 | Prepare a useful small fix or regression test | Fail-before/pass-after, minimal diff | Maintainer scope understood; duplicate search done |
| 3 | Follow review through; study neighboring changes | Review decisions and follow-up tests | Explain every changed line and tradeoff |
| 4 | Reproduce and review another contributor's change | Specific review with evidence | Identify an actual risk without noisy speculation |
| 5 | Attempt a measured systems improvement | Raw paired timings and correctness matrix | State workload limits and regressions |
| 6 | Maintain earlier changes; publish a case study | Permalinks, update history, concise write-up | Stranger can reproduce; unresolved limitations named |

| Date | Project / issue | Status | My next action | Evidence path | Blocker / owner | Follow-up date |
|---|---|---|---|---|---|---|
| | | investigating / reproduced / waiting / draft / review / merged / closed | | | | |

Monthly reflection: what became easier; which prediction failed; whose review
burden I reduced; what to stop; which subsystem to study next.
Measure useful resolved problems and understanding, not raw PR count.
