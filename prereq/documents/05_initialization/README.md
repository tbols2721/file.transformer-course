# Paper 05: initialization and signal propagation

This learner entry and [NN08](../../research/neural_networks/08_initialization_and_signal_propagation.md) have independent canonical desktop acceptance (not included in public edition). The primary-source proposal and 24 exercise/solution pairs have independent staged acceptance. The implementation passed independent runnable acceptance, and all 330 cells in the single root-released first initialization-only attempt completed. Both exact read-only replays passed. The initialized-network outcome and report claims have separate independent acceptance. No training trajectory or benchmark reproduction is claimed.

Start with the [tutorial](TUTORIAL.md), work the [24 exercises](EXERCISES.md), then consult the [complete solutions](SOLUTIONS.md). Read the primary-source boundary (not included in public edition) and accepted frozen protocol (not included in public edition) before interpreting an experiment. Teaching acceptance (not included in public edition) and proposal acceptance (not included in public edition) have different scopes; neither releases the principal study.

## Reconstruct the equations before the recording machinery

The model (not included in public edition) is the main implementation reading. It contains the owned parameter banks, explicit activation values/derivatives, forward cache, summed reverse equations, local/composed Jacobians, JVP and VJP. `Network` accepts arbitrary composing banks within the declared activation set; the study's separate manifest fixes its actual architecture. There is no optimizer or training framework hidden in this model. A `ForwardCache` binds immutable snapshots to the exact fixed network that produced them; it does not accept another network's parameter state.

Translate tutorial section 10's generic-depth algorithm into each model loop. Identify every sample/coordinate axis, predict the nonsquare hand example, and explain why each shared parameter sums all sample contributions. Then read signal statistics (not included in public edition): every second moment, centered variance, squared-norm gain, threshold and spectral denominator is visible. It retains per-example gradient moments from outer-product factors without archiving a large three-dimensional tensor.

Only after that should you inspect independent references (not included in public edition), tests (not included in public edition), bounded preflight (not included in public edition), and the experiment recorder (not included in public edition). The reference routes use separate scalar loops and the existing array tape; softsign uses the declared scalar/finite-difference proof route. The fresh-process runner (not included in public edition) records which exact source buffers were executed. Recording code supports the evidence contract; it is not a substitute for deriving the model.

## Run bounded correctness checks

Use the existing project interpreter; no packages or global configuration need changing. From the repository root:

```bash
paper05_checks=$(mktemp -d /tmp/paper05-checks.XXXXXX)
.venv/bin/python -B staging/paper05_initialization/run.py --preflight --output "$paper05_checks/attempt"
```

From an external working directory, use the absolute paths:

```bash
paper05_checks=$(mktemp -d /tmp/paper05-checks.XXXXXX)
/home/learner/file.oai/.venv/bin/python -B /home/learner/file.oai/staging/paper05_initialization/run.py --preflight --output "$paper05_checks/attempt"
```

The new output directory contains `attempt.json`, captured source bytes, and `preflight/preflight.json` plus the actual tiny writer-fault records. Existing destinations are rejected. Preflight evaluates exact finite laws and the frozen tiny derivative/preservation fixtures; it does **not** evaluate the 330 planned principal cells. The runner sets BLAS thread declarations before NumPy import and the preflight records observed backend threads. Different-key pseudorandom streams are reproducible procedures, not a proof of mathematical independence.

The retained root preflight (not included in public edition) and external-directory preflight (not included in public edition) passed with identical JSON bytes under CPython 3.14.8 / NumPy 2.5.3 and one observed OpenBLAS thread. They include 16 named tests, 2,048 exact product-law outcomes, all 384 single-hidden and 1,095 deep/suffix finite differences, ten wrong-control groups, four actual retention/no-overwrite witnesses, and two retained setup-error envelopes. The independent runnable review (not included in public edition) accepted these exact source/evidence bindings. The maximum observed derivative discrepancy was about 8.06 × 10⁻¹¹; it is not an accuracy or initialization-performance result.

## Source binding and the first released study

The scientific inventory has exactly ten files: the immutable source/protocol originals, seven local Python modules including the runner, and the imported existing tape. README, report, tutorial/exercise/solution prose, browser modules and publication/navigation files are excluded and receive separate publication hashes. There is no directory scan that might add future teaching files to a frozen scientific inventory. The actual root-relative scientific paths remain part of each execution’s provenance. The original package and records stay at these historical paths; this canonical learner entry links to this actual code and accepted protocol without relocating or rehashing scientific observations.

The runner reads and retains source bytes before compiling the payload and tape from those same bytes. It checks current files against the captured binding before and after execution. Setup, load, runtime and later errors receive an attempt envelope. Completed array blocks remain immutable; a failed reference or aggregate does not erase manual observations. Event deltas retain the state history without repeatedly copying the entire grid. This is normal experiment provenance and in-process exception preservation, not hostile-filesystem security or a filesystem crash-durability claim.

A principal invocation requires two matching records: an independent runnable acceptance with `principal_execution_authorized=false`, and a separately decided root release with `principal_execution_authorized=true`. The release binds the exact reviewer JSON hash, scientific source hashes and 330-cell manifest digest. The acceptance also names and hashes its author preflight evidence. Missing records, modified evidence, source drift or manifest drift are rejected before a principal cell runs. Independent review does not automatically release the study. The explicit root release (not included in public edition) authorized the single first attempt (not included in public edition). Its observations are retained; another principal attempt is not part of this accepted study.

Attempt counters distinguish cells attempted, forward-complete, manual-complete and reference-complete. “Evaluated” means a completed forward pass, not a successful final study. Decoded array bytes, compressed storage bytes and Linux process lifetime peak RSS are separate measurements. All five seeds and all unfavorable/nonfinite failures remain in the first record; a display selects existing observations without training or redraws.

## Development history and publication boundary

All earlier full preflights and their source snapshots remain under `development_history/`. The first derivative checkpoint's receipt serialization failed on an inappropriate infinity for an absent suffix preactivation; its original numeric values were not retained. That limitation is recorded (not included in public edition); the successful second checkpoint is a distinct execution. Full preflight 004 retained a test failure because one added test incorrectly demanded bitwise equality of differently ordered matrix/VJP products. Its 5.42 × 10⁻²⁰ discrepancy is covered by the already declared numerical agreement allowance, which was not loosened. Earlier successful full preflight 003 remains the first successfully retained full development record; the later source-bound runner adds provenance/setup checks.

The delivered route connects probability/calculus/array lessons → [NN08](../../research/neural_networks/08_initialization_and_signal_propagation.md) and its fourteen transfer exercises → this paper tutorial/exercises/solutions → frozen code/protocol/report → the retained-signal explorer. The canonical textbook tutorial (not included in public edition) distinguishes exact educational panels from actual Python observations. The user's current publication target is a **desktop browser**, with readable mathematics, navigation, keyboard interaction and accessibility. This supersedes the historical proposal's phone-specific wording; the approved proposal snapshots are preserved unchanged. The staged browser assets below remain historical standalone previews; canonical publication has its own scoped source/control/loading/navigation evidence.

## Read the observed record and staged panels

Read the observed report (not included in public edition) beside the all-seed group table (not included in public edition). The report separates within-unit data variance from differences between unit means and preserves every outcome. The protocol artifact is accepted and frozen; `PROTOCOL_DRAFT.md` is its preserved historical filename, not a current scientific-draft status.

A replay compares all saved arrays and scientific metadata in temporary storage. From repository root:

```bash
paper05_replay=$(mktemp -d /tmp/paper05-replay-check.XXXXXX)
.venv/bin/python -B staging/paper05_initialization/run.py --replay staging/paper05_initialization/principal_history/002_first_principal_attempt/study --output "$paper05_replay/attempt"
```

From an external directory:

```bash
paper05_replay=$(mktemp -d /tmp/paper05-replay-check.XXXXXX)
/home/learner/file.oai/.venv/bin/python -B /home/learner/file.oai/staging/paper05_initialization/run.py --replay /home/learner/file.oai/staging/paper05_initialization/principal_history/002_first_principal_attempt/study --output "$paper05_replay/attempt"
```

The retained root (not included in public edition) and external (not included in public edition) replays passed with identical attempt bytes. The post-replay inventory check (not included in public edition) confirms every original file stayed unchanged.

Open the staged desktop panels (not included in public edition) in the local browser: exact finite-law microscope, fan gains, activation/offset and directional Jacobians. Native controls compute educational examples; they do not display or simulate the frozen study. Desktop receipt (not included in public edition) records actual Chromium QA, while panel tests (not included in public edition) check hand examples and wrong-assumption witnesses. The staged analytic panels have independent desktop acceptance; final integrated textbook navigation remains separate.

The NN08 route draft (not included in public edition) assigns the conceptual chapter separately from the full paper tutorial. The publication route (not included in public edition) preserves this historical scientific package and proposes a canonical learner entry. Reading-asset build (not included in public edition) projects already retained values only; its first failed and larger complete builds remain archived under `reading_asset_history/`. The recorded-study explorer has independent staged desktop acceptance and a bounded data projection; Canonical route/loading/native integration (not included in public edition) is separately accepted.

## Accepted staged desktop surfaces

Use the analytic panels (not included in public edition) for hand-sized calculations and the recorded explorer (not included in public edition) for existing first-study observations. Their independent analytic acceptance (not included in public edition) and recorded acceptance (not included in public edition) bind different scopes. These standalone staged surfaces remain accepted historical previews. Canonical desktop source/navigation/lazy-loading and real-textbook controls (not included in public edition) are independently accepted, including cached visits and truthful full-page reload recovery after a controlled local-load failure.
