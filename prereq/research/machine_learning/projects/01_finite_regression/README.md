# Finite regression: fit, choose, seal, then read the held-out result

This project connects [ML01: finite risk and data roles](../../lessons/ml01_supervised_tasks_risk_and_splits.md)
with [ML02: least squares and QR](../../lessons/ml02_linear_regression_with_qr.md).
Read those explanations and their solved exercises first. Here the same ideas
become a runnable, inspectable experiment with retained observations.

The **one authorized first study is complete and independently accepted** at
result SHA256 `09d3da46bb3691c3d4ac7c52cb619d8ae440e886e03dd7ad571da0a65884c376`.
Its validation rule selected the constant predictor `g(x)=2.15`, even though the
affine predictor had lower training error. The report (not included in public edition) explains the
actual numbers and their limits. This additive learner package is a review
candidate; learner/relocation acceptance and canonical publication are separate.
Nothing here authorizes a second study.

## Start with the mathematical question

We observe a feature, `X`, and predict a target, `Y`, before seeing that target.
The stipulated law is `X` uniform on `{0,1,2}`, independent `E` uniform on
`{-1,+1}`, and `Y=1+X+E`. Thus there are six possible `(x,y)` pairs, each with
mass `1/6`: `(0,0),(0,2),(1,1),(1,3),(2,2),(2,4)`.

For a predictor `g`, **population risk** is the mean loss under this law;
**empirical risk** is the average loss over specified observed rows. A finite
law can be enumerated exactly, but a finite dataset's mean is a different
quantity. ML01's identity for ordinary squared risk is

`R(g)=Σ_x q(x)v(x)+Σ_x q(x)(g(x)−μ(x))²`,

where `q(x)` is the input mass, `μ(x)=E[Y|X=x]=1+x`, and `v(x)=1`.
It follows by expanding `(g−Y)²` around `μ`; the cross term has conditional
mean zero. The first term equals `1` here. An unrestricted predictor equal
to the conditional mean has ordinary squared risk `1`; the fixed constant
`2` has risk `1+2/3=5/3`. These are properties of the stipulated law, not
estimates from the study or test-based comparisons between fitted candidates.

The empirical fit minimizes ordinary squared error. The reported selection
and test loss instead is

`ℓ(g(x),y)=(clip(g(x),0,4)−y)²/16`.

Finite raw predictions must be checked **before** clipping. Supported targets
are in `[0,4]`; consequently both clipped prediction and target are in that
interval, their absolute difference is at most `4`, and this loss is in `[0,1]`.
Dividing a general raw squared error by `16` alone gives no such guarantee.
The record keeps raw SSE/MSE explicitly separate.

## What fitting a constant and a line means

For training targets `y₁,…,y_m`, the constant minimizes `Σ_i(y_i−c)²` at their
mean. Differentiating gives `2mc−2Σ_i y_i=0`. The affine model predicts
`a+b x` with parameter order `[a,b]` and design rows `[1,x]`. Its residual is
`r=y−Aθ`; a stationary point satisfies `Aᵀr=0`. For any perturbation `d`,

`‖r−Ad‖²=‖r‖²+‖Ad‖²`

at that stationary point, proving global minimality. Full column rank gives
unique parameters. These statements concern the training objective, not the
choice of a better predictor on future data.

The Python adapter uses the unchanged [accepted QR source](accepted_qr/qr.py).
In exact full-rank algebra, `A=QR` and the solve is `Rθ=Qᵀy`; it does not
invert `AᵀA`. The runtime uses base float64 arrays and the accepted solver's
finite-range, shape and numerical-rank contracts. Its heuristic rank cutoff
is not a universal rank certificate. A solve rejection stops the experiment;
it does not trigger a new threshold, seed, fit or fallback.

## Run the learner operations

Use the existing course environment: the retained record requires Python
`3.14.8`, NumPy `2.5.3`, Linux `aarch64`. Full replay intentionally rejects a
different recorded runtime rather than silently weakening its contract.
No installation or new data generation is needed. From the course root:

```bash
.venv/bin/python -B staging/ml/first_module/projects/01_finite_regression/demo.py
.venv/bin/python -B staging/ml/first_module/projects/01_finite_regression/replay_portable.py
.venv/bin/python -B staging/ml/first_module/projects/01_finite_regression/replay_portable.py --replay
```

- `demo.py` derives the three-row hand fixture with exact fractions, checks the
  accepted QR solve against it, and reads a small retained-result summary. It
  creates no role datasets or sampled streams. Those hand rows include `(0,1)`
  and `(1,2)`, outside the principal support; they are raw-array algebra only.
- `replay_portable.py` without a flag verifies fixed package hashes and prints
  recorded metadata. It does not execute the scientific backend or recompute
  the experiment.
- `--replay` runs the unchanged full stored-record verifier. Deterministic
  refitting from **stored** training rows, seal/validation reconstruction,
  selected stored test evaluation and finite-law enumeration are permitted.
  It never asks a PRNG for new observations or reserves a study output.

The hand demonstration prints `a=7/6`, `b=1/2`, residuals
`[-1/6,1/3,-1/6]`, SSE `1/6`, and MSE `1/18`; the constant has MSE `2/9`.
The full replay prints `PASS: full unchanged verifier replay from stored data;
no streams generated`, the matching runtime, and zero forbidden generation calls.
An input mismatch produces `BLOCKED` and a nonzero exit status.

An external working directory is supported because inputs are located relative
to these scripts, not the caller's directory:

```bash
/home/learner/file.oai/.venv/bin/python -B /home/learner/file.oai/staging/ml/first_module/projects/01_finite_regression/replay_portable.py --replay
```

The absolute command above names this host's current package. After an approved
byte-preserving relocation, use the new script path with the same interpreter.
Do not change the frozen experiment's settings or invoke `--principal` to learn
from this record. Use the [publication mapping](PUBLICATION_MAPPING.md) for the
separate publisher/reviewer procedure.

## Follow the actual code in authority order

| File | What to read and why |
|---|---|
| [data.py](data.py) | `Row`, `Dataset`, `require_role`, support validation, canonical bytes and fingerprints distinguish values from role/purpose/identity. Equal `(x,y)` values across roles are legitimate; shared row identities are rejected. |
| [risk.py](risk.py) | Finite-law arithmetic, checked bounded loss and Hoeffding interval arithmetic keep a loss definition distinct from its sampling interpretation. |
| [models.py](models.py) | `fit_constant` and `fit_affine` require training data; `predict_raw`, `evaluate` and `raw_fit_diagnostics` keep clipping and raw diagnostics separate. QR receives `[1,x]` columns and ordered targets. |
| [workflow.py](workflow.py) | `select_and_seal` reconstructs both training-only fits, compares validation loss, and seals full custody. `TestGate.evaluate` validates the seal and consumes access before calling the delayed factory. A failed first factory still consumes its gate. |
| [runner.py](runner.py) | `validate_approval` checks exact source/plan/settings/review custody; the once-authorized `_run` journal reserves its output exclusively and retains completed or partial state. `verify_record` reconstructs a complete record using retained data, without calling `generate_role`. |
| [source_loader.py](source_loader.py) | Captures the entire local closure plus QR before initializing any backend, then compiles those exact bytes. It ignores stale local bytecode and evicts pre-existing backend modules; subsequent phase checks reject source drift. |
| [inventory.py](inventory.py) | The explicit thirteen-key scientific namespace excludes additive learner files. Twelve Python files are executed; protocol is bound but not executed. |
| [experiment.py](experiment.py), [verify.py](verify.py) | Guarded native CLI entrypoints. The original `experiment.py --check` is a stored-data operation but still has historical root-relative evidence dependencies. |
| [preflight.py](preflight.py), [test_project.py](test_project.py) | Fixed development oracles and rejection paths. Development evidence is separate from the retained principal study; learner operations do not rerun these suites. |
| [replay_portable.py](replay_portable.py), [demo.py](demo.py) | Additive learner entrypoints; pinned local evidence copies make the retained record usable without changing the scientific closure. |

## Why the portable wrapper is separate

The native loader finds a root through `WORKSPACE_SCOPE.md`, obtains QR from
`projects/06_numerical_qr/qr.py`, and the native verifier opens the immutable
plan and clearance at **historical staged paths**. Running from `/tmp` in this
existing workspace works, but relocating just the project folder would not.
That dependency remains part of the unchanged scientific source.

The wrapper captures hash-pinned package-local files, makes a disposable root
marker and tree under the temporary directory, and copies identical scientific,
QR, plan and clearance bytes into the paths required by that unchanged verifier.
The tree's `staging/` names are temporary compatibility names, not a dependency
on the original stage. There are no symlinks, path rewrites in the original
record/approval, or new scientific inventory keys. The wrapper forbids PRNG
construction and study-generation entrypoints during backend operations,
checks retained input bytes again afterwards, and removes its temporary tree.
It writes temporary copies only; the package inputs remain unchanged.

Copies of dated plan/reviews use `.md.txt` to preserve historical wording and
avoid treating their old links or status statements as current lessons. The
frozen [protocol](PROTOCOL.md) and inventory retain their original pre-study
wording/flags. The subsequent [implementation clearance](provenance/SCIENTIFIC_IMPLEMENTATION_CLEARANCE.md.txt),
Root release (not included in this public edition),
[first-execution record](provenance/FIRST_PRINCIPAL_EXECUTION.json) and
[independent results acceptance](provenance/RESULTS_ACCEPTANCE.md.txt) provide
their distinct later gates; historical documents are not rewritten.

Local hashes and public guards establish reviewed workflow consistency. They
are not signed authorization, a security boundary against deliberate interpreter
mutation, proof of every installed standard-library/NumPy dependency, or proof
that deterministic seeded rows are independent ideal iid samples.

## Check your understanding

1. Why did the lower-training-error affine model lose selection?
2. Why is `raw_mse/16` not a general substitute for the declared clipped loss?
3. Does full replay draw the `738` test examples again?
4. What would changing the recorded test loss after inspecting it invalidate?

**Solutions.** (1) Selection uses validation normalized loss; `0.06265625` is
less than `0.06401483106437314`. Training loss fits parameters, not the selector.
(2) Without clipping, an arbitrary finite prediction can have error exceeding
`4`; the `[0,1]` premise is lost. In this record predictions happen to stay in
range, so normalized means equal raw means divided by `16`, but that equality
does not establish a general bound. (3) No: it reads retained rows and
recalculates deterministic quantities. (4) It would break record/seal custody
and the predeclared fixed-loss/selected-predictor interpretation. A new loss
after seeing the test is not covered by the original conditional bound.
