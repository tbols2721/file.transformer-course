# Trainable dense networks: code-reading and evidence guide

This guide links the accepted teaching, readable numerical implementation and immutable first study. It is the supporting code-reading guide for NN09; the separate paper inventory remains five. Construction (not included in public edition), teaching (not included in public edition), runnable code (not included in public edition), scientific outcome (not included in public edition), report clarification (not included in public edition) and four designed mechanisms (not included in public edition) have separate acceptances. The recorded explorer has independent recorded-explorer acceptance (not included in public edition); canonical reader installation is independently accepted. All scientific code/records retain their actual historical stage paths.

Start with [the chapter](../09_trainable_deep_dense_networks.md), [sixteen transfer exercises](EXERCISES.md) and [full solutions](SOLUTIONS.md). Read model.py (not included in public edition) beside the forward/reverse equations: `Network` checks the banks, `forward` builds the cache, `objective` computes stable mean loss, and `reverse` traverses every bank at the same old state. The model does not import a training framework. references.py (not included in public edition) supplies separate scalar loops and the unchanged accepted tape/logit routes for checking it. The fixed construction matrices (not included in public edition) supply a fully specified example.

From the repository root, using its existing isolated environment:

```bash
.venv/bin/python -I -B staging/nn09_training/run.py --hand-example --output /tmp/nn09-my-first-hand-example
```

The output directory must be new. Its `hand_example.json` contains every fixed input, bank layout, Z/H, output probability, named gradient/adjoint and flat gradient. Predict the rational ReLU values in the construction contract before reading it. This command performs one fixed forward/reverse calculation and no update or task draw; float64 values are numerical observations under the recorded runtime, not universal decimal stdout.

From an unrelated working directory, the equivalent route is:

```bash
/home/learner/file.oai/.venv/bin/python -I -B /home/learner/file.oai/staging/nn09_training/run.py --hand-example --output /tmp/nn09-my-external-hand-example
```

Continue into training.py (not included in public edition): `Dataset` supplies a role/identity, `Sampler` owns the exact permutation and generator position, and `Trainer` proposes then accepts one complete state. The unchanged [Adam engine](../../../documents/02_adam/adam.py) owns the parameters/moments. Neither a cache nor a separately mutable parameter registry survives as a derivative source after an update. Validation/test data cannot construct a trainer.

For actual fixed-fixture checks, run:

```bash
.venv/bin/python -I -B staging/nn09_training/run.py --preflight --output /tmp/nn09-my-preflight
```

Preflight runs all 342 declared deep finite differences, independent scalar/tape/logit comparisons, fixed short-batch continuation, exact retained optimizer payloads, missing-slot/test guards and actual exception witnesses. Expected fault subdirectories remain failures; their retention is what the check asserts. It draws no rows from the prespecified principal task. The protocol (not included in public edition), tests (not included in public edition) and retained development history (not included in public edition) explain precisely what these checks establish. Keep a failed first directory; a fresh preflight verifies a changed implementation rather than overwriting it.

Only after understanding the model/state should you inspect recording.py (not included in public edition) and the source-captured runner (not included in public edition). Immutable numerical payloads and append-only commit events preserve what calculation happened. The small manifest is derived; a retained commit still counts if its later manifest replacement fails. Exception evidence does not prove power-loss durability. experiment.py (not included in public edition) declares the prespecified finite task/settings without generating them on import or manifest inspection.

A new principal attempt under the frozen 25-run retained-evidence protocol requires an exact independent runnable acceptance and a separate explicit root release with matching scientific/manifest hashes. Author preflight and teaching acceptance do not authorize another such attempt. The release rules govern only the immutable, prespecified 25-run evidence protocol. You may use the public `Network` and `Dataset` interfaces with your own arrays to build and train a separate practice network without agent approval; keep its outputs separate from the accepted evidence. Event/source/release machinery is experiment provenance, not access security. No performance gate, tuning, retry, best-seed selection or general accuracy guarantee follows from this package. The observed outcomes are separately retained and reported.

The four desktop panel specifications (not included in public edition) are separately accepted teaching plans. Their native implementation has independent staged desktop acceptance; canonical reader integration remains pending. Mutable learner prose/browser assets are separate from the fixed scientific inventory; accepted source/observations will not be silently renamed or rehashed for publication.


## Read code in the order of the mathematics

Use [NN06](../06_array_reverse_mode.md), [NN07](../07_minibatches_and_held_out_evaluation.md), [NN08](../08_initialization_and_signal_propagation.md), and the chapter's exact main 072–074 prerequisite links. First predict every shape and derivative by hand. In `model.py`, read `Network` and its `layout`, then `pack`/`restore`, `forward`, `objective`, `reverse` and `evaluate`. These are the real public functions, not a hypothetical adapter. Packing fixes coordinate meaning; forward caches belong to one version; dO contains the only batch-mean denominator; reverse keeps every bank at that same version.

Next read `training.py`: `Dataset`, `Sampler`, `Trainer.propose`, `Trainer.accept`, `Trainer.from_state`, `choose_dense` and `TestGate`. The [unchanged Adam implementation](../../../documents/02_adam/adam.py), [unchanged array tape](../array_autodiff/engine.py) and [stable logits](../../../projects/09_stable_logits/stable_logits.py) remain original reference files. Sampler and Adam clones propose one owned state; retention/acceptance is distinct from the derivative. Read recording/bootstrap only after that numerical assembly. A parameter vector alone is not continuation state.

## Read the first outcomes without drawing another task

The observed report (not included in public edition) exposes all 25 final train/validation outcomes, the 20 dense candidates, all five seed contexts and every sealed test slot. The compact full-precision report projection (not included in public edition), first attempt (not included in public edition), first inventory (not included in public edition), root release (not included in public edition) and one retained replay (not included in public edition) bind different provenance stages. The root release was consumed by that one first attempt; these links do not authorize another principal study.

Use the four designed mechanisms (not included in public edition) for stipulated hand calculations. Use the separate observed-record preview (not included in public edition) for existing saved epoch/snapshot/prediction values; its separate independent recorded-explorer acceptance (not included in public edition) is complete; canonical reader acceptance is complete. Its 6,199,931-byte asset is route-lazy and does not evaluate a model, fill unrecorded test slots or draw a new grid. The original staged previews retain their historical routes. The canonical chapter and report now have separately accepted source-bound desktop controls, loading and navigation.

## Read-only replay commands and the actual execution limit

From repository root, with an absent output name:

```bash
.venv/bin/python -I -B staging/nn09_training/run.py --replay staging/nn09_training/principal_history/001_first_principal_attempt --output /tmp/nn09-learner-replay-001
```

From an unrelated working directory:

```bash
cd /tmp
/home/learner/file.oai/.venv/bin/python -I -B /home/learner/file.oai/staging/nn09_training/run.py --replay /home/learner/file.oai/staging/nn09_training/principal_history/001_first_principal_attempt --output /tmp/nn09-learner-external-replay-001
```

Both commands operate on retained data and need fresh output paths. The single actual full post-principal replay was from repository root; it compared all 11,250 accepted updates, 75 snapshots and eleven sealed predictors with zero task draws and an unchanged first inventory. The external full replay command above is a supported path proposal, not an additional execution claim. Root/external fixed hand-example and preflight checks have actual accepted evidence. No extra replay or science suite was run to prepare this guide.

## Historical scientific package and current publication boundary

The frozen 20-source map includes original stage-bound plan/protocol/fixtures, numerical/state/writer/runner/tests and unchanged reference engines. Its paths are part of the first source-captured identity. Do not copy `run.py` into this learner directory, invent `results.json`/wrapper substitutes, edit a digest or rerun principal for relocation. The protocol's original pre-release status sentences remain scientific history. This current guide distinguishes their accepted settings from later execution and publication gates. Mutable prose/modules are separately bound, and central owns source registration, loaders/builds and final delivery promotion.
