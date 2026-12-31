# Reconstruct the function before using the trainer

Read [the tutorial](TUTORIAL.md), draw the graph, then use the source-reading route below. The generic implementation is real and its fixed development outcomes are reviewed. The snippets here are newly authored, source-inspected examples, not newly executed evidence. Ordinary separate practice requires no agent approval; keep its outputs separate from immutable course records.

## 1. Read one hidden bank as six named operations

Open model.py (not included in public edition). Start at `ExtendedNetwork.__init__`: examples are rows, weights are composed 2-D banks, each bank has one feature bias, each hidden bank has one activation/normalization/dropout specification. Inputs are copied into owned float64 arrays. `parameters()` returns copies. `layout` lists W,b,γ,β in bank order; `pack` uses that list in row-major order. `weight_mask` selects W only. Output banks have W/b without hidden specifications.

Follow `_cache` in order: `Zk=h@W+b`; select none/LN/BN; retain μ,c,v,s,h; retain `Uk`; activate and retain `Hk`; retain `Sk`; multiply to `Tk`; finally retain `O`. The lowercase cached h is normalized preactivation; uppercase H is activated output. Training requires explicit uint8 binary masks where q<1. The model performs no RNG draw. Evaluation accepts no masks and requires exactly the declared calibrated BN realms. Functional training BN without realms computes a differentiable batch but proposes no running-state publication.

Follow `reverse` in reverse bank order. Predict the output-bank shapes first. Then inspect saved S and slope, γ multiplication, normalization paths and shared affine sums, and incoming dense derivatives. The returned mapping has `flat`, named `gradients` and named `adjoints`. It owns detached numerical arrays; a cache belongs to its actual network/version. `cache_values` returns copies for your inspection.

## 2. A complete source-inspected forward/reverse example

From repository root, launch a fresh project interpreter for a **separate practice process**. `-I` does not place the source directory on the import path, so the explicit path insertion below is intentional. Do not copy files into the frozen implementation folder. The current direct imports are `model` and `dependencies` in that folder; use a fresh process to avoid unrelated module-name collisions.

```python-stage
from pathlib import Path
import sys
import numpy as np

root = Path.cwd()  # this example is launched from the repository root
source = root / "staging/dense_training_extensions_development"
sys.path.insert(0, str(source))
import model

W = (np.array([[1.0]], dtype=np.float64),
     np.array([[1.0, -1.0]], dtype=np.float64))
b = (np.array([0.0], dtype=np.float64),
     np.array([0.0, 0.0], dtype=np.float64))
network = model.ExtendedNetwork(
    W, b, ("relu",),
    (model.NormSpec("batch", 3.0, 0.5),),
    (model.DropoutSpec(0.5),),
    (np.array([2.0], dtype=np.float64),),
    (np.array([2.0], dtype=np.float64),))
X = np.array([[1.0], [3.0]], dtype=np.float64)
y = np.array([0, 1], dtype=np.int64)
M = (np.array([[1], [0]], dtype=np.uint8),)
O, cache = model.forward_train(network, X, masks=M)
loss = model.objective(O, y)
back = model.reverse(network, cache, loss.dlogits)
values = model.cache_values(network, cache)
# Predict O, h1, U1, H1, T1 and every gradient by hand first.
print(O, loss.value, back["gradients"], sep="\n")
```

Save that snippet to a **new practice script outside the scientific folder**, then invoke its absolute path with `.venv/bin/python -I -B /absolute/path/to/your_practice_script.py` from repository root. This is a concrete import route, not a fixed stdout promise. Floating reductions may leave small residuals in mathematically zero coordinates. Compare against the exact p-based hand derivation with an appropriate stated tolerance. This snippet contains no trainer, stream or accepted BN buffer; count-zero inference cannot be inferred from its functional batch call.

## 3. Add one complete ordinary training transition

Read training.py (not included in public edition) in this order: `Regularization`, `regularized_gradient`, `optimizer_trial`, `ExtendedTrainer.__init__`, `propose`, `accept`, `state_dict`/`from_state`, and the inference/selection methods. The unchanged [Adam](../../../documents/02_adam/adam.py), NN09 Dataset (not included in public edition) and NN11 normalization (not included in public edition) are reused through dependencies.py (not included in public edition); their definitions are inspectable, not opaque replacements for the equations.

After the preceding snippet, this source-inspected extension describes one separate fixed-mask practice step:

```python-stage
from dependencies import Dataset
from training import ExtendedTrainer, Regularization

data = Dataset("train", X, y, ("train:practice0", "train:practice1"), 2)
trainer = ExtendedTrainer(
    network, data, epochs=1, batch_size=2,
    fixed_orders=[[0, 1]],
    mask_seeds=(11,),
    fixed_masks=([[[1], [0]]],),
    alpha=0.01, beta1=0.5, beta2=0.75, epsilon=0.01,
    regularization=Regularization("none", 0.0))
old = trainer.to_wire()
proposal = trainer.propose()
assert trainer.to_wire() == old  # private proposal has not published
trainer.accept(proposal)        # no recording writer is required
checkpoint = trainer.inference_checkpoint()
evaluation = checkpoint.evaluate(data, "train")
state = trainer.state_dict()
restored = ExtendedTrainer.from_state(state, data)
assert restored.to_wire() == trainer.to_wire()
```

This is another source-inspected practice example, not a claim it was run for this teaching packet. It is structurally the already-tested hand model/API. Its single epoch is exhausted after that batch; a further `propose()` should refuse. The accepted BN count is positive for inference. `evaluate` uses evaluation normalization/dropout, so its loss need not equal the training-batch loss. Restoring preserves values in fresh objects; never reuse the old proposal/cache handles on `restored`.

## 4. Locate the state you must preserve

In state.py (not included in public edition), `partitions` implements actual-row cuts and BN singleton merging. `EpochSampler` owns order, epoch/cursor and either fixed orders or full PCG state. `MaskStream` owns retention, width, count/cursor and either fixed masks or full PCG state. `q=1` returns no mask and retains zero draws. `StoppingPolicy` is optional; F's controller is disabled.

In `ExtendedTrainer.propose`, read the order before trying to condense it: copy/restore old bundle → take private rows → check singleton → draw private masks → old-parameter forward/loss/reverse → penalty → cloned Adam candidate → candidate network → private BN proposals/commits → row-weighted accounting → complete candidate validation. Old live state stays unchanged throughout. `accept` performs one serial bundle publication; `reject` consumes the proposal without publication.

`inference_checkpoint()` stores model plus BN buffers. `selected_checkpoint()` requires an accepted validation-selection decision. `propose_validation(validation)` only runs when an enabled controller is pending at a committed epoch boundary; accepting it advances the controller without advancing batches/streams. Validation and test are not stream/calibration data. Read checkpoint.py (not included in public edition) for typed canonical state reconstruction after you understand this numerical contract.

## 5. Inspect saved values before optional recording machinery

REFERENCES.json (not included in public edition) has `scalar.forward/reverse`, `array_tape`, `scalar_trajectory.records[0:6]` and the six saved `PCG` rows. These are fixed development references. Candidate step 1 (not included in public edition) and resumed step 3 (not included in public edition) expose the actual old/proposed/accepted state and observation. The root check receipt (not included in public edition) states the executed coverage; independent saved review (not included in public edition) distinguishes audited saved arrays from assertion-only outcomes.

No rerun is needed to read these values. The optional writer (not included in public edition) records failed/completed observations and accepted events; `recover(writer)` resolves an already-recorded but unpublished candidate. That boundary is important for evidence custody but is not part of the first learner forward/reverse exercise. It provides no adversarial, threaded or crash-atomicity promise.

The optional comparison/control group 19 remains unselected. Nothing in this guide licenses rewriting immutable records, rebuilding references or claiming a training advantage. Separate learner practice remains ordinary public API usage.
