# Read the residual equation before its source

Read the [connected NN12 chapter](../12_residual_connections_and_path_sums.md), [twelve complete reconstructions](HAND_EXAMPLES.md), [24 exercises](EXERCISES.md) and [full solutions](SOLUTIONS.md) before the actual residual source (not included in public edition) and [concrete contract](API.md). Its bounded independent runnable review (not included in public edition) accepts finite standalone primitive evidence with explicit custody limits; it does not establish a residual trainer, a task study or canonical reader integration.

## Shapes, values and the derivative question

A row is one list of input coordinates. Leading axes enumerate separate uses; the last axis contains features. Width d is the input feature count, h the hidden count and e the output count. A weight matrix maps one feature list to another; a bias is one feature vector reused across every leading position. An independent parameter bank is one named array whose entries define independent function coordinates. A gradient is the derivative of a **specified scalar objective**, not just a change in a displayed value.

The branch first calculates `u@W1+b1`, applies ReLU or tanh coordinatewise, then `H@W2+b2`. The shortcut returns x unchanged for identity or computes `x@S+c` for a learned biased shortcut. S need not be an orthogonal mathematical projection. A declared fixed multiplier m acts on the branch output only; alpha scales that masked branch. Alpha is a branch gain, not a learning rate or retention probability. Pre LN changes branch input u; post LN changes the whole sum. Both use last-axis population variance and epsilon **inside** the square root.

An adjoint dy is the derivative of your already chosen scalar objective with respect to the output. For `L=sum(y*dy)` the stored dy is exactly that objective's seed. If you instead choose a mean, include its divisor in dy once. The residual reverse adds the shortcut and transformed input adjoints and sums shared parameter uses; it introduces no additional division.

For none/pre, q=dy at the residual sum. For post, q is the full LN reverse of dy. Branch seed is alpha*(q*m); shortcut seed is q. d_alpha sums q*m*F before alpha scaling. Pre LN receives the branch's du rather than the final dy. The S gradient uses x, while W1 uses u. These are different paths; moving or detaching a normalizer changes the function and its derivative.

## Complete ordinary-array public example

This ordinary-array example loads the real existing `.py.txt` source through Python's standard source loader. It requires an existing compatible NumPy environment; from repository root use the path as written, or outside that directory use its actual absolute path. Valid learner arrays need no fixture enrollment or agent permission. The complete sketch below has no registered stdout fixture and is not relabeled as a separately observed execution; its first graph matches accepted hand Example 4 and the corresponding retained numerical case. Keep separate practice outputs distinct from the immutable development evidence.

```python-stage
from pathlib import Path
import importlib.machinery
import importlib.util
import sys
import numpy as np

source = Path('staging/nn12_residual_development/residual.py.txt').resolve()
loader = importlib.machinery.SourceFileLoader('learner_residual', str(source))
spec = importlib.util.spec_from_loader('learner_residual', loader)
residual = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = residual
loader.exec_module(residual)

config = dict(input_width=2, hidden_width=2, output_width=2,
              activation='relu', shortcut='projection', projection_bias=True,
              alpha=None, trainable_alpha=True, normalization='none', epsilon=None)
parameters = dict(W1=np.array([[1., 0.], [0., 1.]], dtype=np.float64),
                  b1=np.array([0., 3.], dtype=np.float64),
                  W2=np.array([[2., 1.], [-1., 3.]], dtype=np.float64),
                  b2=np.array([1., -1.], dtype=np.float64),
                  S=np.array([[1., 2.], [0., -1.]], dtype=np.float64),
                  c=np.array([0., 1.], dtype=np.float64),
                  alpha=np.array(0.5, dtype=np.float64))
block = residual.ResidualBlock(config, parameters)
x = np.array([1., -2.], dtype=np.float64)
dy = np.array([2., -1.], dtype=np.float64)  # L=2*y[0]-y[1], without a mean
y, cache = residual.residual_forward(block, x)
dx, gradients = residual.residual_reverse(block, cache, dy)
diagnostics = cache.values
layout = block.layout

replacement_parameters = block.parameters  # detached writable copies
replacement_parameters['b2'][0] += 0.125
replacement = residual.ResidualBlock(dict(block.config), replacement_parameters)
original_dx, original_gradients = residual.residual_reverse(block, cache, dy)
try:
    residual.residual_reverse(replacement, cache, dy)
except residual.ResidualError as error:
    assert (error.operation, error.code, error.field) == (
        'residual_reverse', 'mismatch', 'cache.block')
```

The first graph is exactly accepted NN12 Example4: hand algebra gives Y=(2,13/2), dx=(3/2,-3/2), the complete19-coordinate gradients and d_alpha=1. These are inherited **hand values**, not observed output of this sketch. The original call remains meaningful with its original block after a replacement is constructed. A replacement's cache is another calculation; equal shapes or even an equal digest do not authorize cross-block use. Never modify private banks or assign an updated version in place.

For an identity variant, choose equal widths, `shortcut='identity'`, `projection_bias=False` and omit S/c from parameters. For fixed alpha, choose `trainable_alpha=False`, a finite base float config alpha, and omit the scalar bank. Active pre/post LN requires correctly sized gamma/beta and a positive finite base float epsilon; no LN requires epsilon=None and no gamma/beta. A multiplier is an explicit plain float64 array of exact output shape, not a sampled bit, arbitrary broadcast or rate.

## Line-by-line reading map for the exact372-line candidate

The numbers below are plain source locators, not filesystem link targets. Read each range in residual.py.txt (not included in public edition) in order; blank separators and explanatory comments have no numerical action.

| Lines | What each statement group does and why |
|---|---|
|1–14| Declares source-only scope; imports dataclass/readonly mapping/weak identities, digest/JSON/math and NumPy for a future runtime; exports the three APIs and typed error |
|17–25| Stores stable error code/op/field, formats explanation, and raises one ResidualError; does not return a partial result |
|28–32| Lists the ten required config keys and two private weak registries; these are ordinary ownership records, not approved fixtures |
|35–41| Checks dict container, key types, then exact key set before any config field access |
|44–49| Requires a finite base float, optionally strictly positive, distinguishing structural type from domain |
|52–59| Copies config and checks d/h/e in deterministic type-then-positive order |
|60–69| Validates the three exact enum strings, then both exact booleans; no implicit string or truth-value coercion |
|70–85| Enforces identity width/no bias, one alpha location, and epsilon active/inactive meaning; returns the detached validated dict |
|88–105| Builds active names/shapes in fixed order, calculates C-order coordinate spans, counts shape() alpha as one coordinate and returns immutable tuple layout |
|108–120| Checks ndarray/native float64, exact/nonempty/incoming shape then finite values; returns an independent C-order copy |
|123–126| Makes another owned array and removes its write permission before storing private values |
|129–140| Rejects nonfinite values explicitly, runs arithmetic under over/invalid/divide traps, tolerates ordinary underflow, and maps a trapped fault to range |
|143–154| Canonicalizes config floats as hex, includes layout and little-endian bank bytes in deterministic version SHA; this label is not actual handle identity |
|157–174| Defines an immutable identity handle, validates/copies all declared banks, computes version, then registers the complete block last |
|176–187| Returns readonly config copy, detached bank copies or immutable layout; exposes no private array |
|190–196| Rejects unowned/foreign block identities before reading fields, then checks immutable version metadata |
|199–206| Recursively privately freezes nested cache arrays, or independently detaches them for learner diagnostics |
|209–234| Defines immutable cache metadata; diagnostics validate actual ownership; reverse checks registered cache, unchanged metadata and exact originating block/version |
|237–245| Computes last-axis mean, exact constant correction, centered squares/divisor-width variance; refuses a nonconstant group whose variance falsely rounded to zero |
|246–251| Computes positive sqrt(v+epsilon), centered division and coordinate gain/shift; retains input/moments/scale/h for full LN reverse |
|254–256| Sums all leading parameter uses, or copies a rank-one feature vector; never reduces away its feature axis |
|259–270| Forms gamma*q, its group mean and h-coupled mean, subtracts both statistic paths, divides by captured scale; separately sums gain/shift reuse |
|273–281| Validates owned block, copies X and supplied multiplier or creates ones, and selects the one actual gain value |
|283–286| Sets branch input x or full pre LN(x), retaining its actual matching moments |
|287–294| Computes both affine products/biases, hidden value and declared ReLU/tanh slope, checking each intermediate |
|295–302| Computes unnormalized shortcut x or x@S[+c], fixed masked branch, alpha scaling and residual sum; no shortcut masking |
|303–310| Applies post LN only after the realized sum, then collects every matching forward array including the actual normalizer input |
|311–319| Privately copies complete cache values, detaches output, creates metadata and registers the cache last; returns through finite-arithmetic guard |
|322–328| Validates block/cache before dy type/shape/finiteness and reads captured inputs/banks/gain; never accepts a newly supplied multiplier |
|330–337| Reverses post LN first if active and computes trainable d_alpha from unscaled masked F, including alpha0 |
|338–345| Forms learned dS=x^T*q and optional dc=sum(q), returns q@S^T or unchanged q through the shortcut |
|346–356| Sends alpha*(q*m) into FF, forms H^T*E2/db2, W2 transpose/slopes, u^T*E1/db1 and W1 transpose to du |
|357–361| Reverses pre LN with that du if active and adds the separate shortcut input adjoint; both paths use their actual evaluation points |
|362–372| Checks complete gradient names/shapes/finite values, copies every result and dx, returns once through the arithmetic guard; performs no parameter/cache update or extra objective divide |

## Why local LN is independently checked

This module does not import the old Transformer or NN11 engines. Its local normalizer repeats the accepted mathematical conventions but needs its own implementation gate. The independent scalar reference design (not included in public edition) differentiates ordinary scalar mean/variance/square root with forward dual values; it does not call the candidate's closed reverse. Compare gamma/beta, input and every other bank separately. A same-looking equation or one dot identity cannot establish correct axis, bias reuse, affine upstream or finite refusal.

For constant groups, normalized values are zero, but width>1 still has centered perturbation sensitivity because positive epsilon leaves the mean-removal projector divided by sqrt(epsilon). Width1 has no centered direction. Gamma0 makes input adjoints zero but beta can still have a gradient. Tanh saturation and arithmetic rounding can affect actual derivatives; finite-output guards do not guarantee precision or invertibility.

## Five code-reading checks, with complete answers

1. **Why alpha=None for a trainable gain?** It prevents a second conflicting config value. The one bank is shape(), independently differentiated; fixed alpha has no bank/gradient.
2. **Why an equal-version clone refuses the old cache?** Digest equality describes equal values/layout, while the captured cache binds its actual block identity. The original cache remains valid with its original immutable block.
3. **Which input forms dS under pre LN?** Original x, because the shortcut bypasses N. The W1 gradient instead uses u=N(x).
4. **Why retain F at alpha0?** The derivative with respect to a trainable alpha is sum(q*m*F), before multiplying by alpha. Branch bank gradients can be zero while this derivative is nonzero.
5. **Why must dy contain the objective mean already?** Reverse differentiates the declared scalar objective, sums shared uses and adds routes. Dividing those sums again changes that objective.

## Evidence and integration checkpoint

The development driver (not included in public edition) retained its prescribed reference, binder, root and external commands once. The final numerical review (not included in public edition) and semantic receipt (not included in public edition) state the sixteen cases, 502 coordinate/step FD records per report, 42 typed refusals, six ownership/support controls and six wrong-rule witnesses, and distinguish the actual missing-source guard from source-only failure branches. Inspect the original root report (not included in public edition), external report (not included in public edition) and independent references (not included in public edition) without regenerating them.

Residual bank packing into NN09, optimizer authority, update transactions/checkpoint/resume, sampled masks/RNG, BN buffers and controlled task studies are separate work. The primitive is ordinary learner-usable, but it has no trainer or serialization API. This code does not reproduce a convolutional ResNet or demonstrate training improvement. The designed UI and canonical reader placement have their own evidence boundaries, summarized in the [scope note](SOURCE_AND_SCOPE.md).