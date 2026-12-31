# Stable finite-logit probabilities and log loss

This teaching project computes ordinary float64 vector softmax log
probabilities and a fixed-target log loss by hand. Its purpose is to connect
the exact support/derivative/attainment proofs with explicit numerical
range and underflow behavior. It supplies no optimizer or confidence bound.

Start with the [full lesson and twelve solutions](../../lessons/09_information_and_learning/073_stable_log_sum_exp_softmax_and_log_loss.md), then inspect
the [implementation](stable_logits.py), [protocol](PROTOCOL.md), observed limits (historical report omitted), saved source-bound results (not included in this public edition) and
[meaningful tests](test_stable_logits.py). Exact support and optimizer
boundaries are proof statements, not deductions from a small computed loss.

## Run from a declared context

From the repository root, using the existing NumPy environment:

```bash
.venv/bin/python -I -B projects/09_stable_logits/demo.py
.venv/bin/python -I -B projects/09_stable_logits/test_stable_logits.py
.venv/bin/python -I -B projects/09_stable_logits/demo.py --logits=0,-1000 --target=0,1
```

The demo and tests load their colocated helper by an explicit path derived
from __file__, so they work without putting the current directory on the
import path. The CLI first interprets its decimal arguments as stored
float64; this conversion can itself round intended values. With the default
logits(0,1,2) and last-class one-hot target, the demonstration prints:

```text
stable log probabilities ['-2.407606', '-1.407606', '-0.407606']
stable target loss 0.407606
stored probability zeros 0
finite target optimizer exists False
optimizer flag describes target support, not these logits' stationarity
```

The false flag says the one-hot target's exact objective has no finite logit
minimizer. It does not mean the finite calculation failed. For the binary
underflow command, the stable target loss prints1000.000000 while its
second stored probability is0. The exact probability is still positive.

From an external directory such as `/tmp`, use complete absolute paths:

```bash
/home/learner/file.oai/.venv/bin/python -I -B /home/learner/file.oai/projects/09_stable_logits/demo.py
/home/learner/file.oai/.venv/bin/python -I -B /home/learner/file.oai/projects/09_stable_logits/test_stable_logits.py
```

The demo and tests resolve the helper beside their own source file, so
these absolute-path commands work from an external working directory.

For a notebook or another script, load the module from an explicit file path
instead of assuming a bare import from the repository root:

```python
import importlib.util
from pathlib import Path
import sys
import numpy as np

filename = Path("/home/learner/file.oai/projects/09_stable_logits/stable_logits.py")
spec = importlib.util.spec_from_file_location("course_stable_logits", filename)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
result = module.cross_entropy(np.array([0., 1., 2.], dtype=np.float64),
                              np.array([0., 0., 1.], dtype=np.float64))
print(f"{result.value:.6f}")
```

Expected output:

```text
0.407606
```

This import recipe is verified separately from the lesson's two exact-output
examples. Both examples and this recipe are executed in the publication
verification receipt.

## Algorithm and exact claims

Compute m=max z, d=z−m, s=sum exp(d), then log p=d−log s. At least one
centered exponential is1 in exact arithmetic, so the denominator is positive.
Compute loss as log s+sum(t_i(−d_i)); it avoids taking log of a stored
probability which may underflow. The helper's centered_log_normalizer is
log s, not the original A(z)=m+log s. Caller inputs are copied, outputs own
their storage, and dataclass freezing does not make contained arrays immutable.

Exact derivatives are p−t and diag(p)−ppᵀ. The Hessian quadratic form is a
weighted variance, with exact nullspace span{1} for finite real logits.
Positive-target finite minimizers are log(t)+c1. If a target coefficient
is zero, every finite exact p still has full support, so no finite minimum
exists; the entropy infimum is approached by diverging relative logits.
Computed zeros under underflow do not change those theorems.

## Deliberate API boundaries

Both logits and targets must be exact base np.ndarray/native float64 vectors
of the same length at least2, with finite values. Targets must be nonnegative
and their stored values must sum to one exactly as binary rationals. One-hot
and half/quarter fixtures meet this policy; three stored approximations to
one-third do not. The exact uniform target is mathematically valid. This
conservative API does not make general soft labels or label smoothing
invalid; reusable classification interfaces need their own declared mass/
normalization policy.

The helper accepts read-only/strided ordinary arrays. It rejects subclass,
dtype/shape/domain violations and nonfinite intermediates. Finite opposite
extreme logits can exceed the supported subtraction range. Exponential and
division underflow are allowed and separately counted. A huge common offset
can erase input differences before normalization; no stabilization recovers
already lost distinctions. Rounded derivatives are not machine certificates
of exact support, rank, stationarity or optimizer attainment.
