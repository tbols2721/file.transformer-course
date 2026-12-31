# Reconstruct lookup and masked recurrence

<span id="code-guide" data-nn14-reading-body="guide"></span>

This guide reconstructs the lookup/masked-tanh API with an accepted first twenty-four-check outcome; tests 05/06 are linear reference-only groups. Begin with the [sequence chapter](../14_sequence_networks_and_temporal_gradients.md), especially examples 1–7/9/12 and reconstruction practices A–C. The mathematical gates in examples 10/11 are taught but are not implemented here. No trainer, optimizer, gated cell, task data or browser process is part of this package.

## Read the API before the loops

`sequence.py` imports NumPy and defines functions; it performs no numerical call at import. Public functions are:

| API | Inputs | Return and meaning |
|---|---|---|
| `embedding_forward(ids,table)` | exact int64 ndarray `(B,T)`; exact float64 table `(V,D)` | independent X `(B,T,D)` and opaque saved cache |
| `embedding_reverse(cache,seeds)` | matching lookup cache; float64 `(B,T,D)` | table derivative `(V,D)`; repeated occurrences add |
| `rnn_forward(inputs,initial,wx,wh,bias,active)` | float64 `(B,T,D)`, `(B,H)`, `(D,H)`, `(H,H)`, `(H)`; bool `(B,T)` | states `(B,T,H)`, final `(B,H)`, opaque cache |
| `rnn_reverse(cache,seeds,final_seed=None)` | matching recurrence cache; float64 `(B,T,H)` and optional `(B,H)` | dictionary `inputs,initial,wx,wh,bias`, matching source shapes |
| `token_mean_weights(valid)` | bool `(B,T)` | separate `(B,T)` weights with valid entries `1/N`; refuse N=0 |

No implicit dtype conversion, token gradient, objective reduction or sequence detach occurs. An ndarray subclass is refused. Noncontiguous arrays are admitted and copied. All dimensions are positive; zero-length members use an all-false row, not a zero-sized time axis. B/T at most16, V at most64, D/H at most16, any admitted array at most4096 elements; recurrence work check is B*T*H*(D+H)<=1,000,000. These are explicit educational admission limits, not performance measurements. Masks may have holes; a later true entry resumes from the frozen state. Prefix length masks are one common subset.

Every float input must be finite, including padding and seeds. Every product, additive intermediate and returned gradient is checked finite. An active finite product/sum can overflow and raise `FloatingPointError`; tanh is not allowed to hide infinite preactivation. Underflow/rounding follows float64 and Python scalar arithmetic, with no bit-identical cross-platform claim. Inactive rows branch before candidate arithmetic, so admitted finite extreme padding is unused. No caller-array mutation occurs even on an error; errors return no partial numerical output.

## 1. Lookup and transpose

In `embedding_forward`, `b,t` select an occurrence and `v=int(ids[b,t])` selects its table row; `d` copies a feature. This is chapter `X[b,t,d]=E[I[b,t],d]`. Forward validates every ID, even padded positions. Reverse allocates a zero bank once and executes `bank[v,d] += seeds[b,t,d]`. Reconstruct example1 before reading test01: expected row2 `(6,8)`, not `(5,6)`. Dense one-hot Fraction selection in `references.py` takes a different route to the same transpose.

## 2. A coordinate of the recurrent cell

In `rnn_forward`, mathematical state h0 is history index0. Time loop t writes index t+1. For one active batch row and coordinate j, start z at bias[j], add `inputs[b,t,d]*wx[d,j]` for each d, and add `history[b,t,k]*wh[k,j]` for each old hidden coordinate k. Apply tanh once. All j use the same old row; the loop does not overwrite it while computing another coordinate. For an inactive row copy the whole old row and skip both product loops.

The output is a copy of history indices1..T; final is a separate copy of indexT. Modifying either does not modify the saved forward. Example2's identity activation is an exact algebra reference only: this API always uses tanh. Test07 uses a zero tanh trajectory where the local derivative is exactly1; test08 adds nonzero states so this special case cannot hide missing derivatives.

## 3. Manual reverse by coordinate

Initialize future to final_seed, or zero. Descend t. For every j, add the direct seed and future seed. Inactive rows send that entire sum into previous; they do not assume direct seeds are zero. For an active row, multiply by `1 - history[b,t+1,j]**2`. Accumulate:

```text
dx[b,t,d] += dz[j]*old_wx[d,j]
dwx[d,j]  += old_input[b,t,d]*dz[j]
previous[b,k] += dz[j]*old_wh[k,j]
dwh[k,j]  += old_history[b,t,k]*dz[j]
db[j]     += dz[j]
```

These are scalar versions of the chapter outer products and transposed maps. The banks live across every time/batch loop. After the final reverse step, future is initial-state derivative. Test11 is an exact inactive identity: initial2, three direct seeds1/2/3 and final4 give dh0=10, with every input/parameter bank zero. A loss mask must change the supplied seeds; the core must not infer it from the state mask.

## 4. Caches and old values

Private `_Cache` stores typed shape/byte snapshots and a module identity stamp. Saved bytes are immutable; reverse reconstructs read-only views internally. Forward copies inputs and reverse copies seeds. Reverse returns fresh derivative arrays on every call, allowing two distinct objectives on one saved graph. It accepts no current parameter argument, so it deliberately differentiates the saved old model even after caller arrays change. It refuses a cache of the wrong operation or from another module instance. It does not claim hostile deserialization protection: private Python internals/forged private cache objects are outside this trusted educational API. There is no version registry, save/load or mutable training engine.

Tests13/14 change every caller input/output/returned gradient and check the next reverse remains the saved result. The accepted finite run includes these ownership checks, not a license to reverse a different intended forward. For chunks with a fixed parameter version, pass later dh0 into earlier final_seed and add parameter banks (test16). Detach omits that passed seed (test17). Reset changes the forward initial state. Use a fresh forward for a different computation and its matching cache for reverse.

## 5. Independent checks and proposed use

The reference file never imports `sequence`. `linear_polynomial` builds symbolic monomial maps, evaluates exact Fractions and differentiates exponents; it has no reverse recurrence. `lookup_dense` builds an explicit one-hot matrix and its transpose. `forward_jacobian` carries a full tangent vector at every scalar node through a forward traversal, not a reverse sweep. It is an expensive tiny-fixture reference, not a second production API; only declared trusted fixtures are supplied.

Test08 compares all five derivative banks against the forward Jacobian for B=2,T=3,D=2,H=3, nonzero initial states, signed direct seeds and a final seed. Test09 composes lookup with that independent Jacobian and dense transpose; tests10/11/12 distinguish padding, inactive arbitrary seeds and resumed masks. Test24 uses a fixed central directional step1e-6 with absolute difference limit2e-8, separate from exact rational checks and 3e-12 mixed numerical tolerances. These are the fixed finite comparison tolerances, not universal error guarantees.

Ordinary fixed-case practice command from the workspace root:

```text
/usr/bin/python3 -I -B staging/nn14_sequence_development/test_sequence.py
```

The command is provided for reconstructing the fixed cases. The accepted first outcome covers those named fixtures only. Separate gated, composition, task and desktop evidence now exist; none silently extends this primitive API, and the task study demonstrates no successful payload memory. See the chapter’s complete reading route.


## Current finite evidence and next reading

Read the accepted initial outcome (not included in public edition) for the exact twenty-four-check boundary. The [gated guide](GATED_GUIDE.md), [composition guide](COMPOSITION_GUIDE.md), [task guide](TASK_GUIDE.md), first study report (not included in public edition) and [interpretation](INTERPRETATION.md) extend the reading route with their own scopes. Ordinary public function calls with your own arrays require no agent approval; keep practice outputs separate from immutable study evidence.
