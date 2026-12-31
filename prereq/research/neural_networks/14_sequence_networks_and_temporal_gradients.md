# Sequence networks and temporal gradients

<!-- steps-layer: 2026-12-08 -->

This chapter has a step-by-step layer added on 2026-12-08. The original text is unchanged. After each content section there is a "Step by step" part that slows the section down: how to say each formula aloud, which questions to ask about it, the arithmetic by hand with one operation per step, the same calculation in Python explained line by line (plain loops first, then NumPy, then PyTorch), and a picture. Run every snippet yourself and write down your prediction before you run it. Two small recurrent networks are used throughout: a scalar one (one number of state, so that every adjoint fits in a table) and a two-unit one (so that "matrix times state" is a real matrix product). The snippets re-type the small pieces they need and follow this chapter's equations; the chapter's own companion source files (linked from its Checkpoint) are not part of this checkout, so no snippet imports them. The layer ends with the comparison that the rest of this repository builds on: a recurrent route can grow with sequence length, while one dense self-attention layer connects positions in constant path length when its mask permits the connection.

<span id="chapter" data-nn14-reading-body="chapter"></span>

A recurrent model reuses one set of parameters along an ordered graph. This chapter derives that graph before introducing its implementation and finite task evidence. The twelve worked examples below are hand calculations; they do not stand for trained memory. Separate lookup/tanh, gated-cell and head/loss implementations have accepted finite checks. The first fixed delayed-copy study completed all twelve runs, but every selected model predicted the constant triple `[1,1,1]`: 25% token accuracy and 6.25% complete-triple accuracy on both test cohorts. A completed training run is therefore kept distinct from successful payload retention. The full research roadmap remains broader than this chapter.

## Learning goals

Reconstruct a recurrent computation from its initial state; distinguish token, time, batch and feature axes; derive the transpose of a lookup; add all temporal uses of a shared parameter; compute the initial-state gradient; distinguish masks and objective weights; derive full reverse rules for a specified LSTM and GRU; explain carry, reset and detach; design a check that could falsify a wrong recurrence.

## Mental model

Unroll time into distinct state nodes while keeping each parameter bank as one shared object. Forward passes values along those edges; reverse adds every arriving sensitivity before returning along an edge. A copied inactive state still has an identity derivative. A loss coefficient decides how strongly an output seeds reverse; it does not decide whether a state transition exists. A gate adds a specified graph, not a guarantee of memory.

## Prerequisites

Start with [recurrences and initial conditions](../../lessons/02_algebra/015_sequences_sums_and_recurrences.md), [vectors](../../lessons/03_linear_algebra/021_vectors_and_shapes.md), [matrices](../../lessons/03_linear_algebra/023_matrices_and_linear_maps.md), and [tensor axes](../../lessons/03_linear_algebra/030_tensors_shapes_and_contractions.md). Then read [Jacobians](../../lessons/05_calculus/045_multivariable_derivatives_and_jacobians.md), [reverse accumulation](../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md), [array storage](../../lessons/07_scientific_python/061_array_storage_shapes_strides_and_indexing.md), [matrix derivatives](../../lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md), [rounding](../../lessons/07_scientific_python/063_floating_point_rounding_and_error.md), and [NumPy ownership](../../lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md). [NN02](02_gradients_and_backpropagation.md), [NN04](04_gradient_audits_and_numerical_failures.md), [NN06](06_array_reverse_mode.md), [NN08](08_initialization_and_signal_propagation.md), and [NN09](09_trainable_deep_dense_networks.md) develop chain rules, audits, shared parameter uses, signal propagation and saved old values. NN08 connects to singular-value foundations; this chapter does not infer product norms from eigenvalues alone. [NN07 generalization](07_minibatches_and_held_out_evaluation.md), [NN10 stored masks](10_regularization_dropout_and_stopping.md), and [NN11 normalization/state](11_normalization_and_state.md) supply evaluation and state context. The [NN roadmap](README.md) and [main map](../../COURSE_MAP.md) retain the wider prerequisites.

Residual identity paths and convolutional weight sharing provide useful comparisons; neither is required to import the recurrent API. The Transformer notebooks provide another comparison: their scaled lookup, token-loss and decoding conventions are distinct. Follow the actual notebook and code routes below rather than transplanting an interface by name.

## Speaking the language

A **sequence** is an ordered list. Order is part of the input. A **token** is an item represented here by a discrete integer index, not a differentiable scalar magnitude. An **embedding** is a learned table of feature vectors. A **recurrent state** summarizes a prefix according to the learned function; it need not store the prefix losslessly. A **parameter** is reused across examples and times. A **cache** stores the particular values needed to differentiate a particular forward call. None of these three objects is interchangeable.

Read \(h_{t-1}\) as “h at the previous time”; \(\bar h_t\) as “the adjoint of h at time t”, meaning \(\partial L/\partial h_t\); \(\odot\) as “elementwise multiply”; \(A^\mathsf T\) as “A transpose”; \(\sum_t\) as “sum over all declared times”. A **Jacobian** lists how each output coordinate changes with each input coordinate. **BPTT**, backpropagation through time, is reverse accumulation on an unrolled graph. It is not a different chain rule.

| Symbol | Meaning and shape |
|---|---|
| \(B,T,V,D,H\) | Positive batch size, maximum times, vocabulary size, embedding features, hidden features |
| \(I\) | Integer token IDs, shape \((B,T)\), each in \(0,\ldots,V-1\) |
| \(E,X\) | Table \((V,D)\); gathered sequence \((B,T,D)\) |
| \(h_0,h_t\) | Initial and current row states \((B,H)\) |
| \(W_x,W_h,b\) | Input matrix \((D,H)\), recurrent matrix \((H,H)\), bias \((H)\) |
| \(m_{bt}\) | Boolean state-active mask, one for a real step, zero for a frozen step |
| \(s_t\) | Direct output seed \((B,H)\), already including the chosen loss weighting |

Mathematical time is 1 through \(T\); Python index `t` is 0 through `T-1`. The saved cache array `history` has shape `(B,T+1,H)`: `history[:,0,:]` is \(h_0\), and `history[:,t+1,:]` is \(h_{t+1}\). The separately returned array `states` has shape `(B,T,H)` and excludes the initial state: `states[:,t,:]` is \(h_{t+1}\), so its first entry is \(h_1\). A direct seed at returned index t attaches to saved history index t+1. We use **row vectors**: \(xW_x+hW_h\). Thus a reverse row seed multiplies \(W^\mathsf T\). Scalars may use ordinary multiplication; batch/feature axes must not silently switch convention.

## Lookup is a linear map in the table, not in the ID

For fixed IDs,
\[
X_{btd}=E_{I_{bt},d}.
\]
Introduce the one-hot selection matrix \(S\) with one row for each pair \((b,t)\), one column for each vocabulary entry, and \(S_{(b,t),v}=1\) exactly when \(I_{bt}=v\). Flattened lookup is \(X=SE\). The reverse is \(\bar E=S^\mathsf T\bar X\):
\[
\bar E_{vd}=\sum_{b,t:I_{bt}=v}\bar X_{btd}.
\]
That is **scatter-add**: repeated IDs add into the same row. Assignment overwrites a route and computes a different derivative. The integer index has no gradient in this API. Differentiating a continuous mixture of table rows would define a different model. A padding token still has a valid ID; whether its lookup receives a gradient depends on subsequent state/loss semantics, not its spelling.

### Step by step: looking up rows, and sending gradients back to the rows that were used

This part slows down the lookup `X[b,t,d] = E[I[b,t], d]` and its reverse, the scatter-add, on the chapter's worked example 1.

**How to think about it.** To turn `(B,T,D)` into the matrix in `X = SE`, use zero-based indices and flatten the pair `(b,t)` into `row = b*T + t`. Time changes fastest: the first T rows belong to batch member 0, the next T to member 1. Call the flattened result `X_flat`: its shape is `(B*T,D)`. The selection matrix has shape `(B*T,V)`, so `X_flat = S @ E` has shapes `(B*T,V) @ (V,D) = (B*T,D)`. Recover `X[b,t,d]` from `X_flat[b*T+t,d]`; this reshape does not remove the temporal edges of the later recurrence.

Words used. A **token ID** is a whole number that names an item of the vocabulary. The **embedding table** `E` has one row per ID; a row is a short list of numbers, the item's **features**. A **lookup** copies, for each position of the sequence, the row named by that position's ID. **Scatter-add** is the reverse operation: each position's gradient row is added into the table row it was copied from.

**Say it aloud.**

- `X[b,t,d] = E[I[b,t], d]`: "X at b, t, d equals E at row I of b, t, column d". By meaning: "for sequence b at time t, take the ID stored there, go to that row of the table, and copy feature d".
- `X = S E`: "X equals S times E", where S is the selection matrix with a single 1 in each row. By meaning: "each output row picks one table row".
- `Ē = Sᵀ X̄`: "E bar equals S transpose times X bar". The bar is read "bar" and means "the adjoint of": `Ē` holds the derivative of the objective with respect to every table entry.
- `Ē[v,d] = Σ_{b,t: I[b,t]=v} X̄[b,t,d]`: "E bar at v, d is the sum, over the positions whose ID is v, of X bar at that position, feature d". By meaning: "one table entry collects that feature's gradient from every place where its row was used".
- Do not say "the gradient with respect to the token". The ID is a whole number chosen from a list; there is no small change of an ID. The gradient is with respect to the table's entries.

**How to think about it.**

1. What kind of object is each thing? `I` is a table of whole numbers. `E` is a table of real numbers, shape (vocabulary, features). `X` is real, shape (batch, time, features).
2. What is fixed and what varies? The IDs are fixed data. The table entries are parameters. So the map "table → X" is what gets differentiated, and that map is linear: each entry of X is a copy of one entry of E.
3. What happens when an ID repeats? The same row is used twice. This is the first weight sharing of the chapter: one parameter row, several uses. As in every case of sharing, the uses' gradients add.
4. Which rows get a gradient from this lookup? Only rows whose ID occurred. Unused rows get zero from the lookup. **Weight tying** means using one parameter object in several places. A tied output layer reuses the embedding table to compute output scores, so its use adds gradients to the same table, including rows absent from the input. Equal-valued separate tables are not tied.
5. What would break it? An ID outside `0 ... V−1`. Python lists and NumPy arrays accept negative indices from `−V` through `−1`: these count from the end and silently select a valid row for an invalid token ID. An integer index below `−V` or at least V raises `IndexError`. For the three-row table below, `E[-1]` selects row 2, `E[-3]` selects row 0, and `E[-4]` fails. Check the token-ID range before indexing.
6. What is it not saying? Neighbouring IDs are not similar items. ID 1 and ID 2 can have unrelated rows.

**By hand, every step.** Worked example 1: `E` has rows `E[0] = (0, 0)`, `E[1] = (1, −1)`, `E[2] = (2, 1)`. The IDs are `(2, 1, 2)`. The seeds (one gradient row per position) are `(1, 2)`, `(3, 4)`, `(5, 6)`.

1. Position 0 has ID 2: copy `E[2] = (2, 1)`.
2. Position 1 has ID 1: copy `E[1] = (1, −1)`.
3. Position 2 has ID 2: copy `E[2] = (2, 1)` again.
4. Lookup result: `X = ((2, 1), (1, −1), (2, 1))`.
5. Reverse. Start with `Ē` all zero: three rows `(0, 0)`.
6. Position 0 came from row 2: add its seed `(1, 2)` into `Ē[2]`: `(0+1, 0+2) = (1, 2)`.
7. Position 1 came from row 1: add `(3, 4)` into `Ē[1]`: `(3, 4)`.
8. Position 2 came from row 2: add `(5, 6)` into `Ē[2]`: `(1+5, 2+6) = (6, 8)`.
9. Result: `Ē[0] = (0, 0)`, `Ē[1] = (3, 4)`, `Ē[2] = (6, 8)`.
10. Check by the objective. The scalar objective here is "sum of seed times looked-up value": `1·2 + 2·1 + 3·1 + 4·(−1) + 5·2 + 6·1 = 2 + 2 + 3 − 4 + 10 + 6 = 19`. Raise `E[2][0]` from 2 to 3: positions 0 and 2 both change, and the objective becomes `1·3 + 2 + 3 − 4 + 5·3 + 6 = 25`. The change is `25 − 19 = 6`, which is `Ē[2][0]`. An overwrite would have predicted 5.

**In Python, line by line.**

<!-- run:NN14-01 -->
```python
import numpy as np

E = np.array([[0.0, 0.0],
              [1.0, -1.0],
              [2.0, 1.0]])              # the table: 3 rows (vocabulary), 2 features each
ids = np.array([2, 1, 2])               # three positions; ID 2 appears twice

X = np.zeros((3, 2))
for pos in range(3):                    # lookup: copy the row named by the ID
    X[pos] = E[ids[pos]]
    print(f"position {pos}: ID {ids[pos]} -> row {X[pos].tolist()}")

seeds = np.array([[1.0, 2.0],
                  [3.0, 4.0],
                  [5.0, 6.0]])          # dX: one seed row per position

dE = np.zeros_like(E)
for pos in range(3):                    # reverse: add each seed into the row it came from
    dE[ids[pos]] += seeds[pos]
    print(f"position {pos}: add {seeds[pos].tolist()} into dE[{ids[pos]}]  ->  dE[{ids[pos]}] = {dE[ids[pos]].tolist()}")
print("dE by the loop:")
print(dE)

dE_add_at = np.zeros_like(E)
np.add.at(dE_add_at, ids, seeds)        # NumPy's unbuffered add: repeated indices accumulate
print("np.add.at equals the loop:", np.array_equal(dE_add_at, dE))

dE_wrong = np.zeros_like(E)
dE_wrong[ids] += seeds                  # looks the same; repeated indices do NOT accumulate
print("dE_wrong[ids] += seeds gives:")
print(dE_wrong)

# the one-hot matrix S: lookup is S @ E and the reverse is S.T @ seeds
S = np.zeros((3, 3))
S[np.arange(3), ids] = 1.0
print("S =")
print(S)
print("S @ E equals the lookup:", np.array_equal(S @ E, X), "  S.T @ seeds equals dE:", np.array_equal(S.T @ seeds, dE))
```
<!-- out:NN14-01 -->
```text
position 0: ID 2 -> row [2.0, 1.0]
position 1: ID 1 -> row [1.0, -1.0]
position 2: ID 2 -> row [2.0, 1.0]
position 0: add [1.0, 2.0] into dE[2]  ->  dE[2] = [1.0, 2.0]
position 1: add [3.0, 4.0] into dE[1]  ->  dE[1] = [3.0, 4.0]
position 2: add [5.0, 6.0] into dE[2]  ->  dE[2] = [6.0, 8.0]
dE by the loop:
[[0. 0.]
 [3. 4.]
 [6. 8.]]
np.add.at equals the loop: True
dE_wrong[ids] += seeds gives:
[[0. 0.]
 [3. 4.]
 [5. 6.]]
S =
[[0. 0. 1.]
 [0. 1. 0.]
 [0. 0. 1.]]
S @ E equals the lookup: True   S.T @ seeds equals dE: True
```

- `E = np.array(...)`: the table, shape (3, 2). `ids = np.array([2, 1, 2])`.
- First loop: `X[pos] = E[ids[pos]]` copies one row. The printed lines are steps 1 to 3.
- `dE = np.zeros_like(E)`: the gradient starts at zero, with the table's shape.
- Second loop: `dE[ids[pos]] += seeds[pos]` adds a seed row into the row it came from. Say "add into d E at the row named by the ID". The third printed line shows row 2 growing from `[1, 2]` to `[6, 8]`.
- `np.add.at(dE_add_at, ids, seeds)` does the same without a loop. It is NumPy's "unbuffered" in-place add: when an index repeats, every occurrence is added.
- `dE_wrong[ids] += seeds` looks like the same thing and is not. NumPy first computes `dE_wrong[ids] + seeds` for all three positions from the old (zero) rows and then stores the three results; the two results for row 2 are stored one after the other, and the last one wins. Row 2 ends as `[5, 6]`.
- `S[np.arange(3), ids] = 1.0` builds the selection matrix: row `pos` has its 1 in column `ids[pos]`. Then `S @ E` is the lookup and `S.T @ seeds` is the scatter-add: the transpose rule of chapter NN13, section 5, for this layer.

**Common mistake.** The line `dE[ids] += seeds` with repeated IDs. The real output above shows the wrong answer: row 2 is `[5. 6.]` where the correct value is `[6. 8.]`. No error is raised and the shape is right. How to notice: test with a sequence in which an ID repeats and with seeds that differ; with all IDs different the two forms agree. The repair: `np.add.at(dE, ids, seeds)` or an explicit loop with `+=`.

**Why a researcher cares.** Every language model starts with this lookup. The Transformer paper's section 3.4 says the model uses "learned embeddings to convert the input tokens and output tokens to vectors of dimension d_model", and it shares that table with the output layer, which adds a second kind of use whose gradient also adds (worked example 8 below). The main tutorial introduces the lookup in [chapter 5, section 5.3](../../../tutorial/05_sequences_before_transformers.md#53-embeddings-and-the-context-problem). For the lookup contribution, a row receives zero gradient when its ID is absent from the inputs; repeated occurrences contribute a sum. A tied output layer adds its own contribution, even for IDs absent from the inputs. In worked example 8, input ID 1 selects `E_1 = 2`, but the output `y = E_1 E_0` also uses `E_0 = 1`. Thus `∂y/∂E_0 = E_1 = 2` although ID 0 was not looked up.

## Unroll the recurrence before differentiating

Our vanilla cell is
\[
z_t=x_tW_x+h_{t-1}W_h+b,\qquad h_t=\tanh(z_t).
\]
The affine part produces \((B,H)\). Bias adds to every batch row. Tanh acts coordinate by coordinate, with derivative \(1-\tanh^2(z)\). The same \(W_x,W_h,b\) objects occur in every unrolled cell. Drawing several boxes does not create several trainable copies.

This architecture is inspired by the copied hidden context in [Elman’s 1990 primary paper, pages 182–184](https://cogsci.ucsd.edu/~rik/courses/readings/elman90-fsit.pdf). Its experimental activation/training details are not our tanh/full-BPTT implementation. Here we specify our own graph and differentiate that entire graph.

**A notation note for the text below.** The bias vector b and the batch index written b in a sum are different objects. To keep them separate, call the batch index β. For hidden feature j, the bias contribution at time t is `b̄[j] += Σ_{β=0}^{B−1} z̄[β,t,j]`: add that feature's seed over batch rows, then accumulate over time. The head bias uses `b̄_y[j] += Σ_β ā[β,t,j]` in the same way. For two seed rows `(1,2)` and `(3,4)`, the bias contribution is `(1+3,2+4) = (4,6)`, not a sum over features.

Suppose the objective gives direct seeds \(s_t\). Start the future contribution at zero after \(T\). Descend from \(T\) to 1:
\[
\begin{aligned}
g_t&=s_t+\bar h_t^{\mathrm{future}},\\
\bar z_t&=g_t\odot(1-h_t^2),\\
\bar x_t&=\bar z_tW_x^\mathsf T,\\
\bar W_x&\mathrel{+}=x_t^\mathsf T\bar z_t,\\
\bar W_h&\mathrel{+}=h_{t-1}^\mathsf T\bar z_t,\\
\bar b&\mathrel{+}=\sum_b\bar z_{bt},\\
\bar h_{t-1}^{\mathrm{future}}&=\bar z_tW_h^\mathsf T.
\end{aligned}
\]
Each outer product sums over batch, and `+=` sums over time. After time 1 the remaining future seed is \(\bar h_0\). If the caller also supplies a direct final-state seed, add it to the future seed at \(T\) exactly once. A direct final-state seed and the direct seed of the last output may represent two objective edges into the same state; both count.

Why add first? \(h_t\) influences both its own loss and the next cell. Differentiating only its local loss drops a graph edge. Why use saved \(h_{t-1}\) and old matrices? An update changes the function being differentiated. Reverse for an old forward must use its old values; a new forward gets a new cache.

**A notation note for the text below.** **Logits** are raw scores fed into softmax or sigmoid to obtain probabilities. For the prediction head, `a_t = h_t W_y + b_y` has shape `(B,C)`. For each batch row, `p_t = softmax(a_t)` is the class-probability row: `p_t[j] = exp(a_t[j]) / Σ_k exp(a_t[k])`. For two logits `(0,0)`, it is `(1/2,1/2)`. The target `y_t` is a one-hot row of the same shape. Say `p_t − y_t` as "predicted class probability minus the target indicator". The derivation in the following layer explains this seed; the linked stable log-loss lesson explains how to evaluate the loss without overflowing.

To obtain a seed from a prediction head, declare logits \(a_t=h_tW_y+b_y\), with \(W_y\) shaped `(H,C)` for C classes. For softmax cross-entropy and one-hot target \(y_t\), logit seed is \(p_t-y_t\), multiplied by the chosen objective weight. Then direct \(s_t=\bar a_tW_y^\mathsf T\), \(\bar W_y\mathrel{+}=h_t^\mathsf T\bar a_t\), and \(\bar b_y\mathrel{+}=\sum_b\bar a_t\). A final-only classifier seeds one final state; a next-token objective seeds multiple times. The initial code accepts those seeds without implementing the head or stable loss. Use the existing [stable softmax/log-loss lesson](../../lessons/09_information_and_learning/073_stable_log_sum_exp_softmax_and_log_loss.md) rather than exponentiating unrestricted logits. **Teacher forcing** means supplying observed prior tokens during a sequence-decoding training objective; using model-generated prior tokens at inference defines different inputs. That later task/decoding policy is not silently included in this recurrence primitive.

**A notation note for the text below.** A real square matrix A is **normal** if `AᵀA = AAᵀ`; otherwise it is **nonnormal**. The word describes these two matrix products, not a probability distribution. Stage 5 checks the distinction on worked example 5.

### Full Jacobian products and what a norm can tell you

For a single row perturbation, write \(D_t=\operatorname{diag}(1-h_t^2)\). Then
\[
\delta h_t=\delta h_{t-1}W_hD_t,
\quad \delta h_T=\delta h_k(W_hD_{k+1})\cdots(W_hD_T).
\]
Reverse applies the transposes in reverse order. For Euclidean operator norm,
\[
\|\delta h_T\|_2\le\|\delta h_k\|_2\prod_{t=k+1}^T\|W_hD_t\|_2
\le\|\delta h_k\|_2\prod_{t=k+1}^T\|W_h\|_2\|D_t\|_2.
\]
This is an upper bound, not an equality or proof of a learned memory. At zero tanh state \(D_t=I\); near saturation diagonal factors can be small. A large weight can amplify some directions while tanh suppresses others. Eigenvalues describe asymptotic powers of a fixed matrix, not every finite product with varying diagonal factors. Nonnormal matrices can grow transiently despite small eigenvalues. Gradient clipping bounds the norm of the gradient vector passed to the optimizer; it does not bound the forward state, change the mathematical derivative, or generally bound an optimizer's final update.

### Step by step: one recurrent step, three steps, backpropagation through time, and the product of Jacobians

**By hand, every step.** Derive the head's seed for one batch row and one time. Suppress those indices. Let c be the target class, `Z = Σ_k exp(a_k)`, `p_c = exp(a_c)/Z`, and `y_j = 1` for j = c and 0 otherwise.

1. Start with cross-entropy `L = −log(p_c)` for the one-hot target.
2. Substitute p and use the logarithm of a quotient: `L = −log(exp(a_c)) + log(Z) = −a_c + log(Z)`.
3. Differentiate the first term in score `a_j`: `∂(−a_c)/∂a_j = −y_j`.
4. Differentiate the second term by the chain rule: `∂log(Z)/∂a_j = (1/Z) exp(a_j) = p_j`.
5. Add the terms: `∂L/∂a_j = p_j − y_j`. A fixed objective weight multiplies this whole seed once. With logits `(0,0)` and target class 0, the seed is `(1/2−1,1/2−0) = (−1/2,1/2)`.

**Say it aloud.** "The target score contributes minus its indicator; the log of the normalizing sum contributes its class probability. Their sum is probability minus target."

**In Python, line by line.** Predict both seed signs before running. The central differences recompute only the scalar loss.

<!-- run:NN14-24 -->
```python
import numpy as np

a = np.array([0.0, 0.0])
target = 0
p = np.exp(a - a.max())
p /= p.sum()
y = np.eye(2)[target]


def loss(scores):
    shift = scores.max()
    return shift + np.log(np.exp(scores - shift).sum()) - scores[target]


eps = 1e-6
fd = []
for j in range(len(a)):
    delta = np.zeros_like(a)
    delta[j] = eps
    fd.append((loss(a + delta) - loss(a - delta)) / (2 * eps))
print("probabilities:", p.tolist(), "target:", y.tolist())
print("p - y:", (p - y).tolist())
print("forward finite differences:", np.round(fd, 8).tolist())
```
<!-- out:NN14-24 -->
```text
probabilities: [0.5, 0.5] target: [1.0, 0.0]
p - y: [-0.5, 0.5]
forward finite differences: [-0.5, 0.5]
```

- Subtracting `a.max()` keeps the exponentials bounded without changing softmax. `p /= p.sum()` normalizes the probabilities; `np.eye(2)[target]` selects the one-hot target row.
- `loss` evaluates `log(Z) − a_c` with the same stable shift. Each `delta` changes just one score; the loop checks both derivative coordinates without using `p − y` to form its estimates.

This part slows down the whole section in six stages: (1) one step of the cell by hand; (2) three steps with the state carried, and the unrolled picture; (3) backpropagation through time on three steps with a table of adjoints, first with exact fractions and then with tanh; (4) the gradient of the shared weight as a sum over time steps; (5) the temporal gradient as a product of Jacobians, measured over 50 steps; (6) gradient clipping by norm.

Words used. A **recurrent network** keeps a vector `h`, the **hidden state**, and updates it once per input. **Unrolling** means drawing one copy of the update for each time step. An **adjoint** `h̄_t` is the derivative of the objective with respect to `h_t` (chapter NN06). **Backpropagation through time (BPTT)** is reverse-mode differentiation of the unrolled graph. `tanh` ("tanch" or "tan-h") is the hyperbolic tangent: a smooth increasing function with values between −1 and 1, `tanh(0) = 0`, and slope `1 − tanh²(z)`.

A note on conventions before any arithmetic. This chapter writes vectors as rows and puts the matrix on the right: `x W_x + h W_h`. The main tutorial's chapter 5 and PyTorch write vectors as columns and put the matrix on the left: `W_x x + W_h h`. The two describe the same network when the matrices of one are the transposes of the matrices of the other. A snippet below shows the three forms giving the same numbers.

#### Stage 1: one step by hand

**Say it aloud.** `z_t = x_t W_x + h_{t−1} W_h + b`, `h_t = tanh(z_t)`.

- Symbol by symbol: "z at t equals x at t times W x, plus h at t minus one times W h, plus b. h at t equals tanh of z at t."
- By meaning: "mix the new input into the hidden coordinates, mix the old state into the same coordinates, add a bias, and squash each coordinate into the range from −1 to 1."
- Read `h_{t−1}` as "h at the previous time" and `W_h` as "W sub h", the **recurrent matrix**: the matrix that carries the state from one step to the next.
- Entry j of the row `h W_h` is `Σ_k h[k]·W_h[k][j]`: "the sum over k of h at k times W h at k, j". Row k of `W_h` says what old unit k sends to each new unit.
- Do not say "the RNN has a layer per word". It has one cell, used once per word.

**How to think about it.**

1. What kind of object is each thing? `x_t` is a row of D numbers; `h_{t−1}`, `z_t`, `h_t`, `b` are rows of H numbers; `W_x` is a (D, H) table; `W_h` is an (H, H) table.
2. What are the two inputs of one step? The new input and the old state. What is its one output? The new state.
3. What is fixed and what varies with t? The three parameters are fixed. The input and the state vary.
4. Why tanh? It keeps every state entry between −1 and 1, so repeated updates cannot make the state grow without limit. The price appears in stage 5: its slope is below 1 everywhere except at 0.
5. What is the smallest example? `H = D = 1`: all seven objects in item 1 have one entry, so the cell can use scalar arithmetic. Stage 3 uses it.
6. What is it not saying? The state is not a copy of the past inputs. It is whatever the fixed-size update kept of them.

**By hand, every step.** `D = 2`, `H = 2`. `W_x = [[0.5, 1.0], [−0.5, 0.0]]`, `W_h = [[0.5, −0.5], [1.0, 0.5]]`, `b = (0, 0.1)`, `h_0 = (0, 0)`, `x_1 = (1, 0)`.

1. `x_1 W_x`, entry 0: `1·0.5 + 0·(−0.5) = 0.5`. (Row `x_1` times column 0 of `W_x`.)
2. `x_1 W_x`, entry 1: `1·1.0 + 0·0.0 = 1.0`.
3. `h_0 W_h`: both entries are `0·(...) + 0·(...) = 0`.
4. Add the three rows entry by entry: `z_1 = (0.5 + 0 + 0, 1.0 + 0 + 0.1) = (0.5, 1.1)`.
5. Apply tanh to each entry (with a calculator or `math.tanh`), rounding to four decimal places: `tanh(0.5) ≈ 0.4621`, `tanh(1.1) ≈ 0.8005`.
6. `h_1 ≈ (0.4621, 0.8005)`. The program retains full precision between steps; the hand display rounds each result.
7. Check the sizes: a row of 2 times a (2, 2) table gives a row of 2; three rows of 2 add to a row of 2. Check the range: both entries lie between −1 and 1.

#### Stage 2: three steps with the state carried

**By hand, every step.** Continue with `x_2 = (0, 1)` and `x_3 = (1, 1)`. The state computed at one step is the "old state" of the next.

1. Step 2, input part: entry 0: `0·0.5 + 1·(−0.5) = −0.5`; entry 1: `0·1.0 + 1·0.0 = 0`.
2. Step 2, state part, entry 0: `h_1[0]·W_h[0][0] + h_1[1]·W_h[1][0] ≈ 0.4621·0.5 + 0.8005·1.0 = 0.23105 + 0.8005 = 1.03155 ≈ 1.0316`.
3. Step 2, state part, entry 1: `h_1[0]·(−0.5) + h_1[1]·0.5 ≈ 0.4621·(−0.5) + 0.8005·0.5 = −0.23105 + 0.40025 = 0.1692`.
4. `z_2 ≈ (−0.5 + 1.0316 + 0, 0 + 0.1692 + 0.1) = (0.5316, 0.2692)`.
5. `h_2 ≈ (tanh 0.5316, tanh 0.2692) ≈ (0.4866, 0.2629)`.
6. Step 3, input part: entry 0: `1·0.5 + 1·(−0.5) = 0`; entry 1: `1·1.0 + 1·0.0 = 1.0`.
7. Step 3, state part, entry 0 is approximately `0.4866·0.5 + 0.2629·1.0 = 0.2433 + 0.2629 = 0.5062`. Entry 1 is approximately `0.4866·(−0.5) + 0.2629·0.5 = −0.2433 + 0.13145 = −0.11185`. Using the unrounded state, the program prints this entry rounded to four places as −0.1118.
8. `z_3 ≈ (0 + 0.5062 + 0, 1.0 − 0.1118 + 0.1) = (0.5062, 0.9882)`.
9. `h_3 ≈ (0.4669, 0.7566)` (four decimal places).
10. Notice: `x_1` is not an input of step 3. It reaches `h_3` only through `h_1` and then `h_2`.

**Picture.** On the left, the cell drawn once, with a dashed arrow that feeds its output back in. On the right, the same cell drawn three times. Look at the arrow labels: every solid blue arrow is `W_x`, every dashed orange arrow is `W_h`, and every cell adds the same `b`. Three boxes, one set of parameters.

![Left: one cell with an input arrow labelled W x and a feedback arrow labelled W h. Right: the cell copied for times one, two and three, each copy fed by its input through W x and by the previous state through W h](../../figures/NN14_unrolled.png)

**In Python, line by line.** Plain Python lists and loops.

<!-- run:NN14-02 -->
```python
import math

W_x = [[0.5, 1.0],
       [-0.5, 0.0]]                 # shape (D=2, H=2): row d holds what input feature d sends to each hidden unit
W_h = [[0.5, -0.5],
       [1.0, 0.5]]                  # shape (H=2, H=2): row k holds what old hidden unit k sends to each new one
b = [0.0, 0.1]
xs = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]   # three inputs, one per time step
h = [0.0, 0.0]                      # h_0, the initial state

for t, x in enumerate(xs, start=1):
    from_input = [sum(x[d] * W_x[d][j] for d in range(2)) for j in range(2)]      # x W_x
    from_state = [sum(h[k] * W_h[k][j] for k in range(2)) for j in range(2)]      # h W_h
    z = [from_input[j] + from_state[j] + b[j] for j in range(2)]
    h_new = [math.tanh(z[j]) for j in range(2)]
    print(f"t={t}  x={x}  h_prev={[round(v, 4) for v in h]}")
    print(f"     x W_x = {[round(v, 4) for v in from_input]}   h W_h = {[round(v, 4) for v in from_state]}   b = {b}")
    print(f"     z = {[round(v, 4) for v in z]}   h = tanh(z) = {[round(v, 4) for v in h_new]}")
    h = h_new                       # carry the state to the next step
```
<!-- out:NN14-02 -->
```text
t=1  x=[1.0, 0.0]  h_prev=[0.0, 0.0]
     x W_x = [0.5, 1.0]   h W_h = [0.0, 0.0]   b = [0.0, 0.1]
     z = [0.5, 1.1]   h = tanh(z) = [0.4621, 0.8005]
t=2  x=[0.0, 1.0]  h_prev=[0.4621, 0.8005]
     x W_x = [-0.5, 0.0]   h W_h = [1.0316, 0.1692]   b = [0.0, 0.1]
     z = [0.5316, 0.2692]   h = tanh(z) = [0.4866, 0.2629]
t=3  x=[1.0, 1.0]  h_prev=[0.4866, 0.2629]
     x W_x = [0.0, 1.0]   h W_h = [0.5062, -0.1118]   b = [0.0, 0.1]
     z = [0.5062, 0.9882]   h = tanh(z) = [0.4669, 0.7566]
```

- `W_x`, `W_h`: lists of rows. `W_x[d][j]` is what input feature d sends to hidden unit j.
- `h = [0.0, 0.0]` is `h_0`. `for t, x in enumerate(xs, start=1):` visits the inputs with t counting from 1.
- `from_input = [sum(x[d] * W_x[d][j] for d in range(2)) for j in range(2)]` is the row `x W_x`: for each hidden unit j, add over the input features d.
- `from_state` is the row `h W_h`, in the same way with the old state.
- `z` adds the two rows and the bias; `h_new` applies `math.tanh` to each entry.
- `h = h_new` is the recurrence: the new state becomes the old state of the next pass. Without this line every step would start from `h_0`.
- The printed numbers are those of the hand calculation.

The same three steps in NumPy in both conventions, and in PyTorch.

<!-- run:NN14-03 -->
```python
import numpy as np
import torch

W_x = np.array([[0.5, 1.0], [-0.5, 0.0]])       # (D, H), row-vector convention of this chapter
W_h = np.array([[0.5, -0.5], [1.0, 0.5]])       # (H, H)
b = np.array([0.0, 0.1])
xs = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])     # (T, D)

h = np.zeros(2)
row_states = []
for x in xs:
    h = np.tanh(x @ W_x + h @ W_h + b)          # row vector times matrix
    row_states.append(h)
print("row convention    :", np.round(np.array(row_states), 6).tolist())

h = np.zeros(2)
col_states = []
for x in xs:
    h = np.tanh(W_x.T @ x + W_h.T @ h + b)      # matrix times column vector: the SAME numbers, transposed
    col_states.append(h)
print("column convention :", np.round(np.array(col_states), 6).tolist())

rnn = torch.nn.RNN(input_size=2, hidden_size=2, nonlinearity="tanh", batch_first=True).double()
with torch.no_grad():
    rnn.weight_ih_l0.copy_(torch.tensor(W_x.T))  # PyTorch stores (H, D): the transpose of ours
    rnn.weight_hh_l0.copy_(torch.tensor(W_h.T))
    rnn.bias_ih_l0.copy_(torch.tensor(b))
    rnn.bias_hh_l0.zero_()
    out, last = rnn(torch.tensor(xs).reshape(1, 3, 2))   # (batch 1, time 3, features 2)
print("torch.nn.RNN      :", np.round(out[0].numpy(), 6).tolist())
print("parameters:", sum(p.numel() for p in rnn.parameters()), "for 3 time steps; for 300 time steps: the same", sum(p.numel() for p in rnn.parameters()))
```
<!-- out:NN14-03 -->
```text
row convention    : [[0.462117, 0.800499], [0.486571, 0.262872], [0.466946, 0.756573]]
column convention : [[0.462117, 0.800499], [0.486571, 0.262872], [0.466946, 0.756573]]
torch.nn.RNN      : [[0.462117, 0.800499], [0.486571, 0.262872], [0.466946, 0.756573]]
parameters: 12 for 3 time steps; for 300 time steps: the same 12
```

- `np.tanh(x @ W_x + h @ W_h + b)`: one step in this chapter's row convention. `@` between a row and a table is the vector-matrix product.
- `np.tanh(W_x.T @ x + W_h.T @ h + b)`: the column convention with transposed matrices (`.T`). The printed states are equal.
- `torch.nn.RNN(input_size=2, hidden_size=2, ...)` is PyTorch's layer. It stores its matrices in the column convention, so the snippet copies `W_x.T` and `W_h.T` into `weight_ih_l0` and `weight_hh_l0`. It has two bias vectors; one receives `b`, the other zero.
- `rnn(torch.tensor(xs).reshape(1, 3, 2))`: input shape (batch 1, time 3, features 2). `out[0]` holds the three states.
- Last line: the layer has 12 parameters (4 + 4 + 2 + 2) whether the sequence has 3 steps or 300.

#### Stage 3: backpropagation through time, with a table of adjoints

**Say it aloud.** The section's reverse rules, read once each.

- `g_t = s_t + h̄_t^future`: "g at t equals the direct seed at t plus the future seed". By meaning: "everything that the objective feels through `h_t`: directly, and through all later states".
- `z̄_t = g_t ⊙ (1 − h_t²)`: "z bar at t equals g at t times, one minus h at t squared, entry by entry". By meaning: "pass the sensitivity back through the tanh, whose slope is one minus its output squared".
- `W̄_h += h_{t−1}ᵀ z̄_t`: "add into W h bar the outer product of the old state with z bar". By meaning: "this step's contribution to the shared matrix: what went in, times what came back".
- `h̄_{t−1}^future = z̄_t W_hᵀ`: "the seed sent to the previous state is z bar times W h transpose".
- Do not say "the gradient at time t" for a parameter. A parameter has one gradient; time steps contribute terms to it.

**How to think about it.**

1. In which order? This implementation goes forward from time 1 to T and saves every state. Reverse goes from T down to 1. Checkpointing, explained in the chunk-boundary section, can recompute some states instead of retaining them all.
2. What arrives at `h_t`? Two things: the direct seed from a loss at time t (if any) and the seed sent back by step `t+1`. They are added first, then passed through the tanh. The state has two uses, so its adjoint is a sum.
3. What does each step produce? Four things: `z̄_t`; a contribution to each parameter gradient; the input's gradient `x̄_t`; and the seed for the previous state.
4. Which values does it need? The saved `h_t` (for the slope), the saved `h_{t−1}` and `x_t` (for the parameter contributions), and the parameters as they were in the forward pass.
5. What is left at the end? The seed sent back from step 1: that is `h̄_0`, the gradient of the initial state.

**By hand, every step.** First with exact numbers: the chapter's worked example 2, where the identity replaces tanh. `x = (1, 2, 0)`, `W_x = 1`, `W_h = 1/2`, `b = 0`, `h_0 = 0`, objective `L = h_3`.

1. Forward. `h_1 = 1·1 + 0·(1/2) = 1`. `h_2 = 2·1 + 1·(1/2) = 5/2`. `h_3 = 0·1 + (5/2)·(1/2) = 5/4`.
2. Direct seeds: `L = h_3`, so the seed is 1 at time 3 and 0 at times 1 and 2.
3. Time 3. Total `g_3 = 1 + 0 = 1`. Slope of the identity: 1, so `z̄_3 = 1`. Contributions: to `W̄_x`: `x_3·z̄_3 = 0·1 = 0`; to `W̄_h`: `h_2·z̄_3 = (5/2)·1 = 5/2`; to `b̄`: 1. Sent back: `z̄_3·W_h = 1/2`.
4. Time 2. `g_2 = 0 + 1/2 = 1/2`. `z̄_2 = 1/2`. Contributions: `W̄_x`: `2·(1/2) = 1`; `W̄_h`: `h_1·z̄_2 = 1·(1/2) = 1/2`; `b̄`: 1/2. Sent back: `(1/2)·(1/2) = 1/4`.
5. Time 1. `g_1 = 0 + 1/4 = 1/4`. `z̄_1 = 1/4`. Contributions: `W̄_x`: `1·(1/4) = 1/4`; `W̄_h`: `h_0·z̄_1 = 0`; `b̄`: 1/4. Sent back: `(1/4)·(1/2) = 1/8`.
6. Add the contributions. `W̄_x = 0 + 1 + 1/4 = 5/4`. `W̄_h = 5/2 + 1/2 + 0 = 3`. `b̄ = 1 + 1/2 + 1/4 = 7/4`. `h̄_0 = 1/8`.
7. Check `W̄_h` by a different route: write `h_3` as a function of `w = W_h`. `h_1 = 1`, `h_2 = 2 + w`, `h_3 = (2 + w)·w = 2w + w²`. Its derivative is `2 + 2w`, and at `w = 1/2` that is 3. Correct.

The same as a table (the snippet prints it):

| t | direct seed | from the future | total g | z̄ | x_t | h_{t−1} | adds to W̄_x | adds to W̄_h | adds to b̄ | sent to t−1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 1 | 0 | 1 | 1 | 0 | 5/2 | 0 | 5/2 | 1 | 1/2 |
| 2 | 0 | 1/2 | 1/2 | 1/2 | 2 | 1 | 1 | 1/2 | 1/2 | 1/4 |
| 1 | 0 | 1/4 | 1/4 | 1/4 | 1 | 0 | 1/4 | 0 | 1/4 | 1/8 |

<!-- run:NN14-04 -->
```python
from fractions import Fraction as Fr

# the chapter's worked example 2: identity in place of tanh, so every number is an exact fraction
x = [Fr(1), Fr(2), Fr(0)]
W_x, W_h, b = Fr(1), Fr(1, 2), Fr(0)
h = [Fr(0)]                                  # h[0] is the initial state
for t in range(1, 4):
    h.append(x[t - 1] * W_x + h[t - 1] * W_h + b)
print("states h_0..h_3:", [str(v) for v in h])

# objective L = h_3: the direct seed is 1 at time 3 and 0 at times 1 and 2
direct = {1: Fr(0), 2: Fr(0), 3: Fr(1)}
future = Fr(0)                               # nothing arrives from after the last step
dWx = dWh = db = Fr(0)
dx = {}
print(" t  direct  future  g=total  z_bar   x_t  h_prev  +dWx   +dWh   +db   sent to t-1")
for t in (3, 2, 1):                          # descend in time
    g = direct[t] + future                   # add the two arrivals FIRST
    z_bar = g * 1                            # identity activation: slope 1
    dx[t] = z_bar * W_x
    c_wx, c_wh, c_b = x[t - 1] * z_bar, h[t - 1] * z_bar, z_bar
    dWx, dWh, db = dWx + c_wx, dWh + c_wh, db + c_b
    sent = z_bar * W_h
    print(f"{t:2d} {str(direct[t]):>6s} {str(future):>7s} {str(g):>7s} {str(z_bar):>6s} {str(x[t - 1]):>5s} {str(h[t - 1]):>6s}"
          f" {str(c_wx):>6s} {str(c_wh):>6s} {str(c_b):>5s} {str(sent):>8s}")
    future = sent
print("dW_x =", dWx, "  dW_h =", dWh, "  db =", db, "  dh_0 =", future)
print("dx_1, dx_2, dx_3 =", dx[1], dx[2], dx[3])

# check dW_h by changing W_h and recomputing h_3 exactly
def h3(w):
    s = Fr(0)
    for v in x:
        s = v * W_x + s * w + b
    return s
eps = Fr(1, 1000)
print("(h3(W_h + e) - h3(W_h - e)) / (2e) =", (h3(W_h + eps) - h3(W_h - eps)) / (2 * eps))
```
<!-- out:NN14-04 -->
```text
states h_0..h_3: ['0', '1', '5/2', '5/4']
 t  direct  future  g=total  z_bar   x_t  h_prev  +dWx   +dWh   +db   sent to t-1
 3      1       0       1      1     0    5/2      0    5/2     1      1/2
 2      0     1/2     1/2    1/2     2      1      1    1/2   1/2      1/4
 1      0     1/4     1/4    1/4     1      0    1/4      0   1/4      1/8
dW_x = 5/4   dW_h = 3   db = 7/4   dh_0 = 1/8
dx_1, dx_2, dx_3 = 1/4 1/2 1
(h3(W_h + e) - h3(W_h - e)) / (2e) = 3
```

- `from fractions import Fraction as Fr`: exact fractions, so the output can be compared with the hand table digit for digit.
- The forward loop appends each new state to the list `h`; `h[0]` is the initial state.
- `direct = {1: Fr(0), 2: Fr(0), 3: Fr(1)}`: the direct seed at each time. `future = Fr(0)`: nothing arrives from beyond the last step.
- `for t in (3, 2, 1):` descends in time. `g = direct[t] + future` adds the two arrivals first.
- `c_wx, c_wh, c_b` are this step's contributions; the next line adds them into the three running totals.
- `sent = z_bar * W_h` is what goes back; `future = sent` hands it to the next pass of the loop.
- The last lines recompute `h_3` for `W_h ± 1/1000` and print the central difference: exactly 3, because `h_3` is a quadratic in `W_h`.

Now with tanh, where nothing is a round number. Scalar cell: `x = (1, 0.5, −1)`, `w_x = 1`, `w_h = 0.5`, `b = 0`, `h_0 = 0`. Objective `L = h_2 + 2·h_3`: direct seeds `(0, 1, 2)`.

The following decimal states and adjoints are rounded to four places. An `≈` marks where the exact state or arithmetic has been rounded; the snippet carries full precision.

1. Forward. `z_1 = 1·1 + 0·0.5 = 1`, `h_1 = tanh(1) ≈ 0.7616`.
2. `z_2 = 0.5 + 0.5h_1 ≈ 0.5 + 0.7616·0.5 = 0.8808`. Then `h_2 = tanh(z_2) ≈ 0.7068`.
3. `z_3 = −1 + 0.5h_2 ≈ −1 + 0.7068·0.5 = −0.6466`. Then `h_3 = tanh(z_3) ≈ −0.5694`.
4. Using those displayed states, `L = h_2 + 2h_3 ≈ 0.7068 + 2·(−0.5694) = 0.7068 − 1.1388 = −0.4320`. With full-precision states the snippet gives `L ≈ −0.431922`, which rounds to −0.4319 at four places. Rounding inputs before arithmetic can change the last displayed digit.
5. Time 3. `g_3 = 2 + 0 = 2`. Slope: `1 − h_3² ≈ 0.6758`. Thus `z̄_3 = 2(1 − h_3²) ≈ 1.3516`. Contribution using the full-precision states and seeds: `h_2 z̄_3 ≈ 0.9554`. Multiplying the displayed operands instead gives `0.7068·1.3516 = 0.95531088 ≈ 0.9553`; do not substitute that rounded-input calculation for the full-precision table. Sent back: `0.5z̄_3 ≈ 0.6758`.
6. Time 2. `g_2 = 1 + 0.5z̄_3 ≈ 1.6758`. Slope: `1 − h_2² ≈ 0.5004`. Thus `z̄_2 = g_2(1 − h_2²) ≈ 1.6758·0.5004 ≈ 0.8386`. Contribution: `h_1 z̄_2 ≈ 0.7616·0.8386 ≈ 0.6387`. Sent back: `0.5z̄_2 ≈ 0.4193`.
7. Time 1. `g_1 = 0 + 0.5z̄_2 ≈ 0.4193`. Slope: `1 − h_1² ≈ 0.4200`. Thus `z̄_1 = g_1(1 − h_1²) ≈ 0.4193·0.4200 ≈ 0.1761`. Contribution: `h_0 z̄_1 = 0`. Using the unrounded `z̄_1`, the seed sent to `h_0` is `0.5z̄_1 ≈ 0.0880`.
8. From the displayed contributions, `W̄_h ≈ 0.9554 + 0.6387 + 0 = 1.5941`. Summing before rounding gives `W̄_h ≈ 1.594027` (six places), as the snippet shows.
9. `W̄_x = x_3 z̄_3 + x_2 z̄_2 + x_1 z̄_1 ≈ (−1)·1.3516 + 0.5·0.8386 + 1·0.1761 = −1.3516 + 0.4193 + 0.1761 = −0.7562`.
10. `b̄ = z̄_3 + z̄_2 + z̄_1 ≈ 1.3516 + 0.8386 + 0.1761 = 2.3663`. `h̄_0 ≈ 0.0880`.

**Picture.** Read the middle row from left to right: the forward states. Then follow the dashed orange arrows from right to left: each state receives a direct seed from above and a "sends" value from its right neighbour; the orange text under each state gives their total and the value after the tanh slope. The green boxes at the bottom are the three contributions to `dW_h`; the box on the right sums the unrounded contributions before rounding to four decimal places.

![Three state boxes in a row with forward arrows labelled times W h; dashed arrows bring direct seeds from above and send adjoints leftward; under each state a green box shows the old state times z bar, and a final box shows their sum, 1.5940](../../figures/NN14_bptt.png)

**In Python, line by line.**

<!-- run:NN14-05 -->
```python
import math
import torch

x = [1.0, 0.5, -1.0]
w_x, w_h, b, h0 = 1.0, 0.5, 0.0, 0.0
direct = [0.0, 1.0, 2.0]                 # objective L = h_2 + 2 h_3: direct seeds at times 1, 2, 3


def forward(w_x, w_h, b, h0):
    h = [h0]
    for t in range(3):
        h.append(math.tanh(x[t] * w_x + h[t] * w_h + b))
    return h


def loss(w_x, w_h, b, h0):
    h = forward(w_x, w_h, b, h0)
    return h[2] + 2 * h[3]


h = forward(w_x, w_h, b, h0)
print("states h_1, h_2, h_3:", [round(v, 6) for v in h[1:]])
print("L =", round(loss(w_x, w_h, b, h0), 6))

future = 0.0
dWx = dWh = db = 0.0
print(" t  direct   future   g=total  1-h_t^2    z_bar   h_prev   +dW_h    sent back")
for t in (3, 2, 1):
    g = direct[t - 1] + future            # 1. add what arrives from the loss and from the future
    slope = 1 - h[t] ** 2                 # 2. tanh'(z_t) written with the saved output h_t
    z_bar = g * slope                     # 3. through the tanh
    c_wh = h[t - 1] * z_bar               # 4. this step's contribution to the shared W_h
    dWx += x[t - 1] * z_bar
    dWh += c_wh
    db += z_bar
    sent = z_bar * w_h                    # 5. what goes back to h_{t-1}
    print(f"{t:2d} {direct[t - 1]:7.4f} {future:8.4f} {g:9.4f} {slope:8.4f} {z_bar:9.4f} {h[t - 1]:8.4f} {c_wh:8.4f} {sent:11.4f}")
    future = sent
print("by hand rule :  dW_x =", round(dWx, 6), " dW_h =", round(dWh, 6), " db =", round(db, 6), " dh_0 =", round(future, 6))

e = 1e-6
fd_wh = (loss(w_x, w_h + e, b, h0) - loss(w_x, w_h - e, b, h0)) / (2 * e)
fd_wx = (loss(w_x + e, w_h, b, h0) - loss(w_x - e, w_h, b, h0)) / (2 * e)
print("finite diff. :  dW_x =", round(fd_wx, 6), " dW_h =", round(fd_wh, 6))

tw_x = torch.tensor(w_x, dtype=torch.float64, requires_grad=True)
tw_h = torch.tensor(w_h, dtype=torch.float64, requires_grad=True)
th = torch.tensor(h0, dtype=torch.float64)
states = []
for t in range(3):
    th = torch.tanh(x[t] * tw_x + th * tw_h + b)
    states.append(th)
(states[1] + 2 * states[2]).backward()
print("torch        :  dW_x =", round(tw_x.grad.item(), 6), " dW_h =", round(tw_h.grad.item(), 6))
```
<!-- out:NN14-05 -->
```text
states h_1, h_2, h_3: [0.761594, 0.706818, -0.56937]
L = -0.431922
 t  direct   future   g=total  1-h_t^2    z_bar   h_prev   +dW_h    sent back
 3  2.0000   0.0000    2.0000   0.6758    1.3516   0.7068   0.9554      0.6758
 2  1.0000   0.6758    1.6758   0.5004    0.8386   0.7616   0.6387      0.4193
 1  0.0000   0.4193    0.4193   0.4200    0.1761   0.0000   0.0000      0.0880
by hand rule :  dW_x = -0.756245  dW_h = 1.594027  db = 2.36632  dh_0 = 0.088047
finite diff. :  dW_x = -0.756245  dW_h = 1.594027
torch        :  dW_x = -0.756245  dW_h = 1.594027
```

- `def forward(...)` returns the list of states `[h_0, h_1, h_2, h_3]`; `def loss(...)` returns `h_2 + 2 h_3`.
- In the reverse loop the five numbered comments are the five moves of one step: add arrivals; slope from the saved output; through the tanh; contribution to the shared weight; send back.
- `slope = 1 - h[t] ** 2`: the derivative of tanh written with its output. No `z` needs to be saved.
- The table printed by the loop is the hand calculation, steps 5 to 7.
- Finite differences: `e = 1e-6`; the central difference of `loss` in `w_h` and in `w_x`. This uses only forward passes (chapter NN04).
- PyTorch: `tw_h` is one tensor with `requires_grad=True`, used in all three steps of the loop. `.backward()` returns `None` and accumulates the total gradients in the leaf tensors' `.grad` attributes, here `tw_h.grad` and `tw_x.grad`. All three methods print `dW_h = 1.594027` and `dW_x = −0.756245`.

**Common mistake.** Differentiating only the direct loss at each step and forgetting what arrives from the future. In the fraction example with seeds `(0, 1, 2)` (worked example 3), using the direct seeds alone gives `W̄_h = 0·0 + 1·1 + (5/2)·2 = 6`; the correct value, which snippet NN14-15 below prints, is 7. The missing 1 is the route from the loss at time 3 back through `h_2` to step 2. How to notice: a test with a single step, or with a loss only at the last step and a check of only the last step's contribution, cannot see it; use at least three steps, losses at several times, and compare with finite differences.

#### Stage 4: the shared weight's gradient is a sum over time steps

**How to think about it.**

1. Pretend, for a moment, that each step had its own copy of the matrix: `W_h^(1)`, `W_h^(2)`, `W_h^(3)`. Each copy is used once, so its gradient is one outer product: `h_{t−1}ᵀ z̄_t`.
2. Now tie the copies together: one matrix, so a small change of it changes all three copies by the same amount. The effect on the objective is the sum of the three separate effects.
3. Therefore `W̄_h = Σ_t h_{t−1}ᵀ z̄_t`. This is the kernel rule of chapter NN13 with time in the place of position.
4. What does each term mean? The term for step t is "how the objective would change if the matrix were changed only at step t".
5. What is it not? It is not a mean over time, and the last step's term alone is not the gradient.

**In Python, line by line.** The two-unit network of stages 1 and 2, with objective "sum of the two entries of `h_3`".

<!-- run:NN14-06 -->
```python
import numpy as np
import torch

W_x = np.array([[0.5, 1.0], [-0.5, 0.0]])
W_h = np.array([[0.5, -0.5], [1.0, 0.5]])
b = np.array([0.0, 0.1])
xs = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
T = 3

# forward, saving every state: hist[0] = h_0, hist[t] = h_t
hist = [np.zeros(2)]
for t in range(T):
    hist.append(np.tanh(xs[t] @ W_x + hist[t] @ W_h + b))

# objective: L = sum of the two coordinates of the LAST state, so the only direct seed is (1, 1) at t = 3
future = np.zeros(2)
dWh_total = np.zeros((2, 2))
for t in (3, 2, 1):
    direct = np.ones(2) if t == T else np.zeros(2)
    g = direct + future
    z_bar = g * (1 - hist[t] ** 2)
    contribution = np.outer(hist[t - 1], z_bar) + 0.0   # h_{t-1}^T z_bar: an (H, H) table (+ 0.0 turns -0.0 into 0.0)
    dWh_total += contribution
    future = z_bar @ W_h.T
    print(f"t={t}  z_bar={np.round(z_bar, 4).tolist()}  contribution to dW_h={np.round(contribution, 4).tolist()}")
print("dW_h = sum over the three steps:", np.round(dWh_total, 4).tolist())

# the same with one SHARED torch parameter
Wh_t = torch.tensor(W_h, requires_grad=True)
h = torch.zeros(2, dtype=torch.float64)
for t in range(T):
    h = torch.tanh(torch.tensor(xs[t]) @ torch.tensor(W_x) + h @ Wh_t + torch.tensor(b))
h.sum().backward()
print("torch, shared W_h              :", np.round(Wh_t.grad.numpy(), 4).tolist())

# and with three SEPARATE copies that hold equal numbers: one gradient per copy
copies = [torch.tensor(W_h, requires_grad=True) for _ in range(T)]
h = torch.zeros(2, dtype=torch.float64)
for t in range(T):
    h = torch.tanh(torch.tensor(xs[t]) @ torch.tensor(W_x) + h @ copies[t] + torch.tensor(b))
h.sum().backward()
for t in range(T):
    print(f"torch, separate copy used at t={t + 1}:", np.round(copies[t].grad.numpy() + 0.0, 4).tolist())
print("sum of the three copies' gradients equals the shared gradient:",
      bool(np.allclose(sum(c.grad.numpy() for c in copies), Wh_t.grad.numpy())))
```
<!-- out:NN14-06 -->
```text
t=3  z_bar=[0.782, 0.4276]  contribution to dW_h=[[0.3805, 0.2081], [0.2056, 0.1124]]
t=2  z_bar=[0.1352, 0.927]  contribution to dW_h=[[0.0625, 0.4284], [0.1083, 0.742]]
t=1  z_bar=[-0.3113, 0.2151]  contribution to dW_h=[[0.0, 0.0], [0.0, 0.0]]
dW_h = sum over the three steps: [[0.443, 0.6364], [0.3138, 0.8544]]
torch, shared W_h              : [[0.443, 0.6364], [0.3138, 0.8544]]
torch, separate copy used at t=1: [[0.0, 0.0], [0.0, 0.0]]
torch, separate copy used at t=2: [[0.0625, 0.4284], [0.1083, 0.742]]
torch, separate copy used at t=3: [[0.3805, 0.2081], [0.2056, 0.1124]]
sum of the three copies' gradients equals the shared gradient: True
```

- The forward loop saves `hist[0] ... hist[3]`.
- In the reverse loop, `np.outer(hist[t - 1], z_bar)` is the (2, 2) table whose entry (k, j) is `h_{t−1}[k]·z̄_t[j]`: one step's contribution. `future = z_bar @ W_h.T` sends the seed back.
- The contribution of step 1 is zero because `h_0 = 0`: the matrix multiplied nothing there.
- `Wh_t` is one PyTorch tensor used at every step: its `.grad` equals the sum of the three contributions.
- `copies` is a list of three separate tensors holding equal numbers, one per step. Each gets its own gradient, and each equals one of our per-step contributions. Their sum equals the shared gradient. Equal values do not make parameters shared; using the same object does.

**Why a researcher cares.** This sum is where the difficulty of recurrent networks lives. The contribution from a later loss to an early parameter use crosses the intervening Jacobians (stage 5). A direct loss at that early step does not cross the later cells. If those products shrink, they attenuate the distant-loss contributions: the parameter can still get a gradient from recent steps or from earlier direct losses. Small products make credit from a distant loss harder to use; they do not by themselves establish what a trained network learned. Pascanu, Mikolov and Bengio (2013, section 2) write the gradient as exactly this sum of "temporal contributions" and study each term. The main tutorial derives the same rules in [Foundations Part 2, section 9](../../../tutorial/00_nn_foundations_2_architectures.md#9-rnn-equations-unrolling-and-backpropagation-through-time) and computes two forward steps of a tanh cell in [chapter 5, section 5.5](../../../tutorial/05_sequences_before_transformers.md#55-recurrent-neural-networks-rnns); its code is `rnn_step` in `code/sequence_memory.py` (line 14), written in the column convention `W_h @ h + W_x @ x + b`.

#### Stage 5: the temporal gradient is a product of Jacobians

Words used. The **Jacobian** of one step is the table of derivatives of every entry of `h_t` with respect to every entry of `h_{t−1}` (lesson 045). The **2-norm** `‖A‖₂` of a matrix is the largest factor by which it can lengthen a vector. The **singular values** of a matrix are the stretch factors along its principal directions; the largest one, `σ_max`, equals the 2-norm. An **eigenvalue** λ is a scaling factor in `v A = λ v`, where the nonzero row v is an **eigenvector**. A real eigenvector identifies a line mapped into itself; λ tells how that vector is scaled, including a possible sign change or a zero result. Real nonsymmetric matrices can have complex eigenvalues: the quarter-turn `A = [[0,1],[−1,0]]` has eigenvalues `±i` and no real eigenvector. Here i is the imaginary unit, with `i² = −1`.

**Say it aloud.**

- `δh_t = δh_{t−1} W_h D_t`, with `D_t = diag(1 − h_t²)`: "a small change of the old state, times W h, times the diagonal matrix of tanh slopes, gives the change of the new state". The step Jacobian is `W_h D_t`.
- `δh_T = δh_k (W_h D_{k+1}) ⋯ (W_h D_T)`: "a change at time k reaches time T through a product of T minus k step Jacobians".
- `‖δh_T‖ ≤ ‖δh_k‖ · Π ‖W_h‖₂ ‖D_t‖₂`: "the size of the effect is at most the size of the cause times the product of the norms". Say "at most". It is an upper bound, not an equality.
- Do not say "the eigenvalues are below one, so the gradient shrinks at every step". The one-step factor is controlled by the largest singular value.

**How to think about it.**

1. What is multiplied? One matrix per time step. Distance in time becomes the number of factors.
2. How large is one factor? At most `σ_max(W_h)` times the largest tanh slope at that step, and the tanh slope is at most 1 (equal to 1 only where the state entry is 0).
3. So what is the critical size? `σ_max(W_h) = 1`. Below it, every factor has norm below 1 and the product must shrink at least as fast as `σ_max^t`: the **vanishing gradient**. Above it, the bound allows growth like `σ_max^t`: the **exploding gradient** becomes possible. It is not forced, because tanh slopes below 1 pull the other way.
4. What does "vanish" mean for learning? The contribution from a distant later loss to an early parameter use contains the intervening Jacobian product; a direct loss at that early step does not. For example, take 50 tanh steps with `h_0 = 0`, `W_x = 0`, `W_h = 1/2`, `b = 0`, first input 1 and later inputs 0. All states are zero. For `L = h_1`, the input-weight gradient is `W̄_x = x_1(1 − h_1²) = 1`; no later step lies on its loss route. On a distant-loss route, a product with norm `10⁻¹⁰` strongly attenuates the incoming seed. Whether the contribution matters also depends on the loss seed, other routes and numerical precision; the norm alone does not establish that it is unusable.
5. What is it not saying? A norm bound says nothing about whether the network has learned to remember. It bounds a derivative.

**By hand, every step.** The scalar case, where the matrices are numbers.

1. At the zero state the tanh slope is 1 and the step Jacobian is `w_h` itself. Over 50 steps: `w_h^50`.
2. `0.9^10 ≈ 0.3487` (four decimal places). Raise to the fifth power: `0.9^50 ≈ 0.3487^5 ≈ 0.00516` (three significant figures when using the rounded base). Computing from 0.9 without that intermediate rounding gives `0.9^50 ≈ 0.00515`. Vanishing.
3. `1.0^50 = 1`. Stable.
4. `1.1^10 ≈ 2.5937` (four decimal places); `1.1^50 ≈ 2.5937^5 ≈ 117.4` (one decimal place). Exploding.
5. With real states, each factor also carries a slope. In the tanh example of stage 3 the three step factors are `w_h·(1 − h_1²) ≈ 0.5·0.4200 = 0.2100`, `0.5·0.5004 = 0.2502`, `0.5·0.6758 = 0.3379`; their product is approximately `0.2100·0.2502·0.3379 ≈ 0.01775` (five decimal places). A change of `h_0` reaches `h_3` with less than 2% of its size after only three steps.
6. Check against stage 3: `h̄_0` must be the sum over the two seeded times of "seed times product of the factors on the way back". From time 3: `2·0.3379·0.2502·0.2100 ≈ 0.0355`. From time 2: `1·0.2502·0.2100 ≈ 0.0525`. Their rounded sum is `0.0355 + 0.0525 = 0.0880`, the table's four-place approximation to `h̄_0`.

**In Python, line by line.** Eight hidden units, 50 steps. The recurrent matrix is `scale × Q` with Q orthogonal (a matrix that keeps every length), so every singular value equals `scale`.

<!-- run:NN14-07 -->
```python
import numpy as np

rng = np.random.default_rng(0)
H, T = 8, 50
Q, _ = np.linalg.qr(rng.normal(size=(H, H)))      # an orthogonal matrix: every singular value is 1
W_in = rng.normal(size=(H, H)) * 0.3
inputs = rng.normal(size=(T, H))
direction = rng.normal(size=H)
print(f"initial state norm: {np.linalg.norm(1e-3 * direction):.8f}")


def product_norm(W, h_start, drive):
    """2-norm of the product of the 50 step Jacobians W D_t along one trajectory."""
    P = np.eye(H)
    h = h_start.copy()
    for t in range(T):
        h = np.tanh(drive * (inputs[t] @ W_in) + h @ W)
        P = P @ (W * (1 - h ** 2))                # W D_t: column j of W scaled by 1 - h_t[j]^2
    return np.linalg.norm(P, 2)


print("scale sigma_max  bound sigma_max^50   at zero state   small states   driven by inputs")
for scale in (0.9, 1.0, 1.1):
    W = scale * Q                                  # every singular value equals `scale`
    sigma_max = np.linalg.svd(W, compute_uv=False)[0]
    at_zero = np.linalg.norm(np.linalg.matrix_power(W, T), 2)       # tanh'(0) = 1: each Jacobian is W
    small = product_norm(W, 1e-3 * direction, drive=0.0)           # tiny start, no input
    driven = product_norm(W, 1e-3 * direction, drive=1.0)          # inputs of ordinary size push the states around
    print(f"{scale:5.1f} {sigma_max:9.4f} {sigma_max ** T:19.4e} {at_zero:15.4e} {small:14.4e} {driven:18.4e}")

# eigenvalues are not the right measure: the chapter's example 5
A = np.array([[0.5, 0.0], [1.0, 0.5]])
print("example 5 A.T @ A:", (A.T @ A).tolist(), " A @ A.T:", (A @ A.T).tolist())
print("example 5 matrix: eigenvalues", np.linalg.eigvals(A).real.tolist(),
      " largest singular value", round(float(np.linalg.svd(A, compute_uv=False)[0]), 4))
print("2-norm of A^t for t = 1, 2, 3, 10:", [round(float(np.linalg.norm(np.linalg.matrix_power(A, t), 2)), 4) for t in (1, 2, 3, 10)])
```
<!-- out:NN14-07 -->
```text
initial state norm: 0.00259617
scale sigma_max  bound sigma_max^50   at zero state   small states   driven by inputs
  0.9    0.9000          5.1538e-03      5.1538e-03     5.1538e-03         5.1479e-11
  1.0    1.0000          1.0000e+00      1.0000e+00     9.9998e-01         3.6694e-10
  1.1    1.1000          1.1739e+02      1.1739e+02     1.1465e+02         6.9693e-08
example 5 A.T @ A: [[1.25, 0.5], [0.5, 0.25]]  A @ A.T: [[0.25, 0.5], [0.5, 1.25]]
example 5 matrix: eigenvalues [0.5, 0.5]  largest singular value 1.2071
2-norm of A^t for t = 1, 2, 3, 10: [1.2071, 1.059, 0.7703, 0.0196]
```

- `np.linalg.qr(rng.normal(size=(H, H)))` returns an orthogonal matrix Q built from seeded random numbers.
- `def product_norm(W, h_start, drive):` runs the cell for 50 steps and multiplies the step Jacobians as it goes. `W * (1 - h ** 2)` scales column j of W by the slope of unit j: that is `W D_t`. `np.linalg.norm(P, 2)` is the 2-norm of the product.
- `np.linalg.svd(W, compute_uv=False)[0]` is the largest singular value; the column `sigma_max` confirms 0.9, 1.0, 1.1.
- Column "bound": `σ_max^50`: 0.00515, 1, 117.4, the numbers of the hand calculation.
- Column "at zero state": the norm of `W^50`. Unit tanh slopes make each step Jacobian W. Equality with the bound also uses `W = scale × Q`, where Q is orthogonal: `W^50 = scale^50 Q^50`, and `Q^50` preserves lengths. Thus `‖W^50‖₂ = |scale|^50 = σ_max(W)^50`. Unit slopes alone do not give equality: for example 5's matrix A, `‖A^10‖₂ ≈ 0.019580` while `σ_max(A)^10 ≈ 6.568359` (six decimal places).
- Column "small states": a trajectory that starts from 0.001 times an unnormalized random vector, with no input. Its initial Euclidean norm is approximately 0.00259617 (eight decimal places), as the first printed line shows. The slopes are close to 1 and the measured norm is close to the bound: 0.00515 (vanishing), 0.99998 (stable), 114.65 (exploding).
- Column "driven by inputs": the same weights while inputs of ordinary size move the states away from zero. Now the slopes are well below 1 and all three products vanish, even for `σ_max = 1.1` (`7·10⁻⁸`). The bound still holds; it is far from tight.
- The two products `A.T @ A = [[1.25,0.5],[0.5,0.25]]` and `A @ A.T = [[0.25,0.5],[0.5,1.25]]` differ, so example 5 is nonnormal. For instance, their top-left entries are `(1/2)² + 1² = 5/4` and `(1/2)² + 0² = 1/4`.
- Last two lines: the chapter's example 5 matrix has both eigenvalues equal to 0.5 and largest singular value 1.2071. The norm of its first power is 1.2071, above 1: a step can lengthen a vector although every eigenvalue is 0.5. By the tenth power the norm is 0.0196: the eigenvalues govern the long run, the singular value the single step.

**Picture.** Both panels use `W = scale × Q` with Q orthogonal. They plot the norm of the product of t step Jacobians against t, on a logarithmic vertical axis, for the three scales (circles: 0.9; squares: 1; triangles: 1.1). Dotted lines are the bounds `σ_max^t`. Left panel, states near zero: the measured curves lie close to their bounds, because the slopes are close to 1; exact zero states would give equality for these matrices. The nearly straight lines show approximately constant factors per step: down, nearly flat, up. Right panel, states driven by inputs: every curve falls far below its bound.

![Two log-axis panels for scalar multiples of an orthogonal recurrent matrix. Left: near-zero-state curves close to their bounds, falling for sigma max 0.9, nearly flat for 1, rising for 1.1. Right: all three driven curves fall steeply below their dotted bounds](../../figures/NN14_jacobian_norms.png)

**Moving picture.** [A gradient travels through time](../../viz/pages/NN14_gradient_through_time.html) Unroll the scalar identity example with inputs (1, 2, 0) and states (1, 2.5, 1.25), then switch to the lesson’s scalar tanh example. The logarithmic plot follows the derivative of the last state along one route, including the zero-input cases with recurrent weights 0.9 and 1.1; the longer driven case repeats the scalar input pattern. Open the file in a browser (double-click it; it needs no server and no internet). It has 7 steps with a line to say aloud at each, sliders for sequence length, recurrent weight and input size, an activation choice, 2 questions to answer before you look, and a Python program that prints the same numbers. Compute h₃ and the product of the three identity-step derivatives by hand first.

What the primary source says. Pascanu, Mikolov and Bengio (2013; the arXiv copy, version 2, was read) write the factor as `∂x_t/∂x_k = Π W_recᵀ diag(σ′(x_{i−1}))` (their equation 5), bound the 2-norm of each factor by the product of the two norms (equation 6), and conclude that long-term components "go to 0 exponentially fast with t − k". For the linear model they state: "It is sufficient for the largest eigenvalue λ1 of the recurrent weight matrix to be smaller than 1 for long term components to vanish (as t → ∞) and necessary for it to be larger than 1 for gradients to explode", and for nonlinear units the threshold is `1/γ` where γ bounds the slope: "For tanh we have γ = 1 while for sigmoid we have γ = 1/4." That copy words the condition with the largest eigenvalue. The norm inequality itself (their equation 6, and this chapter's bound) is about the 2-norm of `W_rec`, which is its largest singular value; for a matrix like example 5 the two numbers differ, and this chapter, like its original text, uses the singular value for one-step statements.

#### Stage 6: gradient clipping by norm

**Say it aloud.** "If the norm of g is at least the threshold, replace g by threshold over norm of g, times g." By meaning: "keep the gradient's direction; if it is too long, shorten it to the threshold length". The norm here is the Euclidean length of all gradient entries of all parameters taken together as one long vector (lesson 022).

**How to think about it.**

1. What kind of operation is it? A rescaling by one positive factor, applied to the whole gradient. The direction does not change.
2. When does it act? Only when the norm reaches the threshold. Small gradients pass unchanged.
3. What does it bound? The length of the vector handed to the optimizer, and so, for plain gradient descent, the length of one update: at most learning rate times threshold.
4. What does it not change? The loss, the true gradient, the forward states. It does nothing for vanishing gradients: a tiny gradient stays tiny.
5. Why one norm for all parameters? Scaling each array by its own factor would change the direction of the full gradient.

**By hand, every step.** `g = (3, 4)`, threshold 1.

1. Norm: `√(3² + 4²) = √(9 + 16) = √25 = 5`.
2. Is `5 ≥ 1`? Yes: clip.
3. Factor: `threshold/norm = 1/5 = 0.2`.
4. Clipped: `(0.2·3, 0.2·4) = (0.6, 0.8)`.
5. Check the new norm: `√(0.36 + 0.64) = √1 = 1`: the threshold.
6. Check the direction: `g/‖g‖ = (0.6, 0.8)` before and `(0.6, 0.8)/1` after. Unchanged.
7. A gradient `(0.3, 0.4)` has norm 0.5, below 1: it is left as it is.
8. Two arrays, `[[1, 2], [2, 0]]` and `[4]`: one norm over all five entries: `√(1 + 4 + 4 + 0 + 16) = √25 = 5`; every entry is multiplied by 0.2: `[[0.2, 0.4], [0.4, 0]]` and `[0.8]`.

<!-- run:NN14-08 -->
```python
import math
import torch

g = [3.0, 4.0]
threshold = 1.0
norm = math.sqrt(sum(v * v for v in g))
print("gradient:", g, " norm:", norm)
if norm >= threshold:
    factor = threshold / norm
    clipped = [factor * v for v in g]
else:
    factor, clipped = 1.0, list(g)
print("factor = threshold / norm =", factor)
print("clipped:", clipped, " new norm:", round(math.sqrt(sum(v * v for v in clipped)), 12))
print("direction kept:", [round(v / norm, 12) for v in g], "->", [round(v / threshold, 12) for v in clipped])

small = [0.3, 0.4]
print("a gradient below the threshold:", small, "norm", math.sqrt(sum(v * v for v in small)), "-> unchanged")

# several parameter arrays: ONE norm over all entries together
gA = torch.tensor([[1.0, 2.0], [2.0, 0.0]])
gb = torch.tensor([4.0])
total = math.sqrt(float((gA ** 2).sum() + (gb ** 2).sum()))
print("global norm by hand: sqrt(1 + 4 + 4 + 0 + 16) =", total)
A = torch.nn.Parameter(torch.zeros(2, 2))
bb = torch.nn.Parameter(torch.zeros(1))
A.grad, bb.grad = gA.clone(), gb.clone()
returned = torch.nn.utils.clip_grad_norm_([A, bb], max_norm=1.0)
print("clip_grad_norm_ returned (the norm BEFORE clipping):", float(returned))
print("after:", [[round(v, 4) for v in row] for row in A.grad.tolist()], [round(v, 4) for v in bb.grad.tolist()])
print("norm after:", round(math.sqrt(float((A.grad ** 2).sum() + (bb.grad ** 2).sum())), 6))
```
<!-- out:NN14-08 -->
```text
gradient: [3.0, 4.0]  norm: 5.0
factor = threshold / norm = 0.2
clipped: [0.6000000000000001, 0.8]  new norm: 1.0
direction kept: [0.6, 0.8] -> [0.6, 0.8]
a gradient below the threshold: [0.3, 0.4] norm 0.5 -> unchanged
global norm by hand: sqrt(1 + 4 + 4 + 0 + 16) = 5.0
clip_grad_norm_ returned (the norm BEFORE clipping): 5.0
after: [[0.2, 0.4], [0.4, 0.0]] [0.8]
norm after: 1.0
```

- `norm = math.sqrt(sum(v * v for v in g))`: the Euclidean length. `factor = threshold / norm`.
- `0.6000000000000001` is binary floating-point rounding of `0.2·3` (lesson 063), not an error in the rule.
- `A.grad, bb.grad = gA.clone(), gb.clone()` places hand-chosen gradients on two PyTorch parameters. `torch.nn.utils.clip_grad_norm_([A, bb], max_norm=1.0)` clips them in place. The PyTorch 2.15 documentation says: "The norm is computed over the norms of the individual gradients of all parameters, as if the norms of the individual gradients were concatenated into a single vector. Gradients are modified in-place." It returns the "Total norm of the parameter gradients (viewed as a single vector)": the norm before clipping, 5.0, a useful number to log.

An exploding case, tamed. The smallest recurrence with one shared weight: `h_T = w^T·h_0` (a linear cell with no input), `T = 50`, `h_0 = 1`, target 2, loss `L = (h_T − 2)²/2`. Its gradient is `(h_T − 2)·T·w^(T−1)`. Start at `w = 1.2`, learning rate 0.001.

<!-- run:NN14-09 -->
```python
import math

T, h0, target = 50, 1.0, 2.0


def loss_and_grad(w):
    """h_T = w^T h_0 (a linear recurrence with one shared weight); L = (h_T - target)^2 / 2."""
    hT = (w ** T) * h0
    return 0.5 * (hT - target) ** 2, (hT - target) * T * (w ** (T - 1)) * h0


def train(clip, steps=400, lr=0.001, w=1.2):
    history = []
    for step in range(steps):
        try:
            L, g = loss_and_grad(w)
        except OverflowError:
            history.append((step, w, float("inf"), float("nan"), float("nan")))
            break
        used = g
        if clip is not None and abs(g) >= clip:
            used = clip / abs(g) * g
        history.append((step, w, L, g, used))
        w = w - lr * used
    return history


for name, clip in [("no clipping", None), ("clip to norm 1", 1.0)]:
    hist = train(clip)
    print(name)
    for step, w, L, g, used in hist:
        if step in (0, 1, 2, 100, 185, 186, 187, 188, 189, 399):
            print(f"  step {step:3d}  w = {w: .6g}  loss = {L:.6g}  gradient = {g: .6g}  used = {used: .6g}")
    print(f"  stopped after {len(hist)} steps; last loss = {hist[-1][2]:.6g}")
print("the weight that solves w^50 = 2:", round(2 ** (1 / 50), 6))
```
<!-- out:NN14-09 -->
```text
no clipping
  step   0  w =  1.2  loss = 4.13908e+07  gradient =  3.44999e+09  used =  3.44999e+09
  step   1  w = -3.44999e+06  loss = inf  gradient =  nan  used =  nan
  stopped after 2 steps; last loss = inf
clip to norm 1
  step   0  w =  1.2  loss = 4.13908e+07  gradient =  3.44999e+09  used =  1
  step   1  w =  1.199  loss = 3.80793e+07  gradient =  3.17665e+09  used =  1
  step   2  w =  1.198  loss = 3.50303e+07  gradient =  2.92477e+09  used =  1
  step 100  w =  1.1  loss = 6657.52  gradient =  615720  used =  1
  step 185  w =  1.015  loss = 0.00553798  gradient =  10.9143  used =  1
  step 186  w =  1.014  loss = 8.0006e-06  gradient =  0.395281  used =  0.395281
  step 187  w =  1.0136  loss = 0.000601679  gradient = -3.36302  used = -1
  step 188  w =  1.0146  loss = 0.00208903  gradient =  6.57664  used =  1
  step 189  w =  1.0136  loss = 0.000601679  gradient = -3.36302  used = -1
  step 399  w =  1.0136  loss = 0.000601679  gradient = -3.36302  used = -1
  stopped after 400 steps; last loss = 0.000601679
the weight that solves w^50 = 2: 1.013959

```

- `loss_and_grad(w)` returns the loss and its derivative. At `w = 1.2`: `1.2^50 ≈ 9100`, loss `4.1·10⁷`, gradient `3.4·10⁹`.
- Without clipping, the first update is `w ← 1.2 − 0.001·3.4·10⁹ ≈ −3.4·10⁶`. At the next step `w^50` overflows the floating-point range; the run stops after 2 steps with an infinite loss.
- With clipping to norm 1, the gradient used is `±1` while the true gradient is large, so each update moves w by 0.001: 1.2, 1.199, 1.198, ... The loss falls from `4.1·10⁷` to `6.7·10³` at step 100 and to `8·10⁻⁶` at step 186, where the true gradient (0.395) is below the threshold for the first time and is used unclipped.
- At step 186, the unclipped update crosses the positive solution `w* = 2^(1/50) ≈ 1.013959480`. It gives `w_187 ≈ 1.014 − 0.001·0.395281199 ≈ 1.013604719`. There the signed gradient is approximately −3.36302: its **magnitude** exceeds 1. Clipping uses −1, so the next weight is approximately `1.013604719 + 0.001 = 1.014604719`. Its gradient is approximately +6.57664, so clipping uses +1 and returns to the preceding weight. Steps 187, 188 and 189 now show both sides of the cycle. The two cycle weights here keep nine decimal places; their gradients keep five.
- At the exact solution the true gradient is zero. Why can the run cycle nearby? The derivative of the gradient at `w*` is `(50·w*^49)² ≈ 9726.55`. The local linear approximation `g(w) ≈ 9726.55(w−w*)` puts the width of the `|g| < 1` region near `2/9726.55 ≈ 0.000206`, narrower than the clipped step of 0.001. This estimates a local interval; it does not say every nearby gradient exceeds 1. The two visited weights have losses approximately `0.000602` and `0.002089` (six decimal places).
- What to conclude: clipping prevents the initial overflow and greatly reduces the loss in this run, but this learning rate then gives a two-point cycle. It does not guarantee convergence; changing the learning rate near the solution is a separate decision.

**Picture.** Left: the gradient `(3, 4)` as a long arrow and the clipped gradient `(0.6, 0.8)` as a short thick arrow along the same line, ending on the dashed circle of radius 1. Right: the loss of the exploding example on a log axis. The single cross at the top left is the only finite loss of the unclipped run. The line with circles is the clipped run: it falls to about `8·10⁻⁶` at step 186, then rises and oscillates between about `6·10⁻⁴` and `2·10⁻³`.

![Left: a long arrow to three, four and a short arrow in the same direction ending on the unit circle. Right: clipped loss falls sharply to a low point near step 186, then rises into an oscillating band; a single cross marks the unclipped run that overflows after one update](../../figures/NN14_clipping.png)

**Common mistake.** Clipping each parameter array to the threshold separately, or clipping each entry. For the two arrays above, separate clipping would shrink `[[1, 2], [2, 0]]` (norm 3) to norm 1 and `[4]` to `[1]`: the ratio between the arrays changes from `3 : 4` to `1 : 1`, so the update direction changes. Norm clipping with one global norm keeps the direction, as the hand check showed. A second mistake is to believe that clipping repairs vanishing gradients: a gradient of norm `10⁻¹⁰` is below this threshold of 1 and passes unchanged. Clipping never increases a small gradient.

**Why a researcher cares.** Norm clipping is in nearly every training loop for sequence models, including Transformers. Pascanu, Mikolov and Bengio (2013, section 3.2) propose it as their Algorithm 1: "ĝ ← ∂E/∂θ; if ‖ĝ‖ ≥ threshold then ĝ ← (threshold/‖ĝ‖) ĝ", and advise choosing the threshold by looking "at statistics on the average norm over a sufficiently large number of updates". This repository's training script does it at `code/train_gpu.py` line 204: `gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)`, keeping the returned norm for logging. When a run diverges, the logged pre-clip norm is the first thing to read: record how often that pre-clip norm exceeds the threshold. It is not pinned to the threshold by clipping. The post-clip gradient norm is bounded by the threshold. For plain gradient descent, the update length is the learning rate times that post-clip norm. With `g = (3,4)`, threshold 1 and learning rate 0.01, the pre-clip norm is 5, the clipped gradient is `(0.6,0.8)`, and the update length is 0.01; halving the learning rate halves that length. Other optimizers can transform the gradient further, so inspect their actual updates separately.

## Variable lengths: separate the function from the objective

For length \(\ell_b\), define \(m_{bt}=1\) when \(t\le\ell_b\). We choose **freeze-on-inactive**:
\[
\tilde h_t=\tanh(x_tW_x+h_{t-1}W_h+b),\qquad
h_t=m_t\odot\tilde h_t+(1-m_t)\odot h_{t-1}.
\]
The formula describes finite values. Implementation branches on active rows and need not evaluate an inactive candidate. `0 * NaN` is NaN in floating point; multiplication by a mask does not rescue a nonfinite computed candidate. Our initial API requires every input element finite, validates all IDs, and has finite resource limits. It skips inactive arithmetic. It admits finite, correctly shaped padding inside those limits, including large values when their rows are inactive; it does not admit arbitrary nonfinite or unbounded padding.

Reverse uses the total seed \(g_t\) as above, but
\[
\bar z_t=m_t\odot g_t\odot(1-\tilde h_t^2),\qquad
\bar h_{t-1}=(1-m_t)\odot g_t+\bar z_tW_h^\mathsf T.
\]
Inactive input and parameter contributions are zero. Its state seed travels through the identity edge. A zero-length member has every stored state equal to \(h_0\). Direct seeds on its frozen outputs still contribute to \(\bar h_0\). An objective can instead seed only the last valid output or the final frozen state; specify which.

A **loss mask** \(w_{bt}\) decides which losses count. It need not equal the state mask. For real-token losses \(L_{bt}\) and \(N=\sum_{bt}w_{bt}>0\), token mean is \(L=N^{-1}\sum_{bt}w_{bt}L_{bt}\); its per-token seed includes \(w_{bt}/N\). Equal sequence weighting uses \(B^{-1}\sum_b\ell_b^{-1}\sum_{t\le\ell_b}L_{bt}\), requiring positive lengths or a separately declared policy. Longer sequences get more weight in token mean. Dividing both the seed and the shared gradient bank by \(N\) averages twice. Our core accepts seeds and has no hidden loss reduction. An all-masked mean is undefined and is refused by the separate token-mean helper.


Read the [stable log-loss derivation](../../lessons/09_information_and_learning/073_stable_log_sum_exp_softmax_and_log_loss.md), then [loss and memory interpretation](sequence_mechanisms/INTERPRETATION.md). Its seven-logit counterexample is constructed algebra: loss can fall while a fixed argmax carries no payload information. Those logits were not stored for the study, so this is not an observed explanation of its failure. Transformer [notebook 07](../../documents/03_transformer/notebooks/07_token_loss_smoothing_and_tying.ipynb) and [notebook 10](../../documents/03_transformer/notebooks/10_greedy_beam_eos_and_failures.ipynb) separately connect selected-token loss and decoding decisions.

### Step by step: padding, the state mask and the loss mask

**A correction to the text above.** The displayed masked reverse labels the seed sent by step t as `h̄_{t−1}`. Under this chapter's total-adjoint definition, it must instead be `h̄_{t−1}^future = (1−m_t) ⊙ g_t + z̄_t W_hᵀ`. At the preceding time, add its direct seed: `g_{t−1} = s_{t−1} + h̄_{t−1}^future`. For exercise 13's length-one sequence and direct seeds `(1,2,3)`, inactive step 3 sends 3 to time 2; time 2's total is `2+3 = 5`; time 1's total is `1+5 = 6`. The sent seed and the total seed are distinct. In the LSTM and GRU cell rules below, seeds returned to previous states are also future contributions for the preceding time; add that time's direct seeds before reversing its cell.

Words used. Sequences in one batch have different lengths, and an array needs one length, so the short ones are filled up with **padding**: values that mean nothing. A **mask** is an array of 0s and 1s that marks which positions are real (1) and which are padding (0). This section uses two masks with different jobs: the **state mask** decides whether the state is updated at a position, and the **loss mask** decides whether a position's loss is counted.

**Say it aloud.**

- `h_t = m_t ⊙ h̃_t + (1 − m_t) ⊙ h_{t−1}`: "h at t equals m at t times h tilde at t, plus one minus m at t, times h at t minus one". By meaning: "where the position is real, take the freshly computed state; where it is padding, keep the old state". `h̃` is read "h tilde": the candidate state.
- `h̄_{t−1}^future = (1 − m_t) ⊙ g_t + z̄_t W_hᵀ`: "the future contribution to the previous state passes through the identity at padding or through the cell at a real position". Then `g_{t−1} = s_{t−1} + h̄_{t−1}^future`: "add the previous time's direct seed to get its total".
- `L = (1/N) Σ w_bt L_bt`: "the token mean: add the counted losses and divide by how many were counted".
- Do not say "padding is ignored" without saying which of the two masks does the ignoring.

**How to think about it.**

1. What does the function need? That a sequence's states do not depend on what the padding contains. Freezing achieves it: after the last real step the state is copied.
2. What does the objective need? That padded positions add no loss. The loss mask achieves it.
3. Are they the same array? Often, but not necessarily: a model may read every real token (state mask 1) and be scored only on some of them (loss mask 1 on fewer positions).
4. What passes backward at a frozen step? The copy `h_t = h_{t−1}` has derivative 1, so the seed passes back unchanged, and that step adds nothing to any parameter gradient.
5. Which mean? A token mean gives each token the same weight, so long sequences count for more. A sequence mean gives each sequence the same weight. They are different objectives.
6. What would break it? Computing the padded candidate and multiplying by 0: in floating point `0 × NaN` is NaN, so a non-finite candidate survives the mask.

**In Python, line by line.** The Boolean state mask has shape `(B,T)`. At Python time index t, `m[:,t]` has shape `(B,)`; use `m[:,t,None]` to insert a feature axis and obtain `(B,1)`. NumPy aligns shapes from the right, so `(B,)` would act on features if `B = H`, and usually fails if they differ. `(B,1)` applies one decision to every feature of each batch row. For finite, already computed candidates, the algebra is `m_t*candidate + (1-m_t)*old`. Branch on active rows before computing candidates when inactive arithmetic must be skipped.

<!-- run:NN14-23 -->
```python
import numpy as np

m = np.array([[True], [False]])       # (B=2, T=1)
candidate = np.array([[1, 2], [3, 4]]) # (B=2, H=2), finite values
old = np.array([[10, 20], [30, 40]])
wrong_mask = m[:, 0]                  # (B,), mistakenly aligns with features
right_mask = m[:, 0, None]            # (B, 1), repeats across features
print('mask shapes:', wrong_mask.shape, right_mask.shape)
print('wrong: selects columns:', np.where(wrong_mask, candidate, old).tolist())
print('right: selects rows:', np.where(right_mask, candidate, old).tolist())
```
<!-- out:NN14-23 -->
```text
mask shapes: (2,) (2, 1)
wrong: selects columns: [[1, 20], [3, 40]]
right: selects rows: [[1, 2], [30, 40]]
```

- `m[:,0,None]` keeps the two batch rows and inserts one feature slot. Its 1 or 0 repeats across that row's features.
- With `B = H = 2`, the wrong expression runs but picks columns: `[[1,20],[3,40]]`. The right expression picks whole rows: `[[1,2],[30,40]]`.
- For an inactive row in reverse, its whole incoming seed passes to the previous state. The same `(B,1)` mask shape is needed when writing that formula with arrays.

**By hand, every step.** Worked example 6, with the linear cell `h_t = x_t·1 + h_{t−1}·(1/2)`, `h_0 = 0`. Member A: inputs `(1, 2, 0)`, length 3. Member B: inputs `(2, 99, −77)`, length 1; the 99 and −77 are padding.

1. A: `h_1 = 1`, `h_2 = 2 + 1/2 = 5/2`, `h_3 = 0 + 5/4 = 5/4`.
2. B, step 1 (real): `h_1 = 2 + 0 = 2`.
3. B, step 2 (padding): mask 0, copy: `h_2 = 2`. The input 99 is not read.
4. B, step 3 (padding): copy: `h_3 = 2`.
5. Reverse for B with seed 1 on its final state. Step 3 is a copy: the seed 1 passes to `h_2`. Step 2 is a copy: the seed 1 passes to `h_1`. Step 1 is real: `z̄_1 = 1`; `x̄_1 = z̄_1·W_x = 1`; contribution to `W̄_h`: `h_0·z̄_1 = 0`; sent to `h_0`: `1·(1/2) = 1/2`.
6. Without the mask B would be `h_2 = 99 + 2/2 = 100`, `h_3 = −77 + 100/2 = −27`: the padding has become the state.
7. Worked example 7. Losses A `(1, 1, 1)`, B `(9)`. Token mean: `(1 + 1 + 1 + 9)/4 = 12/4 = 3`. Sequence mean: A's mean is `3/3 = 1`, B's mean is `9/1 = 9`, and `(1 + 9)/2 = 5`.
8. Weights. Token mean: each of the four tokens has weight `1/4`. Sequence mean: each A token has `(1/2)·(1/3) = 1/6`, the B token has `(1/2)·1 = 1/2`. Check: `3·(1/6) + 1/2 = 1`.

**In Python, line by line.**

<!-- run:NN14-10 -->
```python
from fractions import Fraction as Fr

W_x, W_h = Fr(1), Fr(1, 2)                   # the linear cell of worked example 2 (identity in place of tanh)


def run(x, length, h0=Fr(0)):
    """Freeze-on-inactive: after `length` real steps the state is copied, and the input is not read."""
    h, states = h0, []
    for t in range(len(x)):
        active = t < length                  # the state mask m_t
        if active:
            h = x[t] * W_x + h * W_h
        states.append(h)
    return states


A = run([Fr(1), Fr(2), Fr(0)], length=3)
B = run([Fr(2), Fr(99), Fr(-77)], length=1)
B_other_padding = run([Fr(2), Fr(0), Fr(0)], length=1)
print("A states:", [str(v) for v in A])
print("B states:", [str(v) for v in B], " (padding 99, -77)")
print("B states:", [str(v) for v in B_other_padding], " (padding 0, 0)")

# wrong: update on padded steps as if they were real
h, wrong = Fr(0), []
for v in [Fr(2), Fr(99), Fr(-77)]:
    h = v * W_x + h * W_h
    wrong.append(h)
print("B without the mask:", [str(v) for v in wrong])

# two ways to average the per-token losses of worked example 7
loss_A, loss_B = [Fr(1), Fr(1), Fr(1)], [Fr(9)]
token_mean = (sum(loss_A) + sum(loss_B)) / (len(loss_A) + len(loss_B))
sequence_mean = (sum(loss_A) / len(loss_A) + sum(loss_B) / len(loss_B)) / 2
print("token mean:", token_mean, "  weights per token: A", Fr(1, 4), " B", Fr(1, 4))
print("sequence mean:", sequence_mean, "  weights per token: A", Fr(1, 2) / 3, " B", Fr(1, 2) / 1)
```
<!-- out:NN14-10 -->
```text
A states: ['1', '5/2', '5/4']
B states: ['2', '2', '2']  (padding 99, -77)
B states: ['2', '2', '2']  (padding 0, 0)
B without the mask: ['2', '100', '-27']
token mean: 3   weights per token: A 1/4  B 1/4
sequence mean: 5   weights per token: A 1/6  B 1/2
```

- `def run(x, length, h0=Fr(0)):` runs one sequence. `active = t < length` is the state mask for position t.
- `if active:` the state is updated only at real positions. At a padded position the code does not read `x[t]` at all; it appends the old state again. This is the "branch, do not multiply" rule of the section.
- The two `B states` lines use different padding and print the same states: the function does not depend on padding.
- The `wrong` loop updates at every position: `2, 100, −27`.
- `token_mean` divides the total loss by the number of tokens; `sequence_mean` averages each sequence first. The printed weights are those of step 8.

**Common mistake.** Dividing twice. If the per-token seeds already contain the factor `1/N` and the summed parameter gradient is then divided by N again, the gradient is N times too small. The extra division scales the supplied gradient by `1/N`. For plain gradient descent at the same parameters it scales that step by `1/N`; its effect on convergence depends on the learning rate and optimizer. For `L(θ) = θ²/2`, `θ = 1`, learning rate 3 and `N = 4`, the correct-gradient update gives `1 − 3·1 = −2`, while the extra-divided update gives `1 − 3/4 = 1/4`. Repeated updates multiply θ by −2 versus 1/4: the former diverges and the latter converges. How to notice: compare one parameter's gradient with a finite difference of the loss as it is reported. A second mistake: masking the hidden state of an LSTM and not its cell state (see the LSTM section).

**Why a researcher cares.** The Transformer has no state to freeze, but it has the same two jobs with the same two tools. A padding mask keeps real positions from attending to padding (the function), and the loss is computed only on real target tokens (the objective); the main tutorial's attention code takes the mask as an argument of `scaled_dot_product_attention` in `code/01_attention_numpy.py` (line 37). A reported loss means little until it is known whether it is a token mean or a sequence mean: with example 7's numbers the same model scores 3 or 5.

## Carry, reset and detach are different operations

Carry passes the last state into the next chunk. Reset replaces it with a declared initial value at a sequence boundary. Detach carries the same numbers while treating them as constants for reverse across that boundary. Detach therefore changes the derivative graph even when the forward values match. Truncated BPTT limits a derivative horizon; it is generally a biased derivative of the uninterrupted objective. A cache for one chunk can return its \(\bar h_0\); pass that into the preceding chunk’s final-state seed to recover full BPTT, provided parameters are the same saved version. Updating parameters between chunks changes that equivalence.

State per stream must remain attached to the correct stream ID. Shuffling batch rows without moving states changes the forward function. A derivative cache should not be confused with reusable inference state. The initial source uses owned copied inputs and private saved arrays: caller mutation does not silently alter an old reverse. It supports no trainer, optimizer, state registry or persistence system.

### Step by step: three things that can happen to the state at a chunk boundary

Words used. A long stream is processed in pieces called **chunks**. At the boundary between two chunks the state can be **carried** (the next chunk starts from it, and gradients flow back through it), **reset** (the next chunk starts from a fixed initial value), or **detached** (the next chunk starts from the same numbers, but reverse mode treats them as constants). **Truncated BPTT** is training with detach at chunk boundaries: gradients travel back at most one chunk.

**Say it aloud.** "Carry: same numbers, same graph. Detach: same numbers, the graph is cut. Reset: replace the carried state by the declared initial state." Do not say "detach clears the state": the forward values after a detach are those of a carry. A reset can also leave the number unchanged: carrying a zero state and resetting to the fixed constant zero both give zero. Their boundary derivatives with respect to the preceding state are 1 and 0, respectively; the operation defines reset, not numerical inequality.

**How to think about it.**

1. Which question does each operation answer? Carry and reset decide the forward function. Detach decides only which derivatives are computed.
2. What does detach lose? Every route from a later loss back to earlier inputs and to earlier uses of the shared weights.
3. Why do it anyway? Memory and time: a straightforward full-BPTT implementation saves every state. **Activation checkpointing** saves selected states and recomputes intermediate forward values during reverse. With the same inputs, parameters and any random choices, this trades computation for storage while preserving the full derivative; detach cuts derivative routes. In example 2, recomputing `h_1 = 1` and `h_2 = 5/2` still gives `W̄_h = 0 + 1/2 + 5/2 = 3`. Detaching after step 2 gives only `5/2`.
4. What is the price? The computed gradient is not the gradient of the objective. It leaves out the long routes, which are the ones that would teach long memory.
5. What must stay attached to what? Each stream's state to that stream. Reordering batch rows without reordering the states gives every stream another stream's memory.

**By hand, every step.** Worked example 9: the linear cell with `x = (1, 2, 0)`, `W_x = 1`, `W_h = 1/2`, objective `h_3`, boundary after step 2.

1. Forward, carry or detach alike: `h_1 = 1`, `h_2 = 5/2`, `h_3 = 5/4`.
2. Carry: the reverse is the table of the earlier section: `x̄ = (1/4, 1/2, 1)`, `W̄_h = 5/2 + 1/2 + 0 = 3`.
3. Detach: step 3 sees `h_2 = 5/2` as a constant. `x̄_3 = 1`. Contribution to `W̄_h`: `h_2·1 = 5/2`. Nothing is sent back.
4. So `x̄_1 = x̄_2 = 0`, and `W̄_h = 5/2`: the `1/2` contributed at step 2 is missing.
5. Reset (worked example 12): chunk 2 starts from 0, so `h_3 = 0·1 + 0·(1/2) = 0`. The forward value itself has changed.

**In Python, line by line.**

<!-- run:NN14-11 -->
```python
import torch


def run(detach_after_step_2):
    x = torch.tensor([1.0, 2.0, 0.0], dtype=torch.float64, requires_grad=True)
    w_h = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    h = torch.tensor(0.0, dtype=torch.float64)
    states = []
    for t in range(3):
        h = x[t] * 1.0 + h * w_h              # the linear cell of worked example 2
        states.append(h.item())
        if detach_after_step_2 and t == 1:
            h = h.detach()                    # same number, but no path back through it
    h.backward()                              # objective: the final state
    return states, x.grad.tolist(), w_h.grad.item()


for name, flag in [("carry (full BPTT)", False), ("detach after step 2", True)]:
    states, dx, dwh = run(flag)
    print(f"{name:20s} states {states}  dx {dx}  dW_h {dwh}")
```
<!-- out:NN14-11 -->
```text
carry (full BPTT)    states [1.0, 2.5, 1.25]  dx [0.25, 0.5, 1.0]  dW_h 3.0
detach after step 2  states [1.0, 2.5, 1.25]  dx [0.0, 0.0, 1.0]  dW_h 2.5
```

- `x` and `w_h` are tensors with `requires_grad=True`: PyTorch records the operations on them.
- `h = x[t] * 1.0 + h * w_h`: one step of the linear cell. `states.append(h.item())` stores the plain number.
- `h = h.detach()`: a new tensor with the same value and no history. Operations after this line cannot reach the earlier steps.
- `h.backward()` differentiates the final state. `x.grad` and `w_h.grad` hold the results.
- Output: equal states in both rows; `dx` goes from `[0.25, 0.5, 1.0]` to `[0.0, 0.0, 1.0]`, and `dW_h` from 3.0 to 2.5.

**Common mistake.** Checking a truncated implementation by comparing forward values with the full one. They are equal by construction, so the check cannot fail. How to notice the difference: compare gradients, as the snippet does. The opposite mistake is forgetting to detach when carrying state across training batches: the recorded history of every earlier batch stays attached to the state, so each reverse pass tries to travel back through all of them.

**Why a researcher cares.** Truncation length is the recurrent network's counterpart of a Transformer's context length: it is the longest distance over which training can assign credit. A Transformer makes this limit explicit in its architecture (positions outside the context window are not inputs at all), and inside the window each attention connection permitted by the mask has constant path length. A causal mask forbids future-to-past connections. At generation time a Transformer's key-value cache is a "carry" of computed values that is never differentiated; the section's warning that "a derivative cache should not be confused with reusable inference state" applies there as well.

## A declared forget-gate LSTM and its full reverse

LSTM means “long short-term memory”. [Hochreiter and Schmidhuber’s 1997 paper](https://www.bioinf.jku.at/publications/older/2604.pdf) introduced a constant self-connection and input/output gating, with a selected truncated learning algorithm. The forget gate belongs to the subsequent [Gers, Schmidhuber and Cummins primary publication](https://doi.org/10.1162/089976600300015015). The [IDSIA manuscript](https://sferics.idsia.ch/pub/juergen/FgGates-NC.pdf) is available; its automated text extraction was corrupt during this source check. We cite the publisher abstract for the forget-gate attribution. The following equations are an explicitly chosen modern, peephole-free, independent-gate cell; this derivation is full reverse on these equations, not a claim to reproduce either paper’s algorithm or experiments.

All gates have \((B,H)\). For \(a\in\{f,i,o,g\}\), use separate \(W_a\in\mathbb R^{D\times H}\), \(U_a\in\mathbb R^{H\times H}\), \(b_a\in\mathbb R^H\):
\[
q_a=xW_a+h^-U_a+b_a;\quad
f=\sigma(q_f),\ i=\sigma(q_i),\ o=\sigma(q_o),\ g=\tanh(q_g),
\quad c=f\odot c^-+i\odot g,\quad h=o\odot\tanh(c).
\]
Here \(h^-,c^-\) are previous states; \(\sigma(q)=1/(1+e^{-q})\), derivative \(\sigma(1-\sigma)\). Forget gate \(f\) retains old cell coordinates; input gate \(i\) writes candidate \(g\); output gate \(o\) reveals a transformed cell. There are no peepholes from cell to gate, no coupled input/forget gate, no projection and no dropout in this declared cell.

**A notation note for the text below.** In the bias rule `b̄_a += Σ_b q̄_a`, a labels one gate or candidate and the sum runs over batch rows. With batch index β and feature j shown, write `b̄_a[j] += Σ_{β=0}^{B−1} q̄_a[β,j]`. Say: "for this gate and this feature, add the pre-activation seeds across batch members". Then add each time step's contribution to the same bias bank, as in the earlier vanilla and output-head bias rules.

Let \(\bar h\) include direct and future hidden seeds; let \(\bar c^{\rm future}\) include future cell seeds and any direct cell objective seed. Set \(v=\tanh c\):
\[
\begin{aligned}
\bar o&=\bar h\odot v,\quad
\bar c=\bar c^{\rm future}+\bar h\odot o\odot(1-v^2),\\
\bar f&=\bar c\odot c^-,\quad \bar c^- =\bar c\odot f,\\
\bar i&=\bar c\odot g,\quad \bar g=\bar c\odot i,\\
\bar q_f&=\bar f\odot f(1-f),\quad
\bar q_i=\bar i\odot i(1-i),\\
\bar q_o&=\bar o\odot o(1-o),\quad
\bar q_g=\bar g\odot(1-g^2),\\
\bar x&=\sum_a\bar q_aW_a^\mathsf T,\quad
\bar h^- =\sum_a\bar q_aU_a^\mathsf T,\\
\bar W_a&\mathrel{+}=x^\mathsf T\bar q_a,\quad
\bar U_a\mathrel{+}=(h^-)^\mathsf T\bar q_a,\quad
\bar b_a\mathrel{+}=\sum_b\bar q_a.
\end{aligned}
\]
Descend in time with **two** future-state banks, one for hidden and one for cell. The direct cell edge has factor \(f\). The full state Jacobian on \((h,c)\) also contains every gate’s dependence on \(h^-\); it is not simply \(\operatorname{diag}f\). If \(f\) is held at 1 and no other path alters the cell, that direct route preserves a seed. Learned sigmoid gates at finite logits are strictly between 0 and 1, and repeated multiplication can still decay. This mechanism is not a guarantee of indefinite memory.

Masked LSTM must freeze **both** \(h\) and \(c\) on inactive rows. In reverse both identity edges retain the incoming seeds, while every gate/candidate parameter contribution is zero there. Masking only hidden state leaves a changing cell that can affect a later valid step. Reset and detach must specify both states.

### Step by step: what a gated cell changes, and every LSTM equation read aloud

The plain recurrent cell rewrites its whole state at every step through a matrix and a tanh; that is why its temporal gradient is a product of matrices. The LSTM adds a second state, the **cell state** `c`, whose update is "keep a fraction of the old value, add a fraction of a new value". This part reads each equation, computes one cell by hand, and then measures what the forget gate does to the 50-step gradient.

Words used. The **sigmoid** `σ(q) = 1/(1 + e^(−q))` turns any number into a number between 0 and 1; `σ(0) = 1/2`. A **gate** is a vector of sigmoid outputs used as multipliers: an entry near 0 blocks, an entry near 1 lets through. `⊙` is entry-by-entry multiplication (the PyTorch documentation calls it the Hadamard product). A **pre-activation** is the value before an activation function. The sigmoid inputs `q_f`, `q_i`, `q_o` are gate logits; `q_g`, the input to tanh, is a candidate pre-activation. The same distinction applies to the GRU's sigmoid gate inputs and tanh candidate input `q_n`.

**Say it aloud.** One equation at a time.

- `q_a = x W_a + h⁻ U_a + b_a`: "q sub a equals x times W a, plus h previous times U a, plus b a". Four of these, one for each of f, i, o, g. Each is a full recurrent-cell pre-activation with its own weights: an LSTM has four times the parameters of a plain cell of the same size.
- `f = σ(q_f)`: "f equals sigmoid of q f". By meaning: "the forget gate: for each cell coordinate, the fraction of the old value to keep". The name is misleading: `f = 1` means keep everything, `f = 0` means forget everything.
- `i = σ(q_i)`: "the input gate: for each coordinate, the fraction of the new candidate to write".
- `o = σ(q_o)`: "the output gate: for each coordinate, the fraction of the cell to show as hidden state".
- `g = tanh(q_g)`: "the candidate: the new content, between −1 and 1".
- `c = f ⊙ c⁻ + i ⊙ g`: "c equals f times c previous, plus i times g". By meaning: "new cell equals kept old cell plus written new content". This is the equation that matters most. Notice that it contains no matrix and no squashing function on the route from `c⁻` to `c`.
- `h = o ⊙ tanh(c)`: "h equals o times tanh of c". By meaning: "the hidden state is a gated, squashed view of the cell".
- Reverse: `c̄⁻ = c̄ ⊙ f`: "the seed of the previous cell is the seed of this cell times the forget gate". Compare with the plain cell's `h̄⁻ = z̄ W_hᵀ`: a multiplication by a number between 0 and 1 per coordinate replaces a matrix product and a tanh slope.

**How to think about it.**

1. How many states? Two: `h` (what other parts of the network read) and `c` (the memory). Both pass from step to step; reverse mode carries two seeds.
2. What is new compared with the plain cell? The additive update of `c`. With `f = 1` and `i = 0` the cell is copied exactly, for as many steps as wanted, and the seed passes back exactly.
3. Who decides `f`, `i`, `o`? The network: they are computed from the current input and the previous hidden state, so they differ per coordinate and per time step.
4. Does this remove the vanishing gradient? No. Along the direct cell route the factor per step is `f`, and a sigmoid at a finite logit is below 1. Over T steps the factor is the product of the gates. A gate of 0.5 forgets faster than a plain cell at `σ_max = 0.9`. The gate gives the network a way to *choose* a factor near 1.
5. Are there other routes? Yes: `c` affects `h`, and `h` affects the next step's four `q`. The full Jacobian is not `diag(f)`.
6. What is it not saying? "LSTM" does not name one fixed set of equations. This section declares one variant; PyTorch's differs in bias bookkeeping; the 1997 cell had no forget gate.

**By hand, every step.** Worked example 10: `f = i = o = 1/2`, `g = 1/2`, `c⁻ = 1`, hidden seed `h̄ = 1`, no seed from a future cell.

1. `c = f·c⁻ + i·g = 0.5·1 + 0.5·0.5 = 0.5 + 0.25 = 0.75`.
2. `v = tanh(0.75) ≈ 0.6351` (four decimal places for the state and seed displays below).
3. `h = o·v = 0.5 tanh(0.75) ≈ 0.3176`. Keep the unrounded v until after multiplying.
4. Reverse. `ō = h̄·v = v ≈ 0.6351`.
5. `c̄ = 0 + h̄·o·(1 − v²) = 0.5(1 − v²) ≈ 0.5·0.5966 = 0.2983`.
6. `c̄⁻ = c̄·f = 0.25(1 − v²) ≈ 0.1491`. The seed is halved by the forget gate. Multiplying the already rounded 0.2983 instead gives exactly 0.14915; use the unrounded value to reproduce the snippet.
7. `f̄ = c̄·c⁻ = c̄ ≈ 0.2983`. `ī = c̄·g = c̄/2 ≈ 0.1491`. `ḡ = c̄·i = c̄/2 ≈ 0.1491`.
8. Fifty steps with the gate held fixed: the direct factor is `f^50`. Rounded to two, two and three significant figures: `0.5^50 ≈ 8.9·10⁻¹⁶`; `0.9^50 ≈ 0.0052`; `0.99^50 ≈ 0.605`. The last case is exact: `1^50 = 1`.

**In Python, line by line.**

<!-- run:NN14-12 -->
```python
import math
import numpy as np
import torch


def sigmoid(q):
    return 1.0 / (1.0 + np.exp(-q))


# 1. the cell update with given gate values: worked example 10
f = i = o = 0.5
g = 0.5
c_prev = 1.0
c = f * c_prev + i * g
v = math.tanh(c)
h = o * v
print(f"c = f*c_prev + i*g = {f}*{c_prev} + {i}*{g} = {c}")
print(f"v = tanh(c) = {v:.6f}   h = o*v = {h:.6f}")
h_bar = 1.0
o_bar = h_bar * v
c_bar = h_bar * o * (1 - v ** 2)
print(f"o_bar = {o_bar:.6f}   c_bar = {c_bar:.6f}   c_prev_bar = c_bar*f = {c_bar * f:.6f}")
print(f"f_bar = {c_bar * c_prev:.6f}   i_bar = {c_bar * g:.6f}   g_bar = {c_bar * i:.6f}")

# 2. a full cell from the six equations (row vectors), against torch.nn.LSTMCell
rng = np.random.default_rng(0)
D, H = 3, 2
W = {a: 0.5 * rng.normal(size=(D, H)) for a in "fiog"}    # input weights, one matrix per gate
U = {a: 0.5 * rng.normal(size=(H, H)) for a in "fiog"}    # recurrent weights
bias = {a: 0.5 * rng.normal(size=H) for a in "fiog"}
x = rng.normal(size=D)
h_prev = rng.normal(size=H)
c_prev = rng.normal(size=H)

q = {a: x @ W[a] + h_prev @ U[a] + bias[a] for a in "fiog"}
f_gate, i_gate, o_gate = sigmoid(q["f"]), sigmoid(q["i"]), sigmoid(q["o"])
g_cand = np.tanh(q["g"])
c_new = f_gate * c_prev + i_gate * g_cand
h_new = o_gate * np.tanh(c_new)
print("forget gate f:", np.round(f_gate, 4).tolist(), " input gate i:", np.round(i_gate, 4).tolist())
print("output gate o:", np.round(o_gate, 4).tolist(), " candidate g:", np.round(g_cand, 4).tolist())
print("c:", np.round(c_new, 6).tolist(), " h:", np.round(h_new, 6).tolist())

cell = torch.nn.LSTMCell(D, H).double()
with torch.no_grad():                                  # gate order i, f, g, o; input weights (4H, D), recurrent weights (4H, H)
    cell.weight_ih.copy_(torch.tensor(np.concatenate([W[a].T for a in "ifgo"])))
    cell.weight_hh.copy_(torch.tensor(np.concatenate([U[a].T for a in "ifgo"])))
    cell.bias_ih.copy_(torch.tensor(np.concatenate([bias[a] for a in "ifgo"])))
    cell.bias_hh.zero_()
    h_t, c_t = cell(torch.tensor(x)[None], (torch.tensor(h_prev)[None], torch.tensor(c_prev)[None]))
print("torch c:", np.round(c_t[0].numpy(), 6).tolist(), " torch h:", np.round(h_t[0].numpy(), 6).tolist())
print("LSTM cell parameters:", sum(p.numel() for p in cell.parameters()), " = 4 * (D*H + H*H + 2*H) =", 4 * (D * H + H * H + 2 * H))
```
<!-- out:NN14-12 -->
```text
c = f*c_prev + i*g = 0.5*1.0 + 0.5*0.5 = 0.75
v = tanh(c) = 0.635149   h = o*v = 0.317574
o_bar = 0.635149   c_bar = 0.298293   c_prev_bar = c_bar*f = 0.149146
f_bar = 0.298293   i_bar = 0.149146   g_bar = 0.149146
forget gate f: [0.3241, 0.6719]  input gate i: [0.8252, 0.5711]
output gate o: [0.0583, 0.228]  candidate g: [0.859, 0.9946]
c: [0.921677, -0.297591]  h: [0.04233, -0.065917]
torch c: [0.921677, -0.297591]  torch h: [0.04233, -0.065917]
LSTM cell parameters: 56  = 4 * (D*H + H*H + 2*H) = 56

```

- Part 1 repeats the hand calculation with `math.tanh`; the printed numbers are steps 1 to 7.
- Part 2: `W`, `U`, `bias` are dictionaries with one entry per gate letter. `q = {a: x @ W[a] + h_prev @ U[a] + bias[a] for a in "fiog"}` computes the four pre-activations in this chapter's row convention.
- The next four lines are the six equations, in order: three sigmoids, one tanh, the cell update, the hidden state.
- `torch.nn.LSTMCell(D, H)` stores two stacked weight matrices in the column convention, with gates in the order i, f, g, o. `weight_ih` has shape `(4H,D)` and receives `np.concatenate([W[a].T for a in "ifgo"])`; `weight_hh` has shape `(4H,H)` and receives `np.concatenate([U[a].T for a in "ifgo"])`. Both bias vectors have shape `(4H,)`; one is set to ours and the other to zero. With `D = 3`, `H = 2`, the matrices contain 24 and 16 entries, and the biases contain 8 each: `24+16+8+8 = 56`.
- The `torch c` and `torch h` lines equal ours to six decimals: the equations above are what the library computes.
- 56 parameters: `4·(D·H + H·H + 2·H)` with `D = 3`, `H = 2`.

The PyTorch 2.15 documentation of `torch.nn.LSTM` writes the same cell as `i_t = σ(W_ii x_t + b_ii + W_hi h_{t−1} + b_hi)`, `f_t = σ(W_if x_t + b_if + W_hf h_{t−1} + b_hf)`, `g_t = tanh(W_ig x_t + b_ig + W_hg h_{t−1} + b_hg)`, `o_t = σ(W_io x_t + b_io + W_ho h_{t−1} + b_ho)`, `c_t = f_t ⊙ c_{t−1} + i_t ⊙ g_t`, `h_t = o_t ⊙ tanh(c_t)`.

#### Continue the reverse through pre-activations, weights and both previous states

**How to think about it.** Gate values alone do not specify matrix gradients. Supply the inputs and weights that produced them. Use one batch member, two input features and one hidden feature: `x = (1,2)`, `h⁻ = 1/2`, `c⁻ = 1`. For every gate a, set the column `W_a = (1/4,−1/8)ᵀ` and the one-by-one matrix `U_a = (1/2)`. Set `b_f = b_i = b_o = −1/4`, and `b_g = atanh(1/2) − 1/4`. Here `atanh` is the inverse of tanh: `tanh(atanh(1/2)) = 1/2`.

**By hand, every step.**

1. For every gate, the input contribution is `x W_a = 1·(1/4) + 2·(−1/8) = 0`. The recurrent contribution is `h⁻ U_a = (1/2)(1/2) = 1/4`.
2. Add the biases: `q_f = q_i = q_o = 0`, `q_g = atanh(1/2)`. Thus `f = i = o = g = 1/2`, exactly the cell values above. The objective is `L = h`, with hidden seed 1 and future cell seed 0.
3. Keep `v = tanh(3/4)` and write `C = c̄ = (1/2)(1 − v²)`. The gate-value seeds are `f̄ = C`, `ī = C/2`, `ō = v`, `ḡ = C/2`.
4. Each sigmoid slope is `(1/2)(1−1/2) = 1/4`; the candidate tanh slope is `1−(1/2)² = 3/4`. Multiply each gate-value seed by its slope: `q̄_f = C/4`, `q̄_i = C/8`, `q̄_o = v/4`, `q̄_g = 3C/8`.
5. The affine rule now gives, for each gate a, `W̄_a = xᵀ q̄_a = (q̄_a,2q̄_a)ᵀ`, shape `(2,1)`. Also `Ū_a = h⁻ q̄_a = q̄_a/2`, shape `(1,1)`, and `b̄_a = q̄_a`. For example the forget matrix receives `(C/4,C/2)ᵀ ≈ (0.074573,0.149146)ᵀ` (six decimal places). The input factor is x, not the candidate g or the cell state.
6. All four gates read the same x and `h⁻`, so their reverse contributions add. Let `S = q̄_f + q̄_i + q̄_o + q̄_g = 3C/4 + v/4`. Then `x̄ = Σ_a q̄_a W_aᵀ = (S/4,−S/8) ≈ (0.095627,−0.047813)`, and `h̄⁻ = Σ_a q̄_a U_aᵀ = S/2 ≈ 0.191253`.
7. The other previous-state seed follows the direct cell edge: `c̄⁻ = C f = C/2 ≈ 0.149146`. Keep it separate from `h̄⁻`. Across a sequence these are the two future seeds of the previous time; parameter contributions add across time and batch.
8. Check every result by a different route: perturb each input, previous state, weight and bias in the forward equations and compare the central differences with the reverse results. This checks this finite example, not every possible LSTM input.

**Say it aloud.** "Gate or candidate seed times activation slope gives the pre-activation seed. Input transpose times pre-activation seed gives the matrix contribution. Add the four routes to the old hidden state, and keep the old cell seed in its own bank."

**In Python, line by line.** Predict the two entries of `dW_f` before running. The printed columns follow steps 3 to 7; all displayed decimals keep six places.

<!-- run:NN14-20 -->
```python
import numpy as np

# Two input features, one hidden feature. Order throughout: f, i, o, g.
x = np.array([1.0, 2.0])
h_prev, c_prev = 0.5, 1.0
W = np.array([[0.25, -0.125]] * 4)  # row a stores W_a[:, 0]
U = np.full(4, 0.5)                 # U_a is a 1-by-1 matrix
bias = np.array([-0.25, -0.25, -0.25, np.arctanh(0.5) - 0.25])


def forward(x, h_prev, c_prev, W, U, bias):
    q = W @ x + h_prev * U + bias
    f, i, o = 1 / (1 + np.exp(-q[:3]))
    g = np.tanh(q[3])
    c = f * c_prev + i * g
    return o * np.tanh(c), (q, f, i, o, g, c)


loss, (q, f, i, o, g, c) = forward(x, h_prev, c_prev, W, U, bias)
v = np.tanh(c)
c_bar = o * (1 - v * v)             # objective L = h: hidden seed 1, future cell seed 0
gate_bar = np.array([c_bar * c_prev, c_bar * g, v, c_bar * i])
slopes = np.array([f * (1-f), i * (1-i), o * (1-o), 1-g*g])
q_bar = gate_bar * slopes
dW = q_bar[:, None] * x[None, :]    # each row holds the two entries of x^T q_bar_a
dU, db = h_prev * q_bar, q_bar.copy()
dx, dh_prev, dc_prev = q_bar @ W, q_bar @ U, c_bar * f
print("q (f, i, o, g):", np.round(q, 6).tolist())
print(f"c = {c:.6f}  h = {loss:.6f}  c_bar = {c_bar:.6f}")
print("gate   gate_bar    slope     q_bar     dW_a[0]  dW_a[1]    dU_a      db_a")
for k, a in enumerate("fiog"):
    print(f" {a}    {gate_bar[k]:9.6f} {slopes[k]:8.6f} {q_bar[k]:9.6f}"
          f" {dW[k, 0]:10.6f} {dW[k, 1]:9.6f} {dU[k]:9.6f} {db[k]:9.6f}")
print("dx:", np.round(dx, 6).tolist(), f" dh_prev: {dh_prev:.6f}  dc_prev: {dc_prev:.6f}")

# Independent check: perturb every input, previous state, weight and bias in the forward only.
args = [x, np.array(h_prev), np.array(c_prev), W, U, bias]
grads = [dx, np.array(dh_prev), np.array(dc_prev), dW, dU, db]
checks = []
eps = 1e-6
for k, (arg, grad) in enumerate(zip(args, grads)):
    for index in np.ndindex(arg.shape):
        plus, minus = [a.copy() for a in args], [a.copy() for a in args]
        plus[k][index] += eps
        minus[k][index] -= eps
        fd = (forward(*plus)[0] - forward(*minus)[0]) / (2 * eps)
        checks.append(np.isclose(fd, grad[index], rtol=1e-6, atol=1e-8))
print("every input/state/parameter derivative agrees with finite differences:", bool(all(checks)))
```
<!-- out:NN14-20 -->
```text
q (f, i, o, g): [0.0, 0.0, 0.0, 0.549306]
c = 0.750000  h = 0.317574  c_bar = 0.298293
gate   gate_bar    slope     q_bar     dW_a[0]  dW_a[1]    dU_a      db_a
 f     0.298293 0.250000  0.074573   0.074573  0.149146  0.037287  0.074573
 i     0.149146 0.250000  0.037287   0.037287  0.074573  0.018643  0.037287
 o     0.635149 0.250000  0.158787   0.158787  0.317574  0.079394  0.158787
 g     0.149146 0.750000  0.111860   0.111860  0.223720  0.055930  0.111860
dx: [0.095627, -0.047813]  dh_prev: 0.191253  dc_prev: 0.149146
every input/state/parameter derivative agrees with finite differences: True
```

- `forward` evaluates the same four affine maps and gate equations from the supplied arrays. `W[k]` stores gate k's input column as a row for compact printing; it represents `W_a[:,0]`, not a change to the chapter's convention.
- `gate_bar` collects the four gate-value seeds; `slopes` holds three sigmoid slopes and one tanh slope. Their elementwise product gives `q_bar`.
- `q_bar[:, None] * x[None, :]` forms one outer product per gate or candidate: its two entries are the two input-matrix contributions. `dU` uses the previous hidden state; `db` copies the pre-activation seeds for this single batch member.
- `q_bar @ W` and `q_bar @ U` add the four reverse routes to x and `h⁻`. `c_bar * f` is the distinct route to `c⁻`.
- The final loop copies the arguments, changes one entry by `±eps`, and uses only `forward` to estimate its derivative. `np.ndindex` visits every entry, including the scalar states; `np.isclose` compares with the stated absolute and relative tolerances.

Now the measurement: eight units, 50 steps, random inputs, default PyTorch initialisation.

<!-- run:NN14-13 -->
```python
import torch

T = 50
print("direct cell route over 50 steps, forget gate held at f:")
for f in (0.5, 0.9, 0.99, 1.0):
    print(f"  f = {f:<4}  f^50 = {f ** T:.3e}")

torch.manual_seed(0)
H = 8
xs = torch.randn(T, 1, H, dtype=torch.float64)

# a plain tanh recurrent cell: sensitivity of sum(h_T) to the initial state h_0
rnn = torch.nn.RNNCell(H, H).double()
h0 = torch.zeros(1, H, dtype=torch.float64, requires_grad=True)
h = h0
for t in range(T):
    h = rnn(xs[t], h)
grad_rnn = torch.autograd.grad(h.sum(), h0)[0].norm().item()

# an LSTM cell with the same sizes; then the same cell with its forget-gate bias raised
def lstm_influence(forget_bias):
    torch.manual_seed(1)
    cell = torch.nn.LSTMCell(H, H).double()
    with torch.no_grad():
        cell.bias_ih[H:2 * H] += forget_bias      # entries H..2H-1 are the forget gate (order i, f, g, o)
    c0 = torch.zeros(1, H, dtype=torch.float64, requires_grad=True)
    h, c = torch.zeros(1, H, dtype=torch.float64), c0
    gates = []
    for t in range(T):
        q = xs[t] @ cell.weight_ih.T + cell.bias_ih + h @ cell.weight_hh.T + cell.bias_hh
        gates.append(torch.sigmoid(q[:, H:2 * H]).mean().item())
        h, c = cell(xs[t], (h, c))
    return torch.autograd.grad(c.sum(), c0)[0].norm().item(), sum(gates) / T

print(f"plain tanh RNN:  norm of d(sum h_50)/d h_0 = {grad_rnn:.3e}")
for fb in (0.0, 3.0, 6.0):
    influence, mean_f = lstm_influence(fb)
    print(f"LSTM, forget bias +{fb:.0f}: mean forget gate {mean_f:.3f}   norm of d(sum c_50)/d c_0 = {influence:.3e}")
```
<!-- out:NN14-13 -->
```text
direct cell route over 50 steps, forget gate held at f:
  f = 0.5   f^50 = 8.882e-16
  f = 0.9   f^50 = 5.154e-03
  f = 0.99  f^50 = 6.050e-01
  f = 1.0   f^50 = 1.000e+00
plain tanh RNN:  norm of d(sum h_50)/d h_0 = 2.338e-15
LSTM, forget bias +0: mean forget gate 0.471   norm of d(sum c_50)/d c_0 = 3.792e-14
LSTM, forget bias +3: mean forget gate 0.941   norm of d(sum c_50)/d c_0 = 2.083e-01
LSTM, forget bias +6: mean forget gate 0.997   norm of d(sum c_50)/d c_0 = 3.884e+00
```

- The first loop prints `f^50` for four fixed gate values: step 8 of the hand calculation.
- `torch.nn.RNNCell(H, H)` is a plain tanh cell. `torch.autograd.grad(h.sum(), h0)[0].norm()` is the size of the derivative of the sum of the final state with respect to the initial state: `2.3·10⁻¹⁵`. More precisely, `‖∂(sum h_50)/∂h_0‖ ≈ 2.338·10⁻¹⁵`: this is sensitivity of the final coordinate sum to the initial state `h_0`, not a norm of the full state-to-state Jacobian. Output sensitivities can cancel in a sum. In this chapter's row convention, take `J = [[1,−1],[0,0]]` and forward map `y = x J = (x_0,−x_0)`. For `L = y_0+y_1`, the output seed is `(1,1)` and the reverse row is `(1,1) Jᵀ = (1−1,0+0) = (0,0)`. Nevertheless `‖J‖₂ = √2`: a change in x_0 changes both outputs. NumPy stores a one-dimensional vector without row/column orientation, so `np.ones(2) @ J.T` and `J @ np.ones(2)` have the same entries. For explicit two-dimensional row arrays, use `seed @ J.T`. A zero sum-seeded gradient does not establish zero sensitivity of every final-state direction.
- `lstm_influence(forget_bias)` builds an LSTM cell and adds a constant to the forget gate's bias. `cell.bias_ih[H:2 * H]` are the forget entries because of the order i, f, g, o.
- Inside the loop, `torch.sigmoid(q[:, H:2 * H]).mean()` recomputes the forget gate to record its mean value.
- Results. Bias +0: mean forget gate 0.47, sum-seeded sensitivity `3.8·10⁻¹⁴`: both this cell statistic and the plain cell's hidden-state statistic are tiny; they are different measured quantities. Bias +3: mean gate 0.94, influence 0.21. Bias +6: mean gate 0.997, influence 3.9 (a pure copy of eight coordinates would give `√8 ≈ 2.83`; the full sensitivity also includes the hidden/gate routes, and norms of these contributions cannot be subtracted to isolate one route).
- What to conclude: the architecture makes a long route *possible*; whether it is open depends on the gate values, which depend on the parameters.

**Picture.** Left: one LSTM step. The thick orange line along the top is the cell state; the only things on it are a multiplication by `f` and an addition. Everything computed from `x` and `h⁻` (the four boxes) reaches the cell through those two operations. Right: the factor `f^t` on the direct cell route against the number of steps, on a log axis, for four gate values.

![Left: a diagram of one LSTM step with the cell state running along the top through a times f node and a plus node, fed by four boxes for the gates f, i, o and the candidate g. Right: four lines of f to the power t on a log axis; f equal to one stays flat and f equal to one half falls fastest](../../figures/NN14_lstm.png)

**Common mistake.** Reading "LSTMs solve the vanishing gradient problem" as a property of the equations. The measurement above shows an LSTM with default initialisation whose 50-step sum-seeded sensitivity is of order `10⁻¹⁴`. Inspect the product of forget gates along each coordinate over time. If one coordinate's gate stays near 0.5 at every step, its direct route approximately halves each step. The mean alone cannot establish this. Two coordinates with fixed gates `(0.1,0.9)` have mean 0.5 but 50-step products `10⁻⁵⁰` and approximately `0.0051538`, respectively; neither equals `0.5^50 ≈ 8.8818·10⁻¹⁶`.

**Why a researcher cares.** What the primary source says, limited to what was opened: Hochreiter and Schmidhuber (1997), in the copy linked from the section above, state in the abstract that the method "can learn to bridge minimal time lags in excess of 1000 discrete time steps by enforcing constant error flow through 'constant error carrousels' within special units" and that "Multiplicative gate units learn to open and close access to the constant error flow". The carrousel is a unit with a self-connection of fixed weight 1.0: in this section's notation, the cell line with `f` fixed at 1. That paper has an input gate and an output gate; the word "forget" does not occur in it. The forget gate is attributed by the section above to Gers, Schmidhuber and Cummins, a paper not opened for this layer (see Sources). The idea that survives into the Transformer is the additive route: a residual connection `x + Sublayer(x)` carries a value past a transformation by addition, as the cell line does with `f = 1`. The main tutorial treats the LSTM in [chapter 5, section 5.6](../../../tutorial/05_sequences_before_transformers.md#56-lstms-and-grus-rnns-with-gates) and [Foundations Part 2, section 10](../../../tutorial/00_nn_foundations_2_architectures.md#10-lstm-and-gru-every-gate-has-a-job); its code is `lstm_update` in `code/sequence_memory.py` (line 28).

## A declared GRU and its full reverse

GRU means “gated recurrent unit”. [Cho et al., section 2.3, equations 5–8](https://aclanthology.org/D14-1179.pdf) use a retain gate \(z_{\rm Cho}\) in \(h=z_{\rm Cho}h^-+(1-z_{\rm Cho})n\), with reset before recurrent multiplication. Here we deliberately use a **write gate** \(z=1-z_{\rm Cho}\). If original logit is \(q\), then \(z=\sigma(-q)\); every original update-gate weight and bias changes sign under this exact reparameterization. The same numeric gate value cannot mean both retain and write.

Our row-vector, reset-before cell with explicit biases is
\[
r=\sigma(xW_r+h^-U_r+b_r),\quad
z=\sigma(xW_z+h^-U_z+b_z),\quad
u=r\odot h^-,\quad
n=\tanh(xW_n+uU_n+b_n),\quad
h=(1-z)\odot h^-+z\odot n.
\]
Write gate zero preserves old state, one selects candidate (these endpoints are limiting or illustrative settings, not finite-logit sigmoid outputs). Reset-after \(r\odot(h^-U_n)\) defines another function and may have a different bias convention. Matrices do not generally commute with coordinate gating.

For total incoming \(\bar h\), differentiate each named intermediate:
\[
\begin{aligned}
\bar n&=\bar h\odot z,\quad
\bar z=\bar h\odot(n-h^-),\quad
\bar h^-_{\rm direct}=\bar h\odot(1-z),\\
\bar q_n&=\bar n\odot(1-n^2),\quad
\bar u=\bar q_nU_n^\mathsf T,\\
\bar r&=\bar u\odot h^-,\quad
\bar h^-_{u}=\bar u\odot r,\\
\bar q_r&=\bar r\odot r(1-r),\quad
\bar q_z=\bar z\odot z(1-z),\\
\bar x&=\bar q_nW_n^\mathsf T+\bar q_rW_r^\mathsf T+\bar q_zW_z^\mathsf T,\\
\bar h^-&=\bar h^-_{\rm direct}+\bar h^-_u+
\bar q_rU_r^\mathsf T+\bar q_zU_z^\mathsf T.
\end{aligned}
\]
Shared gradients sum \(x^\mathsf T\bar q_a\) for all input matrices; recurrent matrices use \((h^-)^\mathsf T\bar q_r\), \((h^-)^\mathsf T\bar q_z\), and **\(u^\mathsf T\bar q_n\)** for the candidate. Biases sum seeds. The candidate recurrent matrix does not see the ungated state. Full BPTT repeats these steps backward. Inactive GRU rows freeze the single hidden state and take its identity reverse path. A small direct retain route does not exclude amplification through candidate or gate derivatives.

### Step by step: the GRU's two gates, and why the gate's name must be checked

The GRU keeps one state and two gates. This part reads its equations and works the two traps the section names: what the update gate's number means, and where the reset gate is applied.

**By hand, every step.** The complement changes the logit's sign. From the sigmoid definition, `1−σ(q) = 1−1/(1+e^(−q)) = e^(−q)/(1+e^(−q))`. Multiply numerator and denominator by the positive number `e^q`: this is `1/(1+e^q) = σ(−q)`. If `q = xW+h⁻U+b`, the distributive law gives `−q = x(−W)+h⁻(−U)+(−b)`. Thus complementing the retain gate negates every update-gate weight and bias. For `q = log 3`, `e^(−q) = 1/3`, so `σ(q) = 3/4` and its complement is `1/4 = σ(−q)`; NN14-14 checks both values.

**Say it aloud.**

- `r = σ(x W_r + h⁻ U_r + b_r)`: "r, the reset gate: for each coordinate, how much of the old state the candidate may look at".
- `z = σ(x W_z + h⁻ U_z + b_z)`: "z, the write gate: for each coordinate, how much of the candidate to write".
- `u = r ⊙ h⁻`: "u equals r times h previous: the old state as the candidate sees it".
- `n = tanh(x W_n + u U_n + b_n)`: "n, the candidate, computed from the input and the gated old state".
- `h = (1 − z) ⊙ h⁻ + z ⊙ n`: "h equals one minus z times h previous, plus z times n". By meaning: "a mix of old state and candidate, coordinate by coordinate". With `z = 0` the old state is copied: the GRU's additive route.
- Do not say "the update gate is 0.9" without saying whether 0.9 is the share of the old state or of the new.

**How to think about it.**

1. How does it compare with the LSTM? One state, three pre-activations (three times a plain cell's parameters), and the "keep" and "write" shares are tied: they add to 1.
2. Where is the long route? `h̄⁻_direct = h̄ ⊙ (1 − z)`: factor `1 − z` per step, the counterpart of the LSTM's `f`.
3. What are the two conventions for `z`? This chapter: z is the share of the new candidate. Cho et al. (2014), as the section says: z is the share of the old state. One is `1 −` the other, and the logits differ by sign.
4. Does the order of gating and matrix matter? The two placements generally differ. Write `R = diag(r)`; then they are `h R U` and `h U R`. For a fixed reset vector r they agree for every h exactly when `R U = U R`. Entry `(i,j)` of their difference is `(r_i − r_j)U_ij`, so mixing is allowed between coordinates whose gates are equal. A diagonal U guarantees agreement for every r. It is not necessary for a particular r: with `r = (1/2,1/2)`, `h = (1/2,1/2)` and the non-diagonal U below, both placements give `(1,3/2)`.

**By hand, every step.** Worked example 11: `h⁻ = 1/2`, `n = −1/2`, gate value `1/4`.

1. Write-gate reading: `h = (1 − 1/4)·(1/2) + (1/4)·(−1/2) = 3/8 − 1/8 = 1/4`.
2. Retain-gate reading with the same number: `h = (1/4)·(1/2) + (3/4)·(−1/2) = 1/8 − 3/8 = −1/4`. A different sign.
3. Retain gate `3/4`: `(3/4)·(1/2) + (1/4)·(−1/2) = 1/4`. The complement recovers step 1.
4. Reset placement: `h⁻ = (1/2, 1/2)`, `r = (1/2, 3/4)`, `U_n = [[1, 2], [3, 4]]`.
5. Before: `u = (1/4, 3/8)`. `u U_n`: entry 0: `(1/4)·1 + (3/8)·3 = 2/8 + 9/8 = 11/8`; entry 1: `(1/4)·2 + (3/8)·4 = 1/2 + 3/2 = 2`.
6. After: `h⁻ U_n`: entry 0: `(1/2)·1 + (1/2)·3 = 2`; entry 1: `(1/2)·2 + (1/2)·4 = 3`. Then times r: `(1/2·2, 3/4·3) = (1, 9/4)`.
7. `(11/8, 2)` is not `(1, 9/4)`.

**In Python, line by line.**

<!-- run:NN14-14 -->
```python
from fractions import Fraction as Fr
import math

h_prev, n, gate = Fr(1, 2), Fr(-1, 2), Fr(1, 4)

write = (1 - gate) * h_prev + gate * n          # this chapter: the gate says how much NEW candidate to write
retain = gate * h_prev + (1 - gate) * n         # Cho et al.: the gate says how much OLD state to keep
print("write-gate reading :", write)
print("retain-gate reading:", retain, " (same number 1/4, different function)")
print("retain gate 3/4    :", Fr(3, 4) * h_prev + Fr(1, 4) * n, " (the complement gives the write result back)")


def sigmoid(q):
    return 1 / (1 + math.exp(-q))


print("sigmoid(-log 3) =", round(sigmoid(-math.log(3)), 12), "  sigmoid(+log 3) =", round(sigmoid(math.log(3)), 12),
      "  tanh(-log(3)/2) =", round(math.tanh(-math.log(3) / 2), 12))

# where the reset gate is applied: before or after the matrix
h_row = [Fr(1, 2), Fr(1, 2)]
r = [Fr(1, 2), Fr(3, 4)]
U = [[Fr(1), Fr(2)], [Fr(3), Fr(4)]]
u = [r[k] * h_row[k] for k in range(2)]
before = [sum(u[k] * U[k][j] for k in range(2)) for j in range(2)]               # (r * h) U
hU = [sum(h_row[k] * U[k][j] for k in range(2)) for j in range(2)]
after = [r[j] * hU[j] for j in range(2)]                                         # r * (h U)
print("reset before the matrix: (r*h) U =", [str(v) for v in before])
print("reset after the matrix : r*(h U) =", [str(v) for v in after])
```
<!-- out:NN14-14 -->
```text
write-gate reading : 1/4
retain-gate reading: -1/4  (same number 1/4, different function)
retain gate 3/4    : 1/4  (the complement gives the write result back)
sigmoid(-log 3) = 0.25   sigmoid(+log 3) = 0.75   tanh(-log(3)/2) = -0.5
reset before the matrix: (r*h) U = ['11/8', '2']
reset after the matrix : r*(h U) = ['1', '9/4']
```

- `write` and `retain` are the two readings of one gate value; the first three printed lines are steps 1 to 3.
- The `sigmoid` line checks that these gate values are reachable: `σ(−log 3) = 1/4`, `σ(log 3) = 3/4`, and the candidate `tanh(−log(3)/2) = −1/2`.
- `u = [r[k] * h_row[k] ...]` gates first; `before` then multiplies by the matrix. `hU` multiplies first; `after` then gates. The last two lines are steps 5 and 6.

**Common mistake.** Copying weights between two GRU implementations without checking the two conventions. The shapes agree, nothing fails, and the outputs differ, as steps 1 and 2 show with a single number. How to notice: run both on one input and compare outputs before trusting any transferred weights. PyTorch's `torch.nn.GRU` is one such case: its documented update is `h_t = (1 − z_t) ⊙ n_t + z_t ⊙ h_{t−1}`, the retain reading, and it applies the reset gate after the matrix.

**Why a researcher cares.** The lesson carries over to every architecture, the Transformer included: a name ("update gate", "pre-norm", "label smoothing") does not fix a function. Two published models with the same named parts can differ in a placement or a sign convention, and a comparison between them is sound only when the equations have been compared.

#### A full GRU reverse through the reset gate and all state routes

**How to think about it.** Use one batch member, input `x = (1)`, and two hidden coordinates `h⁻ = (1/2,−1/2)`. A nonsymmetric candidate matrix makes its transpose visible. In r, z, n order, choose input matrices (one row each) `W_r = (1/4,−1/2)`, `W_z = (−1/4,1/2)`, `W_n = (1/4,−1/2)`. Choose `U_r = diag(1/2,1/2)`, `U_z = diag(1/4,1/2)`, `U_n = [[1,2],[3,4]]`. Set biases once so that the reset logits are `(0,log 3)`, write logits `(−log 3,0)`, and candidate pre-activations `(atanh(−1/2),atanh(1/2))`. Subtract the input and recurrent contributions from each target pre-activation to obtain its bias; the code does this explicitly. During differentiation these biases stay fixed.

**By hand, every step.** The resulting gates are `r = (1/2,3/4)`, `z = (1/4,1/2)` and candidate `n = (−1/2,1/2)`. The objective `L = h[0] + 2h[1]` supplies row seed `(1,2)`.

1. Gate the old state: `u = r ⊙ h⁻ = (1/4,−3/8)`. The new state is `h = ((3/4)(1/2)+(1/4)(−1/2), (1/2)(−1/2)+(1/2)(1/2)) = (1/4,0)`.
2. Seed the candidate: `n̄ = h̄ ⊙ z = (1/4,1)`. Both tanh slopes equal `1 − (1/2)² = 3/4`, so `q̄_n = (3/16,3/4)`.
3. Multiply by `U_nᵀ` to reach u: the first entry is `(3/16)·1+(3/4)·2 = 27/16`; the second is `(3/16)·3+(3/4)·4 = 57/16`. Thus `ū = (27/16,57/16)`. Multiplying by `U_n` instead would use the wrong columns.
4. Split the product `u = r ⊙ h⁻`. The reset seed is `r̄ = ū ⊙ h⁻ = (27/32,−57/32)`. The old-state contribution is `h̄⁻_u = ū ⊙ r = (27/32,171/64)`.
5. Reset sigmoid slopes are `(1/4,3/16)`. Multiply: `q̄_r = (27/128,−171/512)`.
6. Seed the write gate: `z̄ = h̄ ⊙ (n−h⁻) = (−1,2)`. Multiply by its slopes `(3/16,1/4)` to get `q̄_z = (−3/16,1/2)`.
7. Collect **four** old-state routes: direct `(3/4,1)`; through u `(27/32,171/64)`; through reset logits `q̄_r U_rᵀ = (27/256,−171/1024)`; through write logits `q̄_z U_zᵀ = (−3/64,1/4)`. Add each coordinate: `h̄⁻ = ((192+216+27−12)/256, (1024+2736−171+256)/1024) = (423/256,3845/1024)`.
8. Input routes add too: `x̄ = q̄_n W_nᵀ + q̄_r W_rᵀ + q̄_z W_zᵀ = −21/64 + 225/1024 + 19/64 = 193/1024`.
9. For each input matrix, `W̄_a = xᵀ q̄_a`; because x is 1 here, its one row equals the corresponding pre-activation seed. Bias seeds equal those rows as well. For `U_r` and `U_z`, the two rows are `q̄_a/2` and `−q̄_a/2`, because their input is `h⁻`. For the candidate matrix the input is u: `Ū_n = uᵀ q̄_n = [[3/64,3/16],[−9/128,−9/32]]`. Using `h⁻` here would be wrong.
10. Across time, add each step's `W̄_a`, `Ū_a`, and `b̄_a` into its shared bank. Pass `h̄⁻` to the preceding time and add that time's direct seed before reversing its cell. This example supplies one step's contribution.

**Say it aloud.** "Candidate pre-activation seed times U n transpose reaches the gated old state. Split that product into reset and old-state seeds. Add the direct, candidate, reset-gate and write-gate routes to the old state. The candidate matrix receives gated state transpose times candidate pre-activation seed."

**In Python, line by line.** Predict `ū` and the two rows of `Ū_n`, then run. Decimals are displayed to six places. The final check perturbs every input, state and parameter in the forward equations; it checks this fixture without reusing the reverse formulas.

<!-- run:NN14-21 -->
```python
import numpy as np

# One input feature, two hidden features; gate order r, z, n.
x = np.array([1.0])
h_prev = np.array([0.5, -0.5])
seed = np.array([1.0, 2.0])                  # objective L = h[0] + 2*h[1]
W = np.array([[[0.25, -0.5]], [[-0.25, 0.5]], [[0.25, -0.5]]])
U = np.array([[[0.5, 0.0], [0.0, 0.5]],
              [[0.25, 0.0], [0.0, 0.5]],
              [[1.0, 2.0], [3.0, 4.0]]])
r_target = np.array([0.5, 0.75])
u_target = r_target * h_prev
bias = np.array([
    np.array([0.0, np.log(3.0)]) - x @ W[0] - h_prev @ U[0],
    np.array([-np.log(3.0), 0.0]) - x @ W[1] - h_prev @ U[1],
    np.arctanh(np.array([-0.5, 0.5])) - x @ W[2] - u_target @ U[2],
])


def forward(x, h_prev, W, U, bias):
    r = 1 / (1 + np.exp(-(x @ W[0] + h_prev @ U[0] + bias[0])))
    z = 1 / (1 + np.exp(-(x @ W[1] + h_prev @ U[1] + bias[1])))
    u = r * h_prev
    n = np.tanh(x @ W[2] + u @ U[2] + bias[2])
    h = (1-z) * h_prev + z * n
    return h @ seed, (r, z, u, n, h)


loss, (r, z, u, n, h) = forward(x, h_prev, W, U, bias)
n_bar = seed * z
z_bar = seed * (n-h_prev)
q_n_bar = n_bar * (1-n*n)
u_bar = q_n_bar @ U[2].T
r_bar = u_bar * h_prev
q_r_bar = r_bar * r * (1-r)
q_z_bar = z_bar * z * (1-z)
q_bar = np.array([q_r_bar, q_z_bar, q_n_bar])
routes = np.array([seed*(1-z), u_bar*r, q_r_bar @ U[0].T, q_z_bar @ U[1].T])
dh_prev = routes.sum(axis=0)
dx = sum(q_bar[k] @ W[k].T for k in range(3))
dW = np.array([np.outer(x, q_bar[k]) for k in range(3)])
dU = np.array([np.outer(h_prev, q_r_bar), np.outer(h_prev, q_z_bar), np.outer(u, q_n_bar)])
db = q_bar.copy()
format_row = lambda a: np.round(a, 6).tolist()
print('r:', format_row(r), 'z:', format_row(z), 'u:', format_row(u), 'n:', format_row(n), 'h:', format_row(h))
print('n_bar:', format_row(n_bar), 'z_bar:', format_row(z_bar))
print('q_n_bar:', format_row(q_n_bar), 'u_bar:', format_row(u_bar), 'r_bar:', format_row(r_bar))
print('q_r_bar:', format_row(q_r_bar), 'q_z_bar:', format_row(q_z_bar))
for name, route in zip(('direct', 'through u', 'reset logit', 'write logit'), routes):
    print('h_prev route', name + ':', format_row(route))
print('dx:', format_row(dx), 'dh_prev:', format_row(dh_prev))
for k, gate in enumerate('rzn'):
    print(gate, 'dW:', format_row(dW[k]), 'dU:', format_row(dU[k]), 'db:', format_row(db[k]))

# Perturb every input, old-state, weight and bias entry, keeping the other arguments fixed.
args = [x, h_prev, W, U, bias]
grads = [dx, dh_prev, dW, dU, db]
eps = 1e-6
checks = []
for k, (arg, grad) in enumerate(zip(args, grads)):
    for index in np.ndindex(arg.shape):
        plus, minus = [a.copy() for a in args], [a.copy() for a in args]
        plus[k][index] += eps
        minus[k][index] -= eps
        fd = (forward(*plus)[0] - forward(*minus)[0]) / (2*eps)
        checks.append(np.isclose(fd, grad[index], rtol=1e-6, atol=1e-8))
print('every input/state/parameter derivative agrees with finite differences:', bool(all(checks)))
print('using h_prev instead of u gives the right dU_n:', bool(np.allclose(np.outer(h_prev, q_n_bar), dU[2])))
assert all(checks)
```
<!-- out:NN14-21 -->
```text
r: [0.5, 0.75] z: [0.25, 0.5] u: [0.25, -0.375] n: [-0.5, 0.5] h: [0.25, 0.0]
n_bar: [0.25, 1.0] z_bar: [-1.0, 2.0]
q_n_bar: [0.1875, 0.75] u_bar: [1.6875, 3.5625] r_bar: [0.84375, -1.78125]
q_r_bar: [0.210937, -0.333984] q_z_bar: [-0.1875, 0.5]
h_prev route direct: [0.75, 1.0]
h_prev route through u: [0.84375, 2.671875]
h_prev route reset logit: [0.105469, -0.166992]
h_prev route write logit: [-0.046875, 0.25]
dx: [0.188477] dh_prev: [1.652344, 3.754883]
r dW: [[0.210937, -0.333984]] dU: [[0.105469, -0.166992], [-0.105469, 0.166992]] db: [0.210937, -0.333984]
z dW: [[-0.1875, 0.5]] dU: [[-0.09375, 0.25], [0.09375, -0.25]] db: [-0.1875, 0.5]
n dW: [[0.1875, 0.75]] dU: [[0.046875, 0.1875], [-0.070312, -0.28125]] db: [0.1875, 0.75]
every input/state/parameter derivative agrees with finite differences: True
using h_prev instead of u gives the right dU_n: False
```

- `W[k]`, `U[k]`, and `bias[k]` hold one gate's parameters, in r, z, n order. `forward` evaluates reset and write first, then u, candidate and new state.
- `q_n_bar @ U[2].T` reverses the candidate matrix. `r_bar` and the `through u` row split the product `r*h_prev`.
- `routes.sum(axis=0)` adds the four routes coordinate by coordinate. `dW` forms input outer products; `dU[2]` uses u, while the other recurrent outer products use `h_prev`.
- The finite-difference loop changes one entry at a time while keeping biases and all other arguments fixed. The final False shows that replacing u by the ungated state changes the candidate-matrix derivative in this example.

## Twelve worked examples

### 1. Repeated IDs are repeated edges

Let \(E=[(0,0),(1,-1),(2,1)]\) and IDs \((2,1,2)\). Lookup gives \(((2,1),(1,-1),(2,1))\). Seeds are \((1,2),(3,4),(5,6)\). The first and third positions select the same table row: \(\bar E_2=(1,2)+(5,6)=(6,8)\). Row 1 receives \((3,4)\); row 0 receives zero. The scalar objective is the sum of seed dot gathered row; changing row 2 changes two summands. Overwrite would leave \((5,6)\), missing the first summand. No derivative of ID 2 is being taken.

### 2. A final loss travels through three times

Temporarily replace tanh with identity to expose exact arithmetic. \(x=(1,2,0),W_x=1,W_h=1/2,b=0,h_0=0\). Forward: \(h_1=1\), \(h_2=2+1/2=5/2\), \(h_3=0+5/4=5/4\). For \(L=h_3\), incoming seeds at times 3,2,1 are \(1,1/2,1/4\). Thus \(\bar x=(1/4,1/2,1)\). Contributions to \(\bar W_x\) are \(1/4,1,0\), total \(5/4\). Contributions to \(\bar W_h\) are \(h_0/4=0,h_1/2=1/2,h_2=5/2\), total 3. Bias receives \(1/4+1/2+1=7/4\); \(\bar h_0=(1/4)(1/2)=1/8\). These rational results check a linear reference, not a nonzero tanh trajectory.

### 3. Local and future seeds add

Use the same forward but objective \(L=h_2+2h_3\), direct seeds \((0,1,2)\). At time 3, \(g_3=2\); at 2, \(g_2=1+2/2=2\); at 1, \(g_1=0+2/2=1\). Then \(\bar x=(1,2,2)\). \(\bar W_x=1\cdot1+2\cdot2+0\cdot2=5\); \(\bar W_h=0\cdot1+1\cdot2+(5/2)\cdot2=7\); \(\bar b=5\), \(\bar h_0=1/2\). Counting only direct seeds would incorrectly give \(\bar W_h=6\) and miss \(\bar x_1\).

### 4. Tanh can preserve or shrink a local route

At \(x=0,b=0,h_0=0\), every tanh state is zero. With scalar recurrent weight \(a\), \(\partial h_T/\partial h_0=a^T\). For \(a=1/2,T=3\), it is \(1/8\); for \(a=2\), it is 8. This exact derivative is evaluated at the zero trajectory; it does not claim all nonzero trajectories grow eightfold. At a declared preactivation \(q\), the local derivative becomes \(1-\tanh^2q\). With \(\tanh q=3/5\), that factor is \(16/25\), so one local recurrent factor with \(a=1/2\) is \(8/25\). A check only at zero cannot expose incorrect saved nonzero states.

### 5. Small eigenvalues can hide transient growth

With row convention, let \(W_h=\begin{pmatrix}1/2&0\\1&1/2\end{pmatrix}\) and \(h_0=(0,1)\) in a linear cell. \(h_1=(1,1/2)\); squared norm grows from 1 to \(5/4\), though both eigenvalues are \(1/2\). By multiplication/induction,
\(W_h^t=\begin{pmatrix}2^{-t}&0\\t2^{-(t-1)}&2^{-t}\end{pmatrix}\).
The off-diagonal route initially grows relative to the diagonal route. It eventually decays, but that does not make early amplification disappear. For tanh, its extra diagonal factors change the product again.

### 6. Padding freezes state rather than erasing it

Two scalar members have lengths \((3,1)\), initial states zero, linear weights as example 2, inputs A \((1,2,0)\), B \((2,99,-77)\). A states are \((1,5/2,5/4)\); B states are \((2,2,2)\) under freeze. A final seed and B final seed both 1 give B reverse: time 3 identity to 2, time 2 identity to 1, time 1 active. B input seeds \((1,0,0)\), recurrent contribution zero, initial seed \(1/2\). Replacing B padding by any admitted finite values leaves these quantities unchanged. Updating B on padded steps would produce a different state and derivative.

### 7. Two means express two weighting choices

Valid losses A \((1,1,1)\), B \((9)\) sum to 12 over four tokens. Token mean is 3. Sequence means are 1 and 9, averaged to 5. Token weights are \(1/4\) each; sequence weights are \(1/6\) for each A token and \(1/2\) for B. Neither is universally correct: they answer different questions. In reverse include those weights once. Two all-zero lengths give denominator zero for token mean; returning zero would silently define another objective.

### 8. Tied identity adds lookup and output routes

Use a scalar table \(E=(1,2)\), select ID 1, and tied output score \(y=xE_0\), so \(x=E_1=2\), \(y=2\). Seed 1 gives output-side \(\bar E_0=x=2\), input-side \(\bar x=E_0=1\), then lookup \(\bar E_1=1\). For a repeated use selecting ID 0, \(y=E_0E_0=1\): two routes each contribute 1, total \(\bar E_0=2\). Two equal-valued independent tables would have two separate gradients 1, not a single bank 2. Initial code has no output projection; this example teaches the later tying obligation.

### 9. Detach changes derivatives without changing numbers

Split example 2 after time 2. Carry \(h_2=5/2\) into time 3 gives \(h_3=5/4\). Full reverse through the boundary sends \(\bar h_2=1/2\) into earlier times, recovering \(\bar x_1=1/4,\bar x_2=1/2\). Detach treats \(5/2\) as a constant for the later chunk; earlier input seeds from this loss are zero. The later chunk still contributes \(\bar W_h=5/2\) at time 3. It does not regain the earlier \(1/2\) contribution. Forward equality is therefore not a gradient check.

### 10. An LSTM cell has two reverse state banks

Fix \(f=i=o=1/2,g=1/2,c^-=1\); \(c=1/2+1/4=3/4\), \(h=(1/2)v\), \(v=\tanh(3/4)\). With hidden seed 1 and no future cell seed, \(\bar o=v\), \(\bar c=(1/2)(1-v^2)\), direct \(\bar c^-=(1/4)(1-v^2)\). \(\bar f=\bar c\), \(\bar i=\bar c/2\), \(\bar g=\bar c/2\). Gate-logit seeds: \(\bar q_f=\bar c/4\), \(\bar q_i=\bar c/8\), \(\bar q_o=v/4\), \(\bar q_g=3\bar c/8\). If these gates depend on \(h^-\), their recurrent matrix routes add to \(\bar h^-\); holding gate numbers fixed does not determine those matrix contributions.

### 11. Gate names and placement change the function

Use finite values \(h^-=1/2,n=-1/2,z=1/4\) in the write-gate convention. Then \(h=(3/4)(1/2)+(1/4)(-1/2)=1/4\). The original retain-gate convention with the **same** numeric \(1/4\) gives \((1/4)(1/2)+(3/4)(-1/2)=-1/4\). To recover \(1/4\), its retain gate must be \(3/4\). These are realizable finite-logit values: \(n=\tanh(-\log(3)/2)=-1/2\), write gate \(\sigma(-\log3)=1/4\), equivalent retain gate \(\sigma(\log3)=3/4\). For a complete scalar cell realization, set the candidate and update input/recurrent matrices to zero, use those finite candidate/update biases, and set reset input/recurrent matrices and reset bias to zero (reset \(1/2\)). The declared initial state is \(1/2\); no preceding trajectory is assumed.

For a separate two-coordinate reset-placement witness, use row \(h^-=(1/2,1/2)\), \(r=(1/2,3/4)\), and the same \(U_n=\begin{pmatrix}1&2\\3&4\end{pmatrix}\). Reset-before gives \((1/4,3/8)U_n=(11/8,2)\). Reset-after gives \(r\odot((1/2,1/2)U_n)=r\odot(2,3)=(1,9/4)\). Set candidate input contribution/bias to zero and reset input/recurrent matrices to zero with biases \((0,\log3)\); both reset coordinates are strictly interior sigmoid values. Write gates can both use finite bias \(-\log3\) and zero gate matrices. Tanh of the distinct finite candidate preactivations is distinct, and with the same old state and write gates the hidden outputs differ. A scalar or diagonal-only check could hide this noncommutation. These are hand witnesses, not implemented gated-cell results.

### 12. Chunk boundaries need a declared state policy

For example 2, chunk 1 yields \(h_2=5/2\). Chunk 2 input is 0. Carry yields \(5/4\); reset to zero yields 0. The weights did not change. A full reverse across two owned caches uses chunk 2’s \(\bar h_0=1/2\) as chunk 1’s final seed and sums their parameter banks. Detach omits that seed; reset differentiates the reset initial value, not the earlier state. Reusing a cache from another forward or mutating its saved parameters destroys the stated derivative. Our source API owns copies and rejects a foreign cache type; it does not implement a stream manager.

### Step by step: how to work through the twelve examples, with a machine check

**A correction to the text above.** Example 10 calls all four q seeds "Gate-logit seeds". More precisely, `q_f`, `q_i`, `q_o` are sigmoid logits, while `q_g` is the candidate's tanh pre-activation. All four reverse formulas remain the same; use "pre-activation seeds" for the group. Example 11's "finite-logit values" likewise means finite pre-activations for its sigmoid gates and tanh candidate.

The twelve examples are compact. This part gives a way to use each one and a snippet that recomputes the arithmetic of examples 2 to 5 exactly, so that a hand result can be compared digit for digit. Examples 1, 6, 7, 9, 10 and 11 were recomputed in the step-by-step parts above (snippets NN14-01, NN14-10, NN14-11, NN14-12 and NN14-14).

**How to think about it.** For each example, in this order:

1. Cover the numbers. Read only the setting (inputs, weights, initial state, objective).
2. Write the forward pass, one state per line.
3. Write the direct seeds: at which times does the objective touch a state, and with what factor?
4. Fill the adjoint table from the last time to the first: total seed, through the activation, contributions, sent back.
5. Add the contributions for each parameter.
6. Only then compare with the example, and say in one sentence what the example was built to show.

**Say it aloud.** A sentence for each of the four recomputed below. Example 2: "a loss at the last step reaches every earlier input, shrinking by one factor of W h per step". Example 3: "a state's seed is the direct seed plus the future seed, added before anything else". Example 4: "a tanh passes a seed at full size at zero and shrinks it elsewhere". Example 5: "both eigenvalues are one half and the state still grows at first".

**By hand, every step.** Example 3 in full: example 2's cell with objective `h_2 + 2 h_3`, so direct seeds `(0, 1, 2)`.

1. Forward as before: `h = (1, 5/2, 5/4)`.
2. Time 3: `g_3 = 2 + 0 = 2`; `z̄_3 = 2`. `x̄_3 = 2`. To `W̄_x`: `x_3·2 = 0`. To `W̄_h`: `h_2·2 = 5`. To `b̄`: 2. Sent: `2·(1/2) = 1`.
3. Time 2: `g_2 = 1 + 1 = 2`; `z̄_2 = 2`. `x̄_2 = 2`. To `W̄_x`: `2·2 = 4`. To `W̄_h`: `h_1·2 = 2`. To `b̄`: 2. Sent: 1.
4. Time 1: `g_1 = 0 + 1 = 1`; `z̄_1 = 1`. `x̄_1 = 1`. To `W̄_x`: `1·1 = 1`. To `W̄_h`: `h_0·1 = 0`. To `b̄`: 1. Sent: `1/2`.
5. Totals: `x̄ = (1, 2, 2)`, `W̄_x = 0 + 4 + 1 = 5`, `W̄_h = 5 + 2 + 0 = 7`, `b̄ = 2 + 2 + 1 = 5`, `h̄_0 = 1/2`.
6. Example 4: along the zero trajectory, each tanh slope is `1 − 0² = 1`. The recurrent weight is `W_h = 1/2`, so each local factor is `1·(1/2) = 1/2`. Over three steps, `∂h_3/∂h_0 = (1/2)·(1/2)·(1/2) = 1/8`. With `tanh q = 3/5`: slope `1 − 9/25 = 16/25`; times `W_h = 1/2`: `8/25`.
7. Example 5: `h_0 = (0, 1)`, `W_h = [[1/2, 0], [1, 1/2]]`. `h_1 = h_0 W_h`: entry 0: `0·(1/2) + 1·1 = 1`; entry 1: `0·0 + 1·(1/2) = 1/2`. Squared length: `1 + 1/4 = 5/4`, up from 1.

**In Python, line by line.**

<!-- run:NN14-15 -->
```python
from fractions import Fraction as Fr


def bptt_linear(x, W_x, W_h, b, h0, direct):
    """Exact forward and reverse for the scalar cell h_t = x_t W_x + h_{t-1} W_h + b (identity activation)."""
    h = [h0]
    for v in x:
        h.append(v * W_x + h[-1] * W_h + b)
    future = Fr(0)
    dWx = dWh = db = Fr(0)
    dx = [Fr(0)] * len(x)
    for t in range(len(x), 0, -1):
        g = direct[t - 1] + future
        dx[t - 1] = g * W_x
        dWx += x[t - 1] * g
        dWh += h[t - 1] * g
        db += g
        future = g * W_h
    return h[1:], dx, dWx, dWh, db, future


show = lambda values: [str(v) for v in values]
x = [Fr(1), Fr(2), Fr(0)]
for name, direct in [("example 2, L = h_3", [Fr(0), Fr(0), Fr(1)]), ("example 3, L = h_2 + 2 h_3", [Fr(0), Fr(1), Fr(2)])]:
    states, dx, dWx, dWh, db, dh0 = bptt_linear(x, Fr(1), Fr(1, 2), Fr(0), Fr(0), direct)
    print(f"{name}: states {show(states)} dx {show(dx)} dW_x {dWx} dW_h {dWh} db {db} dh_0 {dh0}")

# example 4: at the zero state the derivative of h_T with respect to h_0 is a^T; one saturated factor
print("example 4:", Fr(1, 2) ** 3, Fr(2) ** 3, " factor with tanh q = 3/5:", (1 - Fr(3, 5) ** 2), " times 1/2:", (1 - Fr(3, 5) ** 2) / 2)

# example 5: W_h = [[1/2, 0], [1, 1/2]], row vector h_0 = (0, 1)
W = [[Fr(1, 2), Fr(0)], [Fr(1), Fr(1, 2)]]
h = [Fr(0), Fr(1)]
for t in range(1, 4):
    h = [h[0] * W[0][0] + h[1] * W[1][0], h[0] * W[0][1] + h[1] * W[1][1]]
    print(f"example 5: h_{t} = {show(h)}  squared norm {h[0] ** 2 + h[1] ** 2}")
```
<!-- out:NN14-15 -->
```text
example 2, L = h_3: states ['1', '5/2', '5/4'] dx ['1/4', '1/2', '1'] dW_x 5/4 dW_h 3 db 7/4 dh_0 1/8
example 3, L = h_2 + 2 h_3: states ['1', '5/2', '5/4'] dx ['1', '2', '2'] dW_x 5 dW_h 7 db 5 dh_0 1/2
example 4: 1/8 8  factor with tanh q = 3/5: 16/25  times 1/2: 8/25
example 5: h_1 = ['1', '1/2']  squared norm 5/4
example 5: h_2 = ['1', '1/4']  squared norm 17/16
example 5: h_3 = ['3/4', '1/8']  squared norm 37/64
```

- The first two lines run one BPTT function with exact fractions for the direct seeds `(0, 0, 1)` and `(0, 1, 2)`.
- The `example 4` line prints `1/8` and `8` (the derivative `a^T` at the zero state for `a = 1/2` and for `a = 2`, with `T = 3`), then the slope `16/25` and the factor `8/25`.
- The `example 5` lines print three states of the linear cell and their squared lengths: `5/4`, `17/16`, `37/64`. The length rises above 1 for two steps and then falls, although both eigenvalues are `1/2`.

**Common mistake.** Reading the solution first and agreeing with it. Agreement with a written solution does not show that the steps could be produced. The order above (cover, compute, compare) makes the difference visible.

**Why a researcher cares.** Each example is a test case in the working sense: a setting small enough to compute exactly, chosen so that one specific wrong implementation gives a different number (overwrite in place of add; direct seed only; eigenvalue in place of singular value). Building such cases is how a new layer's backward pass is checked before it is trusted.

## Mechanisms before desktop controls

The four mechanisms below use fixed educational graphs to expose the preceding equations. Their staged controls and captured states have accepted finite evidence, separately from the Python APIs and task study. The complete explanations stay before the mechanisms and all exercises/solutions remain after them. A browser calculation is a synthetic exploration, not a trained-model observation.

1. **Lookup and scatter.** Presets IDs `[2,1,2]` and `[0,0,1]`; select one of two signed seed tables, select accumulating or deliberately wrong overwriting rule, and step through occurrences. Display the gathered row, current summed table and which edges share an identity. Reset clears contributions and restores example 1. Predict row 2 before revealing it. Every option changes an actual edge or rule; no random data.
2. **Temporal paths.** Linear three-step example 2/3, zero-tanh local graph, and the nonsquare/nonnormal symbolic comparison. Select horizon 1/2/3, direct seed preset, recurrence weight 1/2 or 1, boundary none or detach after time 2, then step forward/backward. Display local and future seeds separately and every shared bank contribution. Horizon controls clamp the boundary to an existing step. Show detach has the same numbers and a different derivative graph; do not imply arbitrary tanh growth from the linear preset.
3. **Masks and objectives.** Length presets `(3,1)` and `(1,1)`; padding presets finite `99/-77` and `0/0`; state rule freeze or illustrative update; loss rule valid-only or illustrative all-times; reduction token or sequence mean. Display states, active edges, denominator and per-token weights. Freeze/valid-only prediction should be invariant under admitted padding changes. Empty lengths explicitly refuse the selected mean; no misleading green zero.
4. **Gated memory.** Fixed LSTM example 10 and the finite GRU witnesses in example 11; select cell, named gate or reverse edge, update convention retain/write, reset-before/after and the declared recurrent matrix. The scalar GRU preset uses old state \(1/2\), candidate \(-1/2\), write gate \(1/4\): output \(1/4\), while a same-number retain comparison gives \(-1/4\). The reset-placement preset uses old row \((1/2,1/2)\), reset \((1/2,3/4)\), and displays candidate preactivations \((11/8,2)\) versus \((1,9/4)\) before tanh. Show the full equation beside gate values, and distinguish the direct cell route from all gate-dependent routes. Complement gate value and logits together when switching equivalent conventions; optionally choose a deliberately same-number comparison labeled a different function. No gate slider claims task learning.

The mechanisms retain labeled controls, keyboard selection, reset, owned mounts, readable formulas and actual source links. Staged desktop evidence consists of fifteen accepted checks and one image from a failed first invocation, followed by the corrected remaining twenty-four checks and three images. That gives thirty-nine checks and four original images across two invocations; it is not a clean first full run or a proof of all control combinations. Canonical loading, placement and navigation require their own verification.

<!-- steps: none needed -->

No step-by-step part is added here: this section is a guide to the chapter's interactive pages and records what they do and do not show, and the mechanisms it lists are worked by hand and in Python in the step-by-step parts of the sections above.

<!-- NN14 mechanism 1: lookup and scatter -->
<!-- NN14 mechanism 2: temporal paths -->
<!-- NN14 mechanism 3: masks and objectives -->
<!-- NN14 mechanism 4: LSTM and GRU conventions -->

## Exercises

Work through all twenty-four questions below before revealing their answers. A question-only [exercise sheet](sequence_mechanisms/EXERCISES.md) lets you reconstruct the equations without the adjacent solution. The mechanisms come first so you can predict a displayed result before checking it.

## Twenty-four exercises and complete solutions

### 1. Separate the axes

For \(B=2,T=3,V=5,D=2,H=4\), give every core shape and explain why time is not another batch member.

**Solution.** IDs `(2,3)`, table `(5,2)`, gathered input `(2,3,2)`, initial/current state `(2,4)`, input matrix `(2,4)`, recurrent matrix `(4,4)`, bias `(4)`. Output states `(2,3,4)`, cache including initial `(2,4,4)`. Each batch row has its own chain; adjacent times in a row share state. Treating six times as independent rows removes temporal edges, even if reshaping lookup alone is legal.

### 2. IDs do not measure token distance

If ID 1 changes to ID 2, can a derivative with respect to ID 1 predict the output change?

**Solution.** The lookup is defined on integer choices, not a differentiable interval. The change selects `E[2]-E[1]`, which can be arbitrary. Differentiation in the table with fixed IDs is valid and equals selection; a continuous interpolation between rows would introduce a new input/model. Consecutive numeric IDs imply no semantic closeness.

### 3. Scatter signed seeds

IDs `(1,1,0)`, scalar seeds `(2,-3,4)`: compute the table gradient.

**Solution.** Row 1 receives `2 + (-3) = -1`; row 0 receives 4. Unused rows get zero. Reverse adds even when signed contributions cancel. Overwrite would give row 1 `-3`; deduplicating token appearances would drop an objective edge. The forward table values do not enter this linear lookup derivative.

### 4. Derive the lookup adjoint identity

Explain \(\langle SE,G\rangle=\langle E,S^\mathsf TG\rangle\).

**Solution.** Expand the left as \(\sum_{btd}E_{I_{bt},d}G_{btd}\). Group terms by vocabulary row \(v\): \(\sum_{vd}E_{vd}\sum_{bt:I_{bt}=v}G_{btd}\). The inner sum is precisely the right’s scatter bank. The equality holds for any real table and seed with the declared finite shapes; it requires no token gradient or probability model.

### 5. Two steps with a nonzero initial state

Linear cell \(x=(1,-1),W_x=2,W_h=1/2,b=0,h_0=2\), objective final state. Compute states and reverse.

**Solution.** \(h_1=2+1=3\), \(h_2=-2+3/2=-1/2\). Incoming seeds `(1/2,1)`. \(\bar x=(1,2)\); \(\bar W_x=1/2-1=-1/2\); \(\bar W_h=2/2+3=4\); \(\bar b=3/2\); \(\bar h_0=1/4\). A zero-only initial-state test would not expose the first recurrent-bank term 1.

### 6. Add a direct early loss

In exercise 5 let \(L=3h_1+h_2\).

**Solution.** Time 2 seed is 1; time 1 receives `3 + 1/2 = 7/2`. Hence \(\bar x=(7,2)\), \(\bar W_x=7/2-1=5/2\), \(\bar W_h=2(7/2)+3=10\), \(\bar b=9/2\), \(\bar h_0=7/4\). The early direct edge and future edge both reach the same state and add before the local derivative.

### 7. Shared parameters are not independent copies

If each unrolled step had a separate \(W_{h,t}\), how recover the tied-bank derivative?

**Solution.** Compute each local \(\bar W_{h,t}=h_{t-1}^\mathsf T\bar z_t\), then sum over t because a single perturbation \(\delta W_h\) perturbs every occurrence. In example 2 the independent contributions are 0,1/2,5/2, whose sum is 3. Returning only the last is a derivative of a different parameterization.

### 8. Initial-state seeds have a real shape

Why is \(\bar h_0\) `(B,H)` rather than `(H,H)`? What if \(h_0\) is one learned row broadcast to all members?

**Solution.** Each member’s initial state is a vector, so its derivative is a vector, not a recurrent matrix. For an independent initial-state array keep every batch row. For a single learned row used in B places, sum those row seeds to `(H)` by the broadcast adjoint. Our initial API accepts independent `(B,H)` values and returns them; a learned shared row would be a separate reuse edge.

### 9. Explain a norm bound’s limitation

If every factor has norm at most 1/2 over ten edges, what follows?

**Solution.** The route norm is at most \(2^{-10}\) times its initial norm. This upper bound concerns that fixed chain, not all direct losses or parameter derivatives. If an individual factor bound is loose, actual shrinkage may be much stronger. A norm of 2 at each edge only gives an upper bound \(2^{10}\); it does not force growth in every direction.

### 10. Saturation at a nonzero state

With \(h_t=3/5\), total seed 5 and scalar input weight 2, find \(\bar z_t,\bar x_t\).

**Solution.** Local factor `1 − 9/25 = 16/25`. Thus \(\bar z_t=16/5\), \(\bar x_t=32/5\). Replacing the local factor by 1 returns 10, a zero-state rule incorrectly applied at a nonzero state. The hidden seed may already include future contributions; do not add them again after this computation.

### 11. Nonnormal two-step power

Compute example 5’s \(W_h^2\) and \(h_2\).

**Solution.** Multiplication gives \(\begin{pmatrix}1/4&0\\1&1/4\end{pmatrix}\); row `(0,1)` yields `(1,1/4)`. Squared norm is `17/16`, still above the initial 1. The off-diagonal formula `t(1/2)^(t−1)` gives 1 at t=2. Diagonal eigenvalues alone missed both early norms; eventual decay does not contradict them.

### 12. Full versus truncated reverse

For example 2, detach after time 1 instead of 2; derive what remains for a final-only objective.

**Solution.** Later chunk includes times 2,3 with initial constant 1. Time 3 seed 1; time 2 seed 1/2, so \(\bar x_2=1/2,\bar x_3=1\), earlier \(\bar x_1=0\). \(\bar W_x=1\), \(\bar W_h=1/2+5/2=3\), \(\bar b=3/2\) in this particular zero-initial fixture. The recurrent total happens to match full 3 because its omitted time-1 term was zero; other banks differ. One coincidentally equal gradient does not verify the full graph.

### 13. An inactive output can still seed earlier state

Length 1, three stored outputs all equal \(h_1\); direct seeds `(1,2,3)`. What reaches the real cell?

**Solution.** At time 3 seed 3 follows the inactive identity. At time 2 direct 2 adds to it, passing 5. At time 1 direct 1 adds to 5, so real cell receives 6. Inactive input gradients remain zero. If the intended objective is valid-only, it should supply `(1,0,0)` instead. State freeze alone does not mask losses.

### 14. Zero-length member

All steps inactive; initial state \(h_0\); output seeds \(s_1,s_2\) and final seed \(f\).

**Solution.** Outputs and final state all equal \(h_0\). No cell is evaluated for that member, and its input/parameter contributions are zero. Initial derivative is \(s_1+s_2+f\). A valid-token mean for a batch with no valid tokens refuses division by zero. The recurrence itself can still be a defined identity function on initial state.

### 15. Weights for token versus sequence mean

Lengths `(2,1)` and losses `(2,4)` / `(12)`; give means and seed weights.

**Solution.** Token mean `(2+4+12)/3=6`, each valid token weight1/3. Sequence mean `((2+4)/2+12)/2=15/2`, first-row token weights1/4, second-row1/2. Derivatives of individual losses use these coefficients once. If reverse already receives weighted seeds, dividing banks by3 or2 again is incorrect.

### 16. Why multiplication by a mask is insufficient

An inactive candidate preactivation overflows. Does `0*candidate + old` ensure finite output?

**Solution.** Floating-point `0*NaN` is NaN; even infinity multiplication can signal invalid. Our code validates all inputs finite and branches before inactive cell arithmetic, so it does not create that candidate. For active rows it checks intermediate sums/products and refuses nonfinite arithmetic rather than allowing tanh to hide an infinite preactivation. This is a finite-input/resource/overflow contract, not admission of NaN padding.

### 17. LSTM cell seed with a direct cell objective

Example 10 with additional direct cell seed 2: derive \(\bar c\) and \(\bar c^-\).

**Solution.** Add it to the hidden-through-tanh route: \(\bar c=2+(1/2)(1-v^2)\), direct \(\bar c^-=1+(1/4)(1-v^2)\). Gate seeds use this new total, while output seed remains \(\bar o=v\). Forgetting the direct cell seed omits an objective edge; sending it through output gate first is also wrong because it attaches directly to c.

### 18. Gate complement with logits

Original Cho retain logit \(q=\log3\). Find write gate and the changed parameters.

**Solution.** \(z_{Cho}=3/4\); write gate \(z=1/4=\sigma(-\log3)\). If \(q=xW+hU+b\), use `−W,−U,−b` for the write-gate logit. This preserves the entire forward function, not merely one gate value. Renaming z without sign changes gives a different function and reverse; its raw parameter coordinates are reparameterized too.

### 19. Reset placement reverse

For \(q=(r\odot h)U\) versus \(q=r\odot(hU)\), where does \(\bar r\) attach?

**Solution.** Reset-before: \(\bar u=\bar qU^\mathsf T\), then \(\bar r=\bar u\odot h\). Reset-after: \(v=hU\), \(\bar r=\bar q\odot v\), \(\bar v=\bar q\odot r\), then \(\bar h=\bar vU^\mathsf T\). These are different derivatives, matching example 11’s distinct forwards. The candidate matrix gradient is `u^T barq` versus `h^T barv`; substituting either rule into the other cell is invalid.

### 20. A gate does not guarantee memory

If an LSTM direct retain factor is 1/2 for ten steps, what is the direct cell route? Can the full derivative be inferred?

**Solution.** Direct route multiplies to1/1024. Hidden/gate-dependent routes may add, cancel or amplify, so full derivative requires the full state Jacobian. A finite sigmoid forget gate close to1 can slow decay, but finite precision, task/objective and training still matter. Mechanism alone establishes no learned long-delay success.

### 21. Tying table identities

An input table and output table have equal values. When add their derivatives?

**Solution.** Add only if the mathematical model declares one parameter object used by both edges. Equal numbers in separate objects define separate perturbations. Example8 with shared row yields2; untied rows each yield1. A numerical equality check cannot decide identity. Later tying API must make identity explicit; initial lookup-only core does not silently infer it.

### 22. Reconstruct two-chunk full reverse

Describe the exact sequence of calls and sums for fixed-version example12.

**Solution.** Forward chunk1 from h0; forward chunk2 from chunk1 final. Reverse chunk2 with its direct seeds; take its returned dh0 as chunk1 final seed and reverse chunk1, adding any chunk1 direct seeds. Sum dWx/dWh/db from both caches; concatenate dx and keep chunk1 dh0. Each cache owns its old arrays. Updating weights before the second forward breaks comparison to one uninterrupted fixed-weight forward; detach discards the passed seed intentionally.

### 23. Choose a falsifying check

A wrong reverse drops future seeds and overwrites repeated embedding rows. Why do zero-output or one-step tests fail to distinguish it?

**Solution.** One step has no future recurrence, and unique IDs have no repeated scatter. A zero objective gives zero seeds to both rules. Use nonzero h0, at least three steps, nonzero recurrent weights, repeated IDs, and signed direct seeds at multiple times. Compare every bank and dh0 to an independent forward Jacobian and exact linear controls; targeted wrong rules must disagree in a named coordinate. Fixed checks establish these fixtures only, not training performance.

### 24. Plan a memory study without leakage

What remains before claiming a network learned a delayed-copy task?

**Solution.** Specify train/validation/test sequence generation and disjoint evaluation settings; delay/length ranges; exact token vocabulary, targets and masks; majority/last-token/no-memory baselines; architecture/initialization/optimizer/budget; loss weights and early-stopping selection; held-out metrics with failures and seeds. Check full temporal derivatives, padding invariance and stream resets separately. Compare seen versus longer delays without presenting extrapolation as in-distribution performance. The separate fixed study and its retained data now exist; its constant outputs demonstrate no successful delayed copying. Read the report and interpretation after deriving this design. Stage 9’s broader task/memory obligation stays open.

### Step by step: a zero output can have a nonzero derivative

**A correction to the text above.** Exercise 23 asks why "zero-output" tests fail, and its answer says "A zero objective gives zero seeds". A constant objective has zero seeds. An objective that happens to equal zero can have nonzero seeds, even when every output is zero. One time step hides a missing *future* seed, but repeated IDs across batch rows could still expose an overwrite bug.

**Say it aloud.** "The output value is zero; its derivative need not be zero." **How to think about it.** A test must distinguish the derivative rules being compared. Inspect the objective's slopes, not only its current value.

**By hand, every step.** Set `x = (0,0,0)`, `h_0 = 0`, `W_x = 1`, `W_h = 1/2`, `b = 0`, `L = h_3` in the tanh cell.

1. Every preactivation and state is zero. Thus `L = 0`, but `∂L/∂h_3 = 1` and each tanh slope is `1 − 0² = 1`.
2. At time 3 the seed 1 gives `x̄_3 = 1`; send `1·(1/2) = 1/2` to time 2.
3. At time 2 that future seed gives `x̄_2 = 1/2`; send `(1/2)·(1/2) = 1/4` to time 1.
4. At time 1 it gives `x̄_1 = 1/4`. Dropping future seeds instead gives `(0,0,1)`.
5. If all inputs look up one shared zero-valued embedding entry e, scatter-add gives `dL/de = 1/4 + 1/2 + 1 = 7/4`. An overwrite also loses contributions.
6. Check independently by perturbing each input and then the shared embedding in the forward equations only. The snippet does both.

**In Python, line by line.** Predict the input derivatives, then compare the full and deliberately broken reverse with the central differences.

<!-- run:NN14-22 -->
```python
import math

x = [0.0, 0.0, 0.0]


def states(values):
    h = [0.0]
    for v in values:
        h.append(math.tanh(v + 0.5*h[-1]))
    return h


def reverse(drop_future):
    h = states(x)
    dx, future = [0.0]*3, 0.0
    for t in (2, 1, 0):
        direct = 1.0 if t == 2 else 0.0
        total = direct + (0.0 if drop_future else future)
        dx[t] = total*(1-h[t+1]**2)
        future = 0.5*dx[t]
    return dx


eps = 1e-6
fd = []
for t in range(3):
    plus, minus = x.copy(), x.copy()
    plus[t] += eps
    minus[t] -= eps
    fd.append((states(plus)[-1]-states(minus)[-1])/(2*eps))
print('states including h_0:', states(x))
print('full reverse:', reverse(False))
print('drop future:', reverse(True))
print('forward finite differences:', [round(v, 8) for v in fd])
print('shared embedding gradient:', sum(reverse(False)))
print('shared embedding finite difference:', round((states([eps]*3)[-1]-states([-eps]*3)[-1])/(2*eps), 8))
```
<!-- out:NN14-22 -->
```text
states including h_0: [0.0, 0.0, 0.0, 0.0]
full reverse: [0.25, 0.5, 1.0]
drop future: [0.0, 0.0, 1.0]
forward finite differences: [0.25, 0.5, 1.0]
shared embedding gradient: 1.75
shared embedding finite difference: 1.75
```

- `states` saves the forward values; `reverse` either adds or deliberately drops the future seed. Both differentiate the same zero-valued output.
- `fd` changes one input at a time; the final central difference changes all three together, as a shared lookup entry would. These forward checks expose the bug without using the reverse recurrence to compute their estimates.

## Worked solutions

Each of the twenty-four questions above has its complete derivation immediately below it. The separate [full solution sheet](sequence_mechanisms/SOLUTIONS.md) preserves those same answers. Compare the graph, intermediate seeds and every shared-bank sum, rather than only a final scalar.

## Translation practice

**A: lookup.** Translate the selection equation into loops over batch/time/features, then reverse with `+=` into the chosen row. Answer: `X[b,t,d]=E[I[b,t],d]`, `dE[I[b,t],d]+=dX[b,t,d]`; initialize dE to zero once, never per occurrence. Shapes and ID range are checked before loops.

**B: recurrence.** Write an affine hidden coordinate and its reverse outer products. Answer: `z[j]=bias[j]+sum_d x[d]*Wx[d,j]+sum_k old[k]*Wh[k,j]`; `dz[j]=total[j]*(1-candidate[j]**2)`; input seed sums j; old-state seed sums j; `dWh[k,j]+=old[k]*dz[j]`. Time descends and banks accumulate. Nonsquare D/H prevents accidentally using transposed indices.

**C: masks.** For an inactive row, write forward and reverse without touching its input. Answer: copy old hidden state; reverse `old_seed=total_seed`; leave input and parameter contributions zero. For an active row take the tanh branch. Loss weighting belongs in supplied seeds, not this branch.

**D: gates.** Reconstruct GRU candidate recurrence and its matrix seed. Answer: save `u=r*old`; candidate affine uses u; reverse first returns `du`, then `dr=du*old`, `dold+=du*r`; add update/reset recurrent routes. A reset-after implementation is a separately named variant, not a substitution.

**A correction to the text above.** Translation B says "Nonsquare D/H prevents accidentally using transposed indices." Choosing `D ≠ H` makes `W_x` and `dW_x` nonsquare, so transposing their axes gives the wrong shape. `W_h` and `dW_h` remain `(H,H)`; shape checks cannot detect their transposes. Use a nonsymmetric `W_h` and states/seeds that distinguish multiplication by it from multiplication by its transpose. Check `dW_h` separately with a nonsymmetric outer product and independent finite differences. For example, even with symmetric `W_h = I`, old state `(1,0)` and pre-activation seed `(0,1)` give `oldᵀ dz = [[0,1],[0,0]]`, whose transpose differs. Nonsymmetric weights alone are neither necessary nor sufficient to expose a transposed parameter-gradient result.

## Checkpoint

Follow the [initial code guide](sequence_mechanisms/CORE_GUIDE.md) from equations to the explicit loops (not included in public edition), independent exact/forward-Jacobian references (not included in public edition) and fixed checks (not included in public edition). Continue through the [gated guide](sequence_mechanisms/GATED_GUIDE.md), [composition guide](sequence_mechanisms/COMPOSITION_GUIDE.md) and [task guide](sequence_mechanisms/TASK_GUIDE.md). These are separate APIs with accepted finite evidence; the initial primitive does not silently acquire the later head or trainer. Existing Transformer/notebook code is linked from its own [guide](../../documents/03_transformer/notebooks/README.md), not imported as a hidden recurrence.

Without looking at code, draw lookup → each cell → every direct loss; label all axes; derive the table transpose and total temporal seed; trace h0; add banks; freeze one row; state its loss denominator; reconstruct both LSTM reverse-state banks and GRU reset-before path. The worked answers above supply the reconstruction. Then explain one counterexample for each wrong rule and identify which independent source check could detect it. A successful explanation is a learning checkpoint, not an automatically measured mastery result.

Read the first finite study report (not included in public edition) and then [loss and memory interpretation](sequence_mechanisms/INTERPRETATION.md). All twelve selected models predict `[1,1,1]`; each scores 48/192 tokens and 4/64 triples on seen delays, 24/96 and 2/32 on longer delays. The interpretation proves a hypothetical loss-decrease counterexample and the modular target counts, not the actual cause of those predictions. The [full NN roadmap](README.md), [course map](../../COURSE_MAP.md) and construction status (not included in public edition) retain the wider mathematics/ML/DL destination. Vision baselines, successful sequence memory, general language and unbounded-memory evidence remain open.

**A local route for the checkpoint above.** The three linked files under `prereq/staging/nn14_sequence_development/` are absent from this checkout. The opening paragraph already notes this limit; the staged source comparison cannot be completed here. Use the available [notebook](../../../notebooks/prereq_steps/pqNN14_sequence_networks_and_temporal_gradients.ipynb) and its [Python source](../../../notebooks/prereq_steps/pqNN14_sequence_networks_and_temporal_gradients.py) for the local numerical checks: Step 1 compares scatter contributions; Step 4 compares BPTT with a forward-only finite difference; Steps 8b and 8c compare every LSTM/GRU input, state and parameter derivative with finite differences. In this lesson, NN14-05 also compares BPTT with PyTorch. These checks cover the displayed fixtures; they do not verify the unavailable staged cache/validation APIs or reproduce their historical test counts.

## Thinking like a researcher

### Questions to ask every time

When a model processes a sequence, ask these before reading any result.

1. What is the state, and what is its size? Does the size depend on the sequence length? (A recurrent network: fixed size. Self-attention: it keeps every position.)
2. Which parameters are shared across time, and is each shared gradient a sum over the uses?
3. How many steps lie between the two positions whose relation must be learned? What is multiplied along that route?
4. What is the largest singular value of what is multiplied, and what do the activation slopes do to it?
5. Which positions are padding? Which mask protects the function, which the objective?
6. Is the reported loss a token mean or a sequence mean?
7. Where is the gradient cut (detach, truncation, context limit), and so what can training not learn?
8. For a gated cell: which variant, which gate convention, and what are the gate values in the trained model?
9. Is the gradient norm logged before clipping, and how often does clipping act?

### Where this lives in real systems

- **The paper's motivation.** The Transformer paper's introduction says of recurrent models: "This inherently sequential nature precludes parallelization within training examples, which becomes critical at longer sequence lengths, as memory constraints limit batching across examples." Its section 4 then compares layer types by path length; the investigation below quotes and measures it. The main tutorial tells this story in [chapter 5](../../../tutorial/05_sequences_before_transformers.md#510-the-leap-attention-is-all-you-need).
- **Attention as the short route.** [Chapter 6](../../../tutorial/06_attention_intuition.md#63-worked-example-self-attention-by-hand) computes self-attention by hand: every output mixes the values at positions permitted by its attention mask. In an unmasked dense layer, any input has a route to any output in one layer. In causal attention, a future position has no route to an earlier output: its masked score is negative infinity, its weight is zero, and changing that future input leaves the earlier output unchanged.
- **Clipping.** `code/train_gpu.py` line 204 clips the global gradient norm on every step of the repository's Transformer training.
- **Recurrent code in this repository.** `code/sequence_memory.py` has `rnn_step` and `lstm_update` in the column convention.
- **Sequences that are not text.** [Chapter 26](../../../tutorial/26_beyond_text.md#262-images-as-sequences-the-patch-trick) turns an image into a sequence of patches and audio into a sequence of spectrogram frames. Everything in this chapter about positions, masks and path length applies to those sequences unchanged.
- **The four network families side by side.** [Foundations Part 2](../../../tutorial/00_nn_foundations_2_architectures.md#9-rnn-equations-unrolling-and-backpropagation-through-time) derives the recurrent cell, BPTT and the gated cells again in the main tutorial's notation, next to the convolutional networks of chapter NN13.

### A small investigation with prediction first

**The claim to test.** The paper's Table 1 (in `paper/attention_is_all_you_need.txt`) lists, for each layer type, the "Maximum Path Length": Self-Attention `O(1)`, Recurrent `O(n)`. Section 4 explains why this matters: "The third is the path length between long-range dependencies in the network. Learning long-range dependencies is a key challenge in many sequence transduction tasks. One key factor affecting the ability to learn such dependencies is the length of the paths forward and backward signals have to traverse in the network. The shorter these paths between any combination of positions in the input and output sequences, the easier it is to learn long-range dependencies". And: "a self-attention layer connects all positions with a constant number of sequentially executed operations, whereas a recurrent layer requires O(n) sequential operations."

**What is measured.** The influence of the first input on the last output: the **Frobenius norm** of the table of derivatives `J = ∂(last output)/∂(first input)`, for sequence lengths n from 2 to 64. Two untrained layers of width 16: a tanh recurrent layer whose recurrent matrix has every singular value equal to 0.9, and one self-attention layer with one head (the last position asks; chapter 6 of the main tutorial defines the layer). For each n, seven random draws of inputs and weights; the median is reported.

The Frobenius norm is `‖J‖_F = √(Σ_i Σ_j J_ij²)`: square every entry, add, and take the square root. NumPy computes it for a matrix with `np.linalg.norm(J)` (no `2` argument). Earlier, `np.linalg.norm(J, 2)` measured the largest singular value: the largest stretch factor of a unit vector. These are different measures. For the two-by-two identity matrix, the Frobenius norm is `√(1²+0²+0²+1²) = √2`, but the operator 2-norm is 1. We use the Frobenius norm for both layers here.

**Prediction, written before the run.** In the recurrent layer the first input reaches the last state through `n − 1` recurrent steps, each with a factor of norm at most 0.9, so its influence should fall at least as fast as `0.9^(n−1)`, and faster because tanh slopes are below 1. In the attention layer the first input reaches the last output in one step, as its value times its attention weight; with n positions sharing a total weight of 1, the influence should fall roughly like `1/n`. Criterion fixed in advance: the recurrent influence at `n = 64` is below one millionth of its value at `n = 2`, and the attention influence at `n = 64` is at least one hundredth of its value at `n = 2`. If either fails, the prediction was wrong.

**By hand, every step.** Derive the attention derivative before reading its outer product. The last position asks the question and is different from the first (`n ≥ 2`), so changing `x_1` leaves the query q fixed. Code index 0 denotes mathematical position 1. Use row vectors; `v_j` is value row j, `a_j` its attention weight, and `out = Σ_j a_j v_j`.

1. Only the first key changes. Its score change is `δs_0 = δx_1 W_k qᵀ / √d`. Every other score stays fixed. The code stores q as a one-dimensional array, so `W_k @ q` computes the same column factor.
2. Softmax divides every `exp(s_j)` by `Z = Σ_k exp(s_k)`. The numerator derivative in `s_0` is `1_{j=0} exp(s_j)`; the denominator derivative is `exp(s_0)`. The indicator `1_{j=0}` is 1 when j is 0 and 0 otherwise. The quotient rule gives `∂a_j/∂s_0 = [1_{j=0} exp(s_j) Z − exp(s_j) exp(s_0)] / Z²`. Divide the first term by Z and factor `exp(s_j)/Z` from both terms: `∂a_j/∂s_0 = [exp(s_j)/Z][1_{j=0} − exp(s_0)/Z] = a_j(1_{j=0} − a_0)`. Thus the shared denominator changes every normalized weight: `δa_j = a_j(1_{j=0} − a_0)δs_0`.
3. With values fixed, the output change is `Σ_j δa_j v_j = (a_0 v_0 − a_0 Σ_j a_j v_j)δs_0 = a_0(v_0 − out)δs_0`. This is where `values[0] − out` comes from.
4. The first value also changes: `δv_0 = δx_1 W_v`. Add that route: `δout = a_0 δx_1 W_v + a_0(v_0 − out)δs_0`.
5. Substitute the score change and factor the row `δx_1` on the left. The Jacobian is `a_0 W_v + (W_k qᵀ/√d)[a_0(v_0 − out)]`. The last term is a column times a row, the outer product in the code. Say: "value route plus the effect of the first key on all attention weights". No query route appears because the two positions differ.

<!-- run:NN14-16 -->
```python
import numpy as np

d = 16
lengths = [2, 4, 8, 16, 32, 64]
draws = 7


def rnn_influence(x, W_x, W_h):
    """Frobenius norm of d h_n / d x_1 for h_t = tanh(x_t W_x + h_{t-1} W_h): a product of n step Jacobians."""
    h = np.zeros(d)
    J = None
    for t in range(len(x)):
        h = np.tanh(x[t] @ W_x + h @ W_h)
        slope = 1 - h ** 2
        J = W_x * slope if t == 0 else J @ (W_h * slope)       # one more factor per time step
    return np.linalg.norm(J)


def attention_influence(x, W_q, W_k, W_v):
    """Frobenius norm of d out_n / d x_1 for one self-attention layer, last position asking. One step, no product."""
    q = x[-1] @ W_q
    scores = (x @ W_k) @ q / np.sqrt(d)
    a = np.exp(scores - scores.max())
    a = a / a.sum()                                            # attention weights, they sum to 1
    values = x @ W_v
    out = a @ values
    direct = a[0] * W_v                                        # x_1's value, weighted by its attention weight
    through_weight = np.outer(W_k @ q / np.sqrt(d), a[0] * (values[0] - out))   # x_1's key changes every normalized weight
    return np.linalg.norm(direct + through_weight), a[0]


print("   n   RNN influence   attention influence   attention weight on position 1   1/n")
for n in lengths:
    r_vals, a_vals, w_vals = [], [], []
    for k in range(draws):
        rng = np.random.default_rng(1000 * n + k)
        x = rng.normal(size=(n, d))
        Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        W_h = 0.9 * Q                                          # largest singular value 0.9: below the critical size
        W_x = rng.normal(size=(d, d)) / np.sqrt(d)
        W_q, W_k, W_v = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(3))
        r_vals.append(rnn_influence(x, W_x, W_h))
        a, w = attention_influence(x, W_q, W_k, W_v)
        a_vals.append(a)
        w_vals.append(w)
    print(f"{n:4d} {np.median(r_vals):15.3e} {np.median(a_vals):21.3e} {np.median(w_vals):31.3f} {1 / n:5.3f}")
```
<!-- out:NN14-16 -->
```text
   n   RNN influence   attention influence   attention weight on position 1   1/n
   2       1.681e+00             1.646e+00                           0.347 0.500
   4       5.582e-01             4.095e-01                           0.089 0.250
   8       7.253e-02             3.065e-01                           0.053 0.125
  16       4.195e-04             2.699e-01                           0.043 0.062
  32       1.281e-07             7.008e-02                           0.013 0.031
  64       5.399e-16             3.845e-02                           0.007 0.016
```

- `rnn_influence` runs the recurrent layer and multiplies one step Jacobian per position onto `J`: `W_x * slope` for the first step (how `x_1` enters `h_1`), then `J @ (W_h * slope)` for each later step. The norm of the final `J` is the influence.
- `attention_influence` computes one attention output and its derivative with respect to `x_1` in closed form. `direct = a[0] * W_v` is the value route: the first input's value, weighted by its attention weight `a[0]`. `through_weight` is the second route: changing `x_1` changes its key and therefore every normalized attention weight, as the derivation above shows. There is no loop over positions and no product of n factors.
- The loop over `lengths` draws seven settings per n from seeds that depend on n and the draw number, and prints medians.

**Result.** Recurrent: 1.68 at `n = 2`, `5.4·10⁻¹⁶` at `n = 64`: a factor of `3·10⁻¹⁶`, far below one millionth. Attention: 1.65 at `n = 2`, 0.038 at `n = 64`: a factor of 0.023, above one hundredth. Both criteria are met. The attention weight on the first position (fourth column) falls from 0.35 to 0.007, the same order as `1/n` (last column): both median weight and median influence decrease in these draws. The derivative factors as `J = a_0 [W_v + (W_k qᵀ/√d)(v_0 − out)]`. Both `a_0` and the bracketed matrix change with the inputs and projection matrices, which are redrawn at each n. This experiment does not isolate the weight factor's effect; separate medians cannot identify its contribution. There is no growing chain of recurrent Jacobians in this attention derivative.

**Picture.** Left: the two routes from `x_1` to the last output, for five positions: five steps one after another in the recurrent network, one step in self-attention. Right: the measured influence against n on log axes: the dashed recurrent curve falls by fifteen powers of ten, while the attention curve stays near the dotted `1/n` reference.

![Left: a recurrent chain of five states where the first input reaches the last state through five steps, and a self-attention layer where the first input reaches the last output in one step. Right: on log axes, the recurrent influence falls from about one to ten to the minus sixteen as n goes from 2 to 64 while the attention influence stays near a one over n line](../../figures/NN14_path_length.png)

**What this does and does not show.** It shows a property of the two computation graphs at random weights: how much derivative signal can travel from the first position to the last. It does not show that a trained Transformer learns long-range relations better on a task; that is an empirical claim about training, which the paper supports with its own experiments. It also uses a recurrent matrix below the critical size; at larger sizes the recurrent influence can explode, which is the other half of the same instability. An LSTM with forget gates near 1 can preserve its direct cell route, but its position on this input-to-output influence plot must be measured. No LSTM was measured here. For a counterexample, set every input weight matrix of the LSTM to zero and hold its initial states fixed. Even with a forget gate of 0.999, no gate or candidate depends on `x_1`, so input-to-output influence is zero, below both positive curves.

### Say it in one minute

"A recurrent network reads a sequence one item at a time and keeps a fixed-size state. At each step it mixes the new input and the old state through two matrices and squashes the result. The same matrices are used at every step, so if I unroll the network over time I get a deep network with tied weights. To differentiate it I go backward through time: at each step I add the seed from the loss at that step to the seed coming from the future, pass the sum through the tanh slope, add one contribution to each shared weight's gradient, and send the rest one step further back. A signal from n steps ago has been multiplied by n step Jacobians, each bounded by the recurrent matrix's largest singular value times a slope of at most one. Below one it vanishes exponentially, above one it can explode. Clipping bounds the gradient supplied to the optimizer. For plain gradient descent it shortens an oversized update without changing its direction; its length is the learning rate times the clipped norm. An LSTM adds a separate cell state with a gated additive update. A GRU keeps one hidden state with a gated additive update. Gate products describe their direct retain routes; the full derivatives also include gate and candidate routes. A dense self-attention layer gives each pair of positions permitted by its mask a route of constant length. Causal and padding masks remove forbidden routes. The Maximum Path Length column of Table 1 gives O(n) for recurrent layers and O(1) for self-attention."

## More practice, fully worked

### Problem 1 (by hand): BPTT on three steps with a negative recurrent weight

Linear cell `h_t = x_t W_x + h_{t−1} W_h`, with `x = (1, −1, 2)`, `W_x = 2`, `W_h = −1`, `h_0 = 1`, objective `L = h_3`. Find `W̄_x`, `W̄_h`, `h̄_0`.

1. Forward. `h_1 = 1·2 + 1·(−1) = 1`. `h_2 = (−1)·2 + 1·(−1) = −3`. `h_3 = 2·2 + (−3)·(−1) = 7`.
2. Time 3: `g = 1`, `z̄ = 1`. To `W̄_x`: `x_3·1 = 2`. To `W̄_h`: `h_2·1 = −3`. Sent: `1·(−1) = −1`.
3. Time 2: `g = −1`, `z̄ = −1`. To `W̄_x`: `(−1)·(−1) = 1`. To `W̄_h`: `h_1·(−1) = −1`. Sent: `(−1)·(−1) = 1`.
4. Time 1: `g = 1`, `z̄ = 1`. To `W̄_x`: `1·1 = 1`. To `W̄_h`: `h_0·1 = 1`. Sent: `1·(−1) = −1`.
5. Totals: `W̄_x = 2 + 1 + 1 = 4`. `W̄_h = −3 − 1 + 1 = −3`. `h̄_0 = −1`.
6. Check `W̄_h` by algebra, with `w = W_h`: `h_1 = 2 + w`, `h_2 = −2 + w(2 + w) = −2 + 2w + w²`, `h_3 = 4 + w(−2 + 2w + w²) = 4 − 2w + 2w² + w³`. Derivative: `−2 + 4w + 3w²`; at `w = −1`: `−2 − 4 + 3 = −3`. Agrees.
7. Check `h̄_0`: `h_0` reaches `h_3` through three factors of `W_h`: `(−1)³ = −1`. Agrees. The sign alternates with the distance because the weight is negative.

### Problem 2 (find the mistake, then repair it)

A function computes `dW_h` for a four-step scalar tanh network and returns a wrong value. Read it before running it.

<!-- run:NN14-17 -->
```python
import math

x = [0.5, -1.0, 1.0, 0.25]
w_x, w_h = 0.8, -0.6


def forward(w_h):
    h = [0.0]
    for t in range(4):
        h.append(math.tanh(x[t] * w_x + h[-1] * w_h))
    return h


def grad_w_h(overwrite):
    h = forward(w_h)
    dW_h, future = 0.0, 0.0
    for t in (4, 3, 2, 1):
        g = (1.0 if t == 4 else 0.0) + future       # objective: L = h_4
        z_bar = g * (1 - h[t] ** 2)
        if overwrite:
            dW_h = h[t - 1] * z_bar                 # the bug: "=" keeps only the step visited last
        else:
            dW_h += h[t - 1] * z_bar                # the repair: "+=" adds one contribution per step
        future = z_bar * w_h
    return dW_h


e = 1e-6
print("states:", [round(v, 4) for v in forward(w_h)])
print("with '='  :", round(grad_w_h(True), 6) + 0.0)
print("with '+=' :", round(grad_w_h(False), 6))
print("finite difference:", round((forward(w_h + e)[-1] - forward(w_h - e)[-1]) / (2 * e), 6))
```
<!-- out:NN14-17 -->
```text
states: [0.0, 0.3799, -0.7731, 0.8521, -0.3016]
with '='  : 0.0
with '+=' : 0.903803
finite difference: 0.903803
```

The mistake: `dW_h = h[t - 1] * z_bar` replaces the running total at every step. After the loop it holds only the contribution of the step visited last, which is `t = 1`, and that one is `h_0·z̄_1 = 0`. The printed value is 0. The repair is `+=`: the shared weight's gradient is the sum over time steps, 0.903803, equal to the finite difference. How the mistake would be caught without knowing the answer: the finite-difference line uses only forward passes, so it cannot share the bug.

### Problem 3 (explain aloud)

Explain to someone who knows what a matrix product is why the gradient of a recurrent network vanishes over long distances. Then check the explanation against this list; a complete answer has all five points.

1. The state at each step is computed from the previous state through the same matrix and a squashing function.
2. So the effect of a change long ago is the change multiplied by one matrix (and one set of slopes) per step.
3. The outgoing length is at most the incoming length times the matrix's largest singular value times the largest absolute slope: `‖v W_h D_t‖₂ ≤ ‖v‖₂ σ_max(W_h) max_j |D_t[j,j]|`. For tanh the slope is at most 1. The matrix norm bounds a multiplication factor, not an absolute length: in one dimension `v = 3`, `W_h = 2`, slope 1 give length 6, not 2.
4. If each step has the same upper bound below 1, the length after t steps is at most the incoming length times that bound to the power t: exponential decay. For 0.9 and 50 steps the multiplier is approximately 0.005.
5. This route attenuates a later loss's signal about early inputs. The total parameter gradient also depends on the loss seeds and any other routes, including direct losses at early times.

A model answer: "Each step multiplies by the same matrix and then by tanh slopes that are at most one. Fifty steps back means fifty such multiplications. If each can shrink a vector to at most nine tenths of its length, fifty of them give a factor bounded by `0.9^50 ≈ 0.005154`. Thus that route carries at most about half a percent of its incoming seed. Comparing complete parameter gradients also requires the loss seeds and the other paths."

### Problem 4 (coding): clip by global norm

Write `clip_by_global_norm(grads, threshold)` for a list of finite real NumPy arrays whose entries and accumulated squared sum stay finite after conversion to float64. Compute squares in that wider type, not in each input array's dtype. Require a finite, strictly positive float64-representable scalar threshold: one norm over all entries; independent copies with their original dtype returned below the threshold, float64 copies returned when scaling is needed. Test it on a gradient above the threshold, one below, two arrays together, and an all-zero gradient. Predict the output for `(6, 8)` with threshold 5 first: the norm is `√(36 + 64) = 10`, the factor is `5/10 = 1/2`, the result is `(3, 4)`.

<!-- run:NN14-18 -->
```python
import numpy as np


def clip_by_global_norm(grads, threshold):
    """Return (clipped copies, norm before clipping). One norm over every entry of every array."""
    threshold = float(threshold)
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and positive")
    total = 0.0
    for g in grads:
        for v in g.ravel():                  # ravel: the array's entries as one flat list
            v64 = float(v)                  # convert BEFORE multiplying; int32/float16 can overflow
            total += v64 * v64
    norm = total ** 0.5
    if norm < threshold:
        return [g.copy() for g in grads], norm
    return [g.astype(np.float64) * (threshold / norm) for g in grads], norm


cases = {
    "above the threshold": [np.array([6.0, 8.0])],
    "below the threshold": [np.array([0.3, 0.4])],
    "two arrays": [np.array([[2.0, 4.0], [4.0, 0.0]]), np.array([8.0])],
    "all zero": [np.zeros(3)],
    "int32 50000": [np.array([50000], dtype=np.int32)],
    "float16 300": [np.array([300], dtype=np.float16)],
}
for name, grads in cases.items():
    clipped, norm = clip_by_global_norm(grads, threshold=5.0)
    after = sum(float((c.astype(np.float64) ** 2).sum()) for c in clipped) ** 0.5
    print(f"{name:20s} norm before {norm:5.2f}  after {after:5.2f}  clipped {[c.tolist() for c in clipped]}")
for name in ("int32 50000", "float16 300"):
    clipped, norm = clip_by_global_norm(cases[name], threshold=60000.0)
    after = sum(float((c.astype(np.float64) ** 2).sum()) for c in clipped) ** 0.5
    print(f"unclipped {name}: norm before {norm:.2f}  after {after:.2f}  dtype {clipped[0].dtype}")
for bad_threshold in (0.0, -1.0, float("inf"), float("nan")):
    try:
        clip_by_global_norm([np.zeros(3)], bad_threshold)
    except ValueError as error:
        print(f"threshold {bad_threshold}: {type(error).__name__}: {error}")
```
<!-- out:NN14-18 -->
```text
above the threshold  norm before 10.00  after  5.00  clipped [[3.0, 4.0]]
below the threshold  norm before  0.50  after  0.50  clipped [[0.3, 0.4]]
two arrays           norm before 10.00  after  5.00  clipped [[[1.0, 2.0], [2.0, 0.0]], [4.0]]
all zero             norm before  0.00  after  0.00  clipped [[0.0, 0.0, 0.0]]
int32 50000          norm before 50000.00  after  5.00  clipped [[5.0]]
float16 300          norm before 300.00  after  5.00  clipped [[5.0]]
unclipped int32 50000: norm before 50000.00  after 50000.00  dtype int32
unclipped float16 300: norm before 300.00  after 300.00  dtype float16
threshold 0.0: ValueError: threshold must be finite and positive
threshold -1.0: ValueError: threshold must be finite and positive
threshold inf: ValueError: threshold must be finite and positive
threshold nan: ValueError: threshold must be finite and positive

```

- The two loops add the squares of every entry of every array into one total; `norm` is its square root. `float(v)` converts before squaring. The expression `float(v * v)` would cast too late: with `v = np.int32(50000)`, the product overflows to −1794967296; with `v = np.float16(300)`, it overflows to infinity. The true squares are 2500000000 and 90000. Use `float(v) ** 2` or the displayed `v64 * v64`. At threshold 5 each single-entry gradient becomes 5.
- `if norm < threshold:` copies are returned unchanged. A strictly positive threshold lets this branch handle an all-zero gradient before any division. If the threshold check were removed, zero threshold with zero gradient would make `0 < 0` false; `threshold / norm` would then attempt `0.0/0.0` and raise `ZeroDivisionError` in this function. The entry check prevents that call.
- Otherwise every array is converted to float64 and multiplied by the same factor; this also avoids rounding the scaling factor in float16.
- The independent `after` calculation also converts each returned array to float64 **before** squaring. At threshold 60000 the narrow arrays stay unclipped and retain their int32 or float16 dtype. Squaring those copies in their original dtype would reproduce the overflow, even though the clipping function computed the correct norm. The two `unclipped` lines exercise this branch.
- Third case: norm 10 over five entries, every entry halved. The ratio between the two arrays is kept.

### Problem 5 (ML connection): how far does a forget gate reach?

An LSTM's forget gate has the value 0.97 on one coordinate at every step. (a) What fraction of a seed survives 100 steps on the direct cell route? (b) After how many steps is less than 1% left? (c) Compare with a plain tanh cell at `σ_max = 0.9`, and with a gate of 0.999.

<!-- run:NN14-19 -->
```python
print("forget gate 0.97, 100 steps:", f"{0.97 ** 100:.4f}")
print("forget gate 0.999, 100 steps:", f"{0.999 ** 100:.4f}")
print("plain cell bound, sigma_max 0.9, 100 steps:", f"{0.9 ** 100:.3e}")
print("steps until 0.97^t falls below 0.01:", next(t for t in range(1, 10000) if 0.97 ** t < 0.01))
```
<!-- out:NN14-19 -->
```text
forget gate 0.97, 100 steps: 0.0476
forget gate 0.999, 100 steps: 0.9048
plain cell bound, sigma_max 0.9, 100 steps: 2.656e-05
steps until 0.97^t falls below 0.01: 152
```

(a) `0.97^100 ≈ 0.0476` (four decimal places): under 5%. (b) The first integer crossing is 152 steps. Taking logs in `0.97^t < 0.01` and dividing by the negative number `log(0.97)` reverses the inequality: `t > log(0.01)/log(0.97) ≈ 151.1914`. (c) The plain cell's bound is `0.9^100 ≈ 2.7·10⁻⁵` (two significant figures), about 1,800 times smaller than (a). A gate of 0.999 keeps about 90% over 100 steps.

The **time constant** τ names a different threshold: the direct factor has fallen to `1/e`, approximately 0.368, rather than to 1%.

1. For a constant gate `0 < f < 1`, define τ by `f^τ = e⁻¹`.
2. Take natural logs: `τ log(f) = −1`.
3. Divide by `log(f)`, which is negative and nonzero: `τ = −1/log(f) > 0`.
4. Near 1, the tangent approximation for log gives `log(f) ≈ f − 1 = −(1 − f)`. Hence `τ ≈ 1/(1 − f)`.
5. For `f = 0.97`, the exact formula gives `τ ≈ 32.8308` steps; the approximation gives `100/3 ≈ 33.33` steps. Neither is the 1% crossing time of 152 steps. For `f = 0.999`, the approximation is 1,000 steps.

Say: "the time constant is how many steps reduce the direct route by a factor of e". At `f = 1` the direct route does not decay, so there is no finite time constant; at `f = 0` it vanishes in one step. This describes one direct route, not a guarantee of learned input-to-output memory. Self-attention has no repeated forget-gate product inside its context window.

### Problem 6 (by hand, ML connection): count the path

A sequence has `n = 6` positions. (a) In the recurrent network of this chapter, through how many applications of `W_h` does `x_1` reach `h_6`? (b) Through how many self-attention layers does `x_1` reach output 6? (c) What does Table 1 of the paper say for general n?

1. (a) `x_1` enters `h_1` through `W_x`. Then `h_1 → h_2 → h_3 → h_4 → h_5 → h_6`: 5 arrows, each one application of `W_h`. In general `n − 1`.
2. (b) One: output 6 is a weighted mean of the values of all six positions, position 1 among them.
3. (c) "Recurrent: O(n)", "Self-Attention: O(1)" in the column "Maximum Path Length". `n − 1` grows in proportion to n, which is what `O(n)` says; 1 does not grow, which is what `O(1)` says.
4. Check with the measurement: in snippet NN14-16 doubling n from 32 to 64 divides the recurrent influence by about `2·10⁸` and the attention influence by about 2.

## Notebook

The companion notebook is the chapter's workbench: [pqNN14_sequence_networks_and_temporal_gradients.ipynb](../../../notebooks/prereq_steps/pqNN14_sequence_networks_and_temporal_gradients.ipynb). It follows the chapter's order: lookup and scatter-add, one recurrent step, three steps, the adjoint table, the Jacobian product, clipping, masks, the LSTM and GRU reverse passes, and the path-length measurement. Before each code cell it says what the cell does, gives a "Say it aloud" line and a "Predict first" prompt; after the cell, "What to notice". You can change the inputs, the weights, the seeds of the reverse pass, the scale of the recurrent matrix, the clipping threshold and the forget-gate value (every value marked `# <- edit me`) and watch the tables and pictures change. It draws this chapter's figures live from your numbers, and it ends with five "Try it" exercises with worked answer cells. The notebook uses NumPy and Matplotlib only; the chapter's snippets make the PyTorch comparisons.

## Sources

The original layer recorded its source checks on 2026-12-08. The first repair pass on 2026-12-08 re-opened source 4 and opened sources 8–10 below; their quoted phrases support the repaired explanations. The other entries retain the layer's earlier source record. The second review repair opened sources 11–12 on 2026-12-08; no other inherited URL is claimed as rechecked by that pass. The third repair opened sources 13–16 on 2026-12-09; earlier source checks remain historical records.

**Primary sources**

1. A. Vaswani and others, "Attention Is All You Need", the repository's copy `paper/attention_is_all_you_need.txt`: Table 1 (complexity, sequential operations and maximum path length per layer type), section 4 "Why Self-Attention" (the path-length paragraphs quoted in the investigation), section 1 (the sentence on sequential computation), section 3.4 (learned embeddings). Used in the step-by-step part on lookup and in "Thinking like a researcher".
2. R. Pascanu, T. Mikolov and Y. Bengio, "On the difficulty of training Recurrent Neural Networks", arXiv:1211.5063v2 (16 February 2013). https://arxiv.org/abs/1211.5063 . Section 2 (gradient as a sum of temporal contributions; equation 5, the product of Jacobians; the condition worded with the largest eigenvalue; "For tanh we have γ = 1 while for sigmoid we have γ = 1/4"), section 3.2 and Algorithm 1 (norm clipping; the threshold heuristic). Used in stages 4, 5 and 6.
3. S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory", Neural Computation 9(8):1735–1780, 1997 (journal, volume and pages as printed on the first page of the copy). http://www.bioinf.jku.at/publications/older/2604.pdf . The abstract (constant error flow, constant error carrousels, multiplicative gate units) and the description of the memory cell with a self-connection of weight 1.0 and input and output gates. Used in the LSTM step-by-step part. The chapter's original text already links this copy.
4. PyTorch 2.15 documentation, `torch.nn.utils.clip_grad_norm_`. https://docs.pytorch.org/docs/2.15/generated/torch.nn.utils.clip_grad_norm_.html . The two quoted sentences on the norm and on the return value. Used in stage 6.
5. PyTorch 2.15 documentation, `torch.nn.LSTM`. https://docs.pytorch.org/docs/2.15/generated/torch.nn.LSTM.html . The six equations in the order i, f, g, o, c, h. Used in the LSTM step-by-step part.
6. PyTorch 2.15.0, the documentation string of `torch.nn.GRU` as installed (read with `torch.nn.GRU.__doc__`): the four equations, with `h_t = (1 − z_t) ⊙ n_t + z_t ⊙ h_{(t−1)}` and the reset gate applied after the recurrent matrix. Used in the GRU step-by-step part.
7. This repository's code, read at the lines named: `code/sequence_memory.py` (`rnn_step`, `lstm_update`), `code/train_gpu.py` (line 204), `code/01_attention_numpy.py` (`scaled_dot_product_attention`).

8. NumPy 2.5 manual, [`numpy.linalg.norm`](https://numpy.org/doc/2.5/reference/generated/numpy.linalg.norm.html), opened 2026-12-08. Its matrix-norm table pairs `None` with "Frobenius norm" and `2` with "2-norm (largest sing. value)". Used to distinguish the investigation's measurement from stage 5's operator norm.
9. PyTorch 2.15, [`Tensor.backward`](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.backward.html), opened 2026-12-08: "This function accumulates gradients in the leaves". Used for the `.grad` explanation in stage 3; the return of `None` was also checked in the installed library.
10. PyTorch 2.15, [`torch.utils.checkpoint`](https://docs.pytorch.org/docs/2.15/checkpoint.html), opened 2026-12-08: "Activation checkpointing is a technique that trades compute for memory." Used for the distinction between recomputation and detach at chunk boundaries.

11. NumPy 2.5 manual, [Broadcasting](https://numpy.org/doc/2.5/user/basics.broadcasting.html), opened 2026-12-08: "It starts with the trailing (i.e. rightmost) dimension and works its way left." Used for the state mask's singleton feature axis.
12. NumPy 2.5 manual, [Data types](https://numpy.org/doc/2.5/user/basics.types.html), opened 2026-12-08: "The fixed size of NumPy numeric types may cause overflow errors". Used for conversion before squaring in the clipping loop; the int32 and float16 counterexamples were also run locally.

13. PyTorch 2.15, [LSTMCell](https://docs.pytorch.org/docs/2.15/generated/torch.nn.LSTMCell.html), opened 2026-12-09. The variables list gives `weight_ih` "of shape (4*hidden_size, input_size)" and `weight_hh` "of shape (4*hidden_size, hidden_size)". Used for the two stacked weight matrices in NN14-12.
14. NumPy 2.5 manual, [Indexing on ndarrays](https://numpy.org/doc/2.5/user/basics.indexing.html), opened 2026-12-09: "If the index values are out of bounds then an `IndexError` is thrown". Used for the lookup's negative-index bounds; the boundary cases were also run.
15. Python Software Foundation, [Python 3.13, Common sequence operations](https://docs.python.org/3.13/library/stdtypes.html#common-sequence-operations), opened 2026-12-09: "An `IndexError` is raised if i is outside the sequence range." Used for the corresponding list behavior.
16. A. Vaswani and others, [Attention Is All You Need](https://arxiv.org/pdf/1706.03762), Table 1, opened 2026-12-09. The "Maximum Path Length" column gives `O(1)` for Self-Attention and `O(n)` for Recurrent. Used to correct the one-minute script's table reference.

**Secondary sources to expand with**

1. The main tutorial of this repository: [chapter 5](../../../tutorial/05_sequences_before_transformers.md) (recurrent networks, their two problems, LSTMs, and the step to attention), [chapter 6](../../../tutorial/06_attention_intuition.md) (attention by hand), [Foundations Part 2](../../../tutorial/00_nn_foundations_2_architectures.md) (sections 9 and 10) and [chapter 26](../../../tutorial/26_beyond_text.md) (images and audio as sequences).
2. Pascanu, Mikolov and Bengio (primary source 2), sections 2.2 and 2.3: a dynamical-systems and a geometric reading of exploding gradients, with the picture of a "wall" in the loss surface that motivates clipping.

**Unverified**

- F. Gers, J. Schmidhuber and F. Cummins, "Learning to Forget: Continual Prediction with LSTM" (Neural Computation, 2000), to which the chapter's original text attributes the forget gate, was not opened for this layer. The layer states only what was checked: the word "forget" does not occur in the 1997 paper that was read.
- K. Cho and others (2014), cited by the original text for the GRU's retain-gate convention, was not re-opened for this layer; the convention is repeated here on the original text's authority, and PyTorch's own convention was read from the installed documentation string.
- J. Elman, "Finding Structure in Time" (1990), is the usual historical reference for the plain recurrent network. It is not relied on for any statement in this layer.
- The Pascanu, Mikolov and Bengio paper was read in its arXiv version 2. Whether the published ICML 2013 version words the eigenvalue condition differently was not checked.
