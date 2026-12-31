# Attention Is All You Need: a mathematics-first Transformer tutorial

<!-- steps-layer: 2026-12-08 -->

This tutorial has a step-by-step layer added on 2026-12-08. The original text is unchanged. After each numbered section there is a "Step by step" part that slows the section down. Each part does the same six things for each idea: it shows the paper's own words or equation (a short quotation, with the section or equation number), reads it aloud, names every symbol, computes it by hand on tiny numbers with one operation per step, runs the same calculation in Python (plain Python first, then NumPy, then PyTorch where it helps), and draws it. Run every snippet yourself, and write your prediction down before you run it.

**How to use this layer to read a paper.** The paper is "Attention Is All You Need" (Vaswani and seven co-authors, 2017). A plain-text copy is in the repository at `paper/attention_is_all_you_need.txt`; the section and equation numbers below come from that copy (arXiv version 7). Keep the paper open beside this file. For each idea, do these steps in order: (1) find the sentence or equation in the paper; (2) read it aloud twice, once symbol by symbol and once by meaning; (3) write down what kind of object each symbol is and its shape; (4) compute it by hand on numbers small enough to check; (5) run it and compare; (6) say what the paper claims and what it does not claim. That loop is how a researcher rebuilds a paper. This file is the short road through the paper. The repository's eleven-part course [The Transformer, line by line](../../../tutorial/00_transformer_line_by_line_0_map_and_how_to_read.md) is the long road: it explains every line of `code/transformer.py`. Each "Step by step" part below names the part of that course that treats the same idea in full, so you can go deeper on any idea without reading the whole course first.

**A term for the first checkpoint.** A **logit** is an unnormalised real score for a token. Section 5 turns these scores into probabilities with softmax.

**The road map.** The paper's sections and where this file and the long course treat them:

| Paper | Idea | This file | Long course |
| --- | --- | --- | --- |
| 3.4, 3.5 | embeddings times √d_model; sine and cosine positions | section 4 | Part 1, L1.4 to L1.12 |
| 3.2.1, equation (1) | scaled dot-product attention; the footnote on scaling | sections 5 and 6 | Part 2, L2.1 to L2.9 |
| 3.2.3 | the decoder mask (setting illegal connections to −∞) | section 7 | Part 2, L2.12 to L2.14 |
| 3.2.2 | multi-head attention | section 8 | Part 3, 3.8 to 3.12 |
| 3.1 | `LayerNorm(x + Sublayer(x))` | section 9 | Part 4, 4.7 to 4.11 |
| 3.3, equation (2) | the position-wise feed-forward network | section 10 | Part 4, 4.1 to 4.6 |
| 3.1, Figure 1 | the whole encoder and decoder | section 11 | Part 5 |
| 3, 5.4 | next-token probabilities, the loss | section 12 | Part 6, 6.2 to 6.7 |
| (not in the paper) | the backward pass | section 13 | Parts 8 and 9 |
| 5.3, equation (3) | the learning-rate schedule | section 14 | Part 6, 6.8 |
| 4, Table 1 | cost per layer, sequential steps, path length | section 15 | Part 3, 3.13 |

The running example. Most of the hand calculations below use one set of three tokens with two-coordinate queries, keys and values:

```text
Q = [[1, 0],      K = [[1, 1],      V = [[1, 0],
     [0, 1],           [2, 0],           [0, 1],
     [1, 1]]           [0, 2]]           [2, 2]]
```

Row i of Q is the query of token i, row j of K is the key of token j, and row j of V is the value of token j. Section 6 pushes these numbers through equation (1) completely by hand; sections 7 and 8 reuse them, so each new idea changes one thing at a time.

## Prerequisites

A **sequence** is an ordered finite list. A **token** is a discrete symbol represented in this program by an integer ID. A token may stand for a word piece in a translation system; here it is one of four symbols. **Sequence transduction** maps one sequence into another. Reversing [1,2,3,4] into [4,3,2,1] is transduction; predicting one class for the entire source is a different problem. We build a conditional model: output probabilities depend on both the source sequence and the already available output prefix.

Read vectors/shapes in [021](../../lessons/03_linear_algebra/021_vectors_and_shapes.md), dot products in [022](../../lessons/03_linear_algebra/022_dot_products_norms_and_projections.md), linear maps in [023](../../lessons/03_linear_algebra/023_matrices_and_linear_maps.md), and contractions in [030](../../lessons/03_linear_algebra/030_tensors_shapes_and_contractions.md). The calculus sequence through046 supplies derivatives and the chain rule. [052](../../lessons/06_probability/052_conditional_probability_bayes_and_independence.md) supplies conditional probabilities; [054](../../lessons/06_probability/054_expectation_and_conditional_expectation.md) and [055](../../lessons/06_probability/055_variance_covariance_and_correlation.md) supply means and variance. Array storage, reductions, and numerical contracts are in [061](../../lessons/07_scientific_python/061_array_storage_shapes_strides_and_indexing.md), [062](../../lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md), [063](../../lessons/07_scientific_python/063_floating_point_rounding_and_error.md), and [064](../../lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md). [Document01](../01_automatic_differentiation/TUTORIAL.md) teaches reverse accumulation; [document02](../02_adam/TUTORIAL.md) teaches the optimizer we reuse.

## Learning goals

These links locate the mathematics in the course; we will also explain each Transformer operation here. After reading, you should trace every shape from IDs to probabilities, calculate a small attention row by hand, derive each reverse operation, distinguish training from generation, and explain exactly what the experiment tests. A checkpoint is a self-check, not evidence that the whole course is mastered.

The primary [paper](SOURCE.md) removes recurrence from its encoder–decoder architecture. **Recurrence** would update a state from its previous state one position at a time. Here attention compares positions directly. Our recreation implements one encoder layer and one decoder layer in NumPy, including derivatives, and learns a tiny reversal task. It is a mechanism recreation with explicit deviations, not a translation benchmark.

## Mental model

Think of a position as carrying a row of features. An attention operation constructs a query from the row asking for information, keys describing candidate rows, and values carrying the information to mix. Scores determine a distribution over candidates. The result is a weighted mixture of value vectors. Then a feed-forward block transforms each row's features. Residual additions retain a direct computational route alongside the transformation.

This is an analogy to a searchable notebook, not literal retrieval of a fact. A key is a learned vector, not a database key. A query has no prescribed English meaning. A mixture can blur incompatible values, and a high weight need not identify the sole cause of a prediction. Heads can represent different mixtures, but there is no rule assigning one head grammar and another semantics. The computation is the evidence; a story about a head requires separate testing.

The **encoder** turns source IDs into contextual rows called memory. The **decoder** combines its output-prefix rows with that memory and predicts each next token. **Contextual** means a row depends on other relevant positions; it is not an unchanging lookup embedding. **Autoregressive** means the probability for the next output uses preceding outputs. At generation time the preceding outputs were produced by the model. At training time we usually supply reference preceding outputs, called **teacher forcing**.

Checkpoint: for reversal, does the encoder predict a token directly? No. It produces memory rows; the decoder's final linear map supplies token logits. Is an attention value necessarily an input embedding? No. It may be a projection of already transformed rows.

## Speaking the language

A **dimension** can mean the size of an axis or the number of coordinates in a vector. An **axis** is an index direction in an array. A **shape** lists axis sizes. We use rows for position vectors and multiply on the right by weights. Therefore xW, not Wx, is our code convention; changing conventions requires transposing the corresponding matrices.

**Before the symbol table.** **BOS** means beginning-of-sequence: a distinct marker that starts the decoder input. The four data symbols plus this marker give `V = 4 + 1 = 5` vocabulary entries. Section 7 explains the right shift that uses it.

| Symbol | Meaning | Tiny experiment |
| --- | --- | --- |
| B | batch, independent examples computed together |32 during training |
| S | number of source positions |4 |
| T | number of decoder positions |4 in teacher forcing |
| D | model feature width |16 |
| H | head count |2 |
| K | query/key width per head, D/H |8 |
| F | feed-forward hidden width |32 |
| V | vocabulary size, including BOS |5 |

The paper often writes d_model,d_k,d_v,h; here D,K,K,H are those roles. Head width K is not the key matrix K in formulas: use context or write K_matrix aloud. A tensor is simply an indexed multidimensional array here. Real-valued activations are float64 arrays; token IDs are integer arrays. IDs of shape(B,S) become embeddings of shape(B,S,D), not vectors of shape(B,S) whose numerical magnitudes encode meaning.

Read `Q K^T / sqrt(K)` as “Q times the transpose of the key matrix, divided by the square root of the query/key width.” Its semantic reading is “all query–key dot products, scaled by one over the square root of their coordinate count.” The superscript T on a matrix means transpose; the plain T in a shape means target length. `np.swapaxes(k,-1,-2)` transposes only the last two axes, preserving batch and head axes.

Hand shape trace: for B=2,H=2,T=3,S=4,K=8, Q has shape(2,2,3,8), keys(2,2,4,8), and values(2,2,4,8). Scores have shape(2,2,3,4). Softmax normalizes the final axis of length4. Outputs have shape(2,2,3,8); joining heads yields(2,3,16). A softmax over the head axis would normalize different quantities and would not implement this attention.

## 4. Embedding lookup and positions

An **embedding table** E has shape(V,D). Token u selects row E[u]. The row is a trainable parameter vector. Treating ID4 as numerically twice ID2 would impose an unjustified ordering; lookup avoids that assumption. An embedding still acquires meaning only through its training objective.

Initial source features are x_p=sqrt(D) E[source_p]+PE_p. Position p starts at zero. The fixed sine/cosine encoding is

`PE(p,2i)=sin(p / 10000^(2i/D))`

`PE(p,2i+1)=cos(p / 10000^(2i/D))`.

Read the first expression as “the position encoding at position p, channel two i, equals sine of p divided by ten thousand to the power two i over D.” Semantic reading: channels use paired waves at different angular frequencies, providing position-dependent features with the same width as embeddings. p is a dimensionless position index; trig functions use radians. i runs over channel pairs.

For D=4, frequencies are1 and.01. At p=0 the row is [0,1,0,1]. At p=1 it is approximately [.841471,.540302,.00999983,.999950]. At p=2 it is [.909297,-.416147,.0199987,.999800]. Repeated token IDs therefore receive different initial rows at different positions. Addition preserves width but does not label separate embedding and position channels; later projections see their sum.

Why can relative offsets be represented? If angle a=p*w and offset b=r*w, sine(a+b)=sine(a)cosine(b)+cosine(a)sine(b), and cosine(a+b)=cosine(a)cosine(b)-sine(a)sine(b). For each pair, a fixed offset rotates the pair by coefficients depending only on r. This is a representational possibility, not a guarantee the network learns an offset rule or extrapolates.

Without positions, self-attention plus positionwise blocks is equivariant to permutation of source rows: reorder inputs and corresponding output rows reorder. The decoder could see the same bag of source symbols and lack the ordering needed for reversal. Position features break that symmetry. The causal decoder mask itself also introduces an order constraint, so removing source positions is not the same as removing every source of order from the whole model.

Backward: fixed PE has no parameter gradient. For each occurrence of token u, accumulate sqrt(D) times the incoming row derivative into dE[u]. If a token occurs twice, both contributions add. `np.add.at` implements that indexed accumulation; overwriting the row would discard one contribution.

### Step by step: embedding lookup and positions

This part slows down four ideas of section 4: the lookup `E[u]` and its scaling by `√D`, the sine and cosine formula evaluated by hand at two positions, why a fixed offset acts as a rotation, and the backward rule that accumulates repeated tokens. The full treatment, line by line in PyTorch, is Part 1 of the long course: [L1.4 to L1.8](../../../tutorial/00_transformer_line_by_line_1_config_embeddings_positions.md) for the table and the `√d_model` factor, and L1.9 to L1.12 of the same file for the position table and its ablation.

**The paper's words.** Section 3.4: "In the embedding layers, we multiply those weights by √d_model." Section 3.5 gives the two formulas

```text
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

and says: "The wavelengths form a geometric progression from 2π to 10000 · 2π." The tutorial above writes `p` for the paper's `pos` and `D` for the paper's `d_model`.

**Say it aloud.**

- `x_p = sqrt(D) E[source_p] + PE_p`. Symbol by symbol: "x sub p equals the square root of D times E at source sub p, plus P E sub p." By meaning: "the starting row for position p is the token's learned row, scaled up by root D, plus a fixed row that says where in the sequence the token sits."
- `PE(p, 2i) = sin(p / 10000^(2i/D))`. Symbol by symbol: "P E at p comma two i equals sine of p divided by ten thousand to the power two i over D." By meaning: "even channel number 2i holds a sine wave in the position, and the wave gets slower as i grows."
- `PE(p, 2i+1) = cos(p / 10000^(2i/D))`: "the odd channel right after it holds the cosine of the same angle."
- Do not say "P E of p times two i". The comma separates two indices: the position p and the channel number 2i. `PE` is a table with one row per position and one column per channel.
- Do not say "sine of p over ten thousand, all to the power two i over D". The power belongs to 10000 only: first compute `10000^(2i/D)`, then divide p by it, then take the sine.

**How to think about it.**

1. What kind of object is `E`? A table (a matrix) of shape `(V, D)`: one row of D learned numbers per vocabulary entry. `E[u]` is one row, a vector of D numbers.
2. What kind of object is `PE`? A fixed table of shape `(length, D)`. It has no trainable numbers. Row p depends only on p and D, never on which token sits at p.
3. What are the inputs and units? p is a whole number (0, 1, 2, ...), with no unit. The angle `p / 10000^(2i/D)` is in radians, because `sin` and `cos` in mathematics and in Python take radians.
4. What is fixed and what varies? D is fixed for the model. Inside one row, p is fixed and the channel pair i varies, so the row holds waves of many speeds at one point. Inside one column, i is fixed and p varies, so the column is one wave sampled at the positions.
5. What is the smallest example? `D = 4`. Then i takes the values 0 and 1, and there are two frequencies: `1/10000^0 = 1` and `1/10000^(2/4) = 1/100 = 0.01`.
6. What would break it? Forgetting the position (then two equal tokens get equal rows, and attention cannot tell their order); computing `10000^(2i)/D` instead of `10000^(2i/D)`; using degrees instead of radians.
7. What is it not saying? It does not say the network will learn to use relative positions. The paper says "we hypothesized it would allow the model to easily learn to attend by relative positions" (section 3.5): a hypothesis, not a result.

**By hand, every step.** Use `V = 5`, `D = 4`, and a table chosen so that its rows are easy to read: row 0 is all zeros and rows 1 to 4 are the four unit rows.

```text
E = [[0, 0, 0, 0],    row 0
     [1, 0, 0, 0],    row 1
     [0, 1, 0, 0],    row 2
     [0, 0, 1, 0],    row 3
     [0, 0, 0, 1]]    row 4
```

A trained table holds learned real numbers, not zeros and ones; these values only make the lookup visible. Take the source `[2, 4, 2]`: token 2 appears twice.

Task A: the frequencies for `D = 4`.

1. Channel pair i = 0: the exponent is `2·0/4 = 0`. (Substitute i = 0, D = 4.)
2. `10000^0 = 1`. (Any nonzero number to the power 0 is 1.)
3. Frequency `1/1 = 1`. The angle at position p is `p · 1 = p`.
4. Channel pair i = 1: the exponent is `2·1/4 = 1/2`.
5. `10000^(1/2) = √10000 = 100`. (A power one half is a square root; `100·100 = 10000`.)
6. Frequency `1/100 = 0.01`. The angle at position p is `p/100`.
7. Wavelength of a wave `sin(w p)` is `2π/w`: `2π` for i = 0 and `200π` for i = 1. These are the first two terms of the paper's "geometric progression from 2π to 10000 · 2π": each step multiplies the wavelength by the same factor, here 100.

Task B: the position rows at p = 1 and p = 3 (the tutorial did p = 0, 1, 2; these are new numbers).

1. p = 1, channel 0: `sin(1·1) = sin(1) ≈ 0.841471`. (Radians; the value comes from a sine table or `math.sin`.)
2. p = 1, channel 1: `cos(1) ≈ 0.540302`.
3. p = 1, channel 2: `sin(1/100) = sin(0.01)`.
4. Check step 3 by hand with the series `sin(t) ≈ t − t³/6` for small t: `0.01 − 0.000001/6 ≈ 0.01 − 0.000000167 = 0.009999833` (the cubic correction is rounded to nine decimal places).
5. p = 1, channel 3: `cos(0.01) ≈ 1 − 0.01²/2 = 1 − 0.00005 = 0.99995` (series `cos(t) ≈ 1 − t²/2`).
6. Row: `PE_1 ≈ [0.841471, 0.540302, 0.009999833, 0.99995]`.
7. p = 3, channel 0: `sin(3) ≈ 0.141120`. Channel 1: `cos(3) ≈ −0.989992`. (3 radians is a little less than π ≈ 3.14159, so the sine is small and positive and the cosine is close to −1.)
8. p = 3, channels 2 and 3: `sin(0.03) ≈ 0.03 − 0.000027/6 = 0.0299955`; `cos(0.03) ≈ 1 − 0.0009/2 = 0.99955`.
9. Row: `PE_3 ≈ [0.141120, −0.989992, 0.0299955, 0.99955]`.
10. Check by a different route: each pair `(sin a, cos a)` must satisfy `sin²a + cos²a = 1`. Pair 0 at p = 3: `0.141120² + 0.989992² = 0.999999014464 ≈ 0.999999` (six decimal places). The small difference from 1 comes from rounding the sine and cosine first.

Task C: the starting rows `x_p = √D · E[source_p] + PE_p`, with `√4 = 2`.

1. p = 0, token 2: `E[2] = [0,1,0,0]`; times 2 gives `[0,2,0,0]`; `PE_0 = [0,1,0,1]` (sine of 0 is 0, cosine of 0 is 1); sum `[0,3,0,1]`.
2. p = 1, token 4: `2·E[4] = [0,0,0,2]`; plus `PE_1` gives `[0.841471, 0.540302, 0.0099998, 2.99995]`.
3. p = 2, token 2: `2·E[2] = [0,2,0,0]`; `PE_2 ≈ [0.909297, −0.416147, 0.0199987, 0.999800]` (from the tutorial); sum `[0.909297, 1.583853, 0.0199987, 0.999800]`.
4. Compare rows 0 and 2: the same token, two different starting rows. This is what the tutorial means by "repeated token IDs therefore receive different initial rows at different positions".

Task D: the backward rule for the embedding. Suppose the derivatives arriving at the three starting rows are `g_0 = [1,0,0,0]`, `g_1 = [0,1,0,0]`, `g_2 = [0,0,1,0]`.

1. The derivative of `x_p` with respect to `E[source_p]` is `√D = 2` times the identity, because `x_p = 2·E[source_p] + PE_p` and `PE_p` is a constant. (Derivative of a constant multiple; derivative of a constant is zero.)
2. Row 2 of the table is used at p = 0 and at p = 2. By the sum rule its derivative is the sum of both uses: `2·g_0 + 2·g_2 = [2,0,0,0] + [0,0,2,0] = [2,0,2,0]`.
3. Row 4 is used once: `2·g_1 = [0,2,0,0]`.
4. Rows 0, 1, 3 are not used: their derivative is `[0,0,0,0]`.
5. Check: the total of all entries of the table derivative is `2+2+2 = 6`, which equals `2 ×` (total of all entries of g) `= 2 × 3`.

**In Python, line by line.** First the lookup, the positions and the starting rows, in plain Python and then in NumPy.

**Input condition.** These paired-channel snippets assume a positive even integer `D`. Each loop iteration writes one sine and one cosine. With `D = 3`, `range(D // 2)` visits only pair 0 and `pe_row` returns two coordinates; the NumPy version builds two angle columns but has only one cosine column to fill. The full `sinusoidal_positions` in [model.py](model.py) also supports odd widths: it keeps the final unpaired sine channel and omits its cosine. The relative-offset argument below applies to complete sine/cosine pairs.

<!-- run:DOC03-01 -->
```python
import math

import numpy as np

D = 4
E = [[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
source = [2, 4, 2]


def pe_row(p, D):
    row = []
    for i in range(D // 2):
        frequency = 1.0 / 10000 ** (2 * i / D)
        angle = p * frequency
        row.extend([math.sin(angle), math.cos(angle)])
    return row


for i in range(D // 2):
    print(f"pair i={i}: exponent 2i/D = {2 * i / D}, 10000**exponent = {10000 ** (2 * i / D):g}")
for p in (1, 3):
    print(f"PE_{p} =", [round(x, 7) for x in pe_row(p, D)])
print("series check sin(0.01):", 0.01 - 0.01 ** 3 / 6, " math.sin:", round(math.sin(0.01), 12))

for p, token in enumerate(source):
    scaled = [math.sqrt(D) * e for e in E[token]]
    x = [s + q for s, q in zip(scaled, pe_row(p, D))]
    print(f"p={p} token={token}: 2*E[token]={scaled}  x_p={[round(v, 6) for v in x]}")

# NumPy: the whole table at once, written the way model.py writes it
frequencies = np.exp(-math.log(10000.0) * np.arange(0, D, 2) / D)
angles = np.arange(3)[:, None] * frequencies[None, :]
PE = np.empty((3, D))
PE[:, 0::2] = np.sin(angles)
PE[:, 1::2] = np.cos(angles)
X = math.sqrt(D) * np.array(E, dtype=float)[source] + PE
print("frequencies:", frequencies, " angles shape:", angles.shape, " X shape:", X.shape)
print(np.round(X, 6))
```

<!-- out:DOC03-01 -->
```text
pair i=0: exponent 2i/D = 0.0, 10000**exponent = 1
pair i=1: exponent 2i/D = 0.5, 10000**exponent = 100
PE_1 = [0.841471, 0.5403023, 0.0099998, 0.99995]
PE_3 = [0.14112, -0.9899925, 0.0299955, 0.99955]
series check sin(0.01): 0.009999833333333333  math.sin: 0.009999833334
p=0 token=2: 2*E[token]=[0.0, 2.0, 0.0, 0.0]  x_p=[0.0, 3.0, 0.0, 1.0]
p=1 token=4: 2*E[token]=[0.0, 0.0, 0.0, 2.0]  x_p=[0.841471, 0.540302, 0.01, 2.99995]
p=2 token=2: 2*E[token]=[0.0, 2.0, 0.0, 0.0]  x_p=[0.909297, 1.583853, 0.019999, 0.9998]
frequencies: [1.   0.01]  angles shape: (3, 2)  X shape: (3, 4)
[[0.       3.       0.       1.      ]
 [0.841471 0.540302 0.01     2.99995 ]
 [0.909297 1.583853 0.019999 0.9998  ]]
```

- Lines 5 to 7: the width, the readable table (a list of five rows) and the source IDs. `E[2]` is the third row because Python counts from 0.
- Lines 10 to 16: `pe_row` builds one row of the position table. For each channel pair i it computes the frequency `1/10000^(2i/D)`, the angle `p · frequency`, and appends the sine and then the cosine. Say line 13 as "frequency is one over ten thousand to the power two i over D". The exponent `(2 * i / D)` is inside the parentheses, so Python raises 10000 to it before dividing; `**` binds tighter than `/`, and the parentheses make the order explicit.
- Lines 19 to 20 print the exponents 0.0 and 0.5 and the divisors 1 and 100: Task A.
- Lines 21 to 22 print `PE_1` and `PE_3`, which match Task B to the digits kept.
- Line 23 compares the series value from step 4 of Task B with `math.sin(0.01)`; they agree to about ten digits, because the next series term, `t⁵/120`, is near `8·10⁻¹³`.
- Lines 25 to 28: Task C. `enumerate(source)` hands out the pairs (0, 2), (1, 4), (2, 2). Rows 0 and 2 hold the same token and print different `x_p`.
- Lines 31 to 35: the NumPy table. `np.exp(-math.log(10000.0) * k / D)` equals `10000^(−k/D)` with k = 0, 2, because `exp(−ln(10000)·k/D) = (e^(ln 10000))^(−k/D)`. This is the form used by `sinusoidal_positions` in [model.py](model.py) and by `PositionalEncoding` in `code/transformer.py` (lines 233 to 238). `np.arange(3)` has shape `(3,)`. The slice `:` keeps all its entries; `[:, None]` adds an axis of length 1 after them, producing `(3, 1)`. `frequencies[None, :]` adds an axis before its two entries, producing `(1, 2)`. Multiplication broadcasts each length-1 axis across the other array: entry `(p, i)` is `p * frequencies[i]`. Thus `angles` has shape `(3, 2)`: one row per position, one column per pair. `PE[:, 0::2]` means "every row, columns 0, 2, 4, ...": the even channels.
- Line 36: `np.array(E)[source]` picks rows 2, 4, 2 in one step (integer-array indexing), so `X` has shape `(3, 4)`.

The relative-offset claim of the paper ("for any fixed offset k, PE_{pos+k} can be represented as a linear function of PE_pos", section 3.5) can be checked on one channel pair. With frequency w, the pair at position p is `(sin(pw), cos(pw))`. The tutorial's angle-addition identities give, for an offset r:

```text
sin((p+r)w) =  cos(rw)·sin(pw) + sin(rw)·cos(pw)
cos((p+r)w) = −sin(rw)·sin(pw) + cos(rw)·cos(pw)
```

So the new pair is a fixed 2-by-2 matrix, whose entries depend on r and w but not on p, times the old pair. In Python, `@` means matrix multiplication; `M @ old` multiplies the matrix by the vector. Square brackets, as in `E[u]`, select an entry or row instead.

<!-- run:DOC03-02 -->
```python
import math

import numpy as np

w = 1.0
r = 2
M = np.array([[math.cos(r * w), math.sin(r * w)],
              [-math.sin(r * w), math.cos(r * w)]])
print("matrix for offset r=2:\n", np.round(M, 6))
for p in (0, 1, 5):
    old = np.array([math.sin(p * w), math.cos(p * w)])
    new = np.array([math.sin((p + r) * w), math.cos((p + r) * w)])
    print(f"p={p}: M @ PE_pair(p) = {np.round(M @ old, 6)}   PE_pair(p+2) = {np.round(new, 6)}")
```

<!-- out:DOC03-02 -->
```text
matrix for offset r=2:
 [[-0.416147  0.909297]
 [-0.909297 -0.416147]]
p=0: M @ PE_pair(p) = [ 0.909297 -0.416147]   PE_pair(p+2) = [ 0.909297 -0.416147]
p=1: M @ PE_pair(p) = [ 0.14112  -0.989992]   PE_pair(p+2) = [ 0.14112  -0.989992]
p=5: M @ PE_pair(p) = [0.656987 0.753902]   PE_pair(p+2) = [0.656987 0.753902]
```

- Lines 7 to 8: the matrix of the two identities above, with r = 2 and w = 1. The same matrix serves every p.
- Lines 10 to 13: for p = 0, 1 and 5 the matrix times the pair at p equals the pair at p + 2. Say: "M times the old pair equals the pair two positions later". If dictating the literal Python character, its name is "at", but name the mathematical operation as multiplication.
- What this shows: a linear map that the network could learn exists. What it does not show: that training finds it, or that a model extrapolates to lengths it never saw.

**Picture.**

![Left: a heat map of the sinusoidal position table for D = 16 and positions 0 to 49; the first columns change colour quickly down the positions and the last columns barely change. Right: the two waves sin(p) and sin(p/100) of the D = 4 example drawn against the position p from 0 to 6, with the values at p = 1 and p = 3 marked and labelled.](../../figures/DOC03_positional_encoding.png)

Look at the right panel first. The solid curve is channel 0, `sin(p)`, and the dashed curve is channel 2, `sin(p/100)`; the horizontal axis is the position p and the vertical axis is the channel value. The circles at p = 1 and p = 3 are the hand values 0.841471, 0.141120, 0.0099998 and 0.0299955. The fast wave separates neighbouring positions strongly; the slow wave changes so little over six positions that it looks flat. Then look at the left panel: rows are positions, columns are channels, and the colour is the value from −1 to 1 (the colour bar gives the scale). The left columns are fast waves (stripes), the right columns are slow waves (nearly constant colour). Conclude: each position gets a distinct row because the row mixes waves of many speeds, and close positions get similar rows in the slow channels.

**Common mistake.** Writing the embedding backward pass as `dE[ids] += grad`. With a repeated token the two contributions go to the same row, and NumPy's buffered fancy-index assignment keeps only one of them. No error is raised.

<!-- run:DOC03-03 -->
```python
import numpy as np

ids = np.array([2, 4, 2])
incoming = np.array([[1.0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])
scale = 2.0

dE_wrong = np.zeros((5, 4))
dE_wrong[ids] += scale * incoming
dE_right = np.zeros((5, 4))
np.add.at(dE_right, ids, scale * incoming)
print("row 2, dE[ids] += ... :", dE_wrong[2])
print("row 2, np.add.at      :", dE_right[2])
print("total, wrong:", dE_wrong.sum(), "  right:", dE_right.sum(), "  expected:", scale * incoming.sum())
# Opposing contributions can reverse the sign, not only shrink a gradient.
ids_signed = np.array([0, 0])
incoming_signed = np.array([2.0, -1.0])
wrong_signed, right_signed = np.zeros(1), np.zeros(1)
wrong_signed[ids_signed] += scale * incoming_signed
np.add.at(right_signed, ids_signed, scale * incoming_signed)
print("opposing contributions, wrong:", wrong_signed, " right:", right_signed)
```

<!-- out:DOC03-03 -->
```text
row 2, dE[ids] += ... : [0. 0. 2. 0.]
row 2, np.add.at      : [2. 0. 2. 0.]
total, wrong: 4.0   right: 6.0   expected: 6.0
opposing contributions, wrong: [-2.]  right: [2.]
```

The wrong version gives row 2 the derivative `[0, 0, 2, 0]`: the contribution from position 0 was overwritten by the one from position 2. How to notice it: compare the total of the table derivative with `√D` times the total of the incoming derivatives (Task D, step 5); the wrong total is 4, not 6. The repair is `np.add.at`, the unbuffered form that adds every occurrence; the tutorial says the same ("overwriting the row would discard one contribution").

**Why a researcher cares.** Every Transformer starts here. In `code/transformer.py`, line 222 multiplies the looked-up rows by `math.sqrt(self.d_model)`, and lines 232 to 238 build the sine and cosine table exactly as above. The wrong-accumulation bug silently discards contributions for repeated tokens. The derivative can have the wrong magnitude or sign because contributions can cancel. In DOC03-03's final example, two occurrences contribute `2·2 + 2·(−1) = 2`; buffered indexing retains only `2·(−1) = −2`, reversing the direction. Position schemes are an active research topic: later models replace these fixed waves by learned positions or by rotations applied inside attention, and the claim that sinusoids "may allow the model to extrapolate to sequence lengths longer than the ones encountered during training" (section 3.5) is a hope the paper states, which needs its own experiment.

## 5. Stable softmax from a normalization problem

A **logit** is an unconstrained real score before probability normalization. Given logits z_j, softmax defines p_j=exp(z_j)/sum_r exp(z_r). Every probability is nonnegative and their sum is1. Finite unmasked logits yield strictly positive probabilities in real arithmetic. Floating-point underflow can produce zeros for extremely small terms. Softmax is not “choose the largest”; it is a differentiable distribution whose largest entry occurs at a largest logit.

Example: z=[0,ln3] gives exponentials[1,3], probabilities[1/4,3/4]. z=[1000,1000+ln3] represents the same distribution, but evaluating exp1000 overflows float64. Subtract m=max(z) first: exp(z_j-m)/sum exp(z_r-m). This identity follows because multiplying every numerator and denominator by exp(-m) cancels. The shifted exponentials are at most1. It avoids exponential overflow; it cannot repair an already overflowed dot product. That is why the implementation checks scores before normalization.

**Jacobian** means the matrix of all output-coordinate partial derivatives. Let Z=sum exp(z_r). The quotient rule has numerator delta_ij*exp(z_i)*Z-exp(z_i)*exp(z_j), where Z=sum_r exp(z_r); dividing by Z² and replacing ratios by probabilities gives

`partial p_i / partial z_j = p_i(delta_ij - p_j)`.

The **Kronecker delta** delta_ij is 1 when i=j and 0 otherwise. If i=j, increasing z_i increases p_i at rate p_i(1-p_i). If i differs from j, the derivative is -p_i*p_j: increasing another logit increases the denominator. These effects balance; each row's derivative sums to zero, consistent with invariance to adding a constant to every logit.

Reverse mode avoids constructing the whole Jacobian. If incoming derivative g_i=dL/dp_i, then

`dL/dz_j = p_j * (g_j - sum_i p_i*g_i)`.

Read it as “probability j times its incoming derivative minus the probability-weighted mean incoming derivative.” For p=[.25,.75],g=[2,-1], weighted mean=-.25. The derivatives are [.5625,-.5625]. Their sum is0. This is a **vector–Jacobian product**: applying the derivative of a scalar loss backward through the vector operation.

At p near[1,0], these derivatives become small for bounded g. This explains why extremely separated scores can impede some learning signals. It is not a universal statement about all composite losses: softmax cross entropy simplifies differently. Attention softmax also consumes derivatives arriving through the weighted values, so its Jacobian matters directly.

### Step by step: stable softmax

**A correction to the text above.** The spoken line "probability j times its incoming derivative minus the probability-weighted mean incoming derivative" needs a grouping word. Say "probability j times the quantity: its incoming derivative minus the probability-weighted mean incoming derivative." For the example above, the grouped result is `(1/4)(2 − (−1/4)) = 9/16`; the ungrouped reading gives `(1/4)·2 − (−1/4) = 3/4`, a different number.

This part slows down the softmax definition, the subtraction of the maximum, the Jacobian `p_i(δ_ij − p_j)`, and the backward formula `p_j(g_j − Σ_i p_i g_i)`. The long course treats the softmax forward pass in [Part 2, L2.6](../../../tutorial/00_transformer_line_by_line_2_attention_and_masks.md) and its Jacobian in [Part 9, section 9.6](../../../tutorial/00_transformer_line_by_line_9_backward_pass_part_2.md).

**The paper's words.** The paper does not define the softmax; it uses it. Section 3.2.1: we "apply a softmax function to obtain the weights on the values." The definition used everywhere, including the PyTorch documentation, is `Softmax(x_i) = exp(x_i) / Σ_j exp(x_j)`. This is the tutorial's `p_j = exp(z_j) / Σ_r exp(z_r)`.

**Say it aloud.**

- `p_j = exp(z_j) / sum_r exp(z_r)`. Symbol by symbol: "p sub j equals e to the z sub j, divided by the sum over r of e to the z sub r." By meaning: "make every score positive with the exponential, then divide each by the total, so the results are positive and add up to one."
- `exp(z_j − m) / sum_r exp(z_r − m)` with `m = max(z)`: "the same fraction after subtracting the largest score from every score"; by meaning, "slide all scores down so the largest becomes zero; the probabilities do not change and no exponential can overflow."
- `∂p_i/∂z_j = p_i(δ_ij − p_j)`: "the partial derivative of p sub i with respect to z sub j equals p sub i times, delta i j minus p sub j." By meaning: "raising score j raises its own probability at rate p_j(1 − p_j) and lowers every other probability i at rate p_i p_j."
- `dL/dz_j = p_j (g_j − Σ_i p_i g_i)`: "d L by d z sub j equals p sub j times the quantity: g sub j minus the p-weighted average of the g's."
- Do not say "softmax picks the maximum". It returns a whole distribution. The largest probability sits at the largest score, but every finite score gets a positive share.

**How to think about it.**

1. What kind of object is softmax? A function from a vector of n real scores to a vector of n probabilities. Input shape `(n,)`, output shape `(n,)`.
2. What is invariant? Adding the same constant c to every score changes nothing, because `exp(z_j + c) = exp(c)·exp(z_j)` and the common factor `exp(c)` cancels between numerator and denominator. Multiplying every score by a constant does change the result (that is exactly what the `1/√d_k` of section 6 does).
3. What would break it? Overflow: `exp(1000)` is larger than the largest float64 number (about `1.8·10³⁰⁸`), so the computation gives infinity and then `inf/inf = nan`. Subtracting the maximum prevents this.
4. What is the smallest example? Two scores `[0, ln 3]`: exponentials 1 and 3, probabilities 1/4 and 3/4.
5. Along which axis? In attention, the softmax runs along the last axis: over the keys, for each query separately. Each row of the weight table sums to 1; the columns need not.
6. What is it not saying? A probability of 0.9 does not mean the model is "90 % sure" in any calibrated sense; it is a normalised score.

**By hand, every step.**

Task A: softmax of `z = [2, 1, 0]`.

1. Exponentials: `e² ≈ 7.389056`, `e¹ ≈ 2.718282`, `e⁰ = 1`. (Definition of exp; `e ≈ 2.718282`.)
2. Sum: `7.389056 + 2.718282 = 10.107338`; `10.107338 + 1 = 11.107338`.
3. Divide each exponential by the sum: `7.389056/11.107338 ≈ 0.665241`, `2.718282/11.107338 ≈ 0.244728`, `1/11.107338 ≈ 0.090031`.
4. Check: `0.665241 + 0.244728 + 0.090031 = 1.000000`.

Task B: the same with the maximum subtracted, `m = 2`.

1. Shifted scores: `[2−2, 1−2, 0−2] = [0, −1, −2]`.
2. Exponentials: `1`, `e⁻¹ ≈ 0.367879`, `e⁻² ≈ 0.135335`. Every one is at most 1.
3. Sum: `1 + 0.367879 + 0.135335 = 1.503214`, which is 1.503215 when the unrounded terms are added (the snippet below prints 1.503215).
4. Divide: `1/1.503215 ≈ 0.665241`, `0.367879/1.503215 ≈ 0.244728`, `0.135335/1.503215 ≈ 0.090031`. The same probabilities as Task A.
5. Why: each shifted exponential is the original one times `e⁻²`, and `e⁻²` cancels in the fraction. (Common factor in numerator and denominator.)

Task C: the Jacobian at `p = [1/4, 3/4]` (the tutorial's example).

1. `∂p_1/∂z_1 = p_1(1 − p_1) = (1/4)(3/4) = 3/16 = 0.1875`. (δ_11 = 1.)
2. `∂p_1/∂z_2 = p_1(0 − p_2) = −(1/4)(3/4) = −3/16`. (δ_12 = 0.)
3. `∂p_2/∂z_1 = −p_2 p_1 = −3/16`.
4. `∂p_2/∂z_2 = p_2(1 − p_2) = (3/4)(1/4) = 3/16`.
5. Jacobian `J = [[3/16, −3/16], [−3/16, 3/16]]`. Each row sums to 0: raising all scores together changes nothing (invariance from question 2).

Task D: derive the backward formula, then use `g = [2, −1]` two ways.

1. Chain rule: `dL/dz_j = Σ_i (dL/dp_i)(∂p_i/∂z_j)`. Every output probability can depend on score j, so sum over all i.
2. Substitute `g_i = dL/dp_i` and the Jacobian: `dL/dz_j = Σ_i g_i p_i (δ_ij − p_j)`.
3. Distribute the sum: `Σ_i g_i p_i δ_ij − Σ_i g_i p_i p_j`.
4. In the first sum only `i = j` survives, since the other deltas are 0. In the second sum `p_j` is fixed as i varies. The result is `g_j p_j − p_j Σ_i p_i g_i`.
5. Factor out `p_j`: `dL/dz_j = p_j (g_j − Σ_i p_i g_i)`.

Now compute the example.

1. Weighted mean: `Σ p_i g_i = (1/4)·2 + (3/4)·(−1) = 1/2 − 3/4 = −1/4`.
2. `dL/dz_1 = p_1(g_1 − (−1/4)) = (1/4)(9/4) = 9/16 = 0.5625`.
3. `dL/dz_2 = p_2(g_2 − (−1/4)) = (3/4)(−3/4) = −9/16 = −0.5625`.
4. Check by the Jacobian (a different route): `dL/dz_j = Σ_i g_i ∂p_i/∂z_j`. For j = 1: `2·(3/16) + (−1)·(−3/16) = 6/16 + 3/16 = 9/16`. The same.

**In Python, line by line.**

<!-- run:DOC03-04 -->
```python
import math
from fractions import Fraction

import numpy as np

z = [2.0, 1.0, 0.0]
exps = [math.exp(v) for v in z]
total = sum(exps)
print("exponentials:", [round(e, 6) for e in exps], " sum:", round(total, 6))
print("softmax     :", [round(e / total, 6) for e in exps])

m = max(z)
shifted = [math.exp(v - m) for v in z]
print("shifted exps:", [round(e, 6) for e in shifted], " sum:", round(sum(shifted), 6))
print("softmax     :", [round(e / sum(shifted), 6) for e in shifted])

# exact Jacobian and backward product at p = [1/4, 3/4]
p = [Fraction(1, 4), Fraction(3, 4)]
J = [[p[i] * ((1 if i == j else 0) - p[j]) for j in range(2)] for i in range(2)]
print("Jacobian:", [[str(x) for x in row] for row in J])
g = [Fraction(2), Fraction(-1)]
mean = sum(pi * gi for pi, gi in zip(p, g))
print("weighted mean:", mean, " dL/dz:", [str(pj * (gj - mean)) for pj, gj in zip(p, g)])
print("via Jacobian :", [str(sum(g[i] * J[i][j] for i in range(2))) for j in range(2)])

# NumPy, many rows at once: softmax over the last axis
Z = np.array([[2.0, 1.0, 0.0], [1000.0, 1000.0 + math.log(3.0), 999.0]])
W = np.exp(Z - Z.max(axis=-1, keepdims=True))
W /= W.sum(axis=-1, keepdims=True)
print(np.round(W, 6), " row sums:", W.sum(axis=-1))
```

<!-- out:DOC03-04 -->
```text
exponentials: [7.389056, 2.718282, 1.0]  sum: 11.107338
softmax     : [0.665241, 0.244728, 0.090031]
shifted exps: [1.0, 0.367879, 0.135335]  sum: 1.503215
softmax     : [0.665241, 0.244728, 0.090031]
Jacobian: [['3/16', '-3/16'], ['-3/16', '3/16']]
weighted mean: -1/4  dL/dz: ['9/16', '-9/16']
via Jacobian : ['9/16', '-9/16']
[[0.665241 0.244728 0.090031]
 [0.228944 0.686832 0.084224]]  row sums: [1. 1.]
```

- Lines 6 to 10: Task A in plain Python. `exps` holds the three exponentials; `total` their sum.
- Lines 12 to 15: Task B. `m` is 2.0; the shifted exponentials are all at most 1 and give the same probabilities.
- Lines 18 to 20: Task C with exact fractions. `(1 if i == j else 0)` is the Kronecker delta. The printed Jacobian is `3/16` on the diagonal and `-3/16` off it.
- Lines 21 to 24: Task D both ways: `9/16` and `-9/16` from the formula and from the Jacobian.
- Lines 27 to 30: NumPy over two rows at once. `axis=-1` is the last axis, so each row is normalised by itself; `keepdims=True` keeps the maximum as a column of shape `(2, 1)` so that it broadcasts against `Z` of shape `(2, 3)`. The second row has scores near 1000 and would overflow without the shift; its first two probabilities are in the ratio 1 to 3, as the scores differ by `ln 3`.

Now the same backward product by central finite differences and by PyTorch's automatic differentiation. Take the loss `L = g·p = 2p_1 − p_2`, so that `dL/dp = g`.

<!-- run:DOC03-05 -->
```python
import math

import torch


def softmax(z):
    m = max(z)
    e = [math.exp(v - m) for v in z]
    return [x / sum(e) for x in e]


def loss(z):
    p = softmax(z)
    return 2.0 * p[0] - 1.0 * p[1]


z = [0.0, math.log(3.0)]
h = 1e-5
for j in range(2):
    up = list(z); up[j] += h
    down = list(z); down[j] -= h
    print(f"finite difference dL/dz_{j + 1} = {(loss(up) - loss(down)) / (2 * h):.8f}")

zt = torch.tensor(z, dtype=torch.float64, requires_grad=True)
L = (torch.tensor([2.0, -1.0], dtype=torch.float64) * torch.softmax(zt, dim=-1)).sum()
L.backward()
print("torch autograd dL/dz =", [f"{v:.8f}" for v in zt.grad.tolist()])
```

<!-- out:DOC03-05 -->
```text
finite difference dL/dz_1 = 0.56250000
finite difference dL/dz_2 = -0.56250000
torch autograd dL/dz = ['0.56250000', '-0.56250000']
```

- Lines 6 to 9: a stable softmax in plain Python.
- Lines 12 to 14: the loss `2p_1 − p_2`, whose derivative with respect to p is `g = [2, −1]`.
- Lines 19 to 22: for each score, nudge it up and down by `h` and divide the change in the loss by `2h`: the central difference. Both values agree with `±0.5625` to about eight digits.
- Lines 24 to 27: the same derivative from PyTorch. `requires_grad=True` asks PyTorch to record the operations; `L.backward()` runs reverse mode; `zt.grad` holds `dL/dz`. Three independent routes (formula, finite differences, autograd) give one answer.

**Picture.**

![Two rows of bar charts. Top row: the scores 2, 1, 0, their exponentials 7.39, 2.72, 1.00, and the probabilities 0.665, 0.245, 0.090. Bottom row: the shifted scores 0, −1, −2, their exponentials 1.00, 0.37, 0.14, and the same probabilities. Every bar carries its value.](../../figures/DOC03_softmax.png)

Read the top row from left to right: scores, then exponentials, then probabilities. The exponential stretches the gaps (a score gap of 1 becomes a factor of e ≈ 2.72), and the division rescales the bars so they add to 1. Then read the bottom row: the scores slid down by 2, the exponentials are all at most 1, and the right-hand panel is identical to the one above it. Conclude: subtracting the maximum changes the intermediate numbers and not the answer.

**Common mistake.** Exponentiating large scores directly.

<!-- run:DOC03-06 -->
```python
import math

import numpy as np

z = [1000.0, 1000.0 + math.log(3.0)]
try:
    print([math.exp(v) for v in z])
except OverflowError as e:
    print(type(e).__name__ + ":", e)

with np.errstate(over="ignore", invalid="ignore"):
    e = np.exp(np.array(z))
    print("NumPy exponentials:", e, " naive softmax:", e / e.sum())
shifted = np.exp(np.array(z) - max(z))
print("shifted softmax:", shifted / shifted.sum())
```

<!-- out:DOC03-06 -->
```text
OverflowError: math range error
NumPy exponentials: [inf inf]  naive softmax: [nan nan]
shifted softmax: [0.25 0.75]
```

`math.exp` refuses with `OverflowError: math range error`. NumPy returns `inf`, and `inf/inf` is `nan` ("not a number"); `np.errstate` here only silences the warning message so that the output stays clean. A `nan` then spreads into every later computation, and the training loss prints `nan`. How to notice it: check `np.isfinite` on the scores and on the weights. The repair is the shift by the maximum, which gives `[0.25 0.75]`.

**Why a researcher cares.** Every attention row and every output distribution of a Transformer is a softmax; `code/transformer.py` line 64 computes `scores.softmax(dim=-1)`. The library subtracts the maximum for you, but your own NumPy reimplementations must do it. The Jacobian explains a training failure: when one score is far above the others, p is near a **one-hot vector** (one entry is 1 and every other entry is 0, such as `[1, 0, 0]`), every entry `p_i(δ_ij − p_j)` is near 0, and almost no gradient reaches the scores. The paper's footnote on scaling (next section) is about exactly this.

## 6. Scaled dot-product attention, calculated by hand

One query q has K coordinates. Each candidate key k_j has K coordinates, and value v_j has a value width. The score is s_j=(q dot k_j)/sqrt(K). Softmax yields a_j; the output o=sum_j a_j v_j. This is a convex combination before the output projection: weights are nonnegative and sum1. The projected multihead output need not remain in the original values' convex hull.

Choose K=1,q=[1],keys[[0],[ln3]],values[[2],[6]]. Scores[0,ln3] yield weights[.25,.75]. Output=.25*2+.75*6=5. If both values become[2], the output is2 regardless of weights. Scores decide proportions; values decide what is mixed. If both keys are equal, their weights are equal even if values differ. A high key score does not directly mean a large output coordinate.

For many queries, `A=softmax(Q K_matrix^T/sqrt(K))` and `O=A V_matrix`. Softmax is rowwise over candidates. Attention is not generally symmetric: a query projection and a key projection differ, and softmax row denominators differ. In self-attention a position can strongly read another without receiving a reciprocal weight.

Why divide by sqrt(K)? Under the illustrative assumptions that every q_l and k_l is independent, mean 0, variance 1, each product has expectation `E[q_l*k_l] = E[q_l] * E[k_l] = 0` and second moment `E[q_l²*k_l²] = E[q_l²] * E[k_l²] = 1`, hence variance 1. Independence across coordinates makes the cross covariances zero, so the sum of K products has variance K. Division by sqrt(K) makes score variance 1. Those independence assumptions do not necessarily hold for learned activations; the argument motivates scaling, not a proof their variance always equals 1. Division by K would produce variance 1/K under the same assumptions, a different scale.

Backward through one head, using bars for loss derivatives:

1. O=AV gives barA=barO V^T and barV=A^T barO.
2. Apply the rowwise softmax product: barS=A*(barA-row_sum(A*barA)).
3. S=QK_matrix^T/sqrt(K) gives barQ=barS K_matrix/sqrt(K), barK_matrix=barS^T Q/sqrt(K).

These matrix multiplications are shape consequences of the product rule. For example barV at source row j sums contributions from every query i: sum_i a_ij barO_i. In the hand example with loss L=O, barV=[.25,.75]. barA=[2,6]; weighted mean5; barS=[-.75,.75]. Therefore barq=.75*ln3, bark=[-.75,.75]. Increasing the preferred key's score favors value6 and increases the output; increasing the other favors value2 and decreases it.

### Step by step: equation (1), scaled dot-product attention

This part computes equation (1) of the paper completely by hand for three tokens with two-coordinate queries, keys and values; then runs it in plain Python, NumPy and PyTorch; then measures why the paper divides by `√d_k`; then checks the tutorial's backward example with automatic differentiation. The long course treats the same function line by line in [Part 2, L2.1 to L2.9](../../../tutorial/00_transformer_line_by_line_2_attention_and_masks.md), its backward pass in [Part 9, section 9.8](../../../tutorial/00_transformer_line_by_line_9_backward_pass_part_2.md), and the whole model by hand in [Part 10, sections 10.6 to 10.8](../../../tutorial/00_transformer_line_by_line_10_whole_model_by_hand.md).

**The paper's words.** Section 3.2.1: "We compute the dot products of the query with all keys, divide each by √d_k, and apply a softmax function to obtain the weights on the values." Then equation (1):

```text
Attention(Q, K, V) = softmax( Q Kᵀ / √d_k ) V        (1)
```

**Say it aloud.**

- Symbol by symbol: "attention of Q, K, V equals softmax of Q K transpose over the square root of d k, times V."
- By meaning: "for every query, score every key by a dot product, shrink the scores by root d k, turn each query's scores into weights that add up to one, and return the weighted average of the values."
- Do not say "softmax of Q K transpose V over root d k". The softmax closes before V: first the weights, then the multiplication by V.
- Do not say "Q times K". It is Q times K transpose: the transpose turns the rows of K (one key per row) into columns, so that entry (i, j) of `Q Kᵀ` is query i dotted with key j.

The symbols, one at a time, for the running example:

| Symbol | What it is | Shape here | Paper's base model |
| --- | --- | --- | --- |
| `Q` | queries, one row per token that asks | `(3, 2)` | `(n, 64)` per head |
| `K` | keys, one row per token that can be read | `(3, 2)` | `(n, 64)` |
| `V` | values, one row per token that can be read | `(3, 2)` | `(n, 64)` |
| `Kᵀ` | K transposed: rows become columns | `(2, 3)` | |
| `d_k` | number of coordinates in one query or key | `2` | `64` |
| `Q Kᵀ` | table of all query–key dot products | `(3, 3)` | `(n, n)` |
| `softmax(·)` | applied to each row separately | `(3, 3)` | |
| result | one output row per query | `(3, 2)` | `(n, 64)` |

**How to think about it.**

1. What kind of object is the output? A table with one row per query. Each output row is a weighted average of the rows of V, so it has the width of V (here 2), not the width of the keys.
2. What must match? Queries and keys must have the same width `d_k` (else the dot product is undefined). Keys and values must have the same number of rows (one value per key). The number of queries is free.
3. What is fixed and what varies? Inside one softmax row, the query is fixed and the key varies. The weights in a row sum to 1; the weights in a column need not.
4. What is the smallest example? One query, two keys of width 1: the tutorial's `q = [1]`, keys `[0]` and `[ln 3]`, values 2 and 6, output 5.
5. What would break it? Softmax over the wrong axis (columns instead of rows); keys and values with different row counts; scores so large that the softmax saturates (next part).
6. What is it NOT saying? It does not say which token "means" what. The weights are computed numbers; the claim "token 1 attends to token 2 because of grammar" needs separate evidence (the tutorial's Mental model says the same).

**By hand, every step.** The running example (top of this file): `Q = [[1,0],[0,1],[1,1]]`, `K = [[1,1],[2,0],[0,2]]`, `V = [[1,0],[0,1],[2,2]]`, `d_k = 2`.

Stage 1: the nine dot products `S_ij = q_i · k_j` (definition of the dot product: multiply matching coordinates and add).

1. `q_1·k_1 = 1·1 + 0·1 = 1`.
2. `q_1·k_2 = 1·2 + 0·0 = 2`.
3. `q_1·k_3 = 1·0 + 0·2 = 0`.
4. `q_2·k_1 = 0·1 + 1·1 = 1`.
5. `q_2·k_2 = 0·2 + 1·0 = 0`.
6. `q_2·k_3 = 0·0 + 1·2 = 2`.
7. `q_3·k_1 = 1·1 + 1·1 = 2`.
8. `q_3·k_2 = 1·2 + 1·0 = 2`.
9. `q_3·k_3 = 1·0 + 1·2 = 2`.
10. The score table: `Q Kᵀ = [[1, 2, 0], [1, 0, 2], [2, 2, 2]]`.

Stage 2: divide by `√d_k = √2 ≈ 1.414214`.

11. `1/√2 ≈ 0.707107`, `2/√2 = √2 ≈ 1.414214`, `0/√2 = 0`. (Divide each entry by the same positive number.)
12. Scaled table: `[[0.707107, 1.414214, 0], [0.707107, 0, 1.414214], [1.414214, 1.414214, 1.414214]]`.

Stage 3: exponentials (the definition of softmax, row by row).

13. `e^0.707107 ≈ 2.028115`, `e^1.414214 ≈ 4.113250`, `e^0 = 1`.
14. Row 1 exponentials: `[2.028115, 4.113250, 1]`; sum `2.028115 + 4.113250 + 1 = 7.141365`.
15. Row 2 exponentials: `[2.028115, 1, 4.113250]`; the same three numbers in another order, so the same sum `7.141365`.
16. Row 3 exponentials: `[4.113250, 4.113250, 4.113250]`; sum `12.339751` (three times the unrounded 4.1132504).

Stage 4: normalise each row (divide by the row's sum).

17. Row 1: `2.028115/7.141365 ≈ 0.283995`, `4.113250/7.141365 ≈ 0.575975`, `1/7.141365 ≈ 0.140029`.
18. Row 2: `[0.283995, 0.140029, 0.575975]` (same numbers, same order as its exponentials).
19. Row 3: three equal scores give three equal weights, `1/3 ≈ 0.333333` each. (No arithmetic needed: equal numerators over one denominator.)
20. Check: row 1 sums to `0.283995 + 0.575975 + 0.140029 = 0.999999`, which is 1 up to the rounding of the last digit.

Stage 5: weighted sums of the value rows, `o_i = Σ_j a_ij v_j`.

21. `o_1 = 0.283995·[1,0] + 0.575975·[0,1] + 0.140029·[2,2]`.
22. First coordinate: `0.283995·1 + 0.575975·0 + 0.140029·2 = 0.283995 + 0 + 0.280058 = 0.564053`.
23. Second coordinate: `0.283995·0 + 0.575975·1 + 0.140029·2 = 0 + 0.575975 + 0.280058 = 0.856033`.
24. `o_2 = 0.283995·[1,0] + 0.140029·[0,1] + 0.575975·[2,2] = [0.283995 + 1.151950, 0.140029 + 1.151950] = [1.435945, 1.291979]`.
25. `o_3 = (1/3)([1,0] + [0,1] + [2,2]) = (1/3)[3, 3] = [1, 1]`.
26. Output: `[[0.564053, 0.856033], [1.435945, 1.291979], [1, 1]]`. The snippets below print `0.564054`, `0.856034`, `1.435946` and `1.29198`: the last digit differs by one because these hand steps add numbers that were already rounded to six digits.

Check by a different route: each output row is a weighted average of `v_1 = [1,0]`, `v_2 = [0,1]`, `v_3 = [2,2]` with nonnegative weights that sum to 1, so each coordinate must lie between the smallest and largest value coordinate, 0 and 2. All six numbers do. And query 3 scores every key equally, so its output must be the plain average `[1, 1]`: it is. Notice also that `S` is not symmetric (`S_12 = 2` but `S_21 = 1`): query 1 reads token 2 more than query 2 reads token 1.

**In Python, line by line.** First the five stages with plain loops, printing every intermediate number.

<!-- run:DOC03-07 -->
```python
import math

Q = [[1, 0], [0, 1], [1, 1]]
K = [[1, 1], [2, 0], [0, 2]]
V = [[1, 0], [0, 1], [2, 2]]
d_k = len(Q[0])

for i, q in enumerate(Q):
    dots = [sum(a * b for a, b in zip(q, k)) for k in K]
    scaled = [s / math.sqrt(d_k) for s in dots]
    exps = [math.exp(s) for s in scaled]
    weights = [e / sum(exps) for e in exps]
    out = [sum(w * v[c] for w, v in zip(weights, V)) for c in range(len(V[0]))]
    print(f"query {i + 1}: dots {dots}")
    print(f"   scaled  {[round(s, 6) for s in scaled]}")
    print(f"   exp     {[round(e, 6) for e in exps]}  sum {sum(exps):.6f}")
    print(f"   weights {[round(w, 6) for w in weights]}  sum {sum(weights):.6f}")
    print(f"   output  {[round(o, 6) for o in out]}")
```

<!-- out:DOC03-07 -->
```text
query 1: dots [1, 2, 0]
   scaled  [0.707107, 1.414214, 0.0]
   exp     [2.028115, 4.11325, 1.0]  sum 7.141365
   weights [0.283995, 0.575975, 0.140029]  sum 1.000000
   output  [0.564054, 0.856034]
query 2: dots [1, 0, 2]
   scaled  [0.707107, 0.0, 1.414214]
   exp     [2.028115, 1.0, 4.11325]  sum 7.141365
   weights [0.283995, 0.140029, 0.575975]  sum 1.000000
   output  [1.435946, 1.29198]
query 3: dots [2, 2, 2]
   scaled  [1.414214, 1.414214, 1.414214]
   exp     [4.11325, 4.11325, 4.11325]  sum 12.339751
   weights [0.333333, 0.333333, 0.333333]  sum 1.000000
   output  [1.0, 1.0]
```

- Lines 3 to 5: the three tables as lists of rows. Line 6: `d_k` is the length of one query, 2.
- Line 8: loop over the queries; `i` is 0, 1, 2 and `q` is the current query row.
- Line 9: Stage 1 for one query. For each key `k`, `zip(q, k)` pairs matching coordinates and `sum(a * b ...)` adds their products. Say: "dots is the list of q dot k, for k in K".
- Line 10: Stage 2, divide by root d k. Line 11: Stage 3. Line 12: Stage 4, divide by the row's own sum.
- Line 13: Stage 5. For each output coordinate `c`, add `weight × value[c]` over the three tokens.
- Lines 14 to 18: print every stage; compare each line with steps 1 to 26 above.

Now the same as three matrix operations in NumPy, and the same again in PyTorch, both by hand-written formula and by the library function `torch.nn.functional.scaled_dot_product_attention`.

<!-- run:DOC03-08 -->
```python
import math

import numpy as np
import torch
import torch.nn.functional as F

Q = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
K = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
V = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])

S = Q @ K.T / math.sqrt(Q.shape[-1])
A = np.exp(S - S.max(axis=-1, keepdims=True))
A /= A.sum(axis=-1, keepdims=True)
O = A @ V
print("S shape", S.shape, "A shape", A.shape, "O shape", O.shape)
print("weights A:\n", np.round(A, 6))
print("output O (NumPy):\n", np.round(O, 6))

q, k, v = (torch.tensor(x) for x in (Q, K, V))
O_manual = torch.softmax(q @ k.T / math.sqrt(q.shape[-1]), dim=-1) @ v
O_library = F.scaled_dot_product_attention(q[None], k[None], v[None])[0]
print("output O (torch, library):\n", np.round(O_library.numpy(), 6))
bound = 1e-12                                  # far above rounding (about 1e-16), far below any real disagreement
print("largest difference NumPy vs torch manual  below 1e-12:", bool(np.abs(O - O_manual.numpy()).max() < bound))
print("largest difference NumPy vs torch library below 1e-12:", bool(np.abs(O - O_library.numpy()).max() < bound))
```

<!-- out:DOC03-08 -->
```text
S shape (3, 3) A shape (3, 3) O shape (3, 2)
weights A:
 [[0.283995 0.575975 0.140029]
 [0.283995 0.140029 0.575975]
 [0.333333 0.333333 0.333333]]
output O (NumPy):
 [[0.564054 0.856034]
 [1.435946 1.29198 ]
 [1.       1.      ]]
output O (torch, library):
 [[0.564054 0.856034]
 [1.435946 1.29198 ]
 [1.       1.      ]]
largest difference NumPy vs torch manual  below 1e-12: True
largest difference NumPy vs torch library below 1e-12: True
```

- Line 11: Stages 1 and 2 at once. `Q @ K.T` is the `(3, 3)` table of all dot products; `Q.shape[-1]` is `d_k`.
- Lines 12 and 13: the stable softmax along the last axis, so each row (each query) is normalised by itself.
- Line 14: Stage 5 at once. `A @ V` multiplies the `(3, 3)` weights by the `(3, 2)` values: row i of the result is `Σ_j A[i, j] · V[j]`.
- Line 19: the same arrays as PyTorch tensors (float64, because NumPy's default float is float64).
- Line 20: equation (1) written by hand in PyTorch.
- Line 21: the library function. Here `q[None]`, `k[None]` and `v[None]` add a singleton leading axis: shape `(3, 2)` becomes `(1, 3, 2)`, and `[0]` removes it from the result. This axis is optional for this example: the installed function also accepts these two-dimensional tensors directly and returns shape `(3, 2)`. Its default scale is `1/√E` with E the last axis of the query, which is `1/√d_k`.
- Line 23: `bound` is the tolerance, decided before looking at the differences. A 64-bit float carries about 16 significant digits, so two correct computations of numbers near 1 that round differently differ by about 10⁻¹⁶; a real mistake (a missing scale, a softmax over the wrong axis) changes the output in the first or second digit, near 10⁻¹. The bound 10⁻¹² sits far from both.
- Lines 24 and 25: the largest absolute difference between NumPy's output and each PyTorch output, compared with the bound. `bool(...)` turns NumPy's `np.True_` into Python's `True` so that it prints as one word. Both print `True`: the three implementations compute the same function. The differences themselves are zero or a few units in the sixteenth digit, and which of the two depends on the machine: printed raw, the NumPy-against-hand-written-PyTorch difference was `0.0` on an x86_64 processor with torch 2.15.0 and `2.220446049250313e-16` (that is 2⁻⁵², one unit in the last place of a number between 1 and 2) on an aarch64 processor with torch 2.14.1, both on 2026-12-08. The two libraries add the same products in an order of their own choosing, and each partial sum is rounded, so the last bit can come out either way. That is why the program prints a comparison with a stated bound and not the raw difference: the comparison reads the same on every machine, and it states the claim being made.

**Why divide by √d_k: the paper's argument, slowed down.** Section 3.2.1: "We suspect that for large values of d_k, the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients." Its footnote (footnote 4 in the PDF; the arXiv HTML numbers it 1): "assume that the components of q and k are independent random variables with mean 0 and variance 1. Then their dot product, q · k = Σ_{i=1}^{d_k} q_i k_i, has mean 0 and variance d_k." Note the word "suspect": this is a hypothesis with a supporting calculation, not a theorem about trained models.

**Say it aloud.** "If every coordinate of q and of k is an independent random number with average zero and variance one, then q dot k has average zero and variance d k." By meaning: "the typical size of a raw score grows like the square root of d k; dividing by the square root of d k brings it back to about one."

**How to think about it.** What is random here? The coordinates, under an assumption made for illustration. What is the claim? Two moments: a mean and a variance. What does variance measure? The average squared distance from the mean (lesson 055). What does the argument need? Independence (so products factor and cross terms vanish), mean 0 and variance 1 for every coordinate. What is it not saying? That trained queries and keys are independent with variance 1; they are not, in general.

**By hand, every step.** One term first, then the sum.

1. Take one coordinate pair `q_l`, `k_l`, independent, each with mean 0 and variance 1.
2. Mean of the product: `E[q_l k_l] = E[q_l]·E[k_l]` (independence lets the expectation of a product factor) `= 0·0 = 0`.
3. Second moment of the product: `E[(q_l k_l)²] = E[q_l² k_l²] = E[q_l²]·E[k_l²]` (independence again).
4. `E[q_l²] = Var(q_l) + (E[q_l])² = 1 + 0 = 1`, and the same for `k_l`. (Variance equals second moment minus squared mean, rearranged.)
5. So `E[(q_l k_l)²] = 1·1 = 1`, and `Var(q_l k_l) = 1 − 0² = 1`.
6. The dot product is the sum of `d_k` such terms. The terms for different l are independent, so their covariances are 0 and the variances add: `Var(q·k) = 1 + 1 + ... + 1 = d_k`. (Variance of a sum of uncorrelated terms is the sum of their variances.)
7. Scaling: `Var(c·X) = c²·Var(X)`. With `c = 1/√d_k`: `Var(q·k/√d_k) = (1/d_k)·d_k = 1`.
8. Check with `d_k = 64` (the paper's head width): raw variance 64, raw standard deviation `√64 = 8`, scaled variance 1. Scores of typical size 8 put `e^8 ≈ 2981` against `e^0 = 1`: a softmax over such scores is close to one-hot.

**In Python, line by line.** Measure both claims: the variance of the raw and the scaled score as `d_k` grows, and how one-hot the softmax becomes over 8 keys.

<!-- run:DOC03-09 -->
```python
import numpy as np

rng = np.random.default_rng(0)
print(" d_k   var(q.k)  var(q.k)/d_k  var(scaled)  mean max weight: raw  scaled")
for d_k in (1, 4, 16, 64, 256, 1024):
    q = rng.standard_normal((2000, d_k))
    k = rng.standard_normal((2000, 8, d_k))
    s = np.einsum("nd,nkd->nk", q, k)

    def mean_max_weight(scores):
        p = np.exp(scores - scores.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        return p.max(axis=1).mean()

    raw_var = s.var()
    print(f"{d_k:5d} {raw_var:10.2f} {raw_var / d_k:12.3f} {(s / np.sqrt(d_k)).var():12.3f}"
          f" {mean_max_weight(s):17.3f} {mean_max_weight(s / np.sqrt(d_k)):7.3f}")
```

<!-- out:DOC03-09 -->
```text
 d_k   var(q.k)  var(q.k)/d_k  var(scaled)  mean max weight: raw  scaled
    1       1.03        1.028        1.028             0.307   0.307
    4       3.95        0.987        0.987             0.532   0.346
   16      16.39        1.024        1.024             0.753   0.361
   64      64.16        1.003        1.003             0.874   0.359
  256     256.03        1.000        1.000             0.938   0.360
 1024    1013.96        0.990        0.990             0.968   0.359
```

- Line 3: a seeded random generator, so every run prints the same numbers.
- Lines 6 and 7: 2000 queries of width `d_k`, and for each query 8 keys: shapes `(2000, d_k)` and `(2000, 8, d_k)`. `standard_normal` draws numbers with mean 0 and variance 1, the footnote's assumption.
- Line 8: `np.einsum("nd,nkd->nk", q, k)` is "for each example n and key k, sum over the coordinate d of q[n,d] times k[n,k,d]": 8 dot products per query, shape `(2000, 8)`.
- Lines 10 to 13: the average, over the 2000 queries, of the largest softmax weight among 8 keys. A uniform row gives 1/8 = 0.125; a one-hot row gives 1.
- Lines 15 to 17: one printed line per `d_k`. The column `var(q.k)/d_k` stays near 1 (between 0.987 and 1.028), so the raw variance grows like `d_k`, as the footnote says. The column `var(scaled)` is the same number, as step 7 says it must be: dividing every score by `√d_k` divides the variance by `d_k`. The raw largest weight climbs towards 1 (the softmax becomes nearly one-hot); the scaled largest weight rises from 0.307 at `d_k = 1` to 0.346 at 4, then stays between 0.359 and 0.361 for the tested widths of 16 and above. Fixed score variance does not force the whole score distribution, or its softmax, to be identical across widths.

**Picture.**

![Three panels for the running example, left to right: the 3-by-3 table of scaled scores, the 3-by-3 table of weights with each row summing to 1, and the 3-by-2 output table; every cell is printed with its value.](../../figures/DOC03_attention_by_hand.png)

**Moving picture.** [Scores become attention weights](../../viz/pages/DOC03_attention_weights.html) Build the score and weight grids for the lesson’s three queries and keys of width 2. Compare the value arrows with their weighted average, and see future weights become exactly 0 under the causal mask. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, a query-row slider and switches for scaling and the causal mask, 2 questions to answer before you look, and a Python program that prints the same numbers. Compute the first query’s three dot products by hand first.

Read the three panels from left to right, as equation (1) reads. Left: row i, column j holds the scaled score `q_i·k_j/√2`; darker means larger. Middle: the same table after the row-wise softmax; each row's three numbers add to 1, printed at the end of the row. Right: the outputs; row 3 is `[1, 1]` because its three weights are equal. Conclude: attention is a table of scores, turned row by row into weights, then used to average the value rows.

![Two panels against d_k on a logarithmic axis from 1 to 1024. Left: the variance of the raw dot product rises along the line variance = d_k, while the variance of the scaled dot product stays at 1. Right: the average largest softmax weight over 8 keys rises from about 0.31 towards 1 for raw scores and rises from about 0.31 to 0.35, then stays near 0.36 at the tested widths of 16 and above for scaled scores; a dotted line marks the uniform value 1/8.](../../figures/DOC03_scaling.png)

Look at the left panel first. The horizontal axis is `d_k` (each tick multiplies it by 4), the vertical axis is the measured variance on a logarithmic scale. Circles (raw) lie on the line `variance = d_k`; squares (scaled) stay at 1. The right panel shows the consequence: with raw scores the largest weight approaches 1, which means the softmax is nearly one-hot and, by the Jacobian of section 5, passes almost no gradient. Conclude: the factor `1/√d_k` keeps the score variance near 1 under the footnote's assumptions. The scaled largest weight changes at small widths, then levels off; section 6's variance argument does not prove identical softmax sensitivity at every width.

**By hand, every step: why the backward transposes appear.** Let `O_ic = Σ_j A_ij V_jc`, and let `barO_ic = ∂L/∂O_ic`. Indices i, j and c name a query, a key and a value coordinate.

1. Hold `V` fixed. Only row i depends on `A_ij`, and `∂O_ic/∂A_ij = V_jc`. The chain rule gives `barA_ij = Σ_c barO_ic V_jc`. This is entry `(i,j)` of `barO Vᵀ`: the transpose makes value row j a column.
2. Hold `A` fixed. `∂O_ic/∂V_jc = A_ij`. Sum over the queries that used value j: `barV_jc = Σ_i A_ij barO_ic`. This is entry `(j,c)` of `Aᵀ barO`.
3. Now write one scaled score as `S_ij = Σ_l Q_il K_jl / √d_k`. Differentiating with respect to `Q_il` gives `K_jl/√d_k`. Sum over j: `barQ_il = Σ_j barS_ij K_jl/√d_k`, or `barQ = barS K/√d_k`.
4. Differentiating the same score with respect to `K_jl` gives `Q_il/√d_k`. Sum over i: `barK_jl = Σ_i barS_ij Q_il/√d_k`, or `barK = barSᵀ Q/√d_k`.
5. The transposes follow from the index being summed; shapes check that reasoning. They do not replace the chain rule. DOC03-24 checks these four formulas against finite differences and autograd.

**The backward example of the tutorial, checked by autograd.** The tutorial computes, for `q = [1]`, keys `[0]` and `[ln 3]`, values 2 and 6 and loss `L = O`: `barV = [0.25, 0.75]`, `barq = 0.75·ln 3`, `bark = [−0.75, 0.75]`.

<!-- run:DOC03-10 -->
```python
import math

import torch

q = torch.tensor([[1.0]], dtype=torch.float64, requires_grad=True)
k = torch.tensor([[0.0], [math.log(3.0)]], dtype=torch.float64, requires_grad=True)
v = torch.tensor([[2.0], [6.0]], dtype=torch.float64, requires_grad=True)
weights = torch.softmax(q @ k.T / math.sqrt(1), dim=-1)
O = weights @ v
O.sum().backward()
print("O =", round(O.item(), 6), "  weights =", [round(w, 6) for w in weights[0].tolist()])
print("dO/dv =", [round(x, 6) for x in v.grad[:, 0].tolist()])
print("dO/dq =", round(q.grad.item(), 6), "  0.75 * ln 3 =", round(0.75 * math.log(3.0), 6))
print("dO/dk =", [round(x, 6) for x in k.grad[:, 0].tolist()])
```

<!-- out:DOC03-10 -->
```text
O = 5.0   weights = [0.25, 0.75]
dO/dv = [0.25, 0.75]
dO/dq = 0.823959   0.75 * ln 3 = 0.823959
dO/dk = [-0.75, 0.75]
```

- Lines 5 to 7: the three inputs with `requires_grad=True`, so PyTorch records what is done with them.
- Lines 8 and 9: the forward pass, equation (1) with `d_k = 1`.
- Line 10: `.backward()` runs reverse mode from the scalar `O`. Each `.grad` now holds the derivative of O with respect to that input.
- Lines 11 to 14: the values match the tutorial: weights `[0.25, 0.75]`, `dO/dv = [0.25, 0.75]`, `dO/dq = 0.75·ln 3 ≈ 0.823959`, `dO/dk = [−0.75, 0.75]`.

**Common mistake.** Normalising over the wrong axis: `axis=0` makes each column sum to 1, so each key distributes one unit of weight over the queries. The code runs and the shapes are right.

<!-- run:DOC03-11 -->
```python
import math

import numpy as np

Q = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
K = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
S = Q @ K.T / math.sqrt(2)
for axis in (-1, 0):
    A = np.exp(S - S.max(axis=axis, keepdims=True))
    A /= A.sum(axis=axis, keepdims=True)
    print(f"axis={axis:2d}: row sums {np.round(A.sum(axis=1), 6)}  column sums {np.round(A.sum(axis=0), 6)}")
```

<!-- out:DOC03-11 -->
```text
axis=-1: row sums [1. 1. 1.]  column sums [0.901324 1.049338 1.049338]
axis= 0: row sums [0.802447 0.802447 1.395106]  column sums [1. 1. 1.]
```

How to notice it: print the row sums of the weight table; for attention they must all be 1. The repair is `axis=-1` (or `dim=-1` in PyTorch), the axis of the keys. A second mistake of the same family is dividing by `d_k` instead of `√d_k`: by step 7 above this gives score variance `1/d_k`, so for large `d_k` every row becomes nearly uniform.

**Why a researcher cares.** This function is the core of every Transformer. In `code/transformer.py`, line 57 is equation (1)'s score line, `scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)`, and line 64 is the softmax over `dim=-1`. Research on attention changes exactly these lines: other scale factors, normalising queries and keys before the dot product, or computing the same result in blocks to save memory. Each change needs its own checks of score scale, softmax sensitivity and training. Under the footnote's assumptions, dividing by `√d_k` makes score variance one. The investigation in "Thinking like a researcher" below measures the softmax Jacobian; a claim that learning slows or stalls needs a separate training comparison.

## 7. Causal masking and right shifting solve different dependencies

A **mask** declares which edges are permitted. In decoder self-attention, row i may read key positions j<=i. Define keep_ij=(j<=i). Scores for forbidden edges are negative infinity before softmax, so their weights are exactly zero. An implementation must keep at least one key for every query; an all-forbidden row has no probability distribution. Our lower triangle includes the diagonal, satisfying this condition. Multiplying logits by0 is wrong: zero is a valid finite logit and still gets probability mass.

For length3 the permitted rows are [1,0,0], [1,1,0], [1,1,1]. Suppose all permitted scores are zero. Weights are [1,0,0], [.5,.5,0], [1/3,1/3,1/3]. Future values have no effect on earlier outputs. Zero weights also give zero score derivatives on masked edges in the reverse formula. A padding mask, which would remove artificial batch filler positions, is another kind of mask; this fixed-length recreation has none.

The decoder input for targets[a,b,c] is[BOS,a,b]. At row0 predict a using BOS and source; row1 predict b using BOS,a and source; row2 predict c using BOS,a,b and source. **BOS** is a distinct beginning-of-sequence token; it is an input boundary marker, not an extra reference target here. The diagonal is safe because decoder row i contains the preceding target, not target i.

If input were[a,b,c] instead, diagonal access and the residual route already expose target i at row i. Causal masking would hide future rows while still allowing the answer itself. Right shift removes that same-position leak. Conversely, shift alone with unrestricted attention exposes later decoder rows containing future labels. Both conditions are needed for this teacher-forced parallel computation.

A deliberate control makes the distinction concrete: encode IDs as one-hot vectors and use an identity readout. Unshifted input reproduces all targets without reading source or learning reversal. Shifted input reads the wrong next labels in this constructed example. This is a demonstration of an available leak, not a claim that all unshifted trained models necessarily exploit it.

Training computes all output positions together with reference prefixes. Generation cannot supply future outputs: it starts[BOS], predicts one token, appends it, then predicts another. The absence of recurrence in the layer does not make autoregressive generation simultaneous. Our greedy routine recomputes the encoder and whole prefix each step; efficient implementations can cache memory and past projections, but those caches are not implemented here.

### Step by step: the causal mask and the right shift

This part computes the causal mask by hand on the running example, shows in code that a future value cannot change an earlier output, builds the shifted decoder input, and runs the two classic masking mistakes. The long course treats the mask line by line in [Part 2, L2.5 and L2.12 to L2.14](../../../tutorial/00_transformer_line_by_line_2_attention_and_masks.md) and the shift and teacher forcing in [Part 5, section 5.1](../../../tutorial/00_transformer_line_by_line_5_decoder_and_full_model.md).

**The paper's words.** Section 3.2.3: "We need to prevent leftward information flow in the decoder to preserve the auto-regressive property. We implement this inside of scaled dot-product attention by masking out (setting to −∞) all values in the input of the softmax which correspond to illegal connections." Section 3.1 adds why the mask alone is not enough: "This masking, combined with fact that the output embeddings are offset by one position, ensures that the predictions for position i can depend only on the known outputs at positions less than i."

**Say it aloud.**

- `keep_ij = (j <= i)`. Symbol by symbol: "keep i j is true when j is at most i." By meaning: "query i may read key j only if key j is at position i or earlier."
- "Setting to −∞": "replace each forbidden score by minus infinity before the softmax, so that its exponential is exactly zero."
- "Leftward information flow" is the paper's picture of a sequence written left to right: information must not flow from a later (right) position to an earlier (left) one. Do not read it as "the model reads right to left".
- "Offset by one position" is the right shift: the decoder input for targets `[a, b, c]` is `[BOS, a, b]`.

**How to think about it.**

1. What kind of object is the mask? A table of true/false values with the shape of the score table, `(T, T)` for decoder self-attention. True means "this edge is allowed".
2. Where does it act? On the scores, before the softmax. Not on the weights after the softmax (then the rows would no longer sum to 1) and not on the values.
3. Why −∞ and not 0? Because `e⁰ = 1`: a score of 0 is an ordinary score that still receives weight. Only `e^(−∞) = 0` removes an edge.
4. What must every row keep? At least one allowed key, or the row would be `0/0`. The lower triangle includes the diagonal, so row i always keeps key i.
5. What is the smallest example? Two positions: row 1 keeps only key 1, so its output is exactly `v_1`.
6. What is it not saying? The mask hides later rows; it does not hide the label at the current row. That is the shift's job (the tutorial's section 7 explains the leak).

**By hand, every step.** The running example with the mask for three positions. The scaled scores from section 6 are `[[0.707107, 1.414214, 0], [0.707107, 0, 1.414214], [1.414214, 1.414214, 1.414214]]`.

1. The keep table: row 1 `[T, F, F]`, row 2 `[T, T, F]`, row 3 `[T, T, T]`. (Rule `j <= i`.)
2. Masked scores, row 1: `[0.707107, −∞, −∞]`. (Forbidden entries replaced.)
3. Row 1 exponentials: `[e^0.707107, e^(−∞), e^(−∞)] = [2.028115, 0, 0]`. (The exponential tends to 0 as its input tends to −∞.)
4. Row 1 sum `2.028115`; weights `[1, 0, 0]`.
5. Row 1 output: `1·v_1 + 0·v_2 + 0·v_3 = [1, 0]`. Token 1 sees only itself.
6. Masked scores, row 2: `[0.707107, 0, −∞]`.
7. Row 2 exponentials: `[2.028115, 1, 0]`; sum `3.028115`.
8. Row 2 weights: `2.028115/3.028115 ≈ 0.669762` and `1/3.028115 ≈ 0.330238`, then 0.
9. Row 2 output: `0.669762·[1,0] + 0.330238·[0,1] = [0.669762, 0.330238]`.
10. Row 3 keeps everything, so it is unchanged from section 6: weights `[1/3, 1/3, 1/3]`, output `[1, 1]`.
11. Masked output: `[[1, 0], [0.669762, 0.330238], [1, 1]]`.

Check by a different route: change the third value `v_3 = [2, 2]` to anything, say `[100, −100]`. Rows 1 and 2 give it weight 0, so their outputs cannot change; only row 3 can. The snippet below tests this.

The right shift by hand, for targets `[a, b, c]` and BOS = 0:

1. Decoder input `= [BOS] + targets[:-1] = [BOS, a, b]`. (Prepend BOS; drop the last target.)
2. Row 0 holds BOS and must predict a. Row 1 holds a and must predict b. Row 2 holds b and must predict c.
3. With the mask, row 2 reads rows 0, 1, 2: BOS, a, b. It never reads c, the answer it must predict.

**In Python, line by line.**

<!-- run:DOC03-12 -->
```python
import math

import numpy as np
import torch
import torch.nn.functional as F


def attention(Q, K, V, keep=None):
    S = Q @ K.T / math.sqrt(Q.shape[-1])
    if keep is not None:
        S = np.where(keep, S, -np.inf)
    A = np.exp(S - S.max(axis=-1, keepdims=True))
    A /= A.sum(axis=-1, keepdims=True)
    return A @ V, A


Q = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
K = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
V = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])
keep = np.tril(np.ones((3, 3), dtype=bool))
print("keep:\n", keep)
O, A = attention(Q, K, V, keep)
print("masked weights:\n", np.round(A, 6))
print("masked output:\n", np.round(O, 6))

V_changed = V.copy()
V_changed[2] = [100.0, -100.0]
O2, _ = attention(Q, K, V_changed, keep)
print("rows 1-2 unchanged after editing v_3:", np.array_equal(O[:2], O2[:2]), " row 3 now", O2[2])

q, k, v = (torch.tensor(x)[None] for x in (Q, K, V))
O_torch = F.scaled_dot_product_attention(q, k, v, is_causal=True)[0]
print("largest difference from torch is_causal below 1e-12:", bool(np.abs(O - O_torch.numpy()).max() < 1e-12))

targets = [2, 4, 1]
decoder_input = [0] + targets[:-1]
print("targets", targets, "-> decoder input", decoder_input)
```

<!-- out:DOC03-12 -->
```text
keep:
 [[ True False False]
 [ True  True False]
 [ True  True  True]]
masked weights:
 [[1.       0.       0.      ]
 [0.669762 0.330238 0.      ]
 [0.333333 0.333333 0.333333]]
masked output:
 [[1.       0.      ]
 [0.669762 0.330238]
 [1.       1.      ]]
rows 1-2 unchanged after editing v_3: True  row 3 now [ 33.66666667 -33.        ]
largest difference from torch is_causal below 1e-12: True
targets [2, 4, 1] -> decoder input [0, 2, 4]
```

- Lines 8 to 14: attention with an optional keep table. Line 11 is the paper's "setting to −∞": `np.where(keep, S, -np.inf)` takes S where keep is true and `-inf` elsewhere.
- Line 20: `np.tril` keeps the lower triangle, diagonal included: the rule `j <= i`. The same call builds the mask in `code/transformer.py`, line 256 (`torch.tril`, inside `make_causal_mask`).
- Lines 22 to 24: the weights and outputs match steps 1 to 11.
- Lines 26 to 29: the future test. After editing `v_3`, rows 1 and 2 are bit-for-bit equal (`np.array_equal` is `True`); only row 3 changed.
- Lines 31 to 33: PyTorch's `is_causal=True` builds the same lower-triangular mask; the largest difference is below `1e-12`. On these small float64 arrays the rounding residue is near `1e-16`; `1e-12` allows changes in summation order while remaining far below the visible changes from a wrong mask.
- Lines 35 to 37: the right shift, with BOS = 0.

**Picture.**

![A 3-by-3 grid with query positions as rows and key positions as columns. The lower-left cells, including the diagonal, show the weights 1; 0.670 and 0.330; one third each. The three upper-right cells are hatched grey and labelled minus infinity, weight 0.](../../figures/DOC03_causal_mask.png)

Read the grid row by row. Each row is one query; the columns are the keys it might read. Hatched cells are forbidden: their score was set to −∞ and their weight is 0. The numbers in the open cells are the weights from steps 4, 8 and 10, and each row's open cells add to 1. Conclude: the mask makes row i a distribution over positions 1 to i only, so nothing to the right of the diagonal can reach an earlier output.

**Common mistake.** Two of them. First, multiplying the scores by the mask (forbidden scores become 0, not −∞). Second, a row with no allowed key.

<!-- run:DOC03-13 -->
```python
import math

import numpy as np
import torch

S = np.array([[1.0, 2.0, 0.0], [1.0, 0.0, 2.0], [2.0, 2.0, 2.0]]) / math.sqrt(2)
keep = np.tril(np.ones((3, 3), dtype=bool))

wrong = S * keep
A = np.exp(wrong - wrong.max(axis=-1, keepdims=True))
A /= A.sum(axis=-1, keepdims=True)
print("multiply by mask, row 1 weights:", np.round(A[0], 6))

none_allowed = torch.zeros(1, 3, dtype=torch.bool)
scores = torch.tensor([[0.5, 1.0, 1.5]])
print("all masked with -inf     :", torch.softmax(scores.masked_fill(~none_allowed, float("-inf")), dim=-1))
print("all masked with finfo.min:", torch.softmax(scores.masked_fill(~none_allowed, torch.finfo(scores.dtype).min), dim=-1))
```

<!-- out:DOC03-13 -->
```text
multiply by mask, row 1 weights: [0.50349  0.248255 0.248255]
all masked with -inf     : tensor([[nan, nan, nan]])
all masked with finfo.min: tensor([[0.3333, 0.3333, 0.3333]])
```

In the first case row 1 gives weight about 0.25 to each of the future keys 2 and 3: the score 0 still has exponential 1. How to notice it: the weights above the diagonal must be exactly 0; print them. The repair is `np.where(keep, S, -np.inf)`. In the second case every score is −∞. The unshifted formula is `exp(−∞)/Σ exp(−∞) = 0/0`. In the shifted formula used above, subtracting the maximum already forms `(−∞) − (−∞) = nan`, before division. The call to `torch.softmax` prints `nan`; neither formula defines a probability distribution for this row. `code/transformer.py` (lines 61 to 63) avoids the `nan` by filling with the most negative finite number, `torch.finfo(dtype).min`, which turns an all-masked row into a uniform row; the comment there says so. Neither is right for a row that should read nothing: the repair is to make sure every query keeps at least one key, which is what [model.py](model.py) checks (`every query must keep at least one key`).

**Why a researcher cares.** Every decoder-only language model trains with this mask: all positions are computed in one pass, and the mask makes that pass equal to predicting each token from its prefix. A wrong mask leaks the future, and the symptom is a training loss that falls far too fast and a model that fails at generation, where no future exists. The long course proves the property by experiment in Part 2, L2.14; the tutorial's control (unshifted one-hot inputs that "reproduce all targets without reading source") is the same kind of check, and it is worth running on any new architecture before trusting a low loss.

**Before the next checkpoint.** **Cross-attention** uses decoder rows for queries and the encoder output for keys and values. The Mental model calls that encoder output **memory**. Its key and value derivatives return to the encoder; the query derivatives return to the decoder.

## 8. Multiple heads and their gradients

Project row features into learned query/key/value spaces. For a head h, Q_h=X_query Wq_h, K_h=X_memory Wk_h, V_h=X_memory Wv_h. Each matrix maps D coordinates to K. Compute one attention output per head, concatenate the H outputs, and multiply by Wo of shape(D,D) because H*K=D here.

The code stores each family of H matrices as one(D,D) matrix. Its output is reshaped(B,length,H,K) then transposed(B,H,length,K). Each contiguous block of K projected features belongs to one head. This is a storage convention, not a new mathematical operation. Joining reverses those moves. Reshape does not sum heads; concatenation preserves them as separate coordinates before Wo mixes them.

Hand example: supply hypothetical scalar head outputs2 and6 (or permit only one key in each head to obtain exact endpoint values). Concatenation is[2,6]. With row-vector convention Wo=[[1,1],[1,-1]], the projected output is[sum,difference]=[8,-4]. Finite unmasked softmax over distinct endpoint values would produce interior mixtures rather than selecting the endpoints exactly. A single scalar average cannot simultaneously preserve both selected values. Yet multiple heads may learn redundant behavior; the architecture provides capacity rather than guaranteed diversity.

Backward for Y=CWo: barWo=C^T barY after flattening batch/position axes; barC=barY Wo^T. Split barC into heads, apply the attention derivatives, join each projected derivative. For Q=XWq, barWq=X^T barQ and barX_query=barQ Wq^T. Keys and values both depend on memory, so barX_memory=barK Wk^T+barV Wv^T. In self-attention query and memory are the same original X; add all three paths to its derivative. Failing to add a key/value path can produce plausible forward outputs while training incorrectly.

Checkpoint: in cross-attention, do key and value derivatives belong to decoder memory? No. Both originate from encoder output, so they must return through encoder operations. Query derivatives go through the decoder branch.

### Step by step: multi-head attention as split, attend, join

This part does multi-head attention by hand on a width-4 example with two heads of width 2, reusing section 6's numbers for head 1. Then it checks the result against PyTorch's own `nn.MultiheadAttention`, shows the storage convention (one big matrix, reshaped), and checks the "three paths add" rule for the gradient. The long course treats the same class line by line in [Part 3, sections 3.8 to 3.12](../../../tutorial/00_transformer_line_by_line_3_multi_head_attention.md), and the backward pass through split, merge and the three paths in [Part 9, sections 9.10 and 9.11](../../../tutorial/00_transformer_line_by_line_9_backward_pass_part_2.md).

**The paper's words.** Section 3.2.2:

```text
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
    where head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)
```

with `W_i^Q ∈ ℝ^(d_model × d_k)`, `W_i^K ∈ ℝ^(d_model × d_k)`, `W_i^V ∈ ℝ^(d_model × d_v)`, `W^O ∈ ℝ^(h d_v × d_model)`, and "we employ h = 8 parallel attention layers, or heads. For each of these we use d_k = d_v = d_model/h = 64." The reason given: "Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. With a single attention head, averaging inhibits this."

**Say it aloud.**

- Symbol by symbol: "multi-head of Q, K, V equals the concatenation of head one through head h, times W O; where head i equals attention of Q W i Q, K W i K, V W i V."
- By meaning: "give each head its own three projections, run equation (1) once per head, lay the head outputs side by side, and mix them with one more matrix."
- `W_i^Q ∈ ℝ^(d_model × d_k)`: "W i Q is a real matrix with d model rows and d k columns": it maps a row of width d_model to a row of width d_k.
- Do not say "Concat sums the heads". Concatenation places the head outputs next to each other: two rows of width 2 become one row of width 4. Nothing is added until `W^O`.
- Do not read the superscripts Q, K, V, O as powers. They are labels: "the query matrix of head i".

**How to think about it.**

1. What kind of object is each head? A full attention function (equation (1)) on narrower rows: width `d_k = d_model/h`.
2. What are the three moves? Split: project and cut each row of width D into H pieces of width K. Attend: run equation (1) separately on each piece. Join: put the H outputs side by side (width `H·K = D` again) and multiply by `W^O`.
3. What is fixed and what varies? The sequence positions are the same for every head; what differs is which features of a row a head looks at, through its projections. Each head has its own weight table over positions.
4. What does the cost look like? The paper: "Due to the reduced dimension of each head, the total computational cost is similar to that of single-head attention with full dimensionality." H heads of width D/H do the same number of multiplications in the projections as one head of width D.
5. What would break it? Cutting the projected row in the wrong place (the reshape mistake below), or applying the softmax across heads instead of across keys (the tutorial's Speaking section warns about this).
6. What is it NOT saying? That heads specialise. The tutorial's Mental model: "there is no rule assigning one head grammar and another semantics"; heads may also be redundant.

**By hand, every step.** Three tokens, `D = 4`, `H = 2`, `K = 2`. To keep the arithmetic visible, start from rows that have already been projected (the projections `X W^Q`, `X W^K`, `X W^V` are ordinary matrix products from lesson 023):

```text
Q4 = [[1, 0, 0, 0],    K4 = [[1, 1, 0, 0],    V4 = [[1, 0, 3, 0],
      [0, 1, 0, 0],          [2, 0, 0, 0],          [0, 1, 0, 3],
      [1, 1, 0, 0]]          [0, 2, 0, 0]]          [2, 2, 0, 0]]
```

Split.

1. Head 1 takes columns 0 and 1 of each table: `Q = [[1,0],[0,1],[1,1]]`, `K = [[1,1],[2,0],[0,2]]`, `V = [[1,0],[0,1],[2,2]]`. These are exactly the running example.
2. Head 2 takes columns 2 and 3: `Q₂ = [[0,0],[0,0],[0,0]]`, `K₂ = [[0,0],[0,0],[0,0]]`, `V₂ = [[3,0],[0,3],[0,0]]`.

Attend.

3. Head 1: section 6 already computed it, `[[0.564054, 0.856034], [1.435946, 1.291980], [1, 1]]`.
4. Head 2 scores: every query is `[0,0]`, so every dot product is 0, and every scaled score is `0/√2 = 0`.
5. Head 2 weights: `e⁰ = 1` three times, sum 3, weights `[1/3, 1/3, 1/3]` in every row.
6. Head 2 output: `(1/3)([3,0] + [0,3] + [0,0]) = (1/3)[3,3] = [1, 1]` in every row.
7. The two heads use one set of positions but read them differently: head 1 weights the tokens unevenly, head 2 averages them. One head with one weight table per query could not do both at once; that is the paper's "averaging inhibits this".

Join.

8. Concatenate each row: row 1 `[0.564054, 0.856034, 1, 1]`, row 2 `[1.435946, 1.291980, 1, 1]`, row 3 `[1, 1, 1, 1]`.
9. Mix with `W^O = [[1,0,1,0],[0,1,0,1],[1,0,−1,0],[0,1,0,−1]]` in the row convention `y = c W^O`. Column by column this gives `y = [c₀+c₂, c₁+c₃, c₀−c₂, c₁−c₃]`: head-1 coordinate plus or minus the matching head-2 coordinate.
10. Row 1: `[0.564054+1, 0.856034+1, 0.564054−1, 0.856034−1] = [1.564054, 1.856034, −0.435946, −0.143966]`.
11. Row 2: `[2.435946, 2.291980, 0.435946, 0.291980]`.
12. Row 3: `[2, 2, 0, 0]`.

Check by a different route: `W^O` mixes the heads only after the concatenation, so the head-2 part of every row of `c` is `[1, 1]`; then `y₀ − y₂` must equal `2·c₂ = 2` in every row. Row 1: `1.564054 − (−0.435946) = 2.000000`. Row 3: `2 − 0 = 2`.

**In Python, line by line.** Split, attend, join in NumPy with an explicit loop over heads; then the reshape form used by real code; then PyTorch's `nn.MultiheadAttention` with its weights set so that it must give the same numbers.

**Input condition.** For this equal-width split, `D` and `H` must be positive integers and `H` must divide `D` exactly. Then `Kw = D // H` is the width of every head and `H·Kw = D`.

**A Python term before the snippet.** `lambda X: expression` creates a function that takes `X` and returns the expression's value when called. The assignment gives that function the name `split`. Thus `split = lambda X: X.reshape(T, H, Kw).transpose(1, 0, 2)` performs the same calculation as:

```python
def split(X):
    return X.reshape(T, H, Kw).transpose(1, 0, 2)
```

Say it as "define split to take X and return X reshaped, then transposed." Defining the function does not split an array yet; `split(Q4)` calls it.

<!-- run:DOC03-14 -->
```python
import math

import numpy as np
import torch


def attention(Q, K, V):
    S = Q @ np.swapaxes(K, -1, -2) / math.sqrt(Q.shape[-1])
    A = np.exp(S - S.max(axis=-1, keepdims=True))
    A /= A.sum(axis=-1, keepdims=True)
    return A @ V


Q4 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0]], dtype=float)
K4 = np.array([[1, 1, 0, 0], [2, 0, 0, 0], [0, 2, 0, 0]], dtype=float)
V4 = np.array([[1, 0, 3, 0], [0, 1, 0, 3], [2, 2, 0, 0]], dtype=float)
WO = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, -1, 0], [0, 1, 0, -1]], dtype=float)
H, Kw = 2, 2

heads = []
for h in range(H):
    cols = slice(h * Kw, (h + 1) * Kw)
    out = attention(Q4[:, cols], K4[:, cols], V4[:, cols])
    print(f"head {h + 1} output:", np.round(out, 6).tolist())
    heads.append(out)
C = np.concatenate(heads, axis=-1)
Y = C @ WO
print("joined C:", np.round(C, 6).tolist())
print("Y = C @ WO:\n", np.round(Y, 6))

T = Q4.shape[0]
split = lambda X: X.reshape(T, H, Kw).transpose(1, 0, 2)
heads_at_once = attention(split(Q4), split(K4), split(V4))
C2 = heads_at_once.transpose(1, 0, 2).reshape(T, H * Kw)
print("reshape form equals loop form:", np.allclose(C2, C))

mha = torch.nn.MultiheadAttention(4, 2, bias=False, batch_first=True, dtype=torch.float64)
with torch.no_grad():
    mha.in_proj_weight.copy_(torch.cat([torch.eye(4, dtype=torch.float64)] * 3))
    mha.out_proj.weight.copy_(torch.tensor(WO.T))
Y_torch, _ = mha(*(torch.tensor(x)[None] for x in (Q4, K4, V4)))
print("largest difference from torch nn.MultiheadAttention below 1e-12:", bool(np.abs(Y - Y_torch[0].detach().numpy()).max() < 1e-12))
```

<!-- out:DOC03-14 -->
```text
head 1 output: [[0.564054, 0.856034], [1.435946, 1.29198], [1.0, 1.0]]
head 2 output: [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]]
joined C: [[0.564054, 0.856034, 1.0, 1.0], [1.435946, 1.29198, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]
Y = C @ WO:
 [[ 1.564054  1.856034 -0.435946 -0.143966]
 [ 2.435946  2.29198   0.435946  0.29198 ]
 [ 2.        2.        0.        0.      ]]
reshape form equals loop form: True
largest difference from torch nn.MultiheadAttention below 1e-12: True
```

- Lines 7 to 11: equation (1). `np.swapaxes(K, -1, -2)` transposes the last two axes only, so the same function works for one head `(T, K)` and for all heads at once `(H, T, K)`.
- Line 18: `H` heads of width `Kw` (the tutorial's K; the name `Kw` avoids a clash with the key table).
- Lines 20 to 25: Split and Attend. `slice(h * Kw, (h + 1) * Kw)` is columns 0 to 1 for head 1 and columns 2 to 3 for head 2. Each head's printed output matches steps 3 and 6.
- Lines 26 and 27: Join. `np.concatenate(..., axis=-1)` lays the two `(3, 2)` outputs side by side into `(3, 4)`; `C @ WO` mixes them. The printed `Y` matches steps 10 to 12.
- Lines 31 to 35: the storage convention of real code (and of [model.py](model.py)): reshape each `(T, D)` table to `(T, H, K)`, then move the head axis first, `(H, T, K)`. Attention runs on all heads at once; the inverse moves join them. It equals the loop.
- Lines 37 to 42: PyTorch's module. Its input projection is stored as one `(3D, D)` matrix applied as `x @ Wᵀ`; three stacked identity matrices make the projections do nothing, so the module sees `Q4, K4, V4` as given. Its output layer computes `c @ Wᵀ`, so it receives `WO.T`. It scales by `1/√2` per head, as the paper does. The final comparison uses `1e-12`, well above the roughly `1e-16` rounding residue for these small float64 products and far below changes from a wrong split or projection. It checks agreement on this example, not exact equality on every processor.

**Common mistake.** Reshaping straight to `(H, T, K)` without the transpose. The shapes are right, so nothing fails, but each "head" now holds pieces of different tokens.

<!-- run:DOC03-15 -->
```python
import numpy as np

T, H, Kw = 3, 2, 2
X = np.arange(T * H * Kw).reshape(T, H * Kw)
print("projected rows (token t in row t):\n", X)
right = X.reshape(T, H, Kw).transpose(1, 0, 2)
wrong = X.reshape(H, T, Kw)
print("head 1, right (columns 0-1 of every token):\n", right[0])
print("head 1, wrong:\n", wrong[0])
```

<!-- out:DOC03-15 -->
```text
projected rows (token t in row t):
 [[ 0  1  2  3]
 [ 4  5  6  7]
 [ 8  9 10 11]]
head 1, right (columns 0-1 of every token):
 [[0 1]
 [4 5]
 [8 9]]
head 1, wrong:
 [[0 1]
 [2 3]
 [4 5]]
```

`X` holds the numbers 0 to 11 so that every entry shows where it came from. The right split gives head 1 the rows `[0 1]`, `[4 5]`, `[8 9]`: columns 0 and 1 of tokens 1, 2, 3. The wrong one gives head 1 the rows `[0 1]`, `[2 3]`, `[4 5]`: all of token 1 and half of token 2, presented as three tokens. How to notice it: build `X` from `np.arange` as here and print one head. The repair is reshape to `(T, H, K)` first, then transpose; `code/transformer.py` line 98 does `x.view(B, T, self.h, self.d_k).transpose(1, 2)` for the same reason.

**The gradient: three paths add.** In self-attention the same rows X are projected into queries, keys and values. The tutorial's rule: `barX = barQ Wqᵀ + barK Wkᵀ + barV Wvᵀ` (plus the residual route, section 9). PyTorch's autograd computes the derivative of the whole function at once, so it is an independent check of that sum.

<!-- run:DOC03-16 -->
```python
import math

import torch

torch.manual_seed(0)
X = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
Wq, Wk, Wv = (torch.randn(4, 4, dtype=torch.float64) for _ in range(3))


def attend(Q, K, V):
    return torch.softmax(Q @ K.T / math.sqrt(Q.shape[-1]), dim=-1) @ V


attend(X @ Wq, X @ Wk, X @ Wv).sum().backward()
whole = X.grad.clone()

Q, K, V = (Xd.detach().requires_grad_(True) for Xd in (X @ Wq, X @ Wk, X @ Wv))
attend(Q, K, V).sum().backward()
three_paths = Q.grad @ Wq.T + K.grad @ Wk.T + V.grad @ Wv.T
print("autograd dL/dX row 1  :", [round(x, 6) for x in whole[0].tolist()])
print("sum of three paths    :", [round(x, 6) for x in three_paths[0].tolist()])
print("largest difference below 1e-12:", bool((whole - three_paths).abs().max() < 1e-12))
print("query path alone, row 1:", [round(x, 6) for x in (Q.grad @ Wq.T)[0].tolist()])
```

<!-- out:DOC03-16 -->
```text
autograd dL/dX row 1  : [2.831176, -1.846061, -0.249499, -3.845744]
sum of three paths    : [2.831176, -1.846061, -0.249499, -3.845744]
largest difference below 1e-12: True
query path alone, row 1: [1.064154, -0.199485, 0.493608, 0.138959]
```

- Lines 5 to 7: a seeded random input of shape `(3, 4)` and three projection matrices (one head of width 4, to keep the check short).
- Lines 14 and 15: autograd differentiates the whole self-attention, `L = sum of all outputs`, with respect to X.
- Lines 17 to 19: treat Q, K, V as separate leaves (`detach().requires_grad_(True)`), get `barQ`, `barK`, `barV`, and send each back through its own projection: `barQ Wqᵀ` and so on. Their sum equals the whole derivative to rounding; the query path alone does not. Dropping a path is the tutorial's "plausible forward outputs while training incorrectly". The final difference comparison uses `1e-12`: the retained paths disagree only near `1e-16` from adding small float64 terms in a different order, while the printed query-only derivative differs in its leading digits.

**Picture.**

![A diagram of split, attend, join. On the left a 3-by-4 table of projected rows with columns 0 and 1 shaded blue and labelled head 1, columns 2 and 3 hatched orange and labelled head 2. Arrows lead to two separate 3-by-2 attention outputs with their numbers, then to the joined 3-by-4 table, then through W O to the final 3-by-4 output.](../../figures/DOC03_multihead.png)

Follow the arrows from left to right. The first table is `V4`: its blue columns go to head 1 and its hatched columns to head 2 (the same cut applies to `Q4` and `K4`). The two middle tables are the head outputs from steps 3 and 6; head 2 is `[1, 1]` in every row because it averages. The joined table places them side by side, and the last table is `C W^O`. Conclude: the heads never mix until `W^O`; before that, each head is a separate attention over the same positions.

**Why a researcher cares.** Interpretability research studies heads one at a time, and that is only meaningful if you know exactly which columns of the projection belong to which head: the reshape convention above. Efficiency research changes the head layout (for example, several query heads sharing one key and value head to shrink the memory used during generation); each such change is a different split, and the "three paths add" check is how you verify a hand-written backward pass for it. In `code/transformer.py` the class is `MultiHeadAttention`, lines 75 to 109.

## 9. Residual connections, population variance, and post-normalization

A **residual** block adds an input x to a transformed version f(x): r=x+f(x). It supplies a direct route for both values and derivatives. Residual does not mean the transformation is small or identity; the learned output may be large. With incoming barr, barx=barr+J_f^T barr, where J_f is the Jacobian matrix of f's output coordinates with respect to its input coordinates, so derivatives from the direct and transformed routes accumulate. A residual addition requires equal shapes; widthD is maintained throughout.

The original placement taught here is `y=LayerNorm(x+f(x))`, called **post-normalization**. Normalization occurs after addition. `x+f(LayerNorm(x))`, often called a pre-normalization arrangement, is a different computational graph and has a different reverse pass. We do not silently substitute it.

For one row of widthD, define mu=(sum_l r_l)/D, c_l=r_l-mu, variance v=(sum_l c_l²)/D, inverse standard deviation a=1/sqrt(v+epsilon), n_l=c_l*a, and output y_l=gamma_l*n_l+beta_l. Gamma is learned gain, beta learned bias; both have shape(D), shared across batch/position rows within that normalization block. Epsilon>0 keeps the denominator positive for constant rows.

The variance is the **population** coordinate mean, dividing byD, not the sample estimator withD-1. We are normalizing one feature row, not estimating a population from sampled people. Layer normalization couples features within a position; it does not mix examples or positions. The block's gain and bias do not make every output row zero mean or unit variance. Even normalized n has variance v/(v+epsilon), slightly below1 when v>0.

Hand example: r=[1,3],mu2,c=[-1,1],v1. With epsilon=.25, n=[-1/sqrt1.25,1/sqrt1.25]≈[-.894427,.894427]. With gamma=[2,1],beta=[.5,-.5],y≈[-1.288854,.394427]. A constant row[7,7] has normalized[0,0] and output beta, not a divide-by-zero failure.

Derivation of the reverse formula: let u_l=bary_l*gamma_l. Gain derivative is sum over rows of bary_l*n_l; bias derivative is sum over rows of bary_l. Holding one row, normalization backward is

`barr_l=a * (u_l - mean(u) - n_l*mean(u*n))`.

To see its source, dn=a dc+c da, da=-(1/2)(v+epsilon)^(-3/2)dv, dv=(2/D)sum c_l dc_l. Substitute n=a*c, then account for dc=dr-mean(dr). The resulting mean-removal projects away the uniform shift direction; the remaining term accounts for the variance denominator. Epsilon does not invalidate this formula: its constant derivative is zero, and its presence in a controls the actual magnitude. Do not replace n by an assumed exactly unit-variance row while deriving it.

For r=[1,3],epsilon.25,gamma=[1,1], incoming[1,0],a≈.894427,n≈[-.894427,.894427]. mean(u)=.5,mean(u*n)≈-.447214. The derivative is[.0894427,-.0894427]. With epsilon0 the two-coordinate normalized output is locally constant away from equal inputs, so this particular derivative would be zero; a small positive epsilon changes that fact. Our code uses epsilon1e-5, not.25; this hand setting makes the dependence visible.

### Step by step: the residual-and-normalise wrapper

This part slows down the wrapper the paper puts around every sub-layer, `LayerNorm(x + Sublayer(x))`: the residual sum, the five steps of layer normalisation by hand on a width-4 row, the comparison with PyTorch's `nn.LayerNorm`, the difference between post-normalisation and pre-normalisation on the same numbers, and the backward example checked by autograd. The long course treats it line by line in [Part 4, sections 4.7 to 4.12](../../../tutorial/00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md) and derives the backward pass in [Part 9, sections 9.3 to 9.5](../../../tutorial/00_transformer_line_by_line_9_backward_pass_part_2.md).

**The paper's words.** Section 3.1: "We employ a residual connection [11] around each of the two sub-layers, followed by layer normalization [1]. That is, the output of each sub-layer is LayerNorm(x + Sublayer(x)), where Sublayer(x) is the function implemented by the sub-layer itself." Reference [11] is He et al., "Deep Residual Learning for Image Recognition"; reference [1] is Ba, Kiros and Hinton, "Layer Normalization". Section 5.4 adds that dropout is applied "to the output of each sub-layer, before it is added to the sub-layer input and normalized"; the recreation here omits dropout.

**Say it aloud.**

- `y = LayerNorm(x + f(x))`. Symbol by symbol: "y equals layer norm of x plus f of x." By meaning: "keep the input, add what the sub-layer computed from it, then subtract each row's mean, divide by the square root of the quantity variance plus epsilon, and apply a learned gain and shift."
- `mu = (sum_l r_l)/D`: "mu is the sum over l of r sub l, divided by D": the average of the row's D numbers.
- `v = (sum_l c_l²)/D`: "v is the average of the squared centred values": the population variance of the row.
- `n_l = c_l / sqrt(v + epsilon)`: "n sub l is c sub l divided by the square root of the quantity v plus epsilon."
- `y_l = gamma_l n_l + beta_l`: "y sub l is gamma sub l times n sub l, plus beta sub l."
- Do not say "the residual is the error". In this paper "residual connection" means the added copy of the input, `x + f(x)`; it has nothing to do with the residual `y − ŷ` of a regression.

**How to think about it.**

1. What kind of object is LayerNorm? A function from one row of D numbers to one row of D numbers, applied to each position separately. It has 2D learned numbers: gamma and beta.
2. What does it average over? The D features of one row. Not over the batch, not over positions (the tutorial: "it does not mix examples or positions").
3. What is fixed and what varies? Within one row, mu and v are fixed numbers; every coordinate is shifted by the same mu and divided by the same `sqrt(v + epsilon)`.
4. What would break it? A constant row has `v = 0`; without epsilon the division is `0/0`. Using the sample variance (divide by D − 1) gives different numbers from the paper's and PyTorch's convention.
5. What is the smallest example? Width 2: `r = [1, 3]`, the tutorial's example.
6. What is it NOT saying? That the output has mean 0 and variance 1: gamma and beta change that, and even before them the variance is `v/(v + epsilon)`, slightly below 1.

**By hand, every step.** Width `D = 4`, `epsilon = 0.00001` (the value PyTorch uses by default, and model.py's `1e-5`), `gamma = [1,1,1,1]`, `beta = [0,0,0,0]`. Let the input row be `x = [1, −1, 2, 0]` and let the sub-layer be the linear map `f(u) = u W` with

```text
W = [[1, 1, 0, 0],
     [0, 0, 0, 0],
     [0, 0, 0, 1],
     [0, 0, 0, 0]]
```

1. `f(x) = 1·[1,1,0,0] + (−1)·[0,0,0,0] + 2·[0,0,0,1] + 0·[0,0,0,0] = [1, 1, 0, 2]`. (A row times a matrix is the combination of the matrix's rows with the row's entries as coefficients.)
2. Residual sum: `r = x + f(x) = [1+1, −1+1, 2+0, 0+2] = [2, 0, 2, 2]`. (Coordinatewise addition; both have width 4.)
3. Mean: `mu = (2 + 0 + 2 + 2)/4 = 6/4 = 1.5`.
4. Centre: `c = r − mu = [0.5, −1.5, 0.5, 0.5]`. Check: `0.5 − 1.5 + 0.5 + 0.5 = 0`.
5. Squares: `[0.25, 2.25, 0.25, 0.25]`; sum `3`; population variance `v = 3/4 = 0.75`. (Divide by D = 4, not by D − 1 = 3.)
6. `v + epsilon = 0.75001`; `sqrt(0.75001) ≈ 0.866031`; `a = 1/sqrt(0.75001) ≈ 1.154693` (keep the unrounded square root until the last step).
7. Normalise: `n = c·a ≈ [0.5·1.154693, −1.5·1.154693, 0.5·1.154693, 0.5·1.154693] ≈ [0.577346, −1.732039, 0.577346, 0.577346]`.
8. Gain and bias: `y = 1·n + 0 = n`.
9. Check by a different route: without epsilon, `a` would be `1/sqrt(3/4) = 2/√3`, and `0.5·2/√3 = 1/√3 ≈ 0.577350`. Epsilon moves the fifth decimal place only. And the mean of n is 0 (it is a multiple of c), while the mean of `n²` is `v/(v+epsilon) = 0.75/0.75001 ≈ 0.999987`.

Post-normalisation versus pre-normalisation on the same numbers. The paper's order is `LayerNorm(x + f(x))`. The order many later models use is `x + f(LayerNorm(x))`.

10. Post-norm output: `[0.577346, −1.732039, 0.577346, 0.577346]` (steps 1 to 8).
11. Pre-norm: first `LayerNorm(x)`. Mean of x: `(1 − 1 + 2 + 0)/4 = 0.5`; centred `[0.5, −1.5, 1.5, −0.5]`; squares sum `0.25 + 2.25 + 2.25 + 0.25 = 5`; variance `1.25`; `a = 1/sqrt(1.25001) ≈ 0.8944236`; normalised `≈ [0.447212, −1.341635, 1.341635, −0.447212]`.
12. `f` of that: `0.447212·[1,1,0,0] + 1.341635·[0,0,0,1] = [0.447212, 0.447212, 0, 1.341635]`.
13. Add the untouched x: `[1.447212, −0.552788, 2, 1.341635]`.
14. The two orders give different rows from the same x and f: they are different functions, as the tutorial says ("a different computational graph").

**In Python, line by line.**

<!-- run:DOC03-17 -->
```python
import numpy as np
import torch

x = np.array([1.0, -1.0, 2.0, 0.0])
W = np.array([[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0]], dtype=float)
eps = 1e-5


def layer_norm(r, gamma=1.0, beta=0.0, eps=eps):
    mu = r.mean()
    c = r - mu
    v = (c * c).mean()
    a = 1.0 / np.sqrt(v + eps)
    return gamma * c * a + beta, mu, c, v, a


r = x + x @ W
y, mu, c, v, a = layer_norm(r)
print("f(x) =", x @ W, " r =", r)
print("mu =", mu, " c =", c, " v =", v, " a =", round(a, 6))
print("post-norm y   =", np.round(y, 6))
print("mean(y) =", round(abs(y.mean()), 12), " mean(y^2) =", round((y * y).mean(), 6))

ln = torch.nn.LayerNorm(4, eps=eps, dtype=torch.float64)
print("torch LayerNorm =", np.round(ln(torch.tensor(r)).detach().numpy(), 6))

pre = x + layer_norm(x)[0] @ W
print("pre-norm x + f(LN(x)) =", np.round(pre, 6))

# the tutorial's backward example: r=[1,3], eps=0.25, incoming derivative [1,0]
rt = torch.tensor([1.0, 3.0], dtype=torch.float64, requires_grad=True)
out = torch.nn.functional.layer_norm(rt, (2,), eps=0.25)
(out * torch.tensor([1.0, 0.0], dtype=torch.float64)).sum().backward()
print("autograd dL/dr =", [round(g, 7) for g in rt.grad.tolist()])
# Positive epsilon leaves a dependence on the scale of the input.
for row in (np.array([1.0, 3.0]), np.array([2.0, 6.0])):
    n = layer_norm(row, eps=0.25)[0]
    print("row", row.tolist(), "normalised variance:", round(float(np.var(n)), 6))
```

<!-- out:DOC03-17 -->
```text
f(x) = [1. 1. 0. 2.]  r = [2. 0. 2. 2.]
mu = 1.5  c = [ 0.5 -1.5  0.5  0.5]  v = 0.75  a = 1.154693
post-norm y   = [ 0.577346 -1.732039  0.577346  0.577346]
mean(y) = 0.0  mean(y^2) = 0.999987
torch LayerNorm = [ 0.577346 -1.732039  0.577346  0.577346]
pre-norm x + f(LN(x)) = [ 1.447212 -0.552788  2.        1.341635]
autograd dL/dr = [0.0894427, -0.0894427]
row [1.0, 3.0] normalised variance: 0.8
row [2.0, 6.0] normalised variance: 0.941176
```

- Lines 9 to 14: layer normalisation exactly as the tutorial defines it, returning the intermediate values too. `(c * c).mean()` divides by D: the population variance.
- Line 17: the residual sum `x + f(x)`; `x @ W` is step 1.
- Lines 18 to 22: steps 2 to 9. The mean of y prints as 0 (its absolute value is rounded to 12 decimals to hide a rounding residue near `10⁻¹⁷`) and the mean of `y²` as 0.999987.
- Lines 24 and 25: PyTorch's `nn.LayerNorm(4, eps=1e-5)`. Its gain starts at 1 and its bias at 0, so it must print the same row. It does.
- Lines 27 and 28: pre-norm, steps 11 to 13.
- Lines 31 to 34: the tutorial's backward example (`r = [1, 3]`, epsilon 0.25, incoming derivative `[1, 0]`) through PyTorch's autograd. It prints the tutorial's `[0.0894427, −0.0894427]`.

**By hand, every step: complete the LayerNorm backward derivation.** Work with one row of width D and positive epsilon. The incoming derivative after the gain is `u_l = bary_l gamma_l`. Hold epsilon and the parameters fixed while differentiating the row.

1. From `n_l = a c_l`, the product rule gives `dn_l = a dc_l + c_l da`.
2. Since `a = (v + epsilon)^(−1/2)`, `da = −(1/2)a³ dv`. Since `v = Σ_k c_k²/D`, `dv = (2/D)Σ_k c_k dc_k`.
3. Substitute the second differential into the first: `da = −(a³/D)Σ_k c_k dc_k`. Use `c_k = n_k/a` to get `da = −(a²/D)Σ_k n_k dc_k`.
4. Start the loss differential: `dL = Σ_l u_l dn_l = a Σ_l u_l dc_l + (Σ_l u_l c_l) da`.
5. Substitute `c_l = n_l/a` and step 3: `dL = a Σ_k u_k dc_k − (a/D)(Σ_l u_l n_l)(Σ_k n_k dc_k)`.
6. Write `m = mean(u*n) = Σ_l u_l n_l/D`. Then `dL = a Σ_k (u_k − n_k m) dc_k`.
7. Centering gives `dc_k = dr_k − mean(dr)`. Substitution yields `dL = a Σ_k (u_k − n_k m) dr_k − a mean(dr) Σ_k (u_k − n_k m)`.
8. By the definition of centering, `Σ_k c_k = 0`, hence `Σ_k n_k = a Σ_k c_k = 0`. The last sum in step 7 is therefore `Σ_k u_k = D mean(u)`.
9. Since `D mean(dr) = Σ_k dr_k`, regroup to get `dL = a Σ_k [u_k − mean(u) − n_k mean(u*n)] dr_k`. The coefficient of `dr_k` is `barr_k`. This proves the formula without assuming that n has variance exactly 1.
10. Check the two-coordinate example: `a = 2/√5`, `n = [−2/√5, 2/√5]`, `u = [1,0]`, `mean(u) = 1/2`, `mean(u*n) = −1/√5`. The bracket is `[1/10, −1/10]`, so `barr = [1/(5√5), −1/(5√5)] ≈ [0.0894427, −0.0894427]`, as DOC03-17 prints.

**Picture.**

![Five small bar charts in a row for the width-4 example: x = (1, −1, 2, 0); f(x) = (1, 1, 0, 2); r = x + f(x) = (2, 0, 2, 2) with a dashed line at its mean 1.5; centred c = (0.5, −1.5, 0.5, 0.5); normalised n ≈ (0.577, −1.732, 0.577, 0.577) with dashed lines at plus and minus one. Every bar carries its value.](../../figures/DOC03_layernorm.png)

Read the panels from left to right; the horizontal axis in each is the feature index 0 to 3 and the vertical axis is the value. The third panel is the residual sum, with its mean drawn dashed at 1.5. The fourth panel is the same row slid down by 1.5, so its bars balance around 0. The fifth panel is the fourth divided by `sqrt(0.75 + ε) ≈ 0.866`: the shape is unchanged, only the scale. Conclude: layer normalisation keeps the pattern of a row (which features are above or below its own mean, and by how much relative to each other) and removes a common shift while rescaling its centred values. Positive epsilon leaves a dependence on the input scale: for `r = [1, 3]` and `epsilon = 0.25`, the normalised variance is `1/(1 + 0.25) = 4/5 = 0.8`; doubling r gives `[2, 6]` and variance `4/(4 + 0.25) = 16/17 ≈ 0.941176` (six decimal places). DOC03-17 prints both. Exact invariance to positive rescaling holds only with epsilon zero and nonzero row variance, before gain and bias.

**Common mistake.** Using the sample variance. NumPy's `np.var` divides by D by default, but `torch.var` divides by D − 1 by default, and a hand-written normalisation that calls it disagrees with `nn.LayerNorm`.

<!-- run:DOC03-18 -->
```python
import numpy as np
import torch

r = np.array([2.0, 0.0, 2.0, 2.0])
print("np.var(r)           =", np.var(r), "  (divides by D)")
print("np.var(r, ddof=1)   =", np.var(r, ddof=1), "  (divides by D-1)")
rt = torch.tensor(r)
print("torch.var(r)        =", torch.var(rt).item(), "  (default divides by D-1)")
wrong = (rt - rt.mean()) / torch.sqrt(torch.var(rt) + 1e-5)
right = torch.nn.functional.layer_norm(rt, (4,), eps=1e-5)
print("normalised with torch.var:", np.round(wrong.numpy(), 6))
print("nn.functional.layer_norm :", np.round(right.numpy(), 6))
```

<!-- out:DOC03-18 -->
```text
np.var(r)           = 0.75   (divides by D)
np.var(r, ddof=1)   = 1.0   (divides by D-1)
torch.var(r)        = 1.0   (default divides by D-1)
normalised with torch.var: [ 0.499998 -1.499993  0.499998  0.499998]
nn.functional.layer_norm : [ 0.577346 -1.732039  0.577346  0.577346]
```

The wrong version prints `0.499998` (0.5 apart from epsilon) where the paper's convention gives `0.577346`: each nonzero coordinate is multiplied by `sqrt((0.75 + epsilon)/(1 + epsilon)) ≈ 0.866027` (six decimal places, with `epsilon = 1e-5`). The factor is exactly `sqrt(3/4)` only when epsilon is zero. How to notice it: compare one row against `nn.LayerNorm` or against the hand steps. The repair is `torch.var(rt, correction=0)` or the explicit mean of squares, as in the PyTorch documentation, which says the layer uses "the biased estimator, equivalent to torch.var(input, correction=0)".

**Why a researcher cares.** The residual route contributes the identity term: `barx = barr + J_fᵀ barr`. If `J_f` is zero, the direct contribution survives, but another contribution can cancel it. For example, `f(x) = −x` gives `J_f = −I` and `barx = barr − barr = 0`, even for `barr = [1,2]`. In this post-norm block, `barr` has already passed through the LayerNorm Jacobian. A residual connection supplies a route for derivatives; it does not guarantee a lower bound on their size. The placement of the normalisation is a research result in itself: `code/transformer.py` implements both orders (class `SublayerConnection`, lines 129 to 143, with a `pre_norm` switch), and the long course's Part 4, section 4.11, describes what later work found about training stability of the two. When you read a model card that says "pre-LN", you now know it is the function in step 13, not step 10.

## 10. Positionwise feed-forward transformation

A **feed-forward network** computes through a finite directed chain, without updating a recurrent state. Here each position uses the same two affine maps and a rectified linear unit:

`U=XW1+b1; R=max(U,0); Y=RW2+b2`.

W1 has shape(D,F),b1(F),W2(F,D),b2(D). Bias vectors broadcast across every row. ReLU, the **rectified linear unit**, keeps positive numbers and replaces nonpositive ones by0. At exactly zero it is not differentiable; our backward convention sets derivative0. Finite differences must avoid crossing that kink if they are intended to check one smooth local derivative.

This block mixes feature coordinates within each position, not information across positions. Attention handles cross-position dependence. Parameters are shared across positions but differ between encoder and decoder blocks. If attention were removed, a feed-forward layer alone would not read another source row.

Hand example: x=[1,-2],W1=[[1,0],[0,1]],b1=[0,1] gives U=[1,-1],R=[1,0]. Let W2=[[2,3],[4,5]],b2=[.5,-.5]. Output[2.5,2.5]. For loss L=y0+y1, barY=[1,1], barR=[5,9],barU=[5,0],barx=[5,0]. The inactive second hidden unit sends zero derivative locally. Weight derivatives still require the outer products: barW2=R^T barY and barW1=x^T barU. Shared biases sum the derivative over all rows rather than averaging again.

### Step by step: equation (2), the position-wise feed-forward network

This part slows down equation (2) on two positions at once, proves "position-wise" by a swap test, counts the paper's parameters for this block, and matches the result in PyTorch. The long course treats the same block line by line in [Part 4, sections 4.1 to 4.6](../../../tutorial/00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md), and its backward pass in [Part 8, sections 8.10 to 8.12](../../../tutorial/00_transformer_line_by_line_8_backward_pass_part_1.md).

**The paper's words.** Section 3.3: each layer "contains a fully connected feed-forward network, which is applied to each position separately and identically. This consists of two linear transformations with a ReLU activation in between."

```text
FFN(x) = max(0, x W1 + b1) W2 + b2        (2)
```

"The dimensionality of input and output is d_model = 512, and the inner-layer has dimensionality d_ff = 2048."

**Say it aloud.**

- Symbol by symbol: "F F N of x equals the maximum of zero and x W one plus b one, times W two, plus b two."
- By meaning: "widen the row with one affine map, set the negative entries to zero, and narrow it back with a second affine map."
- `max(0, ·)` is applied to each entry separately: "the larger of zero and that entry". Do not read it as "the largest entry of the row".
- "Position-wise": "the same two maps, with the same numbers, are applied to each position's row on its own; rows never exchange information here."

**How to think about it.**

1. What kind of object is FFN? A function from one row of width D to one row of width D, with a hidden row of width F in between. On a table of T rows it acts on each row.
2. What are the shapes? `W1: (D, F)`, `b1: (F,)`, `W2: (F, D)`, `b2: (D,)`. The paper: D = 512, F = 2048.
3. What varies across positions? Only the input row. The weights are shared across positions and differ between layers ("they use different parameters from layer to layer").
4. What would break it? Removing the ReLU: two affine maps in a row are one affine map (the long course's section 4.4 demonstrates it). Transposing a weight matrix by mistake (the Common mistake below).
5. What is it NOT saying? That this block reads other positions. Only attention does that.

**By hand, every step.** Use the tutorial's weights, `W1 = [[1,0],[0,1]]`, `b1 = [0,1]`, `W2 = [[2,3],[4,5]]`, `b2 = [0.5,−0.5]`, and two positions, `X = [[1,−2],[3,1]]`.

1. Row 1: `x W1 = [1,−2]` (W1 is the identity). Add b1: `U = [1, −1]`.
2. ReLU: `R = [max(0,1), max(0,−1)] = [1, 0]`.
3. `R W2 = 1·[2,3] + 0·[4,5] = [2, 3]`. Add b2: `[2.5, 2.5]`. (The tutorial's answer.)
4. Row 2: `x W1 = [3, 1]`; add b1: `U = [3, 2]`.
5. ReLU: `R = [3, 2]` (both positive, unchanged).
6. `R W2 = 3·[2,3] + 2·[4,5] = [6,9] + [8,10] = [14, 19]`. Add b2: `[14.5, 18.5]`.
7. Output table: `[[2.5, 2.5], [14.5, 18.5]]`.
8. Check by the position-wise property: swap the two input rows. Each row goes through the same maps on its own, so the outputs must swap too: `[[14.5, 18.5], [2.5, 2.5]]`.

Parameter count of one FFN block in the paper's base model:

9. `W1`: `512 × 2048 = 1,048,576`. `b1`: `2048`.
10. `W2`: `2048 × 512 = 1,048,576`. `b2`: `512`.
11. Total: `1,048,576 + 2048 + 1,048,576 + 512 = 2,099,712` numbers per layer.

**In Python, line by line.**

<!-- run:DOC03-19 -->
```python
import numpy as np
import torch

X = np.array([[1.0, -2.0], [3.0, 1.0]])
W1 = np.array([[1.0, 0.0], [0.0, 1.0]])
b1 = np.array([0.0, 1.0])
W2 = np.array([[2.0, 3.0], [4.0, 5.0]])
b2 = np.array([0.5, -0.5])


def ffn(X):
    U = X @ W1 + b1
    R = np.maximum(U, 0.0)
    return R @ W2 + b2, U, R


Y, U, R = ffn(X)
print("U =", U.tolist(), " R =", R.tolist())
print("Y =", Y.tolist())
print("swap rows -> outputs swap:", np.array_equal(ffn(X[::-1])[0], Y[::-1]))
print("row by row equals all at once:", np.array_equal(np.vstack([ffn(X[i:i + 1])[0] for i in range(2)]), Y))

lin1, lin2 = torch.nn.Linear(2, 2, dtype=torch.float64), torch.nn.Linear(2, 2, dtype=torch.float64)
with torch.no_grad():
    lin1.weight.copy_(torch.tensor(W1.T)); lin1.bias.copy_(torch.tensor(b1))
    lin2.weight.copy_(torch.tensor(W2.T)); lin2.bias.copy_(torch.tensor(b2))
print("torch:", lin2(torch.relu(lin1(torch.tensor(X)))).tolist())
D, F = 512, 2048
print("paper FFN parameters per layer:", D * F + F + F * D + D)
```

<!-- out:DOC03-19 -->
```text
U = [[1.0, -1.0], [3.0, 2.0]]  R = [[1.0, 0.0], [3.0, 2.0]]
Y = [[2.5, 2.5], [14.5, 18.5]]
swap rows -> outputs swap: True
row by row equals all at once: True
torch: [[2.5, 2.5], [14.5, 18.5]]
paper FFN parameters per layer: 2099712
```

- Lines 11 to 14: equation (2) in the row convention. `np.maximum(U, 0.0)` compares each entry with 0 separately; it is not `np.max`, which would return the single largest entry.
- Lines 17 to 19: steps 1 to 7.
- Line 20: `X[::-1]` reverses the order of the rows. The outputs come back reversed: the position-wise property of step 8.
- Line 21: feeding each row alone (`X[i:i + 1]` keeps the table shape `(1, 2)`) and stacking the results gives the same table.
- Lines 23 to 27: PyTorch's `nn.Linear` stores its weight as `(out, in)` and computes `x @ weightᵀ + bias`, so it receives `W1.T` and `W2.T`. Same output.
- Lines 28 and 29: step 11.

**Common mistake.** Copying a `(D, F)` matrix into `nn.Linear(D, F).weight`, whose shape is `(F, D)`. When D ≠ F the copy fails loudly; when D = F (as in this tiny example) it silently computes with the transpose.

<!-- run:DOC03-20 -->
```python
import numpy as np
import torch

lin = torch.nn.Linear(2, 3, dtype=torch.float64)
W = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print("nn.Linear(2, 3).weight shape:", tuple(lin.weight.shape), " W shape:", W.shape)
try:
    with torch.no_grad():
        lin.weight.copy_(torch.tensor(W))
except RuntimeError as e:
    print(type(e).__name__ + ":", str(e).splitlines()[0])

square = torch.nn.Linear(2, 2, bias=False, dtype=torch.float64)
W2 = np.array([[2.0, 3.0], [4.0, 5.0]])
with torch.no_grad():
    square.weight.copy_(torch.tensor(W2))
x = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
print("x @ W2 by hand:", (x.numpy() @ W2).tolist(), "  nn.Linear without transposing:", square(x).tolist())
```

<!-- out:DOC03-20 -->
```text
nn.Linear(2, 3).weight shape: (3, 2)  W shape: (2, 3)
RuntimeError: The size of tensor a (2) must match the size of tensor b (3) at non-singleton dimension 1
x @ W2 by hand: [[2.0, 3.0]]   nn.Linear without transposing: [[2.0, 4.0]]
```

The first case raises a `RuntimeError` that names the two sizes that disagree (2 and 3). The second runs and returns `[2, 4]` where `x W2` is `[2, 3]`: the first column of W2 instead of its first row. How to notice it: test one input whose answer you know by hand (a unit row like `[1, 0]` picks out one row of the matrix). The repair is to copy the transpose, as in DOC03-19.

**Why a researcher cares.** With `F = 4D`, the two FFN matrices hold `8D²` numbers per layer, against `4D²` for the four attention projections: in the paper's base model the FFN holds about two thirds of each encoder layer's matrix weights, `8D²/(4D² + 8D²) = 2/3`. A decoder layer has two attention blocks, so its share is `8D²/(8D² + 8D²) = 1/2`. Including biases and LayerNorm parameters under Problem 6's convention gives `2,099,712/3,152,384 ≈ 66.607%` for an encoder layer and `2,099,712/4,204,032 ≈ 49.945%` for a decoder layer. Work on model capacity and efficiency (mixtures of experts, which replace one FFN by several and choose among them per token; pruning; low-rank adapters) concentrates on this block. In `code/transformer.py` it is `PositionwiseFeedForward`, lines 113 to 123.

**Before the full graph.** Section 11 abbreviates the three-input notation as `MultiHead(query_rows, memory_rows)`: the second argument supplies both keys and values before their separate projections. Thus `MultiHead(D1, M)` means the three-input `MultiHead(D1, M, M)`. Each call has its own projection weights. `MaskedMultiHead(D0, D0)` uses D0 for all three inputs and applies the causal mask.

## 11. The complete encoder–decoder path

Here is the whole one-layer graph. LN1,LN2,... denote separate gain/bias parameters, not repeated reuse of one normalization object.

`E0 = sqrt(D)*source_embedding[source] + PE_source`

`E1 = LN_e1(E0 + MultiHead(E0,E0))`

`M  = LN_e2(E1 + FFN_e(E1))`

`D0 = sqrt(D)*target_embedding[shifted_targets] + PE_target`

`D1 = LN_d1(D0 + MaskedMultiHead(D0,D0))`

`D2 = LN_d2(D1 + MultiHead(D1,M))`

`D3 = LN_d3(D2 + FFN_d(D2))`

`logits = D3 Wout + bout`.

Encoder self-attention is unmasked: a source row may read the entire known source. Decoder self-attention is causal over shifted output inputs. Cross-attention uses D1 for queries and M for both keys and values; every decoder query can read every source position. Its score shape(B,H,T,S) differs from decoder self-attention's(B,H,T,T). Normalization never changes these lengths, only feature values.

A source effect travels from embedding through encoder attention/feed-forward, into M, through cross-attention's keys and values, into decoder rows and output logits. A previous output effect travels from target embedding through masked decoder self-attention and its residual route. A future reference output cannot affect earlier logits when shifting and masking are correct. Perturbing the source can change earlier logits; the source is fully known rather than autoregressively hidden.

The function arguments are `source, decoder`, not `source, target` in `forward`. The caller must construct shifted decoder IDs. `loss_and_grad` also receives targets for the final loss; they are labels, not decoder input. This separation makes the dependence boundary inspectable and prevents a convenient API name from concealing leakage.

### Step by step: the complete encoder–decoder path

This part reads the eight lines of the whole graph aloud, keeps a shape ledger for one tiny example by hand, and then runs a complete one-layer forward pass in NumPy that prints the shape after every line and tests the two dependence claims of the section: a future target cannot change an earlier logit, and the source can. The long course assembles the same model in [Part 5, sections 5.2 to 5.11](../../../tutorial/00_transformer_line_by_line_5_decoder_and_full_model.md) and follows every number through it in [Part 10](../../../tutorial/00_transformer_line_by_line_10_whole_model_by_hand.md).

**The paper's words.** Section 3.2.3 lists the three uses of attention. The first: "In "encoder-decoder attention" layers, the queries come from the previous decoder layer, and the memory keys and values come from the output of the encoder. This allows every position in the decoder to attend over all positions in the input sequence." The second: in the encoder's self-attention "all of the keys, values and queries come from the same place". The third: the decoder's self-attention lets each position attend "to all positions in the decoder up to and including that position".

**Say it aloud.** Read each line of the graph as "name equals operation of inputs", then by meaning:

- `E1 = LN_e1(E0 + MultiHead(E0,E0))`: "E one equals layer norm e one of E zero plus multi-head of E zero, E zero": "every source row reads every source row, keeps its old self, and is renormalised."
- `M = LN_e2(E1 + FFN_e(E1))`: "M, the memory, is each row after its own feed-forward block."
- `D1 = LN_d1(D0 + MaskedMultiHead(D0,D0))`: "each decoder row reads itself and earlier decoder rows."
- `D2 = LN_d2(D1 + MultiHead(D1,M))`: "each decoder row asks a question (query from D1) and reads the whole memory (keys and values from M)."
- `logits = D3 Wout + bout`: "one score per vocabulary entry for each decoder position."
- Do not say "the decoder attends to the encoder's input". It attends to the encoder's output, M.

**How to think about it.**

1. What flows where? Source information enters the decoder at one place only: the keys and values of cross-attention. Previous outputs enter through the shifted decoder input.
2. Which score tables exist and what shapes do they have? Encoder self `(B, H, S, S)`, decoder self `(B, H, T, T)`, cross `(B, H, T, S)`.
3. Which are masked? Only decoder self-attention. The source is fully known, so encoder self and cross attention see all source positions.
4. What changes width? Only the embedding lookup (IDs to width D), the inside of the FFN (D to F and back) and the final linear map (D to V). Every residual sum has width D on both sides.
5. What is the smallest test of the wiring? Change a future target and confirm that earlier logits do not move; change the source and confirm that they do.

**By hand, every step.** The shape ledger for `B = 1`, `S = 3`, `T = 3`, `D = 4`, `H = 2`, `K = 2`, `F = 8`, `V = 5`.

1. Source IDs `(1, 3)`; lookup gives `(1, 3, 4)`; adding `PE` of shape `(3, 4)` broadcasts over the batch: `E0 (1, 3, 4)`.
2. Encoder self-attention: projections `(1, 3, 4)`; split to `(1, 2, 3, 2)`; scores `(1, 2, 3, 3)`; outputs `(1, 2, 3, 2)`; join `(1, 3, 4)`; residual and norm: `E1 (1, 3, 4)`.
3. FFN: `(1, 3, 4) → (1, 3, 8) → (1, 3, 4)`; residual and norm: `M (1, 3, 4)`.
4. Decoder IDs `(1, 3)` (shifted targets) → `D0 (1, 3, 4)`.
5. Masked self-attention: scores `(1, 2, 3, 3)` with the lower-triangular mask → `D1 (1, 3, 4)`.
6. Cross-attention: queries from D1 `(1, 2, 3, 2)`, keys and values from M `(1, 2, 3, 2)`; scores `(1, 2, T, S) = (1, 2, 3, 3)` → `D2 (1, 3, 4)`.
7. FFN → `D3 (1, 3, 4)`; logits `(1, 3, 4) @ (4, 5) → (1, 3, 5)`.
8. Check by a different route: count the T × S cross-attention entries per head, 3 × 3 = 9, and the final logits, T × V = 15; both match the shapes above.

**In Python, line by line.** A complete one-layer encoder–decoder in NumPy with random weights (seed 0), gains 1 and biases 0, no training. It prints each line's shape and then runs the two dependence tests.

<!-- run:DOC03-21 -->
```python
import math

import numpy as np

rng = np.random.default_rng(0)
B, S, T, D, H, F, V = 1, 3, 3, 4, 2, 8, 5
Kw = D // H
P = lambda *shape: rng.standard_normal(shape) * 0.5


def pe(n):
    f = np.exp(-math.log(10000.0) * np.arange(0, D, 2) / D)
    a = np.arange(n)[:, None] * f
    out = np.empty((n, D)); out[:, 0::2] = np.sin(a); out[:, 1::2] = np.cos(a)
    return out


def ln(x):
    c = x - x.mean(-1, keepdims=True)
    return c / np.sqrt((c * c).mean(-1, keepdims=True) + 1e-5)


def mha(xq, xm, W, keep=None):
    split = lambda x: x.reshape(B, -1, H, Kw).transpose(0, 2, 1, 3)
    q, k, v = split(xq @ W[0]), split(xm @ W[1]), split(xm @ W[2])
    s = q @ k.swapaxes(-1, -2) / math.sqrt(Kw)
    if keep is not None:
        s = np.where(keep, s, -np.inf)
    a = np.exp(s - s.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
    return (a @ v).transpose(0, 2, 1, 3).reshape(B, -1, D) @ W[3], s.shape


Es, Et, Wout = P(V, D), P(V, D), P(D, V)
We, Wd, Wc = P(4, D, D), P(4, D, D), P(4, D, D)
F1e, F2e, F1d, F2d = P(D, F), P(F, D), P(D, F), P(F, D)
ffn = lambda x, W1, W2: np.maximum(x @ W1, 0) @ W2


def forward(source, decoder_input, verbose=False):
    E0 = math.sqrt(D) * Es[source] + pe(S)
    att, s1 = mha(E0, E0, We)
    E1 = ln(E0 + att)
    M = ln(E1 + ffn(E1, F1e, F2e))
    D0 = math.sqrt(D) * Et[decoder_input] + pe(T)
    att, s2 = mha(D0, D0, Wd, keep=np.tril(np.ones((T, T), dtype=bool)))
    D1 = ln(D0 + att)
    att, s3 = mha(D1, M, Wc)
    D2 = ln(D1 + att)
    D3 = ln(D2 + ffn(D2, F1d, F2d))
    logits = D3 @ Wout
    if verbose:
        for name, x in [("E0", E0), ("enc self scores", s1), ("E1", E1), ("M", M), ("D0", D0),
                        ("dec self scores", s2), ("D1", D1), ("cross scores", s3), ("D2", D2),
                        ("D3", D3), ("logits", logits)]:
            print(f"{name:16s}", x if isinstance(x, tuple) else x.shape)
    return logits


source, targets = np.array([[1, 2, 3]]), [3, 2, 1]
base = forward(source, np.array([[0] + targets[:-1]]), verbose=True)
changed_future = forward(source, np.array([[0, 3, 4]]))
changed_source = forward(np.array([[4, 2, 3]]), np.array([[0] + targets[:-1]]))
print("edit decoder input at position 2 -> logits at positions 0,1 unchanged:",
      np.array_equal(base[0, :2], changed_future[0, :2]))
print("edit the source -> logits at position 0 change:", not np.allclose(base[0, 0], changed_source[0, 0]))
```

<!-- out:DOC03-21 -->
```text
E0               (1, 3, 4)
enc self scores  (1, 2, 3, 3)
E1               (1, 3, 4)
M                (1, 3, 4)
D0               (1, 3, 4)
dec self scores  (1, 2, 3, 3)
D1               (1, 3, 4)
cross scores     (1, 2, 3, 3)
D2               (1, 3, 4)
D3               (1, 3, 4)
logits           (1, 3, 5)
edit decoder input at position 2 -> logits at positions 0,1 unchanged: True
edit the source -> logits at position 0 change: True
```

- Lines 5 to 8: the sizes of the ledger and a helper `P` that makes a random weight table of any shape.
- Lines 11 to 15: the position table of section 4. Lines 18 to 20: layer normalisation with gain 1 and bias 0 (section 9).
- Lines 23 to 30: multi-head attention (section 8) with an optional keep table (section 7). `W` holds four matrices: query, key, value and output projections. `xq` supplies the queries and `xm` the keys and values; for self-attention they are the same table, for cross-attention `xq = D1` and `xm = M`. It also returns the score shape for the ledger.
- Lines 33 to 36: the weights. `ffn` is equation (2) without biases.
- Lines 39 to 50: the eight lines of the graph in the tutorial's order. Each attention line takes two Python lines (one to call `mha`, one for the residual sum and the norm). Compare them with section 11 above.
- Lines 51 to 55: print the ledger. Every line matches steps 1 to 7: the three score tables are `(1, 2, 3, 3)` here because S = T = 3; with S ≠ T the cross table would be `(1, 2, T, S)`.
- Lines 59 to 65: the dependence tests. Changing the last decoder input (the shifted target at position 2) leaves positions 0 and 1 exactly equal; changing the first source token changes position 0's logits, because cross-attention reads every source position.

**Common mistake.** Passing the encoder's input `E0` to cross-attention instead of the memory `M`. The shapes are identical, so nothing fails; the encoder's attention and FFN are then never used, and their weights receive no gradient. Check that cross-attention receives `M`, then compare encoder derivatives with finite differences on controlled inputs as in section 13. A zero gradient alone does not establish a disconnected encoder: unused embedding rows and inactive ReLU units can have zero derivatives. For example, set the encoder FFN's `W1 = 0` and `b1 = −1`. Section 10's formulas then give `U = −1`, `R = 0`, `barU = 0`, `barW1 = Xᵀ barU = 0` and `barW2 = Rᵀ barY = 0`, while the residual route still connects the encoder to memory and loss. Finite-difference agreement checks the implemented graph's derivatives; inspecting which tensor enters cross-attention checks that the intended graph was implemented.

**Why a researcher cares.** Most current language models keep only the decoder half of this graph (masked self-attention and FFN, no cross-attention); translation and speech models keep both halves. Reading a new architecture starts with this ledger: which tensors supply queries, which supply keys and values, which score tables are masked. The dependence tests of DOC03-21 are the cheapest correctness checks there are, and they catch wiring errors that a decreasing training loss hides.

**Terms for the loss section.** **EOS** means end-of-sequence: a marker token for the end of an output. This fixed-length example omits it. **Argmax** selects an index whose score is largest; here that index is a token ID. Softmax preserves the ordering of finite logits, so the same ID maximises its probability.

## 12. Token loss and the probability factorization

The conditional sequence distribution factors as

`P(y0,...,y(T-1) | source)=product_t P(yt | y0,...,y(t-1),source)`.

Read “probability of the whole output given source equals the product of each next-token conditional probability.” The factorization is a probability chain rule; the model supplies approximations for its factors. **Maximum likelihood** training increases assigned probability to observed targets. Taking negative logarithms turns the product into a sum. **Cross entropy** for a one-hot target is negative log probability of the correct token.

Our mean loss is `L=-(1/(B*T))*sum_bt log p[b,t,target[b,t]]`. It weights every token equally. A four-token sequence contributes four terms; we do not count an EOS term. Logs are natural, so units are nats per token. At p_correct=.25 loss=ln4≈1.386294; at.5 loss≈.693147. Accuracy ignores confidence; CE measures probability assignment and can change while argmax predictions stay the same.

Compute CE directly from logits with log-sum-exp. Subtract row maximum m, then `loss_row=log(sum(exp(z-m)))-(z_correct-m)`. Taking log of a separately rounded probability can produce infinity after underflow even when this log-domain loss is finite. The derivative with respect to each logit is `(p_j-onehot_correct_j)/(B*T)`. The apparent softmax denominator terms cancel with the negative log derivative. The sum across vocabulary is zero.

A separate abstract binary-vocabulary example (ID0 here is a class, unlike BOS0 in the study): z=[0,ln3],correct ID0,p=[.25,.75],one example one token. L=ln4; derivative[-.75,.75]. Increase the correct logit and loss decreases; increase the incorrect logit and loss increases. For two equally weighted tokens, divide each row's derivative by2. Do not average again after bias reduction; that would introduce an extra scale.

**Label smoothing**, omitted here, would replace the hard one-hot target distribution with a softer one. **Dropout**, omitted here, would randomly remove selected activations during training with an appropriate scaling convention. Both alter the objective/computation and require their own treatment; absence must remain explicit rather than pretending our training duplicates the paper.

### Step by step: the factorization and the token loss

This part turns the product of conditional probabilities into a sum of logarithms on three numbers, computes the cross-entropy of one position from its logits by log-sum-exp, derives `p − onehot` again on numbers, and matches PyTorch's `cross_entropy` and its gradient. The long course treats the same loss in [Part 6, sections 6.2 to 6.7](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md) (including the label smoothing the paper used) and the gradient `p − y` in [Part 8, section 8.13](../../../tutorial/00_transformer_line_by_line_8_backward_pass_part_1.md).

**The paper's words.** Section 3: "At each step the model is auto-regressive [10], consuming the previously generated symbols as additional input when generating the next." Section 3.4: "We also use the usual learned linear transformation and softmax function to convert the decoder output to predicted next-token probabilities." The paper does not write the loss as a formula; section 5.4 says only that "During training, we employed label smoothing of value ε_ls = 0.1". The tutorial's loss is the plain cross-entropy, without label smoothing (an explicit deviation, stated in [SOURCE.md](SOURCE.md)).

**Say it aloud.**

- `P(y0,...,y(T-1) | source) = product_t P(yt | y0,...,y(t-1), source)`. Symbol by symbol: "the probability of y zero through y T minus one given the source equals the product over t of the probability of y t given y zero through y t minus one and the source." By meaning: "the chance of the whole output is the chance of the first token, times the chance of the second given the first, and so on."
- `L = -(1/(B*T)) * sum_bt log p[b,t,target[b,t]]`: "L equals minus one over B T times the sum over b and t of the log of the probability given to the correct token": "the average, over all target tokens, of minus the log of the probability the model gave the right answer."
- `loss_row = log(sum(exp(z-m))) - (z_correct - m)`: "log of the sum of the shifted exponentials, minus the shifted correct logit."
- Do not say "the vertical bar means divided by". `P(a | b)` is read "the probability of a given b".

**How to think about it.**

1. What kind of object is the loss? One nonnegative number per token, averaged into one number for the batch. Units: nats (natural logarithm).
2. Why a logarithm? It turns the product of many probabilities (a tiny number) into a sum, and a sum of per-token terms can be averaged and differentiated term by term.
3. What is the smallest value? 0, reached only when the correct token gets probability 1. A uniform guess over V tokens gives `ln V` per token.
4. What would break it? Taking the log of a probability that underflowed to 0 (the Common mistake), or forgetting the minus sign (then training maximises the loss).
5. What is it NOT saying? A low teacher-forced loss does not guarantee good generation (the tutorial's section 14 explains why).

**By hand, every step.**

Task A: the chain rule of probability on three tokens. Suppose the model gives the correct first token probability 0.5, the correct second token (given the first) 0.25, and the correct third token (given the first two) 0.8.

1. Probability of the whole sequence: `0.5 × 0.25 × 0.8 = 0.125 × 0.8 = 0.1`. (Product of the conditionals.)
2. Negative log of each factor: `−ln 0.5 = ln 2 ≈ 0.693147`; `−ln 0.25 = ln 4 ≈ 1.386294`; `−ln 0.8 = ln 1.25 ≈ 0.223144`.
3. Sum: `0.693147 + 1.386294 + 0.223144 = 2.302585`.
4. Check by a different route: `−ln 0.1 = ln 10 ≈ 2.302585`. The log of a product is the sum of the logs.
5. Mean per token: `2.302585 / 3 ≈ 0.767528` nats.

Task B: the loss of one position from its logits `z = [2, 1, 0]`, correct token 0.

1. `m = max(z) = 2`; shifted `z − m = [0, −1, −2]`.
2. `sum(exp(z − m)) = 1 + e⁻¹ + e⁻² ≈ 1.503215` (six decimal places). Adding the separately rounded terms gives `1 + 0.367879 + 0.135335 = 1.503214`; keep the unrounded terms for the loss.
3. `log(1.503215) ≈ 0.407606`.
4. `loss ≈ 0.407606 − (z_correct − m) = 0.407606 − 0 = 0.407606`.
5. Check: section 5 gave `p_0 ≈ 0.665241`, and `−ln 0.665241 ≈ 0.407606`.

Task C: derive the logit gradient, then evaluate it.

1. Let c be the correct token. The row loss is `L_row = log(Σ_r exp(z_r)) − z_c`; it is the same function as the shifted formula in Task B because the shift cancels algebraically.
2. The chain rule and the derivative of log give `∂ log(Σ_r exp(z_r))/∂z_j = exp(z_j)/Σ_r exp(z_r) = p_j`.
3. The derivative of `−z_c` is `−δ_jc`: −1 if j is c, otherwise 0. Thus `∂L_row/∂z_j = p_j − δ_jc = p_j − onehot_c,j`.
4. To differentiate the numerically stable version directly, choose any fixed shift m. Its derivative is `exp(z_j − m)/Σ_r exp(z_r − m) − δ_jc`, the same expression. We may hold the chosen m fixed because the loss is independent of the common shift; there is no need to differentiate a maximum at a tie.
5. The batch loss averages `B·T` row losses. Linearity of differentiation divides each row's gradient by `B·T`.

Evaluate at `z = [2,1,0]`, correct token 0, one row:

1. `p ≈ [0.665241, 0.244728, 0.090031]`; onehot for token 0 `= [1, 0, 0]`.
2. `p − onehot ≈ [−0.334759, 0.244728, 0.090031]`.
3. Check: the entries sum to `−0.334759 + 0.244728 + 0.090031 = 0`. Raising every logit together changes nothing, so the derivative along `[1,1,1]` must be 0.
4. Sign check: the correct logit has a negative derivative, so increasing it lowers the loss; the wrong logits have positive derivatives.

**In Python, line by line.**

<!-- run:DOC03-22 -->
```python
import math

import numpy as np
import torch
import torch.nn.functional as F

conditionals = [0.5, 0.25, 0.8]
print("product:", math.prod(conditionals), "  -log product:", round(-math.log(math.prod(conditionals)), 6))
print("sum of -log:", round(sum(-math.log(p) for p in conditionals), 6),
      "  per token:", round(sum(-math.log(p) for p in conditionals) / 3, 6))

z = np.array([2.0, 1.0, 0.0])
correct = 0
m = z.max()
loss = math.log(np.exp(z - m).sum()) - (z[correct] - m)
p = np.exp(z - m) / np.exp(z - m).sum()
grad = p.copy()
grad[correct] -= 1.0
print("loss by log-sum-exp:", round(loss, 6), "  -log p_correct:", round(-math.log(p[correct]), 6))
print("p - onehot:", np.round(grad, 6), " sum:", round(abs(grad.sum()), 12))

zt = torch.tensor(z[None, :], requires_grad=True)
lt = F.cross_entropy(zt, torch.tensor([correct]))
lt.backward()
print("torch cross_entropy:", round(lt.item(), 6), "  grad:", np.round(zt.grad[0].numpy(), 6))
print("uniform guess over V=5:", round(math.log(5), 6), "nats")
initial_logits = np.array([4.0, 0.0, 0.0, 0.0, 0.0])
shifted = initial_logits - initial_logits.max()
initial_loss = math.log(np.exp(shifted).sum()) - shifted[1]
print("unequal logits, correct token 1:", round(initial_loss, 6), "nats")
```

<!-- out:DOC03-22 -->
```text
product: 0.1   -log product: 2.302585
sum of -log: 2.302585   per token: 0.767528
loss by log-sum-exp: 0.407606   -log p_correct: 0.407606
p - onehot: [-0.334759  0.244728  0.090031]  sum: 0.0
torch cross_entropy: 0.407606   grad: [-0.334759  0.244728  0.090031]
uniform guess over V=5: 1.609438 nats
unequal logits, correct token 1: 4.070703 nats
```

- Lines 7 to 10: Task A. `math.prod` multiplies the list; the two printed totals, `−ln` of the product and the sum of `−ln` of the factors, agree.
- Lines 12 to 15: Task B. The loss is computed from logits without taking the log of a separately rounded probability. Some shifted exponentials can still underflow to zero. At least one is `exp(0) = 1`, so their sum is at least one and its logarithm stays finite for these finite logits; DOC03-23 shows this with `[0, −800]`.
- Lines 16 to 20: Task C. `grad[correct] -= 1.0` subtracts the one-hot vector.
- Lines 22 to 25: PyTorch's `F.cross_entropy` takes logits (not probabilities) and the index of the correct class, and computes the same log-sum-exp loss; its gradient is `p − onehot` (divided by the number of tokens, here 1).
- Line 26: the uniform baseline, `ln 5 ≈ 1.609438` nats, for the study's five-symbol vocabulary.
- The final lines use unequal logits `[4, 0, 0, 0, 0]` and correct token ID 1. The same loss formula returns `4.070703` nats to six decimal places: valid predictions need not have the uniform loss.

**Common mistake.** Computing `log(softmax(z))` in two steps. When one logit is far below the others, its probability underflows to exactly 0 and its log is `−inf`, even though the true loss is a finite number.

<!-- run:DOC03-23 -->
```python
import math

import numpy as np

z = np.array([0.0, -800.0])
correct = 1
p = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
with np.errstate(divide="ignore"):
    print("p =", p, "  -log p[correct] =", -np.log(p[correct]))
m = z.max()
print("log-sum-exp loss =", math.log(np.exp(z - m).sum()) - (z[correct] - m))
```

<!-- out:DOC03-23 -->
```text
p = [1. 0.]   -log p[correct] = inf
log-sum-exp loss = 800.0
```

The two-step version prints `inf`; the log-sum-exp version prints the true loss, 800. How to notice it: an `inf` or `nan` loss in a run whose logits are all finite. The repair is to compute the loss from logits (log-sum-exp, `F.cross_entropy`, or `log_softmax`), as the tutorial says and as `token_cross_entropy` in [model.py](model.py) does.

**Why a researcher cares.** Every language model is trained with this loss, and its value per token is the number reported in papers (often as perplexity, `e^loss`). A uniform prediction over V tokens gives `ln V` nats; for this study, `ln 5 ≈ 1.609438`. Use it as a baseline and inspect the initial logits before interpreting a difference as a bug. Random initialisation need not produce uniform predictions: DOC03-22's unequal-logit example has loss `ln(e⁴ + 4) − 0 ≈ 4.070703` nats, computed correctly. In `code/transformer.py` the paper's label-smoothed version is `label_smoothed_loss`, lines 336 onwards, and it uses `log_softmax` for the reason shown in the Common mistake.

## 13. Reverse mode through the entire graph

A gradient array stores dL/d(parameter coordinate). A **cache** stores forward quantities needed to evaluate a local derivative. Caches belong to one matching forward/backward evaluation; do not mutate parameters or primitive inputs between them. Reverse mode propagates from scalar loss to earlier nodes and accumulates at shared parameters and branches.

Start with barlogits=(p-onehot)/(B*T). Output derivatives are barWout=flatten(D3)^T flatten(barlogits), barbout=sum across batch/positions, barD3=barlogits Wout^T. Flatten combines row axes without changing which coordinates are features.

Reverse LN_d3 first to get the derivative on its residual sum. Copy that derivative along the direct D2 route and through FFN_d; add. Reverse LN_d2. Cross-attention returns a query derivative to D1 and a memory derivative to M. Add the query derivative to the direct residual D1 derivative. Save the memory derivative for the encoder. Reverse LN_d1; add residual, self-attention query, and self-attention key/value derivatives into D0. Accumulate target embeddings with sqrt(D).

Now reverse LN_e2 on the saved memory derivative; add E1 residual and FFN_e derivatives. Reverse LN_e1; add E0 residual, self-attention query, and key/value derivatives. Accumulate source embeddings with sqrt(D). Every parameter derivative starts at zero, then uses additions for contributions. A parameter used once could be assigned once, but the general rule for multiple uses is accumulation.

Why does the encoder receive gradients even though no separate encoder token loss exists? Cross-attention values and keys affect decoder logits, which affect CE. The chain rule sends that dependency back. Why does decoder self-attention have three input paths? The same D0 rows were projected into Q,K,V, as well as passing around the residual block.

**Finite differences** check selected numerical derivatives: let e_i be the coordinate basis vector with1 at coordinate i and0 elsewhere, perturb theta_i by plus/minus h, and compute `(L(theta+h e_i)-L(theta-h e_i))/(2h)`, and compare with the manual gradient. This is an independent approximation, not another reverse implementation. Tiny h suffers subtraction rounding; large h measures curvature beyond the local slope and may cross ReLU kinks. The existing test checks every395 coordinate in a particular small network and all34 parameter families, plus primitive checks. It does not prove every input or scale. Deliberate controls and independent forward oracles address complementary failures.

### Step by step: reverse mode and the finite-difference check

The paper says nothing about derivatives: it trains with a library that computes them. The recreation here computes every derivative by hand, so it needs an independent check, and the tutorial's tool is the central finite difference. This part does that check by hand on a cubic, then on every coordinate of the running example's attention, against both the manual backward formulas of section 6 and PyTorch's autograd, and then shows how the choice of step size h decides whether the check can be trusted. The long course treats the same check in [Part 9, sections 9.14 to 9.16](../../../tutorial/00_transformer_line_by_line_9_backward_pass_part_2.md); prereq [document 01](../01_automatic_differentiation/TUTORIAL.md) teaches reverse accumulation itself.

**The tutorial's words.** "perturb theta_i by plus/minus h, and compute `(L(theta+h e_i)-L(theta-h e_i))/(2h)`, and compare with the manual gradient. This is an independent approximation, not another reverse implementation." (There is no paper quotation here, because the paper does not discuss this.)

**Say it aloud.**

- `(L(theta + h e_i) − L(theta − h e_i)) / (2h)`. Symbol by symbol: "L at theta plus h e i, minus L at theta minus h e i, all over two h." By meaning: "nudge one parameter up a little and down a little, and divide the change in the loss by the total distance moved."
- `e_i`: "the basis vector with a one in coordinate i and zeros elsewhere"; `theta + h e_i` changes coordinate i only.
- "Reverse mode": "start from the scalar loss and send derivatives backwards through each operation, adding them where a value was used twice."
- Do not say "the finite difference is the exact gradient". It is an approximation with an error that depends on h.

**How to think about it.**

1. What is being compared? Two numbers for each parameter coordinate: the manual derivative and the central difference.
2. How big should the disagreement be? For a smooth function, the central difference has an error of about `h²` times a third derivative (from Taylor's theorem), plus rounding error of about `ε_machine · |L| / h`. The best h balances the two; in float64 that is near `10⁻⁵`, where the total error is near `10⁻¹⁰`.
3. What would break the check? A kink (ReLU at 0) between `theta − h` and `theta + h`; h so small that rounding dominates; h so large that curvature dominates; a mutated cache.
4. What does a pass show? That the manual derivative is right at this point, for these coordinates. It does not show that it is right for every input, and it says nothing about the data split or the loss being the right one (the tutorial says the same).

**By hand, every step.** Task: the central difference of `f(x) = x³` at `x = 2` with `h = 0.1`; the exact derivative is `f'(x) = 3x² = 12`.

1. `x + h = 2.1`; `2.1³ = 2.1 · 2.1 · 2.1 = 4.41 · 2.1 = 9.261`.
2. `x − h = 1.9`; `1.9³ = 3.61 · 1.9 = 6.859`.
3. Difference: `9.261 − 6.859 = 2.402`.
4. Divide by `2h = 0.2`: `2.402 / 0.2 = 12.01`.
5. Error: `12.01 − 12 = 0.01`.
6. Check by algebra (a different route): `(x+h)³ − (x−h)³ = 6x²h + 2h³` (expand both cubes; the even powers of h cancel). Divided by `2h`: `3x² + h²`. So the error is exactly `h² = 0.01`. Halving h divides this error by 4; that `h²` behaviour is the signature of a correct central difference.

**In Python, line by line.** Every coordinate of `dL/dQ`, `dL/dK`, `dL/dV` for the running example, with the loss `L = Σ_ij O_ij G_ij` for a fixed random table G (so that every output coordinate matters), three ways: the tutorial's backward formulas, central differences, and autograd.

<!-- run:DOC03-24 -->
```python
import math

import numpy as np
import torch

f = lambda x: x ** 3
h = 0.1
print("cubic: central difference", round((f(2 + h) - f(2 - h)) / (2 * h), 10), " exact 12")

Q = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
K = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
V = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])
G = np.random.default_rng(0).standard_normal((3, 2))
scale = 1 / math.sqrt(2)


def forward(Q, K, V):
    S = Q @ K.T * scale
    A = np.exp(S - S.max(axis=-1, keepdims=True))
    A /= A.sum(axis=-1, keepdims=True)
    return A @ V, A


O, A = forward(Q, K, V)
L = lambda Q, K, V: float((forward(Q, K, V)[0] * G).sum())

dA = G @ V.T                                         # barA = barO V^T
dS = A * (dA - (A * dA).sum(axis=-1, keepdims=True))  # rowwise softmax product
manual = {"Q": dS @ K * scale, "K": dS.T @ Q * scale, "V": A.T @ G}

worst = 0.0
for name, X in (("Q", Q), ("K", K), ("V", V)):
    fd = np.zeros_like(X)
    for idx in np.ndindex(X.shape):
        up, down = X.copy(), X.copy()
        up[idx] += 1e-5
        down[idx] -= 1e-5
        args_up = {"Q": Q, "K": K, "V": V} | {name: up}
        args_down = {"Q": Q, "K": K, "V": V} | {name: down}
        fd[idx] = (L(**args_up) - L(**args_down)) / 2e-5
    worst = max(worst, np.abs(fd - manual[name]).max())
print("coordinates checked:", Q.size + K.size + V.size, " largest |manual - finite difference|:", f"{worst:.1e}")

q, k, v = (torch.tensor(x, requires_grad=True) for x in (Q, K, V))
(torch.softmax(q @ k.T * scale, dim=-1) @ v * torch.tensor(G)).sum().backward()
diff = max(np.abs(t.grad.numpy() - manual[n]).max() for t, n in ((q, "Q"), (k, "K"), (v, "V")))
print("largest |manual - autograd| below 1e-12:", bool(diff < 1e-12))
print("dL/dQ row 1 (manual):", np.round(manual["Q"][0], 6))
```

<!-- out:DOC03-24 -->
```text
cubic: central difference 12.01  exact 12
coordinates checked: 18  largest |manual - finite difference|: 1.9e-11
largest |manual - autograd| below 1e-12: True
dL/dQ row 1 (manual): [-0.039542  0.039542]
```

- Lines 6 to 8: the cubic of the hand task: `12.01`, error `h² = 0.01`.
- Lines 10 to 14: the running example and a fixed random table `G`; `L = Σ O·G` has `barO = G`.
- Lines 17 to 21 and 24 to 25: the forward pass and the scalar loss.
- Lines 27 to 29: the tutorial's three backward steps of section 6: `barA = barO Vᵀ`, the softmax product `barS = A ⊙ (barA − rowsum(A ⊙ barA))`, then `barQ = barS K/√K`, `barK = barSᵀ Q/√K`, `barV = Aᵀ barO`. (`⊙` is the entrywise product, `*` in NumPy.)
- Lines 31 to 41: the central difference for each of the 18 coordinates. `np.ndindex(X.shape)` visits every index pair; `{...} | {name: up}` builds the arguments with one table replaced (the `|` merge of dictionaries).
- Line 42: the worst disagreement is about `10⁻¹¹`, the size item 2 of "How to think" predicts.
- Lines 44 to 48: the manual-versus-autograd comparison uses `1e-12`, well above their roughly `1e-16` float64 rounding residue for these small arrays. This tolerance is separate from the finite-difference error near `1e-11`, which also contains approximation and subtraction error. Agreement here checks the implementation at these inputs.

**Common mistake.** Choosing h by instinct. Too large and the curvature term `h²` dominates; too small and rounding dominates, because `L(θ+h) − L(θ−h)` subtracts two nearly equal numbers.

<!-- run:DOC03-25 -->
```python
import math

f, x, exact = math.exp, 1.0, math.exp(1.0)
print("     h      one-sided error   central error")
for h in (1e-1, 1e-3, 1e-5, 1e-8, 1e-11, 1e-13):
    one_sided = (f(x + h) - f(x)) / h
    central = (f(x + h) - f(x - h)) / (2 * h)
    print(f"{h:8.0e}   {abs(one_sided - exact):14.2e}   {abs(central - exact):13.2e}")
```

<!-- out:DOC03-25 -->
```text
     h      one-sided error   central error
   1e-01         1.41e-01        4.53e-03
   1e-03         1.36e-03        4.53e-07
   1e-05         1.36e-05        5.86e-11
   1e-08         6.60e-09        6.60e-09
   1e-11         3.26e-05        1.04e-05
   1e-13         4.56e-04        4.56e-04
```

For `exp` at `x = 1`, the central error falls like `h²` from `h = 0.1` to `h = 10⁻⁵` (100 times smaller h, 10,000 times smaller error), then rises again as h shrinks further: at `h = 10⁻¹³` the central error is `4.56·10⁻⁴`, a thousand times worse than at `h = 10⁻³`. The one-sided difference `(f(x+h) − f(x))/h` has an error of order h, so for every h from 0.1 down to `10⁻⁵` it is far worse than the central one; below that, rounding spoils both. How to notice a bad h: rerun the check with h ten times larger and ten times smaller; a trustworthy agreement changes in the predicted way. The repair: central differences, float64, and h near `10⁻⁵` for functions of size about 1, as the tutorial and the long course use.

**Why a researcher cares.** Every hand-written backward pass in research code (a custom attention kernel, a new normalisation, a fused operation) is trusted only after a gradient check like DOC03-24. `torch.autograd.gradcheck` is the library's version of the same idea. The tutorial's existing test checks all 395 coordinates of one small model; the habit to copy is to check every coordinate of a small instance, not a few coordinates of a large one.

## 14. Learning, held-out evaluation, and inference

The optimizer changes parameters using the mini-batch gradients. We flatten arrays for the existing Adam implementation, which owns a rank-one parameter vector and moment state, then restore every array with its original shape. This storage adapter must preserve coordinate ordering. An optimizer is not a derivative engine: the model computes gradients manually; Adam uses them to update coordinates. Changing shapes or ordering between pack and restore would update the wrong parameter.

Training loss describes the labels used to fit the model. **Validation** data provide development diagnostics; choosing a checkpoint or rate from validation would make those choices part of the procedure. Here the protocol fixes all settings and final update600 before any training; validation is observed without selection. **Test** data are protected until final evaluation and cannot be used to retune this study. Test sequences have new combinations, but the alphabet and length are unchanged.

Teacher-forced CE uses correct preceding labels. **Greedy decoding** chooses the argmax token at each step and feeds that generated token back. A single mistake can change later conditioning; therefore low teacher-forced loss need not imply high greedy exact accuracy. Token accuracy divides correct tokens by all tokens; sequence accuracy requires all four positions correct and divides by sequence count. Greedy decoding is a local rule, not a guarantee of the most probable whole sequence. Beam search retains multiple prefixes; this recreation does not implement it.

Compare an identity baseline, which returns input unchanged, and an empirical per-position marginal baseline, which ignores the source. The latter estimates output frequencies from training only and uses add-one smoothing so every valid data token has positive probability. It does not predict BOS. Baseline ties choose the smallest ID. Identity CE is omitted because its hard probabilities make any error have infinite loss. Different baselines answer different questions: does the learner improve over copying, and does it use more than frequent symbols at each output position?

The source-rotation control pairs each target with another source at final evaluation. If performance worsens, the fixed model's predictions depend usefully on matching source information under this perturbation. It is not proof that every encoder component is necessary, nor a retrained architecture comparison. Rotation changes the input–label relation; the control deliberately asks a task-inconsistent question.

### Step by step: the paper's learning-rate schedule, and the evaluation numbers

The recreation here trains with a constant learning rate (an explicit deviation, stated in [SOURCE.md](SOURCE.md)), but a first-time reader of the paper meets its schedule, equation (3), in section 5.3. This part evaluates equation (3) by hand at three steps, finds its peak by algebra, matches PyTorch's scheduler, and then reads the study's evaluation numbers (token accuracy and exact-sequence accuracy) by hand. The long course treats the schedule line by line in [Part 6, section 6.8](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md), Adam in sections 6.9 and 6.10 of the same file, and greedy decoding in [Part 7](../../../tutorial/00_transformer_line_by_line_7_greedy_and_beam_decoding.md).

**The paper's words.** Section 5.3: "We used the Adam optimizer [20] with β1 = 0.9, β2 = 0.98 and ϵ = 10⁻⁹. We varied the learning rate over the course of training, according to the formula:"

```text
lrate = d_model^(−0.5) · min(step_num^(−0.5), step_num · warmup_steps^(−1.5))        (3)
```

"This corresponds to increasing the learning rate linearly for the first warmup_steps training steps, and decreasing it thereafter proportionally to the inverse square root of the step number. We used warmup_steps = 4000."

**Say it aloud.**

- Symbol by symbol: "l rate equals d model to the minus one half, times the minimum of step num to the minus one half and step num times warmup steps to the minus three halves."
- By meaning: "the step size of the optimiser rises in a straight line for the first 4000 updates, then falls like one over the square root of the update count; the factor one over root d model makes wider models take smaller steps."
- `x^(−0.5)` is "x to the minus one half", which equals `1/√x`. `x^(−1.5)` equals `1/(x·√x)`.
- Do not say "the minimum of the learning rate". The `min` chooses the smaller of two candidate curves at each step; the result is the rate used at that step.

**How to think about it.**

1. What kind of object is lrate? A function from the step number (1, 2, 3, ...) to a positive number: the multiplier of each Adam update.
2. Which term wins when? Early, `step · warmup^(−1.5)` is tiny and grows linearly, so it is the smaller term. Late, `step^(−0.5)` is the smaller and falls. They are equal at one step: the peak.
3. What is fixed? `d_model = 512` and `warmup_steps = 4000` in the base model; only the step varies.
4. What would break it? Step 0: `0^(−0.5)` is a division by zero (Common mistake below).
5. What is it NOT saying? That this schedule is optimal, or that the recreation used it. The paper gives the formula and the value 4000; it gives no ablation of the schedule.

**By hand, every step.** `d_model = 512`, `warmup_steps = 4000`.

The constant factors first.

1. `512^(−0.5) = 1/√512`. `√512 = √(256·2) = 16√2 ≈ 22.627417` (six decimal places, rounding only after multiplication). So `512^(−0.5) ≈ 0.0441942`.
2. `4000^(−1.5) = 1/(4000 · √4000)`. `√4000 ≈ 63.245553` (because `63.245553² ≈ 4000.000`). `4000 · 63.245553 = 252982.212 ≈ 252982.21` (two decimal places). So `4000^(−1.5) ≈ 3.952847·10⁻⁶`.

Step 1.

3. First candidate: `1^(−0.5) = 1`.
4. Second candidate: `1 · 3.952847·10⁻⁶ = 3.952847·10⁻⁶`.
5. The smaller: `3.952847·10⁻⁶`.
6. `lrate ≈ 0.0441942 · 3.952847·10⁻⁶ ≈ 1.746928·10⁻⁷`.

Step 4000.

7. First candidate: `4000^(−0.5) = 1/√4000 ≈ 0.0158114`.
8. Second candidate: `4000 · 4000^(−1.5) = 4000^(1 − 1.5) = 4000^(−0.5) ≈ 0.0158114`. (Add exponents of the same base.) The two are equal.
9. `lrate ≈ 0.0441942 · 0.0158114 ≈ 6.98771·10⁻⁴`. This is the peak.

Step 16000.

10. First candidate: `16000^(−0.5) = 1/√16000 ≈ 1/126.491106 ≈ 0.00790569`.
11. Second candidate: `16000 · 3.952847·10⁻⁶ ≈ 0.0632456`.
12. The smaller: `0.00790569`.
13. `lrate ≈ 0.0441942 · 0.00790569 ≈ 3.49386·10⁻⁴`.
14. Check by a different route: after the peak the rate falls like `1/√step`. Step 16000 is 4 times step 4000, so the rate must be `1/√4 = 1/2` of the peak: `6.98771·10⁻⁴ / 2 = 3.493855·10⁻⁴ ≈ 3.49386·10⁻⁴` (six significant digits). The same.

Where the peak is, by algebra.

15. Set the two candidates equal: `s^(−0.5) = s · w^(−1.5)`.
16. Multiply both sides by `s^(0.5)` and by `w^(1.5)`: `w^(1.5) = s^(1.5)`.
17. Raise both sides to the power `2/3` (both are positive): `w = s`. The peak is at `step_num = warmup_steps`, and its height is `d_model^(−0.5) · warmup_steps^(−0.5)`.

The evaluation numbers of the study (from this folder's [README](README.md)): seed 2 reached greedy token accuracy 0.994792 and exact accuracy 0.979167 on 48 test sequences of 4 tokens.

18. Tokens: `48 · 4 = 192`.
19. Correct tokens: `0.994792 · 192 ≈ 191.0`, so 191 of 192, one wrong token.
20. Exact sequences: `0.979167 · 48 ≈ 47.0`, so 47 of 48.
21. Consistent: one wrong token makes exactly one sequence inexact. Exact accuracy is the stricter measure, because one token error fails the whole sequence.

**In Python, line by line.**

<!-- run:DOC03-26 -->
```python
import torch


def lrate(step, d_model=512, warmup=4000):
    return d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


print("512**-0.5 =", round(512 ** -0.5, 7), "  4000**-1.5 =", f"{4000 ** -1.5:.6e}")
for step in (1, 4000, 16000):
    a, b = step ** -0.5, step * 4000 ** -1.5
    print(f"step {step:6d}: candidates {a:.6e} and {b:.6e} -> lrate {lrate(step):.6e}")
print("peak / value at 16000 =", round(lrate(4000) / lrate(16000), 10))
print("largest over steps 1..20000 at step", max(range(1, 20001), key=lrate))

model = torch.nn.Linear(1, 1)
opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lrate(s + 1))
seen = {}
for step in range(1, 16001):
    if step in (1, 4000, 16000):
        seen[step] = opt.param_groups[0]["lr"]
    opt.step()
    sched.step()
print("torch LambdaLR:", {k: f"{v:.6e}" for k, v in seen.items()})
print("token accuracy 191/192 =", round(191 / 192, 6), "  exact 47/48 =", round(47 / 48, 6))
```

<!-- out:DOC03-26 -->
```text
512**-0.5 = 0.0441942   4000**-1.5 = 3.952847e-06
step      1: candidates 1.000000e+00 and 3.952847e-06 -> lrate 1.746928e-07
step   4000: candidates 1.581139e-02 and 1.581139e-02 -> lrate 6.987712e-04
step  16000: candidates 7.905694e-03 and 6.324555e-02 -> lrate 3.493856e-04
peak / value at 16000 = 2.0
largest over steps 1..20000 at step 4000
torch LambdaLR: {1: '1.746928e-07', 4000: '6.987712e-04', 16000: '3.493856e-04'}
token accuracy 191/192 = 0.994792   exact 47/48 = 0.979167
```

- Lines 4 and 5: equation (3), one line, with the paper's two constants as defaults. `**` is Python's power operator, so `step ** -0.5` is `step^(−0.5)`.
- Lines 8 to 11: the constants and the two candidates at steps 1, 4000 and 16000, matching steps 1 to 13.
- Line 12: the peak is exactly twice the value at step 16000 (step 14).
- Line 13: a brute-force search over the first 20000 steps finds the largest rate at step 4000 (step 17).
- Lines 15 to 24: the same schedule driving a real PyTorch optimiser. With base rate 1.0, `LambdaLR` sets the rate to `1.0 · lambda(s)`, where s counts calls to `sched.step()` from 0; `lrate(s + 1)` makes the first update use step 1, the convention of `make_optimizer_and_scheduler` in `code/transformer.py` (line 329). The rates the optimiser actually used at updates 1, 4000 and 16000 match the hand values. (`opt.step()` runs with no gradients and changes nothing; it is there because PyTorch expects the optimiser to step before the scheduler.)
- Line 25: steps 19 and 20.

**Picture.**

![The learning rate of equation (3) for d_model = 512 and warmup 4000, plotted against the step from 1 to 40000: a straight rise to a peak of about 7.0e-4 at step 4000, then a slow fall. Three marked points are labelled with their values at steps 1, 4000 and 16000; a dashed vertical line marks the end of warm-up.](../../figures/DOC03_lr_schedule.png)

The horizontal axis is the update number, the vertical axis the learning rate. Find the dashed line at step 4000 first: left of it the curve is the straight line `step · d_model^(−0.5) · 4000^(−1.5)`, right of it the curve `d_model^(−0.5)/√step`. The three marked points are the hand values; the point at step 16000 is at half the peak's height. Conclude: the schedule starts with very small steps (step 1's rate is about 4000 times smaller than the peak), which protects the early updates while Adam's moment estimates are still poor, and then decays slowly.

**Common mistake.** Counting steps from 0. Equation (3) at step 0 divides by zero.

<!-- run:DOC03-27 -->
```python
import numpy as np


def lrate(step, d_model=512, warmup=4000):
    return d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


try:
    print(lrate(0))
except ZeroDivisionError as e:
    print(type(e).__name__ + ":", e)
print("guarded, as in code/transformer.py:", lrate(max(0, 1)))

with np.errstate(divide="ignore"):
    s = np.float64(0.0)
    print("NumPy at step 0: step**-0.5 =", s ** -0.5, "  min(...) =", min(s ** -0.5, s * 4000 ** -1.5))
```

<!-- out:DOC03-27 -->
```text
ZeroDivisionError: 0.0 cannot be raised to a negative power
guarded, as in code/transformer.py: 1.746928107421711e-07
NumPy at step 0: step**-0.5 = inf   min(...) = 0.0
```

Python raises `ZeroDivisionError` for `0 ** -0.5`. With a NumPy number the same expression gives `inf` and only a warning (silenced here with `np.errstate` to keep the output clean), and then `min(inf, 0.0)` returns 0.0: the first update silently uses rate 0. That is worse than an error, because nothing stops the run. How to notice it: print the rate of the first three updates. The repair is to start counting at 1, as `noam_lr` in `code/transformer.py` does with `step = max(step, 1)` (line 320).

**Why a researcher cares.** Warm-up followed by decay is still the standard shape of a Transformer learning-rate schedule, and a missing or too-short warm-up is a classic cause of a run that diverges in its first few hundred steps. When you reproduce a paper, the schedule is part of the method: the recreation here states that it replaced equation (3) by a constant rate, and its results cannot speak for the paper's schedule.

## 15. Work, limits, and research interpretation

With source length S, target length T, attention scores occupy O(B*H*S²) encoder, O(B*H*T²) decoder self, and O(B*H*T*S) cross entries. The notation O describes growth while suppressing constant factors; it is not measured wall time. Feature projection and feed-forward work also matter: roughly O(B*length*D²) and O(B*length*D*F). Increasing heads at fixedD decreases head width, but does not remove the quadratic position-pair arrays.

Training positions can be computed together because the reference prefix and causal dependencies are fixed. Generation still takes one output decision per step. Our implementation recomputes encoder and prefix; its simplicity is suitable for reading derivatives and unsuitable for claiming efficient serving. All experiment compute is CPU float64; the paper's GPU throughput and translation claims are outside its evidence.

Three seeds expose some initialization variation but are not enough to establish robust population effects. A synthetic finite task has no distribution shift from tokenization, natural language, or length. Successful loss reduction can coexist with poor held-out behavior; successful finite differences can coexist with a flawed data split. A correct model mechanism is not a completed advanced ML/DL curriculum. The report must preserve these distinctions, including unsuccessful runs.

### Step by step: reading the paper's Table 1

Section 15 of the tutorial counts the work of the recreation. The paper makes the same kind of argument in its section 4, "Why Self-Attention", with Table 1. This part reads Table 1 aloud row by row, computes one entry of each column by hand, counts the multiplications of real loops to confirm the self-attention and recurrent entries, and shows where the two costs cross. The long course counts parameters and cost of multi-head attention in [Part 3, section 3.13](../../../tutorial/00_transformer_line_by_line_3_multi_head_attention.md); the main [chapter 5, section 5.5](../../../tutorial/05_sequences_before_transformers.md) explains recurrent networks, the row Table 1 compares against.

**The paper's words.** Table 1's caption: "Maximum path lengths, per-layer complexity and minimum number of sequential operations for different layer types. n is the sequence length, d is the representation dimension, k is the kernel size of convolutions and r the size of the neighborhood in restricted self-attention."

| Layer Type | Complexity per Layer | Sequential Operations | Maximum Path Length |
| --- | --- | --- | --- |
| Self-Attention | O(n² · d) | O(1) | O(1) |
| Recurrent | O(n · d²) | O(n) | O(n) |
| Convolutional | O(k · n · d²) | O(1) | O(log_k(n)) |
| Self-Attention (restricted) | O(r · n · d) | O(1) | O(n/r) |

Section 4 then says: "self-attention layers are faster than recurrent layers when the sequence length n is smaller than the representation dimensionality d, which is most often the case with sentence representations used by state-of-the-art models in machine translations".

**Say it aloud.** The three columns first, then the rows.

- "Complexity per layer": "how the number of arithmetic operations in one layer grows with n and d". `O(n² · d)` is read "order n squared d": "grows like n squared times d, ignoring constant factors".
- "Sequential operations": "how many steps must happen one after another, however many processors you have".
- "Maximum path length": "the largest number of layer steps a signal must travel between any two positions, forwards or backwards". The paper's reason for caring: "The shorter these paths between any combination of positions in the input and output sequences, the easier it is to learn long-range dependencies" (section 4).
- Row 1: "self-attention costs order n squared d, needs a constant number of sequential steps, and connects any two positions in one step."
- Row 2: "a recurrent layer costs order n d squared, needs n steps in sequence, and a signal from the first position to the last passes through n steps."
- Row 3: "a convolutional layer with kernel k costs order k n d squared, runs in parallel, and with dilated kernels needs order log base k of n layers to connect all positions."
- Row 4: "self-attention restricted to a window of r neighbours costs order r n d, and needs order n over r steps to cross the sequence."
- Do not say "O(1) means it is free". It means the number of sequential steps does not grow with n; each step can still be large.

**How to think about it.**

1. What is being compared? Growth rates, not measured times. The tutorial: "The notation O describes growth while suppressing constant factors; it is not measured wall time."
2. Where does `n² · d` come from? The score table has `n × n` entries, and each entry is a dot product of length d. The weighted sum `A V` costs the same again: `n × n` weights times d coordinates.
3. Where does `n · d²` come from? A recurrent step multiplies a `d`-wide state by a `d × d` matrix (`d²` multiplications), once per position (n times).
4. Which costs are being compared? The representative terms obey `n² d < n d²` exactly when `n < d` (divide by positive `n d`). The two attention products counted below cost `2n²d`, so those loop counts obey `2n²d < nd²` exactly when `n < d/2`. At `n = 3, d = 4`, the counts are 72 and 48 even though `n < d`. Neither comparison includes the four attention projections (`4nd²` multiplications), softmax, or a full recurrent cell; neither establishes a wall-time crossover.
5. What is it NOT saying? That self-attention is always faster: for long sequences (`n > d`) the `n²` term dominates, which is why the paper mentions the restricted variant and why later research on long contexts exists.

**Before the convolution row.** A **convolution** applies the same learned local weighted sum at each position. A width-k **kernel** has k taps: k input positions contribute to one output. With d input and d output features, each tap uses a `d × d` matrix, giving `knd²` multiplications across n positions. **Dilation** spaces the taps apart. For a concrete causal width-3 stack, layer l uses spacing `3^(l−1)`: 1, then 3, then 9, then 27. One layer spans 3 original positions; the next combines three adjacent spans of 3, so spans 9; then 27; then 81. In general `R_L = 1 + (k−1)(1 + k + ... + k^(L−1)) = k^L`. To span n positions choose `k^L ≥ n`, or `L ≥ log_k(n)`. This example explains the logarithmic growth; it assumes geometrically increasing dilation, not an arbitrary dilated stack. A causal stack connects earlier inputs to later outputs, not both directions.

**By hand, every step.** Compute the first two rows for `n = 50` tokens and `d = 512` (the base model's width).

1. Self-attention scores: `n² · d = 50 · 50 · 512 = 2500 · 512 = 1,280,000` multiplications for `Q Kᵀ`.
2. The weighted sum `A V` costs the same, `1,280,000`; together `2,560,000`. (The constant 2 disappears inside O.)
3. Recurrent: `n · d² = 50 · 512 · 512 = 50 · 262,144 = 13,107,200` multiplications.
4. Ratio of the representative terms: `13,107,200 / 1,280,000 = 10.24`, which is `d/n = 512/50 = 10.24`. (Divide `n d²` by `n² d`.) For the two-product loop count the ratio is `13,107,200/2,560,000 = 5.12`.
5. Sequential steps: self-attention computes all 50 rows at once, a constant number of steps; the recurrent layer needs 50 steps, one per position.
6. Path length from position 1 to position 50: self-attention, 1 step (query 50 reads key 1 directly); recurrent, 49 steps (the state passes through positions 2, 3, ..., 50).
7. Convolution with kernel `k = 3`, dilated: `log_3(50)`. `3³ = 27 < 50 ≤ 81 = 3⁴`, so 4 layers span at least 50 positions under the dilation schedule above (round up).
8. Check step 4 by a different route: the two representative terms are equal when `n = d = 512`; at `n = 512`, `n² d = n d² = 512³ = 134,217,728`.

**In Python, line by line.** Count the multiplications of plain loops that compute the two layers, and compare with the formulas.

<!-- run:DOC03-28 -->
```python
import math


def count_attention(n, d):
    mults = 0
    for i in range(n):             # every query
        for j in range(n):         # every key: one score
            mults += d             # dot product of length d
    for i in range(n):             # every output row
        for j in range(n):         # every weight
            mults += d             # weight times a value row of length d
    return mults


def count_recurrent(n, d):
    mults = 0
    for t in range(n):             # one step per position, in order
        mults += d * d             # d-wide state times a d-by-d matrix
    return mults


for n, d in ((3, 4), (8, 4), (50, 512)):
    a, r = count_attention(n, d), count_recurrent(n, d)
    print(f"n={n:3d} d={d:3d}: attention {a:10,d} (2*n*n*d = {2 * n * n * d:10,d})   "
          f"recurrent {r:11,d} (n*d*d = {n * d * d:11,d})")
print("n^2 d at n=50, d=512:", f"{50 * 50 * 512:,}", "  ratio n d^2 / n^2 d =", 50 * 512 * 512 / (50 * 50 * 512))
print("equal at n = d = 512:", 512 ** 2 * 512 == 512 * 512 ** 2, " path length conv k=3, n=50:", math.ceil(math.log(50, 3)))
```

<!-- out:DOC03-28 -->
```text
n=  3 d=  4: attention         72 (2*n*n*d =         72)   recurrent          48 (n*d*d =          48)
n=  8 d=  4: attention        512 (2*n*n*d =        512)   recurrent         128 (n*d*d =         128)
n= 50 d=512: attention  2,560,000 (2*n*n*d =  2,560,000)   recurrent  13,107,200 (n*d*d =  13,107,200)
n^2 d at n=50, d=512: 1,280,000   ratio n d^2 / n^2 d = 10.24
equal at n = d = 512: True  path length conv k=3, n=50: 4
```

- Lines 4 to 12: the two loops of attention. The first double loop is `Q Kᵀ` (n · n dot products of length d); the second is `A V`. Each loop body adds the number of multiplications it would do.
- Lines 15 to 19: the recurrent layer, one `d × d` matrix–vector product per position. The loop over t cannot run its steps at the same time, because step t needs the state from step t − 1: that is the "O(n) sequential operations" column.
- Lines 22 to 25: the counts equal `2 n² d` and `n d²` for three sizes.
- Lines 26 and 27: steps 1, 4, 7 and 8.

**Picture.**

![Two curves of representative complexity terms against the sequence length n from 1 to 10,000, both axes logarithmic, for d = 512: the self-attention curve n squared d is a steeper line, the recurrent curve n d squared a shallower line; they cross at n = 512, marked by a dashed vertical line. A marker at n = 50 shows the hand values 1.28 million and 13.1 million.](../../figures/DOC03_table1_cost.png)

Both axes are logarithmic, so a power law is a straight line: the self-attention line has slope 2 (it grows like n²), the recurrent line slope 1. Find the crossing at `n = d = 512` first: the plotted terms `n²d` and `nd²` are equal there. The markers at `n = 50` are steps 1 and 3. These are representative terms with constants suppressed, not full layer counts. DOC03-28 counts both attention products, `2n²d`, so its counts cross at `n = d/2 = 256`. Conclude: Table 1 compares growth rates. Constants, projections and hardware matter when claiming one implementation is faster.

**Common mistake.** Assuming more heads increase the matrix-product multiplication count at fixed total width d. For `Q Kᵀ` alone, H heads of width `d/H` use `n² · (d/H)` multiplications each, or `n²d` together. The value product costs the same again, giving `2n²d`. DOC03-29 counts only the score product; softmax work, memory and measured runtime can still grow with H.

<!-- run:DOC03-29 -->
```python
n, d = 50, 512
for H in (1, 2, 8, 16):
    per_head = n * n * (d // H)
    print(f"H={H:2d}: per head {per_head:9,d}   all heads {H * per_head:9,d}")
```

<!-- out:DOC03-29 -->
```text
H= 1: per head 1,280,000   all heads 1,280,000
H= 2: per head   640,000   all heads 1,280,000
H= 8: per head   160,000   all heads 1,280,000
H=16: per head    80,000   all heads 1,280,000
```

The total stays at 1,280,000 for every H. How to notice the mistake: write the cost as a product of the shapes and cancel. What does grow with H is the number of score tables stored (`H · n²` numbers), a memory cost, not a multiplication cost. The tutorial says the same: "Increasing heads at fixed D decreases head width, but does not remove the quadratic position-pair arrays."

**Why a researcher cares.** The `n²` in the first row is the reason a large share of Transformer research since 2017 exists: methods that compute attention in blocks to save memory, attention restricted to windows (the table's fourth row), and other designs for long contexts. Being able to derive each entry of Table 1 from loop counts, as above, is how you check such a paper's own cost claims.

## Translation practice

Translate “each query chooses a distribution over permitted key positions, then mixes their values” into `a=softmax(mask(QK^T/sqrt(K))); o=aV`; into NumPy it is masked scores, stable exponential normalization over axis-1, then `weights @ v`. Spoken math should identify the normalization axis and the boolean mask's meaning, not merely read symbols.

Repair this sentence: “The mask makes the targets unavailable, so shifting is optional.” Correct explanation: a causal mask excludes later decoder positions, while an unshifted decoder's current row still contains its label. Right shift removes that current-label input; the diagonal then contains the preceding label or BOS. Both enforce the intended prefix dependence.

Repair “layer normalization makes every output have variance one.” Its normalized internal row has variance v/(v+epsilon); learned coordinate gains and biases change the output further. Normalization operates across feature coordinates independently per row.

## Checkpoint

Before running, explain a full trace aloud: source IDs select embeddings; scale and positions form encoder rows; encoder attention, residual norms, and feed-forward create memory; shifted prefix rows go through causal attention; cross-attention reads memory; decoder feed-forward and output projection supply logits; token CE supplies a scalar; every local derivative propagates backward; Adam updates coordinates. Then predict one boundary: equal keys produce equal unmasked attention weights, a constant normalization row produces beta, and no permitted keys is rejected.

## Exercises

Work all24 [exercises](EXERCISES.md), predicting before execution and explaining each boundary case.

## Worked solutions

Check the complete [solutions](SOLUTIONS.md), then read the frozen [protocol](PROTOCOL.md), inspect [model.py](model.py), and compare the actual report (not included in public edition). The interactive Transformer study (not included in public edition) lets you predict scores, probability normalization, weighted values, and label visibility under masks and right shifting before changing the controls. Its hand calculations illustrate mechanisms; it does not run training or replace the recorded experiment.

## 17. Runnable hand checks

These independent small calculations connect the notation to Python. They do not call the trained model. Predict the printed values first, then explain which identity or derivative each output checks. Each block is self-contained and needs only the existing environment.

```python
import math
z = [1000.0, 1000.0 + math.log(3.0)]
m = max(z)
e = [math.exp(value - m) for value in z]
p = [value / sum(e) for value in e]
g = [2.0, -1.0]
weighted_mean = sum(a * b for a, b in zip(p, g))
dz = [a * (b - weighted_mean) for a, b in zip(p, g)]
print("softmax:", " ".join(f"{value:.6f}" for value in p))
print("reverse:", " ".join(f"{value:.6f}" for value in dz))
```

Expected stdout:

```text
softmax: 0.250000 0.750000
reverse: 0.562500 -0.562500
```

```python
import math
import numpy as np
q = np.array([[1.0]])
k = np.array([[0.0], [math.log(3.0)]])
v = np.array([[2.0], [6.0]])
scores = q @ k.T / math.sqrt(q.shape[-1])
weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
weights /= weights.sum(axis=-1, keepdims=True)
print(f"attention: {(weights @ v)[0, 0]:.6f}")
keep = np.array([[True, False]])
scores = np.where(keep, scores, -np.inf)
masked = np.exp(scores - scores.max(axis=-1, keepdims=True))
masked /= masked.sum(axis=-1, keepdims=True)
print(f"masked: {(masked @ v)[0, 0]:.6f}")
```

Expected stdout:

```text
attention: 5.000000
masked: 2.000000
```

```python
import numpy as np
r = np.array([1.0, 3.0])
centered = r - r.mean()
variance = np.mean(centered * centered)
a = 1.0 / np.sqrt(variance + 0.25)
n = centered * a
incoming = np.array([1.0, 0.0])
dr = a * (incoming - incoming.mean() - n * np.mean(incoming * n))
print("normalized:", " ".join(f"{x:.6f}" for x in n))
print("reverse:", " ".join(f"{x:.6f}" for x in dr))
print(f"variance: {np.mean(n * n):.6f}")
```

Expected stdout:

```text
normalized: -0.894427 0.894427
reverse: 0.089443 -0.089443
variance: 0.800000
```

```python
import math
frequencies = [1.0, 0.01]
for position in (0, 1):
    row = []
    for frequency in frequencies:
        row.extend([math.sin(position * frequency), math.cos(position * frequency)])
    print(f"position {position}:", " ".join(f"{x:.6f}" for x in row))
target = [2, 4, 1, 3]
decoder = [0] + target[:-1]
print("shifted:", decoder)
```

Expected stdout:

```text
position 0: 0.000000 1.000000 0.000000 1.000000
position 1: 0.841471 0.540302 0.010000 0.999950
shifted: [0, 2, 4, 1]
```

### Step by step: the runnable hand checks

The four blocks above are the tutorial's own checks; they are not marked for this layer's checker, and the folder's `example_stdout.json` records their outputs. This part says what each block tests, in one sentence you can speak, and then runs all four together with assertions for their computed results at the displayed precision. These assertions check the calculations; the layer checker separately compares the marked snippet's actual stdout with its saved output block.

**Say it aloud.**

- Block 1: "the softmax of zero and log three is one quarter and three quarters even after adding a thousand to both scores, and its backward product with g equals two, minus one is nine sixteenths, minus nine sixteenths."
- Block 2: "attention of query one over keys zero and log three with values two and six is five; masking the second key leaves only value two."
- Block 3: "layer normalisation of one, three with epsilon a quarter gives minus and plus zero point eight nine four, its backward product with one, zero is plus and minus zero point zero eight nine, and the normalised row's variance is zero point eight, not one."
- Block 4: "the position rows of a width-4 model at positions zero and one, and the right shift of two, four, one, three into zero, two, four, one."

**How to think about it.** Each block checks one identity of the tutorial, on numbers where the answer is known exactly: `ln 3` makes the probabilities exactly 1/4 and 3/4; epsilon 0.25 makes `v/(v+ε) = 1/1.25 = 0.8` exactly. Choosing inputs whose outputs are exact fractions is a deliberate technique: a wrong formula then shows up as a wrong simple number, not as a small drift in the sixth digit. What the blocks do not check: the trained model, the data, or any shape larger than two.

**By hand, every step.** Block 3's variance line, which surprises most readers.

1. `r = [1, 3]`; mean 2; centred `c = [−1, 1]`; population variance `v = (1 + 1)/2 = 1`.
2. `a = 1/sqrt(v + 0.25) = 1/sqrt(1.25)`.
3. `n = c·a`, so `n² = c²·a² = [1, 1]/1.25 = [0.8, 0.8]`.
4. `mean(n²) = 0.8`. The tutorial's statement "normalized n has variance v/(v+epsilon)" with `v = 1`, `ε = 0.25` gives `1/1.25 = 0.8`. The same.

**In Python, line by line.**

<!-- run:DOC03-30 -->
```python
import math

import numpy as np

# block 1: shifted softmax and its backward product
z = [1000.0, 1000.0 + math.log(3.0)]
e = [math.exp(v - max(z)) for v in z]
p = [v / sum(e) for v in e]
g = [2.0, -1.0]
mean = sum(a * b for a, b in zip(p, g))
dz = [a * (b - mean) for a, b in zip(p, g)]
assert [round(x, 6) for x in p] == [0.25, 0.75] and [round(x, 6) for x in dz] == [0.5625, -0.5625]

# block 2: attention and the masked version
q, k, v = np.array([[1.0]]), np.array([[0.0], [math.log(3.0)]]), np.array([[2.0], [6.0]])
s = q @ k.T
w = np.exp(s - s.max()) / np.exp(s - s.max()).sum()
assert round(float((w @ v)[0, 0]), 6) == 5.0
s_masked = np.where(np.array([[True, False]]), s, -np.inf)
w_masked = np.exp(s_masked - s_masked.max()) / np.exp(s_masked - s_masked.max()).sum()
assert float((w_masked @ v)[0, 0]) == 2.0

# block 3: layer normalisation, epsilon 0.25
r = np.array([1.0, 3.0])
c = r - r.mean()
a = 1.0 / np.sqrt(np.mean(c * c) + 0.25)
n = c * a
dr = a * (np.array([1.0, 0.0]) - 0.5 - n * np.mean(np.array([1.0, 0.0]) * n))
assert [round(x, 6) for x in n] == [-0.894427, 0.894427]
assert round(float(np.mean(n * n)), 6) == 0.8
assert [round(x, 6) for x in dr] == [0.089443, -0.089443]
assert [round(x, 7) for x in dr] == [0.0894427, -0.0894427]
print("block 3 reverse:", np.round(dr, 7))

# block 4: positions and the shift
rows = [[f(pos * fr) for fr in (1.0, 0.01) for f in (math.sin, math.cos)] for pos in (0, 1)]
assert rows[0] == [0.0, 1.0, 0.0, 1.0]
assert [round(x, 6) for x in rows[1]] == [0.841471, 0.540302, 0.01, 0.99995]
target = [2, 4, 1, 3]
assert [0] + target[:-1] == [0, 2, 4, 1]
print("all four hand checks hold")
```

<!-- out:DOC03-30 -->
```text
block 3 reverse: [ 0.0894427 -0.0894427]
all four hand checks hold
```

- Lines 5 to 12: block 1. The `assert` compares the rounded results with the tutorial's expected output; if a formula were wrong the program would stop with `AssertionError`.
- Lines 14 to 21: block 2. Line 21 compares with exactly 2.0: with one key left, its weight is exactly 1 and the output is exactly the value.
- Block 3: `dr` uses the backward formula with incoming derivative `[1, 0]`, whose mean is 0.5. The assertions check both normalised entries, `mean(n²)`, and both reverse entries at six decimals (the original display) and seven decimals (this snippet's display).
- Block 4: the list comprehension builds `[sin, cos]` for each frequency. The assertions check all four entries at each position and the complete shifted target list.
- The final line prints only if every assertion held.

**Why a researcher cares.** Assertions turn a printed check into a test: the folder's [test_model.py](test_model.py) does the same for the whole model. When you rebuild a paper, write the exact-value checks first (inputs chosen so that the outputs are simple fractions), then the finite-difference checks of section 13, then train; each stage catches errors the next stage would hide.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever you meet an attention layer in a paper or in code.

1. **Who asks and who answers?** Which tensor supplies the queries, which supplies the keys and values? Self-attention (the same table), cross-attention (decoder queries, encoder memory)?
2. **Shapes.** Write `Q (…, T, d_k)`, `K (…, S, d_k)`, `V (…, S, d_v)`, scores `(…, T, S)`. Do the widths that must match, match?
3. **Axis.** Along which axis is the softmax taken? It must be the key axis; each row of weights sums to 1.
4. **Scale.** What divides the scores? `√d_k` in the paper. If something else, what keeps the score variance from drifting with the width?
5. **Mask.** Which edges are forbidden, and how: `−∞`, the most negative finite number, or a multiplication (wrong)? Does every row keep at least one key? Is the decoder input shifted?
6. **Heads.** How is the width cut into heads (reshape, then transpose)? Do the heads mix before the output projection?
7. **Wrapper.** Residual first and normalise after (post-norm, the paper), or normalise inside (pre-norm)? Population variance? Which epsilon?
8. **Evidence.** What does the paper show (translation scores on stated data), what does it suspect (the footnote's "we suspect"), what does it hypothesise (relative positions), and what would test each?

### Where this lives in real systems

Every pointer below was opened and checked on 2026-12-08.

- Equation (1): `code/transformer.py`, function `scaled_dot_product_attention`, lines 49 to 69; the score line is line 57, the mask line 63 (filled with `torch.finfo(...).min`, with a comment explaining why not `−∞`), the softmax line 64.
- Multi-head attention: `code/transformer.py`, class `MultiHeadAttention`, lines 75 to 109; the split is line 98.
- Equation (2): `code/transformer.py`, class `PositionwiseFeedForward`, lines 113 to 123.
- `LayerNorm(x + Sublayer(x))`: `code/transformer.py`, class `SublayerConnection`, lines 129 to 143, with a `pre_norm` switch.
- Embeddings times `√d_model`: line 222; the sine and cosine table: lines 232 to 238; the causal mask: line 256.
- Equation (3): `noam_lr`, lines 318 to 321; the scheduler that uses it: lines 324 to 330.
- The NumPy recreation with every derivative by hand: [model.py](model.py) in this folder (`attention_forward` and `attention_backward`, `sinusoidal_positions`, `layer_norm_forward` and `layer_norm_backward`).
- The main chapters on the same paper: [chapter 6](../../../tutorial/06_attention_intuition.md) (attention by hand in section 6.3, masking in 6.5, heads in 6.6) and [chapter 7](../../../tutorial/07_transformer_architecture.md) (the whole architecture, with post-LN versus pre-LN in section 7.12).
- The long road through the same code: [The Transformer, line by line, Part 0](../../../tutorial/00_transformer_line_by_line_0_map_and_how_to_read.md), with its map of which part owns which line.

### A small investigation

The paper's footnote argues about the variance of the scores, and section 6 above measured that. But the paper's actual worry is about gradients: dot products that "grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients". That claim is one step further, and it can be measured directly.

- **Prediction, written before running.** For random queries and keys (independent, mean 0, variance 1) over 8 keys, the size of the softmax Jacobian (measured by its Frobenius norm, the square root of the sum of its squared entries) falls steadily as `d_k` grows when the scores are not scaled, and stays roughly constant when they are divided by `√d_k`.
- **Method.** For `d_k` = 1, 4, 16, 64, 256, 1024: draw 2000 queries and 8 keys per query (seed 0), compute the scores with and without the `1/√d_k` factor, the softmax, its Jacobian `p_i(δ_ij − p_j)` for each query, and the average Frobenius norm.
- **Criterion, decided before running.** The prediction passes if (a) the unscaled norm at `d_k = 1024` is less than one quarter of its value at `d_k = 1`, and (b) the scaled norm stays within 10 % of its value at `d_k = 1` for every `d_k`.

<!-- run:DOC03-31 -->
```python
import numpy as np

rng = np.random.default_rng(0)
eye = np.eye(8)
print(" d_k   Jacobian norm: unscaled   scaled")
results = {}
for d_k in (1, 4, 16, 64, 256, 1024):
    q = rng.standard_normal((2000, d_k))
    k = rng.standard_normal((2000, 8, d_k))
    s = np.einsum("nd,nkd->nk", q, k)
    row = []
    for scores in (s, s / np.sqrt(d_k)):
        p = np.exp(scores - scores.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        J = p[:, :, None] * (eye[None] - p[:, None, :])
        row.append(np.sqrt((J ** 2).sum(axis=(1, 2))).mean())
    results[d_k] = row
    print(f"{d_k:5d} {row[0]:24.4f} {row[1]:8.4f}")
a = results[1024][0] < results[1][0] / 4
b = all(abs(r[1] / results[1][1] - 1) <= 0.10 for r in results.values())
print("criterion (a) unscaled falls below a quarter:", a, "  (b) scaled within 10%:", b)
```

<!-- out:DOC03-31 -->
```text
 d_k   Jacobian norm: unscaled   scaled
    1                   0.3500   0.3500
    4                   0.3372   0.3589
   16                   0.2484   0.3644
   64                   0.1527   0.3657
  256                   0.0831   0.3668
 1024                   0.0442   0.3665
criterion (a) unscaled falls below a quarter: True   (b) scaled within 10%: True
```

How the snippet works: `p[:, :, None] * (eye[None] - p[:, None, :])` builds, for each of the 2000 queries, the 8-by-8 matrix with entries `p_i(δ_ij − p_j)` by broadcasting (section 5's Jacobian, many at once); `(J ** 2).sum(axis=(1, 2))` adds the squared entries of each matrix.

- **Result.** The unscaled norm falls from 0.3500 at `d_k = 1` to 0.0442 at `d_k = 1024`, an eighth of its starting value, so criterion (a) holds. The scaled norm stays between 0.3500 and 0.3668, within 5 % of its starting value, so criterion (b) holds. The prediction passes.
- **What would have changed my mind.** If the unscaled norm failed criterion (a), these draws would not support the predicted fall in softmax sensitivity; that would not identify another cause of slow learning. If the scaled norm failed criterion (b), that would reject the additional prediction about Jacobian norms. It would not refute `Var((q·k)/√d_k) = d_k/d_k = 1` under the footnote's assumptions, or establish that `√d_k` is the wrong variance-normalising divisor. Equal variance does not fix the whole score distribution or its nonlinear softmax statistics, as section 6 explains.
- **What this shows and does not show.** It shows the mechanism the paper suspects, under the footnote's random-vector assumptions: without scaling, wide heads give nearly one-hot softmax rows and a Jacobian about eight times smaller at `d_k = 1024`. It does not show that trained models fail without scaling, and it says nothing about the paper's comparison with additive attention, which rests on its reference [3]. A falling Jacobian norm is a reason to expect slower learning, not a measurement of it; that would need a training run with and without the factor.

### Say it in one minute

Practise this aloud until you can say it without reading.

"The Transformer replaces recurrence by attention. Each token's row is turned into a query, a key and a value by learned matrices. For every query, the scores are its dot products with all keys, divided by the square root of the key width; a softmax over the keys turns each row of scores into weights that sum to one, and the output is the weighted average of the values. That is equation (1). The division keeps the score variance near one when the coordinates are independent with mean zero and variance one; without it, wide heads give nearly one-hot weights and almost no gradient. The decoder sets forbidden scores to minus infinity so that a position cannot read later positions, and its input is the target shifted right by one, so it cannot read its own answer either. Multi-head attention cuts the width into several heads, runs attention in each, and joins them with one more matrix. Each attention block and each position-wise feed-forward block is wrapped as layer norm of x plus the block of x. Sines and cosines of many frequencies, added to the embeddings, give every position a distinct row. Training uses cross-entropy on next-token probabilities and a learning rate that warms up linearly for four thousand steps and then decays like one over the square root of the step. Table 1's argument: self-attention connects any two positions in one step, and has a representative cost term n squared d against a recurrent layer's n d squared. The representative terms cross at n equals d; our two-product counts cross at n equals d over two. Constants and projections matter for full implementations."

## More practice, fully worked

Work each problem on paper before you read its solution. The problems go from routine to hard.

**Problem 1 (by hand: one query, two keys).** One query `q = [2, 0]`, keys `k_1 = [1, 0]`, `k_2 = [0, 1]`, values `v_1 = [4]`, `v_2 = [0]`, `d_k = 2`. Compute the scores, the scaled scores, the weights and the output.

*Solution.*

1. `q·k_1 = 2·1 + 0·0 = 2`; `q·k_2 = 2·0 + 0·1 = 0`.
2. Scale by `1/√2`: `2/√2 = √2 ≈ 1.414214`; `0/√2 = 0`.
3. Exponentials: `e^1.414214 ≈ 4.113250`; `e⁰ = 1`; sum `5.113250`.
4. Weights: `4.113250/5.113250 ≈ 0.804430`; `1/5.113250 ≈ 0.195570`.
5. Output: `0.804430·4 + 0.195570·0 ≈ 3.217719`.
6. Check: the output lies between the two values 0 and 4, closer to 4 because the first key matches the query better.

**Problem 2 (by hand: a wider position row).** For `D = 8`, list the four frequencies `1/10000^(2i/D)` and compute `PE(2, 2)` and `PE(2, 3)` (position 2, channels 2 and 3).

*Solution.*

1. Pairs `i = 0, 1, 2, 3`; exponents `2i/8 = 0, 1/4, 1/2, 3/4`.
2. `10000^0 = 1`; `10000^(1/4) = 10` (because `10⁴ = 10000`); `10000^(1/2) = 100`; `10000^(3/4) = 1000`.
3. Frequencies: `1, 0.1, 0.01, 0.001`.
4. Channels 2 and 3 belong to pair `i = 1`, frequency 0.1; the angle at position 2 is `2·0.1 = 0.2`.
5. `PE(2, 2) = sin(0.2) ≈ 0.2 − 0.008/6 ≈ 0.198667` by the cubic series, rounded to six decimal places; `sin(0.2) ≈ 0.198669` to six decimal places (the next series term, `0.2⁵/120 ≈ 0.0000027`, accounts for the difference).
6. `PE(2, 3) = cos(0.2) ≈ 1 − 0.04/2 + 0.0016/24 ≈ 0.980067` (six decimal places).
7. Check: `0.198669² + 0.980067² ≈ 0.0394694 + 0.9605313 = 1.0000007`, which is 1 up to the rounding of the two six-digit values (`sin²a + cos²a = 1`).

**Problem 3 (find and repair the errors).** A student's attention function:

```python
def attention(Q, K, V):
    S = Q @ K.T / K.shape[-1]
    A = np.exp(S) / np.exp(S).sum(axis=0, keepdims=True)
    return A @ V
```

Find three errors and repair them.

*Solution.*

1. `/ K.shape[-1]` divides by `d_k`, not `√d_k`. Under the footnote's assumptions the score variance becomes `1/d_k` instead of 1, so wide heads give nearly uniform weights. Repair: `/ math.sqrt(K.shape[-1])`.
2. `sum(axis=0)` normalises columns: each key's weights over the queries sum to 1, not each query's weights over the keys. Repair: `axis=-1`.
3. `np.exp(S)` without subtracting the maximum overflows for large scores (`exp(1000)` is `inf`, and `inf/inf` is `nan`). Repair: `S = S - S.max(axis=-1, keepdims=True)` before the exponential.
4. Repaired:

```python
def attention(Q, K, V):
    S = Q @ K.T / math.sqrt(K.shape[-1])
    S = S - S.max(axis=-1, keepdims=True)
    A = np.exp(S) / np.exp(S).sum(axis=-1, keepdims=True)
    return A @ V
```

5. Test that would catch all three: on the running example the weight rows must sum to 1 (catches error 2), row 1's weights must be `[0.283995, 0.575975, 0.140029]` (catches error 1), and adding 1000 to every score must not change them (catches error 3).

**Problem 4 (explain aloud).** A colleague says: "The decoder uses a causal mask, so we can feed it the targets directly; the shift is a leftover from recurrent models." Explain in under a minute what is wrong.

*Model answer.* "The mask stops position i from reading positions after i, but it allows position i to read itself. If the decoder input at position i is the target at position i, then the row already contains the answer it must predict, through the diagonal of the attention and through the residual route, which copies the input row forward without any attention at all. The model can learn to copy and reach a near-zero training loss without learning the task. The shift puts the previous target, or the start token, at position i, so the answer is not in the row. The paper says both are needed: the masking, combined with the output embeddings being offset by one position, ensures that the prediction for position i depends only on outputs before i. Each one closes a different leak."

**Problem 5 (coding: split, attend, join).** Write `multi_head(Q, K, V, H)` for Q of shape `(T, D)` and K and V of shape `(S, D)`, using reshape and transpose, with no output projection. Use positive integer sizes and a positive integer `H` that divides `D` exactly. Test it against a loop over heads on random tables, and test that with `H = 1` it equals plain attention.

*Solution.*

<!-- run:DOC03-32 -->
```python
import math

import numpy as np


def attention(Q, K, V):
    S = Q @ np.swapaxes(K, -1, -2) / math.sqrt(Q.shape[-1])
    A = np.exp(S - S.max(axis=-1, keepdims=True))
    return (A / A.sum(axis=-1, keepdims=True)) @ V


def multi_head(Q, K, V, H):
    T, D = Q.shape
    split = lambda X: X.reshape(X.shape[0], H, D // H).transpose(1, 0, 2)
    out = attention(split(Q), split(K), split(V))
    return out.transpose(1, 0, 2).reshape(T, D)


rng = np.random.default_rng(1)
Q, K, V = rng.standard_normal((5, 8)), rng.standard_normal((7, 8)), rng.standard_normal((7, 8))
H, w = 4, 2
loop = np.concatenate([attention(Q[:, h * w:(h + 1) * w], K[:, h * w:(h + 1) * w], V[:, h * w:(h + 1) * w])
                       for h in range(H)], axis=-1)
print("output shape:", multi_head(Q, K, V, H).shape)
print("reshape form equals loop:", np.allclose(multi_head(Q, K, V, H), loop))
print("H=1 equals plain attention:", np.allclose(multi_head(Q, K, V, 1), attention(Q, K, V)))
```

<!-- out:DOC03-32 -->
```text
output shape: (5, 8)
reshape form equals loop: True
H=1 equals plain attention: True
```

Line by line: `D // H` is exact here because `H` divides `D`. At `D = 8`, the allowed head counts are 1, 2, 4 and 8; `H = 3` would truncate the width to 2 and request only 6 coordinates per row, so reshape would fail. `H = 0` would divide by zero. `split` turns `(rows, D)` into `(H, rows, D/H)`; it uses `X.shape[0]` and not T because the keys may have a different number of rows (here 7 keys for 5 queries, as in cross-attention). `attention` works on the stacked heads because `np.swapaxes(K, -1, -2)` transposes only the last two axes. The join reverses the moves. Both tests print `True`.

**Problem 6 (connects to machine learning: count the weights).** Count the trainable numbers in one encoder layer of the paper's base model (`d_model = 512`, `d_ff = 2048`), assuming every linear map has a bias and each layer normalisation has a gain and a bias, as in `code/transformer.py`.

*Solution.*

1. Four attention projections (query, key, value, output), each `512 × 512` weights plus 512 biases: `4·(262,144 + 512) = 4·262,656 = 1,050,624`.
2. FFN (section 10, step 11): `2,099,712`.
3. Two layer normalisations, each 512 gains and 512 biases: `2·1024 = 2048`.
4. Total: `1,050,624 + 2,099,712 + 2048 = 3,152,384`.
5. Six encoder layers: `6·3,152,384 = 18,914,304`. The FFN share per layer is `2,099,712/3,152,384 ≈ 0.666`: two thirds, as section 10 said.
6. Check: [chapter 7, section 7.9](../../../tutorial/07_transformer_architecture.md) and [Part 1, section L1.14](../../../tutorial/00_transformer_line_by_line_1_config_embeddings_positions.md) count the whole model (embeddings, decoder layers with their extra cross-attention, final layers); the encoder stack is the part computed here.

**Problem 7 (hard: an invariance, proved and tested).** Show that adding the same vector c to every key does not change the attention weights. Then say what this means for a key projection with a bias.

*Solution.*

1. To show: for every query i, `softmax_j(q_i·(k_j + c)/√d_k) = softmax_j(q_i·k_j/√d_k)`.
2. Distribute the dot product: `q_i·(k_j + c) = q_i·k_j + q_i·c` (distributive law of the dot product).
3. For a fixed query i, the term `q_i·c/√d_k` is the same number for every key j: it depends on i and c, not on j.
4. Section 5: adding the same constant to every score of a row does not change that row's softmax.
5. So every row of weights is unchanged. Where the hypothesis "same c for every key" is used: step 3. If the shifts differ between keys, the weights can change. For a fixed query i, they remain unchanged whenever `q_i·c_j` is constant across the allowed keys. Distinct shift vectors can have the same dot product with a query, so a shared c is sufficient, not necessary.
6. Consequence: a bias in the key projection, `k_j = x_j W^K + b^K`, adds the same `b^K` to every key, so it has no effect on the weights; its gradient is zero. (A query bias can change the weights: it adds `b^Q·k_j` to the unscaled scores. The weights stay unchanged if these additions are constant across the allowed keys.)
7. Test on the running example with `c = [5, −3]`:

<!-- run:DOC03-33 -->
```python
import math

import numpy as np

Q = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
K = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
c = np.array([5.0, -3.0])


def weights(Q, K):
    S = Q @ K.T / math.sqrt(2)
    A = np.exp(S - S.max(axis=-1, keepdims=True))
    return A / A.sum(axis=-1, keepdims=True)


print("largest change in any weight after K + c below 1e-12:", bool(np.abs(weights(Q, K) - weights(Q, K + c)).max() < 1e-12))
print("row 1 before:", np.round(weights(Q, K)[0], 6), " after:", np.round(weights(Q, K + c)[0], 6))
d = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
print("change when only key 3 moves:", round(float(np.abs(weights(Q, K) - weights(Q, K + d)).max()), 6))
q_one = np.array([[1.0, 0.0]])
keys = np.array([[1.0, 0.0], [0.0, 1.0]])
shifts = np.array([[0.0, 1.0], [0.0, 2.0]])
print("distinct shifts, dots before:", q_one @ keys.T, "after:", q_one @ (keys + shifts).T)
print("distinct shifts, same weights:", np.array_equal(weights(q_one, keys), weights(q_one, keys + shifts)))
```

<!-- out:DOC03-33 -->
```text
largest change in any weight after K + c below 1e-12: True
row 1 before: [0.283995 0.575975 0.140029]  after: [0.283995 0.575975 0.140029]
change when only key 3 moves: 0.170157
distinct shifts, dots before: [[1. 0.]] after: [[1. 0.]]
distinct shifts, same weights: True
```

The first line compares the largest change with `1e-12`. The bound is well above the roughly `1e-16` rounding residue from these small float64 scores, and far below the printed change of about 0.17 when one key moves. Thus the weights agree within the stated bound when every key moves by c, and change visibly for this particular one-key edit. The final check uses `q = [1, 0]`, keys `[1, 0]`, `[0, 1]`, and distinct shifts `[0, 1]`, `[0, 2]`. The shifted keys are `[1, 1]`, `[0, 3]`; both before and after, the dot products are `[1, 0]`. Hence the weights stay unchanged even though the shifts differ.

## Notebook

The companion notebook is [pqDOC03_attention_is_all_you_need.ipynb](../../../notebooks/prereq_steps/pqDOC03_attention_is_all_you_need.ipynb) (source of truth: `pqDOC03_attention_is_all_you_need.py` in the same folder, in Jupytext percent format). It follows this tutorial's order: the position table, the softmax with a symbolic check of its Jacobian in SymPy, equation (1) stage by stage, the scaling experiment, the causal mask, split-attend-join, the residual-and-normalise wrapper, the feed-forward block, equation (3), Table 1 and the investigation. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the running example's Q, K and V, the position and width, the list of key widths, the number of keys and the seed of the scaling experiment, the number of heads, epsilon, `d_model` and `warmup_steps`, and n and d of Table 1. The notebook draws this tutorial's nine figures live from `code/prereq_steps/figures/fDOC03.py`, adds a scaling plot and a schedule plot that redraw for your settings, and ends with five "Try it" exercises, each with a worked answer cell that runs. It uses NumPy, Matplotlib and SymPy only; the PyTorch comparisons are in the snippets above. Open it with `.venv/bin/jupyter lab notebooks/prereq_steps/pqDOC03_attention_is_all_you_need.ipynb` from the repository root.

## Sources

Every URL below was opened on 2026-12-08 and the cited statement was found on the page. Section, equation and table numbers of the paper were also checked against the repository's text copy, `paper/attention_is_all_you_need.txt` (arXiv version 7).

**Primary sources**

1. A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, I. Polosukhin, "Attention Is All You Need", NIPS 2017; arXiv:1706.03762, version 1 of 12 June 2017, version 7 of 2 August 2023. <https://arxiv.org/abs/1706.03762v7>, text read at <https://arxiv.org/html/1706.03762v7>. Accessed 2026-12-08. Every quotation marked "The paper's words" in this layer: section 3.1 (`LayerNorm(x + Sublayer(x))`; the masking "combined with fact that the output embeddings are offset by one position"), section 3.2.1 and equation (1), the footnote on the variance of `q · k` (numbered 4 in the PDF and the text copy, 1 in the arXiv HTML), section 3.2.2 (multi-head formula, h = 8, d_k = d_v = 64), section 3.2.3 (masking "setting to −∞"), section 3.3 and equation (2), section 3.4 (multiplying the embedding weights by √d_model), section 3.5 (the sine and cosine formulas; "The wavelengths form a geometric progression from 2π to 10000 · 2π"), section 4 and Table 1, section 5.3 and equation (3) with warmup_steps = 4000, section 5.4 (residual dropout, label smoothing 0.1). Used in: every "Step by step" part.
2. J. L. Ba, J. R. Kiros, G. E. Hinton, "Layer Normalization", arXiv:1607.06450, submitted 21 July 2016. <https://arxiv.org/abs/1607.06450>. Accessed 2026-12-08. The abstract: "computing the mean and variance used for normalization from all of the summed inputs to the neurons in a layer on a single training case". Used in: the step-by-step part of section 9 (the paper's reference [1]).
3. K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition", arXiv:1512.03385, submitted 10 December 2015. <https://arxiv.org/abs/1512.03385>. Accessed 2026-12-08. The abstract: "We explicitly reformulate the layers as learning residual functions with reference to the layer inputs". Used in: section 9 (the paper's reference [11]).
4. PyTorch Contributors, *PyTorch documentation*, version 2.15, `torch.nn.functional.scaled_dot_product_attention`. <https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html>. Accessed 2026-12-08. "Computes scaled dot product attention on query, key and value tensors"; the reference implementation sets `scale_factor = 1 / math.sqrt(query.size(-1))`; `is_causal` applies "a lower triangular matrix" mask, filled with `float("-inf")`. Used in: DOC03-08 and DOC03-12. (This repository's laptop environment has torch 2.15.0, printed by `torch.__version__`.)
5. PyTorch documentation, version 2.15, `torch.nn.functional.softmax`. <https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.softmax.html>. Accessed 2026-12-08. `Softmax(x_i) = exp(x_i) / Σ_j exp(x_j)`; `dim`: "A dimension along which softmax will be computed." Used in: section 5.
6. PyTorch documentation, version 2.15, `torch.nn.LayerNorm`. <https://docs.pytorch.org/docs/2.15/generated/torch.nn.LayerNorm.html>. Accessed 2026-12-08. "The variance is calculated via the biased estimator, equivalent to torch.var(input, correction=0)"; eps "Default: 1e-5". Used in: section 9 and its Common mistake.
7. PyTorch documentation, version 2.15, `torch.nn.Linear`. <https://docs.pytorch.org/docs/2.15/generated/torch.nn.Linear.html>. Accessed 2026-12-08. `y = xAᵀ + b`; weight "of shape (out_features, in_features)". Used in: section 10 and its Common mistake.
8. PyTorch documentation, version 2.15, `torch.nn.MultiheadAttention`. <https://docs.pytorch.org/docs/2.15/generated/torch.nn.MultiheadAttention.html>. Accessed 2026-12-08. `MultiHead(Q,K,V) = Concat(head_1, …, head_h) W^O`; `batch_first`: "(batch, seq, feature)". Used in: DOC03-14.
9. PyTorch documentation, version 2.15, `torch.optim.lr_scheduler.LambdaLR`. <https://docs.pytorch.org/docs/2.15/generated/torch.optim.lr_scheduler.LambdaLR.html>. Accessed 2026-12-08. "The learning rate of each parameter group is set to the initial lr times a given function." Used in: DOC03-26.
10. PyTorch documentation, version 2.15, `torch.nn.functional.cross_entropy`. <https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.cross_entropy.html>. Accessed 2026-12-08. Input: "Predicted unnormalized logits"; target: "Ground truth class indices or class probabilities". Used in: DOC03-22.
11. NumPy Developers, *NumPy v2.5 Manual*, `numpy.ufunc.at`. <https://numpy.org/doc/2.5/reference/generated/numpy.ufunc.at.html>. Accessed 2026-12-08. "Performs unbuffered in place operation"; "`a[[0,0]] += 1` will only increment the first element once because of buffering, whereas `add.at(a, [0,0], 1)` will increment the first element twice." Used in: the Common mistake of section 4.
12. NumPy v2.5 Manual, `numpy.var`. <https://numpy.org/doc/2.5/reference/generated/numpy.var.html>. Accessed 2026-12-08. "the divisor used in the calculation is N - ddof … By default ddof is zero." Used in: DOC03-18.
13. NumPy v2.5 Manual, `numpy.tril`. <https://numpy.org/doc/2.5/reference/generated/numpy.tril.html>. Accessed 2026-12-08. "Lower triangle of an array"; `k = 0` (the default) is the main diagonal. Used in: section 7.
14. Python Software Foundation, *The Python Standard Library*, version 3.13, "math". <https://docs.python.org/3.13/library/math.html>. Accessed 2026-12-08. `math.exp`: "Return e raised to the power x"; the implementation note: it raises "OverflowError for results that overflow (for example, exp(1000.0))"; `math.prod`: "Calculate the product of all the elements in the input iterable." Used in: sections 5 and 12.

15. Python Software Foundation, *Python 3.13 Language Reference*, "Binary arithmetic operations". <https://docs.python.org/3.13/reference/expressions.html#binary-arithmetic-operations>. Opened 2026-12-08 for this repair: "The `@` (at) operator is intended to be used for matrix multiplication." Used in section 4's reading of `M @ old`.
16. NumPy Developers, *NumPy v2.5 Manual*, "Indexing on ndarrays", dimensional indexing tools. <https://numpy.org/doc/2.5/user/basics.indexing.html#dimensional-indexing-tools>. Opened 2026-12-08: "newaxis is an alias for None". Used in DOC03-01's explanation of the two added length-1 axes.

17. Python Software Foundation, *Python 3.13 Language Reference*, "Lambdas". <https://docs.python.org/3.13/reference/expressions.html#lambdas>. Opened 2026-12-08 for the second review: "The expression `lambda parameters: expression` yields a function object." Used before DOC03-14 to expand `split` into a `def` and `return`.

**Secondary sources to expand with**

- J. Alammar, "The Illustrated Transformer". <https://jalammar.github.io/illustrated-transformer/>. Accessed 2026-12-08. Pictures of every step of self-attention for one word (query, key and value vectors, the scores, the division by 8 = √64, the softmax, the weighted sum) and of multi-head attention: the visual companion to sections 6 and 8 here.
- Harvard NLP, "The Annotated Transformer", code repository <https://github.com/harvardnlp/annotated-transformer>. Accessed 2026-12-08. The repository describes itself as "An annotated implementation of the Transformer paper" and holds the code for the blog post of the same name: the paper's text interleaved with a PyTorch implementation, a third road alongside this file and the repository's line-by-line course.
- The repository's own long road: [The Transformer, line by line](../../../tutorial/00_transformer_line_by_line_0_map_and_how_to_read.md), Parts 0 to 10, which explain every line of `code/transformer.py`, and [chapter 7](../../../tutorial/07_transformer_architecture.md), which walks the architecture with shapes.

**Unverified**

- That `nn.MultiheadAttention` stores its three input projections stacked in one `(3D, D)` matrix `in_proj_weight` applied as `x @ Wᵀ` is not stated on the documentation page that was opened; it is shown only by DOC03-14's output matching the hand calculation in this installation.
- "Later models replace these fixed waves by learned positions or by rotations applied inside attention" and "several query heads sharing one key and value head" (in two "Why a researcher cares" paragraphs) are stated from general knowledge of later work; no source for them was opened for this layer.
- The blog post "The Annotated Transformer" itself (nlp.seas.harvard.edu) did not render its text when fetched; only its code repository was confirmed.
