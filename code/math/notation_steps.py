#!/usr/bin/env python3
"""notation_steps.py -- every piece of notation in Math Foundations 1E, as code.

Each function computes one notation two ways where that makes sense: with a
plain Python loop that follows the symbols one at a time, and with the NumPy
call a practitioner would write. The command-line interface prints the
transcripts quoted in tutorial/00_math_foundations_1e_reading_math_notation.md.

The module prints only. It reads no files and writes no files.

Usage:
    python code/math/notation_steps.py greek            # the Greek-letter table
    python code/math/notation_steps.py sigma 1 4        # unroll a sum term by term
    python code/math/notation_steps.py formula softmax  # one of the six paper formulas
    python code/math/notation_steps.py experiment       # loops versus NumPy, five seeds
    python code/math/notation_steps.py lookup           # the notation-to-Python table
"""
from __future__ import annotations

import argparse
import math
import sys
import unicodedata
from collections.abc import Callable, Sequence

import numpy as np

Vector = Sequence[float]
Matrix = Sequence[Sequence[float]]


# ------------------------------------------------------------------ subscripts
def entry(x: Vector, i: int) -> float:
    """Return x_i with the one-based subscript used in mathematics: x_1 is x[0]."""
    if not 1 <= i <= len(x):
        raise IndexError(f"x_{i} does not exist: the subscript must run from 1 to {len(x)}")
    return x[i - 1]


def entry2(w: Matrix, i: int, j: int) -> float:
    """Return W_ij, row i and column j, both one-based: W_11 is w[0][0]."""
    rows, cols = shape_of(w)
    if not (1 <= i <= rows and 1 <= j <= cols):
        raise IndexError(f"W_{i}{j} does not exist: rows run 1 to {rows}, columns 1 to {cols}")
    return w[i - 1][j - 1]


def shape_of(a: Matrix) -> tuple[int, int]:
    """Return (rows, columns) of a list of equal-length rows; refuse ragged input."""
    if len(a) == 0:
        raise ValueError("a matrix needs at least one row")
    cols = len(a[0])
    for r, row in enumerate(a):
        if len(row) != cols:
            raise ValueError(f"row {r} has {len(row)} entries but row 0 has {cols}")
    return len(a), cols


def transpose(a: Matrix) -> list[list[float]]:
    """Return A^T: entry (i, j) of the result is entry (j, i) of A."""
    rows, cols = shape_of(a)
    return [[a[i][j] for i in range(rows)] for j in range(cols)]


def matmul(a: Matrix, b: Matrix) -> list[list[float]]:
    """Return the matrix product AB with three loops: C_ij = sum over k of A_ik B_kj."""
    n, m = shape_of(a)
    m2, p = shape_of(b)
    if m != m2:
        raise ValueError(f"cannot multiply: A has {m} columns but B has {m2} rows")
    out = [[0.0] * p for _ in range(n)]
    for i in range(n):
        for j in range(p):
            total = 0.0
            for k in range(m):
                total += a[i][k] * b[k][j]
            out[i][j] = total
    return out


# ------------------------------------------------------------ sums and products
def sigma(f: Callable[[int], float], lower: int, upper: int) -> float:
    """Return the sum of f(i) for i = lower, ..., upper (both bounds included).

    An empty range (upper < lower) gives 0, the value that changes nothing when added.
    """
    total = 0
    for i in range(lower, upper + 1):
        total += f(i)
    return total


def sigma_terms(f: Callable[[int], float], lower: int, upper: int) -> list[tuple[int, float, float]]:
    """Return (i, f(i), running total) for each value of the index, in order."""
    rows, total = [], 0
    for i in range(lower, upper + 1):
        total += f(i)
        rows.append((i, f(i), total))
    return rows


def pi_product(f: Callable[[int], float], lower: int, upper: int) -> float:
    """Return the product of f(i) for i = lower, ..., upper. An empty range gives 1."""
    result = 1
    for i in range(lower, upper + 1):
        result *= f(i)
    return result


def double_sum_rows_first(a: Matrix) -> float:
    """Sum over i of (sum over j of A_ij): finish each row, then add the row totals."""
    rows, cols = shape_of(a)
    total = 0
    for i in range(rows):
        for j in range(cols):
            total += a[i][j]
    return total


def double_sum_columns_first(a: Matrix) -> float:
    """Sum over j of (sum over i of A_ij): finish each column, then add the column totals."""
    rows, cols = shape_of(a)
    total = 0
    for j in range(cols):
        for i in range(rows):
            total += a[i][j]
    return total


# --------------------------------------------------- max, argmax, indicator, norm
def max_loop(xs: Vector) -> float:
    """Return the largest value in xs."""
    if len(xs) == 0:
        raise ValueError("max of an empty list is not defined")
    best = xs[0]
    for x in xs[1:]:
        if x > best:
            best = x
    return best


def argmax_loop(xs: Vector) -> int:
    """Return the zero-based position of the largest value; the first one on a tie."""
    if len(xs) == 0:
        raise ValueError("argmax of an empty list is not defined")
    best = 0
    for i in range(1, len(xs)):
        if xs[i] > xs[best]:
            best = i
    return best


def indicator(condition: bool) -> int:
    """Return 1 when the condition is true and 0 when it is false."""
    return 1 if condition else 0


def kronecker(i: int, j: int) -> int:
    """Return the Kronecker delta: 1 when i equals j, otherwise 0."""
    return indicator(i == j)


def norm2(x: Vector) -> float:
    """Return the Euclidean norm: the square root of the sum of the squared entries."""
    total = 0.0
    for value in x:
        total += value * value
    return math.sqrt(total)


def norm1(x: Vector) -> float:
    """Return the 1-norm: the sum of the absolute values of the entries."""
    total = 0.0
    for value in x:
        total += abs(value)
    return total


# ------------------------------------------------------------------ expectation
def expectation(values: Vector, probs: Vector) -> float:
    """Return the weighted sum of values, each weighted by its probability."""
    if len(values) != len(probs):
        raise ValueError("values and probs need the same length")
    if any(p < 0 for p in probs) or not math.isclose(sum(probs), 1.0, abs_tol=1e-12):
        raise ValueError("probs must be non-negative and sum to 1")
    total = 0.0
    for value, p in zip(values, probs):
        total += p * value
    return total


def sample_mean(values: Vector, probs: Vector, n: int, seed: int) -> float:
    """Draw n samples x ~ p with a seeded generator and return their plain average."""
    rng = np.random.default_rng(seed)
    draws = rng.choice(np.asarray(values, dtype=float), size=n, p=np.asarray(probs, dtype=float))
    return float(draws.mean())


# ------------------------------------------------------ the six formulas: loops
def softmax_loop(z: Vector) -> list[float]:
    """Softmax of finite scores, subtracting the maximum before exponentiation."""
    if len(z) == 0:
        raise ValueError("softmax needs at least one score")
    largest = max(z)
    exps = []
    for score in z:
        exps.append(math.exp(score - largest))
    total = 0.0
    for e in exps:
        total += e
    return [e / total for e in exps]


def attention_loop(q: Matrix, k: Matrix, v: Matrix) -> list[list[float]]:
    """Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V, one query row at a time."""
    n_q, d_k = shape_of(q)
    n_k, d_k2 = shape_of(k)
    n_v, d_v = shape_of(v)
    if d_k != d_k2:
        raise ValueError(f"queries have {d_k} entries but keys have {d_k2}")
    if n_k != n_v:
        raise ValueError(f"{n_k} keys but {n_v} values: each key needs one value")
    out = []
    for i in range(n_q):
        scores = []
        for j in range(n_k):
            dot = 0.0
            for t in range(d_k):
                dot += q[i][t] * k[j][t]
            scores.append(dot / math.sqrt(d_k))
        weights = softmax_loop(scores)
        row = [0.0] * d_v
        for j in range(n_k):
            for c in range(d_v):
                row[c] += weights[j] * v[j][c]
        out.append(row)
    return out


def ffn_loop(x: Vector, w1: Matrix, b1: Vector, w2: Matrix, b2: Vector) -> list[float]:
    """FFN(x) = max(0, x W1 + b1) W2 + b2 for one row vector x."""
    d_model, d_ff = shape_of(w1)
    d_ff2, d_out = shape_of(w2)
    if len(x) != d_model or len(b1) != d_ff or d_ff != d_ff2 or len(b2) != d_out:
        raise ValueError("shapes do not chain: x (d_model), W1 (d_model, d_ff), W2 (d_ff, d_out)")
    hidden = []
    for j in range(d_ff):
        total = b1[j]
        for i in range(d_model):
            total += x[i] * w1[i][j]
        hidden.append(max(0.0, total))
    out = []
    for c in range(d_out):
        total = b2[c]
        for j in range(d_ff):
            total += hidden[j] * w2[j][c]
        out.append(total)
    return out


def lrate(step_num: int, d_model: int, warmup_steps: int) -> float:
    """lrate = d_model^-0.5 * min(step_num^-0.5, step_num * warmup_steps^-1.5)."""
    if step_num < 1:
        raise ValueError("step_num starts at 1: 0 ** -0.5 would divide by zero")
    return d_model ** -0.5 * min(step_num ** -0.5, step_num * warmup_steps ** -1.5)


def positional_encoding_loop(n_pos: int, d_model: int) -> list[list[float]]:
    """PE(pos, 2i) = sin(pos / 10000^(2i/d_model)); PE(pos, 2i+1) = cos(the same angle)."""
    if d_model % 2 != 0:
        raise ValueError("d_model must be even: the columns come in sine and cosine pairs")
    if d_model <= 0:
        raise ValueError("d_model must be positive")
    table = []
    for pos in range(n_pos):
        row = [0.0] * d_model
        for i in range(d_model // 2):
            angle = pos / 10000 ** (2 * i / d_model)
            row[2 * i] = math.sin(angle)
            row[2 * i + 1] = math.cos(angle)
        table.append(row)
    return table


def smoothed_target(vocab: int, correct: int, eps: float) -> list[float]:
    """Target distribution: 1 - eps on the correct class, eps / (V - 1) on each other class.

    `correct` is a zero-based class index, as in code/transformer.py.
    """
    if vocab < 2:
        raise ValueError("label smoothing needs at least two classes")
    if not 0 <= correct < vocab:
        raise IndexError(f"class {correct} is outside 0..{vocab - 1}")
    return [1.0 - eps if i == correct else eps / (vocab - 1) for i in range(vocab)]


def smoothed_ce_loop(logits: Vector, correct: int, eps: float) -> float:
    """L = -sum target_i * ln(p_i); compute logs directly to avoid log(0)."""
    target = smoothed_target(len(logits), correct, eps)
    shifted = [z - max(logits) for z in logits]
    bottom = 0.0
    for z in shifted:
        bottom += math.exp(z)
    log_bottom = math.log(bottom)
    total = 0.0
    for i in range(len(logits)):
        total += target[i] * (shifted[i] - log_bottom)
    return -total


# ------------------------------------------------------ the six formulas: NumPy
def softmax_np(z: np.ndarray, axis: int = -1) -> np.ndarray:
    """Softmax along one axis; each slice along that axis sums to 1."""
    shifted = z - np.max(z, axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=axis, keepdims=True)


def attention_np(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """softmax(Q K^T / sqrt(d_k)) V with matrix operations."""
    d_k = q.shape[-1]
    return softmax_np(q @ k.T / np.sqrt(d_k), axis=-1) @ v  # (n_q, d_v)


def ffn_np(x: np.ndarray, w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray) -> np.ndarray:
    """max(0, x W1 + b1) W2 + b2 with matrix operations."""
    return np.maximum(0, x @ w1 + b1) @ w2 + b2


def lrate_np(steps: np.ndarray, d_model: int, warmup_steps: int) -> np.ndarray:
    """The learning-rate formula for a whole array of step numbers at once."""
    steps = np.asarray(steps, dtype=float)
    return d_model ** -0.5 * np.minimum(steps ** -0.5, steps * warmup_steps ** -1.5)


def positional_encoding_np(n_pos: int, d_model: int) -> np.ndarray:
    """The positional-encoding table of shape (n_pos, d_model)."""
    if d_model % 2 != 0:
        raise ValueError("d_model must be even: the columns come in sine and cosine pairs")
    if d_model <= 0:
        raise ValueError("d_model must be positive")
    pos = np.arange(n_pos)[:, None]                 # (n_pos, 1)
    i = np.arange(d_model // 2)[None, :]            # (1, d_model/2)
    angle = pos / 10000 ** (2 * i / d_model)        # (n_pos, d_model/2)
    table = np.zeros((n_pos, d_model))
    table[:, 0::2] = np.sin(angle)
    table[:, 1::2] = np.cos(angle)
    return table


def smoothed_ce_np(logits: np.ndarray, correct: int, eps: float) -> float:
    """Label-smoothed cross-entropy for one position, with array operations."""
    vocab = logits.shape[-1]
    target = np.full(vocab, eps / (vocab - 1))
    target[correct] = 1.0 - eps
    shifted = logits - np.max(logits)
    log_p = shifted - np.log(np.sum(np.exp(shifted)))
    return float(-np.sum(target * log_p))


# ------------------------------------------------------------- the tiny cases
SOFTMAX_Z = [2.0, 1.0, 0.0]
ATT_Q = [[1.0, 0.0, 1.0, 0.0], [0.0, 2.0, 0.0, 2.0]]
ATT_K = [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]]
ATT_V = [[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]]
FFN_X = [1.0, -2.0]
FFN_W1 = [[1.0, 0.0, -1.0], [0.0, 1.0, 1.0]]
FFN_B1 = [0.0, 3.0, 1.0]
FFN_W2 = [[2.0, 0.0], [1.0, 1.0], [5.0, 5.0]]
FFN_B2 = [0.5, -1.0]
LS_LOGITS = [0.0, 0.0, math.log(6.0), math.log(2.0)]
LS_CORRECT = 2
LS_EPS = 0.1


def _fmt(values: Sequence[float], places: int = 4) -> str:
    return "[" + ", ".join(f"{v:.{places}f}" for v in values) + "]"


def _fmt2(rows: Sequence[Sequence[float]], places: int = 4) -> str:
    return "[" + ", ".join(_fmt(r, places) for r in rows) + "]"


def _agree(a: object, b: object) -> str:
    return f"within absolute tolerance 1e-12: {bool(np.allclose(np.asarray(a), np.asarray(b), rtol=0, atol=1e-12))}"


def formula_softmax() -> list[str]:
    z = SOFTMAX_Z
    exps = [math.exp(s) for s in z]
    total = sum(exps)
    loop, fast = softmax_loop(z), softmax_np(np.array(z))
    lines = [
        "Formula   softmax(z)_i = exp(z_i) / sum_{j=1}^{n} exp(z_j)   [paper sections 3.2.1 and 3.4 name it; they do not print it]",
        'Say       "softmax of z, entry i, equals e to the z sub i, over the sum from j equals 1 to n of e to the z sub j"',
        "Symbols   z      scores (logits)     shape (3,)   z = [2, 1, 0]",
        "          i      which entry we want          1, 2 or 3",
        "          j      the index the sum runs over  1, 2, 3",
        "          n      how many scores              3",
        "Unrolled  decimals rounded to 4 places; calculations retain full precision",
    ]
    for idx, (s, e) in enumerate(zip(z, exps), start=1):
        lines.append(f"  exp(z_{idx}) = exp({s:g}) ≈ {e:.4f}")
    lines.append(f"  bottom = {' + '.join(f'exp({s:g})' for s in z)} ≈ {total:.4f}")
    for idx, e in enumerate(exps, start=1):
        lines.append(f"  softmax(z)_{idx} ≈ {e:.4f} / {total:.4f} ≈ {e / total:.4f}")
    lines += [f"Loops     {_fmt(loop)}   sum = {sum(loop):.4f}",
              f"NumPy     {_fmt(fast)}   sum = {float(fast.sum()):.4f}",
              f"Check     {_agree(loop, fast)}"]
    return lines


def formula_attention() -> list[str]:
    q, k, v = ATT_Q, ATT_K, ATT_V
    d_k = len(q[0])
    raw = matmul(q, transpose(k))
    scaled = [[s / math.sqrt(d_k) for s in row] for row in raw]
    weights = [softmax_loop(row) for row in scaled]
    loop = attention_loop(q, k, v)
    fast = attention_np(np.array(q), np.array(k), np.array(v))
    lines = [
        "Formula   Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V   [paper section 3.2.1, Eq. 1]",
        'Say       "attention of Q, K and V equals the softmax of Q K-transpose over the square root of d sub k, times V"',
        "Symbols   Q      queries, one per row    shape (2, 4)   n_q = 2 queries, d_k = 4",
        "          K      keys, one per row       shape (3, 4)   n_k = 3 keys,    d_k = 4",
        "          K^T    K transposed            shape (4, 3)",
        "          V      values, one per row     shape (3, 2)   n_k = 3 values,  d_v = 2",
        "          d_k    entries in one query or key            4, so sqrt(d_k) = 2",
        "          result one output row per query  shape (2, 2)",
        "Unrolled",
        "  step 1  Q K^T, shape (2, 3): entry (i, j) is the dot product of query i with key j",
    ]
    for i in range(len(q)):
        for j in range(len(k)):
            terms = " + ".join(f"{q[i][t]:g}*{k[j][t]:g}" for t in range(d_k))
            lines.append(f"    ({i + 1},{j + 1}) = {terms} = {raw[i][j]:g}")
    lines.append(f"  step 2  divide every entry by sqrt(4) = 2:  {_fmt2(scaled, 1)}")
    lines.append("  step 3  softmax of each row (each row sums to 1); display rounded to 4 places")
    for i, row in enumerate(weights, start=1):
        lines.append(f"    row {i}: {_fmt(row)}")
    lines.append("  step 4  times V, shape (2, 2): each output row is a weighted sum of the rows of V")
    for i, row in enumerate(weights):
        for c in range(len(v[0])):
            terms = " + ".join(f"{row[j]:.4f}*{v[j][c]:g}" for j in range(len(v)))
            lines.append(f"    ({i + 1},{c + 1}) ≈ {terms} ≈ {loop[i][c]:.4f} (full-precision weights)")
    lines += [f"Loops     {_fmt2(loop)}", f"NumPy     {_fmt2(fast)}", f"Check     {_agree(loop, fast)}"]
    return lines


def formula_ffn() -> list[str]:
    x, w1, b1, w2, b2 = FFN_X, FFN_W1, FFN_B1, FFN_W2, FFN_B2
    pre = [sum(x[i] * w1[i][j] for i in range(len(x))) for j in range(len(b1))]
    plus = [p + b for p, b in zip(pre, b1)]
    hidden = [max(0.0, h) for h in plus]
    mid = [sum(hidden[j] * w2[j][c] for j in range(len(hidden))) for c in range(len(b2))]
    loop = ffn_loop(x, w1, b1, w2, b2)
    fast = ffn_np(np.array(x), np.array(w1), np.array(b1), np.array(w2), np.array(b2))
    lines = [
        "Formula   FFN(x) = max(0, x W1 + b1) W2 + b2   [paper section 3.3, Eq. 2]",
        'Say       "F F N of x equals the max of zero and x W-one plus b-one, times W-two, plus b-two"',
        "Symbols   x      one position, a row vector   shape (2,)     d_model = 2 here, 512 in the paper",
        "          W1     first weight matrix          shape (2, 3)   d_ff = 3 here, 2048 in the paper",
        "          b1     first bias                   shape (3,)",
        "          W2     second weight matrix         shape (3, 2)",
        "          b2     second bias                  shape (2,)",
        "          max(0, .)  applied to each entry separately (this is ReLU)",
        "Unrolled",
        "  step 1  x W1, shape (3,): entry j is the sum over i of x_i * W1_ij",
    ]
    for j in range(len(b1)):
        terms = " + ".join(f"({x[i]:g})*({w1[i][j]:g})" for i in range(len(x)))
        lines.append(f"    entry {j + 1} = {terms} = {pre[j]:g}")
    lines.append(f"  step 2  add b1:      {_fmt(pre, 1)} + {_fmt(b1, 1)} = {_fmt(plus, 1)}")
    lines.append(f"  step 3  max(0, .):   {_fmt(hidden, 1)}   (the negative entry became 0)")
    lines.append("  step 4  times W2, shape (2,): entry c is the sum over j of hidden_j * W2_jc")
    for c in range(len(b2)):
        terms = " + ".join(f"({hidden[j]:g})*({w2[j][c]:g})" for j in range(len(hidden)))
        lines.append(f"    entry {c + 1} = {terms} = {mid[c]:g}")
    lines.append(f"  step 5  add b2:      {_fmt(mid, 1)} + {_fmt(b2, 1)} = {_fmt(loop, 1)}")
    lines += [f"Loops     {_fmt(loop)}", f"NumPy     {_fmt(fast)}", f"Check     {_agree(loop, fast)}"]
    return lines


def formula_lrate() -> list[str]:
    lines = [
        "Formula   lrate = d_model^(-0.5) * min(step_num^(-0.5), step_num * warmup_steps^(-1.5))   [paper section 5.3, Eq. 3]",
        'Say       "l-rate equals d-model to the minus one half, times the min of step-num to the minus one half',
        '           and step-num times warmup-steps to the minus one point five"',
        "Symbols   lrate         the learning rate, one number",
        "          d_model       the model width, one whole number (512 in the paper)",
        "          step_num      the training step, 1, 2, 3, ...",
        "          warmup_steps  where the rise ends, one whole number (4000 in the paper)",
        "          min(a, b)     the smaller of two numbers",
        "Unrolled  tiny case: d_model = 4, warmup_steps = 4, so d_model^(-0.5) = 1/sqrt(4) = 0.5",
        "          and warmup_steps^(-1.5) = 1/(4 * sqrt(4)) = 0.125",
    ]
    for step in (1, 4, 16):
        a, b = step ** -0.5, step * 4 ** -1.5
        lines.append(f"  step_num = {step:<2}  min({a:g}, {b:g}) = {min(a, b):g}   lrate = 0.5 * {min(a, b):g} = {lrate(step, 4, 4):g}")
    steps = [1, 4, 16]
    loop = [lrate(s, 4, 4) for s in steps]
    fast = lrate_np(np.array(steps), 4, 4)
    lines += [f"Loops     {_fmt(loop)}", f"NumPy     {_fmt(fast)}", f"Check     {_agree(loop, fast)}",
              "Paper     d_model = 512, warmup_steps = 4000"]
    for step in (1, 100, 4000, 100000):
        lines.append(f"  step_num = {step:<6}  lrate ≈ {lrate(step, 512, 4000):.3e} (4 significant digits)")
    return lines


def formula_pe() -> list[str]:
    n_pos, d_model = 3, 4
    loop = positional_encoding_loop(n_pos, d_model)
    fast = positional_encoding_np(n_pos, d_model)
    lines = [
        "Formula   PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))",
        "          PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))   [paper section 3.5]",
        'Say       "P E at pos, two i, equals the sine of pos over ten thousand to the two i over d-model;',
        '           P E at pos, two i plus one, equals the cosine of the same angle"',
        "Symbols   PE       the table of encodings   shape (3, 4) here: 3 positions, d_model = 4",
        "          pos      the position of a token  0, 1, 2 (counting from 0 in this program)",
        "          i        the pair number          0, 1 (pair i fills columns 2i and 2i+1)",
        "          d_model  the model width          4 here, 512 in the paper",
        "Unrolled",
    ]
    for i in range(d_model // 2):
        lines.append(f"  pair i = {i}: 10000^(2*{i}/4) = 10000^{2 * i / d_model:g} = {10000 ** (2 * i / d_model):g}"
                     f"   fills columns {2 * i} and {2 * i + 1}")
    for pos in range(n_pos):
        for i in range(d_model // 2):
            angle = pos / 10000 ** (2 * i / d_model)
            lines.append(f"  pos = {pos}, i = {i}: angle = {pos}/{10000 ** (2 * i / d_model):g} = {angle:g}"
                         f"   sin ≈ {math.sin(angle):.4f}   cos ≈ {math.cos(angle):.4f} (4 decimal places)")
    lines.append("Loops")
    lines += [f"  pos {p}: {_fmt(row)}" for p, row in enumerate(loop)]
    lines.append("NumPy")
    lines += [f"  pos {p}: {_fmt(row)}" for p, row in enumerate(fast)]
    lines.append(f"Check     {_agree(loop, fast)}")
    return lines


def formula_smoothing() -> list[str]:
    logits, correct, eps = LS_LOGITS, LS_CORRECT, LS_EPS
    vocab = len(logits)
    p = softmax_loop(logits)
    target = smoothed_target(vocab, correct, eps)
    loop = smoothed_ce_loop(logits, correct, eps)
    fast = smoothed_ce_np(np.array(logits), correct, eps)
    lines = [
        "Formula   L = - sum_{i=1}^{V} y~_i ln(p_i),   y~_i = 1 - eps if i = c, else eps / (V - 1)",
        "          [paper section 5.4 gives eps_ls = 0.1 and no formula; this is the form in code/transformer.py]",
        'Say       "L equals minus the sum from i equals 1 to V of y-tilde sub i times the natural log of p sub i"',
        "Symbols   L     the loss for one position, one number",
        "          V     the number of classes (vocabulary size)   4 here",
        "          p     predicted probabilities, softmax of the logits   shape (4,)",
        "          y~    the smoothed target distribution                 shape (4,)",
        "          c     the correct class   the third class (index 2 when counting from 0)",
        "          eps   the smoothing amount   0.1",
        "Unrolled",
        f"  p  = softmax(logits) = {_fmt(p)}",
        f"  y~ ≈ {_fmt(target)}   (1 - 0.1 = 0.9 on the correct class; 0.1 / 3 ≈ {eps / (vocab - 1):.4f} on each other class)",
        "  decimals rounded to 4 places; products and totals retain full precision",
    ]
    total = 0.0
    for i in range(vocab):
        term = target[i] * math.log(p[i])
        total += term
        lines.append(f"  i = {i + 1}: y~_{i + 1} * ln(p_{i + 1}) ≈ {target[i]:.4f} * ln({p[i]:.4f}) ≈ {target[i]:.4f} * {math.log(p[i]):.4f} ≈ {term:.4f}")
    lines.append(f"  sum ≈ {total:.4f}   L = -(sum) ≈ {-total:.4f}")
    lines.append(f"  plain cross-entropy (eps = 0) for comparison: -ln({p[correct]:.4f}) ≈ {-math.log(p[correct]):.4f}")
    lines.append(f"  token perplexity = exp(-ln(p_c)) ≈ {1 / p[correct]:.4f}; exp(smoothed loss) ≈ {math.exp(loop):.4f}")
    lines += [f"Loops     {loop:.4f}", f"NumPy     {fast:.4f}", f"Check     {_agree(loop, fast)}"]
    return lines


FORMULAS: dict[str, Callable[[], list[str]]] = {
    "softmax": formula_softmax, "attention": formula_attention, "ffn": formula_ffn,
    "lrate": formula_lrate, "pe": formula_pe, "smoothing": formula_smoothing,
}


# ------------------------------------------------------------------ experiment
def experiment_differences(seed: int) -> dict[str, float]:
    """Loop/NumPy gaps: seeded inputs except for a fixed positional-encoding table."""
    rng = np.random.default_rng(seed)
    out: dict[str, float] = {}
    z = rng.normal(size=8)
    out["softmax"] = float(np.max(np.abs(np.array(softmax_loop(z.tolist())) - softmax_np(z))))
    q, k, v = rng.normal(size=(5, 8)), rng.normal(size=(7, 8)), rng.normal(size=(7, 6))
    out["attention"] = float(np.max(np.abs(np.array(attention_loop(q.tolist(), k.tolist(), v.tolist()))
                                           - attention_np(q, k, v))))
    x, w1, b1 = rng.normal(size=8), rng.normal(size=(8, 32)), rng.normal(size=32)
    w2, b2 = rng.normal(size=(32, 8)), rng.normal(size=8)
    out["ffn"] = float(np.max(np.abs(np.array(ffn_loop(x.tolist(), w1.tolist(), b1.tolist(), w2.tolist(), b2.tolist()))
                                     - ffn_np(x, w1, b1, w2, b2))))
    steps = rng.integers(1, 100001, size=50)
    out["lrate"] = float(np.max(np.abs(np.array([lrate(int(s), 512, 4000) for s in steps])
                                       - lrate_np(steps, 512, 4000))))
    out["pe"] = float(np.max(np.abs(np.array(positional_encoding_loop(50, 16)) - positional_encoding_np(50, 16))))
    logits, correct = rng.normal(size=10), int(rng.integers(0, 10))
    out["smoothing"] = abs(smoothed_ce_loop(logits.tolist(), correct, 0.1) - smoothed_ce_np(logits, correct, 0.1))
    return out


def experiment_lines(seeds: Sequence[int]) -> list[str]:
    results = {seed: experiment_differences(seed) for seed in seeds}
    lines = ["Largest absolute difference between the loop version and the NumPy version",
             "pe uses the same 50 positions and width 16 for every seed; other inputs vary",
             "formula      " + "  ".join(f"seed {s:<4}" for s in seeds) + "  largest    range across seeds"]
    overall = 0.0
    for name in FORMULAS:
        row = [results[s][name] for s in seeds]
        overall = max(overall, max(row))
        lines.append(f"{name:<12} " + "  ".join(f"{d:.1e}  " for d in row)
                     + f"  {max(row):.1e}    {min(row):.1e} to {max(row):.1e}")
    lines.append(f"largest difference anywhere: {overall:.1e}")
    lines.append(f"every difference below 1e-12: {overall < 1e-12}")
    return lines


# ------------------------------------------------------------------ the tables
# (symbol, how to say it, LaTeX command, typical meaning in this program)
GREEK: list[tuple[str, str, str, str]] = [
    ("α", "AL-fuh", r"\alpha", "a step size or a mixing weight; the LoRA scale in Chapter 17"),
    ("β", "BAY-tuh (US), BEE-tuh (UK)", r"\beta", "Adam's two decay rates β₁ and β₂ (paper §5.3)"),
    ("γ", "GAM-uh", r"\gamma", "a scale factor, such as the learned gain in layer normalization"),
    ("δ", "DEL-tuh", r"\delta", "a small change; with two subscripts, the Kronecker delta of N.11"),
    ("ε", "EP-sih-lon", r"\epsilon", "a small positive number: Adam's ϵ = 10⁻⁹ and the label smoothing ϵ_ls = 0.1 (paper §5.3, §5.4)"),
    ("η", "AY-tuh (US), EE-tuh (UK)", r"\eta", "the learning rate"),
    ("θ", "THAY-tuh (US), THEE-tuh (UK)", r"\theta", "all the parameters of a model, collected in one list"),
    ("λ", "LAM-duh", r"\lambda", "the strength of a penalty, such as weight decay; an eigenvalue in linear algebra"),
    ("μ", "myoo", r"\mu", "a mean (an average)"),
    ("σ", "SIG-muh", r"\sigma", "a standard deviation; also the sigmoid function"),
    ("Σ", "capital SIG-muh; as an operation, say “the sum”", r"\Sigma, \sum", "add up a list of terms (N.5)"),
    ("π", "pie", r"\pi", "the number 3.14159…; in reinforcement learning, a policy"),
    ("Π", "capital pie; as an operation, say “the product”", r"\Pi, \prod", "multiply a list of terms (N.7)"),
    ("τ", "taw, or tow to rhyme with “now”", r"\tau", "the temperature that divides the logits before softmax"),
    ("φ", "fie or fee", r"\phi", "a second set of parameters, a feature function, or an angle"),
    ("∂", "say “partial”; some say “del” or “dee”", r"\partial", "a partial derivative: change one input, hold the others fixed (N.15)"),
    ("∇", "NAB-luh; also read “del” or “grad”", r"\nabla", "the gradient: all partial derivatives in one list (N.15)"),
]


def greek_rows() -> list[tuple[str, str, str, str, str]]:
    """Add the official Unicode character name, looked up by code, to each row."""
    return [(sym, unicodedata.name(sym), say, latex, meaning) for sym, say, latex, meaning in GREEK]


def greek_table() -> list[str]:
    lines = ["| Symbol | Unicode name | Say it | LaTeX | Typical meaning in this program |", "|---|---|---|---|---|"]
    for sym, name, say, latex, meaning in greek_rows():
        lines.append(f"| {sym} | {name} | {say} | `{latex}` | {meaning} |")
    return lines


# (unit, notation in LaTeX, say it, plain Python, NumPy)
LOOKUP: list[tuple[str, str, str, str, str]] = [
    ("N.1", r"$x_i$", "x sub i", "`x[i - 1]`", "`x[i - 1]`"),
    ("N.2", r"$W_{ij}$", "W sub i j", "`W[i - 1][j - 1]`", "`W[i - 1, j - 1]`"),
    ("N.3", r"$x^2$", "x squared", "`x ** 2`", "`x ** 2` (each entry)"),
    ("N.3", r"$x^{(l)}$", "x superscript l; x at layer l", "`xs[l]`, a label and not a power", "`xs[l]`"),
    ("N.3", r"$A^\top$", "A transpose", "`[[A[i][j] for i in range(m)] for j in range(n)]`", "`A.T`"),
    ("N.5", r"$\sum_{i=1}^{n} x_i$", "the sum from i equals 1 to n of x sub i", "`sum(x[i - 1] for i in range(1, n + 1))`", "`np.sum(x)`"),
    ("N.6", r"$\sum_{j} A_{ij}$", "the sum over j of A sub i j (one total per row)", "`[sum(row) for row in A]`", "`np.sum(A, axis=1)`"),
    ("N.6", r"$\sum_{i}\sum_{j} A_{ij}$", "the sum over i and j of A sub i j", "`sum(sum(row) for row in A)`", "`np.sum(A)`"),
    ("N.7", r"$\prod_{i=1}^{n} x_i$", "the product from i equals 1 to n of x sub i", "`math.prod(x)`", "`np.prod(x)`"),
    ("N.8", r"$x \in \mathbb{R}^{d}$", "x is in R d; x is a list of d real numbers", "`len(x) == d`", "`x.shape == (d,)`"),
    ("N.8", r"$W \in \mathbb{R}^{m \times n}$", "W is in R m by n; m rows and n columns", "`len(W) == m and len(W[0]) == n`", "`W.shape == (m, n)`"),
    ("N.8", r"$a \in S$", "a is in S; a is an element of S", "`a in S`", "`np.isin(a, list(S))`"),
    ("N.9", r"$f(x; \theta)$", "f of x, with parameters theta", "`f(x, theta)`", "`f(x, theta)`"),
    ("N.9", r"$(f \circ g)(x)$", "f after g, of x", "`f(g(x))`", "`f(g(x))`"),
    ("N.10", r"$\max_i x_i$", "the max over i of x sub i", "`max(x)`", "`np.max(x)`"),
    ("N.10", r"$\arg\max_i x_i$", "the arg max over i of x sub i", "`x.index(max(x))` (counts from 0)", "`np.argmax(x)` (counts from 0)"),
    ("N.11", r"$\mathbb{1}[c]$", "the indicator of c; one if c is true, else zero", "`1 if c else 0`", "`np.asarray(c, dtype=int)`"),
    ("N.11", r"$\delta_{ij}$", "delta sub i j; one if i equals j, else zero", "`1 if i == j else 0`", "`np.eye(n)[i - 1, j - 1]`"),
    ("N.12", r"$\lvert x \rvert$", "the absolute value of x", "`abs(x)`", "`np.abs(x)`"),
    ("N.12", r"$\lVert x \rVert$", "the norm of x", "`math.sqrt(sum(v * v for v in x))`", "`np.linalg.norm(x)`"),
    ("N.13", r"$a \approx b$", "a is approximately equal to b", "`math.isclose(a, b)`", "`np.allclose(a, b)`"),
    ("N.13", r"$a := b$", "a is defined as b", "`a = b`", "`a = b`"),
    ("N.14", r"$\mathbb{E}_{x \sim p}[f(x)]$", "the expectation of f of x, with x drawn from p", "`sum(p[i] * f(x[i]) for i in range(n))`", "`np.sum(p * f(x))`, or `np.mean(f(samples))`"),
    ("N.15", r"$\frac{\partial L}{\partial w}$", "partial L, partial w; the partial derivative of L with respect to w", "`(L(w + h) - L(w)) / h` (an estimate, small `h`)", "the same estimate, one entry of the gradient"),
    ("N.15", r"$\nabla_\theta L$", "grad L with respect to theta; the gradient of L", "a list with one partial derivative per parameter", "an array with the same shape as `theta`"),
    ("N.16", r"$O(n^2)$", "big O of n squared; order n squared", "example: two nested constant-work loops over `range(n)`", "eventually at most a fixed constant times `n * n`"),
    ("N.17", r"$\mathrm{softmax}(z)_i$", "softmax of z, entry i", "`math.exp(z[i - 1]) / sum(math.exp(v) for v in z)`", "`(np.exp(z) / np.sum(np.exp(z)))[i - 1]`"),
    ("N.18", r"$QK^\top$", "Q K transpose", "three nested loops (`matmul`)", "`Q @ K.T`"),
    ("N.19", r"$\max(0, x)$", "the max of zero and x (ReLU)", "`max(0.0, x)`", "`np.maximum(0, x)`"),
    ("N.21", r"$x^{-0.5}$", "x to the minus one half; one over the square root of x", "`x ** -0.5`", "`x ** -0.5`"),
]


def lookup_table() -> list[str]:
    lines = ["| Unit | Notation | Say it | Plain Python | NumPy |", "|---|---|---|---|---|"]
    for unit, notation, say, python, numpy_call in LOOKUP:
        lines.append(f"| {unit} | {notation} | {say} | {python} | {numpy_call} |")
    return lines


def sigma_lines(lower: int, upper: int) -> list[str]:
    """Unroll the sum of i squared from lower to upper, term by term."""
    rows = sigma_terms(lambda i: i * i, lower, upper)
    lines = [f"sum from i = {lower} to {upper} of i^2",
             f'say: "the sum from i equals {lower} to {upper} of i squared"']
    if not rows:
        lines.append("no value of i satisfies the bounds: the sum is empty and equals 0")
        return lines
    lines.append(f"number of terms: {upper} - {lower} + 1 = {len(rows)}")
    lines.append("  i   term i^2   running total")
    for i, term, total in rows:
        lines.append(f"{i:>3}   {term:>8}   {total:>13}")
    lines.append("unrolled: " + " + ".join(str(term) for _, term, _ in rows) + f" = {rows[-1][2]}")
    lines.append(f"sum(...) agrees: {sum(i * i for i in range(lower, upper + 1)) == rows[-1][2]}"
                 f"   np.sum agrees: {int(np.sum(np.arange(lower, upper + 1) ** 2)) == rows[-1][2]}")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Transcripts for Math Foundations 1E: reading math notation.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("greek", help="the Greek-letter table (Markdown)")
    p_sigma = sub.add_parser("sigma", help="unroll the sum of i squared between two bounds")
    p_sigma.add_argument("lower", type=int)
    p_sigma.add_argument("upper", type=int)
    p_formula = sub.add_parser("formula", help="read, unroll and compute one paper formula")
    p_formula.add_argument("name", choices=sorted(FORMULAS))
    p_exp = sub.add_parser("experiment", help="loop versus NumPy on random inputs")
    p_exp.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    sub.add_parser("lookup", help="the notation-to-Python table (Markdown)")
    args = parser.parse_args(argv)
    if args.command == "greek":
        lines = greek_table()
    elif args.command == "sigma":
        lines = sigma_lines(args.lower, args.upper)
    elif args.command == "formula":
        lines = FORMULAS[args.name]()
    elif args.command == "experiment":
        lines = experiment_lines(args.seeds)
    else:
        lines = lookup_table()
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
