# Chapter 17: Linear algebra, deeper: rank, SVD, projections, rotations, and LoRA

> **Level:** 301. Assumes Chapters 2, 8 (and Chapter 11.5 for the fine-tuning demo).
> **Goal:** Understand the handful of linear-algebra facts that explain why attention heads are low-rank, why RoPE makes attention scores depend only on relative position, and what the residual stream is geometrically. Then derive LoRA from those facts, implement it in 25 lines, fine-tune DistilBERT with it, and merge the result back into the model.
> **Prerequisites / deeper math:** prereq lessons 021–030 ([linear algebra](../prereq/lessons/03_linear_algebra/021_vectors_and_shapes.md)) and 065–071, 075–079 ([deeper numerical algebra](../prereq/lessons/08_deeper_linear_algebra/065_determinants_from_multilinearity.md)) develop rank, QR, SVD and conditioning.
> **Code:** `code/11_linear_algebra_lora.py` (prints every number below, writes the three figures) and `code/test_lora.py`. · notebook: [notebooks/nb17_linear_algebra_lora.ipynb](../notebooks/nb17_linear_algebra_lora.ipynb)

---

## 17.1 Why this chapter

Chapter 2 taught you that a matrix is a function from vectors to vectors, and Chapter 8 used that to show that each attention head's score matrix $W_i^Q W_i^{K\top}$ is "$d\times d$, rank $\le d_k$." We never said what *rank* means, why a product has small rank, or why that matters. The same gap sits under three other things we have used: "RoPE preserves dot products" (Chapter 12.6), "a head reads from and writes to the residual stream" (Chapter 8.10), and "LoRA trains small low-rank adapter matrices" (Chapter 11.5).

Five facts fill the gap:

| Fact | Where it bites |
|---|---|
| A $d\times d$ product of a $d\times r$ and an $r\times d$ matrix has rank $\le r$ | every attention head; LoRA |
| Orthogonal matrices preserve lengths and dot products | RoPE; LayerNorm's geometry |
| Every matrix is $U\Sigma V^\top$, and dropping small singular values is the best low-rank approximation | compressibility; what LoRA assumes |
| A projection picks out the part of a vector that lies in a subspace | what a head "sees" |
| Norms and the condition number measure how much a matrix can stretch | why normalization layers exist |

Everything is checked numerically on two real models: the random-initialized `code/transformer.py` model and GPT-2 small's actual weights. Run the script once; it takes about 15 seconds on CPU after the weights are cached.

```bash
OMP_NUM_THREADS=4 python code/11_linear_algebra_lora.py
```

---

### 🧠 Think: the question behind this chapter

Is the useful fine-tuning change lower-rank than the pretrained weight itself? [Hu and colleagues](../paper/explainers/hu_lora_2106.09685.md) investigated this to reduce adaptation costs. Full fine-tuning updates every matrix entry; LoRA restricts the change to a product through a narrow intermediate dimension. A synthetic *teacher* (a weight change we construct ourselves, so we know its rank exactly, and then ask LoRA to reproduce) lets us test that restriction before real language data and a real pretrained checkpoint complicate the picture.

Predict the held-out error ranking of ranks 1, 4 and 8 when the true update has rank four. Prediction: ____ (write it in your log before continuing).

## 17.2 A matrix is a map: column space, rank, null space

**Simple version.** A matrix $A$ takes every vector $x$ to $Ax$. Picture what it does to the whole plane. A "healthy" $2\times2$ matrix stretches and tilts the plane: a circle becomes an ellipse. A degenerate one flattens the plane onto a line: every input lands somewhere on that line, and whole directions of input are squashed to zero.

![A rank-2 matrix maps the unit circle to an ellipse; a rank-1 matrix maps the whole plane onto a line](figures/rank_squash.png)

The middle panel is $A=\begin{bmatrix}2&1\\1&1\end{bmatrix}$. The right panel is $A=\begin{bmatrix}2&1\\4&2\end{bmatrix}$: its second row is twice its first, so both rows "point the same way," and so do its columns ($[2,4]^\top = 2\,[1,2]^\top$). Every output $Ax = x_1[2,4]^\top + x_2[1,2]^\top$ is a multiple of $[1,2]^\top$. The plane is squashed onto that line.

**Worked example.** With $A=\begin{bmatrix}2&1\\4&2\end{bmatrix}$:
$$A\begin{bmatrix}1\\0\end{bmatrix}=\begin{bmatrix}2\\4\end{bmatrix},\qquad A\begin{bmatrix}0\\1\end{bmatrix}=\begin{bmatrix}1\\2\end{bmatrix},\qquad A\begin{bmatrix}1\\-2\end{bmatrix}=\begin{bmatrix}2-2\\4-4\end{bmatrix}=\begin{bmatrix}0\\0\end{bmatrix}.$$
The direction $[1,-2]^\top$ is killed. The script confirms: `A_one @ [1,-2]/sqrt5 = [0. 0.]`.

**Formal version.** For an $m\times n$ matrix $A$ (a map from $\mathbb R^n$ to $\mathbb R^m$):

- The **column space** (or *range*) is the set of all outputs $\{Ax\}$. It is spanned by the columns of $A$, because $Ax = \sum_j x_j\,(\text{column } j)$ (Chapter 2.5's matrix–vector product, read column by column instead of row by row).
- The **rank** is the dimension of the column space: how many *independent* directions the outputs can span. A rank-1 matrix maps everything onto a line; rank 2, onto a plane; rank $n$ with $m=n$, onto the whole space ("full rank").
- The **null space** (or *kernel*) is the set of inputs mapped to zero, $\{x: Ax=0\}$. Its dimension is $n-\text{rank}$ (the rank–nullity theorem): of the $n$ independent input directions, $\text{rank}$ survive into the output and the other $n-\text{rank}$ are thrown away. The number of output directions that are never reached is a different count, $m-\text{rank}$, and the two agree only for a square matrix ($m=n$). For $\begin{bmatrix}1&0&1\\0&1&1\end{bmatrix}$ ($m=2$, $n=3$, rank 2) every output is reached, yet the input direction $[-1,-1,1]^\top$ is sent to zero.
- A rank-1 matrix is always an **outer product** $A = u v^\top$ ($u\in\mathbb R^m$, $v\in\mathbb R^n$): $A x = u\,(v\cdot x)$, "measure $x$ along $v$, then output that much of $u$." Our example is $u=[1,2]^\top$, $v=[2,1]^\top$; the script prints `np.outer([1,2],[2,1])` and gets $A$ back. A rank-$r$ matrix is a sum of $r$ outer products. Remember this: it is the whole idea of LoRA.

Row rank equals column rank (we state this without proof), so you can count independent rows or independent columns; the answer is the same, and it never exceeds $\min(m,n)$.

```python
A_one = np.array([[2., 1.], [4., 2.]])
print(np.linalg.matrix_rank(A_one))        # 1
print(np.outer([1, 2], [2, 1]))            # [[2 1] [4 2]]  = A_one
```

---

## 17.3 Rank of a product, and why every attention head is low-rank

**Claim.** $\operatorname{rank}(AB)\le\min(\operatorname{rank}A,\operatorname{rank}B)$.

**Proof (two lines).** Every column of $AB$ is $A$ times a column of $B$, so it lies in the column space of $A$: $\operatorname{rank}(AB)\le\operatorname{rank}A$. Every row of $AB$ is a row of $A$ times $B$, so it lies in the row space of $B$: $\operatorname{rank}(AB)\le\operatorname{rank}B$. $\square$

In particular, if $A$ is $d\times r$ and $B$ is $r\times d$, then $AB$ is a big $d\times d$ matrix whose rank is at most $r$, however big $d$ is. **A product through a narrow middle is low-rank.**

**Apply it to attention.** Chapter 8.8(c) wrote head $i$'s score as $x_a\,(W_i^Q W_i^{K\top})\,x_b^\top/\sqrt{d_k}$. The middle matrix is $(d\times d_k)(d_k\times d)$, so its rank is at most $d_k$: with $d=512$ and $d_k=64$, this $512\times512$ matrix is only 64-dimensional in its action. Head $i$ cannot measure similarity along more than 64 directions of the 512-dimensional residual stream. The same holds for the value–output path $W_i^V W_i^O$ of Chapter 8.8(b).

**On the random-initialized `code/transformer.py` model.** `nn.Linear` stores its weight as `(out, in)` and computes `x @ W.T`, so the paper's $W^Q$ (in $\times$ out) is `w_q.weight.T`, and head $i$ owns output columns $64i$ to $64(i+1)$. We take head 0 of encoder layer 0 and count how many singular values (defined in 17.6; for now: "how many directions survive") are above $10^{-6}$ of the largest:

```
W_Q^(0) shape (512, 64), W_K^(0) shape (512, 64), product shape (512, 512)
numerical rank of W_Q^(0) W_K^(0)T = 64  (d_k = 64)
singular values 62..66: ['5.74e-01', '5.59e-01', '9.65e-08', '9.50e-08', '9.44e-08']
rank of the FULL (all heads) W_Q W_K^T = 512
```

Singular values 1 through 64 are of order 1; from number 65 on they are round-off ($10^{-8}$). The full $W^QW^{K\top}$ with all eight heads stacked is full rank, 512: eight 64-dimensional pieces, but each head only ever sees its own piece.

**On GPT-2 small's real weights.** GPT-2 ($d=768$, 12 heads, $d_k=64$) fuses the three projections into one [`Conv1D`](https://huggingface.co/docs/transformers/main/en/internal/modeling_utils) layer `c_attn` whose weight has shape (768, 2304) and computes `x @ W + b` (note: *not* transposed like `nn.Linear`). Columns 0–767 are $W^Q$, 768–1535 are $W^K$, 1536–2303 are $W^V$; within each, head $h$ owns columns $64h$ to $64(h+1)$. The output projection `c_proj.weight` is (768, 768), and head $h$ owns *rows* $64h$ to $64(h+1)$ (it multiplies the concatenated heads from the left side of the row-vector convention).

```python
Wqkv = blk.attn.c_attn.weight                       # (768, 2304)
WQ, WK, WV = Wqkv[:, :768], Wqkv[:, 768:1536], Wqkv[:, 1536:]
WQh, WKh, WVh = WQ[:, :64], WK[:, :64], WV[:, :64]  # head 0: (768, 64) each
WOh = blk.attn.c_proj.weight[:64, :]                # head 0's rows of W_O: (64, 768)
QK = WQh @ WKh.T                                    # (768, 768)
OV = WVh @ WOh                                      # (768, 768)
```

```
head 0: rank(W_Q W_K^T) = 64, rank(W_V W_O) = 64  (both 768x768 matrices)
  sigma_1 = 66.657, sigma_64 = 14.461, sigma_65 = 4.16e-06, sigma_768 = 1.40e-09
  rank of layer-0 FULL W_Q W_K^T (all 12 heads) = 766
  rank of W_V W_O summed over all 12 heads     = 766
```

A trained $768\times768$ matrix with 589,824 entries, and only 64 of its 768 singular values are non-zero (the 65th is $4\cdot10^{-6}$, more than six orders of magnitude below the 64th). This is not something training chose; it is forced by the shapes. The 12-head sums come out at 766 rather than 768 because two singular values fall below our $10^{-6}$ relative tolerance. Unlike the per-head 64, nothing in the shapes forces this (a product of two $768\times768$ matrices can have rank 768): these are near-null directions the trained weights happen to have, not a bottleneck. `test_qk_product_rank_at_most_dk` checks the random case and also that zeroing 10 columns of $W^Q$ drops the product's rank to 54.

---

## 17.4 Orthogonal matrices, rotations, and why RoPE works

**Simple version.** A rotation turns every arrow by the same angle. It changes no lengths and no angles between arrows, so it changes no dot products. If you rotate the query by "its position" and the key by "its position," the dot product only remembers the *difference* of the two positions.

**Formal version.** A square matrix $R$ is **orthogonal** if $R^\top R = I$, i.e. its columns are unit vectors that are mutually perpendicular. Then for any $x, y$:
$$(Rx)\cdot(Ry) = (Rx)^\top(Ry) = x^\top R^\top R\,y = x^\top y = x\cdot y,$$
so dot products, and hence lengths ($\|Rx\|^2 = (Rx)\cdot(Rx) = \|x\|^2$) and angles, are preserved. The 2-D rotation by angle $\theta$ is
$$R(\theta)=\begin{bmatrix}\cos\theta&-\sin\theta\\ \sin\theta&\cos\theta\end{bmatrix},\qquad R(\theta)^\top R(\theta)=\begin{bmatrix}\cos^2+\sin^2&0\\0&\sin^2+\cos^2\end{bmatrix}=I.$$
Rotations compose by adding angles: $R(\alpha)R(\beta)=R(\alpha+\beta)$ (multiply out and use the angle-addition formulas, exactly as in Chapter 8.7). And $R(\theta)^\top = R(-\theta)$.

**RoPE, proved for one 2-D block.** RoPE (Chapter 12.6) rotates the query at position $m$ by $R_m = R(m\theta)$ and the key at position $n$ by $R_n=R(n\theta)$. Then
$$(R_m q)\cdot(R_n k) = q^\top R_m^\top R_n\,k = q^\top R(-m\theta)R(n\theta)\,k = q^\top R\big((n-m)\theta\big)\,k = q\cdot R_{n-m}k.$$
The score depends on $q$, $k$, and $n-m$ only. Shift both tokens by 100 positions and nothing changes. A $d$-dimensional RoPE is a block-diagonal matrix of $d/2$ such rotations, each with its own frequency $\theta_i = 10000^{-2i/d}$; block-diagonal matrices multiply block by block, so the identity holds for the whole vector, with $R_{n-m}$ now meaning "rotate block $i$ by $(n-m)\theta_i$." This is Chapter 8.7's "$PE_{pos+k}$ is a linear function of $PE_{pos}$," moved from the embedding into the dot product itself.

**Measured.** With $d=8$ and explicit rotation matrices:

```
||R_3^T R_3 - I||_max = 1.11e-16
||R_3^T R_7 - R_4||_max = 1.11e-16  (R_m^T R_n = R_{n-m})
||q|| = 1.8627, ||R_3 q|| = 1.8627  (length preserved)
(R_3 q).(R_7 k) = -1.83360   q.(R_4 k) = -1.83360
```

And with the `rope()` function of `code/07_modern_blocks.py`, placing the *same* $q$ at every position $m$ and the same $k$ at every position $n$, the $T\times T$ score table has constant diagonals:

```
rope(): score(m=3,n=7) = -1.16859, score(m=10,n=14) = -1.16859, score(m=0,n=4) = -1.16859
        max over all (m,n) with n-m=4 of |score - score(0,4)| = 4.77e-07
```

(The $4.8\cdot10^{-7}$ is float32 round-off; the matrices above were float64.) `test_rope_dot_product_depends_only_on_offset` checks offsets 0, 1, 5 and 13.

**Why this is the right property.** Chapter 8.6 proved attention is permutation-equivariant: without positions, "the cat sat" and "sat the cat" give the same scores. Adding sinusoids fixes that but makes the score depend on *absolute* positions through cross terms such as $x_aW^QW^{K\top}PE_b^\top$ and $PE_aW^QW^{K\top}PE_b^\top$ whose meaning drifts along the sequence (the raw $PE_a\cdot PE_b$ depends only on $a-b$, but the learned matrix in between breaks that). RoPE makes the only position-dependent quantity $n-m$, so unchanged $q,k$ at the same offset have the same score. Contextual representations need not stay unchanged at position 5,000; relative-position algebra alone does not guarantee context extrapolation (Chapter 25 §25.7).

---

## 17.5 Eigenvalues and eigenvectors (briefly)

**Simple version.** Most vectors get tilted by a matrix. An **eigenvector** is a direction that does not tilt: $Av=\lambda v$. The matrix only *stretches* it, by the **eigenvalue** $\lambda$. Along eigenvectors a matrix behaves like plain multiplication by a number.

**Worked example.** $S=\begin{bmatrix}2&1\\1&2\end{bmatrix}$. Try $v=[1,1]^\top$: $Sv=[3,3]^\top=3v$, so $\lambda=3$. Try $v=[1,-1]^\top$: $Sv=[1,-1]^\top=1\cdot v$, so $\lambda=1$. The script's `np.linalg.eigh` returns eigenvalues `[1. 3.]` with eigenvectors $[-1,1]/\sqrt2$ and $[1,1]/\sqrt2$ (signs are arbitrary). A **symmetric** matrix ($S=S^\top$) always has real eigenvalues and perpendicular eigenvectors, so $S = Q\Lambda Q^\top$ with $Q$ orthogonal: "rotate into the eigen-directions, stretch each by $\lambda_i$, rotate back."

Why we care: eigenvalues of symmetric matrices are what the SVD generalizes to *any* matrix, and the eigenvalues of the loss's **Hessian** (the matrix of second derivatives, i.e. the curvature in every direction) set how large a learning rate you can use (Chapter 18 shows this on a 2-D loss surface). We will not need more than that.

---

## 17.6 The SVD and the Eckart–Young theorem

**Simple version.** Every matrix, square or not, is "rotate, stretch along perpendicular axes, rotate." The stretch factors are the **singular values**. Big ones are directions the matrix cares about; tiny ones are directions it nearly ignores. Keep only the big ones and you get a smaller matrix that does almost the same thing. The list of singular values, the **spectrum**, tells you how compressible the matrix is.

**Formal version.** Any $m\times n$ matrix has a **singular value decomposition**
$$W = U\,\Sigma\,V^\top,\qquad U\in\mathbb R^{m\times k},\ \Sigma=\operatorname{diag}(\sigma_1\ge\sigma_2\ge\dots\ge\sigma_k\ge0),\ V\in\mathbb R^{n\times k},\ k=\min(m,n),$$
with $U^\top U = I$ and $V^\top V=I$ (orthonormal columns). Reading left to right for a row vector $x$ (our convention, $xW = xU\Sigma V^\top$): $xU$ expresses $x$ in the "input directions" $u_1,\dots,u_k$; $\Sigma$ scales coordinate $i$ by $\sigma_i$; $V^\top$ lays the result along "output directions" $v_1,\dots,v_k$. Equivalently $W=\sum_{i=1}^k\sigma_i\,u_iv_i^\top$: a sum of $k$ rank-1 outer products, ordered from most to least important. Facts that follow:

- $\operatorname{rank}W$ = number of non-zero $\sigma_i$. That is what "numerical rank" counted in 17.3.
- $\|W\|_F^2=\sum_{ij}W_{ij}^2=\sum_i\sigma_i^2$ (the **Frobenius norm**; orthogonal matrices don't change it).
- The eigenvalues of $W^\top W$ are $\sigma_i^2$ and its eigenvectors are the $v_i$; that is how the SVD relates to 17.5.

**Eckart–Young theorem (stated, not proved; [*Mathematics for Machine Learning*](https://mml-book.github.io/book/mml-book.pdf), Theorem 4.25, gives the spectral-norm case).** Let $W_r=\sum_{i=1}^r\sigma_iu_iv_i^\top$ be the SVD with everything past the $r$-th term dropped. Then among *all* matrices of rank $\le r$, $W_r$ is the closest to $W$, both in Frobenius norm and in spectral norm, and the errors are
$$\|W-W_r\|_F=\sqrt{\textstyle\sum_{i>r}\sigma_i^2},\qquad \|W-W_r\|_2=\sigma_{r+1}.$$
So the spectrum *is* the compressibility curve: a fast-decaying spectrum means a small $r$ captures almost everything.

**Measured on GPT-2.** We decompose layer 0's MLP input matrix `mlp.c_fc.weight`, shape $768\times3072$ (Chapter 8.11's 3072 "keys"):

```
U (768, 768), Sigma (768,), V^T (768, 3072)
||U^T U - I||_max = 6.9e-15, ||V^T V - I||_max = 6.9e-15
reconstruction ||U Sigma V^T - W||_max = 2.9e-14
sigma_1 = 42.105, sigma_8 = 15.211, sigma_32 = 12.321, sigma_128 = 9.979, sigma_768 = 0.949
||W||_F = 216.839 = sqrt(sum sigma_i^2) = 216.839
rank   8: relative Frobenius error 0.9548  (= sqrt(sum_{i>r} sigma_i^2)/||W||_F = 0.9548), params    30,720 vs 2,359,296
rank  32: relative Frobenius error 0.9067  (= sqrt(sum_{i>r} sigma_i^2)/||W||_F = 0.9067), params   122,880 vs 2,359,296
rank 128: relative Frobenius error 0.7589  (= sqrt(sum_{i>r} sigma_i^2)/||W||_F = 0.7589), params   491,520 vs 2,359,296
rank 768: relative Frobenius error 0.0000  (= sqrt(sum_{i>r} sigma_i^2)/||W||_F = 0.0000), params 2,949,120 vs 2,359,296
random matrix, same ||.||_F: sigma_1 = 11.721, sigma_768 = 3.951; rank-128 error 0.8339 (GPT-2: 0.7589)
energy in top 128 of 768 singular values: GPT-2 0.424, random 0.305
```

![Singular-value spectrum of GPT-2's c_fc vs a random matrix, and the Eckart–Young error curve](figures/svd_spectrum.png)

Read this honestly. The trained matrix is *more* structured than a random one (a few large singular values: $\sigma_1=42$ versus 12 for the random matrix with the same Frobenius norm; the rank-128 error is 0.76 versus 0.83), but it is **not** low-rank: keeping 128 of 768 directions still leaves an error whose Frobenius norm is 76% of $\|W\|_F$ (the top 128 hold only 42% of $\|W\|_F^2$), and a rank-128 factorization $768\times128$ plus $128\times3072$ already costs 491,520 parameters, a fifth of the original. The last line of the table is also instructive: at $r=768$ the factored form has *more* parameters than $W$ itself, because $r(m+n)>mn$ once $r>mn/(m+n)=614$. Low-rank storage only pays below that break-even rank.

This is the key fact for LoRA, so say it precisely: **pretrained weight matrices are not low-rank, and compressing them with the SVD hurts. What LoRA bets on is that the *change* during fine-tuning is low-rank.** Those are different matrices with (empirically) very different spectra. `test_eckart_young_error_monotone_and_formula` checks that the truncation error decreases monotonically with $r$, equals $\sqrt{\sum_{i>r}\sigma_i^2}$, and beats a random rank-$r$ matrix.

**Where this leaves the 🧠 question.** The question was whether the useful fine-tuning change is lower-rank than the pretrained weight. This spectrum answers only the second half: the pretrained weight is not low-rank (keeping 128 of 768 directions still leaves a relative error of 0.7589). It says nothing about the *change*, because we have not fine-tuned anything yet. To test a claim about the change you need a case where the change's rank is known, which is why the 🔬 Do block builds a synthetic teacher.

---

## 17.7 Projections and subspaces: what a head reads and writes

**Simple version.** Shine a light straight down on an arrow and look at its shadow on the floor: that is the projection of the arrow onto the plane of the floor. A head only sees the "shadow" of the residual stream on its own 64-dimensional floor, and it can only push the residual stream along another 64-dimensional floor.

**Formal version.** A **subspace** is a flat set through the origin (a line, a plane, ...), closed under addition and scaling. If $U$ ($d\times r$) has orthonormal columns spanning a subspace $\mathcal S$, the **orthogonal projection** onto $\mathcal S$ is $P = UU^\top$ ($d\times d$). It satisfies $P^2=P$ (projecting twice changes nothing), $P^\top=P$, $\operatorname{rank}P=\operatorname{trace}P=r$, and it splits any $x$ into $Px\in\mathcal S$ and $x-Px\perp\mathcal S$. A projection is the simplest non-trivial low-rank matrix: eigenvalues 1 ($r$ of them) and 0 ($d-r$ of them).

**Measured (GPT-2 layer 0, head 0).** $U$ = an orthonormal basis of the column space of $W_0^Q$ (via the QR decomposition, which writes any matrix as an orthonormal $Q$ times a triangular $R$; `np.linalg.qr`), $P=UU^\top$, $x$ a random 768-vector:

```
P^2 = P: 2.2e-16;  P symmetric: 0.0e+00;  trace(P) = 64.0 = dimension of the subspace
||x|| = 28.490, ||P x|| = 7.804, ||x - P x|| = 27.401, (P x).(x - P x) = 7.8e-15
||x W_Q - (P x) W_Q|| = 7.9e-14,  ||(x - P x) W_Q|| = 6.0e-14
```

Chapter 8.10's phrase "a head reads from a subspace of the residual stream" now has an exact meaning. $xW_0^Q = (Px)W_0^Q$: the query sees only the 64-dimensional shadow $Px$, and the 704-dimensional remainder $x-Px$ (here 96% of $x$'s length) is invisible to this head's query. The same holds for its key and value projections, each with its own subspace. On the output side, $x W_0^V W_0^O$ is a row vector in the row space of $W_0^O$ (64-dimensional), so the head can only *add* vectors from that subspace into the stream:

```
a head output o = x W_V W_O lies in a 64-dim subspace: ||P_w o - o|| / ||o|| = 1.3e-07
```

Heads in the same layer use different subspaces, but not perpendicular ones. The **principal angles** between two subspaces (the singular values of $U_0^\top U_1$ are their cosines) for heads 0 and 1:

```
principal cosines between head 0 and head 1 read subspaces: max 0.908, median 0.231, min 0.000  (0 = orthogonal, 1 = shared direction)
```

Some directions are nearly shared (cosine 0.91), most are weakly related, and the least-shared pair is nearly perpendicular (its cosine rounds to 0.000).

> **Superposition (a research interpretation, not a theorem).** A $d$-dimensional residual stream has only $d$ perpendicular directions, yet interpretability work (Elhage et al., 2022, "Toy Models of Superposition") finds models that represent many more *features* than $d$ by assigning them nearly-perpendicular directions, accepting a little interference between them. If true, "a head reads from a 64-dimensional subspace" means it reads a 64-dimensional *mixture* of more than 64 features, and the projections above are the right tool but the subspaces are not axis-aligned or feature-aligned. Treat this as a current hypothesis with growing evidence.

---

## 17.8 Norms and conditioning (practical notes)

**Vector and matrix norms.** For vectors we use $\|x\|=\sqrt{x\cdot x}$ (Chapter 2.3). For matrices, two norms matter here. The **Frobenius norm** $\|W\|_F=\sqrt{\sum_{ij}W_{ij}^2}=\sqrt{\sum_i\sigma_i^2}$ treats the matrix as one long vector. The **spectral norm** $\|W\|_2=\sigma_1=\max_{\|x\|=1}\|xW\|$ is the largest factor by which $W$ can stretch any vector. For GPT-2's `c_fc`: $\|W\|_F=216.8$, $\|W\|_2=42.1$. The spectral norm is the one that bounds activations: $\|xW\|\le\sigma_1\|x\|$ always.

**Condition number.** $\kappa(W)=\sigma_1/\sigma_{\min}$: how unequally the matrix stretches its best and worst directions. For `c_fc`, $\kappa=42.105/0.949\approx 44.4$. A large $\kappa$ means some directions are amplified 44 times more than others; gradient descent then sees a long narrow valley, and a learning rate small enough for the stiff direction is painfully slow for the flat one (this is the eigenvalue remark in 17.5 applied to the loss surface; Chapter 18.2 draws the valley). Very large singular values also make activations and gradients grow with depth (each layer multiplies by up to $\sigma_1$), which is where instability comes from. Practical responses: small initialization scales, the paper's $1/\sqrt{d_k}$ scaling (Chapter 8.2 is exactly a statement about the norm of $QK^\top$), Adam's per-coordinate normalization (Chapter 10.4), gradient clipping, and the normalization layers below. Some methods (spectral normalization, and "μP"-style parameterizations that choose init and learning-rate scales per layer so training behaves the same at every width) control $\sigma_1$ directly.

**What LayerNorm and RMSNorm do to the norm.** The residual stream is a sum of everything every layer has ever added (Chapter 8.10), so its norm grows with depth. Measured on GPT-2 for one 12-token sentence (mean row norm after the embedding, then after each of the 12 blocks):

```
mean ||residual stream row|| after embedding, then after each of 12 blocks (pre-LN GPT-2):
  5.6, 63.5, 106.3, 272.0, 291.9, 311.0, 323.6, 337.7, 354.1, 375.4, 408.4, 491.2, 417.0
after the final LayerNorm ln_f: 205.4  (a unit-variance row would have norm sqrt(768) = 27.7; ln_f's learned gain has ||gamma|| = 56.8)
```

From 5.6 to a peak of 491.2 after block 11: an 88-fold growth. GPT-2 is pre-LN, so no sub-layer ever sees this raw vector. Each attention and MLP block reads $\text{LN}(x)$, whose norm before the learned gain is $\sqrt{dv/(v+\epsilon)}$, approximately $\sqrt d\approx27.7$ when variance $v\gg\epsilon$ (Chapter 8.10). RMSNorm (Chapter 12.4) does the same without subtracting the mean: with mean square $m_2$, its normalized vector has norm $\sqrt{dm_2/(m_2+\epsilon)}$, approaching $\sqrt d$. So the residual stream itself can have any norm, and what each sub-layer's weights multiply has an approximately controlled norm; that is the practical reason these layers make deep stacks trainable. (The final `ln_f` output has norm 205 rather than 27.7 because its learned $\gamma$ is large, $\|\gamma\|=56.8$; it has been tuned so the tied output embedding sees the scale it wants.)

---

## 17.9 LoRA, derived

Now combine 17.2–17.6.

**Fine-tuning changes each weight matrix.** Full fine-tuning (Chapter 11.5) starts from pretrained $W_0\in\mathbb R^{d_\text{out}\times d_\text{in}}$ and ends at $W_0+\Delta W$. The number of trainable parameters is the number of entries of all the $\Delta W$'s: every one of DistilBERT's 66,955,010 parameters, or all 175 billion of GPT-3's. Each needs a gradient, and Adam needs two more floats of state per parameter (Chapter 10.4), so memory is about three to four copies of the model.

**The hypothesis.** A pretrained model already does most of what the task needs; adapting it is a small, structured change. Hu et al. (2021, "LoRA: Low-Rank Adaptation of Large Language Models") hypothesized that $\Delta W$ has **low intrinsic rank**: it can be well approximated by a rank-$r$ matrix with $r\ll\min(d_\text{in},d_\text{out})$. By 17.2, a rank-$r$ matrix is a product through an $r$-wide middle, so instead of learning $\Delta W$ and hoping it is low-rank, learn it *in factored form*:
$$W = W_0 + \frac{\alpha}{r}\,BA,\qquad A\in\mathbb R^{r\times d_\text{in}},\ B\in\mathbb R^{d_\text{out}\times r}.$$
By 17.3, $\operatorname{rank}(BA)\le r$ no matter what training does to $A$ and $B$. The forward pass of the layer becomes
$$y = xW_0^\top + \frac{\alpha}{r}\,(xA^\top)B^\top,$$
with $xA^\top$ an $r$-dimensional "reading" of $x$ along $r$ learned directions and $B^\top$ writing $r$ learned output directions (compare 17.7: the update reads from and writes to $r$-dimensional subspaces). $W_0$ is **frozen**: no gradient, no optimizer state.

**Why $B=0$ at initialization.** We want training to start *at the pretrained model*, otherwise the first steps would be undoing random damage. $BA=0$ is guaranteed if either factor is zero. If both were zero, the gradient of the loss with respect to $A$ is $\propto B^\top(\dots)=0$ and with respect to $B$ is $\propto(\dots)A^\top=0$: training could never leave zero. So initialize $A$ randomly (we use $\mathcal N(0,1/d_\text{in})$; the paper uses a random Gaussian) and $B=0$. At step 0 the update is zero, $\partial L/\partial B\ne0$, and once $B$ moves, $A$ starts learning too. `test_lora_gradients_flow_only_to_adapters` checks exactly this: at init, `base.weight.grad is None`, `B.grad != 0`, `A.grad == 0`.

**The $\alpha/r$ scale.** The product $BA$ has $r$ terms, so its typical size grows with $r$. Dividing by $r$ and multiplying by a constant $\alpha$ keeps the update's scale roughly independent of $r$, so a learning rate tuned at one rank transfers to another. $\alpha$ is a hyperparameter, often set to $r$ or $2r$ (we use $\alpha=2r$).

**Parameter count.** $r(d_\text{in}+d_\text{out})$ instead of $d_\text{in}d_\text{out}$. For one $768\times768$ projection at $r=8$: $8\cdot1536=12{,}288$ instead of $589{,}824$, a 48-fold reduction, and it only stops paying off at the break-even rank $d_\text{in}d_\text{out}/(d_\text{in}+d_\text{out})=384$. The paper applied LoRA to the query and value projections $W_q, W_v$ of every layer. Our script computes those cases:

```
GPT-2 small: q,v in 12 layers: full     14,155,776  LoRA r=1       36,864  ratio 384x
GPT-2 small: q,v in 12 layers: full     14,155,776  LoRA r=4      147,456  ratio 96x
GPT-2 small: q,v in 12 layers: full     14,155,776  LoRA r=8      294,912  ratio 48x
GPT-3 175B (d=12288, 96 layers): q,v in 96 layers: full 28,991,029,248  LoRA r=1    4,718,592  ratio 6,144x
GPT-3 175B (d=12288, 96 layers): q,v in 96 layers: full 28,991,029,248  LoRA r=4   18,874,368  ratio 1,536x
GPT-3 175B (d=12288, 96 layers): q,v in 96 layers: full 28,991,029,248  LoRA r=8   37,748,736  ratio 768x
GPT-3 175B total params / LoRA(r=4, q+v) = 9,272x
```

Against the whole 175B model, $r=4$ on $W_q,W_v$ trains 1 parameter in 9,272. The LoRA paper's abstract reports that LoRA "can reduce the number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times" for GPT-3 175B; our count is consistent with that order of magnitude.

**Forward cost.** The extra work per token is $x A^\top$ ($d_\text{in}\cdot r$ multiply-adds) then $\cdot B^\top$ ($r\cdot d_\text{out}$): $r(d_\text{in}+d_\text{out})$, the same as the parameter count, versus $d_\text{in}d_\text{out}$ for the base layer. At $r=8$ on a $768\times768$ layer that is a 2% overhead during training.

**Merging at inference: zero overhead.** Because everything is linear, $xW_0^\top+\frac{\alpha}{r}(xA^\top)B^\top = x\big(W_0+\frac{\alpha}{r}BA\big)^\top$. After training, compute $W'=W_0+\frac{\alpha}{r}BA$ **once**, store it as an ordinary weight, and delete $A,B$. The fine-tuned model has exactly the architecture and latency of the original. Conversely, keeping $A,B$ separate (a few megabytes) lets you serve many tasks from one copy of $W_0$ and swap adapters per request. (Contrast adapter *layers* inserted between blocks, which can't be merged and add latency.)

**Where to apply it.** The paper's main GPT-3 experiments adapted $W_q$ and $W_v$ only, with small $r$ (its Table 6 shows $r=1$ or $2$ on $W_q,W_v$ already performing close to larger ranks). Common practice today (e.g. QLoRA, and the `peft` library's `target_modules="all-linear"` option; its per-model defaults are often just $q,v$) applies LoRA to *all* linear layers: $q,k,v,o$ and the MLP matrices, at $r$ of 8–64. Any newly created layer, such as a classification head, has no pretrained $W_0$ to freeze and is simply trained in full. LoRA is also the usual way to run the SFT and DPO stages of Chapter 24 cheaply on large models.

---

## 17.10 LoRA from scratch on the DistilBERT classifier

We reuse Chapter 11.5's setup: DistilBERT (`distilbert-base-uncased`), the 24 training sentences and 4 test sentences of `code/06_finetune_classifier.py` (copied into our script), the same batch size 8 and 6 epochs. The wrapper:

```python
class LoRALinear(nn.Module):
    """y = x W^T + b  +  (alpha/r) * x A^T B^T."""
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)                                   # freeze W_0 and b
        d_out, d_in = base.weight.shape
        self.r, self.scale = r, alpha / r
        self.A = nn.Parameter(torch.randn(r, d_in) / math.sqrt(d_in))   # (r, d_in)   random
        self.B = nn.Parameter(torch.zeros(d_out, r))                      # (d_out, r)  zero

    def forward(self, x):                                                 # x: (..., d_in)
        return self.base(x) + self.scale * ((x @ self.A.T) @ self.B.T)    # (..., d_out)

    def delta_w(self):
        return self.scale * (self.B @ self.A)                             # (d_out, d_in), rank <= r

    def merged(self) -> nn.Linear:
        lin = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        lin.weight.data = self.base.weight.data + self.delta_w().data     # W' = W_0 + (alpha/r) B A
        if self.base.bias is not None:
            lin.bias.data = self.base.bias.data.clone()
        return lin
```

Note the bracketing in `forward`: `(x @ A.T) @ B.T` computes the cheap $r$-dimensional intermediate; `x @ (B @ A).T` would form the full $d_\text{out}\times d_\text{in}$ product every step and throw away the savings. Applying it is a loop over DistilBERT's six layers, replacing `attention.q_lin` and `attention.v_lin`, then un-freezing the new head (`pre_classifier`, `classifier`), which has no pretrained weights:

```python
def add_lora(model, r, alpha, targets=("q_lin", "v_lin")):
    for p in model.parameters():
        p.requires_grad_(False)
    for layer in model.distilbert.transformer.layer:
        for name in targets:
            setattr(layer.attention, name, LoRALinear(getattr(layer.attention, name), r, alpha))
    for p in list(model.pre_classifier.parameters()) + list(model.classifier.parameters()):
        p.requires_grad_(True)
```

The training loop is Chapter 11.5's, with the optimizer built from `[p for p in model.parameters() if p.requires_grad]`. The only hyperparameter change is the learning rate: LoRA uses $10^{-3}$ instead of $5\cdot10^{-5}$. Because $B$ starts at zero and the base is frozen, there is nothing to "nudge gently"; LoRA runs typically use learning rates 10–20 times larger than full fine-tuning (unverified as a general ratio). Output:

```
FULL fine-tuning: trainable parameters 66,955,010 of 66,955,010
    epoch 0  loss 0.689
    epoch 1  loss 0.583
    epoch 2  loss 0.396
    epoch 3  loss 0.236
    epoch 4  loss 0.117
    epoch 5  loss 0.064
  time 6s
LoRA r=8 on 12 layers (q_lin, v_lin x 6): adapter params 147,456 (= 12 * 8 * (768+768) = 147,456), new classifier head 592,130, trainable total 739,586 = 1.10% of full
  with B = 0 the wrapped model's outputs are unchanged: max |dP| = 0.0e+00
    epoch 0  loss 0.700
    epoch 1  loss 0.473
    epoch 2  loss 0.151
    epoch 3  loss 0.009
    epoch 4  loss 0.000
    epoch 5  loss 0.000
  time 2s

Test predictions, P(positive):
    full  LoRA8  sentence
    0.95   1.00  What a lovely, charming little film
    0.04   0.00  The battery died within an hour, very annoying
    0.96   1.00  Our waiter was kind and the dessert was excellent
    0.04   0.00  I regret buying this, total rubbish
```

Three things to read off:

1. **Trainable parameters: 739,586 versus 66,955,010 (1.10%).** The adapters themselves are 147,456 $=12\cdot8\cdot(768+768)$; the rest is the new classification head, which both methods must train from scratch. The frozen 66.4M parameters need no gradients and no Adam state. (Timings are on a 32-core machine limited to 4 threads and vary between runs; the 6 s versus 2 s gap comes from skipping weight gradients and Adam updates for the frozen layers; we did not profile which part dominates.)
2. **At step 0 the LoRA model is the pretrained model**: `max |dP| = 0.0e+00` between the wrapped and unwrapped model's predictions, not merely small.
3. **Same test behaviour.** Both reach the same four verdicts on sentences they never saw. LoRA's probabilities are more extreme (1.00/0.00) and its training loss hits 0.000, because its 20-times-larger learning rate overfits 24 sentences faster, not because LoRA is "better"; on a real dataset you would tune the learning rate and watch validation loss (Chapter 11.5).

**Merging.** After training, each adapter's update really has rank 8 and is small next to the base weight, and merging it into a plain `nn.Linear` changes nothing:

```
layer-0 q_lin update: rank(dW) = 8, ||dW||_F = 0.993, ||W||_F = 33.311
after merging into plain nn.Linear layers: max |P_merged - P_lora| = 2.3e-11; LoRALinear modules left: 0
```

$2.3\cdot10^{-11}$ is float32 round-off from summing in a different order. The merged model is a stock `DistilBertForSequenceClassification` again: same parameter count, same latency, and it can be saved with `save_pretrained` like any other. `test_lora_equals_base_at_init` and `test_merged_weights_equal_lora_forward` check both facts on small random layers.

**Rank sweep.** Re-running with $r\in\{1,4,16\}$ (and $\alpha=2r$):

```
r=1  trainable   610,562  final loss 0.013  P(pos) on test = ['0.99', '0.00', '1.00', '0.00']  (2s)
r=4  trainable   665,858  final loss 0.000  P(pos) on test = ['1.00', '0.00', '1.00', '0.00']  (3s)
r=16 trainable   887,042  final loss 0.000  P(pos) on test = ['1.00', '0.00', '1.00', '0.00']  (2s)
full  trainable 66,955,010  final loss 0.064  P(pos) on test = ['0.95', '0.04', '0.96', '0.04']
```

![Training loss per epoch for full fine-tuning and LoRA at ranks 1, 4, 8, 16](figures/lora_rank_sweep.png)

Even $r=1$ (18,432 adapter parameters: one input direction and one output direction per projection) solves this toy task, which matches the paper's finding (its Table 6) that very small ranks suffice for many tasks. Higher rank converges faster here; on this 24-sentence problem that is not evidence of anything beyond "more capacity fits faster." The honest summary: the low-rank hypothesis is about the *task's* intrinsic dimension, and a 2-class sentiment task has a very low one.

Notice why this sweep cannot settle the 🧠 question. Every rank, even $r=1$, gets all four test verdicts right, so the measurement has no room to show a difference: a *ceiling effect*. A useful design needs a task on which the arms can disagree. The 🔬 Do block's teacher has a change of known rank four, so if rank matters, rank one must fit it worse; if rank one fits it just as well, the rank story is wrong for that teacher.

---

## 17.11 Other ideas that are "just linear algebra"

**Weight tying (Chapter 7.3).** The input embedding ($V\times d$) and the pre-softmax matrix ($d\times V$) are one matrix used as $E$ and $E^\top$. GPT-2 does it too; the script checks that `lm_head.weight` and `wte.weight` share storage (`True`) and that this saves $50257\times768=38{,}597{,}376$ parameters, 31% of GPT-2 small. Geometrically: the logit for word $w$ is the dot product of the final residual-stream vector with $w$'s embedding, so "predict the next word" means "point the residual stream at that word's embedding."

**Grouped-query attention (Chapter 12.7).** With 8 query heads and 2 key/value heads, $W^K$ and $W^V$ shrink from $d\times d$ to $d\times d/4$: for $d=512$, 524,288 K/V parameters become 131,072, and, more importantly, the KV cache (Chapter 10.8) shrinks 4-fold. In 17.7's language, four query heads read their keys from the *same* 64-dimensional subspace; the low-rank structure is shared rather than reduced.

**Quantization: a different compression axis (pointer).** Low rank reduces the number of *directions* a matrix uses; quantization keeps every entry but stores each in 8, 4 or fewer bits instead of 16 or 32. The two compose: QLoRA keeps a 4-bit frozen $W_0$ and trains 16-bit $A,B$ on top. The linear-algebra view is that rounding $W_0$ adds a dense error matrix $E$ with small spectral norm (17.8), and a well-chosen LoRA update can partly cancel it. Chapter 22 implements int8 weight quantization and measures its error; this paragraph is only the pointer.

---

## 17.12 Summary

| Fact | One-line statement | Where it was used |
|---|---|---|
| Rank | dimension of the column space; rank-1 = outer product $uv^\top$ | 17.2 |
| Rank of a product | $\operatorname{rank}(AB)\le\min(\operatorname{rank}A,\operatorname{rank}B)$; $d\times r$ times $r\times d$ has rank $\le r$ | heads: 64 of 768 singular values; LoRA |
| Orthogonal | $R^\top R=I$ preserves dot products; $R_m^\top R_n=R_{n-m}$ | RoPE depends on $n-m$ only |
| Eigen | $Av=\lambda v$; symmetric $\Rightarrow$ $Q\Lambda Q^\top$ | curvature, SVD |
| SVD | $W=U\Sigma V^\top=\sum\sigma_iu_iv_i^\top$; Eckart–Young: top-$r$ terms are the best rank-$r$ approximation, error $\sqrt{\sum_{i>r}\sigma_i^2}$ | spectrum = compressibility; GPT-2 `c_fc` is *not* low-rank |
| Projection | $P=UU^\top$, $P^2=P$; $xW^Q=(Px)W^Q$ | a head reads/writes a 64-dim subspace |
| Norms | $\|W\|_F=\sqrt{\sum\sigma_i^2}$, $\|W\|_2=\sigma_1$, $\kappa=\sigma_1/\sigma_{\min}$ | LN pins the norm each sub-layer sees |
| LoRA | $W_0+\frac{\alpha}{r}BA$, $B=0$ at init, $r(d_\text{in}+d_\text{out})$ params, merge $W'=W_0+\frac{\alpha}{r}BA$ | 1.10% trainable, identical outputs after merge |

---

### 🔬 Do: an experiment, end to end

**Research move: a planted-ground-truth test with a seed-spread replication.** You construct the answer (a weight change of known rank four) and ask whether the method recovers it. Three seeds show whether the rank ordering is a property of the method or of one draw.

**Hypothesis:** rank sufficient to represent the teacher update improves held-out error, but extra rank need not improve finite-step optimization. **Prediction:** the held-out ranking of ranks 1, 4 and 8 you wrote in 🧠.

**Design.** Load the original `LoRALinear` definition from `code/11_linear_algebra_lora.py` without executing its top-level pretrained-model demo. Freeze a random 16-by-16 base layer; construct a rank-four teacher change from Gaussian factors. Use 64 fixed training and 64 held-out Gaussian inputs per seed. Compare ranks 1, 4 and 8 with alpha twice rank, Adam learning rate 0.03 and 200 full-batch updates (each update uses all 64 training inputs). Reset the adapter initialization seed for each rank. The frozen base is the no-adaptation baseline (`base_mse`); also check merged outputs. Equal updates are not equal compute.

**Metrics:** held-out mean squared error against the teacher (`heldout_mse`), with `base_mse` as the no-adaptation reference, trainable parameter count, and the merge error. **Error bar and variance source:** seeds 0, 1 and 2 change the base layer, the teacher, the data and the adapter initialization. Report the range of `heldout_mse` per rank across seeds, and count in how many seeds each rank ordering holds.

**[run here]** on your CPU (about 2 s; no downloads, no GPU). The author's reference is committed in `runs/research/reference/ch17/`, so your run goes to `mine/`:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch17_lora_rank.py --out work/chapters/ch17/mine
```

Results table template: fill one row per arm; preserve every seed and failure.

| seed | rank | steps | trainable | base_mse | heldout_mse | merge_max_error |
| --- | --- | --- | --- | --- | --- | --- |
| ____ | ____ | ____ | ____ | ____ | ____ | ____ |

Reference output **[run here]** on the x86 workstation (author's raw and full-precision values: `runs/research/reference/ch17/raw.txt` and `results.json`):

```text
[run here] x86 CPU; OMP_NUM_THREADS=4; ch17; smoke=False
seed | rank | steps | trainable | base_mse | heldout_mse | merge_max_error
0 | 1 | 200 | 32 | 0.208522 | 0.115127 | 3.57628e-07
0 | 4 | 200 | 128 | 0.208522 | 1.01519e-05 | 4.76837e-07
0 | 8 | 200 | 256 | 0.208522 | 7.4296e-08 | 3.57628e-07
1 | 1 | 200 | 32 | 0.269692 | 0.153967 | 3.57628e-07
1 | 4 | 200 | 128 | 0.269692 | 1.99852e-10 | 4.76837e-07
1 | 8 | 200 | 256 | 0.269692 | 1.34323e-10 | 3.57628e-07
2 | 1 | 200 | 32 | 0.306361 | 0.103131 | 4.76837e-07
2 | 4 | 200 | 128 | 0.306361 | 9.42454e-07 | 5.96046e-07
2 | 8 | 200 | 256 | 0.306361 | 2.77463e-05 | 4.76837e-07
```

Compare your rows with these; float32 training can differ in the last digits across library versions, so compare orders of magnitude and orderings before digits. Which difference reflects representational limits, and which could reflect optimization? Seed 2 is a useful counterexample to "more rank always helps."

**What would change your mind:** if rank one reached held-out error within a factor of ten of rank four in any seed, the representational explanation would be refuted for this teacher (a rank-one adapter cannot represent a rank-four change exactly, so it should stay near the error of the best rank-one approximation). If rank eight beat rank four in every seed by orders of magnitude, "extra rank need not help optimization" would lose its only evidence. **What this does not show:** that natural fine-tuning changes are low-rank. The teacher was built to be low-rank, so this study tests the method, not the world. A full-rank teacher is the decisive follow-up control.

### 🛠 Build: the artefact

Keep a paired rank-sweep table including baseline MSE, trainable counts and merge errors in `work/chapters/ch17/mine/`. The driver saved `raw.txt`, `results.json` and `environment.json` there. Add `results.md` (your nine rows, the per-rank ranges, and a paragraph on the seed-2 reversal) and `abstract.md`. Compare with the author's `runs/research/reference/ch17/results.md`; do not copy it. Your log stays at `work/chapters/ch17/log.md`.

**Done when** this prints `ok` (it fails on a fresh clone, and passes only after your own run, write-up and scored log):

```bash
d=work/chapters/ch17; test -f $d/mine/results.json && grep -q '"smoke": false' $d/mine/environment.json \
  && .venv/bin/python -c "import json;r=json.load(open('$d/mine/results.json'));assert len(r)==9 and all(x['trainable']==32*x['rank'] and x['merge_max_error']<1e-5 for x in r)" \
  && grep -qi 'seed 2' $d/mine/results.md \
  && test "$(wc -w < $d/mine/abstract.md)" -ge 120 && ! cmp -s $d/mine/abstract.md runs/research/reference/ch17/abstract.md \
  && grep -Eqi '^Prediction score[^:]*: *(hit|near|miss)' $d/log.md && echo ok
```

### 🗣 Speak: explain it out loud

Record a two-minute explanation of **your** sweep, filling this skeleton: **claim**: ranks four and eight fit this rank-four teacher far better than rank one. **Why**: the narrow factorization restricts which update matrices can be represented. **Evidence**: every seed's rank-one error next to its rank-four error, including your rank-four versus rank-eight reversal. **Caveat**: the teacher was constructed to have low rank; natural adaptation need not.

**Whiteboard task:** draw the teacher update's four-dimensional route and the adapter's rank-one route; distinguish inability to represent from failure to optimize. Redraw it from memory tomorrow and next week; it joins the chapter's Check-yourself cards in the Anki export.

**Write your own 150-word abstract** (130–170 words) in `work/chapters/ch17/mine/abstract.md` from your rows. The author's model below (also `runs/research/reference/ch17/abstract.md`) shows the structure; the done-when refuses a byte copy.

We tested the tutorial’s LoRA implementation against a synthetic teacher whose update had rank four. A frozen 16-by-16 base layer was adapted at ranks 1, 4 and 8 using identical per-seed data, learning rate and 200-update budgets. Across three seeds, rank-one held-out mean squared errors ranged from 0.103131 to 0.153967, while rank-four errors ranged from 1.99852e-10 to 1.01519e-05. Higher rank was not uniformly better: for seed 2, rank eight produced 2.77463e-05 versus 9.42454e-07 at rank four. All merge discrepancies were below 1e-5. The results distinguish sufficient representational rank from finite-budget optimization success. Because the teacher was explicitly constructed with a low-rank change, this study does not establish low-rank adaptation of natural language tasks. Equal updates also imply unequal compute across ranks. A full-rank teacher and a matched-compute sweep would test the boundaries of the interpretation before extending it to pretrained models or claiming general efficiency. Measure that compute budget explicitly.

Research discussion:

- “Why not call rank eight the best adapter?” *It loses to rank four for one seed, uses more parameters, and the budget was matched by updates rather than compute.*
- “What experiment could kill the low-rank explanation?” *Use a teacher with substantial energy beyond rank four and test whether the same small adapter still fits equally well.*

**The senior-researcher follow-up question:** “Rank four's seed-2 error is $9.4\cdot10^{-7}$ and rank eight's is $2.8\cdot10^{-5}$, against a base error of 0.31. Is that reversal a finding, or are both just 'solved'?” *A good answer compares both numbers with the scale of the problem: each is more than four orders of magnitude below `base_mse`, so for most purposes both fits are perfect and the reversal is an optimization detail, not a capacity result. Deciding which matters needs a tolerance set in advance (for example "solved means below $10^{-4}\times$ base") and a learning rate tuned per rank, because Adam at a shared rate is not equally well tuned for 32 and 256 parameters.*

### 📓 Act: the researcher's log

Copy [the research-log template](../code/research/research_log_template.md) to `work/chapters/ch17/log.md`. Fill **date/timezone; question; prediction before running; setup** (source hashes, controls and budget); **result** (all arms and raw paths); **interpretation; surprise; prediction score; decision; next** (one discriminating experiment, a minutes-scale cost ceiling and a stopping rule). Do not replace an incorrect prediction after seeing the output.

**Score the prediction** you wrote in 🧠 against your nine rows. Keep the template's `Prediction score` line and start the answer with one word: **hit** if your full ranking held in every seed; **near** if you put rank one last (which every seed confirms) but your four-versus-eight order failed in at least one seed; **miss** if you expected rank one to compete. Add one sentence on why, for example whether you were thinking about capacity or about optimization.

Open questions (real ones; the chapter does not settle them):

- [How does quantization of the frozen base change adaptation error?](../paper/explainers/dettmers_qlora_2305.14314.md)
- [How should optimizer choices be matched across adapter ranks?](18_optimization_deep_dive.md)
- [How much of a real fine-tuning change lies outside its top few singular directions?](../paper/explainers/hu_lora_2106.09685.md)

**Submit for critique:** render the fixed prompt with your files, then paste it into Claude or Codex with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/chapters/ch17/log.md ABSTRACT=work/chapters/ch17/mine/abstract.md RESULTS=work/chapters/ch17/mine/results.md RAW=work/chapters/ch17/mine/raw.txt > work/chapters/ch17/critique_prompt.txt
```

Ask for scores on claim precision, design validity, evidence, communication and next step ([critique_prompt.md](../code/research/critique_prompt.md) explains the protocol). Save the exact critique and your three-line response (agree / disagree with evidence / next step) in the log, then make the highest-leverage revision. At the monthly [mentor review](../MENTOR.md), use this artefact as evidence for your five-skill self-score.

## ✅ Check yourself

1. What is the rank of a $512\times512$ matrix formed as the product of a $512\times64$ matrix and a $64\times512$ matrix? *(At most 64, by 17.3: every column of the product lies in the column space of the $512\times64$ factor, which has at most 64 dimensions. For random factors it is exactly 64, as the script measures.)*
2. A $2\times2$ matrix sends every vector onto the line through $[1,2]^\top$. What is its rank, and what is the dimension of its null space? *(Rank 1; null space dimension $2-1=1$: one direction, in our example $[1,-2]^\top$, is sent to zero.)*
3. Why can $BA$ be merged into $W$ at inference? *(The layer is linear in its weight: $xW_0^\top+\frac{\alpha}{r}(xA^\top)B^\top=x(W_0+\frac{\alpha}{r}BA)^\top$ for every $x$. So computing $W'=W_0+\frac{\alpha}{r}BA$ once and using it as an ordinary weight gives identical outputs, with no extra matrices and no extra latency; we measured a difference of $2.3\cdot10^{-11}$.)*
4. Why is $B$ initialized to zero and $A$ randomly, rather than both to zero or both randomly? *(Both random: the model starts perturbed away from the pretrained weights. Both zero: $\partial L/\partial A\propto B^\top(\cdot)=0$ and $\partial L/\partial B\propto(\cdot)A^\top=0$, so nothing ever moves. One zero, one random: update is zero at step 0, and the gradient of the zero factor is non-zero, so training proceeds.)*
5. Prove that $(R_mq)\cdot(R_nk)$ depends only on $n-m$ for 2-D rotations. *($R_m^\top R_n=R(-m\theta)R(n\theta)=R((n-m)\theta)$ because $R^\top=R^{-1}$ for orthogonal matrices and rotations add angles; so the dot product equals $q\cdot R_{n-m}k$.)*
6. GPT-2's `c_fc` ($768\times3072$) has $\sigma_1=42.1$ and $\|W\|_F=216.8$. What fraction of $\|W\|_F^2$ does the single best rank-1 approximation capture, and is the matrix "low-rank"? *($42.1^2/216.8^2=0.038$, under 4%. Not low-rank: 128 of 768 directions still leave a relative error of 0.76. What LoRA assumes is low-rank is the fine-tuning update, not the pretrained weight.)*
7. How many trainable parameters does LoRA with $r=4$ add to a $12288\times12288$ projection, and how does that compare with the full matrix? *($4\cdot(12288+12288)=98{,}304$ versus $12288^2=150{,}994{,}944$: 1,536 times fewer.)*
8. "A head reads from a subspace of the residual stream." State this as an equation and name the dimension for GPT-2 small. *($xW_h^Q=(Px)W_h^Q$ where $P=UU^\top$ projects onto the column space of $W_h^Q$, which has dimension $d_k=64$ of the 768-dimensional stream. The remaining 704 dimensions of $x$ are invisible to that head's query.)*

## Sources

All URLs were opened on 2026-12-08; the claim-by-claim record is in runs/review_20261208/cite-c/sources_checked_17_linear_algebra.md (local/historical artifact omitted). Every measured number (GPT-2 spectra, ranks, norms, the DistilBERT runs, the reference sweep) is this repository's own run and was not rechecked. The parameter counts in §17.9 were recomputed here and agree.

**Primary sources**

1. Marc Peter Deisenroth, A. Aldo Faisal and Cheng Soon Ong, *Mathematics for Machine Learning* (Cambridge University Press, 2020), the authors' free copy at <https://mml-book.github.io/book/mml-book.pdf> (§2.6.2: “the column rank equals the row rank”; Theorem 2.24, rank–nullity; Definition 3.8, orthogonal matrix; §3.8, projection matrices, P² = P; Theorem 4.15, the spectral theorem for symmetric matrices; Theorem 4.22, the SVD; Theorem 4.25, Eckart–Young in the spectral norm with error σ_(k+1); the condition number; §17.2, §17.4 to §17.8).
2. *NumPy v2.5 Manual*, NumPy Developers: [numpy.linalg.matrix_rank](https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_rank.html) (“Return matrix rank of array using SVD method”; §17.2, §17.3) and [numpy.linalg.eigh](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html) (real symmetric input; eigenvalues in ascending order; §17.5). *SciPy documentation*, [scipy.linalg.subspace_angles](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.subspace_angles.html) (principal angles between subspaces; its result agreed here with the singular values of U₀ᵀU₁; §17.7).
3. *PyTorch 2.15 documentation*, [torch.nn.Linear](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Linear.html) (y = xAᵀ + b; weight of shape (out_features, in_features); §17.3, §17.10).
4. *Transformers documentation*, Hugging Face, [Conv1D](https://huggingface.co/docs/transformers/main/en/internal/modeling_utils) (“Basically works like a linear layer but the weights are transposed”; §17.3). The GPT-2 small configuration file, <https://huggingface.co/openai-community/gpt2/blob/main/config.json> (`n_embd` 768, `n_head` 12, `n_layer` 12, `vocab_size` 50257; §17.3, §17.11).
5. Jianlin Su and co-authors, “RoFormer: Enhanced Transformer with Rotary Position Embedding”, 2021, <https://arxiv.org/abs/2104.09864> (“RoPE encodes the absolute position with a rotation matrix and meanwhile incorporates the explicit relative position dependency”; θ_i = 10000^(−2(i−1)/d) for i = 1 … d/2; §17.4).
6. Edward J. Hu and co-authors, “LoRA: Low-Rank Adaptation of Large Language Models”, 2021, <https://arxiv.org/abs/2106.09685> (abstract: “reduce the number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times”; §4.1: the low “intrinsic rank” hypothesis, “a random Gaussian initialization for A and zero for B”, the α/r scale that “helps to reduce the need to retune hyperparameters when we vary r”, no additional inference latency; §3: adapter layers add latency; §4.2 and §7.1: LoRA on W_q and W_v; Table 6: “a rank as small as one suffices for adapting both Wq and Wv on these datasets”; 4.7M trainable parameters for GPT-3; 🧠, §17.9, §17.10).
7. Tom B. Brown and co-authors, “Language Models are Few-Shot Learners”, 2020, <https://arxiv.org/abs/2005.14165> (Table 2.1: GPT-3 175B has 96 layers and d_model 12288; §17.9).
8. Tim Dettmers, Artidoro Pagnoni, Ari Holtzman and Luke Zettlemoyer, “QLoRA: Efficient Finetuning of Quantized LLMs”, 2023, <https://arxiv.org/abs/2305.14314> (a frozen 4-bit base model; computation in 16-bit BrainFloat; “adapters at every network layer”; §17.9, §17.11). *PEFT documentation*, Hugging Face, [LoRA](https://huggingface.co/docs/peft/package_reference/lora) (“The default LoRA settings in PEFT add trainable weights to the query and value layers of each attention block”; `target_modules="all-linear"`; §17.9).
9. Nelson Elhage and co-authors, “Toy Models of Superposition”, 2022, <https://arxiv.org/abs/2209.10652> (“models represent more features than they have dimensions. We call this phenomenon superposition”, at the cost of interference; §17.7).
10. Takeru Miyato, Toshiki Kataoka, Masanori Koyama and Yuichi Yoshida, “Spectral Normalization for Generative Adversarial Networks”, ICLR 2018, <https://arxiv.org/abs/1802.05957> (normalizes the spectral norm of each weight matrix so that σ(W) = 1; §17.8). Greg Yang and co-authors, “Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer”, NeurIPS 2021, <https://arxiv.org/abs/2203.03466> (in μP “many optimal HPs remain stable even as model size changes”; §17.8).
11. Joshua Ainslie and co-authors, “GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints”, EMNLP 2023, <https://arxiv.org/abs/2305.13245> (one key and value head shared by each group of query heads; §17.11).
12. Diederik P. Kingma and Jimmy Ba, “Adam: A Method for Stochastic Optimization”, ICLR 2015, <https://arxiv.org/abs/1412.6980> (two moment estimates per parameter; §17.9).

**Secondary sources to expand with**

- Gilbert Strang, *Introduction to Linear Algebra* (Wellesley-Cambridge Press) and the MIT 18.06 lectures, <https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/>: the four subspaces, rank, projections, eigenvalues and the SVD at first-course level (not opened here).
- Lloyd N. Trefethen and David Bau III, *Numerical Linear Algebra* (SIAM, 1997): the SVD, low-rank approximation in both norms, QR and conditioning, in short lectures (not opened here).
- Gene H. Golub and Charles F. Van Loan, *Matrix Computations*, 4th ed. (Johns Hopkins University Press, 2013): the reference for principal angles between subspaces and for the Eckart–Young–Mirsky theorem (not opened here).
- Nelson Elhage and co-authors, “A Mathematical Framework for Transformer Circuits”, 2021, <https://transformer-circuits.pub/2021/framework/index.html>: the QK and OV circuits and the residual stream as subspaces that heads read and write (not opened here).

**Unverified claims**

- Eckart–Young in the Frobenius norm, with error √(Σ_(i>r) σ_i²) (§17.6): the textbook opened states the spectral-norm case only. The chapter's test and a run here confirm the error formula and that random rank-r matrices do worse; that is a check, not a proof. See Golub and Van Loan, or Eckart and Young (1936).
- rank(AB) ≤ min(rank A, rank B) (§17.3): proved in the lesson; no textbook statement was opened.
- “LoRA runs typically use learning rates 10–20 times larger than full fine-tuning” (§17.10): the LoRA paper's RoBERTa runs use 4·10⁻⁴ to 5·10⁻⁴ but give no such ratio. Labelled (unverified) in the text.
- α “often set to r or 2r”, and today's practice of r between 8 and 64 on all linear layers (§17.9): the LoRA paper sets α to the first r tried; the QLoRA paper searches r from 8 to 256. The typical ranges are a summary of practice, not a sourced number.
- μP-style parameterizations “control σ₁ directly” (§17.8): the paper opened describes scaling of initialization and learning rate with width, not a constraint on the largest singular value.
- Full fine-tuning needs “about three to four copies of the model” in memory (§17.9): follows from weights, gradients and Adam's two moments; no measurement was opened.
- “LoRA is also the usual way to run the SFT and DPO stages … cheaply” (§17.9): a statement about practice; no source opened.

Next: [Chapter 18: Optimization deep dive: how Transformers actually get trained →](18_optimization_deep_dive.md)
