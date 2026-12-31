# Chapter 5: Sequences before Transformers

> **Level:** 101–201.
> **Goal:** Understand how text becomes numbers (tokens and embeddings), how models handled sequences before 2017 (RNNs, LSTMs, seq2seq, the first attention), and the precise problems the Transformer was invented to solve. The paper's introduction and §4 ("Why Self-Attention") assume you know all of this.


### 🧠 Think: the question behind this chapter

A model can only work with a fixed list of text pieces (its *vocabulary*, §5.2). What happens when it meets a word that is not on the list? Older translation systems kept one entry per whole word and turned every rare word into a single "unknown" marker. [Sennrich, Haddow and Birch](../paper/explainers/sennrich_bpe_1508.07909.md) fixed much of this by building words out of smaller learned pieces (*subwords*), glued together from single letters by repeated *merges* (§5.2 shows how). But gluing known letters together cannot help with a letter the system has never seen.

In §5.2's toy example, `lowest` is a new word made of known letters, and `zoo` contains a letter (`z`) that never appears in the training words. Predict: after six merges, do *both* words come out with no "unknown" pieces, only one of them, or neither?

Prediction: ____ (write it in your log before continuing)


---

## 5.1 What makes sequences special

In a sequence, **order carries meaning**:
- "The dog bit the man" vs "The man bit the dog"
- "not bad" vs "bad, not..."

And meaning depends on **context**, sometimes far away:
- "The **animal** didn't cross the street because **it** was too tired." What does *it* refer to? The animal.
- "The animal didn't cross the **street** because **it** was too wide." Now *it* = the street.

A good sequence model must (1) know the order of words and (2) let each word's meaning be shaped by other relevant words, near or far.

---

## 5.2 Tokenization: chopping text into pieces

A model has a fixed **vocabulary** of pieces, called **tokens**, each with an integer ID. **Tokenization** splits text into those pieces.

| Strategy | "unbelievably" becomes | Pros | Cons |
|---|---|---|---|
| Characters | u n b e l i e v a b l y | tiny vocab (~100) for a restricted alphabet | unseen characters can become "unknown"; very long sequences; meaning is far from characters |
| Words | unbelievably | short sequences | huge vocab; any unseen word = "unknown" |
| **Subwords** (BPE, WordPiece) | un + believ + ably | best of both | needs a learned merge table |

The paper uses **subwords**: byte-pair encoding (BPE) with a **shared ~37,000-token vocabulary** for English–German, and a 32,000 word-piece vocabulary for English–French. "Shared" means the same vocabulary covers both languages, which is what allows the embedding-sharing trick in Chapter 7.

### How BPE learns its vocabulary (worked example)
Start with characters and repeatedly **merge the most frequent adjacent pair**. Take a toy corpus with word counts (`</w>` marks a word ending):

```
l o w </w>         ×5
l o w e r </w>     ×2
n e w e s t </w>   ×6
w i d e s t </w>   ×3
```

| Merge # | Most frequent pair | Count | New token |
|---|---|---|---|
| 1 | `e` + `s` | 9 (newest 6 + widest 3) | `es` |
| 2 | `es` + `t` | 9 | `est` |
| 3 | `est` + `</w>` | 9 | `est</w>` |
| 4 | `l` + `o` | 7 | `lo` |
| 5 | `lo` + `w` | 7 | `low` |
| 6 | `n` + `e` | 6 | `ne` |

When pairs tie (merge 1: `e`+`s`, `s`+`t` and `t`+`</w>` all appear 9 times; merge 4: `l`+`o` and `o`+`w`, 7 times; merge 6: `n`+`e`, `e`+`w` and `w`+`est</w>`, 6 times), the code picks the pair it met first in the corpus. After a few merges, frequent chunks such as `low` and the suffix `est</w>` become single tokens. Do ~37,000 merges on millions of sentences and you get a vocabulary where common words are one token and rare words split into meaningful pieces. A new word like "lowest" can still be represented: `low` + `est</w>`. That answers the `lowest` half of the 🧠 question; score that half of your prediction now. The `zoo` half is not in this table, and an argument ("`z` was never seen, so…") is not a measurement; the 🔬 experiment runs both words through real code at three merge budgets. Chapter 14 implements this algorithm and reproduces these six merges with code.

### Special tokens
| Token | Purpose |
|---|---|
| `<pad>` | filler so sentences in a batch have equal length (must be ignored by attention and loss) |
| `<bos>` / `<s>` | "beginning of sequence", the first input to the decoder |
| `<eos>` / `</s>` | "end of sequence", which the model outputs to say "I'm done" |
| `<unk>` | unknown (rare with subwords) |

---

## 5.3 Embeddings and the context problem

Each token ID is turned into a vector by an **embedding table** (Chapter 3.10a). Older methods like **word2vec** (2013) learned one fixed vector per word.

**Problem: one vector per word ignores context.** "Bank" gets the same vector in "river bank" and "bank account." "It" gets the same vector whether it means the animal or the street.

What we want is a **contextual representation**: a vector for *this* occurrence of the word, informed by the words around it. **That is precisely what each Transformer layer computes.** The input is the context-free embedding; after each attention layer, every token's vector has absorbed information from the relevant other tokens.

---

## 5.4 Generating sequences: the autoregressive idea

A language model assigns probabilities to possible next tokens after a prefix, the tokens already present. A **conditional probability** is a probability calculated with some information fixed. We write $P(y\mid x)$ and say “the probability of y given x.” The vertical bar means “given”; it does not mean division. Here $x$ names the known information and $y$ names an outcome. For translation, the known information includes the source sentence. For a language model generating text without a source sentence, it includes the prefix. Probabilities are dimensionless numbers between zero and one, and the probabilities of all next-token alternatives must sum to one.

Suppose our next-token distributions assign these probabilities to the particular sequence `the cat <eos>`. The values are chosen for a teaching example, not measured from a trained language model. Each row selects one token from a complete distribution; the other tokens share the remaining probability in that row.

| Position | Prefix already known | Selected next token | Its conditional probability |
|---|---|---|---|
| First | empty | `the` | 0.5 |
| Second | `the` | `cat` | 0.4 |
| Third | `the cat` | `<eos>` | 0.8 |

To obtain the probability of this complete sequence, first take the fraction of probability assigned to sequences beginning with `the`. Within that fraction, take the fraction that continue with `cat`. Within that smaller fraction, take the fraction that end next. This gives $0.5\times0.4\times0.8=0.16$. We multiply conditional probabilities because each step restricts the outcomes surviving the previous step. We are **not assuming the tokens are independent**: the probability of `cat` was evaluated specifically after `the`, and the end probability specifically after `the cat`. Multiplying unconditional token frequencies would answer a different question.

The general notation packages the same calculation:

$$P(y_1, y_2, \dots, y_m) = P(y_1)\,P(y_2\mid y_1)\,P(y_3\mid y_1,y_2)\cdots = \prod_{t=1}^{m} P(y_t \mid y_{<t}).$$

We say “the probability of y one through y m equals the product, for t from one to m, of the probability of y t given y before t.” Here $y_t$ is the token at position $t$, $m$ is the number of tokens being scored, and $y_{<t}$ is the **ordered prefix** $(y_1,\ldots,y_{t-1})$. We say “y before t”; this subscript names all earlier tokens, not a numerical comparison of token IDs. The capital product sign $\prod$ instructs us to multiply one factor for each integer position. For the first factor the prefix is empty, so the conditional reduces to $P(y_1)$. A fixed `<bos>` input represents that empty prefix to the model; we do not multiply by a probability for `<bos>` when it is supplied as a fixed start marker.

This is the chain rule of probability, an exact identity for the underlying distribution. A trained model uses its own estimated conditionals in that identity; exact factorization does not imply accurate estimates. [Chapter 16.2](16_probability_and_information_theory.md) develops the probability argument further. If a prefix has zero probability, a conditional on that prefix need not be defined by the underlying distribution. A model can still return a normalized next-token distribution for it, but the complete sequence remains impossible once a selected factor is zero. The product for an empty list of tokens is one: imposing no token restriction leaves all probability mass. This is the probability of the empty *prefix*, not of a completed empty response; the latter still requires predicting `<eos>`.

For translation we write $P(y_t\mid y_{<t},x)$ and say “the probability of y t given y before t and x.” In this use $x$ is the whole source sentence, fixed throughout decoding. The input vector $x_t$ in §5.5 will instead represent one token at one time step; the subscript distinguishes these roles.

**Scoring, training and generation use different prefixes.** When scoring the known sequence `the cat <eos>`, we supply the known preceding tokens to evaluate its factors. During training, **teacher forcing** means supplying those recorded correct preceding tokens even when the model would have chosen something else. The input/target alignment is:

| Prediction step | Teacher-forced input token | Target to score |
|---|---|---|
| First | `<bos>` | `the` |
| Second | `the` | `cat` |
| Third | `cat` | `<eos>` |

The recurrent state also contains information from earlier inputs, so the third row conditions on `the cat`, not just `cat`. The target token must not be fed in before its own prediction: that would reveal the answer. Chapter 7 develops this shift for a Transformer decoder. During **generation**, there is no recorded correct continuation to supply. Start with `<bos>`, compute a distribution, select a token, and use that selected token as the next input. If the first selection is `a`, the next distribution must be conditioned on `a`, not on the teacher-forced `the`. A local mistake can therefore change all later distributions. Selecting the most likely token at each step is greedy decoding; sampling draws from the distribution. Both stop after selecting `<eos>` or reaching a specified length limit. A recurrent decoder carries its state forward rather than rereading the whole prefix at every step.

[run here] This standalone Python check uses `math.prod`, Python's product over an iterable. Run the complete checked examples from the repository root with `OMP_NUM_THREADS=4 .venv/bin/python code/sequence_memory.py`; the following fences reproduce its calculations independently. In an isolated checkout, `.venv` may point to the existing CPU environment.

```python
import math

probabilities = [0.5, 0.4, 0.8]
print(f"sequence probability: {math.prod(probabilities):.6f}")
print(f"empty prefix: {math.prod([]):.1f}")
print(f"impossible token: {math.prod([0.5, 0.0, 0.8]):.1f}")
```

Observed output:

```text
sequence probability: 0.160000
empty prefix: 1.0
impossible token: 0.0
```

**Practice before opening the solution.** First explain what prefix belongs in the third factor. Then change only the probability of `<eos>` after `the cat` to 0.2 and compute the complete sequence probability. Finally suppose generation starts with `a` instead: explain whether our table contains enough information to score `a cat <eos>`.

<details>
<summary>Solution after your attempt</summary>

[Open the explained solution](solutions/05_sequence_memory.md#conditional-sequence). It is kept on a separate page so the terminal reader does not reveal it with the exercise.

</details>

---

## 5.5 Recurrent Neural Networks (RNNs)

Autoregression describes **what must be predicted**. A recurrent neural network describes **how to carry information from earlier inputs into that prediction**. An RNN reads one input at a time and updates a vector called its **hidden state**. “Hidden” means an internal model representation, rather than an observed target; it does not mean that we cannot inspect it. For next-token prediction, the current state summarizes the input prefix and a separate output layer converts that state to vocabulary scores, then softmax converts the scores to probabilities (Chapters 3 and 2). The state entries themselves are signed, dimensionless learned features, not token probabilities.

We need only the vector addition and matrix multiplication from [Chapter 2](02_math_from_zero.md), the activation idea from [Chapter 3](03_neural_networks_from_zero.md), and NumPy's `@` operator from [Chapter 4](04_coding_from_zero.md). A matrix row takes a weighted sum of the entries of the vector it multiplies. Those operations let us combine the new token with the previous state. The **initial hidden state** is the state before reading any input. We choose a zero vector here and reset it for each independent sequence. Other models can learn an initial state or initialize a decoder from an encoder; zero is a choice, not a mathematical requirement.

**Two steps with fixed weights.** Use two input coordinates and two hidden coordinates, with initial state $h_0=(0,0)$. We say “h zero.” For this small illustration, the first input is $x_1=(1,0)$ and the second is $x_2=(0,1)$. We say “x one” and “x two.” Treat these as already looked-up toy embeddings; they are vectors, not the integer token IDs. The subscript counts time steps through the input, not layers in a deep network. For a teacher-forced decoder the first such vector would represent `<bos>`. These toy vectors are chosen to isolate the arithmetic, not learned from text.

Set the input weight matrix to $W_x=\begin{bmatrix}0.5&-0.5\\1&0\end{bmatrix}$, the recurrent weight matrix to $W_h=\begin{bmatrix}0.5&0\\0&0.5\end{bmatrix}$ and the bias to $b=(0,0)$. We say “W sub x,” “W sub h” and “b.” The input matrix maps input features into hidden coordinates. The recurrent matrix mixes the previous hidden coordinates into the same space. The bias adds a learned offset independent of the input. We keep all three fixed across both steps; training would change their values between parameter updates, not assign different weights to each position.

At the first step, the previous state contributes nothing because it is zero. The first row of the input matrix gives $0.5\times1-0.5\times0=0.5$; the second gives $1\times1+0\times0=1$. The combined vector before activation is therefore $(0.5,1)$. Apply **hyperbolic tangent**, written $\tanh$ and read “tanh,” separately to each coordinate. It is a smooth, increasing function that maps any finite real input into a number strictly between minus one and one. It preserves the sign, sends zero to zero, and compresses large magnitudes toward its bounds. It does not normalize a vector into probabilities. The first hidden state is $h_1\approx(0.462117,0.761594)$.

At the second step, the new input contributes $W_x x_2=(-0.5,0)$. The previous state contributes $W_h h_1\approx(0.231059,0.380797)$ because each coordinate is multiplied by 0.5. Adding these vectors and the zero bias gives $(-0.268941,0.380797)$; applying tanh gives $h_2\approx(-0.262640,0.363399)$. The second coordinate of the new input contribution was zero, yet the second hidden coordinate is positive. That is a visible effect of the earlier input carried through the state. The code keeps full precision between steps; the prose rounds only for display.

The recurrence that describes both steps is:

$$h_t = \tanh(W_h\,h_{t-1} + W_x\,x_t + b).$$

We say “h at time t equals tanh of W sub h times h at time t minus one, plus W sub x times x at time t, plus b.” A **recurrence** defines the next state from a previous state. The notation $t-1$ means the preceding time step. In this expression juxtaposition means matrix multiplication and tanh acts coordinate by coordinate.

| Quantity | Shape for one sequence | Role |
|---|---|---|
| $x_t$ | $D$ entries | Current token's input features |
| $h_{t-1}$, $h_t$, $b$ | $H$ entries each | Previous state, next state, bias |
| $W_x$ | $H\times D$ | Map input into hidden coordinates |
| $W_h$ | $H\times H$ | Map previous state into hidden coordinates |

We say “D,” “H,” “H by D” and “H by H.” $D$ counts input features and $H$ counts hidden features; both are positive integers. Our example makes both equal to two, but they need not match. In the mathematics we regard vectors as columns; NumPy represents each here as a one-dimensional array of shape `(D,)` or `(H,)`. Thus `(H, D) @ (D,)` produces `(H,)`, and `(H, H) @ (H,)` produces `(H,)`. Addition is valid because both products and the bias have the same shape. No batch or layer index is hidden in this example. A stacked RNN would have a separate state and separate parameters for each layer; that is a different index from time.

[run here] This fence performs exactly the two steps above. `z` names the combined vector **before** tanh, often called the preactivation; `h` holds the updated state.

```python
import numpy as np

W_x = np.array([[0.5, -0.5], [1.0, 0.0]])  # (H=2, D=2)
W_h = np.array([[0.5, 0.0], [0.0, 0.5]])  # (H=2, H=2)
b = np.zeros(2)  # (H=2,)
h = np.zeros(2)  # (H=2,), initial state
for t, x in enumerate((np.array([1.0, 0.0]), np.array([0.0, 1.0])), 1):  # each x: (D=2,)
    z = W_h @ h + W_x @ x + b  # (H=2,)
    h = np.tanh(z)  # (H=2,)
    print(f"step {t}: z={z.round(6).tolist()}, h={h.round(6).tolist()}")
```

Observed output:

```text
step 1: z=[0.5, 1.0], h=[0.462117, 0.761594]
step 2: z=[-0.268941, 0.380797], h=[-0.26264, 0.363399]
```

> **Mental model:** An RNN reuses one update rule at successive times. Its state is a fixed-size record of the prefix. Each new input can preserve, mix or overwrite information in that record; keeping a state does not guarantee that every earlier detail survives.

```
  x1        x2        x3        x4
  │         │         │         │
  ▼         ▼         ▼         ▼
[RNN] ──► [RNN] ──► [RNN] ──► [RNN] ──► h4  (summary of the whole sentence)
   h1        h2        h3
```

### Problem 1: it's sequential, so it can't be parallelized

For this ordinary recurrence, computing a later state requires the preceding state. We cannot compute the second step independently of the first just because the second input is already known. A sequence of $n$ inputs requires $n$ dependent updates; we say “n” for the input length. This limits parallelism **across time within one sequence**. Matrix operations within an update and independent sequences in a batch can still run in parallel. The Transformer paper's §1 identifies this dependency as a training limitation; §4 contrasts it with self-attention. It does not imply that every GPU core is idle throughout RNN training.

### Problem 2: long-range dependencies are hard (vanishing gradients)

The forward calculation shows one way information can weaken: a coordinate is repeatedly scaled and compressed. Tanh also **saturates**, meaning that changing an already large input produces only a small output change. For example, tanh at 3 is already close to its upper bound. These effects matter during learning because a **gradient** measures how a small change to a parameter or state would change the loss, the model's error measure. Training uses those sensitivities to adjust parameters. [Chapter 3](03_neural_networks_from_zero.md) introduces that process; [Chapter 15](15_backprop_by_hand.md) develops the chain rule. You do not need the derivative formula to see that a nearly unchanged output provides a weak signal about changing its input.

When an error at a late position is traced back through many recurrent updates, the sensitivities of successive updates combine. Repeated contraction can make the signal very small (**vanishing gradients**); repeated expansion can make it very large (**exploding gradients**). Powers of fixed factors illustrate the scale of repeated multiplication, not the exact gradient of our vector RNN: real gradients depend on matrices, inputs and activations at each step. The following check also measures saturation directly, without assuming derivatives.

```python
import math

for z in (0.0, 1.0, 3.0):
    print(f"tanh({z:g})={math.tanh(z):.6f}")
print(f"tanh(3.01)-tanh(3)={math.tanh(3.01)-math.tanh(3):.6f}")
print(f"repeated factors: {0.9**100:.8f}, {1.1**100:.3f}")
```

[run here] Observed output:

```text
tanh(0)=0.000000
tanh(1)=0.761594
tanh(3)=0.995055
tanh(3.01)-tanh(3)=0.000098
repeated factors: 0.00002656, 13780.612
```

These are difficulties in learning long-range dependencies, **not a proof that RNNs can only learn short-range patterns**. Architecture, initialization, data and training method all matter. [Pascanu, Mikolov and Bengio](https://arxiv.org/abs/1211.5063) analyze the vanishing and exploding gradient problems and ways to address them. There is also an elementary failure case for the tempting claim that every recurrence remembers: if $W_h$ is the zero matrix, the update becomes $h_t=\tanh(W_xx_t+b)$ and has no dependence on the previous state at all. Carrying `h` in a loop cannot restore a dependency that the weights discard.

The paper's §4 measures the **maximum path length**, the largest number of computational links a signal must traverse between two positions. For recurrence this grows with sequence length, written $O(n)$ and read “order n.” This describes the dependency structure; it is not a measured threshold beyond which memory becomes impossible.

**Practice before opening the solution.** Keep the worked weights and $h_0$ fixed. First recompute the second step when $x_2=(1,0)$ instead. Then set $W_h$ to zero and explain which earlier-input information can affect the second state. Finally, with the original weights but no inputs at all, what state remains?

<details>
<summary>Solution after your attempt</summary>

[Open the explained solution](solutions/05_sequence_memory.md#recurrent-steps). It is kept on a separate page so the terminal reader does not reveal it with the exercise.

</details>

---

## 5.6 LSTMs and GRUs: RNNs with gates

A plain RNN recomputes its whole hidden vector through a nonlinear function at every step. Suppose an early token signals a fact that will matter much later. We would like the model to retain that fact while processing intervening tokens, and to replace it when new evidence arrives. A **Long Short-Term Memory network (LSTM)** supplies a separate **cell state**, a vector that can carry memory forward through an additive update. It also keeps a hidden state, the vector exposed to later computations and next-token prediction. Cell and hidden states have different roles even though they usually have the same number of coordinates.

A **gate** is a learned multiplier controlling how much of a quantity passes through. In the usual LSTM, each gate coordinate comes from the **sigmoid** function, written $\sigma$ and read “sigma.” For a real input $a$, $\sigma(a)=1/(1+e^{-a})$; we say “sigma of a equals one divided by one plus e to minus a.” Here $e$ is the base of the exponential function from Chapter 2, and $a$ is the gate's preactivation, a weighted sum plus bias. Sigmoid sends zero to one half, negative inputs toward zero and positive inputs toward one. For finite inputs its values are strictly between zero and one. Unlike softmax, sigmoid does not make all coordinates sum to one: several memory coordinates can each have an open gate. The values are retention or exposure fractions, not probabilities of mutually exclusive tokens. Tanh instead supplies a signed candidate that can add **or subtract** memory.

**One memory coordinate before the full equations.** Let the previous cell value be 0.8. Suppose the forget gate is 0.75, the input gate is 0.5, the output gate is 0.8 and the candidate new memory is 0.4. The forget gate retains $0.75\times0.8=0.6$ of the old cell. The input gate admits $0.5\times0.4=0.2$ of the candidate. Adding them gives a new cell value of 0.8. The equal old and new values do not mean nothing happened: some old memory was removed and a new contribution replaced it. The exposed hidden value is $0.8\times\tanh(0.8)\approx0.531229$. Thus cell and hidden values are not interchangeable.

We can produce those gate values from actual finite weights. Use previous hidden state 0.2 and input 1.0. Join them in that order to form the vector `(0.2, 1.0)`. Give the forget gate a zero hidden weight and an input weight $\ln 3$, the natural logarithm of three; we say “log three” for $\ln 3$. Give the input gate both weights zero; give the output gate a zero hidden weight and input weight $\ln 4$. All biases are zero. These choices produce sigmoid values 0.75, 0.5 and 0.8. For the candidate, use a zero hidden weight and input weight $\operatorname{atanh}(0.4)$, read “inverse tanh of zero point four”: this is the real number that tanh maps to 0.4. The previous hidden value happens to have no effect in this example because we deliberately set its weights to zero. In a learned cell, those weights normally allow the gates and candidate to depend on the prefix as well as the current input.

[run here] The first three rows of `W` compute forget, input and output gate preactivations; the last computes the candidate preactivation. This explicit row order is for our example. PyTorch packs its LSTM rows in input/forget/candidate/output order, so translating weights requires reordering rather than copying this array blindly ([official equations and parameter layout](https://docs.pytorch.org/docs/2.14/generated/torch.nn.LSTM.html)).

```python
import math
import numpy as np

h_previous = np.array([0.2])  # (H=1,)
x = np.array([1.0])  # (D=1,)
joined = np.concatenate((h_previous, x))  # (H+D=2,)
W = np.array([[0.0, math.log(3)], [0.0, 0.0], [0.0, math.log(4)], [0.0, math.atanh(0.4)]])  # (4H=4, H+D=2)
a = W @ joined  # (4H=4,); biases are zero
f, i, o = 1 / (1 + np.exp(-a[:3]))  # three scalar gates, order f/i/o
g = np.tanh(a[3:])  # (H=1,), signed candidate
c = f * np.array([0.8]) + i * g  # (H=1,), cell
h = o * np.tanh(c)  # (H=1,), hidden
print(f"gates: f={f:.6f}, i={i:.6f}, o={o:.6f}, g={g[0]:.6f}")
print(f"cell={c[0]:.6f}, hidden={h[0]:.6f}")
print(f"closed output: hidden={0.0 * math.tanh(c[0]):.6f}, cell={c[0]:.6f}")
for f in (0.5, 0.99, 1.0):
    print(f"no-write retention f={f:g}: {0.8 * f**20:.9f}")
```

Observed output:

```text
gates: f=0.750000, i=0.500000, o=0.800000, g=0.400000
cell=0.800000, hidden=0.531229
closed output: hidden=0.000000, cell=0.800000
no-write retention f=0.5: 0.000000763
no-write retention f=0.99: 0.654325550
no-write retention f=1: 0.800000000
```

The last lines explore ideal controlled conditions, rather than another run of the displayed gate-weight matrix. Closing the output gate hides the memory **without erasing the cell**. With no new writes, retaining half the cell at each step almost erases it over twenty steps; retaining 0.99 per step preserves much more, but still loses some. Exactly retaining one and writing zero would copy the cell unchanged. Gate values zero and one are useful limiting cases for reasoning; finite sigmoid preactivations do not attain those endpoints in exact arithmetic. We explicitly supply them in this boundary experiment rather than claiming our finite gate weights produce them.

The standard vector equations express the same operations across all memory coordinates. Define $c_{t-1}$ as the previous cell state, $c_t$ as the new cell state, and $g_t$ as the candidate. We say “c at time t minus one,” “c at time t” and “g at time t.” The gate vectors $f_t$, $i_t$ and $o_t$ are read “f at time t,” “i at time t” and “o at time t,” for forget, input and output. Concatenation $[h_{t-1},x_t]$ means appending the input vector after the previous hidden vector; we say “the concatenation of h at time t minus one and x at time t.” It is neither addition nor a list of time steps.

$$\begin{aligned}
f_t &= \sigma(W_f[h_{t-1},x_t]+b_f) && \text{forget gate}\\
i_t &= \sigma(W_i[h_{t-1},x_t]+b_i) && \text{input gate}\\
o_t &= \sigma(W_o[h_{t-1},x_t]+b_o) && \text{output gate}\\
g_t &= \tanh(W_c[h_{t-1},x_t]+b_c) && \text{candidate memory}\\
c_t &= f_t\odot c_{t-1} + i_t\odot g_t && \text{update memory}\\
h_t &= o_t\odot\tanh(c_t) && \text{expose memory}
\end{aligned}$$

We say the first line “f at time t equals sigma of W sub f times the concatenated vector, plus b sub f.” The input and output gate lines use the same reading with their respective subscripts. We say the candidate line “g at time t equals tanh of W sub c times the concatenated vector, plus b sub c.” Each $W$ is a separate learned weight matrix and each $b$ a separate learned bias vector; the subscripts identify their roles, not times. We say the cell line “c at time t equals f at time t elementwise multiplied by c at time t minus one, plus i at time t elementwise multiplied by g at time t.” The symbol $\odot$ means multiply corresponding coordinates, represented by `*` on NumPy arrays of the same shape. We say the final line “h at time t equals o at time t elementwise multiplied by tanh of c at time t.” Matrix multiplication still uses `@` in Python.

For input width $D$ and memory width $H$, the concatenation has $H+D$ entries. Each of $W_f,W_i,W_o,W_c$ has shape $H\times(H+D)$, read “H by H plus D,” and each bias has $H$ entries. Gates, candidate, cell and hidden state all have $H$ entries, so the elementwise multiplications and addition are valid. A cell coordinate is a dimensionless memory value, while its gate is a dimensionless multiplier. The cell is not restricted to the interval between minus one and one: additions can accumulate over time. Its exposed hidden state is bounded by tanh and the output gate. We need **both** an initial cell state $c_0$ and an initial hidden state $h_0$, often zero vectors. The worked update starts from supplied previous states instead, to make retention visible. At each step we carry both new states forward. Again $t$ indexes time; stacked LSTM layers have separate states and parameters per layer.

> **Mental model:** The cell is the stored record; the hidden state is the part exposed now. Forget and input gates control changes to the record, while the output gate controls its exposure. Those controls are computed from the previous hidden state and current input and trained through the loss; there is no rule that assigns a particular coordinate a human-readable fact.

The additive cell update creates a direct route for retaining old memory without applying tanh to the entire cell at every step. Holding the gates fixed, the old cell's contribution is multiplied by the forget gate. Gates near one can therefore help information and training signals survive. This helps explain the design, but it does not describe the complete gradient: learned gates also depend on earlier hidden states. The retention experiment gives a concrete counterexample to “LSTMs remember indefinitely”: even an LSTM cell loses information under repeated half-open forget gates with no writes. Learned gates can also overwrite useful memory, and recurrence still imposes the time dependency from §5.5.

The original LSTM was introduced in 1997; the forget gate used in this standard formulation was added in later work ([Hochreiter and Schmidhuber](https://www.bioinf.jku.at/publications/older/2604.pdf); [Gers, Schmidhuber and Cummins, 2000](https://doi.org/10.1162/089976600300015015)). A **Gated Recurrent Unit (GRU)** is a related design with update and reset gates and one carried hidden state rather than this separate cell/hidden pair ([Cho et al., 2014](https://arxiv.org/abs/1406.1078)). It also combines retained information with a candidate, but its equations differ. Gates improve the model's control of memory; they do not remove the sequential dependency. The next section examines a separate problem: compressing a whole source sentence into one fixed-size vector for translation.

**Practice before opening the solution.** Starting from the worked cell, first replace only the candidate by −0.4 and calculate the retained term, written term, new cell and exposed hidden state. Then keep that new cell but set the output gate to zero: explain what a later step can still retain. Finally suppose the initial cell and hidden states are both zero, all weights and biases are zero, and the input is a zero vector. Calculate every gate, the candidate and both new states.

<details>
<summary>Solution after your attempt</summary>

[Open the explained solution](solutions/05_sequence_memory.md#gated-memory). It is kept on a separate page so the terminal reader does not reveal it with the exercise.

</details>

---

## 5.7 Sequence-to-sequence (seq2seq) and its bottleneck

For translation, Sutskever et al. (2014) used two RNNs:
- an **encoder** RNN reads the source sentence and its final hidden state becomes a single **context vector** $c$;
- a **decoder** RNN starts from $c$ and generates the translation token by token.

```
 "The cat sat"  ──►  ENCODER RNN  ──►  [ c ]  ──►  DECODER RNN  ──►  "Die Katze saß"
                                   one fixed-size vector
```

**The bottleneck:** the whole meaning of the source sentence, however long, must be crammed into **one fixed-size vector**. Cho et al. measured translation quality dropping sharply on long sentences for encoder–decoder models of this kind ([arXiv 1409.1259](https://arxiv.org/abs/1409.1259)); Sutskever et al. reported no such drop for their own deep LSTM.

The encoder–decoder *structure* survives in the Transformer (paper §3: "Most competitive neural sequence transduction models have an encoder-decoder structure"). The bottleneck does not.

---

## 5.8 The first attention: let the decoder look back (2014–2015)

**Bahdanau, Cho & Bengio (2014)** removed the bottleneck: keep **all** the encoder's hidden states $h_1,\dots,h_n$ (one per source word), and at each decoding step let the decoder **choose which ones to look at**.

At decoder step $t$, with decoder state $s_{t-1}$:
1. **Score** each source position: $e_{tj} = \text{score}(s_{t-1}, h_j)$, meaning "how relevant is source word $j$ for what I'm generating now?"
2. **Normalize** with softmax: $\alpha_{tj} = \text{softmax}_j(e_{tj})$, weights that sum to 1.
3. **Context** = weighted average: $c_t = \sum_j \alpha_{tj} h_j$.
4. Use $c_t$ to help predict the next word.

When generating "Katze," the weights concentrate on "cat." The model learns **alignment** between languages without ever being told it. That's the birth of attention.

Two scoring functions, both mentioned in the paper §3.2.1:
- **Additive** (Bahdanau): $\text{score}(s,h) = \mathbf{v}^\top\tanh(W_1 s + W_2 h)$, a tiny one-hidden-layer network.
- **Multiplicative / dot-product** (Luong, 2015): $\text{score}(s,h) = s^\top h$ or $s^\top W h$. "much faster and more space-efficient in practice, since it can be implemented using highly optimized matrix multiplication code" (paper §3.2.1). The Transformer uses this, plus the $\frac{1}{\sqrt{d_k}}$ scaling.

Notice the shape: a **query** (the decoder state: "what am I looking for?") is compared against **keys** (encoder states: "what does each position contain?") and returns a weighted average of **values** (here the same encoder states). The Transformer generalizes exactly this.

But in 2015 attention was an **add-on to an RNN**. The RNN still did the sequential work.

---

## 5.9 Convolutional sequence models

Another 2016–2017 line (ByteNet, ConvS2S; both in the paper's Table 2) used **convolutions**: each layer looks at a small window of $k$ neighbouring tokens. This is fully parallel, but a single layer only sees $k$ neighbours, so connecting two distant words needs a stack of $O(n/k)$ layers, or $O(\log_k n)$ with dilated convolutions. The path between distant words is still long.

---

## 5.10 The leap: attention is all you need

The 2017 insight, put simply:

> Attention already lets the decoder look at any source word in **one step**. So let **every word look at every other word in the same sentence** (*self-attention*), and **delete the RNN entirely**.

Self-attention gives:
- **$O(1)$ sequential operations**: all positions are computed at once, as one big matrix multiplication. Fully parallel.
- **$O(1)$ maximum path length**: any two words are directly connected in every layer.
- **Cost $O(n^2\cdot d)$ per layer**: quadratic in sentence length, but for typical sentences ($n$ ≈ tens of tokens, $d=512$) that's *cheaper* than an RNN's $O(n\cdot d^2)$.

That's the paper's Table 1:

| Layer type | Compute per layer | Sequential ops | Max path length |
|---|---|---|---|
| **Self-attention** | $O(n^2\cdot d)$ | $O(1)$ | $O(1)$ |
| Recurrent | $O(n\cdot d^2)$ | $O(n)$ | $O(n)$ |
| Convolutional | $O(k\cdot n\cdot d^2)$ | $O(1)$ | $O(\log_k n)$ |
| Self-attention (restricted to $r$ neighbours) | $O(r\cdot n\cdot d)$ | $O(1)$ | $O(n/r)$ |

One problem appears: **self-attention has no idea of word order.** It treats the sentence like a bag of words (Chapter 8 proves this). The fix is **positional encodings**, added to the embeddings (Chapter 7).

Read this table as a researcher would: it is the paper's answer to its own §4 question, *why use self-attention instead of recurrence?* The evidence it offers is an operation count and a path length, an argument about cost, not a measurement of translation quality. What it rules out is "attention must be slower to train" (it needs no step-by-step loop); what it does not show is that attention translates better. That evidence is the paper's BLEU table, which Chapter 7 reads and Chapter 23 reproduces.

---

### 🔬 Do: an experiment, end to end

**Research move: a sweep with a contrasting case.** Change one setting in steps (the merge budget) and run two inputs through every step: one that the hypothesis says should improve (`lowest`) and one that it says can never improve (`zoo`). A hypothesis that only predicts improvement cannot fail; this one makes a prediction about each word.

Hypothesis: merges make a new word built from known letters shorter (fewer tokens), but they cannot supply a letter that was never in the training words. This BPE experiment reuses the tokenizer code from Chapter 14 that §5.2 mentions (`code/08_bpe_from_scratch.py`, with the same toy word counts, `TOY_CORPUS`, and its `BPETokenizer`). The one thing we change (the *variable*) is the number of merges learned: 0, 3 or 6. Everything else stays the same: the word counts, the letters, the `</w>` end-of-word marker, and the rule for breaking ties. Nothing is random, so there is no seed. Zero merges (single letters only) is the *baseline* we compare against. `lowest` tests gluing known letters into a new word; `zoo` is the contrasting case, with the letter `z` that the training words lack. For each word the script counts the tokens (counting `</w>` when it is still a separate token), counts the `<unk>` (unknown) tokens, and turns the tokens back into text to see whether the word survives the round trip.

Before running, keep the 🧠 prediction unchanged and write your decision criterion. From the repository root, run on the CPU:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch05_bpe_transfer.py --out work/chapters/ch05
```

Reference output **[run here]** (x86 CPU, four threads; full reference mode):

```text
[run here] CPU; chapter 05; mode=reference
merges | word | tokens_including_end_marker | unknown_tokens | decoded
0 | lowest | 7 | 0 | lowest
0 | zoo | 4 | 1 | <unk>oo
3 | lowest | 4 | 0 | lowest
3 | zoo | 4 | 1 | <unk>oo
6 | lowest | 2 | 0 | lowest
6 | zoo | 4 | 1 | <unk>oo
```

Copy this results-table template into your log; add one row per printed arm or seed, including failures:

| arm / seed | metric and units | prediction | measured | interpretation / limitation |
|---|---|---|---|---|
| baseline | | | | |
| intervention / control | | | | |

Each row is one merge budget and one word. Explain why fewer tokens need not mean fewer unknowns. Which letter is missing from the failing word? The metrics are token count (including `</w>` while it is separate), `<unk>` count and whether the decoded text equals the word. Nothing is random, so there is no seed spread; the variation you can read is across the three merge budgets and the two words. What would change your mind: `zoo` coming back exactly as `zoo` without `z` being added to the training words, or `lowest` getting no shorter as merges are added.

**What this does not show.** Being able to spell a word with tokens is not the same as a model understanding it or translating it well; no model is trained here. Two words and four training words are a toy: the experiment shows the mechanism, not how often real text hits a missing character. (Chapter 14 shows a different fix: start from the 256 possible bytes instead of the letters seen in training, so nothing is ever unknown. That is a different design, not just more merges.)

### 🛠 Build: the artefact

Keep a merge-budget table with both successful and failed round trips, plus the learned segmentation of `lowest` under `work/chapters/ch05/`. The driver saves `results.json`, `results.md`, `raw.txt` and `metadata.json` (command, environment and source hashes). Add your `log.md`, `abstract.md` and recorded explanation. The author's reference run is in `runs/research/reference/ch05/`; compare with it, do not copy it. Index the item in `work/chapters/README.md` for Chapter 50.

**Done when** this prints `ok`: your own run passes the chapter's checks (all six rows are there, six merges encode `lowest` as two tokens with no unknown, and the `zoo` unknown is still there), you have written `abstract.md`, and your `log.md` holds your scored prediction (the last `grep` rejects the unedited template line). The command cannot read the learned pieces of `lowest` that you wrote down; check that yourself.

```bash
.venv/bin/python -c "import json; r={(x[0], x[1]): x for x in json.load(open('work/chapters/ch05/results.json'))['rows']}; assert len(r) == 6 and r[(6, 'lowest')][2:4] == [2, 0] and r[(6, 'zoo')][3] == 1" \
  && test -s work/chapters/ch05/abstract.md \
  && grep -E "^Prediction score: *(hit|near|miss)" work/chapters/ch05/log.md | grep -vq "hit / near" && echo ok
```

### 🗣 Speak: explain it out loud

**1. The 2-minute "what merges can and cannot fix" script.** Fill it in, record it (a phone memo is fine), listen once, and cross out any sentence your own numbers do not support.

- *Claim (20 s):* "Merges make a new word built from known letters ____, but they cannot ____ a letter that was never in the training words."
- *Why (40 s):* "BPE starts from the letters it saw and glues frequent neighbours into bigger pieces. `lowest` is made of known letters, so ____. `zoo` contains `z`, which ____, so ____."
- *Evidence (40 s):* "With 0, 3 and 6 merges, `lowest` took ____, ____ and ____ tokens and came back as ____ every time; `zoo` took ____ tokens with ____ unknown, and came back as ____."
- *Caveat (20 s):* "This is a toy tokenizer built from letters, and no model was trained, so it does not show ____." Close with one sentence on what you would test next.

**2. Whiteboard, from memory:** draw the starting alphabet feeding a list of merges, then push one word made of known letters (`lowest`) and one with a missing letter (`zoo`) through both. Repeat tomorrow and a week later; keep the prompt and your corrected answer, which `code/research/anki_export.py` turns into flashcards (Chapter 38).

**3. Abstract (150 words, paper voice).** Write your own about your 🔬 result first, using your numbers. Then compare with this reference version:

> We test whether learned merges handle new words and missing letters in the same way. Using the chapter's toy word counts and the BPE code from Chapter 14, we encode lowest and zoo after zero, three and six merges. Lowest took seven, four and two tokens, counting the end-of-word marker while it was still separate, and came back exactly every time. Zoo took four tokens and held one unknown token at every number of merges, coming back as <unk>oo. Gluing frequent neighbouring pieces shortened a new word made of known letters but did not supply the missing letter. These results concern a toy tokenizer built from letters, not byte-level BPE or translation quality. Nothing was random, and the word counts and tie-breaking order were fixed. Adding the missing letter to the starting alphabet would test this explanation, and encoding more unseen words would test whether the shortening holds more widely.

**4. The senior researcher's follow-up question.** After your 2 minutes, expect: *"Fine for a toy with four training words. In real text, how often would a model actually meet a character it has never seen, and how would you measure that?"* Answer aloud before reading on. *(A good answer admits the toy says nothing about frequency, then designs the measurement: build the alphabet from one text, count the characters of a different, held-out text that fall outside it (names, accents, emoji, other scripts), and report that count. It ends with the design fix the count would justify: start from the 256 bytes, as Chapter 14 does, so the count is zero by construction.)*

**5. More research-discussion questions** (answer aloud, then read the model answer).

- *"Why not treat the end-of-word marker as a detail?"* *(It takes up a token until a merge absorbs it, so it changes the sequence length; say whether you counted it.)*
- *"Does encoding lowest in two tokens show that a model understands the word's parts?"* *(No model was trained. It shows how the word is cut up and that it comes back intact, not what it means.)*

### 📓 Act: the researcher's log

Create `work/chapters/ch05/log.md` with this entry (the fields of [`research_log_template.md`](../code/research/research_log_template.md), the same in every chapter):

```text
# Research log entry: Chapter 5, sequences before Transformers
Date (include timezone):
Question:    After six merges, do both `lowest` and `zoo` come out with no unknown pieces, only one of them, or neither?
Prediction:  (🧠, written before reading on) both / only one (which?) / neither: __
Setup:       code/research/experiments/ch05_bpe_transfer.py --out work/chapters/ch05; CPU, OMP_NUM_THREADS=4; nothing random, so no seed
Result:      tokens for lowest at 0/3/6 merges __, __, __; zoo __ tokens, __ unknown, decoded as __ (reference run: 7, 4, 2; zoo 4 tokens, 1 unknown, <unk>oo); results.md, raw.txt
Interpretation (what you saw, kept separate from why you think it happened):
Surprise:    the number I got most wrong, and why I think I got it wrong
Prediction score: hit / near / miss
Decision:    continue / revise / stop, and why
Next:        one experiment that would tell two explanations apart, and how many minutes it would take
Critique received:
My response (agree / disagree, with evidence / next step):
```

**Score the prediction** before you plan the next experiment, and do not change what counts as success after seeing the output: "hit" if you said *only `lowest`*, "near" if you were right about one of the two words, "miss" if you were wrong about both. Over months, the pattern of your misses is the log's most useful content. Add the whiteboard task to your flashcards and look back at this prediction in your monthly review ([`MENTOR.md`](../MENTOR.md)).

**Open questions this chapter leaves** (pick one for "Next"):

- What changes when the starting alphabet is the 256 possible bytes? ([Chapter 14](14_tokenization_from_scratch.md))
- How should the number of pieces in the vocabulary be balanced against the model's computing cost? ([Chapter 17](17_linear_algebra_deeper.md))

**Submit for critique.** Fill [`critique_prompt.md`](../code/research/critique_prompt.md) with your log entry, abstract, results table and raw output, and paste it into Claude Code or Codex together with [`rubric.md`](../code/research/rubric.md). The rubric scores five things: how exactly your claim is stated, whether the experiment could have shown you were wrong, whether the numbers support what you say, how clearly you wrote it, and how good your next step is. One command fills the prompt:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch05/log.md ABSTRACT=work/chapters/ch05/abstract.md \
  RESULTS=work/chapters/ch05/results.md RAW=work/chapters/ch05/raw.txt > work/chapters/ch05/critique_prompt.txt
```

`critique_prompt.txt` is exactly what you paste; any slot you left unfilled stays visible as `{{SLOT}}` and is named on the terminal. Read the critique, wait at least an hour, then fill in the log's last two lines: the critique (with the model and date) under "Critique received", and three lines under "My response": **agree** / **disagree, with evidence** / **next step**.

## ✅ Check yourself

1. Why do subword vocabularies beat whole-word vocabularies? *(far fewer unknown words, because a new word can be built from known pieces, and a manageable vocab size. Not zero unknowns: a character missing from the starting alphabet, like the `z` in this chapter's 🔬 experiment, still becomes `<unk>`; byte-level BPE (Chapter 14) removes that.)*
2. Write the autoregressive factorization of $P(y_1,y_2,y_3)$. *($P(y_1)P(y_2|y_1)P(y_3|y_1,y_2)$)*
3. Name the two big problems of RNNs. *(sequential → no parallelism; long paths → vanishing gradients)*
4. What's the "bottleneck" in 2014 seq2seq? *(the whole source compressed into one vector)*
5. In Bahdanau attention, what plays the role of query, key and value? *(decoder state; encoder states; encoder states)*
6. Self-attention's maximum path length is $O(1)$. What does that mean in words? *(any word can directly read any other in one layer)*
7. What does self-attention lose that RNNs have built in? *(word order)*

**Sources.**

All URLs were opened on 2026-12-08. Statements about "the paper" were checked against `paper/attention_is_all_you_need.txt` (arXiv 1706.03762v7). The `[run here]` outputs and the 🔬 results are this repository's own records. The claim-by-claim table is in `runs/review_20261208/cite-a/sources_checked_05_sequences.md` (local/historical artifact omitted).

**Primary sources.**

- **[1]** Vaswani et al., "Attention Is All You Need", NIPS 2017, <https://arxiv.org/abs/1706.03762> (v7). §3: the encoder–decoder quote (§5.7). §3.2.1: dot-product attention is "much faster and more space-efficient in practice" (§5.8). §4 and Table 1: $O(n/k)$ and $O(\log_k n)$ layers for convolutions (§5.9, §5.10). §5.1: the 37,000-token BPE vocabulary and the 32,000 word-piece vocabulary (§5.2). Table 2: ByteNet and ConvS2S (§5.9). Accessed 2026-12-08.
- **[2]** Sennrich, Haddow and Birch, "Neural Machine Translation of Rare Words with Subword Units", 2015, <https://arxiv.org/abs/1508.07909>. Algorithm 1 and its toy vocabulary (low 5, lower 2, newest 6, widest 3) (§5.2). Accessed 2026-12-08.
- **[3]** Mikolov, Chen, Corrado and Dean, "Efficient Estimation of Word Representations in Vector Space", 2013, <https://arxiv.org/abs/1301.3781> (§5.3). Title and date confirmed; the text was not read today. Accessed 2026-12-08.
- **[4]** Pascanu, Mikolov and Bengio, "On the difficulty of training Recurrent Neural Networks", 2012, <https://arxiv.org/abs/1211.5063> (§5.5). Title and date confirmed; the text was not read today. Accessed 2026-12-08.
- **[5]** Hochreiter and Schmidhuber, "Long Short-Term Memory", *Neural Computation* 9(8), 1735–1780, 1997, <https://doi.org/10.1162/neco.1997.9.8.1735>; Gers, Schmidhuber and Cummins, "Learning to Forget: Continual Prediction with LSTM", *Neural Computation* 12(10), 2451–2471, 2000, <https://doi.org/10.1162/089976600300015015> (§5.6). Accessed 2026-12-08.
- **[6]** Cho et al., "Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation", 2014, <https://arxiv.org/abs/1406.1078>; Cho, van Merriënboer, Bahdanau and Bengio, "On the Properties of Neural Machine Translation: Encoder–Decoder Approaches", 2014, <https://arxiv.org/abs/1409.1259>. The gated unit with reset and update gates (§5.6); the drop in quality on long sentences (§5.7). Accessed 2026-12-08.
- **[7]** *PyTorch documentation: `torch.nn.LSTM`*, PyTorch Foundation, <https://docs.pytorch.org/docs/2.14/generated/torch.nn.LSTM.html>: the weight layout "(W_ii|W_if|W_ig|W_io)" (§5.6). Accessed 2026-12-08.
- **[8]** Sutskever, Vinyals and Le, "Sequence to Sequence Learning with Neural Networks", NIPS 2014, <https://arxiv.org/abs/1409.3215> (§5.7). Accessed 2026-12-08.
- **[9]** Bahdanau, Cho and Bengio, "Neural Machine Translation by Jointly Learning to Align and Translate", ICLR 2015, <https://arxiv.org/abs/1409.0473>; Luong, Pham and Manning, "Effective Approaches to Attention-based Neural Machine Translation", 2015, <https://arxiv.org/abs/1508.04025>. The additive and the dot-product scores (§5.8). Accessed 2026-12-08.
- **[10]** Kalchbrenner et al., "Neural Machine Translation in Linear Time" (ByteNet), 2016, <https://arxiv.org/abs/1610.10099>; Gehring et al., "Convolutional Sequence to Sequence Learning", 2017, <https://arxiv.org/abs/1705.03122> (§5.9). Accessed 2026-12-08.

**Secondary sources to expand with.**

- Jurafsky and Martin, *Speech and Language Processing*, 3rd edition draft, <https://web.stanford.edu/~jurafsky/slp3/>: the chapters "Words and Tokens", "Embeddings", "RNNs and LSTMs" and "Machine Translation".
- Goodfellow, Bengio and Courville, *Deep Learning*, MIT Press, 2016, <https://www.deeplearningbook.org/>: chapter 10, "Sequence Modeling: Recurrent and Recursive Nets".
- The explainers in `paper/explainers/` for Sennrich, Sutskever, Bahdanau, Luong and Gehring.

**Unverified claims.**

- The lesson's link for the 1997 LSTM paper, <https://www.bioinf.jku.at/publications/older/2604.pdf>, did not open today (expired certificate). The reference was confirmed from the DOI record.
- What Gers et al. (2000) and Pascanu et al. (2012) say was not read in the papers; only titles, authors and dates were confirmed.
- "Older translation systems kept one entry per whole word and turned every rare word into a single unknown marker" (chapter opening): no source was opened for this description.

Next: [Chapter 6: Attention, intuitively and by hand →](06_attention_intuition.md)
