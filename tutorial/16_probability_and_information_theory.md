# Chapter 16: Probability and information theory for language models

> **Level:** 201–301. Assumes Chapters 2, 3 and 10.
> **Goal:** Explain, with derivations and measured numbers, *why* "predict the next token with cross-entropy" is the right training objective, what the loss number actually means (in nats, bits and perplexity), and how temperature, top-k/top-p, greedy decoding and calibration all follow from reading the model's output as a probability distribution.
> **Prerequisites / deeper math:** prereq lessons 051–058 ([probability](../prereq/lessons/06_probability/051_sample_spaces_events_and_probability.md)) and 072–074 ([information and learning](../prereq/lessons/09_information_and_learning/072_finite_entropy_cross_entropy_and_kl_divergence.md)) derive the laws behind loss and evaluation.
> **Code:** `code/10_information_theory.py` (prints every number below, draws the three figures; ~50 s on CPU) and `code/test_information_theory.py`. · notebook: [notebooks/nb16_information_theory.ipynb](../notebooks/nb16_information_theory.ipynb)

---

## 16.1 Why a whole chapter on probability

Chapter 2.12 told you the loss is $-\ln p(\text{correct token})$, Chapter 5.4 told you a language model is a product of next-token probabilities, and Chapter 10.2 told you the paper's base model reached perplexity 4.92. Each of those is a fact. This chapter connects them into one story:

- The model's output **is** a probability distribution, and logits are a convenient way to write one down (§16.3).
- Minimizing cross-entropy on training text **is** choosing the parameters that make the training text most probable (§16.4).
- The loss cannot go below a number set by the data itself, its **entropy** (§16.5–16.6). Perplexity is just that number in different units (§16.7).
- A model with cross-entropy $H$ bits per character **is** a compressor that stores text in $H$ bits per character (§16.8).
- Temperature, top-k, top-p and greedy decoding are all operations on that distribution, and probability tells you exactly what they do (§16.9).
- "The model says 70%" is only meaningful if the model is **calibrated**, which you can measure (§16.10).

Every number in this chapter comes from running `code/10_information_theory.py`. Run it once now; it prints eight numbered blocks (16.1–16.8 in the script's own numbering) which correspond, in order, to sections 16.3–16.10 below.

```bash
OMP_NUM_THREADS=4 python code/10_information_theory.py
```

---

### 🧠 Think: the question behind this chapter

Does knowing the previous character or two make text cheaper to store, or does it only help on the text the counts were taken from? [Shannon](../paper/explainers/shannon_entropy_printed_english_web.md) asked how predictable English is once you use the preceding letters, instead of treating each letter as an independent draw. The simplest model, a *unigram* (§16.4), ignores order: it predicts each symbol from its overall frequency. A *bigram* (§16.7) predicts from the previous symbol. But most previous-symbol contexts are seen only a few times, so it must decide how much probability to keep back for continuations it never saw. That decision is *smoothing*; §16.7 uses the simplest kind, add-$\alpha$, which adds a small count $\alpha$ to every possibility.

Predict: on text the counts were *not* taken from, does the bigram need fewer bits per symbol (bits: §16.5) than the unigram, and which of $\alpha = 0.01, 0.1, 1$ suits it best? The 🔬 Do block after §16.12 measures this on the raw bytes of the paper. Prediction: ____ (write it in your log before continuing).

## 16.2 Probability refresher, at the depth we need

Chapter 2.8 defined a probability distribution as non-negative numbers that sum to 1. We need five more ideas.

**Random variable.** A quantity whose value we are uncertain about. For us: "the next token", written $Y_t$, which takes values in the vocabulary $\{1,\dots,V\}$. $P(Y_t = w)$ is the probability that the next token is $w$; we abbreviate it $P(w)$.

**Joint and conditional probability.** $P(A, B)$ is the probability that *both* $A$ and $B$ happen. $P(A \mid B)$ ("$A$ given $B$") is the probability of $A$ once you know $B$ happened. They are linked by the definition
$$P(A, B) = P(A \mid B)\,P(B).$$
Example: in the tiny corpus of §16.4, "the" is followed by "cat" twice out of 4 occurrences, so $P(\text{cat} \mid \text{the}) = 2/4 = 0.5$, while $P(\text{the}, \text{cat}) = P(\text{cat}\mid\text{the})P(\text{the}) = 0.5 \times 4/11 = 0.18$.

**The chain rule of probability.** Apply the definition repeatedly to a whole sequence:
$$P(y_1, y_2, \dots, y_T) = P(y_1)\,P(y_2 \mid y_1)\,P(y_3 \mid y_1, y_2)\cdots = \prod_{t=1}^{T} P(y_t \mid y_{<t}).$$
This is an identity, true for *any* distribution over sequences, not a modelling assumption. It is exactly the autoregressive factorization of Chapter 5.4. The only thing a language model does is approximate each factor $P(y_t \mid y_{<t})$ with a neural network $p_\theta(y_t \mid y_{<t})$.

**Expectation.** The average of a function $f$ under a distribution $p$:
$$\mathbb{E}_{x\sim p}[f(x)] = \sum_x p(x)\,f(x).$$
Example: with $p = [0.5, 0.3, 0.2]$ and $f = [1, 2, 3]$, $\mathbb{E}[f] = 0.5 + 0.6 + 0.6 = 1.7$. Almost every quantity in this chapter is an expectation of a logarithm.

**Bayes' rule.** From $P(A,B) = P(A\mid B)P(B) = P(B\mid A)P(A)$:
$$P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}.$$
We mention it because older translation systems were built on it (the "noisy channel": $P(\text{target}\mid\text{source}) \propto P(\text{source}\mid\text{target})P(\text{target})$, a translation model times a language model). The Transformer models $P(\text{target}\mid\text{source})$ directly, so Bayes' rule does not appear in the paper. You will meet it again when reading about classifiers and about why a language model is a "prior" over text.

---

## 16.3 Softmax is a way of writing down a categorical distribution

A distribution over $V$ tokens is a **categorical distribution**: $V$ numbers $p_1,\dots,p_V \ge 0$ with $\sum_i p_i = 1$. A network cannot output such numbers directly (a linear layer produces any real numbers), so it outputs $V$ unconstrained numbers $z_1, \dots, z_V$, the **logits** (Chapter 3), and softmax (Chapter 2.9) turns them into a distribution:
$$p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}, \qquad \log p_i = z_i - \log\sum_j e^{z_j} = z_i - \text{logsumexp}(z).$$

The second form is the one to remember: **a logit is a log-probability plus a constant** (the same constant for all $i$). That is why people call logits "unnormalized log-probabilities". Measured with the Chapter 2.9 scores:

```
logits          = [2.  1.  0.1]
softmax(logits) = [0.659  0.2424 0.0986]   sum = 1.0000
logsumexp       = ln(e^2 + e^1 + e^0.1) = 2.4170
log p           = [-0.417 -1.417 -2.317]
logits - log p  = [2.417 2.417 2.417]   (the same constant for every i)
softmax(logits + 5) = [0.659  0.2424 0.0986]   (shift invariance)
```

Two consequences:

1. Going the other way is also possible: any categorical distribution with all $p_i > 0$ is the softmax of $z_i = \log p_i$. So softmax loses nothing; it is a one-to-one map between "logit vectors up to a shift" and "strictly positive distributions". The model can represent *any* strictly positive next-token distribution, and approach a zero probability as a logit goes to $-\infty$.
2. The loss $-\log p_y = \text{logsumexp}(z) - z_y$ is why PyTorch's `F.cross_entropy` takes logits, not probabilities: it computes logsumexp stably (Chapter 2.9's shift trick) and never forms tiny probabilities that would underflow.

```python
def log_softmax(z):
    z = np.asarray(z, dtype=float)
    s = z - z.max()                        # shift first: the largest entry becomes 0
    return s - np.log(np.exp(s).sum())     # z - logsumexp(z), in shifted coordinates
```

The order of the two subtractions matters in floating point. On paper `z - (z.max() + log(sum(exp(z - z.max()))))` is the same number. But if the logits are huge, say three copies of `1e17`, then `1e17 + log(3)` is exactly `1e17` in a 64-bit float (neighbouring floats there are 16 apart), and that version returns three zeros, whose exponentials add to 3 instead of 1. Shifting first gives three copies of $-\log 3$. `test_log_softmax_survives_a_large_common_offset` checks this case.

---

## 16.4 Maximum likelihood: why cross-entropy is *the* objective

### Simple version
If you want a model that assigns high probability to real text, the natural goal is: **choose the parameters that make the training text as probable as possible.** This is called **maximum likelihood estimation (MLE)**. Cross-entropy training is MLE in disguise; there is no second idea.

### Formal version
Let the training text be tokens $y_1,\dots,y_N$ and the model $p_\theta$. By the chain rule (§16.2), the probability the model gives to the whole text, the **likelihood**, is
$$L(\theta) = \prod_{t=1}^{N} p_\theta(y_t \mid y_{<t}).$$
A product of $N$ numbers below 1 shrinks geometrically, and in floating-point arithmetic a long enough product rounds to exactly 0 (underflow: a 64-bit float cannot hold a positive number below about $5 \times 10^{-324}$, and `0.5 ** 1075` is already `0.0`). So take the log (Chapter 2.7; it is monotonic, so it does not change which $\theta$ is best):
$$\log L(\theta) = \sum_{t=1}^{N} \log p_\theta(y_t \mid y_{<t}).$$
Now divide by $-N$:
$$-\frac{1}{N}\log L(\theta) = \frac{1}{N}\sum_{t=1}^{N}\big[-\log p_\theta(y_t \mid y_{<t})\big] = \mathcal{L}_\text{CE}(\theta).$$
The right-hand side is exactly the average cross-entropy loss of Chapter 10.2. Therefore
$$\arg\max_\theta L(\theta) = \arg\max_\theta \log L(\theta) = \arg\min_\theta \mathcal{L}_\text{CE}(\theta).$$
**Minimizing cross-entropy over training tokens is maximizing the likelihood of the training text.** The $1/N$ just makes the number comparable across corpora of different sizes.

### Worked example: a unigram model on a tiny corpus
A **unigram model** ignores context: $p(y_t \mid y_{<t}) = q(y_t)$, one number per word type. Corpus (11 tokens):

```
the cat sat on the mat the cat ate the rat
counts: {'the': 4, 'cat': 2, 'sat': 1, 'on': 1, 'mat': 1, 'ate': 1, 'rat': 1}
```

The log-likelihood under $q$ is $\sum_t \log q(y_t) = \sum_w n_w \log q_w$ where $n_w$ is the count of word $w$. Which $q$ maximizes it, subject to $\sum_w q_w = 1$? Use a Lagrange multiplier (a standard trick for maximizing under a constraint: add $\lambda\times$(the constraint) to the objective and set all derivatives to zero; you only need the result here, and §16.6 gives a one-line proof without it): maximize $\sum_w n_w\log q_w - \lambda(\sum_w q_w - 1)$; setting the derivative with respect to $q_w$ to zero gives $n_w/q_w = \lambda$, so $q_w = n_w/\lambda$, and the constraint forces $\lambda = \sum_w n_w = N$. Hence
$$q_w^{\text{MLE}} = \frac{n_w}{N},$$
the relative frequency. Measured:

```
MLE probabilities P(w) = count/N:
   the   4/11 = 0.3636
   cat   2/11 = 0.1818
   sat   1/11 = 0.0909    (and on, mat, ate, rat likewise)
log-likelihood of corpus under MLE = sum_t ln P(w_t) = -19.4454 nats
likelihood = exp(-19.4454) = 3.589e-09
average cross-entropy = -LL/N = 1.7678 nats/token = 2.5503 bits/token
entropy of the empirical distribution H = 1.7678 nats (equal: at the MLE, CE = H(data))
uniform over the 7 types: CE = ln 7 = 1.9459 nats
shift 1/11 of mass from 'the' to 'cat': CE = 1.7987 nats (> 1.7678)
   that is KL(data || q) = 0.0309 nats
```

By hand: $-\log L = -(4\ln\tfrac{4}{11} + 2\ln\tfrac{2}{11} + 5\ln\tfrac{1}{11}) = 4(1.0116) + 2(1.7047) + 5(2.3979) = 19.445$, and $19.445/11 = 1.768$ nats per token. The last two lines preview §16.6: *any* other $q$ scores worse, by an amount called the KL divergence.

```python
def unigram_mle(tokens):
    c = Counter(tokens)
    n = sum(c.values())
    return {w: k / n for w, k in c.items()}
```

A Transformer is the same story with a context-dependent $q$: instead of one free parameter per word type, it has 63 million parameters (Chapter 8) shaping $p_\theta(y_t \mid y_{<t})$, and gradient descent replaces the closed-form count. The objective is unchanged.

---

## 16.5 Entropy: the average surprise

### Simple version
If an event has probability $p$, seeing it happen carries **surprise** $-\log p$: a certain event ($p=1$) is no surprise (0), a 1-in-a-million event is a big one. **Entropy** is the average surprise of a distribution, under that distribution:
$$H(p) = \mathbb{E}_{x\sim p}[-\log p(x)] = -\sum_x p(x)\log p(x).$$
In base 2 the unit is the **bit**; with the natural log it is the **nat**. Since $\log_2 x = \ln x / \ln 2$, 
$$1\ \text{nat} = 1/\ln 2 = 1.4427\ \text{bits}, \qquad 1\ \text{bit} = \ln 2 = 0.6931\ \text{nats}.$$
PyTorch's loss is in nats; "bits per character" tables are in bits. Convert by dividing by $\ln 2$.

### Worked examples
```
fair coin:        H = 1.0000 bits = 0.6931 nats
biased coin 0.9:  H = 0.4690 bits = 0.3251 nats
biased coin 0.99: H = 0.0808 bits
uniform over V=3: H = ln V = 1.0986 nats = log2 V = 1.5850 bits
uniform over V=37000: H = ln V = 10.5187 nats = log2 V = 15.1752 bits
```
Check the biased coin by hand: $-(0.9\log_2 0.9 + 0.1\log_2 0.1) = 0.9(0.152) + 0.1(3.322) = 0.137 + 0.332 = 0.469$ bits. The uniform distribution over $V$ outcomes has the **largest** possible entropy, $\log V$; a one-hot distribution has the smallest, 0. The $\ln 37000 = 10.5$ you saw in Chapter 10.2 as "the loss of uniform guessing" is the entropy of the uniform distribution.

The entropy of a distribution answers "how many bits, on average, does it take to say which outcome happened?" (§16.8 makes this exact).

### The paper's own text
The character-level model in `code/03_train_tiny_gpt.py` uses the paper's text with whitespace collapsed. We measured the entropy of its unigram distribution at character level and at word level (lower-cased, split on whitespace):

```
paper text: 39,652 characters, 104 distinct symbols
char unigram entropy: 4.7652 bits/char = 3.3030 nats/char (uniform would be log2 104 = 6.7004 bits)
   five most common chars: [(' ', '0.156'), ('e', '0.092'), ('t', '0.065'), ('n', '0.064'), ('o', '0.056')]
words (lowercased, split on whitespace): 6,167 tokens, 2,104 types
word unigram entropy: 9.4866 bits/word = 6.5756 nats/word (uniform would be log2 2104 = 11.0389 bits)
chars per word (incl. the following space): 6.4297  -> word-unigram entropy per char = 1.4754 bits/char
```

Read: if you knew only how often each character occurs, and nothing about order, you would need 4.77 bits per character to encode the paper, versus 6.70 for a fixed-width code over 104 symbols and 8 for ASCII. A space is the most common symbol (15.6%). Note the word-level number divided by characters-per-word (1.48 bits/char) is *lower* than the character-level number: knowing the identity of whole words is a lot of information about spelling. This foreshadows §16.7: the same text gives wildly different numbers depending on the unit, so always say which.

---

## 16.6 Cross-entropy and KL divergence: the loss has a floor

### Definitions
Let $p$ be the true distribution and $q$ the model's. **Cross-entropy** is the average surprise under $q$ of outcomes drawn from $p$:
$$\text{CE}(p, q) = \mathbb{E}_{x\sim p}[-\log q(x)] = -\sum_x p(x)\log q(x).$$
The training loss is the cross-entropy between the empirical distribution of the data (a point mass on the true token at each position) and the model, which is why $-\log q(y_t)$ is all that survives at each position.

**KL divergence** (relative entropy) is the extra surprise you pay for using $q$ when the truth is $p$:
$$\text{KL}(p\,\|\,q) = \sum_x p(x)\log\frac{p(x)}{q(x)} = \text{CE}(p, q) - H(p).$$
Rearranged, this is the identity to memorize:
$$\boxed{\text{CE}(p, q) = H(p) + \text{KL}(p\,\|\,q)}.$$

### Worked example
```
p = [0.5 0.3 0.2]   q = [0.4 0.4 0.2]
H(p)      = 1.0297 nats
CE(p, q)  = 1.0549 nats
KL(p||q)  = 0.0253 nats
H + KL    = 1.0549  (== CE)
KL(q||p)  = 0.0258 nats  (not symmetric)
CE(p, p)  = 1.0297 = H(p)  (KL(p||p) = 0)
```
By hand: $\text{KL} = 0.5\ln\frac{0.5}{0.4} + 0.3\ln\frac{0.3}{0.4} + 0.2\ln\frac{0.2}{0.2} = 0.1116 - 0.0863 + 0 = 0.0253$. Note KL is not a distance: $\text{KL}(p\|q) \ne \text{KL}(q\|p)$ in general (here they happen to be close).

### Gibbs' inequality: $\text{KL}(p\|q) \ge 0$, with equality only when $q = p$
Sketch of the proof. The logarithm sits below its tangent line at 1: $\ln x \le x - 1$ for all $x > 0$, with equality only at $x=1$. Then, with every sum over the $x$ where $p(x) > 0$ (the only terms in KL),
$$-\text{KL}(p\|q) = \sum_x p(x)\ln\frac{q(x)}{p(x)} \le \sum_x p(x)\Big(\frac{q(x)}{p(x)} - 1\Big) = \sum_x q(x) - \sum_x p(x) \le 1 - 1 = 0.$$
(The last step is $\le$ because $q$ may also put mass where $p(x)=0$.) Equality needs $q(x)/p(x) = 1$ wherever $p(x)>0$, and then $q$ has no mass left for anywhere else, i.e. $q = p$. We also checked it numerically:

```
10,000 random pairs of 5-way distributions: min KL = 0.009759, mean KL = 0.8145  (never negative)
```

### What it means for the loss
Combine the identity and the inequality:
$$\text{CE}(p, q) = H(p) + \underbrace{\text{KL}(p\|q)}_{\ge 0} \;\ge\; H(p).$$
**Expected cross-entropy under the true conditional data distribution cannot fall below its conditional entropy.** A finite training sample can be memorized to lower empirical loss; this is not a floor on each measured sample loss. If the next token is genuinely uncertain given the context (and in natural text it usually is), $H(p)$ is well above zero, and the best possible model has loss exactly $H(p)$ with KL $=0$. Training reduces the KL term; the $H(p)$ term is not the model's fault. Three places you have already seen this:

1. **The label-smoothing minimum (Chapter 10.3).** With the smoothed target $\tilde y = [0.9, 0.033, 0.033, 0.033]$, the loss is $\text{CE}(\tilde y, p) = H(\tilde y) + \text{KL}(\tilde y\|p)$, so its minimum is $H(\tilde y)$, reached at $p=\tilde y$. We reproduce Chapter 10's table and split each loss into its two parts:
```
label-smoothed target (V=4, eps=0.1): [0.9    0.0333 0.0333 0.0333]   H = 0.4349 nats
   p = [0.7 0.1 0.1 0.1]              plain CE = 0.357  smoothed CE = 0.551 = H 0.435 + KL 0.116
   p = [0.9    0.0333 0.0333 0.0333]  plain CE = 0.105  smoothed CE = 0.435 = H 0.435 + KL 0.000
   p = [0.99   0.0033 0.0033 0.0033]  plain CE = 0.010  smoothed CE = 0.579 = H 0.435 + KL 0.144
```
   That is why the project's smoothed training losses plateau near 0.5 instead of 0.
2. **The "irreducible loss" in scaling laws (Chapter 12.11).** Fits of the form $L(N) = E + (N_c/N)^{\alpha}$ have a constant $E$ that no amount of parameters removes. A common interpretation is that $E$ is (an estimate of) the entropy of natural text under the tokenizer, i.e. the $H(p)$ term.
3. **The unigram example of §16.4.** The MLE reached CE $= 1.7678 = H(\hat p)$, and the perturbed $q$ paid $\text{KL} = 0.0309$ on top. The MLE derivation can be redone in one line: $\text{CE}(\hat p, q) = H(\hat p) + \text{KL}(\hat p\|q) \ge H(\hat p)$, with equality iff $q = \hat p$, the counts.

```python
def entropy(p):        # nats
    p = np.asarray(p, float); p = p[p > 0]
    return float(-(p * np.log(p)).sum())

def cross_entropy(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float); m = p > 0
    return float(-(p[m] * np.log(q[m])).sum())

def kl_divergence(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float); m = p > 0
    return float((p[m] * np.log(p[m] / q[m])).sum())
```

---

## 16.7 Perplexity, precisely

### Definition and reading
$$\text{PPL} = \exp(\text{CE in nats}) = 2^{\,\text{CE in bits}}.$$
If the model were choosing uniformly among $k$ equally likely tokens at every step, its CE would be $\ln k$ and its perplexity $k$. So perplexity is the **effective branching factor**: "the model is as unsure as if it were picking uniformly among PPL options". Perplexity of a *distribution* is $e^{H}$, the "effective number of outcomes".

[Chapter 0 §0.3](00_foundations_ai_ml_deep_learning.md#03-the-kinds-of-learning) measured the first such number: a character bigram model at 3.59 bits per character against 4.86 for uniform.

```
CE = 1.7678 nats -> PPL = exp(CE) = 5.858   (= 2^2.5503 bits)        <- the unigram example
CE = 1.5900 nats -> PPL = exp(CE) = 4.904   (= 2^2.2939 bits)        <- Chapter 10.2's ln 4.92 ~ 1.59
CE = 10.5187 nats -> PPL = exp(CE) = 37000.000   (= 2^15.1752 bits)  <- uniform over the paper's vocab
paper Table 3 base model: PPL 4.92 per wordpiece -> CE = ln 4.92 = 1.5933 nats = 2.2987 bits/wordpiece
```

Perplexity is an exponential of an average, so it is *not* linear: going from PPL 8 to 4 and from 4 to 2 each saves exactly one bit per token. When comparing models, compare the log (bits or nats); when explaining to someone, say the perplexity.

### The unit problem: per token, per character, per word
Cross-entropy is an average **per prediction**, and a prediction is one token. Change the tokenizer and you change both the number of predictions and how hard each one is. The paper's Table 3 caption says it plainly: "Listed perplexities are per-wordpiece, according to our byte-pair encoding, and should not be compared to per-word perplexities." A word-level model makes one hard prediction per word; a subword model makes two or three easier ones, and its perplexity is far lower for the same actual quality.

The fix is to convert to a unit that does not depend on the tokenizer: **bits per character** (or bits per byte, when text is UTF-8 encoded). A model's total bits on a text are one number, whichever unit you then divide by, so
$$\text{bits/char} = \text{bits/token} \times \frac{\#\text{tokens}}{\#\text{chars}}.$$
You need the tokenizer's **tokens-per-character ratio**, which you measure by tokenizing the corpus and counting. We measured it on the paper for three tokenizations:

| tokenization of the paper text | tokens | tokens per character |
|---|---|---|
| characters (as in `03_train_tiny_gpt.py`) | 39,652 | 1 |
| GPT-2 byte-pair encoding | 9,611 | 0.2424 (4.126 chars/token) |
| whitespace words, lower-cased | 6,167 | 0.1555 (6.43 chars/word) |

### Measured: four character-level models on the same held-out text
We trained a reduced `TinyGPT` (2 layers, $d=64$, 107k parameters; Chapter 10's default is 4 layers, $d=128$, 0.8M) for 800 steps on the first 90% of the paper's characters, built add-$\alpha$ smoothed unigram/bigram/trigram character models on the same text (a bigram model predicts the next character from the previous one, a trigram from the previous two; add-$\alpha$ adds a small count $\alpha = 0.01$ to every possibility so no probability is zero), and scored all four on the same 3,903 held-out positions:

```
model       bits/char  nats/char  PPL/char
unigram        5.0993     3.5346    34.281
bigram         4.1916     2.9054    18.272
trigram        4.0040     2.7754    16.044
tiny GPT       3.7918     2.6283    13.850
```

This table answers the 🧠 question once. The question was whether the previous character or two make *held-out* text cheaper to store. The measurement is bits per character on 3,903 positions the counts never saw, and the bigram and trigram need fewer bits than the unigram. That rules out "context only helps on the text the counts came from" for this split at $\alpha = 0.01$. It does not tell you whether the advantage survives a different smoothing strength, a different alphabet, or another document; the 🔬 Do block sweeps $\alpha$ and the order together to test the first of those.

Each model's PPL is its "effective alphabet": the unigram behaves like a uniform choice among 34 characters, the tiny GPT among 14. (The unigram's 5.10 bits is above the 4.77 bits entropy of §16.5 because that entropy was measured on the whole text, while here the model is fitted on 90% and scored on the other 10%. The script also prints the held-out text's own unigram entropy on these positions, 4.8511 bits/char; the remaining 0.25 bits is the KL term, the price of using frequencies counted on different text.)

Now the same held-out text scored by a **word**-level unigram:
```
word unigram (add-0.1, closed vocab of 2,104): 11.7275 bits/word, PPL/word = 3391.1
   held-out chars per word = 5.9909 -> 1.9575 bits/char, PPL/char = 3.884
```
PPL 3391 per word and PPL 3.88 per character describe **the same model on the same text**. Neither is "the" perplexity; only the bits/char (or total bits) is unit-free. (This word model's vocabulary was built from the whole text including the held-out part, so its 1.96 bits/char is optimistic; it is here to show the conversion, not to compete.)

Going the other way, what would the tiny GPT's 3.79 bits/char look like as a per-token perplexity under a BPE-like tokenizer?
```
tiny GPT 3.792 bits/char at 0.25 tokens/char -> 15.167 bits/token, PPL/token = 36791.40
```
A perplexity of 36,791 and a perplexity of 13.85 would be the *same* model quality. This is the whole reason the paper's caption exists.

---

## 16.8 Language modelling is compression

### Code length $= -\log_2 p$
Shannon's source-coding theorem ([MacKay's textbook](https://www.inference.org.uk/itprnn/book.pdf), chapters 4 to 6) says: if symbols come from a distribution $p$, the shortest possible average code length is $H(p)$ bits per symbol, and it is approached by giving each symbol $x$ a code of length $-\log_2 p(x)$ bits (common symbols get short codes; exactly when those lengths are whole numbers, and to within a bit or two per message with arithmetic coding, below). If you code with a *model* $q$ instead of the truth $p$, your average length is $\text{CE}(p,q) = H(p) + \text{KL}(p\|q)$ bits: the KL is the price of a wrong model. So **a language model with cross-entropy $H$ nats per token is a compressor that stores text at $H/\ln 2$ bits per token**, and "lower loss" and "better compression" are the same statement.

### Arithmetic coding, sketched
How do you actually spend $-\log_2 p(x)$ bits on a symbol, when that is not a whole number? **Arithmetic coding** encodes the whole message as a single sub-interval of $[0,1)$: start with $[0,1)$; for each symbol, split the current interval in proportion to the model's probabilities (conditioned on everything so far, so any autoregressive model plugs in directly) and keep the piece for the symbol that occurred. After the whole message, the interval's width is exactly $\prod_t p(y_t) = P(\text{message})$, and naming a number inside an interval of width $w$ takes about $-\log_2 w$ bits. The decoder, running the same model, reverses the splits. We coded the string "attention" exactly (with Python fractions) under the character unigram:

```
arithmetic coding of 'attention' under the char unigram:
   product of probabilities P(s) = 2^(-35.6984) = 1.794e-11
   final interval width = 1.794e-11  (equals P(s))
   bits to name a point in it: ceil(-log2 width) + 1 = 37  vs raw 8*9 = 72 bits
   under the bigram model: -log2 P(s) = 26.51 bits (vs 35.70 unigram)
```
Nine characters: 72 bits raw, 37 bits with a unigram, and 28 with a bigram ($\lceil 26.51\rceil + 1$), because after a "t" the bigram knows "t", "i", "e" are likely. A real coder also handles the finite precision; the ~1–2 bits of overhead per message is negligible.

### Measured on the held-out paper text
```
coder               bits/char  total bits   bytes
raw 8-bit ASCII        8.0000       31224    3903
fixed log2(104)        6.7004       26152    3269
unigram                5.0993       19903    2488
bigram                 4.1916       16360    2045
trigram                4.0040       15628    1953
tiny GPT               3.7918       14799    1850
```

![code length comparison](figures/code_length_comparison.png)

The bars are the bits/char column of §16.7 again: the figure *is* the perplexity table in compression units. For context, Shannon's 1951 experiments with human guessers ("Prediction and Entropy of Printed English") put the entropy of printed English at roughly 1 bit per character, with bounds of about 0.6–1.3 bits for 100-letter contexts; we quote that from the paper, not from our own measurement. Our tiny model, trained for 800 steps (well under a minute) on 36k characters, is nowhere near that; large models trained on far more text are. Each bit per character of improvement halves the model's per-character perplexity.

---

## 16.9 Sampling is an operation on a distribution

### Temperature: a derivation
Chapter 2.9 showed that scaling scores makes softmax sharper or flatter. Precisely: sampling at temperature $T$ means drawing from
$$p_T(i) = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}}.$$
Write $\beta = 1/T$ and $Z(\beta) = \sum_j e^{\beta z_j}$. Then $\log p_\beta(i) = \beta z_i - \log Z$ and
$$H(\beta) = -\sum_i p_\beta(i)\log p_\beta(i) = -\beta\,\mathbb{E}_{p_\beta}[z] + \log Z(\beta).$$
Two standard facts about $Z$ (differentiate it): $\frac{d\log Z}{d\beta} = \mathbb{E}_{p_\beta}[z]$ and $\frac{d\,\mathbb{E}_{p_\beta}[z]}{d\beta} = \text{Var}_{p_\beta}(z)$. So
$$\frac{dH}{d\beta} = -\mathbb{E}[z] - \beta\,\text{Var}(z) + \mathbb{E}[z] = -\beta\,\text{Var}_{p_\beta}(z) \le 0.$$
Entropy falls as $\beta$ rises, i.e. **entropy is a non-decreasing function of temperature**, from $\log m$ at $T\to0^+$ when $m$ logits tie for the maximum (zero for a unique maximum) to $\log V$ at $T\to\infty$ (uniform). $T=1$ is the model's own distribution; anything else is a deliberate distortion.

```
entropy of softmax(toy logits / T), toy = [2, 1, 0.1]:
   T =   0.1: p = [1. 0. 0.]  H = 0.0007 bits
   T =   0.5: p = [0.8638 0.1169 0.0193]  H = 0.6545 bits
   T =   1.0: p = [0.659  0.2424 0.0986]  H = 1.2216 bits
   T =   2.0: p = [0.5017 0.3043 0.194 ]  H = 1.4806 bits
   T =  10.0: p = [0.3661 0.3312 0.3027]  H = 1.5806 bits
   limits: T->0 gives H = 0; T->inf gives log2 3 = 1.5850 bits
a real tiny-GPT logit vector (V=104): H at T=0.5/1/2 = 2.496 / 3.891 / 5.306 bits (max log2 104 = 6.700)
```

![entropy vs temperature](figures/entropy_vs_temperature.png)

The $T=0.5$ and $T=2$ rows are Chapter 2.9's "$\mathbf s\times2$" and "$\mathbf s\div2$" rows; now you know what they do to the entropy. The real logit vector (one position of the tiny GPT) has 3.9 bits of entropy at $T=1$, an effective choice among $2^{3.9}\approx 15$ characters, consistent with its 13.85 perplexity.

### Top-k and top-p: truncate, then renormalize
Both keep a subset of tokens, set the rest to zero, and divide by the kept mass so the result is a distribution again. Top-$k$ keeps the $k$ most probable; top-$p$ ([nucleus sampling](https://arxiv.org/abs/1904.09751)) keeps the smallest prefix of the sorted tokens whose cumulative mass reaches $p$, so the number kept adapts to how peaked the distribution is.

```
p = [0.4  0.25 0.15 0.1  0.06 0.04]  (sum 1, H = 2.201 bits)
top-k (k=3): keep mass 0.80, renormalize -> [0.5    0.3125 0.1875 0.     0.     0.    ]  H = 1.477 bits
top-p (p=0.75): cumulative [0.4  0.65 0.8  0.9  0.96 1.  ] -> keep 3 tokens (mass 0.80), renormalize -> [0.5 0.3125 0.1875 0 0 0]
```
Truncation always lowers entropy (it removes the tail of low-probability, often garbage, tokens) and, unlike temperature, it does not change the *ratios* among the kept tokens: $0.4:0.25:0.15 = 0.5:0.3125:0.1875$. In `code/03_train_tiny_gpt.py` the `generate` method does exactly this with `logits[logits < v[:, [-1]]] = -inf` (the $-\infty$ masking of Chapter 2.9) before the softmax.

### Greedy is not "the most likely sequence"
Greedy decoding (Chapter 10.8) takes the argmax at each step. The most likely *sequence* maximizes the product of the per-step probabilities, and the two can disagree as soon as there are two steps:

```
two-step example: P(A)=0.6, P(B)=0.4; after A: P(x|A)=P(y|A)=0.5; after B: P(x|B)=0.9, P(y|B)=0.1
   P(A x) = 0.30     P(A y) = 0.30     P(B x) = 0.36     P(B y) = 0.04
   greedy picks A (0.6 > 0.4) then x or y: P = 0.30; the most likely sequence is 'B x' with P = 0.36
```
Greedy commits to A because 0.6 > 0.4 and never learns that B leads somewhere much more certain. Beam search (Chapter 10.8) exists to catch cases like this; with beam 2 it keeps B alive and finds "B x".

### The likelihood trap: the most likely sequence is usually a bad one
You might think the *exact* most likely sequence (if we could find it) is what we want. It is not, and probability explains why. Suppose every step has entropy $H$ bits. A typical sampled sequence of length $T$ has probability around $2^{-TH}$ (each step contributes about $H$ bits of surprise, on average). There are about $2^{TH}$ such sequences, and together they carry almost all the probability. The single most likely sequence has far higher probability than any one of them, but it is one sequence against $2^{TH}$, and it is atypical: it is the sequence with *no* surprise anywhere. For a biased coin:

```
biased coin p(H)=0.9, 100 flips: most likely sequence (all heads) has P = 2.656e-05 = 2^(-15.2);
   entropy H = 0.469 bits/flip -> a typical sequence has P ~ 2^(-46.9)
   P(5 to 15 tails) = 0.936; P(0 tails) = 0.00003: you will essentially never see the mode
```
"All heads" is roughly $2^{32}$ times more probable than any particular typical sequence and still has probability 0.00003; 93.6% of the time you see 5–15 tails. Real text is the same: at every position the most likely next token is the blandest one, and a sequence made only of blandest tokens is a sequence no human would write. Our tiny GPT shows the degenerate case plainly (`The Transformer ` is the prompt; distinct 4-gram fraction measures repetition, 1.0 = no repeated 4-character window):

```
greedy (T->0):  'the the the the the the the and the the the the a the the a tttte the a tttte the the ...'
   distinct 4-gram fraction = 0.096
sample (T=1):   'trXi:16 [101] ep ousit afhv Selatrenh Ch owech-twe Conis Pronveque Onuentizng Sequention ...'
   distinct 4-gram fraction = 0.975
```
The greedy text loops ("the the the"), each step locally the most probable; the $T=1$ sample is varied but, from an 800-step model, mostly nonsense. Practical generation lives in between: $T<1$ or top-k/top-p, which cut the garbage tail without collapsing to the mode (Chapter 10.8's $T=0.7$, top-k 10). For translation, where the target is nearly determined by the source and the entropy per step is low, the mode *is* usually good, which is why the paper uses beam search (§6.1) rather than sampling.

---

## 16.10 Calibration: does 70% mean 70%?

### Definition
A model is **calibrated** if, among all the predictions it made with confidence $c$, a fraction $c$ were correct. Cross-entropy rewards calibration (a calibrated $q$ matching $p$ is the minimizer, §16.6), but a trained model can still be over-confident (confidence above accuracy, the usual failure of models that fit their training set) or under-confident.

**Reliability diagram:** take every prediction, use the probability of the predicted (argmax) token as its confidence, bin by confidence (ten bins of width 0.1), and plot each bin's accuracy against its average confidence. Calibrated models sit on the diagonal.

**Expected calibration error (ECE)** ([Guo et al., 2017](https://arxiv.org/abs/1706.04599)): the bin-weighted average gap between the two:
$$\text{ECE} = \sum_{b=1}^{B} \frac{n_b}{N}\,\big|\,\text{acc}_b - \text{conf}_b\,\big|.$$

```python
def expected_calibration_error(conf, correct, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1); ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            ece += m.sum() / len(conf) * abs(correct[m].mean() - conf[m].mean())
    return ece
```

### Measured on held-out characters
We measured three models at the 3,903 held-out positions: the bigram, the tiny GPT trained with plain cross-entropy, and a second tiny GPT trained identically but with label smoothing 0.1 (its bits/char is still scored with plain $-\log_2 p$):

```
model                            bits/char  accuracy  avg conf     ECE
bigram (add-0.01)                   4.1916    0.2549    0.2634  0.0417
tiny GPT, plain CE                  3.7918    0.3382    0.3728  0.0372
tiny GPT, label smoothing 0.1       3.6954    0.3459    0.3499  0.0277
```

![reliability diagram](figures/reliability_diagram.png)

Reading the figure and the bin tables the script prints:

- The **plain-CE GPT** is mildly over-confident across the board (average confidence 0.373 vs accuracy 0.338; every bar below the diagonal up to 0.7). It is a 107k-parameter model that has started to memorize its 36k-character training set, so its confidence on new text runs ahead of its accuracy.
- The **label-smoothed GPT** is the better-calibrated model overall here (ECE 0.028 vs 0.037), and also reached lower held-out bits/char (3.70 vs 3.79): on this tiny, overfitting-prone setup, smoothing acted as a regularizer. But look at its top bin: accuracy 0.978 at average confidence 0.919, i.e. **under-confident** where it is most sure, whereas the plain model's top bin is nearly on the diagonal (0.947 vs 0.963). That is the deliberate mis-calibration from Chapter 10.3: the smoothed objective's optimum puts about $1-\epsilon = 0.9$ on the correct token *even when it is certain* (exactly $1-\epsilon+\epsilon/V = 0.901$ here, because PyTorch's `label_smoothing` spreads $\epsilon$ over all $V=104$ classes, the correct one included), so a smoothed model is designed to cap its confidence. The paper accepted this ("hurts perplexity, as the model learns to be more unsure") for a BLEU gain (§5.4; Table 3 row (D)).
- The **bigram**'s first bin (accuracy 0.795 at confidence 0.010) holds only 39 positions whose previous character never occurred in training; there the smoothed model falls back to the uniform guess $1/104 = 0.0096$, the code breaks the tie by picking symbol 0, the space character, and the space is usually right. Small bins are noisy; a reliability diagram should always be read together with the bin counts.

Notice what this table does to a research claim. "Which model is better?" depends on what "better" means. Bits/char measures how much probability lands on the true character; ECE measures whether stated confidence matches accuracy. In this table the two orderings happen to agree. Nothing guarantees that, because a weak model can be well calibrated, so a claim must name its metric. The 🔬 Do block reports both on every arm, so you can check whether they disagree.

Calibration matters whenever you *use* the probabilities rather than just the argmax: deciding when to abstain, ranking candidates, or treating a sampled token's probability as a confidence. Modern assistant training changes calibration (Chapter 24.9 explains the mechanism: after RL the distribution is the reference re-weighted by $e^{r/\beta}$, and the reward never asked for calibrated probabilities), which is one reason "the model said it was 90% sure" should be measured, not assumed.

---

## 16.11 A note on attention weights: not probabilities about the data

Attention weights (Chapter 6) are produced by a softmax, so each row is a categorical distribution over positions. It is tempting to read them as "the probability that position $j$ is relevant to position $i$". They are not probabilities *of* anything in the data: no random variable "which position is relevant" exists, nothing was ever sampled from that distribution, and no likelihood was maximized over it. The softmax in attention is a parameterization of a **weighted average** (Chapter 2.13, step 5) chosen because it is positive, sums to 1 and is differentiable; the weights are intermediate activations like any other. The output softmax over the vocabulary is different in kind: it is trained by maximum likelihood to match the true next-token distribution, which is what makes everything in this chapter apply to it. (A related measure, the mutual information between a context position and the next token, does exist and can be estimated; attention weights are at best a loose, learned proxy for it, and the paper does not claim otherwise.)

---

## 16.12 Summary

| Quantity | Formula | Units | Measured example |
|---|---|---|---|
| Log-likelihood of a corpus | $\sum_t \log p_\theta(y_t\mid y_{<t})$ | nats | $-19.4454$ (11-token corpus, MLE unigram) |
| Cross-entropy loss | $-\frac1N\sum_t\log p_\theta(y_t\mid y_{<t})$ | nats/token | $1.7678$ |
| Entropy | $-\sum p\log p$ | nats or bits | paper chars: 4.7652 bits/char |
| KL divergence | $\sum p\log(p/q) \ge 0$ | nats or bits | $0.0253$ for the §16.6 pair |
| Identity | $\text{CE} = H + \text{KL}$ | | $1.0549 = 1.0297 + 0.0253$ |
| Perplexity | $e^{\text{CE}}$ | effective choices | tiny GPT: 13.85 per char |
| Unit conversion | bits/char $=$ bits/token $\times$ tokens/char | | GPT-2 BPE: 0.2424 tokens/char on the paper |
| Code length | $-\log_2 p$ | bits | "attention": 35.7 bits unigram, 26.5 bigram |
| Temperature | $p_T \propto e^{z/T}$, $dH/dT \ge 0$ | | $H$ = 0.65 / 1.22 / 1.48 bits at $T$ = 0.5 / 1 / 2 |
| ECE | $\sum_b \frac{n_b}{N}\lvert\text{acc}_b-\text{conf}_b\rvert$ | | tiny GPT: 0.037 plain, 0.028 smoothed |

---

### 🔬 Do: an experiment, end to end

**Research move: a factorial sweep (order × smoothing) on matched positions.** Two variables are crossed, so you can separate what context buys from what smoothing takes away, and every arm is scored on exactly the same held-out positions.

**Hypothesis:** useful context reduces held-out code length, but smoothing can erase that advantage. **Prediction:** the one you wrote in 🧠: does the bigram beat the unigram on held-out bytes, and at which $\alpha$ is the bigram best?

**Design.** Reuse `CharNGram` and `expected_calibration_error` from `code/10_information_theory.py`. Normalize paper whitespace, encode UTF-8 bytes with a fixed 256-symbol alphabet, fit the first 90%, and score the suffix from position 2 onward for every arm (one arm = one order-and-alpha setting). Sweep orders 1, 2 and 3 and add-alpha values 0.01, 0.1 and 1. The unigram at each alpha is the baseline. This differs deliberately from the chapter's character alphabet: a fixed 256-byte alphabet means the held-out text cannot choose the vocabulary.

**Metrics:** bits per byte (the code length), per-byte perplexity ($2^{\text{bits/byte}}$), and ten-bin ECE (§16.10). **Error bar and variance source:** none from randomness. Counts are deterministic, so seeds do not apply and a repeat must be byte-identical (the second command checks it). The real variance source is the choice of text, and with one document suffix there is no error bar: treat gaps of a few hundredths of a bit between arms as unconfirmed.

**[run here]** on your CPU (about 1 s; no GPU, no downloads). The author's reference is committed in `runs/research/reference/ch16/`, so your run goes to `mine/`:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch16_ngram_sweep.py --out work/chapters/ch16/mine
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch16_ngram_sweep.py | diff - work/chapters/ch16/mine/raw.txt && echo "repeat identical"
```

Results table template: fill one row per arm (nine rows); keep any failed run in the table.

| order | alpha | positions | bits_per_byte | ppl_per_byte | ece |
| --- | --- | --- | --- | --- | --- |
| ____ | ____ | ____ | ____ | ____ | ____ |

Reference output **[run here]** on the x86 workstation (author's raw and full-precision values: `runs/research/reference/ch16/raw.txt` and `results.json`):

```text
[run here] x86 CPU; OMP_NUM_THREADS=4; ch16; smoke=False
order | alpha | positions | bits_per_byte | ppl_per_byte | ece
1 | 0.01 | 3979 | 5.1245 | 34.8841 | 0.0121943
1 | 0.1 | 3979 | 5.09149 | 34.0951 | 0.0122905
1 | 1 | 3979 | 5.05735 | 33.2976 | 0.0132462
2 | 0.01 | 3979 | 4.19382 | 18.3007 | 0.0255786
2 | 0.1 | 3979 | 4.16841 | 17.9811 | 0.0408166
2 | 1 | 3979 | 4.41981 | 21.4041 | 0.061177
3 | 0.01 | 3979 | 4.12182 | 17.4098 | 0.0576864
3 | 0.1 | 3979 | 4.16391 | 17.9251 | 0.0604568
3 | 1 | 3979 | 5.04446 | 33.0014 | 0.218711
```

Your rows should match exactly. Then: does the best compression arm also have the smallest ECE? Why can a weak predictor appear well calibrated? Separate the effect of context order from the effect of smoothing using matched rows (same $\alpha$, different order; same order, different $\alpha$).

**What would change your mind:** if the bigram lost to the unigram at every $\alpha$, the claimed benefit of context on this split would be refuted. If one smoothing value erased the trigram's advantage entirely (trigram no better than unigram at that $\alpha$), the hypothesis that "more context always helps" is refuted and only "context helps at a suitable $\alpha$" survives. **What this does not show:** an untouched test result. This suffix becomes validation the moment you inspect the sweep and pick a winner, so do not report the winning row as a test score. It also says nothing about neural models (Chapter 19) or other documents.

### 🛠 Build: the artefact

Keep a complete order-by-smoothing table and a note distinguishing validation selection from final testing in `work/chapters/ch16/mine/`. The driver saved `raw.txt`, `results.json` and `environment.json` there. Add `results.md` (your nine rows, the matched-row comparisons, and a paragraph headed "validation, not test") and `abstract.md`. Compare with the author's `runs/research/reference/ch16/results.md`; do not copy it. Your log stays at `work/chapters/ch16/log.md`.

**Done when** this prints `ok` (it fails on a fresh clone, and passes only after your own run, write-up and scored log):

```bash
d=work/chapters/ch16; test -f $d/mine/results.json && grep -q '"smoke": false' $d/mine/environment.json \
  && .venv/bin/python -c "import json,math;r=json.load(open('$d/mine/results.json'));assert len(r)==9 and len({x['positions'] for x in r})==1 and all(math.isclose(x['ppl_per_byte'],2**x['bits_per_byte'],rel_tol=1e-9) for x in r)" \
  && grep -qi 'validation' $d/mine/results.md \
  && test "$(wc -w < $d/mine/abstract.md)" -ge 120 && ! cmp -s $d/mine/abstract.md runs/research/reference/ch16/abstract.md \
  && grep -Eqi '^Prediction score[^:]*: *(hit|near|miss)' $d/log.md && echo ok
```

### 🗣 Speak: explain it out loud

Record a two-minute explanation of **your** sweep, filling this skeleton: **claim**: context improved code length here, but calibration and likelihood ranked models differently. **Why**: sparse conditional counts and additive smoothing change both the probabilities and the confidence. **Evidence**: your matched-$\alpha$ rows, then their ECE. **Caveat**: one document suffix, and you selected on it, so it is validation, not test.

**Whiteboard task:** draw the train/validation/test boundary and derive the conversion from summed negative log-probability to bits per byte and perplexity. Redraw it from memory tomorrow and next week; it joins the chapter's Check-yourself cards in the Anki export.

**Write your own 150-word abstract** (130–170 words) in `work/chapters/ch16/mine/abstract.md` from your rows. The author's model below (also `runs/research/reference/ch16/abstract.md`) shows the structure; the done-when refuses a byte copy.

We evaluated byte n-gram models on a held-out suffix of normalized paper text using the tutorial’s probability code. A fixed 256-byte alphabet avoided selecting vocabulary from evaluation data. All nine order-and-smoothing combinations scored the same 3979 positions. At additive smoothing 0.01, moving from unigram to bigram reduced cross-entropy from 5.1245 to 4.19382 bits per byte; the trigram reached 4.12182. Increasing trigram smoothing to 1 raised cross-entropy to 5.04446 bits per byte. Calibration rankings differed: the unigram’s ECE was smaller than the better-compressing conditional models’ ECE. These observations support a context benefit under some smoothing choices, not a universal preference for higher order. They also show why calibration alone cannot replace likelihood or task accuracy. The single document suffix serves as validation after inspecting this sweep. A subsequent comparison should freeze hyperparameters and evaluate an untouched document, preserving byte units and reporting coverage and confidence-bin counts. Report uncertainty across documents too.

Research discussion:

- “Why not pick the lowest ECE model?” *A nearly constant, weak forecast can be calibrated; likelihood measures information that ECE does not capture.*
- “What breaks a claim that trigrams win?” *Sparse contexts or a different smoothing strength can reverse the ranking; use all sweep rows and another document.*

**The senior-researcher follow-up question:** “Your trigram wins by a few hundredths of a bit at one $\alpha$. With one document, how do you know that gap is real?” *A good answer says you do not, yet: with deterministic counts the only variance is over text, so you need several held-out documents (or several disjoint suffix chunks) and a paired comparison per chunk, with $\alpha$ frozen beforehand; a gap smaller than the chunk-to-chunk spread is not a finding (Chapter 42).*

### 📓 Act: the researcher's log

Copy [the research-log template](../code/research/research_log_template.md) to `work/chapters/ch16/log.md`. Fill **date/timezone; question; prediction before running; setup** (source hashes, controls and budget); **result** (all arms and raw paths); **interpretation; surprise; prediction score; decision; next** (one discriminating experiment, a minutes-scale cost ceiling and a stopping rule). Do not replace an incorrect prediction after seeing the output.

**Score the prediction** you wrote in 🧠 against your nine rows. Keep the template's `Prediction score` line and start the answer with one word: **hit** if you said the bigram beats the unigram on held-out bytes *and* named the $\alpha$ at which your bigram row is lowest; **near** if the direction was right but the $\alpha$ was not; **miss** if you expected context not to help on held-out text. Add one sentence on why, for example what you assumed about how often a byte pair is unseen.

Open questions (real ones; the chapter does not settle them):

- [How does a neural model exploit context beyond a count table?](19_build_a_modern_gpt.md)
- [How should uncertainty and selection bias enter model evaluation?](42_evaluation.md)
- [How close does the trigram come to the entropy-rate estimate Shannon's guessing game gives for English?](../paper/explainers/shannon_entropy_printed_english_web.md)

**Submit for critique:** render the fixed prompt with your files, then paste it into Claude or Codex with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/chapters/ch16/log.md ABSTRACT=work/chapters/ch16/mine/abstract.md RESULTS=work/chapters/ch16/mine/results.md RAW=work/chapters/ch16/mine/raw.txt > work/chapters/ch16/critique_prompt.txt
```

Ask for scores on claim precision, design validity, evidence, communication and next step ([critique_prompt.md](../code/research/critique_prompt.md) explains the protocol). Save the exact critique and your three-line response (agree / disagree with evidence / next step) in the log, then make the highest-leverage revision. At the monthly [mentor review](../MENTOR.md), use this artefact as evidence for your five-skill self-score.

## ✅ Check yourself

1. The chain rule $P(y_1,\dots,y_T) = \prod_t P(y_t\mid y_{<t})$: assumption or identity? *(Identity; it follows from the definition of conditional probability. The modelling assumption is only that a network can approximate each factor.)*
2. A model's average training loss is 2.3 nats per token. What is its likelihood for a 1,000-token document, and its perplexity? *(Log-likelihood $= -2300$ nats, likelihood $e^{-2300}$; perplexity $e^{2.3}\approx 10$. Also $2.3/\ln2 = 3.32$ bits per token.)*
3. Why can the expected loss never drop below the entropy of the data distribution? *(Because $\text{CE}(p,q) = H(p) + \text{KL}(p\|q)$ and $\text{KL}\ge0$ by Gibbs' inequality; the minimum $H(p)$ is reached only when $q=p$. On a finite training set $p$ is the empirical distribution, whose entropy given long contexts can be near zero, which is why memorization can push training loss below the true floor.)*
4. Model A reports perplexity 20 per word; model B reports perplexity 6 per subword token. Which is better? *(Cannot say: different units. Convert both to bits per character using each tokenizer's tokens-per-character ratio, as the paper's Table 3 caption warns.)*
5. A compressor built on a model with 3.79 bits/char cross-entropy stores a 3,903-character text in how many bytes, versus ASCII? *(About $3.79\times3903/8 \approx 1850$ bytes versus 3,903; §16.8 measured 1,850.)*
6. What happens to the entropy of the next-token distribution as temperature goes from 0 to $\infty$, and why is it monotone? *(From 0 (one-hot, greedy) to $\log V$ (uniform); $dH/d\beta = -\beta\,\text{Var}(z)\le0$ with $\beta=1/T$.)*
7. Give a two-step case where greedy decoding misses the most likely sequence. *(P(A)=0.6, P(B)=0.4, P(x|A)=0.5, P(x|B)=0.9: greedy takes A then x for 0.30, but B x has 0.36.)*
8. A label-smoothed model is "certain" of the next token. What confidence does its training objective ask it to report, and is that calibrated? *(About $1-\epsilon$, e.g. 0.9 (exactly $1-\epsilon+\epsilon/V$ with PyTorch's convention); it is deliberately under-confident on such tokens. In our run the smoothed model's top bin had accuracy 0.978 at confidence 0.919.)*

## Sources

All URLs were opened on 2026-12-08; the claim-by-claim record is in runs/review_20261208/cite-c/sources_checked_16_probability.md (local/historical artifact omitted). Every measured number in this chapter is this repository's own run and was not rechecked. The hand calculations (coin entropies, unit conversions, ln 4.92, 0.9¹⁰⁰) were recomputed here and agree.

**Primary sources**

1. Claude E. Shannon, “Prediction and Entropy of Printed English”, *The Bell System Technical Journal*, January 1951, scan at <https://www.princeton.edu/~wbialek/rome/refs/shannon_51.pdf> (the guessing experiments; “the long range statistical effects (up to 100 letters) reduce the entropy to something of the order of one bit per letter”; the final table's 100-letter column: upper bound 1.3, lower bound 0.6; 🧠, §16.8). The scan's text layer is noisy: the 100-letter column reads “13” and “.6” there, which are 1.3 and 0.6 beside the neighbouring columns (2.1 and 1.2).
2. Claude E. Shannon, “A Mathematical Theory of Communication”, *The Bell System Technical Journal* 27, 1948, reprint at <https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf> (the definition of entropy in bits; Theorem 9, the coding theorem for a noiseless channel; §16.5, §16.8).
3. David J. C. MacKay, *Information Theory, Inference, and Learning Algorithms* (Cambridge University Press, 2003), the author's free copy at <https://www.inference.org.uk/itprnn/book.pdf> (§2.6: relative entropy and Gibbs' inequality, “with equality only if P = Q”, “not symmetric”; chapter 4: the source coding theorem, typical sequences with probability close to 2^(−NH); chapter 6: arithmetic codes, and Exercise 6.1, the cost of terminating a message “is never more than 2 bits”; §16.5, §16.6, §16.8, §16.9).
4. Ashish Vaswani and seven co-authors, “Attention Is All You Need”, 31st Conference on Neural Information Processing Systems (NIPS 2017), <https://arxiv.org/abs/1706.03762> (Table 3: base model perplexity 4.92, and its caption on per-wordpiece perplexity; §5.4: label smoothing 0.1 “hurts perplexity, as the model learns to be more unsure, but improves accuracy and BLEU score”; §6.1: beam search with beam size 4; §16.1, §16.7, §16.9, §16.10).
5. Peter F. Brown, Stephen A. Della Pietra, Vincent J. Della Pietra and Robert L. Mercer, “The Mathematics of Statistical Machine Translation: Parameter Estimation”, *Computational Linguistics* 19(2), 1993, <https://aclanthology.org/J93-2003.pdf> (Bayes' theorem gives the “Fundamental Equation of Machine Translation”: a language model times a translation model; §16.2).
6. *PyTorch 2.15 documentation*: [torch.nn.functional.cross_entropy](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.cross_entropy.html) (“input (Tensor) – Predicted unnormalized logits”; §16.3) and [torch.nn.CrossEntropyLoss](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html) (`label_smoothing`; §16.10). The convention that ε is spread over all V classes, the correct one included, was confirmed by running PyTorch 2.15.0 here.
7. Christian Szegedy and co-authors, “Rethinking the Inception Architecture for Computer Vision”, 2015, <https://arxiv.org/abs/1512.00567> (§7: label smoothing with the uniform distribution u(k) = 1/K; §16.6, §16.10).
8. Jordan Hoffmann and co-authors, “Training Compute-Optimal Large Language Models”, 2022, <https://arxiv.org/abs/2203.15556> (the constant term of the fitted loss “captures the loss for an ideal generative process on the data distribution, and should correspond to the entropy of natural text”; §16.6). Tom Henighan and co-authors, “Scaling Laws for Autoregressive Generative Modeling”, 2020, <https://arxiv.org/abs/2010.14701> (“the irreducible loss L∞”; §16.6).
9. Ari Holtzman, Jan Buys, Li Du, Maxwell Forbes and Yejin Choi, “The Curious Case of Neural Text Degeneration”, ICLR 2020, <https://arxiv.org/abs/1904.09751> (nucleus sampling: the top-p vocabulary is “the smallest set” whose probability mass reaches p; top-k sampling; maximization gives repetitive text; §16.9).
10. Hugh Zhang, Daniel Duckworth, Daphne Ippolito and Arvind Neelakantan, “Trading Off Diversity and Quality in Natural Language Generation”, 2020, <https://arxiv.org/abs/2004.10450> (the name “likelihood trap”; §16.9).
11. Chuan Guo, Geoff Pleiss, Yu Sun and Kilian Q. Weinberger, “On Calibration of Modern Neural Networks”, ICML 2017, <https://arxiv.org/abs/1706.04599> (perfect calibration; reliability diagrams with M interval bins; Expected Calibration Error, credited there to Naeini et al., 2015; §16.10).
12. Rafael Müller, Simon Kornblith and Geoffrey Hinton, “When Does Label Smoothing Help?”, NeurIPS 2019, <https://arxiv.org/abs/1906.02629> (“label smoothing improves model calibration”; §16.10).

**Secondary sources to expand with**

- Thomas M. Cover and Joy A. Thomas, *Elements of Information Theory*, 2nd ed. (Wiley, 2006): the standard graduate text for entropy, relative entropy, the asymptotic equipartition property and source coding (not opened here).
- Daniel Jurafsky and James H. Martin, *Speech and Language Processing*, 3rd ed. draft, chapter 3, <https://web.stanford.edu/~jurafsky/slp3/3.pdf>: n-gram models, add-k smoothing, and perplexity as a weighted average branching factor.
- Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction* (MIT Press, 2022), <https://probml.github.io/pml-book/book1.html>: maximum likelihood, KL divergence and calibration in one notation (not opened here).
- Sarthak Jain and Byron C. Wallace, “Attention is not Explanation”, 2019: the research debate behind §16.11; the program's explainer is [here](../paper/explainers/jain_wallace_attention_not_explanation_1902.10186.md) (not reopened today).

**Unverified claims**

- “8 [bits] for ASCII” (§16.5, and the “raw 8-bit ASCII” row of the script's table): ASCII itself is a 7-bit code; 8 bits is the usual one-byte storage. The paper text also contains non-ASCII characters. No standard was opened; read it as “one byte per character”.
- Top-k sampling's origin (§16.9): Holtzman et al. credit Fan et al. (2018); that paper was not opened.
- “A typical sampled sequence … there are about 2^(TH) such sequences” (§16.9): MacKay's chapter 4 states this for independent draws from one distribution. A language model's steps are neither independent nor of equal entropy, so the lesson's version is a heuristic extension.
- “Modern assistant training changes calibration” (§16.10): the lesson points to Chapter 24.9 for the mechanism; no measurement was opened for this chapter.
- Mutual information between a context position and the next token “can be estimated”, and attention is “at best a loose, learned proxy” (§16.11): no source opened.

Next: [Chapter 17: Linear algebra, deeper: rank, SVD, projections, rotations, and LoRA →](17_linear_algebra_deeper.md)
