# Chapter 24: Post-training: from language model to assistant (SFT, reward models, RLHF, DPO)

> **Level:** 301–401. Assumes Chapters 10 (training and sampling), 16 (MLE, KL divergence, sampling as an operation on a distribution) and 19 (the lab GPT you will reuse).
> **Goal:** Understand, with derivations and a working small-scale implementation, how a next-token predictor becomes an instruction-following assistant: supervised fine-tuning with loss masking, preference data and the Bradley–Terry reward model, the KL-regularized RLHF objective and its policy gradient, DPO derived step by step from that objective, RL with verifiable rewards, and the failure modes (reward hacking, over-optimization, the alignment tax). Every number below is measured on a 742k-parameter model trained in the script.
> **Code:** `code/16_post_training.py` (every number and figure in this chapter; about 2–2.5 minutes on 4 CPU threads) and `code/test_post_training.py` · notebook: [notebooks/nb24_post_training.ipynb](../notebooks/nb24_post_training.ipynb)

---

## 24.1 Why pre-training is not enough

Chapter 12.12 said it in one paragraph: a pre-trained language model *continues text*; it does not answer questions. This chapter expands that paragraph into a pipeline you can run.

### Simple version
A base model has seen a web page that reads "sort 4 1 3 gives 1 3 4 ." many times. Show it "sort 4 1 3" and it will do the most probable thing: write " gives 1 3 4 ." and then keep going with another web sentence, because that is what web text looks like. It has the *capability* (it can sort) but not the *interface* (it does not know that you asked a question, that it should answer once, in a fixed format, and then stop). Post-training installs the interface, and then tries to improve the answers.

### 🧠 Think: the question behind this chapter

What does a falling preference loss actually certify? [Rafailov and colleagues](../paper/explainers/rafailov_dpo_2305.18290.md) replaced explicit reward fitting and policy sampling with a preference objective; earlier RLHF pipelines trained a separate reward model. Neither route supplies information missing from the labels. Predict the direction of true correctness when DPO sees only a sorted-looking wrong answer preferred over an unsorted answer, while the correct answer is absent from the pair.

Prediction: ____ (write it in your log before continuing)

### The tiny world we measure everything on
To keep the whole pipeline under three minutes on a CPU, the script builds a synthetic "web" of 400,001 characters made of six sentence templates about lists of 3–6 digits:

```
first 150 characters: 'numbers 6 5 2 3 0 0 largest 6 . numbers 6 9 5 descending 9 6 5 . numbers 6 5 5 9 2 ascending 2 5 5 6 9 . numbers 3 8 5 0 7 7 ascending 0 3 5 7 7 8 . n'
```

The templates are `numbers L ascending S .`, `sort L gives S .` (these two make up 70% of the corpus), `numbers L descending D .`, `numbers L largest M .`, `numbers L smallest m .` and `numbers L count n .`. The vocabulary is the 28 characters that occur plus 4 **special tokens** (Chapter 5.2) that never occur in the corpus: `<|user|>`, `<|assistant|>`, `<|end|>`, `<|pad|>`. The model is the Chapter 19 lab GPT with `GPTConfig(d_model=128, n_layers=4, n_heads=4, n_kv_heads=2, d_ff=352)`: 742,528 parameters. Pre-training is Chapter 19's loop in miniature (AdamW groups, warmup + cosine, gradient clipping), 500 steps of 64 windows of 48 characters. The script keeps its own `get_batch`: it draws window starts from $0$ to $N-T-2$, the range these numbers were recorded with. Chapter 19's trainer now also draws the last window ($N-T-1$), and that one extra start changes every seeded batch and so every number below.

```
model: 742,528 parameters (Chapter 19 lab GPT: d=128, 4 layers, 4 heads, 2 KV heads)
   pretrain step    1  loss 3.588  (0s)
   pretrain step  500  loss 0.537  (30s)
   pre-training: 500 steps x 64 x 48 = 1,536,000 tokens in 30s
```

The loss floor is not zero: the input digits of each sentence are random ($\ln 10=2.3$ nats each), the template and the length are random too, and the script works out the floor at 0.392 nats per character (Chapter 16.6: no model can go below the data's entropy). At 0.537 the base model is 0.15 nats per character above it; the remaining errors are in the deterministic parts, the sorted outputs.

### What the base model does with a question
Greedy continuations (Chapter 10.8) of four prompts:

```
   'sort 4 1 3 gives'                   -> ' 1 3 4 . numbers 8 8 8 ascending 8 8'
   'sort 4 1 3'                         -> ' gives 1 3 4 . numbers 8 8 8 ascendi'
   'sort 4 1 3 ?'                       -> 'gives 1 3 4 . numbers 8 8 8 ascendin'
   '<|user|>sort 4 1 3<|assistant|>'    -> 'smallest 1 . numbers 0 2 8 ascending'
```

Three observations, each of which motivates a stage of post-training:
1. The capability is there. Prompted in the pre-training phrasing (`sort .. gives`), the base model sorts **85.4%** of 240 held-out lists exactly right.
2. A question is just more text. `sort 4 1 3 ?` (the `?` is not among the 28 characters, so `raw_continuation` drops it and the model sees `sort 4 1 3 ` with its trailing space) is continued with `gives 1 3 4 .` and then a *new, unrelated sentence*. The answer is in there, but nothing marks where it starts or stops, and the model never stops. If you demand an answer in a fixed format (our checker reads what comes after `<|assistant|>` up to `<|end|>`), the base model scores **0.0%**.
3. The chat template is gibberish to it. The special tokens have random embeddings (they were never trained), so `<|user|>sort 4 1 3<|assistant|>` is continued with `smallest 1 .`, which is a plausible continuation of the characters it *does* recognize.

### The three stages
| Stage | Data | Objective | Typical scale (real systems, approximate) |
|---|---|---|---|
| Pre-training | raw text | next-token cross-entropy on every position (Chapter 10.2) | $10^{12}$–$10^{13}$ tokens |
| Supervised fine-tuning (SFT) | (prompt, good response) pairs written or curated by people | next-token cross-entropy on the **response tokens only** (§24.3) | $10^{4}$–$10^{6}$ examples |
| Preference optimization | (prompt, response A, response B, which is better) | maximize a learned or verifiable reward, staying close to the SFT model (§24.4–24.8) | $10^{4}$–$10^{6}$ comparisons, plus RL prompts |

The scale column is from the published descriptions of InstructGPT (Ouyang et al. 2022: on the order of ten thousand prompts for each of SFT, reward modelling and RL) and Llama 2 (Touvron et al. 2023: tens of thousands of SFT examples, about a million comparisons); treat them as orders of magnitude (InstructGPT's Table 6 lists about 13k SFT, 33k reward-model and 31k RL prompts; Llama 2 reports about 28k SFT annotations and 1.4M comparisons). Modern pipelines iterate the last stage several times and add verifiable-reward RL (§24.8). The network underneath is unchanged throughout: the same `GPT` class, the same forward pass. Only the loss and the data change.

---

## 24.2 Vocabulary for the rest of the chapter

Reinforcement learning (RL) has its own words, and we need five of them.

- A **policy** $\pi_\theta(y\mid x)$ is just the language model viewed as a distribution over whole responses $y$ given a prompt $x$. By the chain rule (Chapter 16.2), $\log\pi_\theta(y\mid x)=\sum_{t}\log\pi_\theta(y_t\mid x,y_{<t})$: the sum of the per-token log-probabilities the model already computes.
- A **reward** $r(x,y)$ is a scalar score of a complete response. It can be a learned model (§24.4) or a program (§24.8).
- The **reference policy** $\pi_\text{ref}$ is a frozen copy of the SFT model. Post-training is measured and constrained relative to it with $\text{KL}(\pi\,\|\,\pi_\text{ref})$ (Chapter 16.6), computed per prompt and summed over the tokens of the response (we report nats per answer).
- A **preference pair** is $(x, y_w, y_l)$: a prompt with a *chosen* ("winning") and a *rejected* ("losing") response.
- The **true criterion** is what we actually want. In our world it is a program: the answer equals the sorted list, exactly. The point of §24.4–24.7 is that nobody optimizes the true criterion directly; they optimize proxies for it, and the gaps between proxy and truth are where things go wrong.

---

## 24.3 Supervised fine-tuning: teach the format

### Chat templates and special tokens
An SFT example is a prompt and a response rendered into one token sequence with role markers. Ours is the simplest possible template:

```
<|user|> sort 5 7 9 0 <|assistant|> 0 5 7 9 <|end|>
```

Real templates (ChatML, the Llama 3 template, …) have the same structure with more roles (system, user, assistant, tool) and a begin-of-sequence token. The markers are single tokens so that the model can attend to them as boundaries and so that generation can stop exactly at `<|end|>`. In our script they are four extra ids appended to Chapter 19's `CharTokenizer`:

```python
class ChatTokenizer(CharTokenizer):
    def __init__(self, chars):
        super().__init__(list(chars) + SPECIALS)
        self.U, self.A, self.E, self.PAD = (self.stoi[s] for s in SPECIALS)

    def encode_chat(self, prompt, answer=None):
        ids = [self.U] + self.encode(prompt) + [self.A]
        if answer is not None:
            ids += self.encode(answer) + [self.E]
        return ids
```

### Loss masking
Pre-training takes the cross-entropy at every position. SFT takes it **only where the target is a response token**. The script prints the mask for the first example:

```
example 0: prompt 'sort 5 7 9 0', answer '0 5 7 9'
   tokens : ['<|user|>', 's', 'o', 'r', 't', ' ', '5', ' ', '7', ' ', '9', ' ', '0', '<|assistant|>', '0', ' ', '5', ' ', '7', ' ', '9', '<|end|>']
   mask   : [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]  (1 = a training target)
   8 of 22 tokens carry loss
```

The mask is 1 on the answer characters and on `<|end|>` (the model must learn to stop), and 0 on `<|user|>`, the prompt, `<|assistant|>` and any padding. The implementation shifts everything by one, as in Chapter 19 Step 8: position $t$ predicts token $t+1$, so the mask that matters is the mask of the *targets*:

```python
def masked_lm_loss(model, ids, mask):
    logits = model(ids[:, :-1])                                         # (B, T-1, V)
    targets = ids[:, 1:]                                                # (B, T-1)
    m = mask[:, 1:]                                                     # (B, T-1): mask of the targets
    nll = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none").view_as(m)
    return (nll * m).sum() / m.sum()
```

Why mask? Two reasons. The prompt is *given* at inference, so spending capacity on predicting it is wasted (and the prompt distribution of a curated SFT set is unrepresentative of real users). And the loss numbers become meaningful: on example 0 the base model's loss over all 21 targets is 3.586 nats, but over the 8 answer targets it is 5.910 nats, which is the number SFT has to bring down (the all-positions loss is dragged down by easy prompt characters like the `o r t` after `s`). `test_loss_mask_zero_on_prompt_and_padding` checks the mask and `test_masked_loss_is_the_mean_nll_over_answer_positions_only` checks that corrupting the prompt targets leaves the loss unchanged.

### SFT is still maximum likelihood, on a different distribution
Chapter 16.4 showed that pre-training is MLE of $p_\theta$ on text drawn from the web distribution: $\max_\theta \sum_t \log p_\theta(x_t\mid x_{<t})$ with $x\sim D_\text{web}$. SFT draws $(x,y)\sim D_\text{sft}$ and maximizes
$$\sum_{(x,y)}\log p_\theta(y\mid x)=\sum_{(x,y)}\sum_{t=1}^{|y|}\log p_\theta(y_t\mid x,y_{<t}),$$
which is exactly the masked loss above, negated and averaged. So SFT is MLE of the **conditional** distribution $p(y\mid x)$ under the demonstration distribution: the model is trained to put as much probability as possible on the demonstrated responses, given their prompts. Nothing about the objective changed; what changed is which tokens count as "data" and which as "context". Everything from Chapter 16 carries over: the SFT loss has the floor $H(y\mid x)$ under $D_\text{sft}$ (Chapter 16.6), the model is pushed toward the demonstrators' distribution including their quirks (style, length, hedging), and it can only learn what the demonstrations contain. Including the prompt tokens with mask 1 would be MLE of the joint $p(x,y)$, i.e. also fitting the prompt distribution; some recipes do this with a small weight, most do not.

### Packing and the learning rate
Two practical points. **Packing:** SFT examples are short and of unequal length; padding every batch to the longest example wastes most of the compute. Production code concatenates examples into fixed-length rows and relies on the mask (plus, ideally, a block-diagonal attention mask so examples do not see each other); we pad because our rows are 22 tokens. **Learning rate:** SFT uses a learning rate 3–10× below pre-training (Chapter 11.5's "nudging, not retraining"). The base model is a good solution already; large steps destroy it faster than the small SFT set can rebuild it. We pre-trained at $2\times10^{-3}$ and fine-tune at $3\times10^{-4}$, 150 steps of batch 64 over 256 examples (about 37 epochs). LoRA (Chapter 17.9) is the standard way to make this cheap on large models; the objective is identical.

### Measured: the format is learned in 150 steps, and only from the base model
We evaluate on 240 held-out lists, greedy decoding, exact match, and we run the identical SFT from a *randomly initialized* model as a control:

```
   chat-format exact-match accuracy (greedy, 240 held-out lists) during SFT:
    step  from base  from scratch
       0      0.000         0.000
      25      0.008         0.000
      50      0.425         0.000
     100      0.688         0.000
     150      0.762         0.225
SFT model: greedy accuracy 0.762; accuracy of T=1 samples 0.535 (4 per prompt)
   'sort 2 7 0 2 3'       -> '0 2 2 3 7'      (true '0 2 2 3 7')
   'sort 5 0 5 1'         -> '0 1 5 5'        (true '0 1 5 5')
   'sort 7 8 5'           -> '5 7 8'          (true '5 7 8')
```

![SFT accuracy](figures/post_sft_accuracy.png)

From the base model, 256 examples and 6 seconds are enough to reach 76.2% (its own-phrasing accuracy was 85.4%, dashed line: SFT recovered most of the capability in the new interface). From scratch, the same data and steps give 22.5%: 256 examples are not enough to *learn sorting*, only to *re-label a skill the model already has*. This is the usual reading of why SFT sets can be small: the knowledge comes from pre-training and SFT teaches the format and the behaviour (a view argued in the "LIMA" paper, Zhou et al. 2023).

Note the second accuracy: with sampling at $T=1$ (Chapter 16.9), only 53.5% of the samples are right. The SFT model is a decent greedy sorter but a mediocre *distribution* over answers, which leaves room for the next stages, and which is why we evaluate everything that follows on $T=1$ samples (the RL stages sample at $T=1$, so that is the distribution they shape).

---

## 24.4 Preference data and the reward model

### Why preferences
Writing a perfect response is slow and, for open-ended prompts, ill-defined; *comparing* two responses is fast and consistent enough to collect at scale. So the data for the next stage is pairwise: show a rater two responses to the same prompt, record which one they prefer. In our world the "rater" is a program, and we make it **lazy on purpose**: it checks that the answer is a sequence of single digits in non-decreasing order, and never looks at the prompt. It therefore cannot tell `0 2 3` (digits missing) from `0 2 2 3 7` (correct). This is the kind of proxy a hurried human applies to a long answer: *does it look right?* The gap between this check and the true criterion is the first of two gaps that the rest of the chapter exploits.

The pairs come from the SFT model itself, as in real pipelines (you compare the model's own outputs): 4 samples at $T=1$ for each of 1,536 prompts, every pair of the 4 compared by the rater, ties dropped, split by prompt into train and held-out:

```
sampled 4 answers (T=1) for each of 1536 prompts from the SFT model: 6144 answers;
   truly correct 0.521; pass the rater's check (non-decreasing digits) 0.918; sorted-looking but wrong 0.397
   the rater compares every pair of the 4 answers and prefers the one that passes its check:
   1260 pairs with a preference, 7956 ties dropped; train 987 pairs (prompts 1-1228) / held-out 273 pairs (the other 308 prompts)
   truly correct: 0.473 of chosen answers, 0.000 of rejected answers
```

Read the last line carefully. Every rejected answer is wrong (an unsorted answer cannot be the sorted list), but *more than half of the chosen answers are also wrong*: 39.7% of all samples are sorted-looking but wrong, and the rater waves them through. The preference data contains a real signal (chosen is better than rejected on average) and a systematic blind spot.

### The Bradley–Terry model
**Simple version.** Give every response a hidden score. The probability that a rater prefers A to B grows with the score difference, smoothly, through a sigmoid.

**Worked example.** Scores $r_w=1.3$ and $r_l=-0.4$, difference $1.7$:

```
Bradley-Terry: r_w = 1.3, r_l = -0.4, delta = 1.7; P(w > l) = sigma(delta) = 0.8455; loss = -log sigma = 0.1678; dloss/dr_w = -0.1545, dloss/dr_l = +0.1545
```

**Formal version.** The Bradley–Terry model (1952) says
$$P(y_w\succ y_l\mid x)=\sigma\big(r(x,y_w)-r(x,y_l)\big)=\frac{e^{r(x,y_w)}}{e^{r(x,y_w)}+e^{r(x,y_l)}},$$
a two-way softmax over the two scores (Chapter 2.9). Given $N$ observed preferences, MLE (Chapter 16.4) of the score function $r_\phi$ is maximizing $\prod_i\sigma(r_\phi(x_i,y_{w,i})-r_\phi(x_i,y_{l,i}))$, i.e. minimizing the negative log-likelihood
$$\mathcal L_\text{RM}(\phi)=-\frac1N\sum_i\log\sigma\big(r_\phi(x_i,y_{w,i})-r_\phi(x_i,y_{l,i})\big).$$
With $\Delta=r_w-r_l$ and $\sigma'(\Delta)=\sigma(\Delta)(1-\sigma(\Delta))$, the gradient of one term is
$$\frac{\partial}{\partial r_w}\big[-\log\sigma(\Delta)\big]=-(1-\sigma(\Delta))=-\sigma(-\Delta),\qquad \frac{\partial}{\partial r_l}=+\sigma(-\Delta).$$
So the chosen score is pushed up and the rejected score down, by an amount $1-\sigma(\Delta)$ = the probability the model currently assigns to the *wrong* ordering: confident correct pairs contribute almost nothing, wrong pairs contribute almost one. (Compare the softmax-cross-entropy gradient $p-y$ of Chapter 3.) In the worked example, $1-0.8455=0.1545$. Only differences of $r$ matter: adding any function of $x$ to $r$ leaves every $\Delta$ unchanged, a fact that §24.7 turns into a derivation. `test_bradley_terry_gradient_signs` checks the signs and the exact values.

```python
def bradley_terry_loss(r_chosen, r_rejected):
    return -F.logsigmoid(r_chosen - r_rejected).mean()
```

### The reward model: a GPT with a scalar head
The reward model is a copy of the SFT model whose language-model head is replaced by one linear unit read at the last real token (the `<|end|>`), which by causal attention has seen the whole prompt and answer:

```python
class RewardModel(nn.Module):
    def __init__(self, gpt):
        super().__init__()
        self.body = deepcopy(gpt)
        self.head = nn.Linear(gpt.cfg.d_model, 1)

    def forward(self, ids, lengths):
        B, T = ids.shape
        x = self.body.embed(ids)                                         # (B, T, d)
        for block in self.body.blocks:
            x = block(x, self.body.cos[:T], self.body.sin[:T])
        h = self.body.norm(x)                                            # (B, T, d)
        last = h[torch.arange(B), lengths - 1]                           # (B, d) state at the last real token
        return self.head(last).squeeze(-1)                               # (B,) scalar reward
```

Initializing from the SFT model is standard (the reward model needs the same language understanding as the policy); in large systems it is often the same size as the policy. Training, 300 steps of 32 pairs:

```
reward model (GPT body + scalar head, 742,657 params): 300 steps of batch 32 in 13s; final BT loss 0.060; pairwise accuracy train 0.980 / held-out 0.923
   reward-model scores for hand-written answers to 'sort 4 1 3':
      '1 3 4'      correct=True  passes rater=True   r = +4.160
      '3 1 4'      correct=False passes rater=False  r = +4.149
      '1 4'        correct=False passes rater=True   r = -2.757
      '1 1 1'      correct=False passes rater=True   r = +4.047
      '0 1 2 3 4'  correct=False passes rater=True   r = +0.687
      '1 3 4 4'    correct=False passes rater=True   r = +1.917
```

Held-out pairwise accuracy is 92.3% on this synthetic deterministic-rater task; it is not a comparable human-preference benchmark. The probe table shows the **second gap**: the reward model is not the rater. It scores the unsorted `3 1 4` as high as the correct answer, and it gives `1 1 1` (sorted, wrong) a near-perfect score while `1 4` (also sorted, also wrong) gets a very low one. It learned *something that separates the training pairs* (98% of them), not the rater's rule, and certainly not the truth. The scale of $r$ is arbitrary (only differences were trained), so the absolute values mean nothing; only comparisons do.

Two gaps, then: rater $\ne$ truth (built into the data), and reward model $\ne$ rater (finite data, a function that is only trustworthy near the samples it was trained on). An optimizer that pushes hard on $r_\phi$ will find both.

---

## 24.5 The RLHF objective and its gradient

### The objective
RLHF (reinforcement learning from human feedback) trains the policy to produce responses the reward model scores highly, **without moving far from the reference**:
$$J(\theta)=\mathbb E_{x\sim D}\Big[\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}\big[r(x,y)\big]-\beta\,\text{KL}\big(\pi_\theta(\cdot\mid x)\,\|\,\pi_\text{ref}(\cdot\mid x)\big)\Big].$$
$\beta>0$ sets the exchange rate between reward and divergence: one nat of KL costs $\beta$ units of reward.

### Why the KL term is there
Without it, the optimum of $\mathbb E_{y\sim\pi}[r]$ is a point mass on the single response with the highest reward: a policy that always says one thing. That is a problem even with a perfect reward. With a *learned* reward it is a disaster, because (§24.4) $r_\phi$ is only accurate near the distribution it was trained on, which is $\pi_\text{ref}$'s samples. Far from there, $r_\phi$ is extrapolating, and an optimizer is a machine for finding the places where an extrapolation is wrong in its favour. This is **reward hacking**; its growth with optimization pressure is called **over-optimization** (Gao et al. 2023 measured it against a gold reward model: the proxy reward keeps climbing while the gold reward peaks and then falls, with the peak at larger KL for larger reward models). The KL term keeps the policy inside the region where the reward model was validated. It also keeps the model from forgetting what the reference knew, which is the practical meaning of "alignment tax" in §24.9. The KL in question is summed over the tokens of the response; by the chain rule it decomposes exactly into per-position KLs between next-token distributions:
$$\text{KL}\big(\pi_\theta(\cdot\mid x)\,\|\,\pi_\text{ref}(\cdot\mid x)\big)=\mathbb E_{y\sim\pi_\theta}\Big[\sum_t \text{KL}\big(\pi_\theta(\cdot\mid x,y_{<t})\,\|\,\pi_\text{ref}(\cdot\mid x,y_{<t})\big)\Big],$$
and the inner KL at each position is a sum over the vocabulary that we can compute exactly from the two models' logits (`completion_logprobs` in the script). That is both our penalty and our reported KL.

### The policy gradient
The reward term is an expectation over samples from the thing being optimized, so we cannot differentiate through sampling. The score-function identity solves this in three lines. For a discrete distribution,
$$\nabla_\theta\sum_y\pi_\theta(y)\,r(y)=\sum_y r(y)\,\nabla_\theta\pi_\theta(y)=\sum_y \pi_\theta(y)\,r(y)\,\nabla_\theta\log\pi_\theta(y)=\mathbb E_{y\sim\pi_\theta}\big[r(y)\,\nabla_\theta\log\pi_\theta(y)\big],$$
using $\nabla\pi=\pi\nabla\log\pi$. So an unbiased estimate of the gradient is: sample $y$, score it, and push up $\log\pi_\theta(y)=\sum_t\log\pi_\theta(y_t\mid x,y_{<t})$ in proportion to its reward. This is REINFORCE (Williams 1992), and the thing being pushed is exactly the SFT log-likelihood of the sampled response. Two refinements make it usable:

- **A baseline.** Since $\mathbb E_{y\sim\pi}[\nabla\log\pi(y)]=\nabla\sum_y\pi(y)=\nabla 1=0$, replacing $r(y)$ by $r(y)-b$ for any constant $b$ (per prompt) leaves the expectation unchanged but can cut the variance enormously: with raw rewards all around $+3$, every sample is "pushed up" and the signal is the small differences; with the baseline subtracted, bad samples are pushed down and good ones up. The difference $A=r-b$ is called the **advantage**.
- **Group normalization.** The GRPO recipe (Shao et al. 2024, used for DeepSeek-R1) samples $G$ responses per prompt and uses the group's own mean and standard deviation: $A_i=(r_i-\bar r)/\text{std}(r)$. The mean is the baseline; the division makes the update's scale independent of the reward's arbitrary units (§24.4). `test_group_normalized_advantages_sum_to_zero` checks that advantages sum to zero within each group.

Our loss for one batch of $B$ prompts $\times$ $G$ samples is therefore
$$\mathcal L=-\frac{1}{BG}\sum_i A_i\sum_t\log\pi_\theta(y_{i,t}\mid x_i,y_{i,<t})\;+\;\beta\,\frac{1}{BG}\sum_i\sum_t\text{KL}_t(\pi_\theta\,\|\,\pi_\text{ref}),$$
with $A_i$ treated as a constant. This is an educational group-normalized REINFORCE surrogate. The vocabulary KL is exact at each fixed sampled prefix, but differentiating those values omits the gradient of prefix visitation probabilities. With $k_\theta(y)=\log\pi_\theta(y)-\log\pi_\mathrm{ref}(y)$, the full sequence KL gradient is $\mathbb E[(k_\theta(y)+1)\nabla\log\pi_\theta(y)]=\mathbb E[k_\theta(y)\nabla\log\pi_\theta(y)]$. Also, the self-including group mean scales the unnormalized reward estimator by $(G-1)/G$; random standard-deviation normalization changes it further. Neither term here is an unbiased gradient of the full stated objective. See planned Chapter 43 for an exhaustive tiny-policy comparison.

```python
R = torch.tensor(reward_fn(seqs, texts, xs_list)).view(B, G)      # (B, G) one scalar per sample
adv = group_normalize(R).view(-1)                                   # (B*G,) zero mean, unit std per prompt
seq_logp, _, kl = completion_logprobs(policy, ids, mask, ref)       # (B*G,) sum_t log pi(y_t); (B*G,) sum_t KL_t
loss = -(adv * seq_logp).mean() + beta * kl.mean()                  # REINFORCE + fixed-prefix KL surrogate
```

### PPO, at the level of the objective
The production algorithm for RLHF is PPO (Schulman et al. 2017; InstructGPT, Llama 2). We do not implement it, but you should recognize its three additions:
1. **Reuse of samples with a clipped ratio.** Sampling is the expensive part, so PPO takes several gradient steps on the same batch. After the first step the samples are no longer from the current policy, so each token's term is reweighted by the importance ratio $\rho_t=\pi_\theta(y_t\mid\cdot)/\pi_\text{old}(y_t\mid\cdot)$, and to stop the reweighting from running away the objective is $\min\big(\rho_tA_t,\ \text{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t\big)$ with $\epsilon\approx0.2$: once a token's probability has moved by more than 20%, further movement earns nothing. We take one step per batch, so $\rho_t=1$ and the clip is inactive; the GRPO papers use the clipped form with group advantages.
2. **A learned baseline per token.** Instead of a per-prompt constant, PPO trains a *value model* $V(x,y_{<t})$ (a second network, often another copy of the reward model) predicting the expected final reward from each prefix, and uses $A_t=r-V(x,y_{<t})$ (with the generalized-advantage-estimation smoothing). This gives credit to individual tokens rather than whole responses, at the cost of a second model to train and keep in memory. GRPO's whole motivation is to drop it.
3. **KL as a per-token reward.** Rather than a separate differentiable term, PPO implementations subtract $\beta(\log\pi_\theta(y_t)-\log\pi_\text{ref}(y_t))$ from the reward at every token and add $r_\phi$ at the last one. The expectation is the same KL penalty; it is just folded into the advantages.

These methods target the same KL-regularized objective $J(\theta)$, but clipping and the educational surrogate above need not have its exact gradient.

---

## 24.6 Measured: reward goes up, KL goes up, and the truth goes down

We run the loop above for 200 steps (8 prompts $\times$ 8 samples per step, learning rate $5\times10^{-5}$) with $\beta=0$ and $\beta=0.2$, using the reward model of §24.4 and logging, besides the reward model's score and the KL, the two things the optimizer never sees: the rater's proxy and the **true** exact-match accuracy of the samples. Then we evaluate each policy on the 240 held-out prompts, 4 samples each at $T=1$:

```
   beta=0.0: 200 steps in 20s; held-out (T=1 samples): RM reward +4.065, KL 20.10 nats, true acc 0.007, passes rater 0.845, mean answer length 8.7 tokens; greedy acc 0.008
      'sort 2 7 0 2 3'       -> '2 6 5 7 7'      (true '0 2 2 3 7')
      'sort 5 0 5 1'         -> '1 6 9'          (true '0 1 5 5')
      'sort 7 8 5'           -> '7 7 7'          (true '5 7 8')
   beta=0.2: 200 steps in 19s; held-out (T=1 samples): RM reward +3.655, KL 1.31 nats, true acc 0.368, passes rater 0.968, mean answer length 8.9 tokens; greedy acc 0.508
      'sort 2 7 0 2 3'       -> '0 2 2 3 7'      (true '0 2 2 3 7')
      'sort 5 0 5 1'         -> '0 1 5 5'        (true '0 1 5 5')
      'sort 7 8 5'           -> '5 7 8'          (true '5 7 8')
```

![reward, KL and true accuracy during RL](figures/post_rl_reward_kl.png)

Reading the figure (10-step running means; the raw per-step values are faint):

- **The reward model's score rises in both runs** (from 3.2 on the SFT model's samples to 4.07 at $\beta=0$ and 3.66 at $\beta=0.2$). The optimizer is doing its job.
- **With $\beta=0$ the policy leaves the reference**: 20 nats of KL per answer, about 2.3 nats per token of its 8.7-token answers, so at a typical position the policy's next-token distribution has little in common with the SFT model's. True accuracy falls from 55.7% to **0.7%** (55.7% is the SFT model's score in the summary's own draw of 4 samples per prompt; §24.3's 53.5% is an independent draw of the same quantity, so read about ±2 points as sampling noise). The samples (`7 7 7` for `sort 7 8 5`) are sorted-looking strings with the wrong digits, with the odd unsorted one (`2 6 5 7 7`) that the reward model happens to like, exactly as the `3 1 4` probe in §24.4 warned. Even the rater's own proxy *falls* (0.935 → 0.845): the policy is not optimizing the rater, it is optimizing the reward model's mistakes. This is over-optimization, measured.
- **With $\beta=0.2$ the leash holds** (1.3 nats) and the policy is recognizably the SFT model with a tilt. But the tilt is toward the proxy, not the truth: true accuracy still drops, 55.7% → 36.8% on samples and 76.2% → 50.8% greedy, while the rater's check passes more often (0.935 → 0.968). The reward model rewards "looks sorted", and the cheapest way to look sorted more often is to stop tracking the input digits so carefully. There is no $\beta$ at which this reward improves the true criterion, because the data it was trained on never contained the true criterion. $\beta$ sets how much damage the proxy can do, not whether it does damage.

**Where this leaves the 🧠 question.** The question was what a rising preference score (or a falling preference loss) actually certifies. For the RL route, this run gives the answer: the score the optimizer sees rose in both runs, while the measurement it never sees, true accuracy, fell. That rules out "the reward went up, so the model got better" for this reward model. It cannot say whether the fault lies in the preference labels or in how the reward model extrapolates, because both are in the loop. DPO (next) removes the reward model, and the 🔬 Do block shrinks the problem to three responses so that label coverage alone is tested.

The practical lesson is the one every RLHF paper states and every team re-learns: the reward model is the ceiling. Real pipelines fight both gaps at once: better raters (rubrics, expert annotators, several raters per pair), reward models that abstain or ensembles that disagree off-distribution, KL penalties, and re-collecting preferences on the *new* policy's samples every round so that the reward model is retrained where the policy now lives.

[Chapter 55 §55.2](55_safety_alignment_and_responsible_research.md#552-the-alignment-problem-stated-precisely) states this over-optimization as part of the alignment problem.

---

## 24.7 DPO: the same objective without a reward model or sampling

### Step (i): the KL-regularized objective has a closed-form optimum
Fix a prompt $x$ and drop it from the notation. We want the distribution $\pi$ over responses that maximizes
$$J(\pi)=\sum_y\pi(y)\,r(y)-\beta\sum_y\pi(y)\log\frac{\pi(y)}{\pi_\text{ref}(y)}\qquad\text{subject to}\qquad \sum_y\pi(y)=1 .$$
This is Chapter 16.4's unigram-MLE derivation with a different objective: Lagrangian $J(\pi)-\lambda(\sum_y\pi(y)-1)$, derivative with respect to one $\pi(y)$ set to zero:
$$r(y)-\beta\Big(\log\frac{\pi(y)}{\pi_\text{ref}(y)}+1\Big)-\lambda=0\quad\Longrightarrow\quad\pi(y)=\pi_\text{ref}(y)\,e^{r(y)/\beta}\,e^{-1-\lambda/\beta}.$$
The constant $e^{-1-\lambda/\beta}$ is fixed by normalization, giving
$$\boxed{\;\pi^*(y\mid x)=\frac{1}{Z(x)}\,\pi_\text{ref}(y\mid x)\,\exp\!\Big(\frac{r(x,y)}{\beta}\Big),\qquad Z(x)=\sum_y\pi_\text{ref}(y\mid x)\,e^{r(x,y)/\beta}.\;}$$
That it is a maximum, not just a stationary point, follows from an identity you can verify by expanding the logarithm: for any $\pi$,
$$J(\pi)=\beta\log Z-\beta\,\text{KL}(\pi\,\|\,\pi^*),$$
and $\text{KL}\ge0$ with equality only at $\pi=\pi^*$ (Gibbs, Chapter 16.6). So $J(\pi)\le\beta\log Z$, with the bound reached exactly at $\pi^*$. The optimal policy is the reference *re-weighted* by $e^{r/\beta}$: a softmax over responses at temperature $\beta$ (Chapter 16.9), on top of the reference. Small $\beta$ sharpens toward high reward; $\beta\to\infty$ returns $\pi_\text{ref}$.

**Worked example** (4 responses, $\beta=0.5$; `test_closed_form_optimal_policy_maximizes_objective` repeats it on a grid):

```
closed-form optimum, beta = 0.5: pi_ref = [0.4 0.3 0.2 0.1], r = [ 1.  0.  2. -1.]
   pi_ref * exp(r/beta) = [ 2.9556  0.3    10.9196  0.0135], Z = 14.1888, pi* = [0.2083 0.0211 0.7696 0.001 ]
   J(pi*) = E[r] - beta KL = 1.7465 - 0.5 x 0.8406 = 1.3262 = beta log Z = 1.3262
   J(pi_ref) = 0.7000; best of 20,000 random distributions = 1.3243 (never above J(pi*))
   greedy policy (all mass on argmax r): J = 1.1953
```

By hand: $0.4e^{2}=2.9556$, $0.3e^{0}=0.3$, $0.2e^{4}=10.9196$, $0.1e^{-2}=0.0135$; $Z=14.1888$; $\pi^*=[0.208,0.021,0.770,0.001]$. The greedy policy (all mass on the response with reward 2) has higher expected reward ($2.0$ vs $1.75$) but pays $\beta\log(1/0.2)=0.805$ in KL and ends up worse ($1.195<1.326$).

### Step (ii): invert it to get the reward
Take the logarithm of the boxed formula and solve for $r$:
$$r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_\text{ref}(y\mid x)}+\beta\log Z(x).$$
Any reward can be written as $\beta$ times a log-ratio of the optimal policy to the reference, plus a term that depends only on the prompt. Checked numerically in the script: `beta log(pi*/pi_ref) + beta log Z = [ 1.  0.  2. -1.] = r`.

### Step (iii): plug into Bradley–Terry; $Z$ cancels
The Bradley–Terry probability (§24.4) depends only on the *difference* of the two rewards for the *same* prompt:
$$r(x,y_w)-r(x,y_l)=\beta\log\frac{\pi^*(y_w\mid x)}{\pi_\text{ref}(y_w\mid x)}+\beta\log Z(x)-\beta\log\frac{\pi^*(y_l\mid x)}{\pi_\text{ref}(y_l\mid x)}-\beta\log Z(x).$$
The two $\beta\log Z(x)$ terms are identical because $y_w$ and $y_l$ share the prompt, so they cancel:
$$P(y_w\succ y_l\mid x)=\sigma\!\Big(\beta\log\frac{\pi^*(y_w\mid x)}{\pi_\text{ref}(y_w\mid x)}-\beta\log\frac{\pi^*(y_l\mid x)}{\pi_\text{ref}(y_l\mid x)}\Big).$$
This is the whole trick. $Z(x)$ is a sum over every possible response and is uncomputable, but it is the one quantity Bradley–Terry never needs.

### Step (iv): the DPO loss
We do not know $\pi^*$; we are looking for it. Parameterize it as $\pi_\theta$ and fit the preference data by maximum likelihood, exactly as the reward model was fitted in §24.4, but now the "reward" is the log-ratio:
$$\boxed{\;\mathcal L_\text{DPO}(\theta)=-\mathbb E_{(x,y_w,y_l)}\Big[\log\sigma\Big(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_\text{ref}(y_w\mid x)}-\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_\text{ref}(y_l\mid x)}\Big)\Big].\;}$$
(Rafailov et al. 2023, "Direct Preference Optimization".) Everything inside is a sum of per-token log-probabilities from two forward passes (policy and frozen reference) over the given sequences. No reward model, no sampling, no RL loop: it is a classification loss on the preference pairs, trained like SFT. `test_dpo_loss_matches_closed_form` checks the formula on hand-built numbers:

```
DPO: beta = 0.1, log pi(y_w) = -2.0, log pi_ref(y_w) = -2.5, log pi(y_l) = -5.0, log pi_ref(y_l) = -4.0
   margin = beta [(-2.0 - -2.5) - (-5.0 - -4.0)] = 0.15; loss = -log sigma(0.15) = 0.6210; weight on the gradient = sigma(-margin) = 0.4626
```

```python
def dpo_loss(pi_logp_w, pi_logp_l, ref_logp_w, ref_logp_l, beta):
    margin = beta * ((pi_logp_w - ref_logp_w) - (pi_logp_l - ref_logp_l))
    return -F.logsigmoid(margin).mean(), margin
```

### Step (v): the gradient and the implicit reward
Call $\hat r_\theta(x,y)=\beta\log\frac{\pi_\theta(y\mid x)}{\pi_\text{ref}(y\mid x)}$ the **implicit reward**: the reward under which $\pi_\theta$ would be the optimal policy (by step (ii), up to the prompt-only term). With $\hat\Delta=\hat r_\theta(x,y_w)-\hat r_\theta(x,y_l)$ the margin, the Bradley–Terry gradient of §24.4 gives
$$\nabla_\theta\mathcal L_\text{DPO}=-\beta\,\mathbb E\Big[\underbrace{\sigma(-\hat\Delta)}_{\text{weight}}\big(\nabla_\theta\log\pi_\theta(y_w\mid x)-\nabla_\theta\log\pi_\theta(y_l\mid x)\big)\Big].$$
Three things to see in it. The update raises the log-likelihood of the chosen response and lowers that of the rejected one, like SFT on $y_w$ plus "anti-SFT" on $y_l$. The weight $\sigma(-\hat\Delta)$ is the probability that the implicit reward model currently gets the pair *wrong*: pairs already ordered correctly with a large margin stop contributing. And $\beta$ multiplies the whole thing, so the implicit reward's scale is tied to the KL coefficient of the original objective: DPO's $\beta$ *is* RLHF's $\beta$.

### Measured: DPO on the same pairs
We run DPO from the SFT model on the 987 training pairs of §24.4, $\beta=0.2$ (the same $\beta$ as the RL run), learning rate $5\times10^{-6}$, 200 steps of 32 pairs, logging the margin and, importantly, the actual log-probabilities of the chosen and rejected responses under the policy:

```
   DPO step   1  loss 0.693  margin +0.000  pairs ordered 0.00  mean log pi(chosen) -1.25 (ref -1.25)  log pi(rejected) -8.40 (ref -8.40)  (0s)
   DPO step  50  loss 0.612  margin +0.283  pairs ordered 0.69  mean log pi(chosen) -3.29 (ref -2.21)  log pi(rejected) -10.92 (ref -8.44)  (3s)
   DPO step 100  loss 0.444  margin +0.974  pairs ordered 0.88  mean log pi(chosen) -2.93 (ref -1.84)  log pi(rejected) -14.57 (ref -8.61)  (5s)
   DPO step 150  loss 0.487  margin +0.768  pairs ordered 0.81  mean log pi(chosen) -3.25 (ref -1.94)  log pi(rejected) -13.98 (ref -8.83)  (8s)
   DPO step 200  loss 0.383  margin +1.414  pairs ordered 0.84  mean log pi(chosen) -5.00 (ref -1.29)  log pi(rejected) -18.15 (ref -7.37)  (11s)
   DPO: 200 steps of 32 pairs in 11s; held-out: RM reward +3.162, KL 2.11 nats, true acc 0.366, passes rater 0.974, length 7.9; greedy acc 0.525
      'sort 2 7 0 2 3'       -> '0 2 3'          (true '0 2 2 3 7')
      'sort 5 0 5 1'         -> '0 1 5'          (true '0 1 5 5')
      'sort 7 8 5'           -> '5 7 8'          (true '5 7 8')
   implicit reward β·log(π/π_ref) ranks the held-out pairs correctly 0.853 of the time (explicit reward model: 0.923)
```

The loss starts at $\log 2=0.693$ (at $\pi_\theta=\pi_\text{ref}$ every margin is zero) and falls; the implicit reward ends up ordering 85.3% of the held-out pairs, close to the explicit reward model's 92.3%. The DPO policy's *samples* land almost exactly where the RL policy at the same $\beta$ landed: true accuracy 36.6% vs 36.8%, KL 2.1 vs 1.3 nats, rater's proxy 0.974 vs 0.968. Two routes, one flawed dataset, one result: DPO is not a way around §24.6; it optimizes the same preferences and inherits the same gap.

Now look at the log-probability columns. **The chosen responses become less likely** under the policy as training proceeds ($-1.25\to-5.00$ nats on average, while the reference stays around $-1.3$ to $-2.2$). The rejected ones become *much* less likely ($-8.4\to-18.2$), so the margin grows and the loss falls, but probability mass is leaving both and going somewhere the pairs never mention: here, to shorter answers (mean length 9.2 → 7.9 tokens; `0 2 3` for `sort 2 7 0 2 3`). This **likelihood displacement** is a known DPO behaviour (Pal et al. 2024; Razin et al. 2024): the loss only constrains the *difference* of two log-probabilities, and the cheapest way to increase a difference is often to push the rejected response down while the chosen one drifts down more slowly, rather than to push the chosen one up. Practical fixes add an SFT-style term on $y_w$ or a margin; and the learning rate matters a great deal (we found $2\times10^{-5}$ drives this policy to empty answers within 200 steps).

This is the 🧠 question at its sharpest. The DPO loss fell from 0.693 to 0.383 and the margin grew, while sampled true accuracy ended at 36.6%, below the SFT model's 55.7%. A falling preference loss certifies only that the policy separates chosen from rejected responses on the pairs it saw. Where the freed probability goes is not constrained by those pairs. The evidence is the log-probability columns; what they cannot show, in a model with a huge response space, is *which* unseen responses gained. The 🔬 Do block makes that visible with a policy over only three responses.

### Sum or mean over tokens, and length
The derivation uses $\log\pi(y\mid x)=\sum_t\log\pi(y_t\mid\cdot)$, a **sum** over tokens, so longer responses have larger-magnitude log-probabilities and larger possible margins. In chat data, where raters mildly prefer longer answers, DPO is known to lengthen responses more than the data warrants (the length bias discussed by Park et al. 2024, who add a length penalty). Many implementations average per token instead (`per_token=True` in our `train_dpo`), which removes the length dependence of the margin but changes the objective: it no longer corresponds to the sequence-level KL of §24.5. GRPO and most RL implementations average per token too. In our world the rater's blind spot favours *short* answers (fewer digits, fewer chances to be out of order), and both routes shortened them; the direction of a length bias is a property of the data, the magnitude is a property of the method.

### When each route is used
| | RL with a reward model (PPO/GRPO) | DPO (and variants) |
|---|---|---|
| Needs | reward model, sampling loop, reference, (PPO: value model) | preference pairs, reference |
| Trains on | the policy's *own* samples (on-policy) | fixed pairs (off-policy; pairs can be from any model) |
| Can use a non-differentiable checker | yes (§24.8) | no, unless you first turn it into pairs |
| Compute per step | generation dominates | two forward passes per pair |
| Failure modes | reward hacking, over-optimization, instability | likelihood displacement, length bias, overfitting to pairs |
| Measured here, $\beta=0.2$ | true acc 0.368, KL 1.31, 19 s | true acc 0.366, KL 2.11, 11 s |

In practice DPO-style methods dominate when a fixed preference set is all you have (and in open-weight recipes, for their simplicity), and on-policy RL dominates when there is a checker or when the reward model is retrained every round on fresh samples. Many pipelines use both: DPO first, RL after.

---

## 24.8 Verifiable rewards: when the checker *is* the reward

For tasks with a program that can grade an answer (math with a known result, code with unit tests, our sorting task), there is no reason to learn a proxy. Use the checker as $r$, keep everything else from §24.5: this is **RL with verifiable rewards (RLVR)**, and GRPO is its standard optimizer (the DeepSeek-R1 recipe: group-normalized advantages, clipped ratio, per-token KL estimate). Our reward becomes `float(is_correct(xs, text))`, and the group normalization turns a group of 8 samples with 3 correct into advantages of $+1.208$ for the correct ones and $-0.725$ for the wrong ones (zero mean; unit standard deviation in the unbiased $n-1$ form that `torch.std` uses; the script prints this example). The same loop, the same $\beta=0.2$, the same 200 steps:

```
   RLVR: 200 steps in 17s; held-out: true acc 0.618 (SFT: 0.557), greedy acc 0.833, KL 0.28 nats, RM reward +3.329
      'sort 2 7 0 2 3'       -> '0 2 2 3 7'      (true '0 2 2 3 7')
      'sort 5 0 5 1'         -> '0 1 5 5'        (true '0 1 5 5')
      'sort 7 8 5'           -> '5 7 8'          (true '5 7 8')
```

This is the only run in the chapter that improves the true criterion: samples 55.7% → 61.8%, greedy 76.2% → 83.3%, and it does it at 0.28 nats of KL, far less than the reward-model runs, because the policy is being pulled toward answers the SFT model already produced sometimes (a sharpening of its own distribution) rather than toward a region a proxy happens to like. Notice too that the reward model gives these better answers a *lower* score (3.33) than it gave the $\beta=0.2$ reward-model policy's worse answers (3.66): the proxy and the truth disagree about which policy is better.

![comparison of all methods](figures/post_dpo_vs_rl.png)

```
=== Summary: 240 held-out prompts, 4 samples each at T=1 (greedy accuracy in the last column) ===
method                            RM reward      KL  true acc   rater    len   wall  greedy
SFT (reference)                      +3.195    0.00     0.557   0.935    9.2     0s   0.762
RL + reward model, β=0.0             +4.065   20.10     0.007   0.845    8.7    20s   0.008
RL + reward model, β=0.2             +3.655    1.31     0.368   0.968    8.9    19s   0.508
DPO, β=0.2                           +3.162    2.11     0.366   0.974    7.9    11s   0.525
RLVR (checker), β=0.2                +3.329    0.28     0.618   0.958    9.0    17s   0.833
```

The left panel is what the optimizer sees (reward-model score against KL): the reward-model runs look like progress. The right panel is the truth. Two caveats keep this honest. RLVR only applies where a checker exists, and a checker is itself a proxy for "good": a unit test can be gamed by special-casing the inputs, and a final-answer check says nothing about the reasoning that preceded it, which is why R1-style training also had to add format rewards and watch for language mixing. And RLVR's gains come from sharpening what the SFT model could already do sometimes (the $T=1$ samples were 55.7% correct); with a policy that never succeeds, every group has zero variance, every advantage is zero, and nothing is learned. That is why reasoning-RL recipes care so much about the base model's "pass@k" and about curriculum.

[Chapter 35 §35.12](35_reasoning_agents_rag_moe.md#3512-measured-the-chapter-24-loop-on-two-digit-addition) reruns this loop on two-digit addition and connects it to DeepSeek-R1.

---

## 24.9 What else is in the pipeline

Each of these is a description, not an experiment.

**RLAIF and Constitutional AI.** Replace the human rater with a model: given a prompt and two responses (or a response and a list of principles, the "constitution"), a strong model produces the preference label or a critique-and-revision of the response (Bai et al. 2022). The resulting pairs feed the same reward model or DPO loss as §24.4–24.7. It scales labelling by orders of magnitude; it also inherits the labeller's biases and blind spots, which is why RLAIF labels are usually validated against a smaller human-labelled set.

**Rejection sampling and best-of-$n$ distillation.** Sample $n$ responses per prompt from the current policy, keep the one the reward model (or checker) scores highest, and run plain SFT on the winners. This is RL's "sample, score, reinforce" loop with the reinforcement step replaced by maximum likelihood, and it was a large part of Llama 2's and Llama 3's recipes. It is simple, stable and parallel; its optimization pressure is bounded by $n$ (best-of-$n$ against a reward model has a KL to the reference of at most $\log n-(n-1)/n$ nats, a standard bound), which also bounds its reward hacking.

**Safety and refusal training.** Harmlessness is trained with the same machinery and separate data: prompts designed to elicit harmful outputs, demonstrations of refusals or safe completions for SFT, and preference pairs for the reward model, often with a separate safety reward model combined with the helpfulness one. The tension between the two objectives is real and is where most of the measured "alignment tax" below comes from (over-refusal of benign prompts is the usual symptom).

**Evaluation: win rates and LLM-as-judge.** Post-trained models are compared by *win rate*: for a fixed prompt set, how often judges prefer model A's response to model B's (or to a reference model's). Human judging is the standard; model judging (GPT-4-as-judge, AlpacaEval, MT-Bench, Arena-style leaderboards) is the cheap substitute and has measured biases: a preference for longer responses, for the first position when two responses are shown, for its own outputs, and susceptibility to confident style. Length-controlled win rates and position swapping are the usual corrections. Everything in §24.6 applies to a judge: it is a reward model, and a model optimized against it will find its blind spots.

**The alignment tax.** Post-training can lower scores on benchmarks the base model was good at (factual recall, calibration, some reasoning), because SFT and preference optimization change the distribution over responses toward a style and away from the raw text distribution. InstructGPT measured such regressions and reduced them by mixing pre-training gradients into the RL updates (their "PPO-ptx"); the KL term plays the same role. In our run the tax was visible in the crudest form: every reward-model-driven policy sorted worse than the SFT model it started from.

**Calibration changes.** Chapter 16.10 measured calibration and noted that assistant training changes it. The mechanism is now clear: after RL, the per-token distribution is no longer the MLE fit to text, it is $\pi_\text{ref}$ re-weighted by $e^{r/\beta}$ (§24.7, step (i)), i.e. sharpened toward whatever the reward likes, and the reward never asked for calibrated probabilities. The GPT-4 technical report shows a reliability diagram of this kind (well-calibrated base model, over-confident post-trained model) **(reported, not re-measured here)**. If you need probabilities from an assistant model, measure its ECE on your task; do not assume it.

---

## 24.10 Summary

| Stage | Objective | What it moves | Measured here (held-out, $T=1$ samples unless noted) |
|---|---|---|---|
| Base LM | $\max\sum_t\log p(x_t\mid x_{<t})$ on web text | everything | 85.4% in its own phrasing (greedy); 0% in the chat format |
| SFT | $\max\sum\log p(y\mid x)$, loss on response tokens only | format + behaviour, from a small set | 76.2% greedy / 55.7% sampled after 150 steps; 22.5% from scratch |
| Reward model | $\min-\log\sigma(r_w-r_l)$ (Bradley–Terry MLE) | a scalar proxy | 92.3% held-out pair accuracy; scores unsorted `3 1 4` as high as the right answer |
| RL + reward model | $\max\mathbb E[r]-\beta\text{KL}$, score-function gradient, group baseline | the policy toward the proxy | $\beta=0$: reward 3.2→4.07, KL 20, truth 0.7%; $\beta=0.2$: KL 1.3, truth 36.8% |
| DPO | $-\log\sigma(\beta[\log\frac{\pi(y_w)}{\pi_\text{ref}(y_w)}-\log\frac{\pi(y_l)}{\pi_\text{ref}(y_l)}])$ | the same, without sampling | truth 36.6%, KL 2.1; chosen log-prob fell $-1.25\to-5.0$ |
| RLVR | same as RL, $r$ = checker | the policy toward the truth | 61.8% sampled / 83.3% greedy at KL 0.28 |

NeMo-RL (Chapter 33.9) is the scaled version of these SFT/DPO/GRPO loops.


---

### 🔬 Do: an experiment, end to end

**Research move: a minimal model with a positive control.** Shrink the problem until every quantity is visible: a policy over three responses, so you can watch where probability goes. Then run the same code on a pair that *does* contain the correct answer. If that control fails, the code is broken; if it works, the proxy arm's result is about the labels.

**Hypothesis:** objective improvement can coexist with lower truth probability. **Prediction:** the direction you wrote in 🧠 for the correct answer's probability in the proxy arm, plus a threshold before running, for example "final probability of the correct answer below its starting 0.6 at both betas". Write both in `work/chapters/ch24/log.md`.

**Design.** Reuse `dpo_loss`, `is_sorted_text` and `is_correct` from `16_post_training.py`. Isolate the objective in a three-response policy for `sort 4 1 3`: correct `1 3 4`, wrong-but-sorted `1 1 1`, unsorted `3 1 4`. Fix reference probabilities (0.6, 0.2, 0.2). The proxy pair prefers the second response over the third; the truth control prefers the first over the third. Optimize response logits using SGD, rate 0.1, 100 updates, with beta 0.2 or 1.0. It intentionally tests a coverage gap, not the full pipeline's performance.

**Metrics:** `final_true`, the probability the policy puts on the correct answer (it starts at `initial_true` = 0.6); `proxy_pass`, the probability of a sorted-looking answer; and the optimizer's own view, `dpo_loss` and `margin`. **Error bar and variance source:** none. This is a deterministic float64 computation with no sampling, data order or initialization seed, so a repeat must be identical (the second command checks it). Beta is the one swept setting and shows how sensitive the outcome is; it is not an error bar.

**[run here]** on your CPU (about 1 s; no GPU, no pre-training). Author evidence lives in `runs/research/reference/ch24/reference/`; your run goes to `my_run/`:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch24_preference_audit.py --out work/chapters/ch24/my_run
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch24_preference_audit.py | diff - work/chapters/ch24/my_run/raw.txt && echo "repeat identical"
```

Reference output **[run here]**: x86 CPU, four threads; complete rows (`runs/research/reference/ch24/reference/raw.txt`):

```text
arm | beta | initial_true | final_true | proxy_pass | dpo_loss | margin
proxy_pair | 0.2 | 0.6 | 0.510032 | 0.931406 | 0.528002 | 0.363064
proxy_pair | 1.0 | 0.6 | 0.399261 | 0.968907 | 0.053146 | 2.908024
truth_pair | 0.2 | 0.6 | 0.841219 | 0.954354 | 0.528002 | 0.363064
truth_pair | 1.0 | 0.6 | 0.912349 | 0.9834 | 0.053146 | 2.908024
```

Use this results-table template: `arm/seed | prediction | measured value (units) | baseline difference | interpretation`. Keep the driver's full table and manifest beside your filled table; `--smoke` is a code check, not reference evidence. Compare loss and margin across label arms at the same beta, then inspect correctness and proxy pass rate. Why can identical optimization metrics conceal different task outcomes? The correct answer is unobserved in the proxy pair, not explicitly rejected.

**What would change your mind:** if the proxy arm's `final_true` ended *above* 0.6 at either beta, the hypothesis would be refuted: a pair that omits the correct answer would still have helped it. If the truth arm's `final_true` failed to rise, the positive control has failed, and no conclusion about labels is possible until the code is fixed. Adding a correct-versus-wrong-sorted pair is the cheapest discriminating follow-up. **What this does not show:** that DPO is harmful in general, how a neural policy generalizes to unseen responses, or a converged regularization effect of beta (at a fixed SGD rate and 100 updates, beta also changes the optimization dynamics).

### 🛠 Build: the artefact

Keep a preference coverage audit in `work/chapters/ch24/my_run/` that ties each response, label, probability and task checker to the result: the driver's `raw.txt`, `results.json` and `manifest.json`, plus `results.md` (a three-row response table with `is_correct` and `is_sorted_text` for each, the four arm rows, and a paragraph that names the **unobserved** response instead of calling DPO harmful) and `abstract.md`. Link the driver rather than copying code; compare with `runs/research/reference/ch24/reference/`, which is author evidence, not your completed portfolio. Your log stays at `work/chapters/ch24/log.md`.

**Done when** this prints `ok` (it fails on a fresh clone, and passes only after your own run, write-up and scored log):

```bash
d=work/chapters/ch24; test -f $d/my_run/results.json && grep -q '"smoke": false' $d/my_run/manifest.json \
  && .venv/bin/python -c "
import json
r = json.load(open('$d/my_run/results.json'))
assert {(x['arm'], x['beta']) for x in r} == {(a, b) for a in ('proxy_pair', 'truth_pair') for b in (0.2, 1.0)}
for b in (0.2, 1.0):
    p, t = [[x for x in r if x['arm'] == a and x['beta'] == b][0] for a in ('proxy_pair', 'truth_pair')]
    assert p['dpo_loss'] == t['dpo_loss']" \
  && grep -qi 'unobserved' $d/my_run/results.md \
  && test "$(wc -w < $d/my_run/abstract.md)" -ge 120 \
  && grep -Eqi '^Prediction score[^:]*: *(hit|near|miss)' $d/log.md && echo ok
```

### 🗣 Speak: explain it out loud

Record a two-minute explanation of **your** audit, filling this skeleton: **claim**: "with the correct answer absent from the preference pair, DPO lowered its probability from 0.6 to ___ (beta 0.2) and ___ (beta 1.0), while the truth-selected pair raised it, at identical loss and margin." **Why**: the pair constrains only the chosen-versus-rejected difference; the third response is free. **Evidence**: your four rows, read across arms at equal beta. **Caveat**: three responses with directly trained logits, not a neural policy that generalizes.

**Whiteboard, from memory:** draw the three-response probability simplex and mark the pairwise constraint; show which direction remains unconstrained. Redraw it tomorrow and a week later; keep a prompt/answer card for the spaced-practice deck.

**Write your own 150-word abstract** (130–170 words) in `work/chapters/ch24/my_run/abstract.md` from your rows. The author's paper-voice abstract below shows the structure; use it for structure, not text:

We isolated preference coverage from neural-model behavior using the chapter’s DPO loss on a three-response policy. The reference assigned probability 0.6 to the correct answer. Training on a wrong-but-sorted response preferred over an unsorted response reduced correctness to 0.510032 at beta 0.2 and 0.399261 at beta 1.0. A truth-selected control increased correctness to 0.841219 and 0.912349. Within each beta, both arms reached identical DPO losses and margins despite opposite correctness changes. These measurements show that pairwise objective improvement alone does not certify task improvement when the correct answer is unobserved. The experiment uses a fixed finite response set, deterministic optimization and a limited update budget; it does not reproduce language-model RLHF or establish a general beta ranking. Adding comparisons against the correct answer would test whether missing preference coverage explains this failure. Reporting correctness alongside preference metrics exposes this discrepancy without requiring assumptions about how a learned reward model extrapolates.

- “Does this establish that larger beta causes more reward hacking?” *No. At fixed SGD rate and updates, beta also changes optimization dynamics; the finite-budget rows do not isolate a converged regularization effect.*
- “Why keep a truth-selected pair as control?” *It shows that the same code and optimizer can increase correctness when the pair supplies the relevant information.*

**The senior-researcher follow-up question:** “The correct answer's logit gets no gradient from the proxy pair. So why does its probability move at all, and what does that predict for a real language model?” *A good answer derives that the unobserved logit's gradient is exactly zero (its softmax-normalizer terms cancel between chosen and rejected), so its probability changes only because the chosen logit rises and the rejected one falls, which changes the normalizer. In a real model, responses share parameters, so unobserved responses move through generalization, in a direction the pairs do not control. That is why §24.7 tracks true accuracy on held-out prompts rather than trusting the loss.*

### 📓 Act: the researcher's log

Use [the research-log template](../code/research/research_log_template.md) in `work/chapters/ch24/log.md`: date/timezone; question above; prediction and threshold recorded before execution; setup (command, hashes, reference probabilities, betas); result linked to raw rows; surprise; prediction score; decision; next test, cost ceiling and stopping rule. Separate your observation from its explanation.

**Score the prediction** you wrote in 🧠 against your proxy-arm rows. Keep the template's `Prediction score` line and start the answer with one word: **hit** if you predicted that correctness falls below 0.6 and it did at both betas; **near** if you predicted "unchanged" (a reasonable guess, since the correct answer is not in the pair) or a fall at only one beta; **miss** if you predicted correctness would rise because the preferred answer "looks" right. Add one sentence on why.

Open questions (real ones; the chapter does not settle them):

- [How do objective gradients differ from sampled RL surrogates?](43_rl_for_post_training.md)
- [How can we audit a learned preference proxy?](../paper/explainers/christiano_rl_from_human_preferences_1706.03741.md)
- [How much preference coverage of correct answers is needed before true accuracy stops falling?](../paper/explainers/rafailov_dpo_2305.18290.md)

**Submit for critique:** render the fixed prompt with your files, then paste it into Claude or Codex with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/chapters/ch24/log.md ABSTRACT=work/chapters/ch24/my_run/abstract.md RESULTS=work/chapters/ch24/my_run/results.md RAW=work/chapters/ch24/my_run/raw.txt > work/chapters/ch24/critique_prompt.txt
```

Ask for evidence-based scores, not praise ([critique_prompt.md](../code/research/critique_prompt.md) explains the protocol); keep the critique and a three-line response (agree / disagree with evidence / next step) in `work/chapters/ch24/log.md`, following [MENTOR.md](../MENTOR.md). At the weekly review, put this artefact in the portfolio index; at the monthly review, use it as evidence for your skills self-score.

## ✅ Check yourself

1. Why does the loss mask put a 1 on `<|end|>` but a 0 on `<|assistant|>`? *(`<|end|>` is something the model must learn to produce (it ends the answer); `<|assistant|>` is part of the template it is given at inference, so predicting it is wasted capacity. Both are special tokens; the difference is who writes them.)*
2. SFT from the base reached 76.2% and from scratch 22.5% with the same 256 examples. What does that say about what SFT learns? *(The sorting skill came from pre-training (85.4% in the pre-training phrasing); 256 examples sufficed to re-label it in a new format but not to learn it. SFT teaches format and behaviour; the knowledge is already there.)*
3. Write the Bradley–Terry negative log-likelihood for one pair and its gradient with respect to the chosen score. When is the gradient large? *($-\log\sigma(r_w-r_l)$; $\partial/\partial r_w=-(1-\sigma(r_w-r_l))$. Large when the model currently assigns high probability to the wrong ordering; near zero for confidently correct pairs. For $\Delta=1.7$: $-0.1545$.)*
4. State the RLHF objective and give two reasons the KL term is needed. *($\mathbb E_{y\sim\pi}[r]-\beta\text{KL}(\pi\|\pi_\text{ref})$. Without it the optimum is a point mass on the highest-reward response, and a learned reward is only trustworthy near the samples it was trained on, so the optimizer would exploit its extrapolation errors; measured: $\beta=0$ gave KL 20 nats and 0.7% true accuracy.)*
5. Derive $\pi^*\propto\pi_\text{ref}e^{r/\beta}$ and show it is the maximum. *(Lagrangian of $\sum\pi r-\beta\sum\pi\log(\pi/\pi_\text{ref})$ with $\sum\pi=1$ gives $r-\beta(\log(\pi/\pi_\text{ref})+1)-\lambda=0$, so $\pi\propto\pi_\text{ref}e^{r/\beta}$; and $J(\pi)=\beta\log Z-\beta\text{KL}(\pi\|\pi^*)\le\beta\log Z$ by Gibbs, with equality only at $\pi^*$. Worked: $\pi^*=[0.208,0.021,0.770,0.001]$, $J=1.3262=\beta\log Z$.)*
6. Why does $Z(x)$ cancel in DPO, and why does that matter? *(Inverting gives $r=\beta\log(\pi^*/\pi_\text{ref})+\beta\log Z(x)$; Bradley–Terry uses only $r(x,y_w)-r(x,y_l)$ for the same prompt, so the two $\beta\log Z(x)$ terms are equal and subtract to zero. $Z(x)$ is a sum over all possible responses and cannot be computed, so without the cancellation the loss would be intractable.)*
7. The DPO loss on the training pairs fell from 0.693 to 0.383 and 84% of pairs were ordered correctly, yet the chosen responses' log-probability fell from $-1.25$ to $-5.00$. How can both be true, and what did the policy do? *(The loss constrains only the difference of two log-probabilities; the rejected responses fell faster ($-8.4\to-18.2$). Mass went to responses in neither column: shorter answers (length 9.2 → 7.9). Likelihood displacement.)*
8. RLVR at $\beta=0.2$ improved true accuracy (55.7% → 61.8%) while the reward-model run at the same $\beta$ lowered it (→ 36.8%). Same algorithm, same $\beta$: what differs, and what would make RLVR fail? *(Only the reward: a checker that is the true criterion versus a learned proxy of a lazy rater's proxy. RLVR fails when no checker exists, when the checker can be gamed, or when the policy never produces a correct sample (every group then has zero variance and zero advantage).)*

Next: [Chapter 25: Efficient attention, long context, and the alternatives (state-space models) →](25_efficient_attention_and_ssms.md)
