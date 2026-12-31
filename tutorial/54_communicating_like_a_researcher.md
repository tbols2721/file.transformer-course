# Chapter 54: Thinking and communicating like a researcher: claims, explanations, talks, discussions

> **Level:** 301–401. Assumes Chapters 34 and 36 (the results this chapter talks about); best read after Chapters 47–53.
> **Goal:** State a result as a precise, honestly hedged claim; explain it at three lengths to four listeners; derive core formulas out loud; hold your own in a research discussion; ask good questions; write paragraphs, captions, limitations and review responses researchers trust; give a 10-minute talk; and run a 6-week plan that makes this a habit. You also get the critique protocol every 📓 Act block uses.
> **Code:** `code/research/claim_tools.py` (abstract extraction, claim linter), `code/research/ch54_numbers.py` (every number here, recomputed from raw logs), `code/research/render_template.py`, `code/research/test_research_54.py`; templates `critique_prompt.md`, `rubric.md`, `rubrics.md`, `review_response_template.md`, `talk_outline_template.md`, `communication_plan.md` in `code/research/`.

---

You have spent fifty-odd chapters learning to build and measure. This chapter is the other half of the job: the half that decides whether anyone believes, uses or builds on what you measured. I will coach you the way a senior colleague coaches a new hire: specifically, with your own numbers, and without pretending a vague sentence is fine because it is short.

The premise: **research is a conversation conducted in claims.** A claim is a sentence that could be wrong: it says what was measured, under which conditions, compared with what, and how sure you are. Talks, papers, discussions, reviews and cold emails are containers for claims. A precise claim makes the container easy to build; no container saves a vague one.

Two real, slightly messy results carry the chapter: the **DDP weak-scaling run on 4×L40S** (Chapter 36.8; `runs/multigpu/session.log`, run by the coordinator on Brev on 2026-10-06) and the **H100 SXM5 session** (Chapter 34; `runs/h100/session.log`). Every derived number is recomputed from those logs:

```bash
.venv/bin/python code/research/ch54_numbers.py
```
```
DDP weak scaling, 4x L40S, lab GPT 9,482,112 params, 8 x 128 tokens per GPU per step
world tok/step loss@100 t@25s t@100s cum_tok/s cum_eff  int_tok/s ms/step int_eff  allreduce_MB/gpu
    1     1024   2.3307   1.4    3.4     29913   1.000      38400    26.7   1.000      0.0
    2     2048   1.9779   1.5    4.0     50682   0.847      61440    33.3   0.800     37.9
    4     4096   1.7556   3.2   10.4     39556   0.331      42667    96.0   0.278     56.9
ring all-reduce estimate at 25 GB/s per direction: W=2 1.5 ms, W=4 2.3 ms
ring all-reduce estimate at 32 GB/s per direction: W=2 1.2 ms, W=4 1.8 ms
measured extra ms/step over W=1 (steps 25-100): W=2 6.7 ms, W=4 69.3 ms
tokens seen by step 100: W=1 102,400, W=2 204,800, W=4 409,600
matched at 102,400 tokens seen: W=1 step 100 loss 2.3307 at 3.4 s; W=2 step 50 loss 2.5804 at 2.3 s; W=4 step 25 loss 2.6216 at 3.2 s

H100 SXM5 session
bf16 matmul TFLOPS: 802.1 (n=4096), 742.5 (n=8192); copy 2767 GB/s
WMT14 base: 0.143 s/step over 300 steps, ~174k tok/s; 100k steps ~ 4.0 h ~ $21 at $5.15/h
WMT14 6ND: 174825 tok/s -> 66.2 TFLOPS = 8.9% of measured bf16 (6N per target-side token, encoder included; padded positions counted)
lab GPT 10m (9,482,112 params): step 100 train 0.621 val 2.691 gap +2.070; step 200 train 0.034 val 3.853 gap +3.819
lab GPT 100m (75,596,544 params): step 50 train 2.374 val 2.790 gap +0.416; step 100 train 1.590 val 2.690 gap +1.100
test suite: 234 passed, 2 skipped in 74.94s
```
**[run here]**, reading the two logs. `cum_tok/s` is the trainer's cumulative rate at step 100 (start-up included); `cum_eff` is $R_W/(WR_1)$ (Chapter 36.8); `int_tok/s`, `ms/step` and `int_eff` use only steps 25→100; `allreduce_MB/gpu` is Chapter 22.9's ring volume $2(W-1)/W\cdot S$ for the 37.9 MB fp32 gradient. All-reduce *times* assume a bandwidth; they are not measurements. Timestamps are printed to 0.1 s, so the 1-GPU interval (2.0 s) carries about ±5 % timing uncertainty, the 4-GPU interval (7.2 s) about ±1.4 %. Keep this table open: you will explain it, defend it, write it up, critique it and present it.

### 🧠 Think: the question behind this chapter

**The question:** what makes a reader trust a research claim, and can it be trained? Olah and Carter named the cost of poor explanation "research debt" and argued that "good explanations often involve transforming the idea", work that "can take just as much effort and deep understanding as the initial discovery" [from docs: [Research Debt, Distill 2017](https://distill.pub/2017/research-debt/)]. Hamming, a retired Bell Labs scientist, told a 1986 Bellcore (Bell Communications Research) seminar: "it is not sufficient to do a job, you have to sell it" [from docs: [You and Your Research, 1986](https://www.cs.virginia.edu/~robins/YouAndYourResearch.html)]. [Gopen and Swan (1990)](../paper/explainers/gopen_scientific_writing_1990.md) showed that readers take meaning from *where* information sits in a sentence, which makes trust partly a measurable property of the text. NeurIPS writes it into its checklist: "Claims in the paper should match theoretical and experimental results in terms of how much the results can be expected to generalize" [from docs: [NeurIPS Paper Checklist](https://neurips.cc/public/guides/PaperChecklist)].

**What is commonly believed** (my estimate): communication is talent; famous papers model precise writing; hedging sounds weak. The first is false (it has observable criteria, hence the rubrics); you test the second in §54.1; the third confuses calibrated with reflexive hedging.

**Prediction:** (a) of the ten library abstracts classified in §54.1, how many contain at least one forbidden word (clearly, significantly without a test, superior, state-of-the-art, novel, proves…)? (b) Will your own abstracts from earlier chapters carry more or fewer forbidden words per 100 words than those ten? ____ (write it in your log before continuing)

---

## 54.1 The language of research: claims, precision, honest hedges

<div class="mental-model">

> **Mental model**

```text
belief ──(number + condition + comparison + uncertainty)──▶ claim ──(scope)──▶ usable claim
"DDP scales"    "0.33 at 4 GPUs; 4×L40S, 9.5M GPT, vs 1 GPU, 1 run"     "…cause unknown"
```

> **In one sentence:** a claim is a belief given a number, a condition, a comparison and an error bar, so that someone else could prove it wrong.
> **Misconception it replaces:** "precise means more words"; usually it means different words, because the vague sentence was short by saying nothing.
> **Do this now:** underline the number, condition, comparison and uncertainty in the last result sentence you wrote. Count the missing ones.

</div>

### Four kinds of sentence

| Kind | Signal words | Example from this tutorial |
|---|---|---|
| **Observation** | "we measured", "the log shows" | "One H100 SXM5 ran `bench_matmul.py` at 742.5 bf16 TFLOPS for $n=8192$." |
| **Claim** | a number with conditions, "at this scale" | "Our WMT14 base step runs at 8.9 % of measured bf16 peak on this card (6ND, padded target-side tokens)." |
| **Interpretation** | "consistent with", "suggests" | "Consistent with the step being overhead-bound, not matmul-bound." |
| **Belief** | "I expect" | "I expect `--compile` to help." |

The most common junior error (my estimate) is fusing them: "the H100 is underused because Python overhead dominates" states an untested interpretation as fact. Separating them costs one clause and buys trust.

### Precision: five companions for every number

**Unit** (174k *padded target-side token positions per second*). **Condition** (one H100 SXM5, WMT14 base, 25k-token batches, bf16, 300-step rehearsal). **Comparison** (1.69× *relative to one GPU of the same instance and per-GPU batch*). **Uncertainty** (Chapter 36's three baseline seeds: 2.7297, 2.7294, 2.7122, sample std 0.0100; differences of a few hundredths are noise). **Which number** (cumulative or interval? best or final? The DDP table has two efficiencies, 0.331 and 0.278, for one run).

### Hedging that is honest, not weak

A hedge states the strength of your evidence. It is weak when reflexive ("this might possibly suggest"), honest when calibrated and specific:

| Evidence you have | Honest verb | Example |
|---|---|---|
| A proof | "we prove" | Xiong et al. prove a statement about gradients at initialisation: correct use |
| Controlled, repeated measurement | "we find", with scope | "Across three seeds the validation loss had std 0.0100." |
| One uncontrolled run | "we observe, in one run" | "We observe 0.33 efficiency at 4 GPUs in a single run." |
| Pattern fits a mechanism | "consistent with", "suggests" | "69 ms extra is not consistent with bandwidth alone at PCIe rates." |
| A guess | "we hypothesize", plus a test | "Host contention; four independent 1-GPU jobs would test it." |

Use often: **"at this scale"**, **"in our setting"**, **"we did not test"**.

### The forbidden-words list

| Words | Why forbidden | Replace with |
|---|---|---|
| clearly, obviously, trivially | marks the step you did not check | the step itself |
| significantly, significant | means a test passed; without one it is an intensifier | effect size and test, or the ratio |
| dramatically, massively, huge | emotion, not measurement | the ratio ("7.6×") |
| superior, better | at what, measured how? | metric and comparison |
| state-of-the-art, novel | dated claims about everyone else | "exceeds [ref, year] by X" |
| proves; always, never | only for proofs; universal claims from finite tests | "in all N runs we did" |

`claim_tools.py lint` flags them. It cannot tell a justified "prove" from an unjustified one; you can.

### Do it: classify the sentences of ten library abstracts

The ten PDFs are not tracked by git; on a fresh clone fetch them once with `python3 paper/download_papers.py` (network; `pdftotext` from poppler-utils must be installed).

```bash
mkdir -p work/chapters/ch54
.venv/bin/python code/research/claim_tools.py abstracts > work/chapters/ch54/abstracts.txt
.venv/bin/python code/research/claim_tools.py compare
```

**[run here]** `abstracts` prints each abstract as numbered sentences, extracted between its exact first and last words so you can check it against the PDF (`pdftotext` loses a few hyphens, e.g. "Englishto-German"). The library part of `compare`:

```
  Vaswani 2017 (Transformer)       words= 163 numbers=  6 hedges=0 forbidden=['significantly', 'state-of-the-art', 'superior']
  Kaplan 2020 (scaling laws)       words= 120 numbers=  0 hedges=1 forbidden=['significantly', 'significantly']
  Hoffmann 2022 (Chinchilla)       words= 186 numbers= 13 hedges=2 forbidden=['significantly', 'significantly', 'state-of-the-art']
  Dao 2022 (FlashAttention)        words= 229 numbers= 13 hedges=0 forbidden=[]
  Hu 2021 (LoRA)                   words= 193 numbers=  5 hedges=0 forbidden=[]
  Rafailov 2023 (DPO)              words= 231 numbers=  0 hedges=1 forbidden=['significant']
  Goyal 2017 (large-batch SGD)     words= 196 numbers=  6 hedges=1 forbidden=[]
  Rajbhandari 2019 (ZeRO)          words= 226 numbers= 10 hedges=1 forbidden=['significant', 'novel', 'state-of-the-art']
  Xiong 2020 (Pre-LN)              words= 206 numbers=  0 hedges=1 forbidden=['significantly', 'prove']
  Olsson 2022 (induction heads)    words= 129 numbers=  0 hedges=4 forbidden=[]
library abstracts containing >=1 forbidden word: 6/10
```

Score your 🧠 prediction: **6 of 10**; "significantly" appears 6 times, never next to a test. The Transformer abstract says "significantly less time to train" untested; what actually carries that claim is the evidence sentence: 3.5 days on eight GPUs.

My hand classification (judgement, not computation; full per-sentence notes in `runs/54/abstract_classification.md`). Codes: **B** background, **M** method, **C** claim, **E** evidence, **S** scope, **L** limitation. B and M are added because a third of abstract sentences are neither claim, evidence, scope nor limitation.

| Paper | Codes, sentence by sentence | Limitation? | What I would tighten |
|---|---|---|---|
| Vaswani 2017 | B B M C E E+S C | no | S7 "generalizes well to other tasks" rests on one task (parsing) |
| Kaplan 2020 | S C+E C+S C C C | no | S6: the most-cited conclusion carried by two "significantly"s, no number |
| Hoffmann 2022 | S C E+C E C+E C E | no | S4 is a killing experiment in an abstract: predict a model, then train it |
| Dao 2022 | B B C M C C E+S E+S | no | best-scoped of the ten; S6 "faster than any existing" is the one unscoped superlative |
| Hu 2021 | B B B+E M E+S C+S C M | no | S6 "on-par or better" needs the metric |
| Rafailov 2023 | B B B M C C C+S | no | no numbers; "stable, performant, computationally lightweight" unmeasured |
| Goyal 2017 | B B B B C+S E M E E C | no | S9 "∼90% scaling efficiency … 8 to 256 GPUs" is the sentence to remember next to your 0.33; S10 "internet-scale" overreaches |
| Rajbhandari 2019 | B B M+C C C E E E C | no | "novel", "vastly", "super-linear", "world's largest", "record breaking" |
| Xiong 2020 | B B M+C C C C C M C+S | no | "prove" justified (a theorem); S9 "significantly less training time" not |
| Olsson 2022 | B C+L E C E+S+L | **yes** | the model: evidence type named per scope ("causal" small, "correlational" large) |

**What the table teaches:** only **1 of 10** states a limitation. The best (FlashAttention, Chinchilla, induction heads) put every claim next to a number and its scope, or next to a statement of how strong the evidence is. Be a FlashAttention writer with an Olsson conscience.

Framed as a research result: the question was whether famous abstracts model the claim discipline this chapter teaches. The measurement is the linter table (6 of 10 with an untested intensifier) together with the hand classification (1 of 10 with a stated limitation). That rules out "copy the style of famous papers" as a writing strategy. It does not show that these papers overclaim in their bodies, nor that the sample is typical: ten hand-picked abstracts, one classifier, a word-list instrument. Your own abstracts are the arm that matters, and the 🔬 block measures them.

### Do it: rewrite five vague sentences

`runs/54/vague.md` holds sentences I hear after a first cloud session; `runs/54/rewritten.md` uses only logged numbers:

| Vague | Researcher sentence |
|---|---|
| DDP scaling clearly works well on Brev. | On 4×L40S, weak-scaling efficiency of a 9.5M-parameter GPT was 0.85 at 2 GPUs and 0.33 at 4 GPUs (cumulative tokens/s at step 100, one run per world size). |
| The H100 is massively faster than the Spark. | With the same `bench_matmul.py`, one H100 SXM5 reached 742.5 bf16 TFLOPS at $n=8192$, 7.6× the Spark's 97.7. |
| The bigger lab GPT is obviously no better. | On the paper text, the 75.6M-parameter lab GPT reached best validation loss 2.690 against 2.691 for the 9.5M model within 200 steps of 32,768 tokens; with train/validation gaps of 1.10 and 2.07, this is consistent with the data, not model size, limiting validation loss here. |
| Training WMT14 base is cheap now. | At the measured 0.143 s per 25,000-token step on one H100 SXM5 (300-step bf16 rehearsal), 100,000 steps project to about 4.0 h, $21 at $5.15/h, before boot, data transfer and BLEU evaluation. |
| DDP always gives the same gradients. | On 2×L40S in fp32, one DDP step's all-reduced gradient matched single-GPU two-micro-batch accumulation exactly (max \|difference\| 0 over 56 tensors, same 256 tokens); bf16 and larger world sizes were not checked. |

```bash
.venv/bin/python code/research/claim_tools.py lint runs/54/vague.md runs/54/rewritten.md
```
```
vague.md                           words=   45 numbers/100w= 0.00 forbidden/100w=8.89 hedges/100w=0.00 forbidden=['always', 'clearly', 'massively', 'obviously']
rewritten.md                       words=  148 numbers/100w=20.27 forbidden/100w=0.00 hedges/100w=1.35 forbidden=[]
```
**[run here]** Three times longer, every added word a checkable condition. The method: find the number; attach unit and conditions; name the comparison; say how many runs; say what you did *not* test. The third rewrite hedges the *interpretation* while stating the observation flatly. That is the pattern.

---

## 54.2 Explaining: one result, three lengths, four listeners

<div class="mental-model">

> **Mental model**

```text
            intuition ─▶ mechanism ─▶ math ─▶ evidence
2 min:      ████         ██                   ██
10 min:     ██           █████        ██      ████
45 min:     █            █████        █████   ████████ (+ what we don't know)
```

> **In one sentence:** the claim is identical at every length; what changes is how far down the ladder of abstraction you go.
> **Misconception it replaces:** "the short version is the long one with parts deleted"; it is a different construction, all claim and one reason.
> **Do this now:** say the DDP result in one breath (≤ 25 words). If you ran out of breath, you have not found the claim yet.

</div>

**The ladder of abstraction:** intuition (what it is like) → mechanism (what causes it) → math (formula with units) → evidence (measurement). Novices stay on one rung. Strong explainers move deliberately and announce each move ("Intuitively… The mechanism is… In symbols… We measured…").

### The DDP result at 2, 10 and 45 minutes

**2 minutes** (claim → why → evidence → caveat):

> We wanted to know how well plain data-parallel training scales on a cheap multi-GPU cloud box, so we ran the tutorial's 9.5-million-parameter GPT on one, two and four L40S GPUs with the same work per GPU: weak scaling. Two GPUs gave 1.69 times the throughput of one, 85 % efficiency. Four gave 1.32 times, 33 %: four was slower than two.
>
> The first explanation people reach for, start-up overhead in a short run, is wrong. In the steady part, steps 25 to 100, a four-GPU step takes 96 milliseconds against 27 on one GPU. That extra 69 milliseconds is about thirty times what the gradient all-reduce should cost: 38 megabytes over PCIe is about 2 milliseconds.
>
> So: at this model size, on this instance, a four-GPU step was 3.6 times slower than a one-GPU step, and we don't yet know why. The cheapest test is four independent single-GPU jobs at once; if they slow down too, it's the host, not communication. One caveat: the four-GPU run's lower loss at step 100, 1.76 against 2.33, comes from seeing four times the tokens. Matched on tokens, it is worse.

No formula, no NCCL, one number per idea; the "why it matters" comes from the surprise.

**10 minutes** (one slide per item):
1. *Setup (2 min).* Weak vs strong scaling (Chapter 36.8); 8 × 128 tokens per GPU; 9,482,112 parameters; bf16; 100 steps; one run per $W$; efficiency $R_W/(WR_1)$.
2. *Headline (1 min).* 29,913 / 50,682 / 39,556 tokens/s; 1.000 / 0.847 / 0.331.
3. *Objection answered (2 min).* Interval 26.7 / 33.3 / 96.0 ms per step. Time before step 25 beyond 25 steady steps is similar for every $W$ (≈ 0.7–0.8 s: $1.4-25\times0.0267$; $3.2-25\times0.096$), so start-up is not the story.
4. *Budget (2 min).* $S = 4\times9{,}482{,}112 = 37.9$ MB; at $W=4$ each GPU moves 56.9 MB. The L40S has "PCIe Gen4 x16: 64GB/s bidirectional" and no NVLink [from docs: [NVIDIA L40S](https://www.nvidia.com/en-us/data-center/l40s/)]: 1.8–2.3 ms. Measured: 69.3 ms. A factor of 30 unexplained.
5. *The loss trap (1 min).* At matched 102,400 tokens: 2.3307 ($W$=1) vs 2.6216 ($W$=4), with the step-based LR schedule confounding both.
6. *Hypotheses and tests (1.5 min).* Host contention → four independent jobs; no P2P in the VM → `nvidia-smi topo -m`, `NCCL_DEBUG=INFO`; bandwidth → a 4× larger model (bandwidth cost grows with $S$, fixed overhead does not).
7. *So what (0.5 min).* Goyal et al. report "∼90% scaling efficiency when moving from 8 to 256 GPUs" (ResNet-50, their hardware): that is what good looks like. Measure before renting more GPUs.

**45 minutes** (seminar): 0–5 why data parallelism and what it costs (Chapter 36.8) · 5–12 derivation: shard-gradient mean = global gradient, and the measured equivalence (max difference 0, fp32, 2×L40S) · 12–20 derivation: ring all-reduce with latency term, bucketed overlap with backward · 20–28 the full table, cumulative vs interval, timer resolution · 28–35 the anomaly: three hypotheses and what each predicts · 35–40 matched tokens vs updates vs wall-clock give three winners · 40–45 limitations and a three-experiment plan.

### Analogies that don't lie

An analogy lies when listeners extend it where the real thing does not go. Test: *what will they wrongly predict?* "DDP is like cooks each making part of a meal" lies: every DDP worker runs the *whole* model on different data. Better: "students each solve different exam questions from the same textbook, then average their corrections into the textbook." "The GPU is a factory, bandwidth the loading dock" is fine for decoding (Chapter 22.11), but implies more workers always help; small-model training can be bound by the *manager* (launch overhead, Python).

### One result, four listeners

| Listener | Needs | First sentence of the DDP result |
|---|---|---|
| Peer | to understand and check | "Two GPUs scaled at 85 %, four at 33 %, and the steady-state step time says it isn't start-up." |
| Senior researcher | to judge the claim | "One run each, 9.5M model, 4×L40S: interval efficiency 0.80 and 0.28; the 4-GPU gap is 30× the bandwidth estimate and unexplained." |
| Engineer | what to change | "Don't launch 4-GPU DDP for this model on this instance; two GPUs, or one with a bigger batch, is faster per token." |
| Manager | decision, cost, risk | "Four GPUs bought 1.3× the work of one; two bought 1.7×. Rent two until we know why." |

The claim never changed. The first sentence did, and with it what you may omit.

---

## 54.3 Whiteboard skills: deriving out loud

<div class="mental-model">

> **Mental model**

```text
GOAL ─▶ OBJECTS (shapes/units) ─▶ ≤5 STEPS ─▶ CHECK (units, limits) ─▶ SO WHAT (a number)
```

> **In one sentence:** a whiteboard derivation is a one-slide talk built live, so it needs a goal first, named objects, few steps and a check.
> **Misconception it replaces:** "if I know the math I can do it at the board"; the board adds attention, space, time and nerves, a separate skill trained by recording yourself.
> **Do this now:** write the goal sentence of the derivation below, without notes, in under 15 seconds.

</div>

### Worked example: the all-reduce cost, out loud

*Goal:* "the time one rank spends in a ring all-reduce per step, $T(W)$, from gradient size $S$, world size $W$, bandwidth $B$." *Objects:* $W$ ranks in a ring; $S$ bytes each, cut into $W$ chunks; $B$ bytes/s per direction; latency $\alpha$ per message.

1. *Reduce-scatter:* $W-1$ rounds; each rank sends one chunk right and adds what it receives; rank $i$ ends with chunk $i$ fully summed.
2. *All-gather:* $W-1$ more rounds circulate the finished chunks.
3. *Bytes:* $2(W-1)$ chunks of $S/W$ per rank.
4. *Time:* $T(W)\approx 2(W-1)\alpha + \dfrac{2(W-1)}{W}\dfrac{S}{B}$.
5. *Plug in:* $S=37.9$ MB, $W=4$: 56.9 MB; at 25 GB/s, 2.3 ms.

*Check:* bytes ÷ bytes/s = s ✓; $W=1$ gives 0 ✓; $W\to\infty$ bounded by $2S/B$ ✓ (Chapter 22.9). *So what:* "We measured 69 ms extra. Bandwidth explains it only if effective bandwidth is below $56.9\text{ MB}/69.3\text{ ms}=0.82$ GB/s." Circle that number. The derivation was not decoration: it produced a test.

**Same pattern, softmax backward** (Chapter 8.3, 15.6). Goal: $\partial L/\partial z$ from $g=\partial L/\partial p$, $p=\operatorname{softmax}(z)$. Steps: $\partial p_i/\partial z_j=p_i(\delta_{ij}-p_j)$; $J=\operatorname{diag}(p)-pp^\top$; $J$ symmetric so $\partial L/\partial z=Jg$; $=p\odot g-p\,(p^\top g)$; $=p\odot(g-\langle p,g\rangle)$. Checks: rows of $J$ sum to 0 (shift-invariance, Chapter 2.9); with cross-entropy $g_i=-y_i/p_i$ gives $p-y$ (Chapter 8.4).

### Practice protocol

Pick a task below; no notes; timer on; record yourself (phone on a tripod, or a friend watching). Watch once at 1.5× and score rubric B in `code/research/rubrics.md`: goal first; every symbol defined with shape or unit; ≤ 5 named steps; units **and** a limit checked; meaning narrated, not symbols. Redo only the step where you stalled; repeat the whole task next week. Every fourth session, have someone interrupt with "why?" twice.

### The 12 whiteboard tasks of this tutorial

| # | Task (from memory, out loud) | Min | Taught in |
|---|---|---|---|
| 1 | Scaled dot-product attention on 3 tokens with shapes and mask | 10 | Ch 6.3, 6.5, 8.1 |
| 2 | $\operatorname{Var}(q\cdot k)=d_k$, hence $\sqrt{d_k}$ | 5 | Ch 8.2 |
| 3 | Softmax Jacobian and its vector–Jacobian product | 5 | Ch 8.3, 15.6 |
| 4 | Softmax + cross-entropy gradient $=p-y$ | 3 | Ch 3, 8.4 |
| 5 | Attention backward: $dV, dA, dS, dQ, dK$ | 12 | Ch 8.5, 15.7 |
| 6 | Base Transformer parameter count (63,082,496) | 10 | Ch 7.9, 8.12 |
| 7 | Training memory, 16 B/param + activations, for 7B | 10 | Ch 22.2–22.3 |
| 8 | KV-cache bytes for a model, batch and context | 5 | Ch 22.4 |
| 9 | $6ND$ → hours → MFU for a run you did (8.9 % H100 WMT14) | 8 | Ch 8.14, 22.5, 34 |
| 10 | Ring all-reduce cost and your DDP step-time prediction | 8 | Ch 22.9, 36.7 |
| 11 | RoPE: $q_m^\top k_n$ depends only on $m-n$ | 8 | Ch 8.7, 17.4 |
| 12 | Online softmax: running max and rescaling in FlashAttention tiles | 10 | Ch 25.2 |

Drill 1, 4, 7 and 10 until they bore you; they come up most in interviews and discussions (my estimate).

---

## 54.4 Research discussions

<div class="mental-model">

> **Mental model**

```text
claim ─▶ clarify ─▶ baseline? ─▶ variance? ─▶ alternative? ─▶ killing experiment ─▶ scope
end state: "agree on A; disagree on B; experiment C decides it; owner, date"
```

> **In one sentence:** a research discussion is a joint search for the experiment that would change someone's mind; it succeeds when that experiment is written down, not when someone wins.
> **Misconception it replaces:** "discussion is where I defend my result"; a result that cannot survive a friendly discussion will not survive review, and discussion is the cheap place to find out.
> **Do this now:** write the one experiment whose outcome would make you abandon your explanation of the 4-GPU drop.

</div>

### How they go at labs

**(my estimate)**: a weekly team meeting where each person shows one plot or table and the group asks questions; whiteboard design discussions before an expensive run; results reviews before a claim leaves the team; reading groups. The unit is a figure or table, not a deck. Seniority shows less in what people know than in which questions they ask first: baseline, variance, scope.

Public descriptions agree on the habits behind it. Schulman's guide, written for the OpenAI Fellows program, advises a daily notebook and, "Every 1 or 2 weeks", "a review, where I read all of my daily entries and I condense the information into a summary" [from docs: [An Opinionated Guide to ML Research](http://joschu.net/blog/opinionated-guide-ml-research.html)]: that summary is what you bring to a discussion. Hamming on avoiding discussion: "He who works with the door open gets all kinds of interruptions, but he also occasionally gets clues as to what the world is and what might be important" [from docs: [Hamming 1986](https://www.cs.virginia.edu/~robins/YouAndYourResearch.html)]. ICLR's reviewers are asked the questions a good discussion asks: "What is the specific question and/or problem tackled by the paper?" and "Does the paper support the claims?" [from docs: [ICLR 2025 Reviewer Guide](https://iclr.cc/Conferences/2025/ReviewerGuide)].

### The moves

**Clarify** ("So the claim is X under Y, measured by Z?"). **Ask for the baseline** ("Matched on tokens, updates or wall-clock?"). **Ask for the variance** ("How much does this move across seeds?"). **Propose the killing experiment** ("If it's the host, four independent jobs slow down too; five minutes."). **Steelman** before disagreeing ("The strongest version of your view is…"). **Scope** ("Does this hold at 100M? On NVLink?"). **Summarise and assign** ("C decides it; I'll run C by Thursday.").

**Disagree with evidence**, never status: acknowledge → number → what would distinguish → offer. The formula is the same when the other person is senior. **Say "I don't know" well:** *"I don't know. What I do know is ___. The fastest way to find out is ___, which takes ___."* One caught bluff costs more than ten honest "I don't know"s. **Notes:** three columns (claims, questions, actions with owner and date); a 5-line summary in your log within the hour. Juniors lose most of a discussion's value by not following up (my estimate).

### Five mock discussions, annotated

**J** is you, **S** a senior researcher; the right column says what each line does.

**Mock 1: the DDP loss (clarify, baseline).**

| Line | Does |
|---|---|
| **J:** Four GPUs gave the best loss, 1.76 vs 2.33, so more GPUs train better. | over-claim mixing two quantities |
| **S:** At step 100, how many tokens has each run seen? | one question exposes the confound |
| **J:** 409,600 vs 102,400. Matched at 102,400 the 4-GPU run is at step 25, loss 2.62, worse than 2.33. At 3.2–3.4 s of wall-clock it is also worse. I'll report all three matchings. | recomputes, reverses the claim, changes the artefact |

**Mock 2: 10M vs 100M on the H100 (scope, steelman).**

| Line | Does |
|---|---|
| **J:** The 100M model is no better than the 10M (2.690 vs 2.691). Scale doesn't help on this data. | unscoped generalisation |
| **S:** What would have to be true for a bigger model to help here? | asks for conditions, not defence |
| **J:** More data than it can memorise. The 10M's train loss hit 0.034 by step 200 while validation rose to 3.853. So the claim is: on the paper text within 200 steps, both reach about 2.69; it says nothing about scaling. | mechanism with numbers, then the narrowed claim |
| **S:** Steelman the opposite. | trains the habit |
| **J:** The 100M got there with a smaller gap, 1.10 vs 2.07; it may generalise better per step. Chapter 37's larger corpus tests that. | the steelman becomes the next experiment |

**Mock 3: the WMT14 cost ("I don't know" well).**

| Line | Does |
|---|---|
| **S:** Does your 0.143 s/step include evaluation and checkpoints at the real run's cadence? | probes representativeness |
| **J:** I don't know. I know the log shows one evaluation line, at step 300, and Chapter 34's all-in estimate is about $25. A 2,000-step run with the real cadence takes about 5 minutes, under a dollar. | the template, with a costed check |
| **S:** Will those 100k steps reach the paper's BLEU? | a second question hiding in "$21" |
| **J:** The timing says nothing about BLEU; greedy BLEU at step 300 was 0.03, which only shows it runs. $21 is the cost of the attempt, not of the result. | separates cost claim from quality claim |

**Mock 4: the Chapter 36 LR sweep (disagreeing with evidence).**

| Line | Does |
|---|---|
| **S:** One seed per LR; I wouldn't trust the choice of 1e-3. | reasonable challenge stated as a conclusion |
| **J:** Fair for close calls. The gaps are 0.11 to 3e-3 and 0.31 to 3e-4; the baseline's seed std is 0.0100, so the smaller gap is about 11 of those. | acknowledges, brings numbers with provenance |
| **S:** That std is from the 300-step config, not the 200-step sweep. You're borrowing a variance. | finds the real weakness |
| **J:** True. If the sweep runs' spread were above about 0.05, the ranking could flip. Two more seeds of each take under a minute on the Spark. | concedes exactly what is weak, costs the fix |

**Mock 5: the 4-GPU anomaly (disagreeing upward, follow-up).**

| Line | Does |
|---|---|
| **S:** Small model, too little compute per byte. The usual story; not interesting. | plausible senior dismissal |
| **J:** I expected that too, so I did the budget: 56.9 MB per GPU at PCIe Gen4 is about 2 ms; we lose 69 ms. And at $W=2$ the same model loses only 6.7 ms. | disagrees with two independent numbers |
| **S:** Unless P2P is off in that VM and traffic bounces through host memory. | S now uses J's evidence and offers a better alternative |
| **J:** Possible; the log can't rule it out, though it would need under 1 GB/s. Four independent jobs test the host; `topo -m` with `NCCL_DEBUG=INFO` tests the transport. | holds the question open, proposes killing experiments |
| **J (log, an hour later):** "Agreed: not bandwidth at PCIe rates. Open: host vs transport. Action: 4×1-GPU jobs + topo + NCCL_DEBUG, next Brev session (me)." | the follow-up that makes the meeting count |

---

## 54.5 Asking good questions

<div class="mental-model">

> **Mental model**

```text
good = (shows you listened) + (one specific point) + (the answer would change something)
bad  = speech | gotcha | "did you try X?" with no reason | unanswerable
```

> **In one sentence:** a good question is short and specific, and either answer would change what someone believes or does.
> **Misconception it replaces:** "smart questions show what I know"; the most useful ones often reveal what you missed.
> **Do this now:** write one question for the ZeRO abstract's authors that both "yes" and "no" would make useful.

</div>

**Shapes that work:** clarifying ("A or B?"), baseline ("compared with what, matched on what?"), variance, mechanism ("what would we see if it were Y?"), boundary ("where does it stop holding?"), mind-changer ("what result would change your mind?"), transfer ("would it hold for Z?"). **Shapes that don't:** the speech, the gotcha, the naked "did you try X?" (the speaker cannot tell what you think X would show), the unanswerable.

### Twenty examples from this tutorial

*Talks.* (1) Not "Did you try more GPUs?" but "Your 4-GPU step is 96 ms vs 26.7: did four independent 1-GPU jobs slow down too?" (2) "Your all-reduce budget is ~2 ms; what effective bandwidth explains 69 ms, and is it plausible without P2P?" (3) "Does your 8.9 % of bf16 peak count padded positions, and how much of the step is the encoder?" (4) Not "Why didn't the bigger model help?" but "How many epochs over the paper text are 100 steps × 32,768 tokens?" (5) "What is the seed spread of the 200-step sweep runs themselves, not the 300-step baseline's 0.0100?"

*Reading groups.* (6) "Table 2 compares training FLOP estimates: which comparison would change most in same-GPU wall-clock?" (Transformer). (7) "Width and depth have 'minimal effects within a wide range': what range, and what happens outside it?" (Kaplan). (8) "Which of the three Chinchilla approaches is least sensitive to the schedule-length mismatch they identify in Kaplan?" (9) "For large models the evidence is correlational: what intervention would make it causal?" (induction heads). (10) "The gain is IO, not FLOPs: on the Spark's 273 GB/s, would you expect a larger or smaller relative speed-up than on an A100?" (FlashAttention).

*Issues and PRs.* (11) Not "DDP is slow on 4 GPUs, help" but "Step time 96 ms at W=4 vs 33 ms at W=2 on 4×L40S, torch 2.14.1+cu130, driver 580.126.09, 9.5M-param model, NCCL_DEBUG log attached: is P2P in VMs a known cause?" (12) "`train_translation.py` fails with FileNotFoundError on `code/wmt14/data/wmt14/train.pt` when synced with `--exclude '*.pt'`; repro and suggested fix below." (13) "I moved the loss reduction to CUDA tensors for NCCL; the CPU gradient check still gives max diff 0. Is there a path where the scalar stays on CPU?" (14) "Could the accumulation and DDP paths sample different windows here? A gradient-equality test would prevent regressions." (15) "Would a `--world-size` sweep in the benchmark be welcome? I measured 0.85/0.33 at 2/4 GPUs and can contribute the harness."

*Cold emails* (show the work first, one answerable question, under 150 words, "no" acceptable; my estimate). (16) "Your abstract reports ~90 % scaling efficiency from 8 to 256 GPUs; on a PCIe-only 4-GPU box I see 0.33 with a 9.5M model. Did you see a minimum model size below which your setup stopped scaling?" (17) "I reproduced your trend at small scale (link, one figure); my exponent differs by Δ. Is that within what you'd expect from Y?" (18) "I'd like to fix issue #N; repro attached, patch is 12 lines. Test in `test_x.py` or a new file?"

*Discussions.* (19) Not "Do these neurons mean anything?" but "What does the same probe reach on a random-init model or a control task?" (Chapter 20; `paper/explainers/hewitt_liang_control_tasks_probes_1909.03368.md`). (20) Not "Any thoughts?" but "I have two explanations for the 4-GPU drop and one experiment that separates them; which would you run first with ten minutes on the instance?"

---

## 54.6 Writing for other researchers

For related work use [PhD research 5 §P5.9](00_phd_research_5_citations_and_sources.md#p59-writing-a-related-work-section), with [Writing 1](00_writing_1_grammar_and_style.md) for sentence craft and [Writing 2](00_writing_2_the_research_paper.md) for the paper’s argument.

For scientific writing and presentation, read [Gopen and Swan](../paper/explainers/gopen_scientific_writing_1990.md), [Whitesides](../paper/explainers/whitesides_writing_paper_2004.md), [Mensh and Kording](../paper/explainers/mensh_structuring_papers_2017.md), [Peyton Jones on writing](../paper/explainers/peyton_jones_write_paper_2016.md), [Peyton Jones, Hughes, and Launchbury on talks](../paper/explainers/peyton_jones_research_talk_1993.md).

<div class="mental-model">

> **Mental model**

```text
paragraph: CLAIM ─▶ EVIDENCE (number, condition, comparison) ─▶ IMPLICATION
caption:   conclusion first │ what is plotted, units │ conditions │ uncertainty
methods:   could a stranger rerun it from this text alone?
limits:    the reviewer's best objections, stated first by you
```

> **In one sentence:** every unit of research writing should make one checkable claim and give the reader what they need to check it.
> **Misconception it replaces:** "limitations weaken the paper"; NeurIPS tells reviewers "to not penalize honesty concerning limitations" [from docs: [NeurIPS Paper Checklist](https://neurips.cc/public/guides/PaperChecklist)].
> **Do this now:** run `claim_tools.py lint` on your last abstract and fix every hit.

</div>

### The paragraph: claim → evidence → implication

> **The WMT14 base step is far from compute-bound on one H100.** At the measured 0.143 s per 25,000-token step (padded target-side budget; 300-step bf16 rehearsal, one H100 SXM5), the step processes about 174,800 tokens/s. With the 6ND estimate for the 63.1M-parameter model this is 66 TFLOPS (6N per target-side token already covers the encoder, which sees about as many source tokens; Chapter 34.7), 8.9 % of the 742.5 TFLOPS `bench_matmul.py` measured on the same card, an upper estimate because padded positions are counted. A long run should therefore try `--compile` and larger batches before renting a second GPU; the 4-hour projection describes the current code, not the card's limit.

Test any paragraph twice: cover all but the first sentence (does the reader know what you found?), then cover only the first (can they still check it?).

### Captions that stand alone

Readers flip to figures first. Conclusion first, then what is plotted, conditions, uncertainty. For `tutorial/figures/36_lr_sweep.png`, instead of "Held-out cross-entropy for the three learning-rate runs":

> **LR 1e-3 gives the lowest held-out loss of three learning rates at 200 steps (2.906 nats/char), 0.11 below 3e-3 and 0.31 below 3e-4.** Held-out cross-entropy vs optimizer step, 99,136-parameter lab GPT on the paper text, 8 × 64 characters per step, decaying schedule, bf16, Spark GB10. One seed per LR; the 300-step baseline's three-seed std is 0.010, so the ordering is likely but the 1e-3 vs 3e-3 gap is a single-seed estimate.

### The methods test and the limitations section

**Methods test:** hand your methods paragraph to someone and ask them to list every setting needed to rerun it. For the DDP run: code and commit (`code/nvidia/multigpu_train.py` over `train_gpu.py`), command, model shape and parameter count, per-GPU batch and block, steps, LR schedule, precision, world sizes, hardware and topology, driver/CUDA/torch (`580.126.09`, `torch 2.14.1+cu130` in the log), how throughput was computed, runs per configuration. Anything they must guess, a reviewer will too (Chapter 50 makes this a repository standard).

**Limitations** list the reviewer's best objections before they do; NeurIPS asks authors to "reflect on how these assumptions might be violated in practice and what the implications would be" [from docs, same checklist]. For DDP: (1) one run per world size, so differences under ~5 % are uninterpretable; (2) one tiny model with an unusually high communication-to-compute ratio; (3) topology and NCCL transport not recorded; (4) cumulative throughput includes start-up (interval rate reported separately); (5) weak scaling only, no time-to-target-loss. Each item tells the reader exactly how far to trust the headline.

**Responding to review:** `code/research/review_response_template.md`. Answer every point; lead with the change or the evidence; disagree with numbers, not tone; say where the manuscript changed; when a reviewer misunderstood, fix the text too; wait 24 hours. Its Pattern C is the one juniors forget: when you cannot afford the requested experiment, *narrow the claim* and add the gap to the limitations.

### The critique protocol, with a worked critique

Every 📓 Act block ends with "Submit for critique" (also `MENTOR.md`):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch36/log.md ABSTRACT=work/chapters/ch36/abstract.md \
  RESULTS=work/chapters/ch36/results.md RAW=runs/multigpu/session.log > work/chapters/ch36/critique_prompt.txt
```

Only the text between the template's two `=====` lines is printed (`--whole` prints everything). Unfilled slots stay visible as `{{SLOT}}` and are listed on stderr. Paste the result into Claude Code in this repo (so it can read `code/research/rubric.md`) or Codex. The critic scores five dimensions 1–5 with quoted evidence (claim precision, design validity, evidence/analysis, communication, next step), recomputes your numbers from the raw output, names the likeliest alternative explanation and the cheapest deciding experiment, and gives **one** highest-leverage fix as a rewritten sentence. You wait, then log three lines: agree / disagree with evidence / next step.

**A realistic first submission** (`runs/54/abstract_ddp_draft.md`):

```text
LOG 2026-10-06 | Q: does DDP scale on Brev 4×L40S? | Prediction: efficiency ≥ 0.8 at 4 GPUs
Result: 2 GPUs 1.69× faster, 4 GPUs 1.32×. 4 GPUs gave best loss (1.76 vs 2.33).
Surprise: 4 slower than 2. Next: try 8 GPUs.
ABSTRACT: We study distributed data parallel training of a GPT model on NVIDIA L40S GPUs.
DDP significantly improves training, with 2 GPUs giving a 1.69x speedup. Using 4 GPUs further
improves the final loss from 2.33 to 1.76, showing clearly that more GPUs train better models.
However the 4-GPU speedup was lower, likely due to communication overhead. Future work will
scale to more GPUs.
RESULTS: world / tok/s / efficiency: 1 29913 1.000; 2 50682 0.847; 4 39556 0.331
RAW: runs/multigpu/session.log
```

**The critique**, written for this chapter by the authoring model following `critique_prompt.md` exactly (your critic's wording will differ; its structure should not):

> - **Restated claim:** in one run per configuration on 4×L40S, weak-scaling throughput of a 9.5M-parameter GPT was 1.69× at 2 GPUs and 1.32× at 4 GPUs relative to 1 GPU.
> - **Scores.** *Claim precision 2:* "DDP significantly improves training" has no test and conflates throughput with loss; model size, steps and batch are absent. *Design validity 2:* "4 GPUs gave best loss (1.76 vs 2.33)" compares 409,600 tokens with 102,400; the numeric prediction is good, but one run each and no start-up control. *Evidence 2:* "likely due to communication overhead" is unchecked: the log gives 96.0 vs 26.7 ms per step for steps 25–100, and $1.5\times37.9=56.9$ MB at 25 GB/s is 2.3 ms, about 3 % of the 69.3 ms extra. *Communication 3:* leads with the topic, not the result, but short and numeric. *Next step 1:* "try 8 GPUs" scales an unexplained anomaly.
> - **Number check:** $50{,}682/29{,}913=1.69$ ✓; $39{,}556/29{,}913=1.32$ ✓; $39{,}556/(4\times29{,}913)=0.331$ ✓. Say that "speedup" is cumulative and includes start-up. 1.76 and 2.33 are single-step *training* losses at step 100 (that step's batch, averaged over ranks), not final or validation losses.
> - **Alternative explanation:** host contention (four Python processes on a VM with unknown vCPUs). Test: four simultaneous independent 1-GPU runs, ~5 minutes; if each slows toward 96 ms/step, it is the host.
> - **Updated after this section was drafted (what updating a claim looks like):** the second 4×L40S session's `nvidia-smi topo -m` and `NCCL_DEBUG=INFO` output (Chapter 36.8) show every GPU pair connected only through the PCIe host bridge (`PHB`), **P2P disabled** between GPUs, and NCCL selecting its **socket** network backend (which transport the intra-node channels used was not captured; Chapter 36.8 marks it unverified); solving the measured step times for a ring-equivalent bandwidth gives ≈6 GB/s at 2 GPUs and ≈0.8 GB/s at 4. Those are inferred from the same 69 ms, not measured line rates, and they also absorb host scheduling and other overhead, so the evidence now points to host-staged communication without P2P but does not yet apportion the 69 ms. The table above keeps "…cause unknown" on purpose: it was the honest claim at the time, and the correction is the evidence, not a rewrite of history.
> - **Flags:** "significantly" (no test), "clearly", "more GPUs train better models" (unscoped, and contradicted at matched tokens: 2.62 vs 2.33).
> - **Highest-leverage fix:** "Between steps 25 and 100 a 4-GPU step took 96 ms against 26.7 ms on one GPU; a ring all-reduce of the 38 MB gradient at PCIe Gen4 rates would add about 2 ms, so most of the extra 69 ms is unexplained in our setting."
> - **Two questions:** What effective bandwidth would explain 69 ms, and is it plausible without P2P? If you double the model, which way should efficiency move under each explanation?
> - **Prediction score:** miss (≥ 0.8 predicted; 0.33 cumulative, 0.28 interval). **Good:** the prediction was numeric and written first, which is what made the surprise visible.

**The revision** (`runs/54/abstract_ddp.md`, 138 words):

> We measured data-parallel weak scaling of a 9.5M-parameter GPT (8 × 128 tokens per GPU per step, bf16 autocast, 100 steps, one run per configuration) on one 4×L40S cloud instance. Relative to one GPU, throughput at step 100 was 1.69× with 2 GPUs (efficiency 0.85) and 1.32× with 4 GPUs (0.33). The 4-GPU drop is not a start-up effect: between steps 25 and 100 a 4-GPU step took 96 ms against 26.7 ms on one GPU (timer resolution 0.1 s). A ring all-reduce of the 38 MB fp32 gradient at PCIe Gen4 rates would add about 2 ms, so most of the extra 69 ms is unexplained in our setting. The lower 4-GPU loss at step 100 (1.76 vs 2.33) reflects 4× more tokens, not better training. Four simultaneous single-GPU jobs would separate host contention from communication cost.

```bash
.venv/bin/python code/research/claim_tools.py lint runs/54/abstract_ddp_draft.md runs/54/abstract_ddp.md
```
```
abstract_ddp_draft.md              words=   60 numbers/100w=10.00 forbidden/100w=3.33 hedges/100w=0.00 forbidden=['clearly', 'significantly']
abstract_ddp.md                    words=  116 numbers/100w=23.28 forbidden/100w=0.00 hedges/100w=1.72 forbidden=[]
```
**[run here]** (the linter's word count skips numbers and symbols; `wc -w` says 138). Re-scored: about 4 on claim precision, evidence, communication and next step; still 3 on design, because one run per configuration is a fact about the experiment. *Writing cannot repair an experiment.* That is the most important sentence in this section.

Read this worked example as an experiment too. The question was whether a rewrite makes a claim more checkable. The evidence is the two `lint` rows (3.33 → 0.00 forbidden and 10.00 → 23.28 numbers per 100 words) and the critic's re-scores. That rules out the view that the draft was sound and merely unpolished: its numbers did not support its sentences. It does not show that a reader now extracts the right claim; the linter counts words, and the critic had seen the draft. A blind reader is the missing measurement, and the 🔬 block adds it.

---

## 54.7 Talks

<div class="mental-model">

> **Mental model**

```text
0–2 min: why care, the question │ 2–3: THE CLAIM │ 3–8: ~one figure per minute toward it
8–9: limitations + so what      │ 9–10: claim again, next │ backup slides: everything else
```

> **In one sentence:** a talk makes one claim memorable and makes people want the details; it does not transfer the details.
> **Misconception it replaces:** "a good talk covers everything I did"; Peyton Jones lists "To tell them everything you know about your topic" as what a talk is *not* for [from docs: [How to give a great research talk](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/07/How-to-give-a-great-research-talk.pdf)].
> **Do this now:** write the sentence you want the audience to repeat to a colleague afterwards. No number, not done.

</div>

**Structure.** From the same slides [from docs]: "If the audience remembers only one thing from your talk, what should it be?"; "You have two minutes to engage your audience before they start to doze"; "Examples are your main weapon"; "'Outline of my talk': conveys near zero information at the start of your talk." For delivery, Patrick Winston's *How to Speak*, an MIT tradition "for over 40 years", teaches "a few heuristic rules" in one hour [from docs: [MIT OCW RES.TLL-005](https://ocw.mit.edu/courses/res-tll-005-how-to-speak-january-iap-2018/)]. My rules for juniors: one claim, stated by minute 3 and repeated at the end; about one figure per minute, each titled with its conclusion ("4 GPUs: 3.6× slower per step, not start-up") and with "look at…" said aloud; a specific "so what" slide; limitations get a slide, not a mumble.

**Slides vs notes.** Slides are figures and a few large words for the audience; notes hold your must-say sentence and transitions. A paragraph on a slide gets read instead of heard.

**Demo discipline.** A recorded fallback that plays offline; commands in a script, large font, cleared terminal, no secrets in history; the demo shows the claim, not the tool; ≤ 90 seconds.

**Questions.** "Good question" is not an answer; it is heard as stalling. Rephrase the question (the room hears it, you confirm it), answer in one sentence, give the evidence, stop. Unknown: §54.4's template. A speech: find the question inside, answer it, offer to talk afterwards. Hostile: answer the technical content as if friendly; the room notices.

### A 10-minute talk plan for the Chapter 49 reproduction

Chapter 49 fits a loss-vs-compute frontier from a grid of small lab-GPT runs (`tutorial/figures/49_scaling_frontier.png`). Its results belong to its runs, so the slots below are filled from `runs/49/` once you have done it. Template: `code/research/talk_outline_template.md`.

**Claim (to fill):** "With {{N}} lab-GPT runs of ≤ 5 minutes on the Spark, the loss-optimal model size grows with compute as $C^{a}$, $a=$ {{a}} ± {{err}}; Chinchilla reports parameters and tokens scaling equally; at our scale only the shape is testable."

| Min | Slide | What you say |
|---|---|---|
| 0–1 | "How should a fixed compute budget split between model size and data?" | "Every run you plan makes this choice." |
| 1–2 | Kaplan vs Chinchilla, one line each, cited | "Chinchilla: 'for every doubling of model size the number of training tokens should also be doubled'." |
| 2–3 | the claim in large type | the claim with its scope |
| 3–4:30 | one diagram: sizes × budgets, data, Spark, total minutes | "One variable at a time; the rest is Chapter 36's config." |
| 4:30–6 | the frontier figure | "Look at the lower envelope: each point is the best model for that compute." |
| 6–7 | drop one size, or add a seed | "If the exponent were one run's artefact, this would move it by more than {{err}}." |
| 7–8 | limitations: run count, tiny models, one corpus | "We test the shape, not the constants." |
| 8–9 | so what, for this audience | the practical rule |
| 9–10 | next experiment, repo link | the claim again |

Score each rehearsal with rubric D in `code/research/rubrics.md` and log score and one fix in the template's rehearsal table. Three rehearsals, the last with a listener who interrupts, is the minimum for a talk that matters.

---

## 54.8 Reading groups, feedback and finding your people

<div class="mental-model">

> **Mental model**

```text
present ─▶ questions ─▶ you        reviewer ─▶ feedback ─▶ 24 h ─▶ agree / disagree+evidence / next
```

> **In one sentence:** your judgement improves at the rate competent people tell you, specifically, where you are wrong, so build a system that makes it happen weekly.
> **Misconception it replaces:** "I'll find peers once I'm good enough"; peers are how you get good enough.
> **Do this now:** pick one community below and read a week of its discussion before posting.

</div>

**Running a reading group** (my estimate of what works): weekly, 60 minutes, 3–8 people, one presenter, one paper. 0–5: the claim in one sentence and its evidence type (proof, controlled, correlational). 5–30: the key figure or derivation. 30–50: discussion with §54.4's moves. 50–60: each person names one thing they would test; pick next week's paper. **Presenter's duties:** three passes (Chapter 47.2); classify the abstract (§54.1); the one figure that carries the claim; two questions you could not answer; the paper's baseline. Rotate presenters; presenting is the training. Alternate a classic from `paper/` (113 papers, each with an explainer) with something recent.

**Giving feedback:** specific (quote the sentence), evidenced (what you observed and its effect on you as reader), kind (aimed at the work). *"In [place], [observation]. As a reader, [effect]. Consider [change]."* E.g., "In sentence 2, 'significantly improves training' has no test or number; I can't tell throughput from loss. Consider '1.69× throughput at 2 GPUs (one run)'." ICLR points reviewers to Dennett's "Criticising with Kindness" [from docs: [ICLR 2025 Reviewer Guide](https://iclr.cc/Conferences/2025/ReviewerGuide)]. Lead with the single highest-leverage point; twenty equal points is noise.

**Receiving it: the 24-hour rule.** Read; do not reply; wait a day (an hour for small things); then three lines: agree, disagree with evidence, next step. Waiting usually turns "they misunderstood" into "my text was unclear", which is the useful conclusion.

**Finding peers** [from docs, pages fetched 2026-10-06 and rechecked 2026-12-08]:

| Community | In its own words | Join |
|---|---|---|
| [EleutherAI](https://www.eleuther.ai/) | "help researchers without frontier-lab resources do frontier work" | Discord linked from the home page |
| [ML Collective](https://mlcollective.org/) | "a community for the genuinely curious people who are interested in getting better at doing machine learning research"; DLCT weekly reading group | open Discord and events |
| [Cohere Labs Open Science Community](https://cohere.com/research/open-science) | 5,000+ members in 100+ countries, topic subgroups | application, "reviewed on a weekly basis" |

Enter by lurking a week, then contributing something small and concrete (a reproduction number, a precise question), and showing up four weeks running (my estimate; the same rule as open source, Chapter 51).

**Mentorship.** A human mentor knows which problems matter this year; the AI mentor in `MENTOR.md` is available daily but does not. Make it cheap to say yes: one specific question with your work attached (§54.5, 16–18), act on the answer, report back. Three rounds of that is how most mentoring starts (my estimate).

---

## 54.9 Acting like a researcher, day to day

<div class="mental-model">

> **Mental model**

```text
daily: predict ─▶ run ─▶ log ─▶ explain one thing │ weekly: review ─▶ ship one thing │ monthly: re-score
```

> **In one sentence:** researchers are made by small loops repeated for years; the log is the loop's memory.
> **Misconception it replaces:** "great researchers work in heroic bursts"; sustained output comes from a pace you can keep.
> **Do this now:** block two 90-minute deep-work slots next week before anything else claims them.

</div>

**The habits.** A daily **log** entry (`code/research/research_log_template.md`: date, question, prediction, result, surprise, next); Schulman: "I create an entry for each day. In this entry, I write down what I'm doing, ideas I have, and experimental results" [from docs: [Schulman](http://joschu.net/blog/opinionated-guide-ml-research.html)]. A **prediction** before every run (your hit rate measures your taste, Chapter 48). A Friday **review**: read the week, write ten lines (findings, insights, code, next). **Ship one thing a week** (figure, script, post draft, PR, recording; Chapter 50). **Explain one thing a day** (§54.10).

**Calendar** (my estimate; keep the shape, adjust hours): four 90-minute deep-work blocks (phone elsewhere, notifications off); a daily shallow block (email, issues, abstracts); Friday review; one social research slot (reading group, a question posted). **Reading diet** (my estimate): 3–5 abstracts a day, classified in your head; one paper a week in three passes with its explainer; one classic a month; one line of notes per paper. **Saying no:** does it produce evidence for a current claim or a skill on your plan? If not: "I can't take this on before [date] without dropping [project]; could I help with [smaller thing] instead?"

**Mental health and pace.** Research has long feedback loops, frequent negative results and public criticism. The WHO describes burn-out as "a syndrome conceptualized as resulting from chronic workplace stress that has not been successfully managed": "feelings of energy depletion or exhaustion", "increased mental distance from one's job, or feelings of negativism or cynicism related to one's job", and "reduced professional efficacy" [from docs: [WHO 2019](https://www.who.int/news/item/28-05-2019-burn-out-an-occupational-phenomenon-international-classification-of-diseases)]. Watch for those three in your weekly review the way you watch a loss curve. (My estimate, not medical advice:) sleep is a research input; a negative result is data, not a verdict on you; a full day off each week improves the other six; and if exhaustion or cynicism persists for weeks, talk to a doctor or mental-health professional, as you would ask an expert about a bug you cannot fix alone. This tutorial is years of work; the plan that wins is the one you are still following in month nine.

---

## 54.10 A 6-week communication training plan

<div class="mental-model">

> **Mental model**

```text
daily 10-min explanation │ weekly whiteboard │ biweekly write-up │ monthly talk ─▶ rubrics.md ─▶ log ─▶ next drill
```

> **In one sentence:** skill comes from short, scored, repeated practice on your own material.
> **Misconception it replaces:** "I'll improve by giving talks"; only if each is scored and the weakest criterion drives the next drill.
> **Do this now:** put week 1's five recordings from `code/research/communication_plan.md` in your calendar.

</div>

The plan is `code/research/communication_plan.md` (day-by-day topics drawn from your own chapters, about 3 hours a week); the self-assessment rubrics are `code/research/rubrics.md` (2-minute explanation, whiteboard, written abstract, 10-minute talk, discussion; five criteria each, 0/1/2).

| Week | Theme | Bi-weekly write-up / talk | Gate |
|---|---|---|---|
| 1 | claims and precision (54.1) | — | median rubric A ≥ 5; one log entry with 0 forbidden words |
| 2 | three lengths, four listeners (54.2) | write-up #1, critiqued | ≥ 3 on claim precision and communication |
| 3 | derivations out loud (54.3) | talk #1 (friend) | 9–10:30 min; "what would change your mind?" in ≤ 30 s |
| 4 | discussions and questions (54.4–5) | write-up #2 | discussion drill ≥ 7/10; one public question asked |
| 5 | writing for researchers (54.6) | write-up #3 (or Ch 49's) | a stranger reproduces a number from your methods |
| 6 | the talk and the habit (54.7, 54.9) | talk #2 (most senior listener you can find) | median A ≥ 7 over last 10; talk #2 ≥ 8/10 |

At the end, re-score the "speak" row of the skills matrix (`code/research/skills_matrix.md`, Chapter 38) with the mapping in `rubrics.md`, and compare week-1 and week-6 recordings of the same topic. The difference is your evidence.

---

### 🔬 Do: an experiment, end to end

**Research move: a two-instrument comparison with a blind check.** You measure your own writing with the same instrument used on the library (a controlled comparison), then test whether the instrument agrees with what it is supposed to stand for: a cold reader recovering your claim. When two instruments disagree, you have learned something about the instrument.

**Hypothesis.** Your own abstracts (earlier chapters' 🗣 blocks) use more unsupported intensifiers and fewer numbers per 100 words than the ten library abstracts, and a §54.1 rewrite that fixes the linter score also raises what a blind reader recovers. **Prediction.** Copy your 🧠 prediction into `work/chapters/ch54/log.md` as a `Prediction:` line now, with two numbers added: your forbidden/100w ___ (library 0.75) and numbers/100w ___ (library 2.82).

**Design.** Arm A, between texts: copy at least five abstracts *you* wrote into `work/chapters/ch54/mine/` (one file each; files such as `runs/research/reference/ch10/abstract.md` are the author's references, not yours). Instrument: the same linter on both arms, so its blind spots are shared. Baseline: the library abstracts. Arm B, within one text (controls topic): your weakest abstract as `abstract_before.md` and its §54.1 rewrite as `abstract_after.md`; give each, separately and unlabelled, to two cold readers (two fresh Claude or Codex sessions, or a peer and one session) with: "In one line each, state the claim, its main number, and its limitation." Before reading their answers, write `key.md` (the right three lines); then score each reader 0–3 into `coldread.csv` (`version,rater,claim,number,limitation`). Known confounders: genre, topic (your results are numeric by nature), and a crude hedge list (it counts "about" and "only").

**Run it** **[run here]** (seconds; reads text only):

```bash
mkdir -p work/chapters/ch54/mine
.venv/bin/python code/research/claim_tools.py compare --glob "../work/chapters/ch54/mine/*.md" \
  | tee work/chapters/ch54/compare.txt
.venv/bin/python code/research/claim_tools.py lint work/chapters/ch54/abstract_before.md \
  work/chapters/ch54/abstract_after.md | tee work/chapters/ch54/lint_before_after.txt
```

**Reference output [run here].** With no reader abstracts available, the author used this repository's twelve delivery reports (`--glob "*/REPORT.md"`) as a stand-in arm, a *different genre*, which is exactly the confounder the design warns about. This is an authoring-time snapshot: the same glob now matches 61 reports, and a rerun on 2026-10-06 (review) printed `words=63505 numbers/100w= 7.16 forbidden/100w=0.04`; the library lines are unchanged:

```
library abstracts (pooled)         words= 1879 numbers/100w= 2.82 forbidden/100w=0.75 hedges/100w=0.59 forbidden=['novel', 'prove', 'significant', 'significantly', 'state-of-the-art', 'superior']
our texts (pooled)                 words=12084 numbers/100w= 6.25 forbidden/100w=0.04 hedges/100w=0.52 forbidden=['clearly', 'never', 'prove']
library abstracts containing >=1 forbidden word: 6/10
```

The within-subject arm on §54.6's DDP abstract: 3.33 → 0.00 forbidden/100w and 10.00 → 23.28 numbers/100w. No author cold read exists; that number is yours to measure.

**Metric:** forbidden words and numbers per 100 words (linter); claim/number/limitation recovered, 0–3 (cold read). **Error bar / variance source:** the per-text spread within each arm (the `per-text forbidden/100w` lines of `compare.txt`; report min and max, since each abstract is one unit) and the disagreement between your two cold readers. **What would change your mind:** if five or more of your abstracts already sit at ≤ 0.75 forbidden and ≥ 2.82 numbers per 100 words, the first half of the hypothesis is false and your next drill is structure (rubric C), not vocabulary. If `abstract_after.md` does not score at least one point higher than `abstract_before.md` with *both* readers, the rewrite improved the linter score without improving what a reader recovers: the instrument and the goal have come apart. **What this does not show:** that your claims are true (a reader can recover a false claim perfectly), that fewer intensifiers make better science, or anything about abstracts in general; two readers and one rewrite are a probe, not a study.

| Arm | Texts | Numbers/100w (min–max) | Forbidden/100w (min–max) | ≥ 1 forbidden | Cold read, reader 1 / 2 |
|---|---|---|---|---|---|
| Library abstracts | 10 | 2.82 (pooled) | 0.75 (pooled) | 6/10 | — |
| Your abstracts | | | | | — |
| Yours, before / after rewrite | 1 / 1 | | | | |

**Analysis.** (1) Is the difference between arms larger than the per-text spread within each arm? (2) Which forbidden word do *you* reach for, and in claims about your work or about others'? (3) Olsson's abstract has no numbers yet is precise: what makes it so? (4) Find a vague sentence the linter scores clean, and check whether your cold readers tripped on it.

### 🛠 Build: the artefact

`work/chapters/ch54/`: `mine/`, `compare.txt`, `abstract_before.md`, `abstract_after.md`, `key.md`, `coldread.csv`, `lint_before_after.txt`, `talk_outline.md` (template filled for your best result or Chapter 49), `abstract.md` (your 150-word abstract of this experiment), `log.md`, `recordings.md`; one line in `work/chapters/README.md`. Compare with the author's worked files in `runs/54/` (`compare.txt`, `abstract_ddp_draft.md`, `abstract_ddp.md`); compare, do not copy. Check:

```bash
d=work/chapters/ch54  # the done-when check; mine/ is empty until you copy your own abstracts
[ "$(ls $d/mine/*.md 2>/dev/null | wc -l)" -ge 5 ] && grep -q 'per-text forbidden/100w, ours' $d/compare.txt \
  && .venv/bin/python code/research/claim_tools.py lint $d/abstract_after.md | grep -q "forbidden=\[\]" \
  && test $d/key.md -ot $d/coldread.csv && [ "$(grep -c '^after,' $d/coldread.csv)" -ge 2 ] \
  && test -s $d/talk_outline.md \
  && ! .venv/bin/python code/research/render_template.py $d/talk_outline.md 2>&1 >/dev/null | grep -q 'unfilled' \
  && grep -Eq '^Prediction:[[:blank:]]*[^_[:space:]]' $d/log.md \
  && grep -Eiq '^Prediction score:.*\b(hit|near|miss)\b' $d/log.md \
  && [ "$(wc -w < $d/abstract.md)" -ge 120 ] && ! grep -q 'We audited the claim language of ten' $d/abstract.md \
  && echo 'Chapter 54 done-when: PASS' || echo 'Chapter 54 done-when: FAIL'
```

**Done when:** that command prints PASS. On a fresh clone it fails (no `mine/`), and it keeps failing until five of your abstracts are measured, the rewrite lints clean, both readers scored the rewrite against a key written first, the talk outline has no unfilled slots, the log holds a scored prediction, and the abstract is your own.

### 🗣 Speak: explain it out loud

**(1) 2-minute skeleton:** *claim* "my abstracts carry ___ forbidden words per 100 against the library's 0.75, and my rewrite raised blind recovery from ___ to ___ of 3"; *why* "abstracts are where claims travel furthest from their evidence"; *evidence* "per-text spread ___ to ___; readers 1 and 2 scored ___ and ___"; *caveat* "a word-list linter, five of my own texts, two readers, one rewrite."

**(2) Whiteboard:** in 8 minutes, derive $T(W)$ for ring all-reduce, plug in the DDP gradient, and state the bandwidth that 69 ms would require; then draw the observation → claim → interpretation → belief ladder with one tutorial example per rung.

**(3) 150-word abstract** of *your* result in `work/chapters/ch54/abstract.md`. The author's abstract of the library audit is a model of structure, not text to copy:

> We audited the claim language of ten widely cited machine-learning abstracts from the tutorial's library (Transformer, scaling laws, Chinchilla, FlashAttention, LoRA, DPO, large-batch SGD, ZeRO, Pre-LN, induction heads) with a word-list linter and a manual sentence classification. Six of the ten contain at least one intensifier from our list; "significantly" appears six times, never next to a statistical test. Only one abstract states a limitation explicitly, and it is also the one that names its evidence type per scope (causal for small models, correlational for large). Number density ranges from 0 to 13 numbers per abstract and does not by itself track precision: the most carefully hedged abstract contains no numbers. Our linter cannot separate justified uses (a proof) from unjustified ones, and the sample is small and hand-picked; we make no claim about abstracts in general.

**(4) Discussion questions.**
- *"Isn't 'significantly' just normal English?"* — *In a field where it has a statistical meaning, readers cannot tell which you mean. Replacing it with the effect size costs a few words and makes the claim checkable.*
- *"Ten abstracts you picked. What breaks this?"* — *Selection: famous papers may be more or less careful than typical ones. A random sample of 50 abstracts from one venue-year, linted the same way, tests whether 6/10 is typical, in about ten minutes.*
- *"Is a writer with zero intensifiers a better scientist?"* — *No. The linter measures vocabulary, not whether the claim matches the evidence; rubric dimension 3 needs a reader checking numbers. Vocabulary is a symptom, not the disease.*

**The senior-researcher follow-up** — the question that comes after your two minutes: “Your cold readers were language models that read fluent text well. Would a tired reviewer at 11 pm recover the same three lines?” *A good answer separates what the probe shows (the information is present and findable in the text) from what it does not (salience under time pressure). It proposes a harder condition that costs minutes: a 20-second exposure, or the abstract shown with the first and last sentences removed, and predicts which of your two versions degrades more.*

### 📓 Act: the researcher's log

Write the entry in `work/chapters/ch54/log.md`:

```text
Date: ____            chapter: 54
Question: do my abstracts carry more unsupported words / fewer numbers than the library's, and does fixing that help a blind reader?
Prediction: library abstracts with ≥1 forbidden word __/10; mine more/fewer; my forbidden/100w __; numbers/100w __
Result: library 6/10; mine __ (range __–__); before/after lint __ → __; cold read before __,__ after __,__
Surprise: ____
Prediction score: hit / near / miss — (criterion below)
Next: next week's drill (weakest rubrics.md criterion): ____
Critique: (paste critique and my 3-line response)
```

**Score the prediction:** part (a) is a **hit** for 5–7, **near** for 4 or 8, **miss** otherwise; score part (b) (more or fewer than the library) hit or miss, and write both on the `Prediction score:` line. Do not edit the prediction after the table.

**Submit for critique** with the fixed prompt and [the rubric](../code/research/rubric.md) (or the abstract-only variant in `code/research/critique_prompt.md`); save the critique and your three-line response in `work/chapters/ch54/log.md`:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch54/log.md ABSTRACT=work/chapters/ch54/abstract.md \
  RESULTS=work/chapters/ch54/lint_before_after.txt RAW=work/chapters/ch54/compare.txt \
  > work/chapters/ch54/critique_prompt.txt
```

**Open questions:** (1) Why did Goyal et al. reach ~90 % at 256 GPUs and your run 0.33 at 4? List the differences before reading [the large-batch explainer](../paper/explainers/goyal_linear_scaling_rule_1706.02677.md). (2) What would a causal test of induction heads in a large model look like? [Olsson et al.](../paper/explainers/olsson_induction_heads_2209.11895.md), [Chapter 20](20_inside_a_trained_transformer.md). (3) Does a linter-clean abstract survive peer review better, or is reviewer trust driven by structure ([Gopen and Swan](../paper/explainers/gopen_scientific_writing_1990.md), [Chapter 63](63_evaluating_research_claims.md))? (4) How does the DDP abstract become a post people read? [Chapter 50](50_producing_public_work.md).

---

## ✅ Check yourself

1. Rewrite "Our method significantly outperforms the baseline" as a researcher sentence and name the five companions of its number. *(E.g. "Validation loss 2.906 vs 3.018 nats/char for LR 1e-3 vs 3e-3, 99K-param lab GPT, 200 steps, one seed each; baseline seed std 0.010." Unit, condition, comparison, uncertainty, and which number: best or final.)*
2. Why does the DDP table show two efficiencies at 4 GPUs (0.331, 0.278), and which do you report? *(Cumulative tokens/s at step 100, including start-up, vs steps 25–100 only. Report the one that answers your question, name it, preferably show both; the interval one is the fair measure of per-step cost.)*
3. Distinguish "we observe", "consistent with" and "we prove". *(A measured fact under stated conditions; an interpretation that fits but whose mechanism is untested; a mathematical result. A verb stronger than the evidence over-claims; weaker under-claims.)*
4. What are the five parts of a whiteboard derivation, and which are skipped most? *(Goal; named objects with shapes/units; ≤ 5 steps; units and limits checked; a so-what tied to a number. The check and the so-what, which are what turn a derivation into a test.)*
5. A senior calls your result "just the usual effect". How do you disagree well? *(Acknowledge; bring a number the usual effect does not predict; state what would distinguish the views; offer to run it. E.g. the same model's 0.80 interval efficiency at 2 GPUs argues against model size alone.)*
6. Why is "did you try X?" usually weak, and how do you fix it? *(It hides your reason. Add the reason and the prediction: "If it's host contention, four independent jobs should slow down too; did you run that?")*
7. A reviewer asks for an experiment you cannot afford. What do you do? *(Run an affordable version if one exists, narrow the claim to what the evidence supports, add the gap to the limitations with its cost, and say so in the response: Pattern C.)*
8. What does a stand-alone figure caption contain, in order? *(The conclusion; what is plotted, with units; conditions (model, data, hardware, steps); uncertainty (seeds, spread).)*

## Sources

Every page below was opened on 2026-12-08 and the quoted words were found on it. The matching phrases are recorded in `runs/review_20261208/aud-47-55/sources_checked_53_55.md`.

**Primary sources**

1. Olah and Carter, "Research Debt", Distill (2017). https://distill.pub/2017/research-debt/ — 🧠 Think.
2. Hamming, "You and Your Research", transcription of the Bell Communications Research Colloquium Seminar, 7 March 1986. https://www.cs.virginia.edu/~robins/YouAndYourResearch.html — 🧠 Think, §54.4.
3. NeurIPS, "Paper Checklist Guidelines". https://neurips.cc/public/guides/PaperChecklist — 🧠 Think, §54.6.
4. Schulman, "An Opinionated Guide to ML Research" (written December 2017 for the OpenAI Fellows program). http://joschu.net/blog/opinionated-guide-ml-research.html — §54.4, §54.9.
5. ICLR, "ICLR 2025 Reviewer Guide". https://iclr.cc/Conferences/2025/ReviewerGuide — §54.4, §54.8.
6. NVIDIA, "L40S GPU" product page (specification line "PCIe Gen4 x16: 64GB/s bidirectional"). https://www.nvidia.com/en-us/data-center/l40s/ — §54.2.
7. Peyton Jones, "How to give a great research talk" (slides, Microsoft Research). https://www.microsoft.com/en-us/research/wp-content/uploads/2016/07/How-to-give-a-great-research-talk.pdf — §54.7.
8. MIT OpenCourseWare, RES.TLL-005 "How to Speak" (Patrick Winston). https://ocw.mit.edu/courses/res-tll-005-how-to-speak-january-iap-2018/ — §54.7.
9. World Health Organization, "Burn-out an 'occupational phenomenon': International Classification of Diseases" (28 May 2019). https://www.who.int/news/item/28-05-2019-burn-out-an-occupational-phenomenon-international-classification-of-diseases — §54.9.
10. EleutherAI home page. https://www.eleuther.ai/ — §54.8.
11. ML Collective home page. https://mlcollective.org/ — §54.8.
12. Cohere Labs, "Open Science Community". https://cohere.com/research/open-science — §54.8.
13. Goyal et al., "Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour" (2017), abstract. https://arxiv.org/abs/1706.02677 — §54.1, §54.2, §54.5.
14. Hoffmann et al., "Training Compute-Optimal Large Language Models" (2022), abstract. https://arxiv.org/abs/2203.15556 — §54.7.
15. The ten abstracts classified in §54.1: each paper's own text, extracted by `claim_tools.py abstracts` from the PDFs under `paper/`.

**Secondary sources to expand with**

- Gopen and Swan, "The Science of Scientific Writing" (1990): reader expectations and sentence positions ([explainer](../paper/explainers/gopen_scientific_writing_1990.md)).
- Whitesides, "Writing a Paper" (2004): outline first ([explainer](../paper/explainers/whitesides_writing_paper_2004.md)).
- Mensh and Kording, "Ten simple rules for structuring papers" (2017) ([explainer](../paper/explainers/mensh_structuring_papers_2017.md)).
- Peyton Jones, "How to write a great research paper" ([explainer](../paper/explainers/peyton_jones_write_paper_2016.md)).
- Williams and Bizup, *Style: Lessons in Clarity and Grace*: a textbook for the sentence-level habits of §54.6.
- Tufte, *The Visual Display of Quantitative Information*: figures and captions.

**Unverified claims**

- The L40S page states the PCIe interface; "no NVLink" is the absence of an NVLink entry in that specification table, not a sentence on the page.

Previous: [Chapter 53: The path to a top research lab: roles, signals, preparation ←](53_path_to_a_research_lab.md)

Next: [Chapter 55: Safety, alignment and responsible research →](55_safety_alignment_and_responsible_research.md)
