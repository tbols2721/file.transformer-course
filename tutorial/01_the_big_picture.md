# Chapter 1: The big picture

> **Level:** 101. Assumes [Chapter 0](00_foundations_ai_ml_deep_learning.md) (what AI, machine learning and neural networks are). No math or coding experience needed; you will paste a handful of commands.
> **Goal:** Say what a Transformer is in one sentence and one paragraph; run one three ways (attention on a toy, a pretrained GPT-2, a model you train); know the history before and after the 2017 paper, how the research field works, and where this program takes you; start the research log you will keep throughout.
> **Code:** `code/01_first_taste.py` (subcommands `attention`, `generate`, `train`, `repetition`, `arithmetic`; `--smoke` for a seconds-long check), `code/test_first_taste.py`. · notebook: [notebooks/nb01_the_big_picture.ipynb](../notebooks/nb01_the_big_picture.ipynb)

Previous: [Chapter 0: Foundations ←](00_foundations_ai_ml_deep_learning.md)

---

This chapter is the map: everything later (the math, the code, the GPU work, the research) lands in a frame you build here. It tells you what you are about to learn, lets you *touch* a Transformer before you study one, tells the story of how the field got here, and starts the habits (predict, measure, write down, get critiqued) that turn a learner into a researcher. Read it in one or two sittings and run the commands in §1.3; they take about five minutes of machine time. Do not try to master every term on first contact: the glossary in §1.7 says which chapter teaches each one properly.

Labels used throughout the program:

| label | meaning |
|---|---|
| **[run here]** | output pasted from a run on the tutorial's reference machine (x86 CPU, 4 threads, PyTorch 2.14.1+cpu, transformers 5.18.0, NumPy 2.5.3). You should get the same numbers; timings will differ. |
| **[from docs]** | a fact taken from a paper or web page, with its link |
| **(my view)** | the author's opinion. Treat it as a claim to test, not a fact |
| **(unverified)** | something we could not check |

### 🧠 Think: the question behind this chapter

**The question.** In 2016 the best translation systems were recurrent neural networks (LSTMs; Chapter 5) that read a sentence one word at a time, with an "attention" add-on that let them look back at the source; Google had just put one into production ([GNMT](https://arxiv.org/abs/1609.08144); [explainer](../paper/explainers/wu_gnmt_1609.08144.md)). The working belief was that *order is processed by recurrence*. A group at Google asked the opposite: **what if you delete the recurrence and keep only the attention?** ([Vaswani et al. 2017](https://arxiv.org/abs/1706.03762); [explainer](../paper/explainers/attention_is_all_you_need_1706.03762.md)).

**What was believed before.** Attention was a helper bolted onto an RNN: "in all but a few cases" it was "used in conjunction with a recurrent network" (paper, §1). Removing the RNN looked like removing the part that understood order.

**Your predictions.** You do not need to know anything yet; the point is to commit before you see evidence.

1. *History:* if you had been a reviewer in 2017, would you have bet that an attention-only model would beat the best LSTM systems at translation? Yes/no, and one sentence why.
2. *Measurement (tested in the 🔬 experiment):* a pretrained language model (GPT-2) continues five prompts for 100 tokens. What fraction of 4-token windows in its output exactly repeat an earlier window, when it always picks its most likely next token ("greedy"), and when it picks at random in proportion to its probabilities ("temperature 1.0")?

Prediction: greedy ____ , temperature 1.0 ____ (numbers between 0 and 1; write them in your log before continuing; §1.9 creates the log, use paper until then).

---

## 1.1 The one-sentence answer, and the one-paragraph one

**🧭 Mental model**

```
 input tokens        "The"   "cat"   "sat"   "on"   "the"   "mat"
                       │       │       │      │       │       │
 one attention layer   ●───────●───────●──────●───────●───────●     every token looks at every
                       ╲ ╳ ╳ ╳ ╳ ╳ ╳ ╳ ╳ ╳ ╳ ╳ ╳ ╳ ╳ ╳ ╳ ╳ ╳ ╱     other token (all at once) and
                       │       │       │      │       │       │     takes a weighted mix of them
 per-token "thinking"  ■       ■       ■      ■       ■       ■     (a small network per token)
                       │       │       │      │       │       │
                     ... repeat N times (6 in the paper) ...
                       │       │       │      │       │       │
 output                one vector per token, now "in context"  → used to predict / translate
```

- **One sentence:** a Transformer is a stack of rounds in which every token gathers information from every other token (attention), then processes what it gathered on its own (a feed-forward network).
- **Misconception it replaces:** "the model reads text left to right like a person." Inside one layer, all tokens are processed *at the same time*; order is supplied as extra information (positions), not by reading in order.
- **Do now:** count the arrows. With 6 tokens, how many (looker, looked-at) pairs does one attention layer score? (Answer: 6 × 6 = 36. With 1,000 tokens it is 1,000,000. Remember this; it is the Transformer's main cost, §1.6.)

### The one sentence

> **A Transformer is a neural network that reads a whole sequence at once and lets every element decide how much to "pay attention" to every other element.**

It was introduced in the 2017 Google paper **"Attention Is All You Need"** (Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin; the PDF is `paper/attention_is_all_you_need_1706.03762.pdf`, first posted to arXiv on 12 June 2017 [from docs: https://arxiv.org/abs/1706.03762]). PDFs are not stored in git, so a fresh clone lacks it: save it from that arXiv page into `paper/` (the plain-text copy `paper/attention_is_all_you_need.txt` is in the repository), and fetch the other papers the chapters cite with `.venv/bin/python paper/download_papers.py` (`--list` shows them first). Almost every large AI system you have heard of since 2018 is a Transformer or contains Transformer blocks: GPT, Claude, Llama, Gemini, BERT, T5, Whisper (speech; [arXiv 2212.04356](https://arxiv.org/abs/2212.04356)), Vision Transformers (images; [arXiv 2010.11929](https://arxiv.org/abs/2010.11929)), and AlphaFold 2 (protein structure, whose "Evoformer" uses attention; [Jumper et al., *Nature* 2021](https://www.nature.com/articles/s41586-021-03819-2); Chapter 26.11).

### The one paragraph

A Transformer turns text into a list of **tokens** (word pieces; Chapter 5 and 14), and each token into a list of numbers called an **embedding** (a vector; Chapter 2). It then runs the same two steps several times. In the **attention** step, each token computes three vectors from its embedding: a **query** ("what am I looking for?"), a **key** ("what do I contain?") and a **value** ("what will I hand over if chosen?"). Each token compares its query with every token's key, turns those similarity scores into weights that sum to 1 (with the **softmax** function; Chapter 2.9), and replaces itself with the weighted average of everyone's values. In the **feed-forward** step, each token passes its new vector through a small neural network of its own. Around each step there is a **residual connection** (add the step's output to its input, so the original information is carried forward) and **normalization** (keep the numbers at a stable scale; Chapter 3). After N rounds, each token's vector describes that token *in the context of the whole sequence*. A final layer turns those vectors into a prediction: in the original paper, the next word of a German translation; in GPT-style models, the next token of the text. The model is trained by showing it billions of examples and nudging its parameters (the numbers inside the matrices) to make the right prediction more likely (Chapter 0 introduced this loop; Chapter 3 builds it by hand).

That paragraph uses every idea in the paper's Figure 1. By Chapter 9 you will have typed each of them yourself.

### What the paper was actually about

The paper is about **machine translation** (English → German, English → French), a **sequence-to-sequence** problem (*sequence transduction* in the paper's words):

```
input sequence  :  "The cat sat on the mat ."
output sequence :  "Die Katze saß auf der Matte ."
```

Lengths and word order differ, so word-by-word translation fails. The original Transformer therefore has two halves: an **encoder** that reads the whole input and builds a representation of every input token *in context*, and a **decoder** that writes the output one token at a time, looking at the encoder's representations (cross-attention) and at what it has written so far (masked self-attention: no peeking at future output). Later models kept one half: **encoder-only** models (BERT) for understanding text you already have, **decoder-only** models (GPT, Llama, Claude) for generating it, trained on one task, "predict the next token", over enormous amounts of text (§1.7).

---

## 1.2 What you are going to be able to do

**🧭 Mental model**

```
 Part I    the paper, from zero                (Ch 0–13)   "I can derive it and type it"
 Part II   go deep: math, labs, inside models  (Ch 14–26)  "I can build a modern GPT and see inside it"
 Part III  the machine: Linux, Spark, CUDA     (Ch 27–35)  "I can make a GPU do it fast"
 Part IV   experiments and the capstone        (Ch 36–38)  "I can run, track and scale real training runs"
 Part V    the engineering a lab expects       (Ch 39–46)  "data, numerics, eval, serving, debugging"
 Part VI   becoming a researcher               (Ch 47–54)  "I can find, test, write up and defend a new result"
```

- **One sentence:** the program goes from "what is a vector" to "I produced and communicated an original, reproducible result", and each Part adds a capability you can demonstrate.
- **Misconception it replaces:** "understanding Transformers means reading about them." Here understanding means four demonstrable abilities (below).
- **Do now:** pick the item in the list below you most want to be able to do, and write it in your log as "why I am doing this".

### The promise

By the end you will have done each of these yourself, on your own machine, with your own logs:

- **Build the paper's model from scratch**, every component typed from an empty folder and checked (Chapter 9), its math derived (Chapter 8), every gradient written by hand in NumPy (Chapter 15).
- **Train it on a GPU and reproduce the paper's BLEU** (the translation-quality score, Chapter 10.9): the full English→German pipeline (Chapter 23), run for real in your capstone (Chapter 37).
- **Build a modern GPT**, Llama-style, and train it with the modern recipe (Chapter 19).
- **Look inside a trained model** and test claims about its heads with ablations (Chapter 20).
- **Profile and scale it**: predict memory and time with a pencil, measure them on the DGX Spark, write a GPU kernel, train on several GPUs (Chapters 22, 28–32, 36).
- **Turn it into an assistant** with SFT, a reward model, RLHF and DPO (Chapters 24, 43), then **quantize and serve it** (Chapters 33, 41).
- **Run your own experiments** with configs, sweeps, tracking and the statistics that separate an effect from noise (Chapters 36, 42), and **reproduce papers**, including a small scaling-law study (Chapter 49).
- **Do original research, communicate it, and know the path to a lab** (Chapters 47–54).

| Part | Chapters | what you can do afterwards | est. hours |
|---|---|---|---|
| **I. The paper, from zero** | 0–13 | explain, derive and build the 2017 Transformer; train it to 100 % on a toy task; use pretrained models | 80–120 |
| **II. Going deeper** | 14–26 | tokenizer, manual backprop, a modern GPT, interpretability, post-training, efficient attention, multimodal | 150–220 |
| **III. The machine** | 27–35 | remote Linux GPU work; the Spark from silicon to container; CUDA/Triton; profiling; serving; renting cloud GPUs | 60–100 |
| **IV. Experiments and capstone** | 36–38 | tracked experiments from one GPU to many; your capstone runs on the Spark and on rented H200s | 60–120 + GPU time |
| **V. Engineering depth** | 39–46 | data pipelines, numerics, quantization, evaluation, RL, debugging, reading real code, Hugging Face | 100–150 |
| **VI. Becoming a researcher** | 47–54 | how research works, taste, reproductions, public work, open source, your project, the path to a lab | 150+ |

Hours are estimates **(my view)** for a learner who types the code and does the experiments. The chapter-by-chapter roadmap is at the end of this chapter; Chapter 38 turns it into schedules.

### Honest expectations

**Time.** Roughly 600–800 hours end to end **(my view)**: more than a year at 10 hours a week, comparable to a graduate course sequence plus a first research project, which is what it replaces.

**The curve is not smooth.** Chapters 0–7 are gentle. Chapter 8 (proofs) and Chapter 15 (manual backprop through a whole Transformer) are the first walls, Chapter 31 (GPU kernels) the next, and Part VI is a different kind of hard: nobody knows the answer. Expect each wall to feel impossible for a week and obvious a month later. That is normal.

**What "deep understanding" means here: the four tests.**

| test | what it looks like | practised in |
|---|---|---|
| **Derive it** | from a blank page, write the equation and say why each term is there (why divide by $\sqrt{d_k}$?) | Chapters 2, 8, 15–18 |
| **Build it** | from a blank terminal, write working code with tests | Chapters 4, 9, 14, 19, 31 |
| **Measure it** | predict a number, run the experiment, compare | every 🔬 block; Chapters 20, 22, 36, 42 |
| **Explain it** | two minutes out loud to a smart non-expert, then survive their questions | every 🗣 block; Chapter 54 |

"I read it and it made sense" is the feeling of recognition, not of recall. The four tests are the cure, and **the learning is in the doing**: type the code (do not paste it) the first time, run it, change one thing, predict, run again. A rule of thumb **(my view)**: if a session produced no new line in your research log, you read; you did not study.

---

## 1.3 A first taste, hands on (15 minutes)

**🧭 Mental model**

```
 (a) attention         4 hand-made tokens ──► weights table (who looks at whom)          NumPy, 1 s
 (b) a trained model   your prompt ──► GPT-2 (124M numbers, trained by OpenAI) ──► text  PyTorch, 3 s
 (c) training          random model ──► 600 small corrections ──► a model that "writes"  PyTorch, ~60 s
```

- **One sentence:** a language model is a function from "the text so far" to "a probability for every possible next token", and training is the process of adjusting its numbers until those probabilities match real text.
- **Misconception it replaces:** "a language model retrieves or looks up answers." It produces a probability distribution over the next token, one token at a time; everything else (sentences, answers, mistakes) is built from that.
- **Do now:** run the three commands below before reading the explanations. Look at the output first and form your own guess about what happened.

You need the project set up (the [README quick start](../README.md#quick-start); Chapter 4.2 explains every command in it). All commands are run from the repository's root folder. `OMP_NUM_THREADS=4` limits PyTorch to four CPU threads so your timings are comparable to the ones below.

### (a) Attention in a few lines of NumPy

`code/01_attention_numpy.py` (the script Chapter 6 walks through) contains the core function of the whole paper. Here it is with its docstrings and debug printing removed:

```python
def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def scaled_dot_product_attention(Q, K, V, mask=None, verbose=False):
    d_k = Q.shape[-1]
    scores = Q @ K.swapaxes(-1, -2) / np.sqrt(d_k)  # (n_q, n_k) similarity
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)  # forbidden -> weight 0
    weights = softmax(scores, axis=-1)  # each row sums to 1
    out = weights @ V  # weighted average of values
    return out, weights
```

Twelve lines; you will be able to write them from memory by Chapter 6. `code/01_first_taste.py attention` feeds them four hand-made tokens (the numbers are in its `toy_qkv()` function). Each token's **key** says what it is (dimension 0 = "I am a thing", dimension 1 = "I am an action"), and each **query** says what it is looking for: `the` and `sat` look for a thing, `cat` and `down` look for an action. The values are one-hot (a 1 in the token's own slot), so the output row literally shows the mixture.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/01_first_taste.py attention
```

**[run here]**

```
========================================================================
(a) Attention on 4 tokens: who looks at whom?
========================================================================
Each row is one token's 'attention budget' (it sums to 1) spread over the columns.

query \ key      the     cat     sat    down   row sum
        the     0.07    0.84    0.05    0.05     1.00
        cat     0.05    0.05    0.81    0.10     1.00
        sat     0.07    0.84    0.05    0.05     1.00
       down     0.05    0.05    0.81    0.10     1.00

Output for 'sat' = its weights times the one-hot values: [0.07 0.84 0.05 0.05]
Strongest link per token: {'the': 'cat', 'cat': 'sat', 'sat': 'cat', 'down': 'sat'}
```

**What just happened.** Every token scored every other token by how well its query matched their key, and turned the scores into a budget of 1.00 to spend. `sat` was looking for a thing; `cat` is the only strong thing, so `sat` spent 0.84 of its budget on `cat`, and its output vector is now 84 % "cat". In a real model nobody hand-makes the queries and keys: they are computed from each token's embedding by matrices the model *learns*, and there are many such patterns (called **heads**) running side by side in every layer. Nothing else in the Transformer is as important as this table. Chapter 6 computes one by hand with a pencil; Chapter 20 finds tables like it inside GPT-2 that implement real behaviours.

### (b) A real language model writes text

GPT-2 small is a decoder-only Transformer released by OpenAI in 2019 (§1.5). It is small by today's standards, which is why it runs in seconds on a CPU. The script loads it with the Hugging Face `transformers` library (Chapter 11). If it is not in your cache yet, the first run downloads it once (the weights file is 523 MB [run here: `du -sh` of the cached `model.safetensors`]).

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/01_first_taste.py generate
```

**[run here]**

```
========================================================================
(b) A pretrained language model (GPT-2 small) continues a prompt
========================================================================
GPT-2 small: 124,439,808 parameters, vocabulary 50,257 tokens
prompt: 'The meaning of life is' -> 5 tokens [464, 3616, 286, 1204, 318]
as text pieces: ['The', ' meaning', ' of', ' life', ' is']

The model's whole output is a probability for every possible next token.
Top 5 candidates for the token after the prompt:
        ' not'  0.109
         ' to'  0.083
        ' the'  0.051
       ' that'  0.048
          ' a'  0.040

GREEDY (always the top token), 40 new tokens:
  The meaning of life is not the same as the meaning of death.

The meaning of life is not the same as the meaning of death.

The meaning of life is not the same as the meaning of death
SAMPLED (temperature 1.0, seed 0):
  The meaning of life is a fundamental seven-sixth level of "tree of life." Once that third level of "tree" is recognized by any of can so far become difficult to define in a meaningful way, Sanskrit may
SAMPLED (temperature 1.0, seed 1):
  The meaning of life is up to shape – there is no end in sight, no end about which all can be seen. So from the above it I suspect that you begin at the base and extend and balloon and move farther
[3.0 s for 3 generations on CPU]
```

**What just happened.** The prompt became five **token IDs** (each a row number in a table of 50,257 word pieces; note that the space is part of the token: `' meaning'`). The model's entire output, for one step, is a probability for each of those 50,257 tokens: `' not'` got 0.109, the most of any. Text generation is a loop: pick a token, append it, ask again. **Greedy** decoding always picks the top token, and here it falls into a loop, repeating the same sentence; this is a well-known failure of greedy decoding, and you will measure it properly in the 🔬 experiment below. **Sampling** picks randomly in proportion to the probabilities (the *temperature* rescales them first; 1.0 means unchanged), so it never loops, but it wanders ("Sanskrit may"). Notice what is *not* here: no database, no lookup, no understanding of "meaning of life" beyond what predicting internet text required. That is what "a language model" means. Chapter 10 teaches decoding; Chapter 16 explains temperature as information theory; Chapter 24 shows how the same kind of model is turned into an assistant.

### (c) Train a small GPT from random numbers, in about a minute

Now the opposite: a model that starts knowing nothing. The script builds the Chapter 19 lab GPT (751,744 parameters, 4 layers) and trains it on the text of the paper itself, character by character, for 600 steps. At three checkpoints it prints a sample that starts from "The Transformer ".

[Chapter 55 §55.5](55_safety_alignment_and_responsible_research.md#555-responsible-data-licences-consent-pii-and-memorization) returns to what a model trained on a small text memorizes, and why that is a responsibility.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/01_first_taste.py train
```

**[run here]**

```
========================================================================
(c) Train a small GPT from random weights on the paper's own text
========================================================================
data: 39,652 characters of 'Attention Is All You Need', vocabulary 104 characters
model: 751,744 parameters, 4 layers; batch 32 x 128 characters
a model that knows nothing scores loss ln(104) = 4.64

 step train loss  val loss   time
    0          -     4.695     0s
--- sample at step 0 ---
The Transformer 7777sssÇÇÇ••Q√66•••(••(UUUUyyUUUUUUQ,,,,,,66LL/(qnnUgTQQ,,,&&&&&&&v−W==W∞∞????∗∗∗∗∗∗DDVnnUUUggguuu•u5+++FTTTDD∗∗∗∗∗∗∗??P

   50      2.643     2.859     5s
  100      2.178     2.511    10s
  150      1.511     2.343    15s
--- sample at step 150 ---
The Transformer transfuction in to the attention of sequence retween it the sub- weight transing, in stacks. AA the learns of the byingu

  200      1.254     2.378    20s
  250      1.104     2.480    24s
  300      0.865     2.579    29s
  350      0.689     2.749    34s
  400      0.521     2.940    39s
  450      0.404     3.112    44s
  500      0.318     3.209    50s
  550      0.242     3.346    55s
  600      0.217     3.433    61s
--- sample at step 600 ---
The Transformer to problems in massing in various tasks, the dot product, query and a set of key-value pairs to an output sequence of sy

trained 600 steps in 61 s
```

(We ran this twice; every loss and sample was identical, because every random choice is seeded. Only the timings changed: 61 s and 65 s.)

**What just happened.** The **loss** measures how surprised the model is by the true next character (it is the cross-entropy, Chapter 2.12 and Chapter 16; lower is better). A model that guesses uniformly among 104 characters scores ln(104) = 4.64, and the untrained model scores 4.695: it knows nothing, and its sample is noise. By step 150 it has learned spelling-like patterns and common words ("the attention of sequence") from the paper's text. Then something important happens: the **train loss** (measured on the 90 % of the text it learns from) keeps falling to 0.217, but the **validation loss** (measured on the last 10 %, which it never trains on) bottoms out at 2.343 at step 150 and then *rises* to 3.433. The step-600 sample reads better because it is partly *recalled*: "query and a set of key-value pairs to an output" is copied verbatim from the paper (§3.2). The model is memorizing its 35,686 training characters (the first 90 % of the 39,652) instead of learning English. This is **overfitting** (Chapter 0 introduced it); the main cure is far more data, which is why real models train on trillions of tokens. You have just seen the most important habit in this field in action: **the number you optimize (train loss) is not the number you care about (held-out loss), so always measure both.** Put as a research question: *did the model learn English, or memorize the paper?* The measurement that answers it is the pair of curves above: validation loss bottoming out at 2.343 at step 150 while train loss keeps falling. That rules out "it kept learning English after step 150"; it does not tell you whether more data or a smaller model would fix it (open question 4 in the 📓 block). Chapter 19 trains this model properly; Chapter 44 is a gallery of training-run bugs that start exactly like this.

### 🔬 Do: an experiment, end to end

You saw greedy GPT-2 repeat itself once. One example is an anecdote. Here is how a researcher turns it into a measurement.

- **Question.** Does greedy decoding make GPT-2 repeat itself more than sampling does, and by how much?
- **Hypothesis.** Greedy decoding gets stuck in loops: once a phrase is likely, repeating it makes it likelier still. Sampling escapes because it sometimes picks a less likely token.
- **Prediction.** You wrote two numbers in the 🧠 block. Do not change them now.
- **Research move: turn an anecdote into a controlled comparison.** One looping greedy sample is a story; the same model, the same five prompts and the same token budget, with only the decoding rule changed and three seeds per sampled setting, is a measurement. Run the command before you read the reference output under it.
- **Metric.** *Repeated 4-gram fraction*: of all windows of 4 consecutive tokens in the 100 generated tokens, the fraction that already appeared earlier in the same output. 0.0 means no exact 4-token repeats; 0.5 means half of all windows are repeats. (`repeated_ngram_fraction` in `code/01_first_taste.py`, 10 lines; read it.)
- **Design.** Independent variable: temperature ∈ {0 (greedy), 0.7, 1.0}. Held fixed (controls): the model (GPT-2 small), 5 fixed prompts on different topics, 100 new tokens, no top-k or top-p truncation, our own decoding loop (so no library defaults change the result). Seeds: greedy is deterministic (one run per prompt); each sampled setting runs 3 seeds per prompt, 15 runs per temperature. Baseline: greedy is the baseline.
- **Command** (about 90 s on 4 CPU threads; `--out` saves the table into your portfolio folder):

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/01_first_taste.py repetition --out work/chapters/ch01
```

**Reference output [run here]** (abridged: the per-run lines are omitted here; the script prints all 35):

```
5 prompts x 100 new tokens; sampled settings use seeds [0, 1, 2]

Fraction of 4-token windows that are repeats (0 = no repetition):

| prompt | greedy | T=0.7 | T=1.0 |
|---|---|---|---|
| 1 | 0.49 | 0.01 | 0.00 |
| 2 | 0.74 | 0.03 | 0.00 |
| 3 | 0.35 | 0.01 | 0.00 |
| 4 | 0.86 | 0.02 | 0.00 |
| 5 | 0.43 | 0.04 | 0.00 |
| **mean** | **0.58** | **0.02** | **0.00** |

Example continuations of prompt 1:
--- greedy ---
The history of artificial intelligence began in the late 1960s, when the computer was first developed. The first computer was designed by a group of researchers at the University of California, Berkeley. The computer was designed to be able to perform tasks that were difficult to perform in real life. The computer was designed to be able to perform tasks that were difficult to perform in real life. The computer was designed to be able to perform tasks that were difficult to perform in real life. The computer was designed to be able to perform tasks that were

--- T=0.7 ---
The history of artificial intelligence began with the invention of the telephone in the late 18th century. [...]

--- T=1.0 ---
The history of artificial intelligence began along this seemingly routine corridor along the southern "tree" of the Eel River, and moved out slowly along its length to the canoes and colonies of the small sailboats carrying hens inland.<|endoftext|>Lewontin Sexual Abuse Survivor Visits Rio Grande Valley [...]

[88 s on CPU]
```

The single worst sampled run was prompt 5 at T=0.7, seed 2: 0.103. Every T=1.0 run scored 0.000.

**Your results table** (copy into your log and fill in from your own run; it should match the reference exactly, because every random choice is seeded):

| setting | runs | mean repeated-4-gram fraction | min | max | my prediction |
|---|---|---|---|---|---|
| greedy | 5 | | | | |
| T = 0.7 | 15 | | | | — |
| T = 1.0 | 15 | | | | |

**Analysis questions.**

1. How far off was your prediction, and in which direction? People usually underestimate how bad greedy is.
2. The effect is enormous (0.58 vs 0.02). Is 3 seeds × 5 prompts enough to trust it? Is it enough to trust the difference between T=0.7 and T=1.0? (Look at the per-run lines: the largest T=0.7 value is 0.103, the smallest greedy value is 0.351.)
3. T=1.0 has *zero* repetition. Is T=1.0 therefore the best setting? Read its continuation. It also emits `<|endoftext|>` (GPT-2's "document over" token) and starts an unrelated news story. What does the metric fail to measure?
4. All three continuations of prompt 1 state false history (AI did not begin "in the late 1960s" at Berkeley, nor with the telephone). Which decoding setting fixes that? (None. Hold on to this: fluency and truth are different properties; §1.6.)

**What would change your mind.** If a bigger model (edit `load_gpt2` to load `gpt2-medium`, a larger download) showed greedy repetition near zero, "greedy loops" would become "greedy loops *in small models*". If another metric (repeated 3-grams, repeated sentences) reversed T=0.7 and T=1.0, the metric, not decoding, drives the small differences. Both are one-line changes; try one.

**What this experiment does not show.** It shows that greedy decoding repeats far more than sampling *for GPT-2 small, these five prompts, 100 tokens and this one metric*. It does not show that sampling gives better text (read the T=1.0 continuation), that the gap holds for larger models or longer outputs, or *why* greedy loops (open question 1 in the 📓 block). The spread across seeds and prompts (the min and max columns) is the only error bar you have; five prompts is a handful, not a sample of "all prompts".

---

## 1.4 The history that leads to the paper

**🧭 Mental model**

```
 1958        1986         1989–98      1997        2003–13        2014             2015           2017
 perceptron  backprop     convnets     LSTM        word vectors   seq2seq:         attention:     Transformer:
 (one        (train deep  (structure   (memory     (words as      encoder ─► ONE   decoder looks  keep attention,
 neuron)     networks)    built in)    that lasts) vectors)       vector ─► decoder back at every DELETE the
                                                                                   source word    recurrence
```

- **One sentence:** the Transformer ends a thirty-year chain in which each step removed one obstacle; its own step was deleting the recurrence that forced sequences to be processed one element at a time.
- **Misconception it replaces:** "the Transformer was a bolt from the blue." Every ingredient (attention, residual connections, layer normalization, subword tokens, Adam, encoder–decoder translation) existed before 2017. The contribution was the combination, the deletion, and the evidence that it trained faster and translated better.
- **Do now:** open `paper/README.md`, find the `01_foundations/` table, and count its rows (19). Every row is a paper the Transformer stands on.

### Learning, then deep learning (1958–2012)

Chapter 0 told this part in detail; here is only the thread that leads to the Transformer. **1958:** Rosenblatt's perceptron, a single neuron that learns its weights from examples [from docs: *Psychological Review* 65(6), https://doi.org/10.1037/h0042519]. **1986:** Rumelhart, Hinton and Williams popularize **backpropagation**, which trains networks with hidden layers by sending the error backwards with the chain rule [from docs: *Nature* 323, https://www.nature.com/articles/323533a0]; every model in this program is trained with it (Chapter 3.8 by hand, Chapter 15 for a whole Transformer). **1989–1998:** LeCun's **convolutional networks** build an assumption about images into the architecture: the same small filter slides everywhere [from docs: *Proc. IEEE* 1998, http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf]. **2012:** AlexNet, a large convolutional network trained on two GPUs, wins ImageNet by a wide margin [from docs: https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks]: big data plus GPUs plus a deep trainable network beats hand-designed features.

### Why sequences were hard (1990–2014)

In "The **keys** to the cabinet in the hallway **are** on the table", the verb agrees with a word seven positions back. **Recurrent networks (RNNs)** read one token at a time, carrying a *hidden state* vector forward [from docs: Elman 1990, https://doi.org/10.1207/s15516709cog1402_1; Chapter 5.5]. Training them sends the error back through every time step, and Bengio, Simard and Frasconi showed the signal from distant steps shrinks or explodes exponentially [from docs: 1994, https://doi.org/10.1109/72.279181]. The **LSTM** (Hochreiter and Schmidhuber, 1997) added a gated memory cell and learned dependencies across more than 1,000 steps on synthetic tasks [from docs: https://doi.org/10.1162/neco.1997.9.8.1735; [explainer](../paper/explainers/hochreiter_lstm_web.md)]. Meanwhile words became learned vectors [from docs: Bengio et al. 2003, https://www.jmlr.org/papers/v3/bengio03a.html; word2vec 2013, https://arxiv.org/abs/1301.3781], the embedding idea every Transformer starts with (Chapter 5.3).

The obstacle that remained was structural: an RNN must finish step $t-1$ before starting step $t$, so one sentence cannot be spread across thousands of GPU cores. The paper says it plainly: "This inherently sequential nature precludes parallelization within training examples" (§1).

### Sequence to sequence, then attention (2014–2016)

In 2014 neural networks learned to translate end to end. Cho et al. introduced the RNN encoder–decoder [from docs: https://arxiv.org/abs/1406.1078]; Sutskever, Vinyals and Le used deep LSTMs: an **encoder** squeezes the English sentence into one vector, a **decoder** generates French from it [from docs: https://arxiv.org/abs/1409.3215; [explainer](../paper/explainers/sutskever_seq2seq_1409.3215.md)]. Their five-LSTM ensemble reached 34.81 BLEU on WMT14 English→French against 33.30 for a phrase-based statistical system. But the whole sentence had to pass through one fixed-size vector, and Cho et al. measured translation quality falling quickly as sentences got longer in encoder–decoder models of this kind [from docs: https://arxiv.org/abs/1409.1259] (Sutskever et al. reported no such drop for their own LSTM).

Bahdanau, Cho and Bengio removed that bottleneck: at every output step the decoder scores *every* encoder state, softmaxes the scores and takes the weighted average [from docs: https://arxiv.org/abs/1409.0473, ICLR 2015; [explainer](../paper/explainers/bahdanau_nmt_align_translate_1409.0473.md)]. That is **attention**, and it learned word alignments nobody labelled; their attention model scored 26.75 BLEU against 17.82 for the same-size model without it. Luong et al. simplified the score to a dot product, the direct ancestor of the Transformer's [from docs: https://arxiv.org/abs/1508.04025; [explainer](../paper/explainers/luong_effective_attention_1508.04025.md)]. By 2016 Google's production translator (GNMT) was a deep LSTM encoder–decoder with attention [from docs: https://arxiv.org/abs/1609.08144; [explainer](../paper/explainers/wu_gnmt_1609.08144.md)], and in May 2017 Facebook's convolutional ConvS2S beat it while training in parallel [from docs: https://arxiv.org/abs/1705.03122; [explainer](../paper/explainers/gehring_convs2s_1705.03122.md)]. The race to remove recurrence was on.

### The Transformer (2017): remove the recurrence

The paper's answer was to replace recurrence with nothing: use attention *inside* the encoder and decoder too (**self-attention**), add position information, and stack it.

**Who.** Eight authors, footnoted "Equal contribution. Listing order is random." Most were at Google Brain or Google Research; Aidan Gomez is listed with the University of Toronto, his work "performed while at Google Brain" (paper, title page and footnotes; *Wired*, below, calls him the team's intern). The footnote records who did what: "Jakob proposed replacing RNNs with self-attention and started the effort to evaluate this idea. Ashish, with Illia, designed and implemented the first Transformer models [...]. Noam proposed scaled dot-product attention, multi-head attention and the parameter-free position representation [...]". One person's question, others' mechanisms, others' engineering and a fast codebase (tensor2tensor): that is how research usually works.

**What it claimed.** 28.4 BLEU on WMT 2014 English→German, "improving over the existing best results, including ensembles, by over 2 BLEU"; 41.8 on English→French as a single model (abstract and Table 2; §6.1 says 41.0, a known inconsistency, Chapter 21); 12 hours of training for the base model and 3.5 days for the big one, on 8 NVIDIA P100 GPUs (§5.2); and a parsing result to show generality (§6.3). The conclusion predicted "input and output modalities other than text [...] such as images, audio and video" (§7). That came true (Chapter 26).

**How it was received.** It appeared at NIPS 2017 in Long Beach (paper footer; the conference is now NeurIPS, https://neurips.cc). Google's research blog announced it on 31 August 2017 in a post by Jakob Uszkoreit, pointing readers to tensor2tensor, the library Google had open-sourced on 19 June 2017 [from docs: https://research.google/blog/transformer-a-novel-neural-network-architecture-for-language-understanding/; https://research.google/blog/accelerating-deep-learning-research-with-the-tensor2tensor-library/]. A 2024 *Wired* account built from interviews with all eight authors reports a 19 May 2017 submission deadline, a title riffing on the Beatles' "All You Need Is Love", mixed reviews ("One was positive, one was extremely positive, and one was, 'This is OK'"), and a poster session so crowded that security had to ask them to leave [from docs: Steven Levy, https://www.wired.com/story/eight-google-employees-invented-modern-ai-transformers-paper/]. Within a year it was the basis of GPT and BERT, and Harvard NLP's line-by-line "Annotated Transformer" was teaching students to build it [from docs: https://nlp.seas.harvard.edu/annotated-transformer/]. All eight authors later left Google (*Wired*); Noam Shazeer returned in August 2024 [from docs: https://techcrunch.com/2024/08/02/character-ai-ceo-noam-shazeer-returns-to-google].

### Timeline 1: to the paper

```
1958  Rosenblatt's perceptron .................................. Ch 0
1986  Backpropagation (Rumelhart, Hinton, Williams) ............ Ch 3, 15
1990  Recurrent networks (Elman) ............................... Ch 5.5
1994  Long-range gradients vanish (Bengio et al.) .............. Ch 5.5
1997  LSTM (Hochreiter & Schmidhuber) .......................... Ch 5.6
1998  Convolutional networks, LeNet (LeCun et al.) ............. Ch 0
2003  Neural language model, word vectors (Bengio et al.) ...... Ch 5.3
2012  AlexNet: deep nets + GPUs win ImageNet ................... Ch 0
2014  Jun  RNN encoder-decoder (Cho et al.) .................... Ch 5.7
      Sep  seq2seq with LSTMs (Sutskever et al.) ............... Ch 5.7
      Sep  attention for translation (Bahdanau et al.) ......... Ch 5.8
2015  Aug  dot-product attention (Luong et al.) ................ Ch 5.8
      Dec  residual connections, ResNet (arXiv 1512.03385) ..... Ch 3.10
2016  Jul  layer normalization (arXiv 1607.06450) .............. Ch 3.10
      Sep  GNMT, Google's production LSTM translator ........... Ch 21
2017  May  ConvS2S ............................................. Ch 5.9
      Jun 12  "Attention Is All You Need" on arXiv ............. Ch 6-9, 21
      Aug 31  Google blog post (tensor2tensor open-sourced Jun 19)
      Dec  NIPS 2017, Long Beach
```

---

## 1.5 What happened after

**🧭 Mental model**

```
 2017 architecture ─► 2018 PRE-TRAIN on raw text ─► 2020 SCALE it ─► 2022 ALIGN it ─► 2023 OPEN weights
                        (GPT, BERT)                   (laws, GPT-3)    (RLHF, ChatGPT)    + SYSTEMS (FlashAttention)
                                                                                                  │
                    2024-25: THINK longer (RL for reasoning: o1, R1) ◄── 2024: SPARSE at scale (MoE) ◄┘
```

- **One sentence:** after 2017 the architecture barely changed; what changed was what it was trained on (all the text you can get), how much (scaling laws), what happens after pre-training (instruction tuning, RLHF, RL for reasoning), and the systems that make it fast.
- **Misconception it replaces:** "ChatGPT is a different kind of model from the 2017 paper." It is a decoder-only Transformer with modest modifications (Chapter 12.3 lists them), trained at enormous scale and then post-trained (Chapter 24).
- **Do now:** open one explainer linked below and read only its "The problem" section (two minutes). Notice how each paper names what was broken before it.

Each entry gives the one idea, where this program teaches it, and the explainer (dates are arXiv first-submission dates [from docs: arXiv API, queried 2026-10-06] or the announcement pages cited).

- **2018, pre-training.** *GPT-1* (June): pre-train a decoder-only Transformer to predict the next token on books, then fine-tune per task; removing pre-training dropped its average score from 74.7 to 59.9 ([explainer](../paper/explainers/radford_gpt1_web.md)). *BERT* (October): an encoder that fills in masked words using both sides of the context; 80.5 on the GLUE benchmark ([explainer](../paper/explainers/devlin_bert_1810.04805.md)). **Idea: learn language from unlabelled text first, specialize later.** Chapters 11, 12.2.
- **2019, scale and the release debate.** *GPT-2* (February): the same recipe at 1.5B parameters, doing tasks from a prompt alone ([explainer](../paper/explainers/radford_gpt2_web.md)). OpenAI withheld the full model over misuse concerns and released it in stages (124M in February to 1.5B on 5 November 2019) [from docs: https://openai.com/index/better-language-models/, https://openai.com/index/gpt-2-1-5b-release/]. The argument about releasing weights started here. You ran the 124M model in §1.3; Chapter 20 dissects it.
- **2020, scaling laws and GPT-3.** Kaplan et al. found that loss falls as a smooth **power law** in parameters, data and compute, over more than seven orders of magnitude for some of them ([explainer](../paper/explainers/kaplan_scaling_laws_2001.08361.md)): multiply the resource by 10, and the loss drops by a predictable factor. *GPT-3* (May, 175B parameters) showed **in-context learning**: a few examples in the prompt, no weight updates ([explainer](../paper/explainers/brown_gpt3_2005.14165.md)). Chapters 12.11, 22, 49 (where you run a scaling study).
- **2020–2021, beyond text.** Vision Transformers treat image patches as tokens ([explainer](../paper/explainers/dosovitskiy_vit_2010.11929.md)); CLIP aligns images and text ([explainer](../paper/explainers/radford_clip_2103.00020.md)); AlphaFold 2 uses attention for proteins. Chapter 26.
- **2022, compute-optimal training and alignment.** *Chinchilla* (March): for a fixed compute budget, grow parameters and tokens in roughly equal proportion; their 70B model beat the 280B Gopher at comparable compute, 67.6 % vs 60.0 % on MMLU ([explainer](../paper/explainers/hoffmann_chinchilla_2203.15556.md)). *InstructGPT* (March): fine-tune on human demonstrations, then **RLHF** (a reward model learned from human rankings, then optimized against); labellers preferred the 1.3B InstructGPT to the 175B GPT-3 ([explainer](../paper/explainers/ouyang_instructgpt_2203.02155.md)). *Chain-of-thought* prompting raised a 175B model's GSM8K math accuracy from 15.6 % to 46.9 % ([explainer](../paper/explainers/wei_chain_of_thought_2201.11903.md)). *ChatGPT* launched on 30 November 2022 [from docs: https://openai.com/index/chatgpt/]. Chapters 24, 43.
- **2022–2023, the systems era.** *FlashAttention* (May 2022) computes exactly the same attention in tiles so the score matrix never goes to slow GPU memory; it trained GPT-2 small in 2.7 days against 9.5 for a standard implementation, at the same perplexity ([explainer](../paper/explainers/dao_flashattention_2205.14135.md)). **Idea: memory traffic, not arithmetic, is often the bottleneck.** Chapters 25, 31, 32; serving systems such as vLLM followed (Chapter 33).
- **2023, open weights.** *LLaMA* (February) trained smaller models on more tokens and released weights to researchers; LLaMA-13B matched or beat GPT-3 on many benchmarks ([explainer](../paper/explainers/touvron_llama_2302.13971.md)). Open-weight families (Llama 2 and 3, Mistral, Qwen, DeepSeek) became a substrate anyone can study. Its recipe (RMSNorm, RoPE, SwiGLU, grouped-query attention) is what you build in Chapter 19. *Mamba* (December) offered a serious non-attention alternative ([explainer](../paper/explainers/gu_dao_mamba_2312.00752.md); Chapter 25).
- **2024, mixture of experts.** Each token is routed to a few of many feed-forward "experts", so parameters grow without every token paying for all of them. *Mixtral 8×7B* matched Llama 2 70B on MMLU (70.6 % vs 69.9 %; [explainer](../paper/explainers/jiang_mixtral_of_experts_2401.04088.md)); *DeepSeek-V3* (December) has 671B parameters, 37B active per token, trained on 14.8T tokens ([explainer](../paper/explainers/deepseek_v3_2412.19437.md)). Chapters 12.10, 35.
- **2024–2025, reasoning models.** OpenAI's *o1* (12 September 2024) was trained with large-scale RL to think in a long chain of thought before answering; OpenAI reported 74 % on AIME 2024 with one sample against 12 % for GPT-4o, improving with both more RL and more thinking time [from docs: https://openai.com/index/learning-to-reason-with-llms/]. *DeepSeek-R1* (January 2025) published an open recipe: RL with automatically checkable rewards took R1-Zero from 15.6 % to 77.9 % on AIME 2024 ([explainer](../paper/explainers/guo_deepseek_r1_2501.12948.md)). **Idea: spend compute at inference time, not only in training.** Chapters 24, 35, 43.
- **Agents**, models that call tools and act in loops: ReAct ([explainer](../paper/explainers/yao_react_2210.03629.md)), retrieval-augmented generation ([explainer](../paper/explainers/lewis_rag_2005.11401.md)). Chapter 35.

### Timeline 2: after the paper

```
2018  Jun  GPT-1 ......... Oct  BERT ............................ Ch 11, 12.2
2019  Feb  GPT-2 (staged release to Nov) ........................ Ch 20
2020  Jan  scaling laws .. May  GPT-3 .. Oct  ViT ............... Ch 12.11, 22, 26, 49
2021       CLIP, AlphaFold 2 .................................... Ch 26
2022  Jan  chain of thought .. Mar  Chinchilla, InstructGPT ..... Ch 22, 24, 35
      May  FlashAttention .. Nov  ChatGPT ....................... Ch 25, 31
2023  Feb  LLaMA .. Jul  Llama 2 .. Dec  Mamba .................. Ch 19, 25
2024  Jan  Mixtral .. Jul  Llama 3.1 405B .. Sep  o1 ............ Ch 35, 43
      Dec  DeepSeek-V3 (671B MoE, 37B active) ................... Ch 35
2025  Jan  DeepSeek-R1 .. May  Qwen3 (thinking budgets) ......... Ch 24, 43
2026       you are here
```

### Where the field is in 2026

**Established** (evidence above): the decoder-only Transformer, with Chapter 12.3's modifications, is still the backbone of the leading open-weight models with public reports (Llama 3, DeepSeek-V3, Qwen3 [explainer](../paper/explainers/yang_qwen3_technical_report_2505.09388.md)); scaling improves loss predictably within a recipe, and compute-optimal training uses far more data per parameter than pre-2022 practice; post-training changes behaviour dramatically at a small fraction of pre-training cost; more inference-time computation helps on checkable tasks such as competition math; mixture-of-experts is how the largest open models grow.

**Contested** (my view; treat my leanings as hypotheses to test):

- *How far scaling goes*, and whether high-quality data becomes the binding limit. I lean toward data and evaluation, not compute, being the hard constraints now; the evidence is mostly private.
- *Whether RL for reasoning generalizes* beyond domains with automatic checkers (math, code).
- *Whether attention will be replaced.* State-space and hybrid models (Jamba, [explainer](../paper/explainers/lieber_jamba_2403.19887.md)) are competitive in places; I expect hybrids rather than replacement.
- *Whether benchmarks still measure what we think*, given contamination (test data leaking into training; already studied in GPT-3's §4) and saturation. Chapter 42.
- *What interpretability can promise* beyond small models (Chapter 20).

When you read a claim about "where AI is", ask which bucket it belongs in and what evidence would move it.

---

## 1.6 Why it works, intuitively, and why it won

**🧭 Mental model**

```
                 RNN (before)                          Transformer
 training     t1 → t2 → t3 → ... → tn             t1  t2  t3 ... tn    all positions at once:
              n steps, one after another           │   │   │      │    one big matrix multiply
 distance     word 1 ──► ... n hops ... ──► word n word 1 ◄────────► word n   1 hop
 cost/layer   n · d²                               n² · d              (pairs of tokens)
                          GPUs are built for ──────► big matrix multiplies
```

- **One sentence:** the Transformer won because it turned sequence modelling into large matrix multiplications, which GPUs do extremely fast, while giving every token a one-step path to every other token; the price is a cost that grows with the square of the sequence length.
- **Misconception it replaces:** "it won because attention is a better model of language." Quality mattered, but the decisive advantage (my view) was that it *trains efficiently on parallel hardware*, so it could be scaled; scale then delivered the quality.
- **Do now:** run `OMP_NUM_THREADS=4 .venv/bin/python code/01_first_taste.py arithmetic` (output below) and ask yourself: why could the paper's 12-hour training run be done on your desk today?

### The three properties

The paper's Table 1 compares layer types, with $n$ the sequence length and $d$ the vector width:

| layer type | complexity per layer | sequential operations | maximum path length |
|---|---|---|---|
| Self-attention | $O(n^2 \cdot d)$ | $O(1)$ | $O(1)$ |
| Recurrent | $O(n \cdot d^2)$ | $O(n)$ | $O(n)$ |
| Convolutional | $O(k \cdot n \cdot d^2)$ | $O(1)$ | $O(\log_k n)$ |

(Paper, Table 1. $O(\cdot)$ means "grows like"; Chapter 8.13 derives each entry.) Read it as three properties:

1. **Parallel training.** "Sequential operations $O(1)$": in training, all positions of a sequence are computed at once, because the right answers are already known (the model is shown the true previous tokens, called *teacher forcing*; Chapter 7.6). An RNN needs $n$ steps one after another. Generation is still one token at a time (Chapter 10.1); the speed-up is in training, which is where the compute goes.
2. **Direct long-range connections.** "Maximum path length $O(1)$": any token reaches any other in one attention step, so the gradient signal does not have to survive $n$ multiplications, the problem Bengio et al. identified in 1994.
3. **It scales.** Because the work is a few large matrix multiplications, adding parameters, data and GPUs keeps paying off smoothly (the scaling laws of §1.5). An architecture that trains efficiently is one you can make big, and (my view) size turned out to matter more than almost any clever design choice.

### The hardware story

A **GPU** (graphics processing unit) is a chip with thousands of small arithmetic units built to do the same operation on many numbers at once. Modern NVIDIA GPUs add **tensor cores**, units that do nothing but small matrix multiplications, in low-precision formats such as bf16 (a 16-bit number format; Chapter 18 and Chapter 40). A Transformer is almost entirely matrix multiplications (Chapter 8.13 and 8.14 count them), so it maps onto this hardware with very little waste. An RNN's step-by-step loop does not.

How far the hardware has come, in one calculation. The paper estimated its training cost by multiplying training time, number of GPUs and an assumed rate of 9.5 TFLOPS per P100 (§6.1 and footnote 5; one TFLOPS is $10^{12}$ floating-point operations per second). Chapter 28.8 measured the DGX Spark's bf16 matrix-multiply rate at 97.7 TFLOPS. The script does the arithmetic:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/01_first_taste.py arithmetic
```

**[run here]**

```
========================================================================
The paper's base model, in FLOPs, on 8 P100s and on one DGX Spark
========================================================================
8 x P100 at the paper's assumed rate: 76 TFLOP/s
8 x P100 for 12 h at that rate : 3.28e+18 FLOPs (the paper's estimate: 3.3e+18)
one DGX Spark at its measured bf16 matmul rate (97.7 TFLOP/s): 33,777 s = 9.4 h
  ... at 50% of that rate (typical of real training): 18.8 h
  ... at 30% of that rate (typical of real training): 31.3 h
```

Two lessons. First, the paper's "3.3·10¹⁸ FLOPs" is *time × GPUs × an assumed rate*, not a count of operations; always ask how a headline number was produced (Chapter 8.14 and Chapter 21.12 recount it from the architecture). Second, the machine on your desk has roughly the matrix throughput of the paper's whole 8-GPU server (in bf16 rather than the paper's 32-bit floats, a difference Chapter 40 explains), so the experiment that founded the field is a one-to-two-day run for you (the 30–50 % utilization is a typical range, not a measurement; Chapter 22.5 defines utilization, "MFU"; Chapter 23.11 notes that no matched Spark timing of this run exists yet).

### The bitter lesson

Rich Sutton's 2019 essay "The Bitter Lesson" opens: "The biggest lesson that can be read from 70 years of AI research is that general methods that leverage computation are ultimately the most effective, and by a large margin" [from docs: 13 March 2019, http://www.incompleteideas.net/IncIdeas/BitterLesson.html]. Researchers keep building their own knowledge of a domain into systems because it helps in the short term; methods that simply learn and search with more computation eventually overtake them. The Transformer fits: it assumes less about language than an RNN (it does not even know word order unless told) and won by absorbing more data and compute. Vision Transformers repeated the story for images: weaker than convolutional networks on small data, better on very large data ([explainer](../paper/explainers/dosovitskiy_vit_2010.11929.md); Chapter 26.7 measures it). (My view: it is a strong prior, not a law. "Leverage computation" includes systems work like FlashAttention, and the data, evaluation and post-training choices that make compute useful are where much of today's research taste lives; Chapter 48.)

### The limits: the open problems later chapters attack

| limit | what it is | you saw it | attacked in |
|---|---|---|---|
| **Quadratic attention** | all pairs: 1,000 tokens = 1M scores per head per layer; 100,000 tokens = 10 billion | §1.1 "Do now" | Ch 25, 31, 32 |
| **Data hunger** | with little data the model memorizes instead of generalizing | §1.3(c): validation loss rose from 2.343 to 3.433 | Ch 22, 39, 49 |
| **Hallucination** | fluent is not true; the model optimizes likelihood, not truth | 🔬: every setting invented AI history | Ch 16, 24, 35, 42 |
| **Cost** | training and serving large models costs money and energy | the arithmetic above | Ch 22, 32, 33, 40, 41 |
| **Opacity** | we do not fully know what the learned computations mean | §1.3(a) was hand-made; real tables are learned | Ch 20 |

---

## 1.7 The family tree and the vocabulary

**🧭 Mental model**

```
 tokens ──► EMBEDDINGS ──► [ ATTENTION ──► FEED-FORWARD ] × N ──► logits ──► LOSS
 (ids)      (vectors)        tokens talk     each token            (score per  (how wrong
                             to each other   thinks alone          vocab token) we were)
```

- **One sentence:** five objects make every Transformer: **tokens** (text as integers), **embeddings** (integers as vectors), **attention** (vectors exchange information), the **feed-forward network** (each vector transformed alone) and the **loss** (one number saying how wrong the prediction was, which training pushes down).
- **Misconception it replaces:** "GPT, BERT and the 2017 model are different inventions." They are the same five objects, differing in which half of the encoder–decoder they keep and what the loss asks them to predict.
- **Do now:** put your finger on the box §1.3(a) ran (attention) and the one §1.3(c)'s "train loss" measured (loss). Part I fills in everything between.

### Where Transformers sit

Chapter 0 drew the outer circles (AI ⊃ machine learning ⊃ deep learning). Inside deep learning, this is the branch the program lives on:

```
Deep learning (Chapter 0)
 └── Sequence models: data whose ORDER matters (text, audio, DNA, code)
      ├── RNNs / LSTMs        (1986 / 1997 to ~2017)  one element at a time            Ch 5.5-5.6
      ├── CNNs for sequences  (2014 to 2017)          local windows                    Ch 5.9
      ├── State-space models  (2021 to today)         recurrence that trains in parallel  Ch 25
      └── TRANSFORMERS        (2017 to today)         every element attends to every other
           ├── Encoder-decoder  the paper, T5, BART, Whisper    sees: input + own past output   predicts: target sequence   Ch 9, 23
           ├── Encoder-only     BERT, RoBERTa, ViT              sees: whole input, both ways    predicts: masked tokens     Ch 11, 26
           └── Decoder-only     GPT, Llama, Claude, Gemini,     sees: only the past (causal)    predicts: next token        Ch 12, 19
                                Mistral, Qwen, DeepSeek
```

Chapter 0's three kinds of learning all appear: the original Transformer was **supervised** (sentence pairs); GPT-style pre-training is **self-supervised** (the next token is the label, so raw text labels itself, which is why trillions of tokens are usable); chat models add **reinforcement learning** from human or automatic feedback (Chapter 24).

### The vocabulary of the next ten chapters

Come back whenever a term feels slippery. Chapter 13.2 has the full glossary; Chapter 0 covers general machine-learning terms.

| term | one-line meaning | taught in |
|---|---|---|
| **token** | a piece of text the model processes: word, word piece, character or byte | 5.2, 14 |
| **tokenizer** | splits text into tokens and maps them to integers (**token IDs**) | 14 |
| **vocabulary** | all tokens a model knows (37,000 shared BPE tokens for the paper's EN–DE, §5.1; 50,257 for GPT-2) | 5.2, 14 |
| **BPE** | byte-pair encoding: build a vocabulary by repeatedly merging the most frequent adjacent pair | 5.2, 14 |
| **embedding** | the learned vector for a token (512 numbers in the base model) | 3.10, 5.3, 7.3 |
| **$d_\text{model}$** | width of every token vector inside the model (512 base, 1024 big) | 7.2 |
| **context length** | how many tokens the model sees at once | 5.4, 19, 25 |
| **positional encoding** | information added so the model knows token order | 7.4, 8.6–8.7 |
| **RoPE** | rotary position embedding: encode position by rotating queries and keys | 12.6, 17, 19 |
| **self-attention** | a sequence attending to itself | 6.1–6.3 |
| **query / key / value** | per-token vectors: what I seek / what I match on / what I hand over | 6.2 |
| **attention weights** | softmax of query·key scores; each row sums to 1 | 6.3 |
| **scaled dot-product attention** | $\text{softmax}(QK^\top/\sqrt{d_k})V$, the paper's Eq. 1 | 2.13, 6.3, 8.2 |
| **softmax** | turns scores into positive weights that sum to 1 | 2.9 |
| **multi-head attention** | several attention patterns (**heads**) in parallel; 8 in the paper | 6.6, 8.8 |
| **causal mask** | forbids attending to later positions | 6.5 |
| **padding mask** | forbids attending to filler tokens | 6.5 |
| **cross-attention** | decoder queries attend to encoder keys and values | 6.4 |
| **feed-forward network (FFN)** | two-layer network applied to each token separately (2048 hidden units in the paper) | 6.7, 8.11 |
| **residual connection / stream** | add a sublayer's output to its input; the running sum is the "stream" | 3.10, 8.10 |
| **LayerNorm / RMSNorm** | rescale each token vector to a standard size; RMSNorm is the cheaper modern form | 3.10, 12.4 |
| **layer / block** | one attention + one FFN sublayer with residuals and norms; stacked N times | 7.5 |
| **encoder / decoder** | the half that reads the input / the half that writes the output | 7.5–7.6 |
| **logits** | raw score for every vocabulary token before softmax | 3.5 |
| **autoregressive** | generate one token at a time, each conditioned on the previous ones | 5.4, 10.1 |
| **teacher forcing** | in training, feed the true previous tokens, not the model's guesses | 7.6 |
| **cross-entropy loss** | $-\log$ of the probability given to the correct token, averaged | 2.12, 16 |
| **perplexity** | $e^{\text{loss}}$: as confused as a uniform choice among this many tokens | 10.9, 16 |
| **label smoothing** | train toward 90 % on the right token, 10 % spread (paper: $\epsilon=0.1$) | 10.3 |
| **warmup / LR schedule** | raise the learning rate from tiny, then decay it | 10.5, 18 |
| **greedy / beam search** | always take the top token / keep the k best partial outputs (paper: k = 4) | 10.8 |
| **temperature, top-k, top-p** | reshape or truncate the distribution before sampling | 10.8, 16 |
| **KV cache** | keep past keys and values so each new token costs one step | 10.8, 19, 22.4 |
| **BLEU** | translation score from n-gram overlap with references (0–100) | 10.9, 23 |
| **pre-training / fine-tuning** | learn from huge unlabelled text / adapt to a task with less data | 11, 12.2 |
| **SFT, RLHF, DPO** | fine-tune on demonstrations; RL from human preferences; a simpler preference loss | 24 |
| **scaling law** | loss as a power law in parameters, data and compute | 12.11, 22, 49 |
| **FLOPs** | floating-point operations; training costs about $6ND$ (N parameters, D tokens) | 8.14, 22.5 |
| **bf16** | a 16-bit number format GPUs multiply fast | 18, 40 |
| **GQA** | grouped-query attention: query heads share key/value heads (smaller KV cache) | 12.7, 19 |
| **FlashAttention** | exact attention computed in tiles that stay in fast memory | 12.8, 25 |
| **MoE** | mixture of experts: each token uses a few of many FFNs | 12.10, 35 |

---

## 1.8 How the field works

**🧭 Mental model**

```
 idea ─► experiment ─► preprint (arXiv) ─► peer review (conference) ─► code + weights released
   ▲                                                                            │
   └──────────── others reproduce, extend, refute ◄── benchmarks, blogs, press ◄┘
```

- **One sentence:** ML research moves through public preprints and conferences at high speed, so the most valuable skill is judging evidence: what was measured, against what, how many times, and whether anyone else got the same number.
- **Misconception it replaces:** "if a paper or a famous lab said it, it is established." Most claims are one run on a chosen benchmark; establishment comes from reproduction.
- **Do now:** open https://arxiv.org/list/cs.CL/recent and count, on the first page, the titles or abstracts that claim "state of the art". Keep the number for Chapter 42.

**Papers and arXiv.** Nearly every ML paper appears first on arXiv (https://arxiv.org), a free preprint server where posting is not peer review; it reported 3,199,726 total submissions across all fields on 6 October 2026 [from docs: https://arxiv.org/stats/monthly_submissions]. Papers get revised (the Transformer is at version 7), so cite the version you read.

**Conferences.** ML's main venues are conferences: NeurIPS (https://neurips.cc), ICML (https://icml.cc), ICLR (https://iclr.cc), plus ACL/EMNLP for language and CVPR for vision. ICLR's reviews are public on OpenReview (https://openreview.net), the best free education in how experts critique papers. Acceptance means a few reviewers found it sound and interesting, not that it will replicate.

**Labs.** *Frontier labs* (OpenAI, Anthropic, Google DeepMind) publish products, system cards and some papers, but keep most frontier training details private. *Big-tech research* (Meta FAIR, Microsoft Research, NVIDIA Research) publishes papers and often weights. *Open-model builders* (DeepSeek, Qwen, Mistral) publish reports and weights; fully open efforts such as AI2's OLMo (https://allenai.org/olmo) and EleutherAI's Pythia ([arXiv 2304.01373](https://arxiv.org/abs/2304.01373)) also release data and code. *Academia* does much of the method, theory, interpretability and evaluation work, with less compute.

**Open source and benchmarks.** PyTorch (https://pytorch.org), the Hugging Face Hub (https://huggingface.co; your GPT-2 came from https://huggingface.co/gpt2), vLLM and llama.cpp are where research becomes usable; reading their code (Chapter 45) and contributing (Chapter 51) are core skills. A **benchmark** is a fixed test set plus a scoring rule (WMT14 BLEU for the paper; MMLU's 57 subjects of multiple-choice questions for many LLMs, [arXiv 2009.03300](https://arxiv.org/abs/2009.03300)); benchmarks make progress measurable and also get gamed, saturated and contaminated (Chapter 42).

**How to tell a result from a press release.** Six questions (my view: they catch most problems): (1) what exactly was measured, on what data, with what metric? (2) against what baseline, tuned as hard? (3) how many runs and seeds, and is the gain bigger than the run-to-run spread? (4) could the test data have leaked into training? (5) what did the ablation show caused the gain (BERT's Table 5 is a model; [explainer](../paper/explainers/devlin_bert_1810.04805.md))? (6) can I run it?

**Why reproducing matters.** A result reproduced independently becomes knowledge; one nobody can reproduce stays an anecdote. NeurIPS asks every submission to complete a checklist on reproducibility, compute and limitations [from docs: https://neurips.cc/public/guides/PaperChecklist]. Reproducing is also the fastest way to learn, because you discover every detail the paper left out (Chapter 23 for this paper, Chapter 49 in general).

**The researcher's stance, from day one:** **predict** before you run (🧠), **measure** instead of guessing (🔬), **write** precise, hedged sentences (🗣), **share** for critique and then publicly (📓; Chapter 50). Part VI (Chapters 47–54) turns these habits into a research practice.

---

## 1.9 Your machine and your tools

**🧭 Mental model**

```
   this CPU machine / laptop        DGX Spark (yours, on your desk)         cloud (Brev, rented)
   read, code, quick tests    ──►   develop + real experiments on 1 GPU ──► big runs on H100/H200
   (Parts I-II run on a CPU)        128 GB unified memory, no meter          minutes cost money:
                                    running, leave jobs overnight            plan, run, shut down
```

- **One sentence:** do everything on the cheapest machine that can do it, move up only when you have measured that you need to, and keep the same code and the same log on all three.
- **Misconception it replaces:** "serious ML needs a datacenter from day one." Everything through Part II runs on a CPU; the Spark covers nearly all later experiments; the cloud is for the few runs that need more.
- **Do now:** create your research log (end of this section).

**The DGX Spark.** Your GPU machine is an NVIDIA DGX Spark, a desktop computer built around the GB10 Grace Blackwell chip: an Arm CPU and a Blackwell GPU sharing 128 GB of memory. NVIDIA rates it at "up to 1 petaFLOP of AI performance at FP4 precision" and says it can fine-tune models up to 70 billion parameters and run inference on models up to 200 billion [from docs: https://www.nvidia.com/en-us/products/workstations/dgx-spark/]. Chapter 28 turns the headline into the numbers that matter for training: 97.7 TFLOPS measured for bf16 matrix multiplication (about a tenth of the FP4 headline) and 121.7 GB visible to PyTorch. Because CPU and GPU share one pool of memory, a model that would need several ordinary GPUs fits on one box.

Why it matters that it is *yours*: research is mostly failed experiments, and on your own machine a failure costs only time. Part III (Chapters 27–35) teaches it from silicon to containers; Chapter 34 covers renting H200s on NVIDIA Brev; Chapter 37 is your capstone on both.

**The repository.**

```
file.transformer/
├── tutorial/   the chapters; 00_START_HERE.md is the hub, 38_study_guide.md the study guide
├── code/       every script and test; code/lab_gpt/ is the Chapter 19 lab
├── notebooks/  companion notebooks for chapters 2, 6, 8, 9, 15-20, 25 (notebooks/README.md)
├── paper/      the paper + a library of papers, each with an ~8-minute explainer in paper/explainers/
│               and themed reading paths (_index_NN.md); start at paper/README.md
├── runs/       run outputs; author evidence
├── work/       your research logs and portfolio
├── MENTOR.md   how to use Claude or Codex as your research mentor (critique, not praise)
└── AUTHORING.md  the rules every chapter follows
```

Read an explainer before its PDF. Use `MENTOR.md` after every experiment.

**Start your research log now.** A research log is a dated, append-only notebook of questions, predictions, results and surprises. Researchers keep one because memory rewrites history: after an experiment you will "remember" having predicted the result.

```bash
mkdir -p work/chapters/ch01
cat >> work/chapters/ch01/log.md <<'LOG'
# Research log: Chapter 1

### 2026-MM-DD HH:MM (timezone)  Chapter 1: the big picture
Why I am doing this program: (one sentence from §1.2)
Question: Does greedy decoding make GPT-2 repeat itself more than temperature sampling does?
Prediction (written before running): greedy ____ , T=1.0 ____ (mean repeated-4-gram fraction)
History bet: in 2017 I would / would not have bet on attention-only beating LSTMs, because ____
Result:
Surprise:
Next:
LOG
cat work/chapters/ch01/log.md
```

(`<<'LOG' ... LOG` is a "here-document": the lines between the markers are appended to the file. `>>` appends, so running this again never erases earlier entries; a single `>` would overwrite the log. Chapter 4.1 covers the terminal.) Fill in the date and your 🧠 predictions. Every chapter adds an entry.

---

## 1.10 How to study this tutorial

**🧭 Mental model**

```
   READ ──► RUN ──► MODIFY ──► EXPLAIN ──► LOG ──► CRITIQUE ──┐
 (one        (the    (change one  (out loud,  (prediction, (mentor +  │
  section)   command) thing;       2 min)      result,      rubric)   │
   ▲                  predict first)            surprise)              │
   └───────────────────────────────────────────────────────────────────┘
```

- **One sentence:** every chapter is studied with the loop read → run → modify → explain → log → critique, and the modify and explain steps are where the learning happens.
- **Misconception it replaces:** "going fast means covering more chapters." Going fast means fewer re-reads later. Slow is fast.
- **Do now:** write your honest weekly hours in your log, then pick one of the four paths in Chapter 38.

**The loop.** Read one *section*, not a chapter. Run its code. Modify one thing and predict the result first (a temperature, a seed, the step count, a query vector in `toy_qkv`). Explain it without looking. Log it. Once per chapter, submit your log and abstract for critique (`MENTOR.md`).

**Paths, gates and rhythm.** Chapter 38 lays out four paths (understand the paper; build and train your own models; NVIDIA hardware professionally; the complete path with the research track) with weekly schedules, and a **gate** per Part: observable "you may proceed when" criteria, such as rebuilding Chapter 9's model from a blank terminal with its checkpoints passing. The rhythm from `MENTOR.md`: daily 30–90 minutes and one log entry; weekly, three discussion questions and one thing shipped; monthly, re-score the think/do/build/speak/act skills matrix and ask the mentor what your log says you are systematically wrong about.

**The "blank terminal" tests.** The goal is to "start a blank terminal and build this myself". In order: attention in NumPy (Ch 6) → the full Transformer with its checkpoints (Ch 9) → a training loop (Ch 4, 10) → a BPE tokenizer (Ch 14) → the modern GPT (Ch 19) → a data-parallel launcher (Ch 22) → a profile of your own training step (Ch 32) → a model behind an API (Ch 33). Chapter 38 gives each a "done when" test. Attempt each without notes; when stuck, look up only the line you need, and start again from blank the next day.

**When you are stuck.** Give it 20 focused minutes; shrink the problem (smallest input, one layer, print every shape; Chapter 4.9); write down what you expected and what you observed (that alone finds half of all bugs); ask the mentor for a *question*, not an answer ("ask me the question that unblocks me"); log it and come back in two days. Stuck is information, not failure.

**The mindset.** *Slow is fast. Measure, don't guess. Write before you run.*

---

## 1.11 A mental model to carry through the tutorial

**🧭 Mental model**

```
 a room, one person per token          each meeting (a layer)                        after 6 meetings
 each knows its own word + seat  ──►   question card (query), name tag (key),   ──►  each person knows
                                       folder (value); compare cards to tags,         their word's role
                                       take a weighted mix of folders (attention);    in the sentence
                                       then think alone (feed-forward)
```

- **One sentence:** a sentence is a room of people holding meetings; each asks a question, compares it with everyone's name tag, leaves with a weighted mix of the most relevant people's notes, then thinks alone; repeat.
- **Misconception it replaces:** "attention means focusing on one word." Each person takes a *mixture* from everyone (rows summing to 1, as in §1.3a), and several heads ask different questions at once.
- **Do now:** in §1.3(a), `sat` took 84 % of its mix from `cat`. What was on `sat`'s question card and on `cat`'s name tag? (*"I am looking for a thing" and "I am a thing": the dimension-0 entries of the query and the key.*)

Each person starts knowing only their own word and seat number (embedding plus positional encoding). In each attention layer everyone writes a **question** ("I'm *it*; I'm looking for the noun I refer to": the **query**), wears a **name tag** ("I'm *animal*, a noun, the subject": the **key**), and holds a **folder** to share (the **value**). Everyone compares their question with every name tag, splits their attention (softmax), and takes a weighted mix of folders. Then each **thinks privately** (the feed-forward network), and the room meets again. After 6 rounds (the paper's 6 layers) each token's vector encodes grammar, meaning and long-range relationships.

| in the room | in the model | chapter |
|---|---|---|
| card, tag, folder | $q = xW^Q$, $k = xW^K$, $v = xW^V$: three learned matrices on the same token vector | 6.2 |
| "how relevant are you to me" | $q \cdot k / \sqrt{d_k}$ | 6.3, 8.2 |
| splitting my attention | softmax over everyone's scores | 2.9 |
| several conversations at once | multi-head attention | 6.6 |
| "I may not listen to people who haven't spoken yet" | the decoder's causal mask | 6.5 |
| I keep what I knew before the meeting | residual connection: new = old + gathered | 3.10, 8.10 |
| thinking privately | the FFN, the same network for each person | 6.7, 8.11 |
| a guest list from another room | cross-attention to the encoder | 6.4 |

**Where the analogy breaks** (knowing this is part of understanding): each person's "self" is rewritten every round, so by layer 6 seat 3 may carry mostly information from seat 1; nobody chooses their questions, they are fixed learned matrices; and the room ignores seating order unless positions are added (Chapter 8.6 proves attention alone is order-blind). Chapter 20 replaces the analogy with measurements of real heads.

---

### 🛠 Build: the artefact

Keep two files in `work/chapters/ch01/`, the first folder of the portfolio Chapter 50 will publish:

1. **`log.md`**, your research log with the Chapter 1 entry complete (§1.9).
2. **`sampling_table.md`**, written by the 🔬 command, plus one extra row from one change of your choice (`--temps 0 0.5 0.85 1.0`, `--tokens 200`, or a bigger model) and one sentence on what it showed. Run the change with `--out work/chapters/ch01/extra` so it writes its own `sampling_table.md` instead of overwriting your first one, then copy the new row into `work/chapters/ch01/sampling_table.md`.

Add a line to `work/chapters/README.md` (create it if needed): `ch01: GPT-2 repetition vs temperature, work/chapters/ch01/sampling_table.md`.

There is no author copy of this folder to compare with: compare your table with the reference output printed in the 🔬 block (it should match exactly, since every random choice is seeded), and do not copy it; the extra row is yours alone.

**Done when** this prints `ok`: your own run wrote both tables, and your log holds a scored prediction (the last `grep` rejects the unedited template line `hit / near ... / miss`). On a fresh clone `work/chapters/ch01/` does not exist, so it fails.

```bash
grep -q "greedy" work/chapters/ch01/sampling_table.md && test -s work/chapters/ch01/extra/sampling_table.md \
  && grep -E "^Prediction score: *(hit|near|miss)" work/chapters/ch01/log.md | grep -vq " / " && echo ok
```

### 🗣 Speak: explain it out loud

**(1) The 2-minute "what is a Transformer" script.** Fill it in, record it (a phone memo is fine), listen back once.

- **Claim (15 s):** "A Transformer is ____. It was introduced in ____ for ____."
- **Why (30 s):** "Before it, sequence models ____, which meant ____. The Transformer instead ____, so ____."
- **How (45 s):** "Each token ____ (query, key, value). Then ____ (feed-forward). Repeat ____ times. A GPT is ____."
- **Evidence (20 s):** "I ran GPT-2 myself: ____ (one number from §1.3 or the 🔬 table)."
- **Caveat (10 s):** "Its cost grows ____ with sequence length, and fluent output ____."

**(2) Whiteboard.** From memory, draw the §1.7 skeleton (tokens → embeddings → [attention → FFN] × N → logits → loss), label what flows along each arrow, and draw timeline 1 with six dated entries. Check against the chapter.

**(3) Abstract (paper voice, ~150 words).** Write your own from your results. The reference version, from the reference run:

> *We measure how decoding strategy affects verbatim repetition in a small pretrained language model. Using GPT-2 small (124M parameters), we generated 100-token continuations of five prompts on unrelated topics with greedy decoding and with pure temperature sampling at T = 0.7 and T = 1.0 (three seeds each), and computed the fraction of 4-token windows that repeat an earlier window. Under greedy decoding the mean repeated fraction was 0.58 (range 0.35–0.86 across prompts); under sampling it was 0.02 at T = 0.7 (maximum 0.10 over 15 runs) and 0.00 in all 15 runs at T = 1.0. Every greedy continuation repeated more than every sampled one, but the study covers one 124M-parameter model, five prompts, 100 tokens and one metric, so we do not know whether the gap holds for larger models or longer outputs. Lower repetition did not imply better text: T = 1.0 outputs drifted off topic, and all settings produced false statements.*

**(4) The senior researcher's follow-up question.** After your 2 minutes, expect: *"Your metric only counts exact repeats. How do you know T = 1.0 is not just failing in a different way that your metric cannot see?"* Answer aloud before reading on. *(A good answer admits the metric is blind to coherence and truth, points at the T = 1.0 continuation as the evidence that it does fail differently (it drifts off topic and starts an unrelated story), and names a second measurement that would catch that failure, such as how surprised a stronger model is by the text (Chapter 16), reported next to the repeat fraction rather than instead of it.)*

**(5) More research-discussion questions.** Answer out loud first, then read the model answer.

- *"Isn't the greedy number just because GPT-2 small is weak?"* *Possibly; this design cannot separate decoding from model size. Rerun with a larger model at fixed prompts and seeds: if repetition persists, decoding is the cause. Holtzman et al. report degeneration under greedy and beam search in larger models too ([arXiv 1904.09751](https://arxiv.org/abs/1904.09751)), so I predict it persists at a lower rate.*
- *"Why repeated 4-grams and not a quality score?"* *It is cheap, exact and measures the failure we saw. It is blind to everything else, as T = 1.0 shows (zero repetition, poor coherence); a fuller study adds a coherence measure, for example the loss a stronger model assigns to the text (Chapter 16), and reports both.*
- *"What would break your conclusion?"* *Prompt dependence. The per-prompt rows show greedy ≥ 0.35 on every prompt, so the direction is robust here; the size is not. More prompts drawn from a defined distribution would make it an estimate.*

### 📓 Act: the researcher's log

Complete today's entry in `work/chapters/ch01/log.md` (the file §1.9 created; append, never overwrite) using the program's template, `code/research/research_log_template.md` (the same fields every chapter). For this chapter:

```
### <date and time, with timezone>  Chapter 1: the big picture
Question: Does greedy decoding make GPT-2 small repeat itself more than temperature sampling?
Prediction (written before running): greedy __ , T=1.0 __ (mean repeated-4-gram fraction, 5 prompts, 100 tokens)
Setup: code/01_first_taste.py repetition; GPT-2 small; 5 prompts; seeds 0,1,2; OMP_NUM_THREADS=4
Result: (paste yours; the reference run gave greedy 0.58, T=0.7 0.02, T=1.0 0.00)
Interpretation: (what you observed, kept separate from why you think it happened)
Surprise: (one sentence)
Prediction score: hit / near (right direction, wrong size) / miss, plus |prediction - result| per number
Decision: continue / revise / stop, and why
Next: (one experiment that would discriminate between explanations, with its cost)
History bet: (your 2017 bet, and whether §1.4 changed your mind)
Critique received:
My response (agree / disagree, with evidence / next step):
```

**Score the prediction** you wrote in the 🧠 block against *your own* `sampling_table.md`, both ways: absolute error, and hit / near / miss. Replace the template line with one word and a reason, for example `Prediction score: near (greedy 0.30 predicted, 0.58 measured; right direction, half the size)`. Over months the log shows whether you are systematically over- or under-confident; that pattern is worth more than any single result.

**Open questions this chapter leaves** (pick one for "Next"):

1. Why does greedy decoding loop? Hypothesis: *induction heads* copy earlier patterns, and greedy decoding feeds the copying back into itself. Chapter 20 finds induction heads in this exact model ([explainer](../paper/explainers/olsson_induction_heads_2209.11895.md)).
2. What do temperature, top-k and top-p do to the distribution's entropy? Chapter 16 measures it.
3. Was the 2017 bet obvious in hindsight? Chapter 21.17 ("what held up and what didn't") and the [paper's explainer](../paper/explainers/attention_is_all_you_need_1706.03762.md).
4. Does §1.3(c)'s train/validation gap close with more data or with a smaller model? Chapter 19 lets you test both.

**Submit for critique.** Fill the slots of `code/research/critique_prompt.md` with your log entry, your abstract, your results table (`sampling_table.md`) and the raw output of your run, and paste it into a fresh Claude Code session in this repo, or Codex, with `code/research/rubric.md` (five dimensions: claim precision, design validity, evidence and analysis, communication, next step). The prompt asks for a quote-backed score per dimension, one highest-leverage fix and two discussion questions; it does not flatter. Read the critique, wait at least an hour, then write a three-line response in the log: **agree** / **disagree, with evidence** / **next step**. Keep both.

---

## ✅ Check yourself

1. In one sentence, what is a Transformer, and what two operations does each layer repeat? *(A network that processes a whole sequence at once and lets every element weigh every other; each layer does attention (tokens exchange information) then a feed-forward network (each token transformed alone), with residual connections and normalization around both.)*
2. What task was the 2017 paper about, what were its headline numbers, and on what hardware? *(Machine translation (WMT 2014 EN→DE, EN→FR); 28.4 BLEU EN→DE and 41.8 EN→FR (41.0 in §6.1); 8 P100 GPUs, 12 hours for base and 3.5 days for big.)*
3. Which obstacle did attention (2014) remove, and which did the Transformer (2017) remove? *(Attention removed the fixed-vector bottleneck between encoder and decoder; the Transformer removed recurrence, the step-by-step computation that blocked parallel training and made long-range paths long.)*
4. In §1.3(c), train loss fell to 0.217 while validation loss rose to 3.433. What happened, and which number do you trust? *(The model memorized its 35,686 training characters, 90 % of the 39,652 (overfitting); validation loss on unseen text measures what it learned in general, and says the best model was at step 150.)*
5. Why does attention cost more than an RNN on long sequences, and where is that attacked? *(It scores every pair of tokens, so cost grows with n², against n for an RNN; Chapter 25 (FlashAttention, efficient attention, SSMs).)*
6. Name the three Transformer families, an example of each, and what each predicts in training. *(Encoder–decoder (the paper, T5, Whisper): the target sequence; encoder-only (BERT): masked tokens; decoder-only (GPT, Llama): the next token.)*
7. What did Chinchilla change about scaling? *(At fixed compute, grow parameters and training tokens in roughly equal proportion; many earlier models were too big for their data (70B Chinchilla beat 280B Gopher at similar compute).)*
8. How was the paper's 3.3·10¹⁸ training FLOPs produced, and why does it matter? *(Training time × number of GPUs × an assumed 9.5 TFLOPS per P100 (footnote 5), not an operation count; headline numbers carry assumptions, so ask how they were made.)*

---

## Roadmap

Six Parts, plus later additions the hub lists: 55 (safety and alignment), 56–57 (local LLMs, Nemotron), Part VII 58–63 (evals and testing) and 64 (AI research as science). A few later chapters are still being written, so some links below resolve only once they land; the hub (`00_START_HERE.md`) and Chapter 38 always carry the current list.

| # | Chapter | Level |
|---|---|---|
| | **Part I: The paper, from zero** | |
| 0 | [Foundations: what AI, machine learning and deep learning actually are](00_foundations_ai_ml_deep_learning.md) | 101 |
| 1 | The big picture (you are here) | 101 |
| 2 | [Math from zero](02_math_from_zero.md) | 101 |
| 3 | [Neural networks from zero](03_neural_networks_from_zero.md) | 101 |
| 4 | [Coding from zero: terminal, Python, NumPy, PyTorch](04_coding_from_zero.md) | 101 |
| 5 | [Sequences before Transformers](05_sequences_before_transformers.md) | 101–201 |
| 6 | [Attention, intuitively and by hand](06_attention_intuition.md) | 201 |
| 7 | [The Transformer architecture, walked through the paper](07_transformer_architecture.md) | 201–301 |
| 8 | [The math, advanced](08_math_deep_dive.md) | 301–401 |
| 9 | [LAB: build a Transformer yourself, from a blank terminal](09_build_it_yourself.md) | 201–301 |
| 10 | [Training and inference in depth](10_training_and_inference.md) | 301 |
| 11 | [Using Transformers in practice](11_using_transformers_in_practice.md) | 201–301 |
| 12 | [After the paper: how the Transformer evolved](12_after_the_paper.md) | 301–401 |
| 13 | [Exercises, glossary, references](13_exercises_glossary_references.md) | all |
| | **Part II: Going deeper** | |
| 14 | [Tokenization from scratch](14_tokenization_from_scratch.md) | 201 |
| 15 | [Backpropagation through a whole Transformer, by hand](15_backprop_by_hand.md) | 301–401 |
| 16 | [Probability and information theory for language models](16_probability_and_information_theory.md) | 201–301 |
| 17 | [Linear algebra, deeper: rank, SVD, projections, rotations, and LoRA](17_linear_algebra_deeper.md) | 301 |
| 18 | [Optimization deep dive](18_optimization_deep_dive.md) | 301 |
| 19 | [LAB: build a modern GPT from scratch](19_build_a_modern_gpt.md) | 301 |
| 20 | [Inside a trained Transformer](20_inside_a_trained_transformer.md) | 301–401 |
| 21 | [The annotated paper](21_the_annotated_paper.md) | 301 |
| 22 | [Scaling and systems](22_scaling_and_systems.md) | 301–401 |
| 23 | [Reproducing the paper: English→German translation end to end](23_reproducing_the_paper.md) | 301 |
| 24 | [Post-training: SFT, reward models, RLHF, DPO](24_post_training.md) | 301–401 |
| 25 | [Efficient attention, long context, and state-space models](25_efficient_attention_and_ssms.md) | 301–401 |
| 26 | [Beyond text: Vision Transformers, audio, and multimodal models](26_beyond_text.md) | 301 |
| | **Part III: The machine (NVIDIA, the DGX Spark, the cloud)** | |
| 27 | [Linux and SSH for working on a remote GPU machine](27_linux_and_ssh.md) | 101–201 |
| 27b | [Networking for ML engineers](27b_networking_for_ml.md) | 101–201 |
| 28 | [The DGX Spark and the NVIDIA platform](28_dgx_spark_and_nvidia_platform.md) | 201 |
| 28b | [The working development environment](28b_spark_workstation_setup.md) | 201 |
| 29 | [The NVIDIA development environment on the DGX Spark](29_nvidia_dev_environment.md) | 201 |
| 30 | [Containers: Docker, the NVIDIA Container Toolkit, and NGC](30_containers_and_ngc.md) | 201 |
| 31 | [CUDA for PyTorch users, and Triton kernels](31_cuda_for_pytorch_users.md) | 301–401 |
| 32 | [Profiling and optimizing training and inference on the GPU](32_profiling_and_optimization.md) | 301–401 |
| 33 | [NVIDIA's AI frameworks and the inference stack](33_nvidia_ai_frameworks.md) | 301 |
| 34 | [Cloud GPUs with NVIDIA Brev](34_brev_cloud_gpus.md) | 201–301 |
| 35 | [After the paper II: reasoning, agents, retrieval, and mixture-of-experts](35_reasoning_agents_rag_moe.md) | 301–401 |
| | **Part IV: Experiments and the capstone** | |
| 36 | [Running your own experiments: one GPU to many](36_experiments_one_gpu_to_many.md) | 201–301 |
| 37 | [Capstone: your training runs](37_capstone_training_runs.md) | 401 |
| 38 | [Study guide: how to learn all of this](38_study_guide.md) | all |
| | **Part V: Engineering depth** | |
| 39–46 | [39 Data engineering for pre-training](39_data_engineering.md) · [40 Numerics and mixed precision: fp32, tf32, bf16, fp16, fp8, fp4](40_numerics_and_mixed_precision.md) · [41 Quantization and deployment](41_quantization_and_deployment.md) · [42 Evaluation](42_evaluation.md) · [43 RL for post-training](43_rl_for_post_training.md) · [44 Debugging training runs](44_debugging_training_runs.md) · [45 Reading real code](45_reading_real_code.md) · [46 The Hugging Face ecosystem](46_huggingface_ecosystem.md) | 201–401 |
| | **Part VI: Becoming a researcher** | |
| 47–54 | [47 How research actually works](47_how_research_works.md) · [48 Research taste: finding questions worth answering](48_research_taste.md) · [49 Reproducing papers](49_reproducing_papers.md) · [50 Producing public work: repos, write-ups, posts, talks](50_producing_public_work.md) · [51 Contributing to open-source ML](51_contributing_to_open_source.md) · [52 Your first original research project](52_your_research_project.md) · [53 The path to a top research lab](53_path_to_a_research_lab.md) · [54 Thinking and communicating like a researcher](54_communicating_like_a_researcher.md) | 301–401 |

Read Part I in order, then follow your path from Chapter 38. If you cannot answer a chapter's "✅ Check yourself", re-read before moving on; every chapter builds on the ones before. Type the code yourself.

<a id="sources"></a>
## Sources

All URLs were opened on 2026-12-08. arXiv dates are first-submission dates from the arXiv API. Statements about "the paper" were checked against `paper/attention_is_all_you_need.txt` (arXiv 1706.03762v7). The numbers in `[run here]` blocks and the Spark measurements are this repository's own records and are not covered here. The claim-by-claim table, with the supporting phrase for each row, is in `runs/review_20261208/cite-a/sources_checked_01_big_picture.md` (local/historical artifact omitted).

**Primary sources**

1. Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser and Polosukhin, "Attention Is All You Need", NIPS 2017, <https://arxiv.org/abs/1706.03762> (v7). Authors, footnotes, quotes, BLEU scores, training times, Table 1, the cost estimate, the venue (§1.1, §1.4, §1.6, §1.8). Accessed 2026-12-08.
2. Rosenblatt, "The perceptron: A probabilistic model for information storage and organization in the brain", *Psychological Review* 65(6), 386–408, 1958, <https://doi.org/10.1037/h0042519>. Only the DOI record was readable (§1.4). Accessed 2026-12-08.
3. Rumelhart, Hinton and Williams, "Learning representations by back-propagating errors", *Nature* 323, 533–536, 1986, <https://www.nature.com/articles/323533a0>. Only the DOI record was readable (§1.4). Accessed 2026-12-08.
4. LeCun, Bottou, Bengio and Haffner, "Gradient-based learning applied to document recognition", *Proceedings of the IEEE* 86(11), 2278–2324, 1998, <https://doi.org/10.1109/5.726791>. Only the DOI record was readable (§1.4). Accessed 2026-12-08.
5. Krizhevsky, Sutskever and Hinton, "ImageNet Classification with Deep Convolutional Neural Networks", NIPS 2012, <https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks>. Two GPUs; 15.3 % against 26.2 % top-5 error (§1.4). Accessed 2026-12-08.
6. Elman, "Finding Structure in Time", *Cognitive Science* 14(2), 179–211, 1990, <https://doi.org/10.1207/s15516709cog1402_1>. Recurrent links and the hidden state (§1.4). Accessed 2026-12-08.
7. Bengio, Simard and Frasconi, "Learning long-term dependencies with gradient descent is difficult", *IEEE Transactions on Neural Networks* 5(2), 157–166, 1994, <https://doi.org/10.1109/72.279181>. Only the DOI record was readable; see Unverified claims (§1.4, §1.6). Accessed 2026-12-08.
8. Hochreiter and Schmidhuber, "Long Short-Term Memory", *Neural Computation* 9(8), 1735–1780, 1997, <https://doi.org/10.1162/neco.1997.9.8.1735>. "time lags in excess of 1000 discrete-time steps" (§1.4). Accessed 2026-12-08.
9. Bengio, Ducharme, Vincent and Jauvin, "A Neural Probabilistic Language Model", *JMLR* 3, 1137–1155, 2003, <https://www.jmlr.org/papers/v3/bengio03a.html>; Mikolov et al., "Efficient Estimation of Word Representations in Vector Space", 2013, <https://arxiv.org/abs/1301.3781>. Words as learned vectors (§1.4). Accessed 2026-12-08.
10. Cho et al., "Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation", 2014, <https://arxiv.org/abs/1406.1078>; Cho, van Merriënboer, Bahdanau and Bengio, "On the Properties of Neural Machine Translation: Encoder–Decoder Approaches", 2014, <https://arxiv.org/abs/1409.1259>. The encoder–decoder and its drop in quality on long sentences (§1.4). Accessed 2026-12-08.
11. Sutskever, Vinyals and Le, "Sequence to Sequence Learning with Neural Networks", NIPS 2014, <https://arxiv.org/abs/1409.3215>. 34.81 against 33.30 BLEU; no difficulty on long sentences for their LSTM (§1.4). Accessed 2026-12-08.
12. Bahdanau, Cho and Bengio, "Neural Machine Translation by Jointly Learning to Align and Translate", ICLR 2015, <https://arxiv.org/abs/1409.0473>. Attention; 26.75 against 17.82 BLEU, Table 1 (§1.4). Accessed 2026-12-08.
13. Luong, Pham and Manning, "Effective Approaches to Attention-based Neural Machine Translation", 2015, <https://arxiv.org/abs/1508.04025>. The dot-product score (§1.4). Accessed 2026-12-08.
14. Wu et al., "Google's Neural Machine Translation System", 2016, <https://arxiv.org/abs/1609.08144>; Gehring et al., "Convolutional Sequence to Sequence Learning", 2017, <https://arxiv.org/abs/1705.03122>. GNMT in production; ConvS2S (§1.4). Accessed 2026-12-08.
15. Google Research blog: Uszkoreit, "Transformer: A Novel Neural Network Architecture for Language Understanding", 31 August 2017, <https://research.google/blog/transformer-a-novel-neural-network-architecture-for-language-understanding/>; Kaiser, "Accelerating Deep Learning Research with the Tensor2Tensor Library", 19 June 2017, <https://research.google/blog/accelerating-deep-learning-research-with-the-tensor2tensor-library/> (§1.4). Accessed 2026-12-08.
16. Radford, Narasimhan, Salimans and Sutskever, "Improving Language Understanding by Generative Pre-Training", OpenAI, 2018, <https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf>. Table 5: 74.7 and 59.9 (§1.5). Accessed 2026-12-08.
17. Devlin, Chang, Lee and Toutanova, "BERT", 2018, <https://arxiv.org/abs/1810.04805>. GLUE 80.5; Table 5 (§1.5, §1.8). Accessed 2026-12-08.
18. OpenAI announcements: "Better language models and their implications", 14 February 2019, <https://openai.com/index/better-language-models/>; "GPT-2: 1.5B release", 5 November 2019, <https://openai.com/index/gpt-2-1-5b-release/>; "Introducing ChatGPT", 30 November 2022, <https://openai.com/index/chatgpt/>; "Learning to reason with LLMs", 12 September 2024, <https://openai.com/index/learning-to-reason-with-llms/> (§1.5). Accessed 2026-12-08.
19. Kaplan et al., "Scaling Laws for Neural Language Models", 2020, <https://arxiv.org/abs/2001.08361>; Brown et al., "Language Models are Few-Shot Learners", 2020, <https://arxiv.org/abs/2005.14165>; Hoffmann et al., "Training Compute-Optimal Large Language Models", 2022, <https://arxiv.org/abs/2203.15556> (Table 6) (§1.5). Accessed 2026-12-08.
20. Dosovitskiy et al., "An Image is Worth 16x16 Words", ICLR 2021, <https://arxiv.org/abs/2010.11929>; Jumper et al., "Highly accurate protein structure prediction with AlphaFold", *Nature* 596, 583–589, 2021, <https://www.nature.com/articles/s41586-021-03819-2> (§1.1, §1.5, §1.6). Accessed 2026-12-08.
21. Ouyang et al., "Training language models to follow instructions with human feedback", 2022, <https://arxiv.org/abs/2203.02155>; Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models", NeurIPS 2022, <https://arxiv.org/abs/2201.11903> (Table 1) (§1.5). Accessed 2026-12-08.
22. Dao et al., "FlashAttention", 2022, <https://arxiv.org/abs/2205.14135> (Table 2); Touvron et al., "LLaMA", 2023, <https://arxiv.org/abs/2302.13971>; Jiang et al., "Mixtral of Experts", 2024, <https://arxiv.org/abs/2401.04088> (Table 2); DeepSeek-AI, "DeepSeek-V3 Technical Report", 2024, <https://arxiv.org/abs/2412.19437>; DeepSeek-AI, "DeepSeek-R1", 2025, <https://arxiv.org/abs/2501.12948> (version 2; version 1 gave 71.0 % where version 2 gives 77.9 %) (§1.5). Accessed 2026-12-08.
23. Sutton, "The Bitter Lesson", 13 March 2019, <http://www.incompleteideas.net/IncIdeas/BitterLesson.html> (§1.6). Accessed 2026-12-08.
24. Hendrycks et al., "Measuring Massive Multitask Language Understanding", ICLR 2021, <https://arxiv.org/abs/2009.03300>. 57 tasks (§1.8). Accessed 2026-12-08.
25. arXiv, "Monthly submissions", <https://arxiv.org/stats/monthly_submissions> (3,288,619 on 2026-12-08; the lesson's figure is the 6 October 2026 reading); NeurIPS, "Paper Checklist Guidelines", <https://neurips.cc/public/guides/PaperChecklist> (§1.8). Accessed 2026-12-08.
26. NVIDIA, "DGX Spark" product page, <https://www.nvidia.com/en-us/products/workstations/dgx-spark/>. The quoted ratings and the 128 GB of unified memory (§1.9). Accessed 2026-12-08.
27. TechCrunch, "Character.AI CEO Noam Shazeer returns to Google", 2 August 2024, <https://techcrunch.com/2024/08/02/character-ai-ceo-noam-shazeer-returns-to-google>. A news report, used only for the date (§1.4). Accessed 2026-12-08.

**Secondary sources to expand with**

- Goodfellow, Bengio and Courville, *Deep Learning*, MIT Press, 2016, <https://www.deeplearningbook.org/>: chapters 6 and 10 for the history in §1.4.
- Jurafsky and Martin, *Speech and Language Processing*, 3rd edition draft, <https://web.stanford.edu/~jurafsky/slp3/>: the chapters on RNNs, machine translation and Transformers.
- The explainers in `paper/explainers/` linked in §1.4 and §1.5, and `paper/README.md` for the reading order.
- Harvard NLP, "The Annotated Transformer", <https://nlp.seas.harvard.edu/annotated-transformer/>.

**Unverified claims**

- Everything attributed to *Wired* in §1.4 (Gomez as the intern, the 19 May 2017 deadline, the Beatles title, the three reviews, the poster session and security, all eight authors leaving Google): the page could not be opened today (the fetch tool may not read wired.com). Read the article yourself before repeating these.
- What Bengio, Simard and Frasconi (1994) showed (§1.4, §1.6): only the bibliographic record was readable; the IEEE page returned no text. The reference itself is confirmed.
- "Within a year" and "line-by-line" for the Annotated Transformer (§1.4): the page opened but the reader returned only its title; the project's repository describes it as "An annotated implementation of the Transformer paper".
- GPT-1 in June 2018 (§1.5 and Timeline 2): the paper PDF carries no date and the announcement page was not opened.
- Grouped-query attention as part of the open-weight recipe (§1.5): it is not in the LLaMA paper read today; the Llama 2 paper (arXiv 2307.09288) was not opened for this.
- OLMo releasing data and code (§1.8): <https://allenai.org/olmo> was not opened.
- For Rosenblatt (1958), Rumelhart et al. (1986) and LeCun et al. (1998), only author, title, journal, volume, pages and year were confirmed; the one-line descriptions of their content in §1.4 were not read in the papers.

Next: [Chapter 2: Math from zero →](02_math_from_zero.md)
