# Chapter 0: Foundations: what AI, machine learning and deep learning actually are

> **Level:** 101. No prior knowledge assumed: no machine learning, no calculus. You need a terminal and the repo's Python environment (Chapter 4.2 sets it up; if you have not done that yet, read the code here and run it later).
> **Goal:** Explain in your own words what AI, machine learning and deep learning are and how they relate; build, with your own hands, the four things every learning system has (data, model, loss, optimizer); train a line, a character-level language model, a small neural network and a digit recognizer on a CPU; and say honestly what the resulting numbers do and do not mean.
> **Code:** `code/00_foundations.py` (`--section line|bigram|stack|moons|mnist|overfit|matmul|datasize`, each under a minute on a CPU; `--smoke` for a few-second check) and `code/test_00_foundations.py`. · notebook: [notebooks/nb00a_foundations_ai_ml_deep_learning.ipynb](../notebooks/nb00a_foundations_ai_ml_deep_learning.ipynb)
> **Time:** 3–5 hours with the runs. The whole script, every section, took 36 seconds on our CPU **[run here]**; the time is for reading, predicting and thinking.

---

Chapter 1 gives you the map of the Transformer and the field; Chapter 2 gives you the mathematics. Before either, you need a physical sense of what "a model learned something" means: what was adjusted, by how much, against what, and how you would know it worked. You get it the way researchers do: run small experiments and read the numbers.

Three habits start here: **predict before you run** (write the number down), **read every number** the program prints, and **separate what you measured from what you believe**. Outputs marked **[run here]** come from `code/00_foundations.py` on an x86 CPU with `OMP_NUM_THREADS=4`; facts from elsewhere carry a link; opinions are marked "(my view)".

Check that the code runs on your machine:

```bash
cd ~/file.transformer          # or wherever your copy of the repo is
OMP_NUM_THREADS=4 .venv/bin/python code/00_foundations.py --section all --smoke
```

The smoke run uses tiny sizes and random stand-in data; its numbers mean nothing. The tests check the chapter's claims on small cases (for example, that the hand-written backward pass matches wiggling, and that degree 9 fits 10 points exactly):

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/test_00_foundations.py -q
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

**[run here]**: `11 passed in 1.95s`. The real runs come section by section.

### 🧠 Think: the question behind this chapter

The question under all of machine learning is old and simple: **can a machine get good at a task from examples, without anyone writing down the rules?** In 1959 Arthur Samuel published "Some Studies in Machine Learning Using the Game of Checkers" ([IBM Journal of R&D 3(3)](https://doi.org/10.1147/rd.33.0210)); a year earlier Frank Rosenblatt had described the perceptron, a machine that adjusts its own weights ([Psychological Review 65(6), 1958](https://doi.org/10.1037/h0042519)). By 1998 Yann LeCun's group had a standard test for the question: **MNIST**, 70,000 images of handwritten digits, each 28×28 pixels, split into 60,000 for training and 10,000 for testing ([the MNIST page, archived](https://web.archive.org/web/2024/http://yann.lecun.com/exdb/mnist/); [LeCun et al. 1998](https://doi.org/10.1109/5.726791)).

A common view before the deep-learning era was that reading handwriting needs carefully designed features (stroke directions, loops, corners), and that a network with many adjustable numbers would just memorize its training set. You will test both views here. In §0.5 you train a small neural network (defined in §0.4) for exactly **one pass** over the 60,000 training images on your CPU, then ask it to classify the 10,000 test images it has never seen. Random guessing gets about 10% right.

Your question, in today's words: if a network sees each training digit only once, what fraction of digits it has never seen will it read correctly? Is that closer to guessing (10%) or to a person (about 99%)?

**Prediction:** the one-pass network will classify ____ % of the 10,000 unseen test digits correctly, and the run will take ____ seconds. (Write both numbers in your log before continuing; §0.5 tells you the answer.)

---

## 0.1 Three words, three circles

> **🧭 Mental model: AI ⊃ ML ⊃ deep learning**

```text
┌──────────────────────────────────────────────────────────────────────────┐
│ ARTIFICIAL INTELLIGENCE: the goal. Machines doing things we'd call       │
│ intelligent. Any method: rules, search, logic, statistics, learning.     │
│   ┌──────────────────────────────────────────────────────────────────┐   │
│   │ MACHINE LEARNING: one family of methods. Behaviour is set by     │   │
│   │ numbers (parameters) chosen from EXAMPLES, not written rules.    │   │
│   │   ┌──────────────────────────────────────────────────────────┐   │   │
│   │   │ DEEP LEARNING: ML with many-layer neural networks        │   │   │
│   │   │ that learn their own features from raw data.             │   │   │
│   │   │   ┌──────────────────────────────────────────────────┐   │   │   │
│   │   │   │ Transformers, LLMs (GPT, Claude, Llama...)       │   │   │   │
│   │   │   └──────────────────────────────────────────────────┘   │   │   │
│   │   └──────────────────────────────────────────────────────────┘   │   │
│   └──────────────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────────────┘
```

> **One sentence:** AI is the goal, machine learning is the strategy of reaching it by fitting numbers to examples, and deep learning is the version of that strategy where the model is a many-layered neural network that also learns its own features.
> **Misconception replaced:** "AI, ML and deep learning are three names for the same thing." They are nested: every deep-learning system is ML, every ML system is (an attempt at) AI, but not the other way round. A chess program that searches with hand-written rules is AI and not ML.
> **Do now:** name one system you used today in each ring *but not the inner ones* (for example: a route planner, a spam filter, a photo app that finds faces).

### What each word has meant

The words are older than most of the methods. The term **artificial intelligence** comes from a proposal dated 31 August 1955 by John McCarthy, Marvin Minsky, Nathaniel Rochester and Claude Shannon for a summer workshop at Dartmouth College in 1956. Its founding conjecture: "every aspect of learning or any other feature of intelligence can in principle be so precisely described that a machine can be made to simulate it" ([the proposal](http://www-formal.stanford.edu/jmc/history/dartmouth/dartmouth.html)).

Since then the field has gone through three broad eras, each defined by *where the knowledge in the system comes from*:

```text
year  event                                                     mostly...
1950  Turing, "Computing Machinery and Intelligence" (Mind)       ┐
1955  Dartmouth proposal names "artificial intelligence"          │ SYMBOLIC AI:
1958  Rosenblatt's perceptron: a machine that learns weights      │ knowledge written
1959  Samuel's checkers program learns from play                  │ by people as rules,
1969  Minsky & Papert, Perceptrons: limits of one-layer networks  │ logic and search
1972  Lighthill report (UK) → funding cuts: first "AI winter"     │ (learning machines
1972  MYCIN (Stanford): an expert system for infections           │ existed at the
1980  R1/XCON configures computers at DEC: expert-systems boom    ┘ margins)
1986  Backpropagation trains multi-layer networks (Nature)        ┐ STATISTICAL ML:
1987  AI-hardware market collapses → second AI winter (to ~1993)  │ people design the
1989  Universal approximation theorem (Cybenko)                   │ features, the
1998  LeNet-5 and MNIST: a convolutional network reads digits     │ machine fits the
2006  Deep belief nets: training deep networks layer by layer     ┘ weights
2009  ImageNet: 3.2 million labelled images (14 million today)    ┐ DEEP LEARNING:
2012  AlexNet wins ImageNet by a wide margin                      │ the machine learns
2017  The Transformer ("Attention Is All You Need")               │ the features too
2022  ChatGPT                                                     ┘
```

Sources for the timeline: Turing ([Mind LIX(236), 1950](https://doi.org/10.1093/mind/LIX.236.433)); Minsky and Papert ([MIT Press](https://mitpressbookstore.mit.edu/book/9780262534772)); the Lighthill report, dated July 1972 and published in 1973 ([PDF](https://www.aiai.ed.ac.uk/events/lighthill1973/lighthill.pdf)), whose verdict was "In no part of the field have the discoveries made so far produced the major impact that was then promised"; MYCIN, begun in spring 1972 at Stanford ([Buchanan & Shortliffe, preface](https://impact.dbmi.columbia.edu/~ehs7001/Buchanan-Shortliffe-1984/Preface.pdf)); R1, "used on a regular basis by Digital Equipment Corporation's manufacturing organization since January of 1980" ([McDermott 1981](http://ojs.aaai.org/aimagazine/index.php/aimagazine/article/view/100/99)); backpropagation ([Rumelhart, Hinton & Williams 1986](https://www.nature.com/articles/323533a0)); universal approximation ([Cybenko 1989](https://doi.org/10.1007/BF02551274), [Hornik 1991](https://doi.org/10.1016/0893-6080(91)90009-T)); deep belief nets ([Hinton, Osindero & Teh 2006](https://doi.org/10.1162/neco.2006.18.7.1527)); ImageNet ([image-net.org](https://www.image-net.org/index.php)); AlexNet ([NeurIPS 2012](https://papers.nips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf)); ChatGPT, announced 30 November 2022 ([OpenAI, archived](https://web.archive.org/web/2022id_/https://openai.com/blog/chatgpt/)). The two "AI winters" (periods when funding and interest collapsed after promises outran results) are standard history, but the dates of the second rest on secondary sources ([for example](https://www.holloway.com/g/making-things-think/sections/the-second-ai-winter-19871993)); treat them as approximate. The history from 2017 on is Chapter 1's.

The three eras, side by side:

| Era | Where the knowledge comes from | Example | What it replaced | Why it hit a wall |
|---|---|---|---|---|
| Symbolic AI (1950s–1980s) | people write rules and logic | expert systems: `IF fever AND stiff neck THEN suspect meningitis` | "computers can only calculate" | rules are costly, brittle, and nobody can write down the rules of seeing or of English |
| Statistical ML (1990s–2000s) | people design **features** (measurable properties of the input); the machine fits **weights** for them | a spam filter counting words | "every rule must be written by hand" | the features are the hard part, redone for every task |
| Deep learning (2010s–) | the machine learns features *and* weights from raw data | AlexNet on photos; GPT on text | "features must be designed by experts" | needs far more data and compute; harder to inspect (Chapter 20) |

None of the eras is dead: search still runs chess engines, small feature-based models still run much of finance and medicine, and deep learning dominates perception and language.

### Why the word "AI" is contested today

"AI" is used today for at least four different things: (1) the research field from 1956; (2) any software that uses machine learning (a camera's face detector); (3) large language models and chat assistants in particular; (4) a hypothetical future system as capable as people at most tasks ("AGI", artificial general intelligence). People argue past each other because they mean different rings of the diagram.

Legal definitions are broad on purpose. The OECD's 2023 definition, which the EU's AI Act follows closely, says: "An AI system is a machine-based system that, for explicit or implicit objectives, infers, from the input it receives, how to generate outputs such as predictions, content, recommendations, or decisions that can influence physical or virtual environments" ([OECD, Nov 2023](https://oecd.ai/en/wonk/ai-system-definition-update); [EU AI Act, Art. 3(1)](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=OJ:L_202401689)). Read literally, even the 15-line character counter you build in §0.3 arguably qualifies. (my view) When you read "AI", ask which ring is meant; when you write, use the narrowest correct word ("a neural network classifier", "a language model").

### Where LLMs and Transformers sit

A **large language model (LLM)** is a deep neural network trained to predict the next piece of text, then adjusted to follow instructions; almost every LLM since 2018 is built on the **Transformer** architecture of the 2017 paper this tutorial is about. So an LLM sits in the innermost circle: deep learning (a many-layer network), therefore machine learning (its behaviour comes from about $10^{9}$–$10^{12}$ numbers fitted to text), therefore one approach to AI. Attention, the family tree of models and their history are Chapter 1 onwards.

---

## 0.2 What "learning from data" means

> **🧭 Mental model: a function with knobs, and a loop that turns them**

```text
           ┌──────────────── the four ingredients ─────────────────┐
  DATA ───►│ MODEL            LOSS                 OPTIMIZER       │
 (x, y)    │ guess = f(x;θ)   how wrong? one       which way to    │
 examples  │ θ = the knobs    number, e.g. mean    turn each knob, │
           │ (parameters)     of (guess − y)²      and how far     │
           └───────────────────────────────────────────────────────┘
     ┌────────────────┐   ┌──────────────┐   ┌────────────────────┐
     │ 1. GUESS       │──►│ 2. MEASURE   │──►│ 3. NUDGE THE KNOBS │──┐
     │ run the model  │   │ compute loss │   │ against the slope  │  │
     └────────────────┘   └──────────────┘   └────────────────────┘  │
              ▲                                                      │
              └────────────────── 4. REPEAT ◄────────────────────────┘
```

> **One sentence:** machine learning is a program whose behaviour is set by numbers (parameters) that a loop adjusts, a little at a time, to make a measured error on examples smaller.
> **Misconception replaced:** "The computer figures out the rules by itself, somehow." Nothing mysterious happens: a human picks the data, the model's shape, the error measure and the update rule; the loop then turns knobs downhill. Every word in that sentence is something you can print.
> **Do now:** before reading on, write down what you think the four ingredients would be for a spam filter.

### Rules versus examples

In ordinary programming you write the rule: `fahrenheit(c) = 1.8 * c + 32`. In machine learning you write a rule *with blanks*, `f(c) = w * c + b`, supply examples such as (0 °C, 32 °F) and (100 °C, 212 °F), and let a procedure fill the blanks so the outputs match. The blanks are the **parameters** (weights, knobs); the rule-with-blanks is the **model**; the examples are the **data**. The rest of this book does this with billions of knobs.

| Ingredient | What it is | In the line example below | In GPT-style LLMs (later chapters) |
|---|---|---|---|
| **Data** | examples of inputs, and (often) the desired outputs, called **labels** or **targets** | 10 points $(x, y)$ | trillions of tokens of text (§0.7) |
| **Model** | a function with parameters $\theta$: $\text{guess} = f(x; \theta)$ | $f(x) = w x + b$, 2 parameters | a Transformer, $10^9$–$10^{12}$ parameters (Chapter 7) |
| **Loss** | one number that says how wrong the guesses are on the data; lower is better | mean squared error | cross-entropy (Chapter 2.12, 16.4) |
| **Optimizer** | the rule that changes the parameters to lower the loss | gradient descent | AdamW (Chapters 10.4, 18.3) |

### Build it: fit a line by wiggling the knobs

Here is the smallest real learning problem. Ten points lie near a line; we pretend not to know which line.

```python
def make_line_data(n=10, seed=0):
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, n)                      # (n,)
    y = 2.0 * x + 1.0 + rng.normal(0.0, 0.1, n)       # true rule y = 2x + 1, plus noise
    return x, y

def line_loss(w, b, x, y):
    guess = w * x + b
    return float(np.mean((guess - y) ** 2))           # mean squared error
```

The **loss** here is the **mean squared error (MSE)**: for each point, take the gap between guess and truth, square it (so negative and positive gaps both count, and big misses count a lot), and average. With $w = 0, b = 0$ every guess is 0 and the loss is large.

Now the key question: **which way should each knob move?** You do not need calculus to answer it. Move one knob a tiny bit and watch the loss:

```python
def nudge_directions(w, b, x, y, eps=1e-4):
    base = line_loss(w, b, x, y)
    slope_w = (line_loss(w + eps, b, x, y) - base) / eps   # loss change per unit of w
    slope_b = (line_loss(w, b + eps, x, y) - base) / eps   # loss change per unit of b
    return slope_w, slope_b
```

If increasing $w$ by a hair makes the loss go *up*, the slope is positive and you should move $w$ *down*; if it makes the loss go down, move $w$ up. So the update is: **new knob = old knob − (learning rate) × slope**. The **learning rate** (here 0.5) sets how big a step to take. The list of slopes, one per knob, is called the **gradient**, and walking against it is **gradient descent**. Chapter 2.10–2.11 defines both properly, with derivatives; here, "slope" means exactly what the code computes.

```python
w, b = 0.0, 0.0                                       # start knowing nothing
for step in range(31):
    loss = line_loss(w, b, x, y)
    print(f"step {step:2d}  w={w:6.3f}  b={b:6.3f}  loss={loss:.4f}")
    sw, sb = nudge_directions(w, b, x, y)
    w -= 0.5 * sw                                     # move AGAINST the slope: downhill
    b -= 0.5 * sb
```

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/00_foundations.py --section line
```

**[run here]** (steps 13–27 trimmed; the full log is in `runs/00/line.txt`):

```text
== 0.2  Fit a line by wiggling the knobs ==
data x: [0.    0.111 0.222 0.333 0.444 0.556 0.667 0.778 0.889 1.   ]
data y: [1.013 1.209 1.508 1.677 1.835 2.147 2.464 2.65  2.707 2.873]
step  0  w= 0.000  b= 0.000  loss=4.4235
step  1  w= 1.202  b= 2.008  loss=0.4222
step  2  w= 0.977  b= 1.407  loss=0.1128
step  3  w= 1.132  b= 1.520  loss=0.0781
step  4  w= 1.176  b= 1.443  loss=0.0656
step  5  w= 1.243  b= 1.421  loss=0.0562
step  6  w= 1.297  b= 1.387  loss=0.0483
step  7  w= 1.349  b= 1.360  loss=0.0417
step  8  w= 1.397  b= 1.334  loss=0.0361
step  9  w= 1.441  b= 1.310  loss=0.0313
step 10  w= 1.481  b= 1.288  loss=0.0273
step 11  w= 1.518  b= 1.268  loss=0.0239
step 12  w= 1.552  b= 1.250  loss=0.0210
...
step 28  w= 1.840  b= 1.093  loss=0.0063
step 29  w= 1.848  b= 1.088  loss=0.0061
step 30  w= 1.856  b= 1.084  loss=0.0059
exact least-squares answer: w=1.943  b=1.037  loss=0.0052
keep going to step 300: w=1.943  b=1.037  loss=0.0052
at w=0,b=0: slope_w=-2.404  slope_b=-4.017  (negative -> increasing the knob lowers the loss)
```

Every training log you will ever read has this shape:

- **Step 0 → 1:** the loss falls from 4.42 to 0.42. Both starting slopes were negative (−2.404, −4.017), so both knobs moved up; big errors make big slopes and big steps.
- **Steps 1 → 3:** $b$ overshoots to 2.008 and comes back to 1.407: the step was too large for that knob. Too large a learning rate makes the overshoot grow until the loss explodes; too small makes everything crawl (Chapter 18.4).
- **Steps 10 → 30:** the loss falls ever more slowly (0.0273, then 0.0059): near the bottom the ground is flat, so slopes and steps are small.
- **The answer:** by step 300 the loop reaches $w = 1.943$, $b = 1.037$, exactly what the closed-form least-squares formula gives. Not $w = 2, b = 1$, because the noise moved the points; from these 10 points that is the best line under this loss, and the remaining 0.0052 is noise no line can remove.

For a line there is a formula for the best knobs; for a neural network there is none, and this same loop is the only method.

### The same thing in PyTorch: what a framework automates

Wiggling each knob costs one extra run of the model per knob. That is fine for 2 knobs and hopeless for a billion. **PyTorch** (the deep-learning library used throughout this tutorial; Chapter 4.5) computes all the slopes at once, exactly, with a method called **automatic differentiation** (autograd). Here is the same fit:

```python
import torch
xt, yt = torch.tensor(x), torch.tensor(y)
w = torch.zeros((), dtype=torch.float64, requires_grad=True)   # "track slopes for me"
b = torch.zeros((), dtype=torch.float64, requires_grad=True)
for step in range(30):
    loss = ((w * xt + b - yt) ** 2).mean()        # same model, same loss
    loss.backward()                               # fills w.grad and b.grad with the slopes
    with torch.no_grad():
        w -= 0.5 * w.grad; b -= 0.5 * b.grad      # same update
        w.grad = None; b.grad = None              # clear for the next step
```

**[run here]**:

```text
torch autograd at w=0,b=0: dloss/dw=-2.404  dloss/db=-4.017
torch autograd, 30 steps: w=1.856  b=1.084  loss=0.0059
```

The slopes agree with the wiggled ones to the printed decimals, and after 30 steps so do the knobs. PyTorch automated one thing, computing the slopes; the model, loss, learning rate and stopping are still yours. Chapter 3.8 computes such slopes by hand, Chapter 15 for a whole Transformer.

---

## 0.3 The kinds of learning

> **🧭 Mental model: what plays the role of the "right answer"?**

```text
SUPERVISED        input ──► model ──► guess  ◄── compare ── label a PERSON provided
SELF-SUPERVISED   part of the data ──► model ──► guess ◄── compare ── the REST of the data
UNSUPERVISED      data ──► model ──► structure (groups, a compressed code); no answer key
REINFORCEMENT     state ──► model ──► action ──► world ──► REWARD (a score, often delayed)
```

> **One sentence:** the kinds of learning differ in where the error signal comes from: human labels, the data itself, the data's own structure, or a reward for actions.
> **Misconception replaced:** "Machine learning needs people to label everything." The models behind modern AI learned most of what they know from unlabelled text, by predicting hidden parts of it.
> **Do now:** for each row, think of one task where that signal is cheap and one where it is expensive.

| Kind | The signal | Example task | Typical loss | Where in this tutorial |
|---|---|---|---|---|
| **Supervised: classification** | a label from a fixed set | which digit is this? (MNIST, §0.5) | cross-entropy | Ch 3, 11 (fine-tuning a classifier) |
| **Supervised: regression** | a label that is a number | house price from its size; the line in §0.2 | mean squared error | §0.2, §0.6 |
| **Supervised: sequence-to-sequence** | a target sequence | English sentence → German sentence (the 2017 paper) | cross-entropy per token | Ch 5, 7, 9, 23 |
| **Unsupervised** | none; find structure | group customers into clusters; compress images | reconstruction error, cluster spread | Ch 20 (sparse autoencoders) |
| **Self-supervised** | the data itself: hide part, predict it | predict the next character or word (§0.3 below); fill in a masked word (BERT) | cross-entropy | Ch 5.4, 12.2, 16, 19 |
| **Reinforcement learning (RL)** | a reward after actions | win a game; give an answer a person prefers; solve a maths problem correctly | expected reward (policy gradient) | Ch 24, 43 |

**Classification** chooses among fixed categories; **regression** predicts a number; a **label** (target) is the correct answer attached to an example; **clustering** groups similar examples without being told the groups. **Cross-entropy**, the standard classification loss, is the negative logarithm of the probability the model gave the right answer: small when confident and right, large when confident and wrong (Chapter 2.12). A **reward** is a number the environment returns after an action.

### Self-supervision: the trick that makes LLMs possible

Human labels are expensive. **Self-supervised learning** makes the label out of the data: hide the next character of a text and predict it. Every position in every document becomes a training example with a free, correct label, which is why language models can train on trillions of words nobody annotated. **Pre-training** a GPT-style LLM is exactly this, with tokens instead of characters and a Transformer instead of a table of counts; **post-training** with supervised data and reinforcement learning then turns it into an assistant (Chapters 24, 43).

Here is the tutorial's first language model, a **character bigram model** ("bigram": a pair of adjacent symbols). It predicts the next character from the current one using nothing but counts. The training text is the paper itself, `paper/attention_is_all_you_need.txt`, lower-cased and reduced to letters, spaces, commas and full stops.

```python
def train_bigram(text):
    chars = sorted(set(text))                                         # the vocabulary
    idx = {c: i for i, c in enumerate(chars)}
    counts = np.zeros((len(chars), len(chars)))                       # (V, V)
    for a, b in zip(text, text[1:]):                                  # every (current, next) pair
        counts[idx[a], idx[b]] += 1                                   # the "label" is just the next char
    probs = (counts + 1) / (counts + 1).sum(axis=1, keepdims=True)    # +1 so nothing is impossible
    return chars, idx, probs

def sample_bigram(chars, idx, probs, start="t", n=80, seed=0):
    rng = np.random.default_rng(seed)
    out = [start]
    for _ in range(n):
        p = probs[idx[out[-1]]]                                       # (V,) distribution over next char
        out.append(chars[rng.choice(len(chars), p=p)])                # roll a weighted die
    return "".join(out)
```

Each row of `probs` is a **probability distribution** (non-negative numbers summing to 1) over the next character. Generating means rolling a die weighted by that row, appending the result, and repeating: **autoregressive** generation, which is how every GPT-style model writes (Chapter 5.4).

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/00_foundations.py --section bigram
```

**[run here]**:

```text
== 0.3  A character bigram model: the first language model ==
corpus: 37,205 characters, vocabulary of 29 symbols: ' ,.abcdefghijklmnopqrstuvwxyz'
training pairs (input char -> label char): 33,483; e.g. 'p'->'r', 'r'->'o', 'o'->'v', 'v'->'i', 'i'->'d', 'd'->'e'
after 't': 'h' 0.21  'i' 0.18  ' ' 0.14  'e' 0.12  'o' 0.07
after 'q': 'u' 0.68  ' ' 0.04  'i' 0.03  ',' 0.02  'k' 0.02
after ' ': 't' 0.14  'a' 0.12  'o' 0.07  's' 0.07  'i' 0.05
samples from the bigram model:
   tin , tiontp t s tind ariomyusiomasecntthecokaten tofr f jpe il ofodul 
   tht.cheren secran ilas lytmin wh orgt me ptinsemodior, batrrea prof prw
   teat or, den iongure ffrncthe aititinfithonsepin a resplyere aiob t jfn
samples from a uniform model (no learning):
   tpe, uxosmyu v scwmfj aqpoizzqpqiarmflwyhngogiwdp.vtdw,gbkud,ic.nfqcyha
held-out bits/char: uniform 4.86   bigram 3.59
```

What to notice:

- **The labels were free:** 33,483 training pairs (the first 90% of the text) from one document, no annotation.
- **It learned regularities of English:** after `t`, `h` is likeliest (0.21); after `q`, `u` gets 0.68 (not 1.0: the +1 gives every pair some probability, and `q` is rare here); after a space, `t`, because "the" is the commonest word.
- **The samples** have plausible pairs and a few real short words ("a", "or", "me") but no meaning; the uniform model's output has no regularities at all. One character of context cannot make words.
- **The held-out number:** on the last 10% of the text, which the counts never saw, the bigram model needs 3.59 bits per character against 4.86 ($\log_2 29$) for the uniform model. Fewer bits means less surprise at real text; Chapter 16.7–16.8 turns this into perplexity and compression, the number every language model is judged by.

From this table to GPT is three steps: replace the table by a neural network (§0.4), give it far more context (Chapters 5, 6), and train on far more text (§0.7). The task stays the same.

---

## 0.4 What a neural network is

> **🧭 Mental model: weighted sums with bends in between**

```text
 input x        layer 1                         layer 2 (output)
 (2 numbers)    16 neurons                      2 neurons = 2 class scores
   x1 ─┬──► [ w·x + b ] ──► ReLU ──┐
       ├──► [ w·x + b ] ──► ReLU ──┼──► [ w·h + b ] ──► score for class 0
   x2 ─┼──►      ...               │
       └──► [ w·x + b ] ──► ReLU ──┴──► [ w·h + b ] ──► score for class 1
              weighted     the bend       weighted
              sum          (nonlinearity) sum
```

> **One sentence:** a neural network is a stack of layers, each computing many weighted sums of its inputs followed by a simple bend (a nonlinearity); training adjusts the weights.
> **Misconception replaced:** "A neural network is a simulation of the brain." The name is historical; what runs is multiply, add and `max(0, z)`. What is interesting is what that arithmetic can represent with many weights and layers.
> **Do now:** run `--section stack` (below) and check one line of its output with pencil and paper.

### One neuron

A **neuron** (or unit) takes a list of numbers $x_1, \dots, x_n$, multiplies each by a weight, adds them up with a bias $b$, and passes the result through an **activation function**:

$$z = w_1 x_1 + w_2 x_2 + \dots + w_n x_n + b, \qquad \text{output} = \text{ReLU}(z) = \max(0, z).$$

**ReLU** (rectified linear unit) keeps positive values and replaces negative ones with zero. It is the simplest useful bend. With weights $(0.5, 1.5)$ and bias $0.25$:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/00_foundations.py --section stack
```

**[run here]**:

```text
== 0.4  One neuron: weighted sum, then a nonlinearity ==
x=[2.0, 1.0]  z = 0.5*2 + 1.5*1 + 0.25 = 2.75   ReLU(z) = 2.75
x=[2.0, -1.0]  z = 0.5*2 + 1.5*-1 + 0.25 = -0.25   ReLU(z) = 0
```

You can read a neuron as a detector: it "fires" (outputs something positive) when the input lies on one side of a line, and stays silent on the other side. Its weights decide which line.

### Why the nonlinearity is the whole point

A **layer** is many neurons reading the same input; computing all their weighted sums at once is one **matrix multiplication** (a matrix is a grid of numbers; Chapter 2.5). A network without activations is matrix after matrix, and two matrices in a row always equal one matrix:

**[run here]** (same command, continued):

```text
== 0.4  Stacking linear maps is still linear ==
A = [[1.0, 2.0], [0.0, 1.0]]  B = [[2.0, 0.0], [1.0, -1.0]]  x = [1.0, 1.0]
B @ (A @ x) = [6.0, 2.0]
C = B @ A   = [[2.0, 4.0], [1.0, 1.0]]    C @ x = [6.0, 2.0]
with ReLU between: f(x) = [6.0, 2.0]   f(-x) = [0.0, 0.0]   -f(x) = [-6.0, -2.0]
linear maps always satisfy g(-x) = -g(x); f breaks it, so no single matrix equals f
```

Check the first line by hand: $A x = (1\cdot1 + 2\cdot1,\ 0\cdot1 + 1\cdot1) = (3, 1)$, then $B(3, 1) = (2\cdot3 + 0\cdot1,\ 1\cdot3 - 1\cdot1) = (6, 2)$. The single matrix $C = BA$ gives the same answer for *every* input, so a hundred linear layers can do only what one can: draw straight lines (flat planes, in more dimensions). A ReLU between them breaks this: a linear map must satisfy $g(-x) = -g(x)$, but $f(-x) = (0, 0) \neq (-6, -2)$. The bends let stacked layers fold space into curved shapes; without them, depth buys nothing.

### Layers, width, depth, and what a network can represent

Stacked layers form a **multilayer perceptron (MLP)** (also called a fully connected or feed-forward network). **Width** is the number of neurons in a layer, **depth** the number of layers; layers between input and output are **hidden layers**, and their outputs are the network's **activations**.

The **universal approximation theorem** ([Cybenko 1989](https://doi.org/10.1007/BF02551274); [Hornik 1991](https://doi.org/10.1016/0893-6080(91)90009-T)) says a network with *one* hidden layer and enough neurons can approximate any continuous function on a bounded region as closely as you like. Stated honestly: such weights *exist*; the theorem does not say gradient descent will *find* them, how many neurons it takes (possibly astronomically many), or how much data pins them down. In practice the field found that deep networks of moderate width train and generalize better than very wide shallow ones; why depth helps so much is only partly understood (my view).

### Build it: a 2-layer network on two moons

**Two moons** is two interleaved half-circles of points, one per class; no straight line separates them. Our network is 2 inputs → 16 hidden ReLU neurons → 2 class scores, 82 parameters. The forward pass:

```python
def mlp_forward(p, X):
    z1 = X @ p["W1"] + p["b1"]                        # (N, 16) weighted sums
    h = np.maximum(z1, 0.0)                           # (N, 16) ReLU: the nonlinearity
    logits = h @ p["W2"] + p["b2"]                    # (N, 2) one score per class
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = e / e.sum(axis=1, keepdims=True)          # (N, 2) softmax: scores -> probabilities
    return probs, (X, z1, h)
```

Comments like `(N, 16)` give each array's **shape**: N examples by 16 numbers. **Softmax** (Chapter 2.9) turns scores into probabilities summing to 1; the loss is cross-entropy. The slopes come from a hand-written **backward pass**, ten lines in `mlp_backward` that apply the chain rule from output back to input (Chapter 3.8 derives each line); the code checks it against §0.2's wiggling on all 82 knobs before trusting it. For comparison we train a **linear model** (no hidden layer). Both get 2,000 steps on 400 points and are tested on 400 fresh points.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/00_foundations.py --section moons
```

**[run here]**:

```text
== 0.4  Two moons: linear model vs 2-layer MLP (NumPy, hand-written backward) ==
linear model (no hidden layer): train acc 0.882  test acc 0.873
MLP 2->16->2 step    0: loss 0.6279  train acc 0.748  test acc 0.715
MLP 2->16->2 step   20: loss 0.2409  train acc 0.887  test acc 0.873
MLP 2->16->2 step  200: loss 0.1069  train acc 0.958  test acc 0.953
MLP 2->16->2 step 2000: loss 0.0186  train acc 0.995  test acc 0.993
MLP parameters: 82
backward pass vs wiggle-each-knob slopes, max difference: 1.16e-10
saved tutorial/figures/00_moons.png
PyTorch MLP after 2000 steps: loss 0.0165  test acc 0.990
```

![Decision boundaries on two moons: a linear model draws one straight line (test accuracy 0.87); the MLP starts with a random boundary (0.71), is roughly linear at step 20 (0.87), and wraps around the moons by step 2000 (0.99).](figures/00_moons.png)

Each panel colours the plane by the predicted class; where the colours meet is the **decision boundary**. The linear model can only draw a straight line and tops out at 87.3% on test points. The MLP starts with a random boundary (71.5%), is nearly straight at step 20 (87.3%), and by step 2,000 has bent around the moons (99.3%); each hidden ReLU neuron contributes one fold line. The backward pass agrees with wiggling to $1.16 \times 10^{-10}$, rounding noise (a bug gives differences near 1). This **gradient check** is how you test any hand-written backward pass (Chapter 15). Why not just wiggle? It costs one extra forward pass per knob; the backward pass gets all slopes for about two forward passes' cost. For the paper's base model, about 65 million parameters (Table 3), that is the difference between possible and impossible.

The same network in PyTorch, where `loss.backward()` writes the backward pass for us:

```python
import torch, torch.nn as nn
torch.manual_seed(0)
Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y)
model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2))   # 2 -> 16 -> 2
opt = torch.optim.SGD(model.parameters(), lr=0.5)                       # the optimizer
for step in range(2000):
    loss = nn.functional.cross_entropy(model(Xt), yt)   # forward pass + loss
    opt.zero_grad()                                     # clear old slopes
    loss.backward()                                     # backward pass (autograd)
    opt.step()                                          # nudge every knob
```

It reaches loss 0.0165 and test accuracy 0.990 **[run here]**, close to the NumPy version (its random starting weights differ). These lines are the skeleton of every training script in this book, up to the GPT of Chapter 19.

### The vocabulary of training, defined once

| Term | Meaning | In the moons run |
|---|---|---|
| **parameters** (weights and biases) | the numbers training adjusts | 82 numbers in `W1, b1, W2, b2` |
| **activations** | the intermediate outputs the network computes for a given input | `h`, the 16 ReLU outputs per point |
| **forward pass** | running inputs through the network to get outputs and the loss | `mlp_forward` |
| **backward pass** | computing the slope of the loss for every parameter, from the output back to the input (**backpropagation**) | `mlp_backward`; in PyTorch `loss.backward()` |
| **step** (iteration, update) | one forward pass, one backward pass, one change of every parameter | 2,000 steps |
| **batch** (mini-batch) | the examples used in one step; big datasets use a random batch per step | all 400 points here; 64 images on MNIST (§0.5) |
| **epoch** | one full pass over the training set | here 1 step = 1 epoch; on MNIST 1 epoch = 938 steps |
| **learning rate** | the multiplier on the slope in each update | 0.5 |

Chapter 3 rebuilds all of this one neuron at a time, with every number of a backward pass shown; Chapter 4.8 walks the PyTorch loop line by line.

---

## 0.5 Why "deep", and what changed in 2012

> **🧭 Mental model: layers learn features, from simple to abstract**

```text
 OLD WAY (statistical ML)                     NEW WAY (deep learning)
 pixels ─► [features a PERSON designed:       pixels ─► layer 1 ─► layer 2 ─► ... ─► class
            stroke angles, loops, corners] ─►            edges     parts           "7"
            small learned model ─► class                 (all of it learned from examples)
```

> **One sentence:** "deep" learning means the network's many layers learn the features themselves, each layer building on the one below, instead of a person designing them; it took over when enough data, fast parallel hardware and a few training tricks arrived together around 2012.
> **Misconception replaced:** "Deep learning was a sudden new idea in 2012." Backpropagation is from 1986 and convolutional networks read digits in 1998. What changed in 2012 was scale: a million labelled images, GPUs, and tricks that made big networks trainable.
> **Do now:** before running §0.5's code, check that your 🧠 Think prediction is written down.

### Representation learning

A **feature** is a property of the input that helps with the task ("has a closed loop"). In the statistical-ML era people designed features per task and the algorithm only weighted them. **Representation learning** lets the network learn its own: AlexNet's first layer learned "frequency- and orientation-selective kernels, as well as various colored blobs" (its Figure 3), detectors nobody wrote, and deeper layers combine them into parts and objects. Chapter 20 finds learned features inside a trained Transformer. "Deep" counts the layers in this chain; there is no fixed threshold.

### The ImageNet moment

**ImageNet** is a dataset of 14,197,122 images in 21,841 categories, labelled through Amazon Mechanical Turk, an online marketplace for paid small tasks ([image-net.org](https://www.image-net.org/index.php); [Deng et al. 2009](https://www.image-net.org/static_files/papers/imagenet_cvpr09.pdf)). Its yearly competition (ILSVRC) used a subset of about 1.2 million training images in 1,000 classes. In 2012, **AlexNet** (Krizhevsky, Sutskever and Hinton), a convolutional network with 60 million parameters, which took "between five and six days to train on two GTX 580 3GB GPUs", reached "a winning top-5 test error rate of 15.3%, compared to 26.2% achieved by the second-best entry" ([NeurIPS 2012 paper](https://papers.nips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf)). "Top-5 error" counts a prediction as wrong only if the true class is not among the model's five best guesses. A caveat summaries drop (paper §6): one network of that design scored 18.2%; the 15.3% averaged seven networks, two of them pre-trained on the larger ImageNet Fall 2011 release. Within a few years almost every entry was a deep network. Three enablers arrived together:

1. **Data.** A million labelled images, enough for 60 million parameters to learn features instead of memorizing (§0.6).
2. **Compute.** GPUs, built for games, are very fast at the matrix multiplications networks are made of (§0.8); AlexNet's authors wrote "a highly-optimized GPU implementation" themselves.
3. **Tricks.** ReLU, which the paper found trains much faster than S-shaped activations; dropout (randomly switching off neurons in training; Chapter 10.6); data augmentation (training on shifted, flipped copies); better initialization (Chapter 18.8).

**The scaling story, in one paragraph.** After 2012 the pattern repeated: bigger networks on more data with more compute kept getting better, often predictably. For language models, loss falls as a smooth power law in model size, data and compute ([Kaplan et al. 2020](https://arxiv.org/abs/2001.08361); `paper/explainers/kaplan_scaling_laws_2001.08361.md`), and the Transformer turned compute into quality more efficiently than the recurrent networks before it. Chapter 1 tells that story, Chapter 12.11 introduces scaling laws, Chapter 22 does the arithmetic.

### Build it: a digit reader on your CPU

Now the 🧠 Think experiment. Each 28×28 MNIST image becomes 784 numbers between 0 (no ink) and 1 (full ink). The network is an MLP 784 → 256 → 10 (one score per digit), 203,530 parameters, trained for one epoch (938 steps) on random mini-batches of 64 images with learning rate 0.1. Gradient descent on random batches is **stochastic gradient descent (SGD)**.

```python
model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))   # 784 -> 256 -> 10
opt = torch.optim.SGD(model.parameters(), lr=0.1)
for step in range(938):                                   # 938 x 64 ≈ 60,000 images = 1 epoch
    idx = perm[step * 64:(step + 1) * 64]                 # the next 64 shuffled images
    loss = F.cross_entropy(model(Xtr[idx]), ytr[idx])     # (64, 10) scores vs (64,) labels
    opt.zero_grad(); loss.backward(); opt.step()
```

To judge the result, the script also measures two **baselines** (simple reference results any claim must beat): always guessing the commonest digit, and a linear model. Then it trains nine more epochs and tests the model on altered test images.

```bash
mkdir -p work/chapters/ch00
OMP_NUM_THREADS=4 .venv/bin/python code/00_foundations.py --section mnist | tee work/chapters/ch00/mnist.txt
```

`tee` shows the output and also saves it to `work/chapters/ch00/mnist.txt`, so your log can cite the raw numbers later. The first run downloads MNIST (about 12 MB compressed, 64 MB on disk) into `runs/00/data/`, a shared cache that git ignores; later runs reuse it. **[run here]** (download progress bars removed):

```text
== 0.5  MNIST: 784 -> 256 -> 10 MLP, one epoch, CPU ==
train (60000, 784)  test (10000, 784)  (loaded in 0.5s)
training images per digit: [5923, 6742, 5958, 6131, 5842, 5421, 5918, 6265, 5851, 5949]
baseline 'always guess 1': test acc 0.1135
linear model (784 -> 10, 7,850 params), 1 epoch: test acc 0.9079  (0.1s)
  step    0  batch loss 2.301
  step  100  batch loss 0.788
  step  300  batch loss 0.383
  step  937  batch loss 0.252
MLP (203,530 params), 1 epoch = 938 steps of 64 images, 0.3s: train acc 0.9262  test acc 0.9277  -> 723 of 10000 test images wrong
per-digit test acc: 0:0.983  1:0.975  2:0.911  3:0.937  4:0.934  5:0.868  6:0.953  7:0.927  8:0.854  9:0.924
most common confusions (true->guess, count): 5->3 (43), 8->3 (41), 4->9 (41)
saved tutorial/figures/00_mnist_errors.png (test indices [8, 33, 77, 92, 124, 149, 193, 217, 233, 241] )
same MLP after 10 epochs (2.3s more): train acc 0.9873  test acc 0.9769
  test digits shifted right 2 px: test acc 0.8138
  test digits shifted right 4 px: test acc 0.3495
  test digits with colours inverted (white on black -> black on white): test acc 0.0832
```

**Score your prediction now:** 0.3 seconds of training, 92.77% of unseen test digits correct. Write the gap in your log.

This is the measurement that answers the 🧠 question. The question was whether a network with 203,530 adjustable numbers and no hand-designed features would just memorize its 60,000 training images. The evidence is the test accuracy on 10,000 images it never saw (92.77%, against 11.35% for always guessing the commonest digit and 90.79% for the linear model in the same output). It rules out pure memorization *on digits like the training digits*; it does not rule out the failure under shifted digits that the next section measures.

Ten test digits the one-epoch MLP got wrong, each labelled with the true digit and the model's guess, for example a 5 guessed as 6 and a 4 guessed as 6. (not included in public edition)

### What the accuracy number does and does not mean

**What it means.** Of 10,000 digits from the same collection that the model never trained on, 9,277 were classified correctly. The starting loss, 2.301, is a know-nothing model's: $\ln 10 = 2.303$, the cross-entropy of a uniform guess over 10 digits.

**What it needs next to it.**

- **Baselines.** Always guessing "1" (the commonest digit) gets 11.35%; the linear model gets 90.79%. The hidden layer bought two points in one epoch, and ten epochs reach 97.69%.
- **Scale.** LeCun's table lists 12.0% error for a linear classifier, 4.7% for a 300-unit two-layer network, 0.95% for the convolutional LeNet-5 (1998) and 0.23% for a committee of 35 convolutional networks (2012) ([archived MNIST page](https://web.archive.org/web/2024/http://yann.lecun.com/exdb/mnist/)). Our 2.31% after ten epochs is where a plain MLP should be.
- **The per-class picture.** Zeros are right 98.3% of the time, eights only 85.4%; the commonest confusion is 5 read as 3 (43 times). An average hides this.

**What it does not mean.**

- **That the model "can read digits".** It scores well on digits *like the training digits*: centred, ink on an empty background. Shift the test digits 2 pixels right, which a person would not notice, and the ten-epoch model falls from 97.69% to 81.38%; 4 pixels, 34.95%; inverted (each pixel replaced by 1 − pixel, so the background becomes ink), 8.32%, worse than guessing. It learned "ink at these pixels means 7", not seven-ness. This is **distribution shift** (§0.7). Convolutional networks (the kind LeNet-5 and AlexNet are; Chapter 5.9) build in some tolerance to shifts, and Chapter 26.4 returns to MNIST with one and with a Vision Transformer; nothing builds in tolerance to every change.
- **That the number is exact.** Change the seed and it moves; the 🔬 experiment at the end of this chapter measures by how much (predict the size there, before you run it).

---

## 0.6 Generalization: knowing versus memorizing

> **🧭 Mental model: the U-curve**

```text
 capacity:        too little  ──────►  about right  ──────►  too much
 training error:  high                 low                    ~0
 test error:      high                 LOWEST                 high again
 diagnosis:       underfit (bias)                             overfit (variance)
                  test error traces a U as capacity grows
```

> **One sentence:** a model is only useful if it does well on data it has not seen (it **generalizes**); training error keeps falling as you add capacity, but error on new data falls and then rises again once the model starts fitting the noise.
> **Misconception replaced:** "If the model fits the training data perfectly, it has learned the task." A perfect fit is often the sign that it memorized the training set, noise included.
> **Do now:** run `--section overfit` and find the degree with the lowest test error before reading the table below.

### Train, validation, test

Split the data three ways before you start. The **training set** is what the optimizer fits. The **validation set** (development set) is held out for *your* choices: model size, learning rate, when to stop. The **test set** is used once, at the end, to report the number; make choices on it and it silently becomes a second validation set, and your number is optimistic. (In this chapter nothing was tuned on the MNIST test set: learning rate 0.1 and 256 hidden units were fixed before running.)

### Overfitting, shown

Take 10 noisy points from $y = \sin(\pi x)$ and fit polynomials of increasing **degree**. Degree $d$ means $d + 1$ knobs, so degree measures the model's **capacity**: how many shapes it can take. The test set is 1,000 fresh points with the same noise.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/00_foundations.py --section overfit
```

**[run here]**:

```text
== 0.6  Overfitting: 10 training points, polynomials of degree 1..15 ==
degree  knobs  train MSE   test MSE
     0      1     0.4551     0.6139
     1      2     0.2141     0.2739
     2      3     0.2075     0.2667
     3      4     0.0136     0.0973
     5      6     0.0049     0.1218
     7      8     0.0010     0.1685
     9     10     0.0000    36.9173
    15     16     0.0000    49.8673
noise floor (variance of the noise we added): 0.0400
saved tutorial/figures/00_overfit.png
```

![Polynomial fits to 10 noisy points of sin(pi x): degree 1 is a straight line that misses the curve; degree 3 follows it closely; degree 9 passes through every point but swings far outside the plot between them. The right panel shows training error falling to zero as degree grows while test error is lowest at degree 3 and explodes at degree 9 and 15.](figures/00_overfit.png)

- **Degrees 0–2 underfit:** too few knobs to bend like a sine.
- **Degree 3 is the sweet spot:** test error 0.097, still above the noise floor of 0.04 (the error no model can remove), partly because the points leave a gap between $x \approx -0.45$ and $x \approx 0.1$.
- **Degree 9 has as many knobs as points:** it passes through all 10 (train error 0.0000) and swings wildly between them (test 36.9, about 380 times degree 3's). Degree 15 has more knobs than points; of the infinitely many exact fits the code returns the smallest-coefficient one, no better (49.9).

Degree 9 knows the 10 points perfectly and the curve not at all: **memorizing**, not **generalizing**. That is why every number in this tutorial is reported on held-out data.

### Bias and variance, intuitively

Too little capacity is wrong the same way for any sample: degree 1 draws roughly the same tilted line for any 10 points from the sine. That systematic error is **bias**. Too much capacity fits each sample's noise, so the fit changes wildly between samples: that sensitivity is **variance**. Expected test error (for squared error) is bias squared plus variance plus the noise floor, and the U-curve is the trade between them. Large neural networks bend this picture: heavily over-parameterized networks often generalize *better* as they grow ("double descent", [Nakkiran et al. 2019](https://arxiv.org/abs/1912.02292); `paper/explainers/nakkiran_deep_double_descent_1912.02292.md`). Keep the U-curve as a first model, not a law.

### Regularization, leakage, and the training-set trap

**Regularization** is anything that discourages fitting noise: penalizing large weights (**weight decay**), randomly dropping activations in training (**dropout**), stopping when validation error rises (**early stopping**), more data (Chapters 10.6, 18.7).

**Data leakage** is test information getting into training, so the test number measures memory: near-copies in both sets, normalization statistics computed on all the data, hyperparameters chosen by test score, and, for LLMs, benchmark questions somewhere in the web-scale training text (**contamination**, §0.7).

**The training-set trap.** Training accuracy measures fit, not the task. The 🔬 experiment at the end of this chapter asks the research question this raises: if you train on only 1,000 MNIST images, how far apart do training accuracy and test accuracy end up? Write your guess there before running it; the measured table is the answer, and it is the evidence for this paragraph. Measuring generalization properly is a craft of its own: Chapter 42.

---

## 0.7 Data: the quiet half

> **🧭 Mental model: the model is a compressed summary of its data**

```text
 the world ─► collection ─► cleaning, dedup ─► labels? ─► split ─► TRAIN │ VAL │ TEST
     │          (what got        (what got        (who        (no leaks
     │           recorded?)       thrown away?)    decided?)   between)
     └──── what the model can know is bounded by what survives this pipeline
```

> **One sentence:** a model can only learn what is in its data, in the proportions it is there; most failures that look like model problems are data problems.
> **Misconception replaced:** "Data is just the input; the model is where the intelligence is." In practice, choosing, cleaning and checking data is at least half the work, and most of the difference between good and bad models of the same size.
> **Do now:** open `runs/00/data/MNIST/raw/` and note the size of `train-images-idx3-ubyte`. Predict it from 60,000 × 28 × 28 before you look.

### What a dataset is

A **dataset** is a collection of **examples** (samples), each one input, often with a label. The basic units depend on the medium: **pixels** for images (MNIST: 784 bytes per image, so 60,000 images are 47,040,000 bytes plus a 16-byte header; `ls -l` shows 47,040,016 **[run here]**), characters or **tokens** for text (a token is a word or part of a word; Chapters 5.2, 14), samples for audio.

**Labels cost money and judgement.** ImageNet's were bought image by image from crowd workers; labels contain mistakes, and the categories themselves are someone's choices. Self-supervision (§0.3) avoids the cost, one reason it scaled.

### When the data and the world disagree

- **Distribution shift.** When deployment data differ from training data, performance drops, sometimes catastrophically (§0.5: 4 pixels of shift, 97.69% → 34.95%). Real cases: a medical model moved to another hospital's scanner; a language model trained on text up to 2024 asked about 2026.
- **Bias in data.** Groups, dialects or situations that are rare in the data get worse predictions, and the data's associations are reproduced. Fixing it means changing the data, the objective, or how the system is used.
- **Duplicates and contamination.** Web data repeat themselves; duplicates waste compute and encourage memorization, and copies of test questions inflate scores. **Deduplication** is standard (Chapter 39); contamination checks are in Chapter 42.

### Scale

| Dataset | Unit | Size | Source |
|---|---|---|---|
| Bigram corpus (§0.3) | characters | 37,205 | **[run here]** |
| MNIST (1998) | 28×28 grey images | 60,000 train + 10,000 test | [MNIST page](https://web.archive.org/web/2024/http://yann.lecun.com/exdb/mnist/) |
| ImageNet ILSVRC subset (2012) | photos | ~1.2 million train, 1,000 classes | [AlexNet paper](https://papers.nips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf) |
| WMT 2014 English–German (the paper's data) | sentence pairs | about 4.5 million | paper §5.1 |
| WMT 2014 English–French | sentences | 36 million | paper §5.1 |
| GPT-3 training (2020) | tokens | 300 billion | [Brown et al. 2020](https://arxiv.org/abs/2005.14165) |
| Chinchilla (2022) | tokens | 1.4 trillion | [Hoffmann et al. 2022](https://arxiv.org/abs/2203.15556) |
| Llama 3 pre-training (2024) | tokens | about 15 trillion (15.6T for the 405B model) | [Dubey et al. 2024](https://arxiv.org/abs/2407.21783) |
| FineWeb (open web corpus) | tokens | more than 18.5 trillion (originally 15T) | [dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb) |

Counting each token as one prediction, MNIST to Llama 3 is a factor of a few times $10^{8}$ in training examples. Chapter 39 shows how trillion-token data are collected, filtered and deduplicated.

### Licences and ethics

Every dataset has terms. FineWeb, for example, is released under ODC-By and is "also subject to CommonCrawl's Terms of Use" ([dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb)). Whether training on copyrighted text and images is lawful is being argued in courts and studied by governments; the US Copyright Office released a pre-publication report on generative-AI training in May 2025 ([copyright.gov/ai](https://www.copyright.gov/ai/)). This is not legal advice: read the licence of every dataset and model you use, and record it in your write-ups (Chapter 46).

(my view) The ethical questions are technical questions too: who is represented in the data, who labelled it and under what conditions, whose writing was used without being asked, and who bears the cost when the model is wrong. You should be able to answer them about any model you train.

---

## 0.8 Compute: the other quiet half

> **🧭 Mental model: deep learning is mostly multiply–add**

```text
 one layer, one batch:   activations (B, d_in)  @  weights (d_in, d_out)  =  (B, d_out)
 cost:                   2 × B × d_in × d_out  floating-point operations (FLOPs)
 a training step:        forward (1×) + backward (≈2×)  ≈  3 × forward
 a training run:         steps × FLOPs per step  ──►  seconds = FLOPs ÷ (FLOPs per second)
```

> **One sentence:** nearly all the arithmetic in training a neural network is matrix multiplication, so the speed of matrix multiplication on your hardware decides what you can train.
> **Misconception replaced:** "GPUs are just faster CPUs." A CPU has a few powerful cores built for long chains of dependent steps; a GPU has thousands of simpler cores built to do the same multiply–add on huge arrays at once. Matrix multiplication is exactly that kind of work.
> **Do now:** predict how many times faster NumPy's matrix multiply is than a Python triple loop on a 128×128 matrix. Then run `--section matmul`.

### Why the matrix multiply is the atom

The MNIST MLP's forward pass is two matrix multiplications (784→256, 256→10) plus a cheap ReLU and softmax; the backward pass is about two more per layer. A Transformer's attention and feed-forward layers are matrix multiplications too (Chapters 6, 7). So "how fast can this machine train?" is mostly "how fast can it multiply matrices?".

The unit is the **FLOP**, one floating-point operation (an add or a multiply). Multiplying two $n \times n$ matrices costs $2n^3$ FLOPs ($n^2$ outputs, each $n$ multiplies and $n$ adds). Speed is in **FLOP/s**: GFLOP/s $= 10^9$, TFLOP/s $= 10^{12}$. ("FLOPs" is a count, "FLOP/s" a rate.)

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/00_foundations.py --section matmul
```

**[run here]** (timings vary by a few tens of percent between runs; the order of magnitude does not):

```text
== 0.8  Matrix multiply on this CPU (NumPy float32, OMP_NUM_THREADS=4) ==
pure-Python triple loop  n= 128:      50.3 ms     0.083 GFLOP/s
     n   FLOPs (2n^3)      time      GFLOP/s
   256      3.355e+07       0.1 ms      373.0
   512      2.684e+08       0.4 ms      730.3
  1024      2.147e+09       2.9 ms      743.2
  2048      1.718e+10      16.1 ms     1065.3
  4096      1.374e+11     123.1 ms     1116.8
MNIST MLP: 203,530 parameters, forward pass 406,528 FLOPs per image
one training epoch ~ 3 x forward x 60,000 images = 7.32e+10 FLOPs
GPT-3's training compute (3.14e23, from its paper) / one MNIST epoch = 4.3e+12
```

Three lessons:

1. **Software first.** The same CPU runs the Python loop at 0.083 GFLOP/s and NumPy's optimized library (OpenBLAS: vector instructions, 4 threads) at about 1,100 GFLOP/s, over 10,000 times faster. Never write numerical inner loops in plain Python.
2. **Big matrices run nearer peak.** At $n = 256$ overheads are a large fraction of 0.1 ms; from 2,048 up the rate levels off near 1.1 TFLOP/s. Small models waste fast hardware (Chapters 22, 32).
3. **The scale gap.** One MNIST epoch is about $7.3 \times 10^{10}$ FLOPs, under a tenth of a second of pure arithmetic here (the real run took 0.3 s: overheads dominate). GPT-3's training used $3.14 \times 10^{23}$, $4.3 \times 10^{12}$ times as much: about 9,000 years at 1.1 TFLOP/s. That is why Part III exists.

"Training ≈ 3 × forward ≈ 6 FLOPs per parameter per example" is an estimate; Chapter 22.5 derives it ($\approx 6ND$ for $N$ parameters and $D$ tokens) and adds what it leaves out.

### Why GPUs

A CPU core runs one stream of instructions as fast as possible, with big caches and branch prediction. A **GPU** spends its silicon on thousands of simple arithmetic units executing the same instruction on different data, plus **tensor cores** that multiply small matrix tiles in one operation, usually in reduced precision such as bfloat16 (Chapter 40). An NVIDIA H100 has 16,896 FP32 cores in 132 streaming multiprocessors ([Hopper whitepaper](https://www.ece.lsu.edu/koppel/gp/refs/gtc22-whitepaper-hopper.pdf)); a matrix multiply's $n^2$ independent outputs keep them all busy (Chapter 31).

### What famous models cost to train

| Model | Year | Training compute | Estimated cost (inflation-adjusted, cloud rental prices) |
|---|---|---|---|
| Our MNIST MLP, 1 epoch | 2026 | $7.3 \times 10^{10}$ FLOPs (estimate, **[run here]**) | a fraction of a cent of electricity (my estimate) |
| Transformer (big), the paper | 2017 | $2.3 \times 10^{19}$ FLOPs (paper, Table 2); 3.5 days on 8 P100 GPUs (§6.1) | "the original Transformer": about \$670 |
| GPT-3 175B | 2020 | $3.14 \times 10^{23}$ FLOPs ([Table D.1](https://arxiv.org/abs/2005.14165)) | not given in our source |
| GPT-4 | 2023 | not published | about \$79 million |
| Llama 3 405B | 2024 | $3.8 \times 10^{25}$ FLOPs, up to 16K H100 GPUs ([Dubey et al.](https://arxiv.org/abs/2407.21783)) | Llama 3.1-405B: about \$170 million |

The dollar figures are estimates by Epoch AI published in the Stanford AI Index 2025, "based on cloud compute rental prices" and inflation-adjusted ([AI Index 2025, ch. 1.3](https://hai.stanford.edu/assets/files/hai_ai_index_report_2025.pdf)); companies rarely publish their real costs. From the paper's big model to Llama 3 405B, training compute grew about $1.7 \times 10^{6}$ times in seven years.

### Your machine

This tutorial's reader owns an **NVIDIA DGX Spark**: a desktop GB10 chip with a 20-core Arm CPU and a Blackwell GPU sharing 128 GB of memory. Chapter 28 measured about 98 TFLOP/s on large bfloat16 matrix multiplies (theoretical 125), roughly 90 times this chapter's CPU figure; enough for the lab GPTs of Chapters 19 and 37 (up to about 100 million parameters). Bigger runs rent cloud GPUs (Chapter 34).

---

## 0.9 What AI systems can and cannot do (2026)

> **🧭 Mental model: a spiky map, not a single dial**

```text
 strongest ◄──────────────────────────────────────────────────────► weakest
 speech, images · text, translation · code · maths, planning · agents · physical world
 (illustrative ordering, my view)

 strong where: lots of data, a cheap way to check the answer, test ≈ training
 weak where:   little data, no checker, new situations, many steps that must all succeed
```

> **One sentence:** today's AI systems are very strong on some tasks and unreliable on neighbouring ones, and the pattern follows the data, the availability of a checker, and the distance from the training distribution, not a single amount of "intelligence".
> **Misconception replaced:** "AI is either already smarter than us or just autocomplete." Both are slogans. The useful question is always: on which task, measured how, compared with what?
> **Do now:** pick one AI system you use and write down one task where you trust it and one where you check every answer. Why the difference?

### An honest capability map

| Area | Works well (2026; my view unless a source is cited) | Caveats |
|---|---|---|
| **Perception** (images, speech) | classification, detection, transcription at or near human level on standard benchmarks | brittle under shift: your MLP fell from 97.69% to 34.95% when digits moved 4 pixels; real systems are far more robust but have their own blind spots |
| **Language** | fluent writing, translation, summarization, question answering over provided text | states false things fluently (hallucination, below); quality drops in low-resource languages |
| **Code** | writing and fixing code against tests; the SWE-bench score of the best systems rose by 67.3 percentage points in one year ([AI Index 2025](https://hai.stanford.edu/ai-index/2025-ai-index-report)) | strongest when tests can check the answer; security and design judgement still need people |
| **Reasoning** (maths, science, planning) | large gains from "reasoning models" trained with reinforcement learning to think step by step (Chapters 35, 43); GPQA scores rose by 48.9 points in a year (same source) | the same report: models "still struggle with complex reasoning benchmarks like PlanBench"; performance is uneven across problems that look similar to people |
| **Agents** (multi-step tool use) | browsing, running code, editing files over many steps | (my view) reliability compounds: a step that succeeds 95% of the time succeeds 20 times in a row only 36% of the time ($0.95^{20}$), so long tasks fail in ways short benchmarks hide |
| **Physical world** | progress in robotics, slower than in software | far less data, no cheap simulator for most tasks, mistakes are costly |

### Failure modes you should expect

- **Hallucination.** A language model is trained to produce *likely* text, not *true* text; where the data do not pin down an answer it produces something plausible, as fluently as when it is right. Your bigram model does this with every word; large models far less often, but not never. Chapter 16.10 measures whether confidence matches accuracy.
- **Brittleness.** Changes that do not matter to a person can matter to a model: shifted digits (§0.5); for LLMs, a rephrased question or an irrelevant added sentence.
- **Bias.** Models reproduce their data's associations and gaps (§0.7).
- **Cost.** Every word an LLM writes is a forward pass through all its layers. Prices fall fast: the cost of GPT-3.5-level performance "dropped over 280-fold between November 2022 and October 2024" ([AI Index 2025](https://hai.stanford.edu/ai-index/2025-ai-index-report)); Chapters 22 and 41 show where cost goes.

### What "understanding" can mean operationally

Arguing whether a model "really understands" goes nowhere until you name the test. A researcher's version: a system understands a task to the degree that it (1) does well on new examples from the same distribution, (2) stays correct under changes that should not matter, (3) handles new combinations of familiar parts, and (4) knows when it is likely wrong. Your MNIST MLP passes (1) at 97.69% and fails (2); (3) and (4) are untested. (my view) This beats any yes/no answer because it tells you the next experiment, at any scale.

### How to tell a result from a press release

For any claim "our model achieves X", ask six questions; the answers are usually in the paper, rarely in the announcement.

1. **Measured on what?** Which benchmark, which split, how many examples? Could the test questions be in the training data?
2. **Compared with what?** What baseline, under the same compute and tuning budget?
3. **How much does it vary?** How many runs or seeds? (Your 🔬 experiment measures how far seeds alone move this chapter's MNIST number.)
4. **Who measured?** The authors, or an independent group?
5. **What is left out?** Cost, failure cases, tasks where it got worse.
6. **Can it be reproduced?** Are the code, data and weights available?

Chapter 1.8 shows how papers, conferences and labs fit together; Chapter 42 is evaluation; Chapter 47 is how research works.

---

## 0.10 The vocabulary

Fifty terms you will meet in Chapters 1–10, with where each is taught properly. One line per term is enough to keep reading.

| Term | One line | Taught in |
|---|---|---|
| artificial intelligence (AI) | the goal of machines doing things that seem to need intelligence; any method | 0.1 |
| machine learning (ML) | behaviour set by parameters fitted to examples | 0.1, 0.2 |
| deep learning | ML with many-layer neural networks that learn their own features | 0.1, 0.5 |
| model | a function with parameters: input → output | 0.2 |
| parameter (weight) | a number the training loop adjusts | 0.2, Ch 3 |
| bias (in a neuron) | the constant added to a weighted sum (not the same as statistical bias, 0.6) | 0.4, Ch 3.1 |
| hyperparameter | a setting chosen by you, not learned: learning rate, layer count, batch size | Ch 10, 18.11 |
| dataset, example (sample) | a collection of inputs, each one an example | 0.7 |
| label (target) | the correct output attached to an example | 0.3 |
| feature | a measurable property of the input; designed by hand, or learned | 0.5 |
| loss | one number measuring how wrong the model is; training lowers it | 0.2, Ch 3.6 |
| mean squared error (MSE) | average of squared differences; the regression loss | 0.2 |
| cross-entropy | $-\log$ of the probability given to the right answer; the classification loss | 0.3, Ch 2.12, 16.4 |
| gradient | the list of slopes of the loss, one per parameter | 0.2, Ch 2.10 |
| gradient descent | repeatedly move parameters against the gradient | 0.2, Ch 2.11 |
| learning rate | the step-size multiplier in each update | 0.2, Ch 10.5, 18.4 |
| optimizer | the update rule: SGD, Adam, AdamW | 0.2, Ch 10.4, 18.3 |
| SGD | gradient descent on random mini-batches | 0.5, Ch 18.3 |
| Adam / AdamW | an optimizer with a per-parameter adaptive step; the paper uses Adam | Ch 10.4, 18.3 |
| autograd | automatic computation of gradients by the framework | 0.2, Ch 4.6 |
| forward pass | running the model on inputs to get outputs and the loss | 0.4 |
| backward pass (backpropagation) | computing every parameter's gradient, output to input | 0.4, Ch 3.8, 15 |
| neuron | weighted sum + bias + activation function | 0.4, Ch 3.1 |
| activation function (ReLU) | the nonlinearity, e.g. $\max(0, z)$ | 0.4, Ch 3.1 |
| activations | the intermediate values a network computes | 0.4 |
| layer | many neurons reading the same input; one matrix multiply | 0.4, Ch 3.3 |
| MLP (feed-forward network) | layers stacked with nonlinearities between them | 0.4, Ch 3.4 |
| width, depth | neurons per layer; number of layers | 0.4 |
| logits | the raw scores before softmax | 0.4, Ch 3.5 |
| softmax | turns scores into probabilities that sum to 1 | 0.4, Ch 2.9 |
| batch, step, epoch | examples per update; one update; one pass over the training set | 0.4, Ch 10.7 |
| classification, regression | predict a category; predict a number | 0.3 |
| supervised learning | learn from human-provided labels | 0.3 |
| self-supervised learning | make labels from the data itself, e.g. the next token | 0.3, Ch 12.2 |
| reinforcement learning | learn actions from rewards | 0.3, Ch 24, 43 |
| language model | a model of the probability of the next token given the previous ones | 0.3, Ch 5.4, 16 |
| autoregressive generation | generate one token, append it, repeat | 0.3, Ch 5.4 |
| token, tokenization | a chunk of text; splitting text into chunks | 0.7, Ch 5.2, 14 |
| embedding | a learned vector that represents a token | Ch 3.10, 5.3 |
| train / validation / test set | fit on / tune on / report on | 0.6 |
| generalization | doing well on data not seen in training | 0.6 |
| overfitting, underfitting | fitting the noise; too simple to fit the signal | 0.6 |
| capacity | how many different functions a model can represent | 0.6 |
| regularization (dropout, weight decay) | techniques that discourage fitting noise | 0.6, Ch 10.6, 18.7 |
| leakage, contamination | test information getting into training | 0.6, 0.7, Ch 42 |
| distribution shift | test or deployment data differ from training data | 0.5, 0.7 |
| baseline | the simple reference result a new result must beat | 0.5, Ch 47 |
| FLOP, FLOP/s | one floating-point operation; operations per second | 0.8, Ch 22.5 |
| GPU, tensor core | massively parallel processor; its matrix-multiply unit | 0.8, Ch 28, 31 |
| attention, Transformer | each token looks at the others with learned weights; the architecture built on it | Ch 1, 6, 7 |

---

## 0.11 Misconceptions

Twelve common beliefs, each with the correction and the experiment in this chapter that shows it.

| # | Misconception | Correction | Shown by |
|---|---|---|---|
| 1 | "The model understands the task." | It fits a function to data; whether that function behaves like understanding is a set of tests (0.9). | MNIST: 97.69% on normal digits, 8.32% on colour-inverted ones (0.5) |
| 2 | "More knobs (or layers) always help." | Past a point, extra capacity fits noise unless data and regularization keep up. | degree 9: train error 0, test error 36.9 vs 0.097 at degree 3 (0.6) |
| 3 | "AI means chatbots." | Chatbots are one product in the innermost ring of a 70-year-old field. | your 15-line bigram model is a language model; an MNIST classifier is AI too (0.1, 0.3) |
| 4 | "ML is just statistics renamed." | The overlap is large (the line fit *is* least squares), but ML centres on held-out prediction at scales where only an iterative optimizer works. | gradient descent reaches the least-squares answer (0.2); no formula exists for the MLP (0.4) |
| 5 | "GPUs are just fast CPUs." | They trade single-stream speed for thousands of parallel arithmetic units, ideal for matrix multiplication. | matmul throughput grows with size; Python loop vs BLAS >10,000× on the same CPU (0.8) |
| 6 | "Accuracy is the metric." | One number hides baselines, class imbalance, per-class errors and robustness. | 11.35% from always guessing "1"; eights 85.4% vs zeros 98.3% (0.5) |
| 7 | "High training accuracy means a good model." | Training accuracy measures fit, not generalization. | the 🔬 experiment below: 1,000 images, train vs test accuracy (predict, then run) |
| 8 | "More data always helps." | Only if there is enough compute (and capacity) to use it. | the 🔬 experiment below: 10,000 vs 60,000 images at two step budgets (predict, then run) |
| 9 | "A neural network simulates a brain." | It is multiply, add and $\max(0, z)$, stacked. | `--section stack` (0.4) |
| 10 | "Learning needs human labels." | Self-supervision makes labels from the data. | 33,483 free training pairs from one paper (0.3) |
| 11 | "Gradient descent finds the best answer." | It walks downhill; it may stop early, overshoot, or (for networks) settle in one of many good-enough places. | the line is still short of least squares at step 30; reaches it by step 300 (0.2) |
| 12 | "A result is a number." | A result is a number with its variation, its baseline and its conditions. | the 🔬 experiment below: three seeds per cell, spread reported next to every mean |

---

### 🔬 Do: an experiment, end to end

**Question.** Does more training data make the MNIST network better, and by how much?

**Hypothesis.** More data improves test accuracy, but only if the model gets enough training steps to use it; with a small step budget, extra data is wasted.

**Research move: a controlled comparison at matched compute, with seed spread.** Two things change on purpose (data size and step budget), everything else is held fixed, and every cell is run three times so you can see how big "noise" is before calling anything an effect. The metric is test accuracy on the full 10,000-image test set; the error bar is the spread (max − min) across the three seeds.

**Prediction (write it before running).** For each of the six cells below, write the test accuracy you expect. At minimum: (a) at 938 steps, will 60,000 images beat 10,000 by more than 1 point? (b) at 9,380 steps? (c) will 1,000 images reach 100% *training* accuracy?

**Design.**

| | Choice | Why |
|---|---|---|
| variable | training-set size: 1,000 / 10,000 / 60,000 (random subsets) | spans the regime from "memorizable" to the full set |
| second variable | step budget: 938 (one pass over 60,000) and 9,380 (ten passes) | separates "not enough data" from "not enough compute" |
| held fixed | model 784-256-10, SGD, learning rate 0.1, batch 64, the full 10,000-image test set | one thing changes at a time |
| repeats | 3 seeds per cell (each seed changes both the subset and the initial weights) | measures noise before claiming an effect |
| baseline | the 938-step, 60,000-image cell is §0.5's model | ties the experiment to a known number |
| matched axis | equal **steps**, not equal epochs: small sets are cycled | otherwise 1,000 images would get 16 steps and lose for a boring reason |

**Run** (about 30 seconds on our CPU):

```bash
mkdir -p work/chapters/ch00
OMP_NUM_THREADS=4 .venv/bin/python code/00_foundations.py --section datasize | tee work/chapters/ch00/raw.txt
```

This saves the unedited console output as your `raw.txt`. Copy the summary table it prints into `work/chapters/ch00/results.md`.

**Reference results [run here]** (the author's per-run lines are in `runs/research/reference/ch00/raw.txt`):

| SGD steps | training images | test acc (mean of 3 seeds) | spread (max−min) | train acc (mean) |
|---|---|---|---|---|
| 938 | 1,000 | 0.8941 | 0.0079 | 0.9990 |
| 938 | 10,000 | 0.9283 | 0.0017 | 0.9394 |
| 938 | 60,000 | 0.9213 | 0.0178 | 0.9190 |
| 9,380 | 1,000 | 0.8938 | 0.0087 | 1.0000 |
| 9,380 | 10,000 | 0.9580 | 0.0020 | 0.9999 |
| 9,380 | 60,000 | 0.9774 | 0.0019 | 0.9877 |

![Test and training error versus training-set size at 938 and 9,380 SGD steps: at 938 steps test error is flat from 10,000 to 60,000 images; at 9,380 steps it keeps falling to about 2.3%. Training error on 1,000 images is near zero at both budgets.](figures/00_datasize.png)

Your accuracies should match these to four decimals on a CPU (the runs are seeded); your timings will not.

**Analysis questions.**

1. At 938 steps, is 60,000 images (0.9213) really *worse* than 10,000 (0.9283)? *(No: the 0.007 difference is smaller than the 60,000 row's seed spread, 0.0178. "No detectable difference" is the honest claim.)*
2. Why does 1,000 images give ≈0.894 at both budgets? *(It fits the 1,000 images perfectly by 938 steps; more steps add no information. Data-limited.)*
3. Why does 60,000 gain 5.6 points from 10× more steps? *(At 938 steps its training accuracy, 0.919, is as low as its test accuracy: it has not finished learning. Compute-limited.)*
4. What does this say about §0.5's scaling story? *(Data and compute must grow together; the bottleneck decides what helps. Chapter 12.11 and Chinchilla make this quantitative.)*

**What would change your mind.** If the 10,000 and 60,000 cells overlapped at 9,380 steps, "more data helps given enough compute" would be unsupported here; if 60,000 clearly won at 938 steps with 10 seeds, the "wasted data" reading would be wrong. Both are cheap: add seeds or budgets in `section_datasize`.

**What this experiment does not show.** It tests one model (784-256-10), one learning rate, one dataset and three seeds per cell. A spread over three seeds is a rough range, not a confidence interval, and each seed changes two things at once (which images are drawn and the starting weights). Nothing here says where the crossover sits for a bigger model or for text.

### 🛠 Build: the artefact

Your first portfolio item lives in `work/chapters/ch00/`: `datasize.csv` (18 runs) and `datasize.png` from the command above, `results.md` (summary table), `raw.txt` (unedited console output), your `log.md` (📓) and `abstract.md` (🗣), and a `README.md` with one line per file (that README is already there; the author's reference run is kept separately in `runs/research/reference/ch00/` so it cannot satisfy the check below for you).

**Done when** this prints `ok`: your own run's CSV has all 18 rows and your `log.md` contains your scored prediction (the last `grep` rejects the unedited template line):

```bash
.venv/bin/python -c "import csv; r=list(csv.DictReader(open('work/chapters/ch00/datasize.csv'))); assert len(r)==18" \
  && grep -E "^Prediction score: *(hit|near|miss)" work/chapters/ch00/log.md | grep -vq " / " && echo ok
```

### 🗣 Speak: explain it out loud

**1. The 2-minute "what is machine learning" script.** Fill it in, record it (a phone memo is fine), listen once.

- *Claim (20 s):* "Machine learning is ____." (Use: parameters, examples, a loss, a loop.)
- *Why it works (40 s):* walk through guess → measure → nudge → repeat, using the line fit: the loss went from 4.42 to ____ in 30 steps.
- *Evidence (40 s):* the MNIST MLP: one pass over 60,000 images, ____ % on 10,000 unseen digits, against ____ % for always guessing and ____ % for a linear model.
- *Caveat (20 s):* what the number does not mean (shifted digits: ____ %). Close with one sentence on what you would test next.

**2. Whiteboard (from memory, 5 minutes).** Draw the four ingredients and the training loop; then draw the training-error and test-error curves against capacity and mark underfitting, the sweet spot and overfitting, with the polynomial numbers from §0.6.

**3. Abstract (150 words, paper voice).** Write your own about the 🔬 result first. Then compare with this reference version:

> We measure how training-set size affects test accuracy for a one-hidden-layer MLP (784-256-10, 203,530 parameters) trained with SGD on MNIST, at two fixed step budgets. With 938 steps (one pass over 60,000 images), increasing the training set from 10,000 to 60,000 images produced no detectable change (mean test accuracy 0.9283 vs 0.9213, three seeds; the 60,000-image spread across seeds was 0.0178). With 9,380 steps, the same increase raised mean test accuracy from 0.9580 to 0.9774, with seed spreads of 0.0020 or less. A 1,000-image training set reached 100% training accuracy but 0.894 test accuracy at both budgets. At this scale, additional data improved generalization only when the step budget allowed the model to fit it. We tested one architecture, one learning rate and three seeds per cell; whether the crossover point holds for other models is untested.

**4. The senior researcher's follow-up question.** After your 2 minutes, an experienced researcher would ask: *"At 938 steps your 60,000-image cell varies by more across seeds than it differs from the 10,000-image cell. How many seeds would you need before you believed a 0.007 difference, and when would you decide that number?"* Answer it aloud before reading on. *(A good answer: a gap smaller than the seed spread is not evidence either way; more seeds make the average steadier, but slowly (four times the seeds roughly halves the uncertainty of the mean, Chapter 42.1); and you fix the number of seeds and the size of difference you care about **before** running, so the result cannot talk you into a threshold.)*

**5. More research-discussion questions** (answer aloud, then read the model answer).

- *"Your seeds change both the subset and the initialization. Why does that matter?"* *(The spread mixes two sources of noise, so you cannot say which one dominates. To separate them, fix the subset and vary the initialization, then the reverse.)*
- *"Why compare at equal steps rather than equal epochs?"* *(At equal epochs the small set gets far fewer updates and loses for lack of compute, and you would wrongly blame the data. Equal steps holds compute fixed: the matched axis for a data question.)*
- *"Would you expect the same result from a convolutional network?"* *(Probably the same shape, at better accuracies: a convolutional network uses data more efficiently on images, so the curve would shift down, and it might be less compute-limited at 938 steps. That is a prediction; Chapter 26.4's MNIST CNN is the place to test it.)*

### 📓 Act: the researcher's log

Create `work/chapters/ch00/log.md` with this entry (the fields of `code/research/research_log_template.md`):

```text
# Research log entry: Chapter 0, foundations
Date (include timezone):
Question:    How well does a 1-epoch MLP read unseen MNIST digits? Does more data help, and when?
Prediction:  (🧠, before §0.5) __ % test accuracy, __ s.  (🔬) a) __  b) __  c) __
Setup:       code/00_foundations.py --section mnist / datasize; CPU, OMP_NUM_THREADS=4; seeds 0,1,2
Result:      92.77 % after 1 epoch (my run: __); datasize table in results.md, raw.txt
Interpretation (observation vs explanation):
Surprise:    the number I got most wrong, and why I think I got it wrong
Prediction score: hit (within 2 points) / near (right direction, wrong size) / miss
Decision:    continue / revise / stop, and why
Next:        one discriminating experiment (e.g. 10 seeds; fixed subset; a CNN), its cost
Critique received:
My response (agree / disagree, with evidence / next step):
```

**Score the prediction** honestly: "hit" within 2 points, "near" for the right direction but wrong size, "miss" otherwise (the template's met / failed, with the criterion stated). Over months, the pattern of your misses is the log's most useful content (MENTOR.md's monthly review).

**Open questions this chapter leaves** (each answered later):

- Why does depth help so much in practice, if one hidden layer is already a universal approximator? (Chapter 3; the residual-network explainer `paper/explainers/he_resnet_1512.03385.md`)
- Why do huge networks often generalize *better* than the U-curve predicts? (`paper/explainers/nakkiran_deep_double_descent_1912.02292.md`; Chapter 18)
- How exactly should data and compute grow together? (Chapter 12.11; `paper/explainers/kaplan_scaling_laws_2001.08361.md`, `paper/explainers/hoffmann_chinchilla_2203.15556.md`)
- What replaces "one character of context" so a model can write sentences? (Chapters 5 and 6; `paper/explainers/attention_is_all_you_need_1706.03762.md`)

**Submit for critique.** Paste `code/research/critique_prompt.md`, filled with your log entry, abstract and results table, into Claude Code or Codex, and ask for a critique against `code/research/rubric.md`. The prompt's own instructions show how to fill it with `code/research/render_template.py`:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch00/log.md ABSTRACT=work/chapters/ch00/abstract.md \
  RESULTS=work/chapters/ch00/results.md RAW=work/chapters/ch00/raw.txt > work/chapters/ch00/critique_prompt.txt
```

The script prints only the text between the template's two `=====` lines, so `critique_prompt.txt` is exactly what you paste; any slot you left unfilled stays visible as `{{SLOT}}` and is named on the terminal.

Read the critique, wait at least an hour, then write your response (accept / disagree with evidence / test) in the log. Expect to hear that three seeds is few and that each seed mixes two noise sources; deciding which to fix first is the skill.

---

## ✅ Check yourself

1. A thermostat turns the heating on below 19 °C, by a rule a person wrote. Is it ML? Is it AI? *(It is not ML: no parameter was fitted to examples. Whether to call it AI is exactly the definitional argument of §0.1; most people would not. A thermostat that learns your schedule from data would be ML.)*
2. Name the four ingredients of a learning system and give each one for the bigram model. *(Data: the paper's text. Model: a 29×29 table of next-character probabilities. Loss: how surprised the model is by the real next character (cross-entropy, reported as bits per character). Optimizer: none needed; counting (plus the +1) gives the table directly, a rare case with a closed-form answer.)*
3. In the line fit, the slope for $b$ at the start was −4.017. Which way did $b$ move, and by how much in the first step? *(Up, by $0.5 \times 4.017 \approx 2.008$: from 0 to 2.008, as the log shows.)*
4. Why can't a network with no activation functions solve two moons, however many layers it has? *(Each layer is a matrix multiply, and a product of matrices is one matrix, so the whole network is linear and can only draw a straight boundary: the linear model's 87.3%.)*
5. What makes the next-character task "self-supervised" rather than "supervised"? *(The label, the next character, comes from the data itself; no person annotated anything.)*
6. Your model scores 99% on a dataset where 99% of the examples belong to one class. What do you report? *(That it matches the trivial baseline of always guessing the majority class; report per-class accuracy, or a metric that is not dominated by the common class, Chapter 42.)*
7. You tried 20 learning rates and reported the best test-set accuracy. What went wrong? *(You tuned on the test set, so it is now a validation set and the number is optimistic. Tune on a validation split; touch the test set once.)*
8. Roughly how many FLOPs does one forward pass of the MNIST MLP cost per image, and where does the number come from? *(406,528: two FLOPs (multiply and add) for each of the $784 \times 256 + 256 \times 10$ weights.)*

## What you can now say

You can now say, with numbers you produced yourself, what machine learning is: parameters adjusted by a loop to lower a loss on examples. You can draw the AI ⊃ ML ⊃ deep learning circles and explain how each era got its knowledge. You have built a line fit by wiggling, a language model from counts, a neural network with a hand-written backward pass, and a digit reader that is 97.69% right on digits like its training data and 8.32% right on inverted ones. You know why a model that fits its training set perfectly can still be useless, why data and compute have to grow together, and why the matrix multiply is the unit of cost. And you have run the research loop once: predict, measure, write it down, ask for criticism. Chapter 1 now gives you the map of the Transformer and of the field these foundations lead to.

## Sources

All URLs were opened on 2026-12-08. The table of claims, pages and supporting phrases is in `runs/review_20261208/cite-f/sources_checked_00_foundations_ai.md` (local/historical artifact omitted). This chapter already links its sources where the claims are made; the list below says which of those links were opened today, what each one supports, and which could not be read. The chapter's own outputs were not re-checked.

**Primary sources**

1. A. L. Samuel, “Some Studies in Machine Learning Using the Game of Checkers”, *IBM Journal of Research and Development* 3(3), 210–229, 1959, <https://doi.org/10.1147/rd.33.0210>; F. Rosenblatt, “The perceptron: a probabilistic model for information storage and organization in the brain”, *Psychological Review* 65(6), 386–408, 1958, <https://doi.org/10.1037/h0042519>; A. M. Turing, “Computing Machinery and Intelligence”, *Mind* LIX(236), 433–460, 1950, <https://doi.org/10.1093/mind/LIX.236.433>; D. E. Rumelhart, G. E. Hinton and R. J. Williams, “Learning representations by back-propagating errors”, *Nature* 323, 533–536, 1986, <https://www.nature.com/articles/323533a0>; G. E. Hinton, S. Osindero and Y.-W. Teh, “A Fast Learning Algorithm for Deep Belief Nets”, *Neural Computation* 18(7), 1527–1554, 2006, <https://doi.org/10.1162/neco.2006.18.7.1527> (🧠 Think, §0.1 timeline). Title, authors, journal, volume, issue, pages and year were confirmed in the Crossref record of each DOI; the articles themselves are behind publisher walls and were not read. Accessed 2026-12-08.
2. J. McCarthy, M. L. Minsky, N. Rochester and C. E. Shannon, “A Proposal for the Dartmouth Summer Research Project on Artificial Intelligence”, 31 August 1955, <http://www-formal.stanford.edu/jmc/history/dartmouth/dartmouth.html>: the date, the four authors, the summer of 1956 at Dartmouth College, and the conjecture quoted in §0.1. Accessed 2026-12-08.
3. Sir James Lighthill, “Artificial Intelligence: A General Survey”, July 1972 (published by the Science Research Council, 1973), <https://www.aiai.ed.ac.uk/events/lighthill1973/lighthill.pdf>: “In no part of the field have the discoveries made so far produced the major impact that was then promised” (§0.1). Accessed 2026-12-08.
4. B. G. Buchanan and E. H. Shortliffe (eds.), *Rule-Based Expert Systems: The MYCIN Experiments of the Stanford Heuristic Programming Project*, Addison-Wesley, 1984, preface, <https://impact.dbmi.columbia.edu/~ehs7001/Buchanan-Shortliffe-1984/Preface.pdf>: the MYCIN project “was begun in the spring of 1972” (§0.1). Accessed 2026-12-08.
5. Y. LeCun, C. Cortes and C. J. C. Burges, “The MNIST database of handwritten digits”, archived copy, <https://web.archive.org/web/2024/http://yann.lecun.com/exdb/mnist/>: “a training set of 60,000 examples, and a test set of 10,000 examples”, the 28×28 image, and the error table (12.0, 4.7, 0.95 and 0.23%) (🧠 Think, §0.5, §0.7). With Y. LeCun, L. Bottou, Y. Bengio and P. Haffner, “Gradient-based learning applied to document recognition”, *Proceedings of the IEEE* 86(11), 2278–2324, 1998, <https://doi.org/10.1109/5.726791> (Crossref record only). Accessed 2026-12-08.
6. G. Cybenko, “Approximation by superpositions of a sigmoidal function”, *Mathematics of Control, Signals, and Systems* 2(4), 303–314, 1989, <https://doi.org/10.1007/BF02551274>; K. Hornik, “Approximation capabilities of multilayer feedforward networks”, *Neural Networks* 4(2), 251–257, 1991, <https://doi.org/10.1016/0893-6080(91)90009-T> (§0.1, §0.4). Crossref records only; see the first unverified item. Accessed 2026-12-08.
7. J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li and L. Fei-Fei, “ImageNet: A Large-Scale Hierarchical Image Database”, CVPR 2009, <https://www.image-net.org/static_files/papers/imagenet_cvpr09.pdf>: “5247 synsets and 3.2 million images in total”, built by “leveraging Amazon Mechanical Turk”; and the ImageNet home page, <https://www.image-net.org/index.php>: “14,197,122 images, 21841 synsets indexed” (§0.1, §0.5). image-net.org refused connections today, so both were read from Internet Archive copies of the same URLs. Accessed 2026-12-08.
8. A. Krizhevsky, I. Sutskever and G. E. Hinton, “ImageNet Classification with Deep Convolutional Neural Networks”, NeurIPS 2012, <https://papers.nips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf>: “60 million parameters”, “between five and six days to train on two GTX 580 3GB GPUs”, “a winning top-5 test error rate of 15.3%, compared to 26.2%”, the single-network 18.2% (§6), “roughly 1.2 million training images”, the Figure 3 caption and “a highly-optimized GPU implementation” (§0.5, §0.7). Accessed 2026-12-08.
9. OpenAI, “ChatGPT: Optimizing Language Models for Dialogue”, 30 November 2022, archived copy, <https://web.archive.org/web/2022id_/https://openai.com/blog/chatgpt/> (§0.1). Accessed 2026-12-08.
10. OECD.AI, “Updates to the OECD's definition of an AI system explained”, November 2023, <https://oecd.ai/en/wonk/ai-system-definition-update> (the page prints the revised definition with its additions and deletions marked); Regulation (EU) 2024/1689 (the AI Act), Article 3(1), <https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=OJ:L_202401689>: “‘AI system’ means a machine-based system that is designed to operate with varying levels of autonomy and that may exhibit adaptiveness after deployment, and that, for explicit or implicit objectives, infers, from the input it receives, how to generate outputs such as predictions, content, recommendations, or decisions” (§0.1). EUR-Lex returned an empty page to my client, so the Regulation was read from an Internet Archive copy of the same URL. Accessed 2026-12-08.
11. A. Vaswani and co-authors, “Attention Is All You Need”, arXiv:1706.03762, 2017, <https://arxiv.org/abs/1706.03762>: §5.1 (“about 4.5 million sentence pairs”; “36M sentences”), Table 2 (Transformer (big), 2.3 · 10¹⁹ FLOPs) and §6.1 (“Training took 3.5 days on 8 P100 GPUs”) (§0.7, §0.8). Accessed 2026-12-08.
12. T. B. Brown and co-authors, “Language Models are Few-Shot Learners”, arXiv:2005.14165, 2020, <https://arxiv.org/abs/2005.14165>: “All models were trained for a total of 300 billion tokens” and Table D.1 (GPT-3 175B, 3.14E+23 FLOPs) (§0.7, §0.8). Accessed 2026-12-08.
13. J. Hoffmann and co-authors, “Training Compute-Optimal Large Language Models”, arXiv:2203.15556, 2022, <https://arxiv.org/abs/2203.15556>: Chinchilla, trained “on 1.4 trillion tokens” (§0.7). Accessed 2026-12-08.
14. A. Dubey and co-authors (the Llama team), “The Llama 3 Herd of Models”, arXiv:2407.21783, 2024, <https://arxiv.org/abs/2407.21783>: “about 15T multilingual tokens”, “3.8 × 10²⁵ FLOPs”, “405B trainable parameters on 15.6T text tokens”, “up to 16K H100 GPUs” (§0.7, §0.8). Accessed 2026-12-08.
15. J. Kaplan and 9 co-authors, “Scaling Laws for Neural Language Models”, arXiv:2001.08361, 2020, <https://arxiv.org/abs/2001.08361>: “The loss scales as a power-law with model size, dataset size, and the amount of compute used for training” (§0.5); P. Nakkiran and 5 co-authors, “Deep Double Descent: Where Bigger Models and More Data Hurt”, arXiv:1912.02292, 2019, <https://arxiv.org/abs/1912.02292> (§0.6). Abstracts only. Accessed 2026-12-08.
16. *FineWeb dataset card*, Hugging Face, <https://huggingface.co/datasets/HuggingFaceFW/fineweb>: “more than 18.5T tokens (originally 15T tokens)”; released under ODC-By v1.0 and “also subject to CommonCrawl's Terms of Use” (§0.7). Accessed 2026-12-08.
17. U.S. Copyright Office, “Copyright and Artificial Intelligence”, <https://www.copyright.gov/ai/>: “On May 9, 2025, the Office released a pre-publication version of Part 3” (§0.7). Accessed 2026-12-08.
18. NVIDIA, “NVIDIA H100 Tensor Core GPU Architecture” (the Hopper whitepaper), 2022, <https://www.ece.lsu.edu/koppel/gp/refs/gtc22-whitepaper-hopper.pdf>: “132 SMs per GPU”, “16896 FP32 CUDA Cores per GPU” (§0.8). The host timed out today; read from an Internet Archive copy of the same URL. Accessed 2026-12-08.
19. Stanford HAI, *The AI Index 2025 Annual Report*, 2025, [overview page](https://hai.stanford.edu/ai-index/2025-ai-index-report) and [PDF](https://hai.stanford.edu/assets/files/hai_ai_index_report_2025.pdf): the 48.9 and 67.3 point rises on GPQA and SWE-bench, the PlanBench sentence and the 280-fold cost drop (overview page; §0.9); in chapter 1.3 of the PDF, the Transformer at “around $670”, GPT-4 at “around $79 million”, Llama 3.1-405B at $170 million, with estimates by Epoch AI “based on cloud compute rental prices” (§0.8). Accessed 2026-12-08.

**Secondary sources to expand with**

- Ian Goodfellow, Yoshua Bengio and Aaron Courville, [*Deep Learning*](https://www.deeplearningbook.org/), MIT Press, 2016, chapter 1 (history) and chapter 5 (machine-learning basics): the textbook treatment of §0.2 to §0.6.
- Holloway, [“The Second AI Winter (1987–1993)”](https://www.holloway.com/g/making-things-think/sections/the-second-ai-winter-19871993): the secondary account the chapter already names for the dates of the second winter; a historian's primary source would be better.
- The program's explainers for [scaling laws](../paper/explainers/kaplan_scaling_laws_2001.08361.md) and [deep double descent](../paper/explainers/nakkiran_deep_double_descent_1912.02292.md): guided readings of the two papers in source 15.

**Unverified claims**

- The statement of the universal approximation theorem (§0.4) is the standard one, but neither Cybenko's nor Hornik's article could be opened (Springer and Elsevier answered with a browser check or a paywall); only their bibliographic records were confirmed.
- R1 “used on a regular basis by Digital Equipment Corporation's manufacturing organization since January of 1980” (§0.1): the AI Magazine page returned a bot check, and the Internet Archive has no copy of that URL, so the quotation was not re-read.
- Minsky and Papert's *Perceptrons* (1969) (§0.1): the MIT Press pages returned “Access Denied”; the date and the book's argument were not checked against a page.
- The dates of the two “AI winters” and the 1987 hardware-market collapse (§0.1): the chapter already says these rest on secondary sources; the Holloway page was opened but is not a primary source.
- “almost every LLM since 2018 is built on the Transformer” and the range of 10⁹–10¹² parameters (§0.1), and the DGX Spark hardware description (§0.8; Chapter 28 is its source in this program): not checked against an outside page.
- The 1998 date given for MNIST: the archived page does not date the dataset; 1998 is the year of the paper in source 5.

Next: [Chapter 1: The big picture →](01_the_big_picture.md)
