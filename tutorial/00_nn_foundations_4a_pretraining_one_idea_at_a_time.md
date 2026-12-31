# Neural Networks Foundations 4A: Pre-training a language model, one idea at a time

> **Level:** 101 to 201. Assumes you can run one command in a terminal, read a Python `for` loop and a list, and have met the natural logarithm and cross-entropy once ([Math 4A](00_math_foundations_4a_chance_to_cross_entropy.md) teaches both from counting). No calculus is needed to follow the code; the one gradient in unit 4A.8 is computed by arithmetic.
> **Goal:** Explain, in your own spoken words and in Python you can type from memory, what "pre-training a language model" does: turn text into integers, cut it into shifted input and target windows, measure a prediction with cross-entropy, change weights with one training step, and read train and validation curves, perplexity and samples.
> **Code:** [pretrain_steps.py](../code/nn/pretrain_steps.py) and [tests](../code/nn/test_pretrain_steps.py). The model, tokenizer, batch sampler and text generator are Chapter 19's own files, [my_gpt.py](../code/lab_gpt/my_gpt.py) and [train_gpt.py](../code/lab_gpt/train_gpt.py), imported and not copied. · notebook: [notebooks/nb00n_4a_pretraining.ipynb](../notebooks/nb00n_4a_pretraining.ipynb)
> **Time:** Six to eight short sittings, two units each, with paper beside you (my estimate).

This lesson is the slow bridge into [Chapter 19: build a modern GPT](19_build_a_modern_gpt.md). Chapter 19 builds a complete model and its training script in a few hours and assumes you already know what the script is for. Here we take one idea per unit and rebuild each on a text small enough to print in full: the ten characters `hello hell`. When you finish, Step 8 (data) and Step 9 (the training loop) of Chapter 19 will read as a second, faster pass over things you have already done by hand. [Chapter 10](10_training_and_inference.md) states the loss and the optimizer formally, and [Chapter 14](14_tokenization_from_scratch.md) replaces the character vocabulary of this lesson with subword pieces.

**The one sentence this lesson unpacks.** *Pre-training* means: take a large amount of text, hide each next piece in turn, ask a model to give a probability to every possible next piece, and change the model's numbers a little so that the piece that really came next gets more probability. Nothing else is taught to the model. Every word in that sentence gets its own unit below.

**Where the idea comes from.** Predicting the next symbol from counts of the previous ones is in Claude Shannon's 1948 paper, which builds a series of approximations to English from letter frequencies and from letter-pair ("digram") frequencies (source 7, Section 3). Using a neural network for the prediction is the subject of Bengio and others, 2003 (source 6). Calling this stage "pre-training", and following it with a second stage, is the wording of the GPT paper of 2018: "We employ a two-stage training procedure. First, we use a language modeling objective on the unlabeled data to learn the initial parameters of a neural network model. Subsequently, we adapt these parameters to a target task using the corresponding supervised objective." (source 4, Section 1). The numbered sources are listed at the [end of the lesson](#sources).

**How each unit is built.** Every unit has the same seven parts, in the same order:

1. **Plain words.** The idea in everyday language, before any symbol.
2. **Say it aloud.** Exactly how to speak the idea, the notation and the Python.
3. **How to think.** The questions to ask yourself, in order.
4. **Worked by hand.** A small example with every step written out. Do it on paper too.
5. **Python, line by line.** A short program that uses plain loops before any library call. Each line is explained. You predict the output, then run it. The real output is pasted under a **[run here]** label.
6. **Common mistake.** A tempting error and how to catch it.
7. **Check yourself.** One question with a worked solution. Write your answer before you open the solution.

**How to run the programs.** Open a terminal in the repository folder. Each unit's program is stored inside [pretrain_steps.py](../code/nn/pretrain_steps.py). The command under each program runs exactly that program and prints its output. You can also type the program into a file yourself and run it from the repository folder; it prints the same output. For example:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/pretrain_steps.py --unit next-token
```

```text
length: 10
0 'h' -> 'e'
1 'e' -> 'l'
2 'l' -> 'l'
3 'l' -> 'o'
4 'o' -> ' '
5 ' ' -> 'h'
6 'h' -> 'e'
7 'e' -> 'l'
8 'l' -> 'l'
after 'l': ['l', 'o', 'l']
'l' follows 'l': 2 times out of 3
'o' follows 'l': 1 times out of 3
```

`OMP_NUM_THREADS=4` limits the number of processor threads the program may use. `.venv/bin/python` is the project's Python. `-B` stops Python from writing cache files. `--unit next-token` chooses the program of unit 4A.1. `--unit all` runs every unit in order; all thirteen together took 4 seconds on the laptop this lesson was written on. Nothing in this lesson downloads data or needs a GPU, and no unit writes a file. The only file you save is the experiment table in the 🔬 Do block.

**Labels.** **[run here]** marks output produced on the laptop and saved under `runs/nn_pretrain_steps_20261208/`. **[from docs]** marks a statement about how Python or PyTorch behaves, with a link to the official page that states it, opened on 2026-12-08. *(my estimate)* marks a judgment. Numbers about large models carry the number of the paper they come from.

**Words used from the start.** A **character** is one letter, digit, space or punctuation mark. A **text** is a sequence of characters; Python calls it a **string**. A **model** is a rule with adjustable numbers that turns an input into an output. The adjustable numbers are called **weights** or **parameters**; this lesson uses the two words for the same thing, as [NN 1A](00_nn_foundations_1a_prediction_and_update.md) does. A **probability** is a number from 0 to 1 that says how large a share of the time something happens ([Math 4A unit 4](00_math_foundations_4a_chance_to_cross_entropy.md#u-probability)).

> **Mental model:** Text is its own answer key. Every character is the correct answer to the question "what comes after the characters before me?" Pre-training asks that question at every position and nudges the weights toward the answers.

## Reading route

The data

- [4A.1 What "predict the next token" means](#u-next-token)
- [4A.2 Text to integers: a vocabulary, encode, decode](#u-vocabulary)
- [4A.3 Training pairs: the same text shifted by one](#u-pairs)
- [4A.4 A batch: B, T and the legal start positions](#u-batch)

The measurement

- [4A.5 The simplest model: a bigram count table](#u-bigram)
- [4A.6 Why the loss at step 0 should be near ln V](#u-step-zero)
- [4A.7 Cross-entropy averaged over B × T positions](#u-cross-entropy)

The learning

- [4A.8 The training loop, one line at a time](#u-training-loop)
- [4A.9 Train and validation splits, and how to read two curves](#u-splits)
- [4A.10 Perplexity is exp(loss)](#u-perplexity)
- [4A.11 Sampling text at checkpoints, and temperature](#u-sampling)

The wider picture

- [4A.12 What changes at scale](#u-scale)
- [4A.13 What pre-training does not give you](#u-limits)

Then: [the experiment](#do), [how to say what pre-training is](#say-it), [the log entry](#act), [Check yourself](#check), [Sources](#sources).

<a id="do"></a>
## 🔬 Do: does more training always lower the validation loss?

Read this block now and write your prediction. Run the experiment after unit 4A.9, which shows one seed of it. Do not use the units in between to revise your prediction.

**Question.** A small GPT (75,776 weights) is trained for 400 steps on the first 789 characters of a 987-character text. The last 198 characters are held back and never trained on. The loss on the 789 training characters is the **train loss**. The loss on the 198 held-back characters is the **validation loss**. Both are measured at steps 0, 25, 50, 100, 200, 300 and 400. The train loss falls the whole time. What does the validation loss do?

**Hypotheses.** (H1) The validation loss falls the whole time, a little above the train loss. (H2) The validation loss falls, reaches a lowest value, and then rises while the train loss keeps falling. (H3) The validation loss never falls below its starting value.

**Prediction: ____** (write it in your log before continuing). Write three things: which hypothesis you expect; the step, out of the seven measured, at which the validation loss is lowest; and the validation loss at step 400, as a number.

**Design.** The variable you change is the number of training steps. You keep fixed the text, the split, the model size, the learning rate (0.003), the batch (16 windows of 16 characters) and the evaluation windows. The metric is the mean cross-entropy loss in nats per character on 8 batches of 32 fixed windows. The variance source is the seed: five seeds, 0 to 4, give five runs that differ in the starting weights and in which windows are drawn. Report the mean validation loss over the five seeds, and the smallest and largest value as the spread.

**[run here]** (about 9 seconds on a laptop CPU)

```bash
mkdir -p work/day0/nn_foundations_4a_pretraining_one_idea_at_a_time
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/pretrain_steps.py --experiment --seeds 0 1 2 3 4 | tee work/day0/nn_foundations_4a_pretraining_one_idea_at_a_time/loss_curves.txt
```

`mkdir -p` creates your lesson folder under `work/` if it does not exist. `tee` prints the table and also saves it to the file named after it.

**Analysis.** Read all seven measurements for each seed. Record the lowest measured validation loss and its step. Also make a fixed comparison: subtract each seed's step-100 validation loss from that same seed's step-400 loss. These are **paired changes**: each run is compared with itself. Report their mean, smallest and largest value. Keep the endpoint spread separate; differences between seeds at step 400 do not measure uncertainty in a change within one seed. Choosing the lowest point after seeing the curve favours a positive rise, so label that comparison as descriptive.

**What would change your mind.** Judge H1 and H2 from the whole measured curve. A curve that falls through the last measurement supports H1 over the measured range. A curve that falls to an earlier minimum and then rises while train loss falls supports H2. Step 400 being at or below step 100 does not refute H2: the minimum could lie between them. Positive paired changes support a rise over that fixed interval; changes with mixed signs weaken that evidence. If the pattern is unclear, run `--seeds 5 6 7 8 9` and report both sets. H3 survives if no later measured validation loss falls below its step-0 value. These measurements cannot establish what happens between checkpoints or for every possible seed.

**What this does not show.** The text is 987 characters and the model has about 96 weights for each training character. The table shows what happens when a model can memorise its training text. It does not show that large models trained once over very large text behave this way; unit 4A.12 does the arithmetic for that case. Five seeds are evidence, not proof.

<details><summary>Author's reference results [run here]. Open only after you have scored your prediction.</summary>

Seeds 0 to 4:

```
tiny GPT on the 987-character corpus; seeds 0 1 2 3 4
step  train_mean  val_mean  val_min  val_max  gap_mean
   0       3.353     3.367    3.341    3.391    +0.014
  25       2.464     2.533    2.447    2.613    +0.069
  50       2.081     2.244    2.172    2.284    +0.163
 100       1.621     2.193    2.109    2.345    +0.572
 200       1.031     2.402    2.273    2.548    +1.371
 300       0.682     2.670    2.582    2.758    +1.988
 400       0.510     2.958    2.909    3.025    +2.448
seed  best_val  at_step  val_at_400  rise
   0     2.118      100       2.960  +0.842
   1     2.109      100       3.025  +0.916
   2     2.196      100       2.909  +0.713
   3     2.239       50       2.935  +0.696
   4     2.198      100       2.961  +0.763
paired change: val(400) - val(100)
seed 0: +0.842
seed 1: +0.916
seed 2: +0.713
seed 3: +0.590
seed 4: +0.763
mean +0.765  min +0.590  max +0.916
```

The mean validation loss is lowest at step 100 (2.193) and rises to 2.958 at step 400. The paired changes from step 100 to step 400 are all positive: their mean is 0.765 and their range is 0.590 to 0.916. This supports a rise over that interval in these runs. The endpoint spread is separately 3.025 − 2.909 = 0.116; it is not the uncertainty of a paired change. Every one of the five seeds has its lowest validation loss at step 50 or step 100, and every seed rises by at least 0.696 afterwards. The train loss falls from 3.353 to 0.510 over the same steps. A second set, seeds 5 to 9, gave a mean validation loss of 2.155 at step 100 and 2.944 at step 400, with the lowest value again at step 50 or 100 for every seed. Both measured sets support H2 over H1 for this setup. The revised tables, including paired changes, are saved in `runs/nn_pretrain_steps_20261208/outside_review_20261208/experiment_seeds0-4.txt` and `experiment_seeds5-9.txt`. They supersede the earlier tables for this analysis; the historical evidence is retained.

</details>

<a id="u-next-token"></a>
## 4A.1 What "predict the next token" means

> **Mental model:** Slide a finger along the text. Whatever is under the finger is the question; whatever is just to its right is the answer.

**Plain words.** A **token** is one piece of text that the model treats as a single unit. In this lesson a token is one character. (Real models use pieces of words; [Chapter 14](14_tokenization_from_scratch.md) builds those.) To **predict the next token** means: look at the tokens so far, and say how likely each possible token is to come next. A prediction is a list of probabilities, one per possible token, that add up to 1. It is not a single guess. The **next token** is the one that really follows in the text. A **pair** is one "current character, next character" example.

**Say it aloud.** "The text is h, e, l, l, o, space, h, e, l, l. After the first h comes e. After e comes l. After l comes l or o. To predict the next token after l, I say: l with probability two thirds, o with probability one third." We write $P(\text{next}=\text{o}\mid\text{current}=\text{l})=1/3$ and read it "the probability that the next token is o, given that the current token is l, is one third". The bar means "given that".

**How to think.**

1. What is the text, character by character, with spaces counted?
2. How many characters does it have, and so how many pairs? (Always one fewer: the last character has nothing after it.)
3. For the character I care about, where does it occur, and what follows it each time?
4. What share of those times is each follower?

**Worked by hand.** Write the text with a position number under each character, starting at 0:

| position | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| character | h | e | l | l | o | (space) | h | e | l | l |

There are 10 characters, so there are 9 pairs: positions 0→1, 1→2, and so on up to 8→9. The letter `l` is at positions 2, 3, 8 and 9. Position 9 is the last character, so it has no follower. The followers of `l` are: position 3 (`l`), position 4 (`o`) and position 9 (`l`). That is three followers: `l` twice, `o` once. So after `l`, the share for `l` is 2 out of 3 and the share for `o` is 1 out of 3. The two shares add to 1.

**Python, line by line.** Unit `next-token`:

```python
text = "hello hell"
print("length:", len(text))
for i in range(len(text) - 1):
    print(i, repr(text[i]), "->", repr(text[i + 1]))
after_l = []
for i in range(len(text) - 1):
    if text[i] == "l":
        after_l.append(text[i + 1])
print("after 'l':", after_l)
print("'l' follows 'l':", after_l.count("l"), "times out of", len(after_l))
print("'o' follows 'l':", after_l.count("o"), "times out of", len(after_l))
```

- `text = "hello hell"` stores the ten characters under the name `text`. The space between the words is a character.
- `len(text)` counts the characters ([`len`](https://docs.python.org/3/library/functions.html#len) [from docs]).
- `range(len(text) - 1)` produces the whole numbers 0, 1, …, 8. A range stops before its end value ([`range`](https://docs.python.org/3/library/stdtypes.html#range) [from docs]), and we subtract 1 because the last character has no follower.
- `text[i]` is the character at position `i`; positions start at 0. `text[i + 1]` is its right-hand neighbour. `repr(...)` prints a string with its quotation marks, so the space shows up as `' '`.
- `after_l = []` makes an empty list. The second loop walks the same positions; `if text[i] == "l":` is true only where the current character is `l`; `after_l.append(text[i + 1])` then adds the follower to the list.
- `after_l.count("l")` counts how many items of the list equal `"l"`.

**Predict first.** Write the nine pair lines and the three summary lines you expect. Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/pretrain_steps.py --unit next-token
```

```text
length: 10
0 'h' -> 'e'
1 'e' -> 'l'
2 'l' -> 'l'
3 'l' -> 'o'
4 'o' -> ' '
5 ' ' -> 'h'
6 'h' -> 'e'
7 'e' -> 'l'
8 'l' -> 'l'
after 'l': ['l', 'o', 'l']
'l' follows 'l': 2 times out of 3
'o' follows 'l': 1 times out of 3
```

**Common mistake.** Counting ten pairs for ten characters. Change `range(len(text) - 1)` to `range(len(text))` and Python stops with `IndexError: string index out of range` when `i` is 9, because `text[10]` does not exist. Catch it by asking "what follows the last character?" Nothing does.

**Check yourself.** For the text `banana`, list every pair. What follows `a`, and with what shares?

<details><summary>Worked solution: open after your attempt</summary>

`banana` has 6 characters, so 5 pairs: b→a, a→n, n→a, a→n, n→a. The letter `a` is at positions 1, 3 and 5. Position 5 is last and has no follower. The followers of `a` are `n` (position 2) and `n` (position 4). So after `a`, `n` has share 2 out of 2, which is probability 1. In this tiny text `a` is never followed by anything else.

</details>

Next: [4A.2 Text to integers](#u-vocabulary).

<a id="u-vocabulary"></a>
## 4A.2 Text to integers: a vocabulary, encode, decode

> **Mental model:** A vocabulary is a numbered list of every token the model can ever see or say. Encoding looks a token up to get its number; decoding looks a number up to get its token.

**Plain words.** A model does arithmetic, and arithmetic needs numbers. So before anything else, each token is replaced by a whole number. The **vocabulary** is the list of all distinct tokens, in a fixed order. The **vocabulary size**, written $V$, is how many tokens the list holds. The **id** of a token is its position in the list, starting at 0. To **encode** is to replace each token by its id. To **decode** is to replace each id by its token. A **round trip** is encode followed by decode; it must give back exactly the text you started with.

**Say it aloud.** "The vocabulary is space, e, h, l, o. V is five. h has id two. Encoding hello gives two, one, three, three, four. Decoding two, one, three, three, four gives hello." For the Python names: `stoi` is read "s to i", short for "string to integer"; `stoi["h"]` is read "s-to-i at h".

**How to think.**

1. Which distinct characters occur? Write each once.
2. In what order will I number them? Sorted order, so that everybody who builds the list from the same text gets the same numbers.
3. What is the id of each character? Its position in the sorted list, counting from 0.
4. Does decode(encode(text)) give the text back? If not, the two tables disagree.
5. What happens to a character that is not in the list?

**Worked by hand.** Read `hello hell` left to right and write a character only the first time you meet it: h, e, l, o, space. Five distinct characters, so $V=5$. Sort them. Python sorts characters by their code number, and the space (code 32) comes before every letter, so the sorted list is: space, e, h, l, o. Number them from 0:

| id | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| token | (space) | e | h | l | o |

Encode `hello hell` by looking up each character: h→2, e→1, l→3, l→3, o→4, space→0, h→2, e→1, l→3, l→3. The result is 2, 1, 3, 3, 4, 0, 2, 1, 3, 3. Decode by looking up each number in the table: 2→h, 1→e, 3→l, 3→l, 4→o, 0→space, 2→h, 1→e, 3→l, 3→l, which spells `hello hell`. The round trip works.

**Python, line by line.** Unit `vocabulary`:

```python
text = "hello hell"
chars = []
for ch in text:
    if ch not in chars:
        chars.append(ch)
print("first appearance:", chars)
chars = sorted(chars)
print("sorted:", chars)
print("same as sorted(set(text))?", chars == sorted(set(text)))
V = len(chars)
print("V =", V)
stoi = {}
for i, ch in enumerate(chars):
    stoi[ch] = i
print("stoi:", stoi)
ids = []
for ch in text:
    ids.append(stoi[ch])
print("ids:", ids)
back = "".join(chars[i] for i in ids)
print("decoded:", repr(back))
print("round trip ok?", back == text)
try:
    stoi["z"]
except KeyError as error:
    print("KeyError:", error)
import sys
sys.path.insert(0, "code/lab_gpt")
from train_gpt import CharTokenizer
tok = CharTokenizer(sorted(set(text)))
print("Chapter 19 tokenizer agrees?", tok.encode(text) == ids and tok.decode(ids) == text)
```

- Lines 2 to 5 build the list of distinct characters with a plain loop. `for ch in text:` takes the characters one at a time. `if ch not in chars:` is true only the first time a character is met; `chars.append(ch)` then adds it.
- `sorted(chars)` returns a new list in sorted order ([`sorted`](https://docs.python.org/3/library/functions.html#sorted) [from docs]).
- `sorted(set(text))` is the one-line form that Chapter 19 uses. `set(text)` is the collection of distinct characters; a set has no order of its own ([`set`](https://docs.python.org/3/library/stdtypes.html#set-types-set-frozenset) [from docs]), which is why it must be sorted before numbering. The program prints `True` to show both routes give the same list.
- `stoi = {}` makes an empty **dictionary**: a table that looks up a value by a key. `enumerate(chars)` hands out pairs (0, first item), (1, second item), and so on; counting starts at 0 ([`enumerate`](https://docs.python.org/3/library/functions.html#enumerate) [from docs]). `stoi[ch] = i` stores the id under the character.
- The loop `for ch in text: ids.append(stoi[ch])` is encoding: one lookup per character.
- `"".join(chars[i] for i in ids)` is decoding. `chars[i]` is the token with id `i`. `"".join(...)` glues the tokens into one string with nothing between them ([`str.join`](https://docs.python.org/3/library/stdtypes.html#str.join) [from docs]).
- `back == text` compares the decoded string with the original.
- The `try:` block asks for `stoi["z"]`. The letter z is not in the vocabulary. Looking up a missing key raises `KeyError` ([`dict`](https://docs.python.org/3/library/stdtypes.html#mapping-types-dict-frozendict) [from docs]); `except KeyError as error:` catches it and prints which key was missing.
- The last five lines import Chapter 19's own tokenizer class and confirm it produces the same ids. `sys.path.insert(0, "code/lab_gpt")` tells Python to look for modules in that folder first; this is why the program must be run from the repository folder.

**Predict first.** Write the dictionary and the list of ids you expect. Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/pretrain_steps.py --unit vocabulary
```

```text
first appearance: ['h', 'e', 'l', 'o', ' ']
sorted: [' ', 'e', 'h', 'l', 'o']
same as sorted(set(text))? True
V = 5
stoi: {' ': 0, 'e': 1, 'h': 2, 'l': 3, 'o': 4}
ids: [2, 1, 3, 3, 4, 0, 2, 1, 3, 3]
decoded: 'hello hell'
round trip ok? True
KeyError: 'z'
Chapter 19 tokenizer agrees? True
```

The first import of Chapter 19's file loads PyTorch, which takes a moment.

**Common mistake.** Building the vocabulary from one text and encoding another. A character vocabulary knows only the characters it was built from. `stoi["z"]` fails here, and in unit 4A.13 a question mark fails the same way. Catch it by checking every character of a new text against the vocabulary before encoding, as Chapter 19's script does for its prompt. A second mistake is to skip `sorted`: two runs can then number the tokens differently, and ids saved by one run decode to the wrong text in another.

**Check yourself.** Build the vocabulary of `abba cab` by hand. Give $V$, the id table, and the encoding. Decode `[3, 1, 2]`.

<details><summary>Worked solution: open after your attempt</summary>

Distinct characters in order of first appearance: a, b, space, c. Sorted: space, a, b, c. So $V=4$ with ids space→0, a→1, b→2, c→3. Encoding `abba cab`: a→1, b→2, b→2, a→1, space→0, c→3, a→1, b→2, giving `[1, 2, 2, 1, 0, 3, 1, 2]`. Decoding `[3, 1, 2]`: 3→c, 1→a, 2→b, which spells `cab`.

</details>

Next: [4A.3 Training pairs](#u-pairs).

<a id="u-pairs"></a>
## 4A.3 Training pairs: the same text shifted by one

> **Mental model:** Lay two copies of the text one above the other and slide the lower copy one place to the left. Each column is now a question above its answer.

**Plain words.** A **window** is a run of consecutive tokens cut from the text. Its length is written $T$. The **input**, written `x`, is a window of $T$ tokens. The **target**, written `y`, is the window of $T$ tokens that starts one place later. So `y` is `x` shifted by one. A **context** is the part of the input the model may look at when it predicts one target: everything in the window up to and including the current position. One window of length $T$ holds $T$ training examples, one per position: the first uses a context of one token, the second a context of two, and the last a context of all $T$.

**Say it aloud.** "x is h, e, l, l. y is e, l, l, o. Position zero: given h, the target is e. Position one: given h, e, the target is l. Position two: given h, e, l, the target is l. Position three: given h, e, l, l, the target is o." For the Python: `data[start:start + T]` is read "data from start up to, but not including, start plus T".

**How to think.**

1. Where does the window start, and how long is it?
2. What are the $T$ tokens of the input?
3. What are the $T$ tokens starting one place later? Those are the targets.
4. At position $t$, what may the model see? Input tokens 0 to $t$, and nothing later.
5. How many tokens of text did this window use in total? $T+1$: the last target lies one place beyond the input.

**Worked by hand.** Take the ids from unit 4A.2: 2, 1, 3, 3, 4, 0, 2, 1, 3, 3. Choose $T=4$ and start at position 0.

| position in window | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| input x | 2 (h) | 1 (e) | 3 (l) | 3 (l) |
| target y | 1 (e) | 3 (l) | 3 (l) | 4 (o) |

The input is positions 0 to 3 of the text. The target is positions 1 to 4. Together they use positions 0 to 4: five tokens for a window of four. Read each column as a sentence: "given h, predict e"; "given h, e, predict l"; "given h, e, l, predict l"; "given h, e, l, l, predict o". Notice that the target at one position is the input at the next: `y[0]` is `x[1]`, `y[1]` is `x[2]`, `y[2]` is `x[3]`. Only the last target, o, is new.

**Python, line by line.** Unit `pairs`:

```python
text = "hello hell"
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
data = [stoi[ch] for ch in text]
print("data:", data)
T = 4
start = 0
x = data[start:start + T]
y = data[start + 1:start + T + 1]
print("x:", x, repr(text[start:start + T]))
print("y:", y, repr(text[start + 1:start + T + 1]))
for t in range(T):
    context = x[:t + 1]
    target = y[t]
    seen = text[start:start + t + 1]
    print(f"position {t}: context {context} {seen!r} -> target {target} {chars[target]!r}")
print("x[1:] == y[:-1]?", x[1:] == y[:-1])
```

- `stoi = {ch: i for i, ch in enumerate(chars)}` builds the same dictionary as the loop in unit 4A.2, in one line. Read it "for each numbered character, store its number under it". `data = [stoi[ch] for ch in text]` is the encoding loop in one line.
- `x = data[start:start + T]` is a **slice**: the items from position `start` up to, but not including, position `start + T` ([`sequence operations`](https://docs.python.org/3/library/stdtypes.html#common-sequence-operations) [from docs]). With `start = 0` and `T = 4` that is positions 0, 1, 2, 3.
- `y = data[start + 1:start + T + 1]` is the same slice moved one place to the right: positions 1, 2, 3, 4.
- `for t in range(T):` visits positions 0 to 3 of the window. `x[:t + 1]` is the slice from the beginning up to and including position `t`: the context. `y[t]` is the target at that position.
- `text[start:start + t + 1]` slices the same characters out of the original string, so the line can show letters beside the numbers. In the f-string, `{seen!r}` prints the value with quotation marks.
- `x[1:]` is `x` without its first item; `y[:-1]` is `y` without its last item. They are equal because `y` is `x` shifted by one.

**Predict first.** Write the four "position" lines. Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/pretrain_steps.py --unit pairs
```

```text
data: [2, 1, 3, 3, 4, 0, 2, 1, 3, 3]
x: [2, 1, 3, 3] 'hell'
y: [1, 3, 3, 4] 'ello'
position 0: context [2] 'h' -> target 1 'e'
position 1: context [2, 1] 'he' -> target 3 'l'
position 2: context [2, 1, 3] 'hel' -> target 3 'l'
position 3: context [2, 1, 3, 3] 'hell' -> target 4 'o'
x[1:] == y[:-1]? True
```

A full Transformer uses the whole context at each position, and it is built so that position $t$ cannot look at later input tokens; Chapter 19 Step 3 builds that restriction, called the causal mask. The models of units 4A.5 to 4A.8 use only the last token of the context.

**Common mistake.** Shifting the wrong way: writing `y = data[start - 1:start + T - 1]` (for a start of 1 or more). The target then holds the *previous* token, which the model can copy from its own input without learning anything. Catch it with the check on the last line: `x[1:] == y[:-1]` must be `True`. With the wrong shift it is `x[:-1] == y[1:]` that holds instead.

**Check yourself.** With the same data and $T=3$, write `x`, `y` and the three context → target lines for the window that starts at position 5.

<details><summary>Worked solution: open after your attempt</summary>

`x = data[5:8] = [0, 2, 1]`, the characters space, h, e. `y = data[6:9] = [2, 1, 3]`, the characters h, e, l. Position 0: context `[0]` (space) → target 2 (h). Position 1: context `[0, 2]` (space, h) → target 1 (e). Position 2: context `[0, 2, 1]` (space, h, e) → target 3 (l). The window used positions 5 to 8: four tokens for a window of three.

</details>

Next: [4A.4 A batch](#u-batch).

<a id="u-batch"></a>
## 4A.4 A batch: B, T and the legal start positions

> **Mental model:** A batch is a small stack of windows, B rows high and T tokens wide. A start position is legal only if the window *and its one extra target* both fit inside the text.

**Plain words.** Training does not use the whole text at once. It draws a few windows at random and works on those. A **batch** is that group of windows. $B$ is the **batch size**: how many windows are in the batch. $T$ is the window length, also called the **block size** or **context length**. $N$ is the number of tokens in the text. The input batch is a table with $B$ rows and $T$ columns; we say it has **shape** $(B, T)$. The target batch has the same shape. One batch therefore contains $B\times T$ predictions to score. A **start position** is where a window begins. It is **legal** if positions `start` to `start + T` all exist, because the window uses $T+1$ tokens.

**Say it aloud.** "N is ten, T is four. A window uses five tokens. The last legal start is N minus T minus one, which is five. There are N minus T, which is six, legal starts: zero to five. A batch with B equals two holds two windows and eight targets." For the Python: `torch.randint(N - T, (B,), generator=g)` is read "B random whole numbers from zero up to, but not including, N minus T".

**How to think.**

1. How many tokens does one window use? $T+1$.
2. What is the largest start for which the last used position, `start + T`, is at most $N-1$? Solve `start + T ≤ N − 1`: `start ≤ N − T − 1`.
3. How many legal starts are there? From 0 to $N-T-1$ is $N-T$ of them.
4. A random-number function that excludes its upper limit must therefore be given $N-T$ as the limit.
5. What shape do I expect for the batch? $(B, T)$ for inputs and for targets.

**Worked by hand.** $N=10$, $T=4$. Try each start. Start 5: input positions 5, 6, 7, 8 and target positions 6, 7, 8, 9. Position 9 exists, so start 5 is legal. Start 6: input positions 6, 7, 8, 9 and target positions 7, 8, 9, 10. Position 10 does not exist; only three targets are available. Start 6 is not legal, although its *input* fits. That is the off-by-one: the input fits for starts 0 to 6, but input and target both fit only for starts 0 to 5. The count of legal starts is $N-T=6$, and the last one is $N-T-1=5$. Chapter 19 states the same rule: "legal starts are `0` through `N-T-1`; the exclusive random upper bound is `N-T`".

**Python, line by line.** Unit `batch`:

```python
import sys
sys.path.insert(0, "code/lab_gpt")
import torch
from train_gpt import get_batch
text = "hello hell"
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
data = [stoi[ch] for ch in text]
N = len(data)
T = 4
B = 2
for start in range(N):
    x = data[start:start + T]
    y = data[start + 1:start + T + 1]
    verdict = "legal" if len(x) == T and len(y) == T else "NOT legal"
    print(start, x, y, verdict)
print("legal starts: 0 to", N - T - 1, "  how many:", N - T)
tensor = torch.tensor(data)
try:
    torch.stack([tensor[6:10], tensor[7:11]])
except RuntimeError as error:
    print("RuntimeError:", error)
g = torch.Generator().manual_seed(0)
starts = torch.randint(N - T, (B,), generator=g)
print("starts:", starts.tolist())
g = torch.Generator().manual_seed(0)
xb, yb = get_batch(tensor, block_size=T, batch_size=B, generator=g)
print("xb shape:", tuple(xb.shape), " yb shape:", tuple(yb.shape))
for b in range(B):
    row_x = "".join(chars[i] for i in xb[b].tolist())
    row_y = "".join(chars[i] for i in yb[b].tolist())
    print(f"row {b}: x {xb[b].tolist()} {row_x!r}   y {yb[b].tolist()} {row_y!r}")
print("targets to predict in this batch:", B * T)
```

- The first four lines make Chapter 19's `get_batch` available. `import torch` loads PyTorch, the library that holds numbers in **tensors** (tables of numbers with a shape) and can compute gradients.
- The loop `for start in range(N):` tries every start from 0 to 9 and slices `x` and `y` exactly as in unit 4A.3. A slice that runs past the end of a list does not fail; Python shortens it ([`sequence operations`](https://docs.python.org/3/library/stdtypes.html#common-sequence-operations) [from docs]). So an illegal start shows up as a `y` that is too short, not as an error. `verdict` is `"legal"` only when both slices have length `T`.
- `tensor = torch.tensor(data)` copies the list into a tensor ([`torch.tensor`](https://docs.pytorch.org/docs/stable/generated/torch.tensor.html) [from docs]).
- `torch.stack([...])` joins several tensors into one table with a new first dimension, and requires them all to be the same size ([`torch.stack`](https://docs.pytorch.org/docs/stable/generated/torch.stack.html) [from docs]). The `try:` block stacks the input and target for start 6, of lengths 4 and 3, to show the error PyTorch raises.
- `g = torch.Generator().manual_seed(0)` makes a random-number generator with a fixed seed ([`Generator.manual_seed`](https://docs.pytorch.org/docs/stable/generated/torch.Generator.html#torch.Generator.manual_seed) [from docs]). A **seed** is a starting value for the generator; the same seed gives the same sequence of "random" numbers every run ([Math 4A unit 8](00_math_foundations_4a_chance_to_cross_entropy.md#u-seed)).
- `torch.randint(N - T, (B,), generator=g)` returns `B` random whole numbers from 0 (included) up to `N - T` (excluded) ([`torch.randint`](https://docs.pytorch.org/docs/stable/generated/torch.randint.html) [from docs]). These are the start positions.
- The generator is made again with the same seed so that `get_batch` draws the same two starts. `get_batch(tensor, block_size=T, batch_size=B, generator=g)` is Chapter 19's function: it draws the starts in exactly this way, slices one `x` and one `y` per start, and stacks them.
- `tuple(xb.shape)` is the shape of the input batch. `xb[b].tolist()` turns row `b` back into a plain list for printing.

**Predict first.** Which starts print `NOT legal`? What shape is `xb`? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/pretrain_steps.py --unit batch
```

```text
0 [2, 1, 3, 3] [1, 3, 3, 4] legal
1 [1, 3, 3, 4] [3, 3, 4, 0] legal
2 [3, 3, 4, 0] [3, 4, 0, 2] legal
3 [3, 4, 0, 2] [4, 0, 2, 1] legal
4 [4, 0, 2, 1] [0, 2, 1, 3] legal
5 [0, 2, 1, 3] [2, 1, 3, 3] legal
6 [2, 1, 3, 3] [1, 3, 3] NOT legal
7 [1, 3, 3] [3, 3] NOT legal
8 [3, 3] [3] NOT legal
9 [3] [] NOT legal
legal starts: 0 to 5   how many: 6
RuntimeError: stack expects each tensor to be equal size, but got [4] at entry 0 and [3] at entry 1
starts: [2, 3]
xb shape: (2, 4)  yb shape: (2, 4)
row 0: x [3, 3, 4, 0] 'llo '   y [3, 4, 0, 2] 'lo h'
row 1: x [3, 4, 0, 2] 'lo h'   y [4, 0, 2, 1] 'o he'
targets to predict in this batch: 8
```

Start 6 prints an input of four tokens and a target of only three. The `RuntimeError` line is PyTorch refusing to stack them. With seed 0 the two starts are 2 and 3, so row 0 is `llo ` with target `lo h`, and row 1 is `lo h` with target `o he`.

**Common mistake.** Writing `torch.randint(N - T + 1, ...)` because "the input fits for starts 0 to N − T". That allows start 6 here. With a short text the error above appears at once. With a long text the bad start is drawn rarely, so the program crashes once in thousands of batches, or not during a short test at all. Catch it by testing the smallest case on purpose: a text of exactly $T+1$ tokens has exactly one legal start, 0, and `torch.randint(1, ...)` can return only 0.

**Check yourself.** A text has $N=1000$ tokens and you use $T=64$. What is the last legal start, how many legal starts are there, and what number do you pass to `torch.randint`? With $B=32$, how many targets does one batch hold?

<details><summary>Worked solution: open after your attempt</summary>

A window uses $T+1=65$ tokens. The last legal start is $N-T-1=1000-64-1=935$: its last target is at position $935+64=999$, the last position that exists. There are $N-T=936$ legal starts, 0 to 935. You pass 936 to `torch.randint`, because the upper limit is excluded. One batch holds $B\times T=32\times64=2048$ targets.

</details>

Next: [4A.5 The simplest model](#u-bigram).

<a id="u-bigram"></a>
## 4A.5 The simplest model: a bigram count table

> **Mental model:** Make a table with one row per current token and one column per next token. Count pairs into it. Divide each row by its total. The table is now a language model.

**Plain words.** A **bigram** is a pair of neighbouring tokens. A **bigram model** predicts the next token from the current token alone; it ignores everything earlier. Its whole knowledge is a table of counts: how many times each token was followed by each token. Dividing each row of counts by the row's total turns the counts into probabilities. To **sample** from the model is to pick a next token at random, with each token's chance equal to its probability. The **loss** is one number that says how badly the model predicted the text: for each pair, take the probability $p$ the model gave to the token that really came next, compute $\ln(1/p)$, and average. The unit of this loss is the **nat**. A probability of 1 gives a loss of 0. A small probability gives a large loss. $\ln(1/p)$ is the same number as $-\ln p$; Math 4A calls it the surprise ([unit 22](00_math_foundations_4a_chance_to_cross_entropy.md#u-surprise), there in bits).

The finite formula assumes $p>0$. If a true pair in new text has probability 0, its mathematical loss is infinite: $-\ln p$ grows without bound as $p$ approaches 0. Python's `math.log(1 / p)` instead raises `ZeroDivisionError` at the division; `math.log(0)` raises `ValueError`. Our training pairs all have positive counts. Before scoring different text, use **smoothing**: reserve some probability for unseen pairs, for example by adding a small positive count to every cell before dividing each row. [Chapter 16 §16.7](16_probability_and_information_theory.md) develops it. This also handles an empty row, whose probabilities cannot otherwise be defined.

**Say it aloud.** "Row l of the count table has two in column l and one in column o. The row total is three. So the probability of l after l is two thirds, and of o after l is one third. The loss of one pair is the natural log of one over the probability the model gave to the true next token. The loss of the text is the average of those over all nine pairs." $-\ln p$ is read "minus the natural log of p".

**How to think.**

1. Which pairs occur, and how often? Fill the count table.
2. For each row, what is the total? Divide the row by it. Does each row now add to 1?
3. For each pair in the text, what probability does the table give to the true next token?
4. What is $\ln(1/p)$ for each? Which pairs cost nothing, and which cost most?
5. What is the average over all pairs?

**Worked by hand.** The nine pairs from unit 4A.1 are h→e, e→l, l→l, l→o, o→space, space→h, h→e, e→l, l→l. Count them:

| current \ next | space | e | h | l | o | row total |
|---|---|---|---|---|---|---|
| space | 0 | 0 | 1 | 0 | 0 | 1 |
| e | 0 | 0 | 0 | 2 | 0 | 2 |
| h | 0 | 2 | 0 | 0 | 0 | 2 |
| l | 0 | 0 | 0 | 2 | 1 | 3 |
| o | 1 | 0 | 0 | 0 | 0 | 1 |

The counts add to 9, the number of pairs. Divide each row by its total. Rows space, e, h and o each put probability 1 on a single follower. Row l gives $2/3$ to l and $1/3$ to o.

Now the loss. Six of the nine pairs have probability 1: h→e twice, e→l twice, o→space, space→h. Each costs $\ln(1/1)=\ln 1=0$. The pair l→l occurs twice with probability $2/3$; each costs $\ln(3/2)\approx0.4055$. The pair l→o occurs once with probability $1/3$; it costs $\ln 3\approx1.0986$. The total is $2\times0.4055+1.0986=1.9096$. The average over 9 pairs is $1.9096/9\approx0.2122$ nats per character.

![Bigram probabilities from "hello hell": each row is the current character, each column the next character](figures/nn4a_bigram_table.png)

*Figure: the probability table of this unit [run here]. Four rows are certain; row `l` splits its probability two thirds to one third.*

**Python, line by line.** Unit `bigram`:

```python
import math
import random
text = "hello hell"
chars = sorted(set(text))
counts = {}
for a in chars:
    counts[a] = {}
    for b in chars:
        counts[a][b] = 0
for i in range(len(text) - 1):
    counts[text[i]][text[i + 1]] += 1
print("counts (row = current character, column = next character)")
print("     " + "  ".join(repr(b) for b in chars))
for a in chars:
    print(repr(a), "  " + "    ".join(str(counts[a][b]) for b in chars))
probs = {}
for a in chars:
    row_total = sum(counts[a].values())
    probs[a] = {}
    for b in chars:
        probs[a][b] = counts[a][b] / row_total
print("P(next | 'l'):", {b: round(p, 4) for b, p in probs["l"].items() if p > 0})
total = 0.0
for i in range(len(text) - 1):
    p = probs[text[i]][text[i + 1]]
    surprise = math.log(1 / p)
    total += surprise
    print(f"{text[i]!r} -> {text[i + 1]!r}  p = {p:.4f}  ln(1/p) = {surprise:.4f}")
loss = total / (len(text) - 1)
print("bigram loss:", round(loss, 4), "nats per character")
random.seed(0)
out = "h"
for _ in range(14):
    row = probs[out[-1]]
    out += random.choices(chars, weights=[row[b] for b in chars])[0]
print("sample:", repr(out))
```

- `counts = {}` will be a dictionary of dictionaries. The two nested loops create `counts[a][b] = 0` for every current character `a` and next character `b`: a 5 by 5 table of zeros.
- `counts[text[i]][text[i + 1]] += 1` finds the row of the current character and the column of the next one, and adds 1. `+= 1` means "increase by one".
- The three printing lines draw the table. `"  ".join(...)` puts two spaces between the column labels.
- `row_total = sum(counts[a].values())` adds up one row. `counts[a][b] / row_total` is the probability of `b` after `a`.
- The line that prints `P(next | 'l')` keeps only the entries of row `l` that are greater than 0 and rounds them to four places.
- In the loss loop, `p` is the probability the table gives to the true next character. `math.log` with one argument is the natural logarithm, $\ln$ ([`math.log`](https://docs.python.org/3/library/math.html#math.log) [from docs]). `surprise = math.log(1 / p)` is the loss of that one pair. `total += surprise` adds it to the running sum.
- `loss = total / (len(text) - 1)` divides by the number of pairs, 9.
- `random.seed(0)` fixes the random-number generator ([`random.seed`](https://docs.python.org/3/library/random.html#random.seed) [from docs]). `out = "h"` starts the sample with h. Each pass of the loop takes the row of the last character, `probs[out[-1]]`, and calls `random.choices(chars, weights=[...])`, which picks one item with chances in proportion to the weights and returns it in a list of length one ([`random.choices`](https://docs.python.org/3/library/random.html#random.choices) [from docs]); `[0]` takes the item out of the list.

**Predict first.** Write the count table and the loss. For the sample: which character can never follow `h`? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/pretrain_steps.py --unit bigram
```

```text
counts (row = current character, column = next character)
     ' '  'e'  'h'  'l'  'o'
' '   0    0    1    0    0
'e'   0    0    0    2    0
'h'   0    2    0    0    0
'l'   0    0    0    2    1
'o'   1    0    0    0    0
P(next | 'l'): {'l': 0.6667, 'o': 0.3333}
'h' -> 'e'  p = 1.0000  ln(1/p) = 0.0000
'e' -> 'l'  p = 1.0000  ln(1/p) = 0.0000
'l' -> 'l'  p = 0.6667  ln(1/p) = 0.4055
'l' -> 'o'  p = 0.3333  ln(1/p) = 1.0986
'o' -> ' '  p = 1.0000  ln(1/p) = 0.0000
' ' -> 'h'  p = 1.0000  ln(1/p) = 0.0000
'h' -> 'e'  p = 1.0000  ln(1/p) = 0.0000
'e' -> 'l'  p = 1.0000  ln(1/p) = 0.0000
'l' -> 'l'  p = 0.6667  ln(1/p) = 0.4055
bigram loss: 0.2122 nats per character
sample: 'helllllo helllo'
```

The sample `helllllo helllo` never breaks a rule of the table: h is always followed by e, e by l, o by space, space by h. Only after l does chance enter, and the model wrote five l's in a row once. It has no idea that `hello` has exactly two; it sees only the current character.

**Common mistake.** Dividing the whole table by the grand total, 9, instead of each row by its own total. The entries then say "what share of all pairs is this pair", which is a different question. Catch it by adding up each row of probabilities: every row must give 1. A second trap is a row with total 0, which would mean dividing by zero. It cannot happen in `hello hell`, because every character is followed by something at least once; in the text `ab`, the row for `b` is empty.

**Check yourself.** For the text `abab`, build the count table, the probabilities and the loss.

<details><summary>Worked solution: open after your attempt</summary>

Pairs: a→b, b→a, a→b. Three pairs. Row a: b counted 2, total 2, so $P(\text{b}\mid\text{a})=1$. Row b: a counted 1, total 1, so $P(\text{a}\mid\text{b})=1$. Every pair has probability 1, so every pair costs $\ln 1=0$ and the loss is 0 nats. A loss of 0 means the model was certain and right at every position of this text. It does not mean the model would be right on a different text.

</details>

Next: [4A.6 The loss at step 0](#u-step-zero).

<a id="u-step-zero"></a>
## 4A.6 Why the loss at step 0 should be near ln V

> **Mental model:** Equal logits spread probability evenly; this is our reference predictor. Even shares over V tokens cost exactly ln V at every position. That number is your first check on any training run.

**Plain words.** A **step** is one update of the weights. **Step 0** is the moment before any update: the model is **untrained**, and its weights are small random numbers. This model is initialized to give small logits, so we expect nearly equal probabilities: about $1/V$ for each of the $V$ tokens. Being untrained alone does not force uniform predictions. Equal probabilities are called **uniform**. If the model gives $1/V$ to the true next token, the loss at that position is $\ln(1/(1/V))=\ln V$. With this initialization, the loss should be close to $\ln V$. A value far above it is a reason to inspect the initial logits and loss calculation.

**Say it aloud.** "With five tokens, a uniform guess gives each one probability one fifth. The loss is the natural log of one over one fifth, which is the natural log of five, about one point six one. At step zero I expect a loss near l-n of V." $\ln V$ is read "l-n of V" or "the natural log of V".

**How to think.**

1. What is $V$ for my vocabulary?
2. What is $\ln V$? Compute it before the run starts and write it down.
3. What loss does the program print at step 0?
4. Is it near $\ln V$? A little above or below is expected, because random weights are not exactly even. Far above means the model starts out confidently wrong.
5. Later in training: is the loss below $\ln V$? That beats the uniform predictor on these positions. To assess learning, compare the same evaluation before and after training; the loss can improve while remaining above $\ln V$.

**Worked by hand.** The derivation has three steps. (1) Uniform means every token gets the same probability, and the $V$ probabilities add to 1, so each is $1/V$. (2) The loss at one position is $\ln(1/p)$ with $p$ the probability of the true token: $\ln(1/(1/V))$. (3) One divided by $1/V$ is $V$, so the loss is $\ln V$. It is the same at every position, so the average is also $\ln V$.

For $V=5$: $\ln 5\approx1.6094$. Check with the definition of the logarithm: $e^{1.6094}\approx5$, where $e\approx2.718$. For the corpus of unit 4A.9, $V=27$ and $\ln 27\approx3.2958$. For the paper text of Chapter 19, $V=104$ and $\ln 104\approx4.6444$. For GPT-2, whose vocabulary is 50,257 tokens (source 1, Section 2.3), $\ln 50257\approx10.8249$.

How does a neural model produce probabilities at all? It produces one score per token, called a **logit**. The **softmax** function turns logits into probabilities: raise $e$ to each logit, then divide by the sum ([Math 4A unit 17](00_math_foundations_4a_chance_to_cross_entropy.md#u-softmax)). If all $V$ logits are 0, every $e^0$ is 1, the sum is $V$, and every probability is $1/V$: exactly uniform. In this configuration the starting logits are small, so the probabilities are near uniform; the output below checks that expectation.

**Python, line by line.** Unit `step-zero`:

```python
import math
import sys
sys.path.insert(0, "code/lab_gpt")
import torch
import torch.nn.functional as F
from my_gpt import GPT, GPTConfig
V = 5
print("uniform probability of each token:", 1 / V)
print("loss of the uniform guess:", round(-math.log(1 / V), 4), "  ln V:", round(math.log(V), 4))
for size in [5, 27, 104, 50257]:
    print(f"V = {size:>5}   ln V = {math.log(size):.4f}")
x = torch.tensor([[2, 1, 3, 3]])
y = torch.tensor([[1, 3, 3, 4]])
zero_logits = torch.zeros(1, 4, V)
print("all-zero logits:", round(F.cross_entropy(zero_logits.view(-1, V), y.view(-1)).item(), 4))
for seed in [0, 1, 2]:
    torch.manual_seed(seed)
    model = GPT(GPTConfig(vocab_size=V, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=128, max_seq_len=32))
    loss = F.cross_entropy(model(x).view(-1, V), y.view(-1)).item()
    print(f"untrained GPT, seed {seed}: loss {loss:.4f}   loss - ln V = {loss - math.log(V):+.4f}")
```

- `-math.log(1 / V)` is the loss of the uniform guess; `math.log(V)` is $\ln V$. The program prints both to show they are equal.
- The first loop prints $\ln V$ for four vocabulary sizes. In the f-string, `{size:>5}` right-aligns the number in five places and `{math.log(size):.4f}` prints four decimal places.
- `x` and `y` are the window of unit 4A.3 as tensors: input `hell`, target `ello`. The double brackets make a batch with one row, so the shape is (1, 4).
- `torch.zeros(1, 4, V)` is a tensor of zeros ([`torch.zeros`](https://docs.pytorch.org/docs/stable/generated/torch.zeros.html) [from docs]) with shape (1, 4, 5): one row, four positions, five logits per position.
- `F.cross_entropy` takes logits and target ids and returns the mean loss ([`CrossEntropyLoss`](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) [from docs]). It wants the logits as a table with one row per position, so `.view(-1, V)` reshapes (1, 4, 5) to (4, 5); the `-1` asks PyTorch to work out that size itself ([`Tensor.view`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.view.html) [from docs]). `y.view(-1)` reshapes the targets from (1, 4) to (4). `.item()` turns a one-number tensor into a Python number ([`Tensor.item`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.item.html) [from docs]). Unit 4A.7 opens this function up.
- `torch.manual_seed(seed)` fixes PyTorch's random numbers ([`torch.manual_seed`](https://docs.pytorch.org/docs/stable/generated/torch.manual_seed.html) [from docs]), so the random starting weights are the same every run.
- `GPT(GPTConfig(...))` builds Chapter 19's model with $V=5$. `d_model=64` is the number of features per token; `n_layers=2` is the number of repeated blocks. `n_heads=4` gives four attention heads: separate ways to read earlier tokens. `n_kv_heads=2` gives two sets of keys and values, the matching information and content those heads share. `d_ff=128` is the hidden width of the network that transforms each token's features inside a block. `max_seq_len=32` is the maximum context length the model accepts. Hold these settings fixed here; [Chapter 19 Steps 2–6](19_build_a_modern_gpt.md) build their internals. `model(x)` runs the model and returns logits of shape (1, 4, 5).
- The last line prints the loss and its distance from $\ln V$; `:+.4f` prints the sign.

**Predict first.** What does the all-zero line print? Will the three untrained models print exactly $\ln 5$? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/pretrain_steps.py --unit step-zero
```

```text
uniform probability of each token: 0.2
loss of the uniform guess: 1.6094   ln V: 1.6094
V =     5   ln V = 1.6094
V =    27   ln V = 3.2958
V =   104   ln V = 4.6444
V = 50257   ln V = 10.8249
all-zero logits: 1.6094
untrained GPT, seed 0: loss 1.6576   loss - ln V = +0.0482
untrained GPT, seed 1: loss 1.7851   loss - ln V = +0.1756
untrained GPT, seed 2: loss 1.5922   loss - ln V = -0.0172
```

All-zero logits give exactly $\ln 5$. The three untrained GPTs give 1.6576, 1.7851 and 1.5922: within 0.18 of $\ln 5$, two above and one below. They are not exact, because random weights give logits that are small but not zero, and this average is over only four positions. On the larger text of unit 4A.9 the same model starts at 3.376 against $\ln 27\approx3.296$.

**Common mistake.** Comparing the first printed loss with the wrong reference, or with none. A program intended to start near uniform that prints `loss 9.3` at step 0 for $V=27$ needs inspection: 9.3 is far above $\ln 27\approx3.3$, which means the model starts out giving the true tokens far less than an even share. Usual causes are starting weights that are too large or targets that do not line up with inputs *(my estimate)*. Catch it by computing $\ln V$ before every run and reading the step-0 loss against it. [Chapter 10](10_training_and_inference.md) gives the same reference for the paper's vocabulary: $\ln 37000\approx10.5$.

**Check yourself.** Your vocabulary has 65 tokens. What loss do you expect at step 0? After some training the loss is 4.5. What do you conclude? What if it is 2.0?

<details><summary>Worked solution: open after your attempt</summary>

$\ln 65\approx4.174$. With near-uniform initial predictions, expect a loss near 4.17 at step 0. A loss of 4.5 after training is worse than uniform; compare it with the initial loss and intervening curve before diagnosing the run. A loss of 2.0 beats uniform on the evaluated positions. Neither value alone proves that training improved the model: the untrained seed-2 model above already beats its uniform baseline. In perplexity terms (unit 4A.10), $e^{2.0}\approx7.4$: the score equals that of an even choice among about 7 tokens instead of 65.

</details>

Next: [4A.7 Cross-entropy over a batch](#u-cross-entropy).

<a id="u-cross-entropy"></a>
## 4A.7 Cross-entropy averaged over B × T positions

> **Mental model:** Every position in the batch is one small exam question with its own score. The loss is the average score over all B × T questions.

**Plain words.** The loss used to train language models is called **cross-entropy**. At one position it is exactly the quantity of unit 4A.5: $\ln(1/p)$, where $p$ is the probability the model gives to the true next token. A batch has $B$ rows and $T$ positions per row, so it has $B\times T$ positions. The model produces one list of $V$ logits at each position. The **batch loss** is the mean of the $B\times T$ single-position losses. One number comes out, whatever $B$ and $T$ are. [Math 4A units 24 to 26](00_math_foundations_4a_chance_to_cross_entropy.md#u-cross-entropy) explain where the name comes from; here we only compute it.

**Say it aloud.** "At each position: take the V logits, apply softmax to get V probabilities, pick the probability of the target token, take minus its natural log. Then average over all B times T positions." The formula is

$$\text{loss}=\frac{1}{B\,T}\sum_{b=1}^{B}\sum_{t=1}^{T}-\ln p_{b,t}(y_{b,t}).$$

Read it: "the loss is one over B T, times the sum over rows b and positions t, of minus the natural log of the probability that the model at row b, position t gives to the target y at row b, position t". The symbol $\sum$ is read "the sum of". The formula counts rows and positions from 1 ($b=1$ to $B$, $t=1$ to $T$), as mathematics usually does; the Python below counts them from 0 (`range(B)` gives 0 to $B-1$). The same $B\times T$ positions are visited either way.

**How to think.**

1. What are the shapes? Logits: $(B, T, V)$. Targets: $(B, T)$.
2. At one position, which row of logits and which target id belong together?
3. Softmax: raise $e$ to each logit, add them up, divide. Do the $V$ probabilities add to 1?
4. Which probability belongs to the target? Take $-\ln$ of that one only.
5. How many positions are there? Divide the sum by $B\times T$.

**Worked by hand.** We need a model. To keep the arithmetic short, use a fixed table of scores instead of a trained one: the logit for "next token b after current token a" is 2.0 if the pair a→b occurs in `hello hell`, and 0.0 if it does not. The order of the five logits is the vocabulary order: space, e, h, l, o.

Take the position with input `l` and target `o`. Row `l` of the table: l→l occurs and l→o occurs, so the logits are 0, 0, 0, 2, 2.

1. Raise $e$ to each: $e^0=1$, $e^0=1$, $e^0=1$, $e^2\approx7.3891$, $e^2\approx7.3891$.
2. Add: $3+2e^2\approx17.7781$ (four decimal places, using unrounded exponentials).
3. The target is `o`, the fifth entry. Its probability is $7.3891/17.7781\approx0.4156$.
4. The loss at this position is $-\ln 0.4156\approx0.8780$.

Now a position with input `h` and target `e`. Row `h` has a single 2.0, in column e: logits 0, 2, 0, 0, 0. Sum of exponentials: $4\times1+7.3891=11.3891$. Probability of e: $7.3891/11.3891\approx0.6488$. Loss: $-\ln 0.6488\approx0.4327$. Rows space, e and o also have a single 2.0 on their true follower, so they give the same 0.4327.

The batch: two windows, `hell` → `ello` and ` hel` → `hell` (the second starts with the space). That is $B=2$, $T=4$, eight positions. The inputs are h, e, l, l, space, h, e, l. Five of them (h, e, space, h, e) cost 0.4327 each. Three of them are `l`, with targets l, o and l; each costs 0.8780, because row `l` gives the same probability 0.4156 to l and to o. Sum: $5\times0.43266+3\times0.87797\approx4.7972$ (four decimal places). Mean: $4.7972/8\approx0.5996$.

**Python, line by line.** Unit `cross-entropy`:

```python
import math
import torch
import torch.nn.functional as F
text = "hello hell"
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
V = len(chars)
table = [[0.0] * V for _ in range(V)]
for i in range(len(text) - 1):
    table[stoi[text[i]]][stoi[text[i + 1]]] = 2.0
print("scores after 'l':", table[stoi["l"]])
xb = [[stoi[ch] for ch in "hell"], [stoi[ch] for ch in " hel"]]
yb = [[stoi[ch] for ch in "ello"], [stoi[ch] for ch in "hell"]]
B, T = 2, 4
total = 0.0
for b in range(B):
    for t in range(T):
        scores = table[xb[b][t]]
        exps = [math.exp(s) for s in scores]
        p = exps[yb[b][t]] / sum(exps)
        loss = -math.log(p)
        total += loss
        print(f"b={b} t={t}  input {chars[xb[b][t]]!r}  target {chars[yb[b][t]]!r}  p = {p:.4f}  loss = {loss:.4f}")
print("sum:", round(total, 4), "  positions:", B * T, "  mean:", round(total / (B * T), 4))
logits = torch.tensor(table)[torch.tensor(xb)]
targets = torch.tensor(yb)
print("logits shape:", tuple(logits.shape), "  targets shape:", tuple(targets.shape))
print("F.cross_entropy:", round(F.cross_entropy(logits.view(B * T, V), targets.view(B * T)).item(), 4))
```

- `table = [[0.0] * V for _ in range(V)]` makes a list of 5 rows, each a list of 5 zeros. The loop after it writes 2.0 into row "current", column "next" for every pair of the text.
- `xb` and `yb` are the two input windows and the two target windows as lists of ids: `xb[b][t]` is the input id at row `b`, position `t`.
- The two nested loops visit all $B\times T=8$ positions. `scores = table[xb[b][t]]` is the row of logits for the current input token.
- `exps = [math.exp(s) for s in scores]` raises $e$ to each logit; `math.exp(s)` is $e^s$ ([`math.exp`](https://docs.python.org/3/library/math.html#math.exp) [from docs]).
- `p = exps[yb[b][t]] / sum(exps)` is the softmax probability of the target: its exponential over the sum of all five.
- `loss = -math.log(p)` is the cross-entropy at this position. `total += loss` accumulates it.
- `total / (B * T)` is the mean over the eight positions.
- `torch.tensor(table)[torch.tensor(xb)]` looks up one row of the table for every input id at once. The result has shape (2, 4, 5): $B$, $T$, $V$.
- `F.cross_entropy(logits.view(B * T, V), targets.view(B * T))` does all of the above in one call. It expects raw logits, not probabilities, and applies the softmax itself; with class ids as targets it wants logits of shape $(N, C)$ and targets of shape $(N)$; and its default is to return the mean ([`CrossEntropyLoss`](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) [from docs]). Here $N=B\times T=8$ and $C=V=5$, so the two `.view` calls flatten the batch.

**Predict first.** Write the eight losses and their mean. Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/pretrain_steps.py --unit cross-entropy
```

```text
scores after 'l': [0.0, 0.0, 0.0, 2.0, 2.0]
b=0 t=0  input 'h'  target 'e'  p = 0.6488  loss = 0.4327
b=0 t=1  input 'e'  target 'l'  p = 0.6488  loss = 0.4327
b=0 t=2  input 'l'  target 'l'  p = 0.4156  loss = 0.8780
b=0 t=3  input 'l'  target 'o'  p = 0.4156  loss = 0.8780
b=1 t=0  input ' '  target 'h'  p = 0.6488  loss = 0.4327
b=1 t=1  input 'h'  target 'e'  p = 0.6488  loss = 0.4327
b=1 t=2  input 'e'  target 'l'  p = 0.6488  loss = 0.4327
b=1 t=3  input 'l'  target 'l'  p = 0.4156  loss = 0.8780
sum: 4.7972   positions: 8   mean: 0.5996
logits shape: (2, 4, 5)   targets shape: (2, 4)
F.cross_entropy: 0.5996
```

The plain loops and the PyTorch call agree: 0.5996.

**Common mistake.** Passing probabilities to `F.cross_entropy`. The function applies softmax to whatever it receives. If you apply softmax yourself first, it is applied twice: the probabilities are squeezed toward uniform, the loss is pulled toward $\ln V$ whatever the model predicted, and no error message appears. Catch it with a known case: all-zero logits must give exactly $\ln V$ (unit 4A.6), and a hand-worked position such as the one above must match. A second mistake is to pass logits of shape $(B, T, V)$ without flattening. For inputs with more than two dimensions PyTorch takes the *second* dimension as the classes ([`CrossEntropyLoss`](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) [from docs]), which here would be $T$, not $V$; with $T\ne V$ it stops with an error, and with $T=V$ it silently computes the wrong thing.

**Check yourself.** With the same score table, what is the loss at a position with input `o` and target `h`? (The pair o→h does not occur in the text.)

<details><summary>Worked solution: open after your attempt</summary>

Row `o` has a single 2.0, in the column for space, because o→space is the only pair that starts with o. Logits in vocabulary order (space, e, h, l, o): 2, 0, 0, 0, 0. Exponentials: 7.3891, 1, 1, 1, 1; sum 11.3891. The target is `h`, whose logit is 0, so its exponential is 1 and its probability is $1/11.3891\approx0.0878$. The loss is $-\ln(1/(4+e^2))=\ln(4+e^2)\approx2.4327$ (four decimal places). That is higher than $\ln 5\approx1.6094$: on this position the table does worse than an even guess, because it put its confidence on a different token.

</details>

Next: [4A.8 The training loop](#u-training-loop).

<a id="u-training-loop"></a>
## 4A.8 The training loop, one line at a time

> **Mental model:** Five lines, always in this order: forward (make predictions), loss (score them), zero_grad (wipe the old slopes), backward (compute new slopes), step (move every weight a little downhill).

**Plain words.** **Training** repeats one small action many times. The action has five parts. (1) **Forward**: run the model on the inputs to get logits. (2) **Loss**: compare the logits with the targets and get one number. (3) **Zero the gradients**: erase the gradients left from the previous repetition. (4) **Backward**: compute, for every weight, its **gradient**: the rate at which the loss would rise if that weight were increased a little ([Math 3A](00_math_foundations_3a_change_to_gradient.md) builds this idea). (5) **Step**: change each weight by a small amount in the direction that lowers the loss. The simplest rule is: new weight = old weight − learning rate × gradient. The **learning rate** is the number that sets how big the change is. One repetition is one **training step**. The **optimizer** is the object that carries out part 5.

The model here is the smallest neural language model: a table `W` of $V\times V$ weights, where `W[a][b]` is the logit for "b comes next after a". It is the bigram table of unit 4A.5, except that the entries are learned by training instead of counted.

**Say it aloud.** "Forward, loss, zero grad, backward, step. The weight W at h, e starts at zero. Its gradient is minus zero point one seven eight, which means: raising this weight lowers the loss. The step subtracts the learning rate times the gradient, so the weight goes up to plus zero point one seven eight." `loss.backward()` is read "loss dot backward"; `optimizer.step()` is "optimizer dot step".

**How to think.**

1. Before the step: what is the loss, and what is the weight I am watching?
2. Which positions in the data use this weight? (Only positions whose input is `h` read row `h`.)
3. Is the gradient positive or negative? Negative means "increase this weight to lower the loss".
4. After the step: did the weight move against the sign of its gradient? Did the loss go down?
5. Did I zero the gradients before `backward`? If not, the new gradient was added to the old one.

**Worked by hand.** Start with every weight 0. Then every row of logits is all zeros, every probability is $1/5=0.2$, and the loss is $\ln 5\approx1.6094$ (unit 4A.6). The data is the whole text as one batch: nine inputs (positions 0 to 8) and nine targets (positions 1 to 9).

Watch the weight `W[h][e]`: the logit for "e after h". There is a short formula for its gradient, derived in [Math 4 item 27](00_math_foundations_4_probability_statistics_information.md) and [Chapter 16](16_probability_and_information_theory.md): at each position, the gradient of the loss with respect to a logit is "probability minus 1" if that logit belongs to the true token, and "probability" otherwise; then divide by the number of positions, because the loss is a mean.

1. Which positions have input `h`? Positions 0 and 6. Both have target `e`.
2. At each, the probability of e is 0.2, and e is the true token, so each contributes $0.2-1=-0.8$.
3. Add the two contributions: $-0.8+(-0.8)=-1.6$.
4. Divide by the 9 positions: $-1.6/9\approx-0.1778$. This is the gradient of `W[h][e]`.
5. Step with learning rate 1.0: new weight $=0-1.0\times(-1.6/9)\approx+0.1778$ (four decimal places).

The gradient is negative, so the weight rises. A higher logit for "e after h" gives e more probability after h, which is what the text demands.

*Check the −0.1778 without the formula.* A gradient is a rate: change in loss divided by change in weight, for a small change. So change the weight by a small amount and recompute the loss by arithmetic. Raise `W[h][e]` from 0 to 0.001 and leave every other weight at 0. Only the two positions with input `h` are affected. There the five logits are 0, 0.001, 0, 0, 0, so the probability of e is $e^{0.001}/(4+e^{0.001})\approx1.0010005/5.0010005\approx0.20016$ (rounded at each displayed step), and each of those two positions costs $-\ln0.20016\approx1.60864$ instead of 1.60944. The other seven positions still cost $\ln5$. New mean loss: $(7\times1.609438+2\times1.608638)/9\approx1.609260$. Change in loss: $1.609260-1.609438=-0.000178$. Divide by the change in weight, 0.001: $-0.178$. The slope measured by arithmetic agrees with the formula's $-0.1778$ (my own check with unrounded numbers gives $-0.17776$; `runs/review_20261208/review-new4/check_pretrain.txt`). This way of checking a gradient is called a finite difference ([Math 3A](00_math_foundations_3a_change_to_gradient.md)). Every weight in the table gets its own gradient in the same way, and all of them move in the same step.

**Python, line by line.** Unit `training-loop`:

```python
import math
import torch
import torch.nn.functional as F
text = "hello hell"
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
V = len(chars)
data = torch.tensor([stoi[ch] for ch in text])
x = data[:-1]
y = data[1:]
h, e = stoi["h"], stoi["e"]
W = torch.zeros(V, V, requires_grad=True)
optimizer = torch.optim.SGD([W], lr=1.0)
logits = W[x]
loss = F.cross_entropy(logits, y)
print("loss before:", round(loss.item(), 4))
print("W[h][e] before:", W[h, e].item())
optimizer.zero_grad()
loss.backward()
print("gradient of W[h][e]:", round(W.grad[h, e].item(), 4))
optimizer.step()
print("W[h][e] after:", round(W[h, e].item(), 4))
print("loss after 1 step:", round(F.cross_entropy(W[x], y).item(), 4))
for step in range(2, 2001):
    logits = W[x]
    loss = F.cross_entropy(logits, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step in (10, 100, 2000):
        print(f"step {step:>4}: loss {loss.item():.4f}   W[h][e] {W[h, e].item():.4f}")
floor = (2 * math.log(3 / 2) + math.log(3)) / 9
print("count-table loss from unit 5:", round(floor, 4))
W2 = torch.zeros(V, V, requires_grad=True)
for _ in range(2):
    F.cross_entropy(W2[x], y).backward()
print("two backward calls, no zero_grad:", round(W2.grad[h, e].item(), 4))
```

- `data` holds the ten ids as a tensor. `x = data[:-1]` is everything but the last id (the nine inputs). `y = data[1:]` is everything but the first (the nine targets). This is the shift of unit 4A.3 applied to the whole text.
- `h, e = stoi["h"], stoi["e"]` stores the ids 2 and 1, so `W[h, e]` is the weight we watch.
- `W = torch.zeros(V, V, requires_grad=True)` makes the 5 by 5 table of zeros. `requires_grad=True` tells PyTorch to record the operations on `W` so that gradients can be computed for it ([`torch.tensor`](https://docs.pytorch.org/docs/stable/generated/torch.tensor.html) [from docs]).
- `optimizer = torch.optim.SGD([W], lr=1.0)` makes an optimizer for the list of weights `[W]` with learning rate 1.0. SGD stands for stochastic gradient descent. With its default settings (no momentum, no weight decay) its rule is "new weight = old weight − learning rate × gradient" ([`torch.optim.SGD`](https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html) [from docs]).
- **Forward.** `logits = W[x]` picks row `x[i]` of the table for each of the nine inputs. The shape is (9, 5).
- **Loss.** `loss = F.cross_entropy(logits, y)` is the mean cross-entropy over the nine positions (unit 4A.7).
- **Zero the gradients.** `optimizer.zero_grad()` resets the stored gradients of the weights ([`Optimizer.zero_grad`](https://docs.pytorch.org/docs/stable/generated/torch.optim.Optimizer.zero_grad.html) [from docs]). On the first step there is nothing to erase; the line is there because the order never changes.
- **Backward.** `loss.backward()` computes the gradient of the loss for every weight and stores it in `W.grad`. It adds to whatever is already stored there ([`Tensor.backward`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.backward.html) [from docs]), which is why the previous line exists.
- **Step.** `optimizer.step()` applies the update rule once to every weight ([`Optimizer.step`](https://docs.pytorch.org/docs/stable/generated/torch.optim.Optimizer.step.html) [from docs]).
- The loop `for step in range(2, 2001):` repeats the five lines for steps 2 to 2000 and prints at steps 10, 100 and 2000. The loss printed at a step is the loss *before* that step's update; the weight printed beside it is read after `optimizer.step()`, so it is the value *after* that update.
- `floor` recomputes the count-table loss of unit 4A.5: $(2\ln\frac32+\ln3)/9$.
- The last four lines make a fresh table `W2` and call `backward` twice without zeroing in between.

**Predict first.** Write the gradient and the new value of `W[h][e]`. Will the loss after one step be above or below 1.6094? What will the last line print? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/pretrain_steps.py --unit training-loop
```

```text
loss before: 1.6094
W[h][e] before: 0.0
gradient of W[h][e]: -0.1778
W[h][e] after: 0.1778
loss after 1 step: 1.4746
step   10: loss 0.8150   W[h][e] 1.3768
step  100: loss 0.2641   W[h][e] 3.6477
step 2000: loss 0.2144   W[h][e] 6.1555
count-table loss from unit 5: 0.2122
two backward calls, no zero_grad: -0.3556
```

The weight moved from 0 to 0.1778, as computed by hand, and the loss fell from 1.6094 to 1.4746 in one step. After 2000 steps the loss is 0.2144, just above 0.2122. The count table of unit 4A.5 is the best any bigram model can do on this text, so the trained table approaches its loss from above and cannot go below it. `W[h][e]` keeps growing (6.1555 at step 2000): to give e a probability of exactly 1 after h, the logit would have to be infinitely far above the others, so training keeps pushing it up by smaller and smaller amounts.

Why is the count table a floor? A bigram model must use the same probabilities every time it sees the same current character. In row `l`, two of the three targets are `l` and one is `o`. Giving extra probability to one takes it from the other. More generally, write $r_j$ for the observed fraction of follower $j$ in one row and $q_j$ for a proposed prediction. That row's mean loss is $-\sum_j r_j\ln q_j$. It equals $-\sum_j r_j\ln r_j+\sum_j r_j\ln(r_j/q_j)$. The second sum is called **KL divergence** and is nonnegative; it vanishes when $q=r$ ([Chapter 16 §16.6](16_probability_and_information_theory.md) proves this). Read the identity as "loss using my prediction equals loss using the observed shares plus a nonnegative penalty". Terms with $r_j=0$ contribute zero; assigning $q_j=0$ where $r_j>0$ gives infinite loss. Thus the count proportions minimize every observed row's loss, and their weighted average minimizes the loss on this training text. This is a training-text result, not a guarantee on new text.

**Common mistake.** Leaving out `optimizer.zero_grad()`. The last line shows the effect: two `backward` calls at unchanged weights without zeroing leave −0.3556 in `W2.grad`, twice the true gradient −0.1778, because the second result was added to the first ([`Tensor.backward`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.backward.html) [from docs]). Across real training steps, the weights and batches change. The added gradients can reinforce or cancel, so the stored gradient and update size can grow, shrink or oscillate. Each update then uses old contributions as well as the current batch's gradient. Check that `zero_grad` runs before each backward call; doubling is one possible symptom, not a required one.

**Check yourself.** Start again from all-zero weights. What is the gradient of `W[l][o]`, the logit for "o after l", and what is the weight after one step with learning rate 1.0? Use the nine inputs h, e, l, l, o, space, h, e, l and their targets e, l, l, o, space, h, e, l, l.

<details><summary>Worked solution: open after your attempt</summary>

Inputs equal to `l` are at positions 2, 3 and 8, with targets l, o and l. At each, the probability of o is 0.2. At position 3 the true token is o, so the contribution is $0.2-1=-0.8$. At positions 2 and 8 the true token is l, not o, so the contribution is the plain probability, $+0.2$ each. Sum: $-0.8+0.2+0.2=-0.4$. Divide by 9: $-0.4/9\approx-0.0444$. New weight: $0-1.0\times(-0.4/9)\approx+0.0444$ (four decimal places). It rises, but less than `W[h][e]` did, because two of the three positions pull it down: after l, the text usually continues with l. The same arithmetic for `W[l][l]` gives $(-0.8+0.2-0.8)/9\approx-0.1556$, so that weight rises to 0.1556.

</details>

Next: [4A.9 Train and validation splits](#u-splits).

<a id="u-splits"></a>
## 4A.9 Train and validation splits, and how to read two curves

> **Mental model:** The train loss tells you whether the model is learning *this* text. The validation loss tells you whether what it learned carries over to text it has never trained on. Read both, and read the gap.

**Plain words.** A **corpus** is the body of text used for training. Before training, we cut it in two. The **training split** (or train split) is the part the model learns from. The **validation split** is a part held back: the model is never updated on it. We measure the loss on both. A model that learned the patterns of the language does about as well on both. A model that memorised its training text does well only on that. **Underfitting** means the model has not captured learnable patterns well enough. High, similar losses can be a symptom, but they can also reflect failed optimization or uncertainty in the data. **Overfitting** means the model keeps getting better on the training text while getting worse on held-back text: the train loss falls, the validation loss rises, and the gap between them widens. The step with the lowest validation loss is the best point to stop.

**Say it aloud.** "Train loss one point seven, validation loss two point one: a gap of zero point four. Train is still falling, validation has just turned upward. From here on the model is memorising. I keep the weights from the step with the lowest validation loss."

**How to think.**

1. Was the split made before training, and is the validation text truly unseen? (A contiguous cut, not random characters from the same sentences.)
2. At step 0, are both losses near $\ln V$?
3. Are both falling? Then the model is still learning things that carry over.
4. Is the train loss falling while the validation loss is flat or rising? A sustained rise is evidence of overfitting; a short plateau alone needs more measurements.
5. Are both high and close, and no longer falling? Possible causes include underfitting, failed optimization, or uncertainty that the available context cannot resolve. The curves alone do not choose the remedy. For independent uniform characters, even the correct predictor has expected loss $\ln V$: there is no context pattern for a larger model to learn.
6. Which step has the lowest validation loss?

**Worked by hand.** The corpus of this unit is 987 characters: sixteen plain sentences about training a language model, stored in the script as `CORPUS`. Its vocabulary is 27 tokens: the space, the comma, the full stop and 24 lower-case letters. A split with validation fraction 0.2 keeps the first 80 % for training. The count is $\text{int}(0.8\times987)=\text{int}(789.6)=789$ characters, where "int" drops the part after the decimal point. The remaining $987-789=198$ characters are the validation split. With $T=16$ the training split has $789-16=773$ legal starts and the validation split has $198-16=182$ (unit 4A.4). The reference loss is $\ln27\approx3.296$.

Reading a row of the output is subtraction: at step 100 the train loss is 1.715 and the validation loss is 2.118, so the gap is $2.118-1.715=0.403$.

**Python, line by line.** Unit `splits`:

```python
import contextlib
import sys
sys.path.insert(0, "code/lab_gpt")
sys.path.insert(0, "code/nn")
import torch
import torch.nn.functional as F
from my_gpt import GPT, GPTConfig
from train_gpt import CharTokenizer, split_data, get_batch, estimate_loss
from pretrain_steps import CORPUS
print(len(CORPUS), "characters. The first 49:", repr(CORPUS[:49]))
tok = CharTokenizer(sorted(set(CORPUS)))
V = tok.vocab_size
train, val = split_data(tok.encode(CORPUS), val_fraction=0.2)
print("V =", V, "  train:", len(train), "  val:", len(val))
print("val text starts:", repr(tok.decode(val[:40].tolist())))
torch.set_num_threads(4)
torch.manual_seed(0)
model = GPT(GPTConfig(vocab_size=V, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=128, max_seq_len=32))
print("parameters:", model.num_params())
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
no_change = contextlib.nullcontext()
print("step  train  val    val - train")
for step in range(401):
    if step in (0, 25, 50, 100, 200, 300, 400):
        train_loss = estimate_loss(model, train, 16, 32, 8, no_change)
        val_loss = estimate_loss(model, val, 16, 32, 8, no_change)
        print(f"{step:>4}  {train_loss:.3f}  {val_loss:.3f}  {val_loss - train_loss:+.3f}")
    if step == 400:
        break
    x, y = get_batch(train, 16, 16)
    loss = F.cross_entropy(model(x).view(-1, V), y.view(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

- The imports bring in Chapter 19's model (`GPT`, `GPTConfig`), its tokenizer, `split_data`, `get_batch` and `estimate_loss`, and the corpus from this lesson's script.
- `tok = CharTokenizer(sorted(set(CORPUS)))` builds the vocabulary as in unit 4A.2. `V = tok.vocab_size` is 27.
- `split_data(tok.encode(CORPUS), val_fraction=0.2)` encodes the corpus and cuts it: the first 80 % is `train`, the last 20 % is `val`. The cut is contiguous. Chapter 19 gives the reason: random windows drawn from the same paragraph for both splits would leak training text into validation.
- `torch.set_num_threads(4)` fixes the number of processor threads PyTorch uses ([`torch.set_num_threads`](https://docs.pytorch.org/docs/stable/generated/torch.set_num_threads.html) [from docs]). The order in which threads add up numbers changes the last decimal places, and over hundreds of steps those differences grow. Fixing the thread count and the seed makes the run repeat exactly on this machine. PyTorch does not promise identical results on other machines or other versions ([`Reproducibility`](https://docs.pytorch.org/docs/stable/notes/randomness.html) [from docs]), so your third decimal place may differ.
- `torch.manual_seed(0)` fixes the starting weights and the windows drawn. `GPT(GPTConfig(...))` builds the model; `model.num_params()` counts its weights.
- `torch.optim.AdamW(model.parameters(), lr=3e-3)` is the optimizer Chapter 19 uses ([`torch.optim.AdamW`](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) [from docs]). It follows the same five-line loop as SGD but adapts the size of each weight's step; [Chapter 10](10_training_and_inference.md) explains how. `3e-3` means 0.003.
- `no_change = contextlib.nullcontext()` is a placeholder that `estimate_loss` needs on a CPU; it does nothing.
- Inside the loop, at seven chosen steps, `estimate_loss(model, data, 16, 32, 8, no_change)` measures the mean loss on 8 batches of 32 windows of length 16. It draws those windows with its own fixed seed, so the same windows are scored at every evaluation, and it computes no gradients. The line prints the two losses and their difference.
- `if step == 400: break` ends the loop after the final evaluation. Step 0 is measured before any update, and step 400 after exactly 400 updates; no extra batch is drawn after it.
- The last five lines are the training step of unit 4A.8, now on a random batch from `train` only: `get_batch(train, 16, 16)` draws 16 windows of length 16; `model(x)` is the forward pass with shape (16, 16, 27); `.view(-1, V)` flattens it to (256, 27); then loss, `zero_grad`, `backward`, `step`.

**Predict first.** Which of the two losses will be lower at step 400? At which printed step will the validation loss be lowest? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/pretrain_steps.py --unit splits
```

```text
987 characters. The first 49: 'a language model reads text one piece at a time. '
V = 27   train: 789   val: 198
val text starts: 'and the size of the model change. we hol'
parameters: 75776
step  train  val    val - train
   0  3.376  3.376  +0.000
  25  2.583  2.613  +0.030
  50  2.185  2.253  +0.068
 100  1.715  2.118  +0.403
 200  1.196  2.273  +1.077
 300  0.749  2.582  +1.833
 400  0.537  2.960  +2.423
```

![Train and validation loss for the tiny GPT, seed 0](figures/nn4a_curves.png)

*Figure: the seven rows above as two curves [run here]. The dotted line is ln 27. The dashed vertical line marks the lowest validation loss.*

Read the table from the top.

- **Step 0.** Both losses are 3.376, near $\ln27\approx3.296$. The check of unit 4A.6 passes.
- **Steps 25 and 50: underfitting.** Both losses are high (2.6, then 2.2) and close (gaps 0.030 and 0.068), and both are still falling. The model has not yet learned the training text. Stopping here leaves learning undone.
- **Step 100: the best point measured.** The validation loss is at its lowest, 2.118. The gap has opened to 0.403.
- **Steps 200 to 400: overfitting.** The train loss keeps falling, to 0.537. The validation loss rises, to 2.960, which is worse than at step 25. The gap reaches 2.423. The model is memorising its 789 training characters. It has 75,776 weights, about 96 for every training character.

One run with one seed is one observation. The 🔬 Do block near the top repeats this over five seeds; run it now.

**Common mistake.** Reporting the train loss as "the loss of the model". At step 400 that would be 0.537, which sounds excellent, while the loss on unseen text is 2.960. Catch it by never quoting a loss without saying which split it was measured on, and by keeping the weights from the step with the lowest validation loss (Chapter 19's script saves that checkpoint as `best.pt`). A second mistake is to choose the validation split by taking random characters or random windows from the whole text: neighbours of every validation character would then be in the training split, and the validation loss would look better than it should.

**Check yourself.** A run prints these rows. Name the regime at each row and say which step you would keep.

| step | train | val |
|---|---|---|
| 0 | 4.18 | 4.19 |
| 500 | 2.90 | 2.95 |
| 2000 | 1.80 | 2.10 |
| 4000 | 1.10 | 2.40 |

<details><summary>Worked solution: open after your attempt</summary>

Step 0: untrained; 4.18 is close to the uniform baseline for 65 tokens, but loss alone does not identify the vocabulary or certify the setup. Step 500: both losses have fallen and are close (gap 0.05). Later improvement shows that stopping here would leave learnable patterns uncaptured. Step 2000: the lowest validation loss in the table (2.10), with a gap of 0.30. Step 4000: overfitting; the train loss fell to 1.10 while the validation loss rose to 2.40, a gap of 1.30. Keep step 2000. With only four rows you cannot tell whether the true lowest point was between 500 and 4000 at some other step; measuring more often would answer that.

</details>

Next: [4A.10 Perplexity](#u-perplexity).

<a id="u-perplexity"></a>
## 4A.10 Perplexity is exp(loss)

> **Mental model:** Perplexity turns a loss back into a count of choices. "Perplexity 5" means: on average the model is as unsure as if it were choosing evenly among 5 tokens.

**Plain words.** A loss in nats is hard to picture. **Perplexity** is the same information in a form you can picture. It is $e$ raised to the loss: $\text{perplexity}=e^{\text{loss}}$, also written $\exp(\text{loss})$. Since a uniform guess over $V$ tokens has loss $\ln V$, its perplexity is $e^{\ln V}=V$. So perplexity answers: "this model's average uncertainty equals an even choice among how many tokens?" Lower is better. The lowest possible value is 1 (loss 0: certain and right every time). With near-uniform initial logits, an untrained model has perplexity near $V$. [Math 4A unit 27](00_math_foundations_4a_chance_to_cross_entropy.md#u-perplexity) introduces the same quantity from the side of probability.

**Say it aloud.** "The validation loss is two point one two nats per character. Perplexity is e to the two point one two, about eight point three. On held-back text the model is as uncertain as an even choice among about eight characters, out of twenty-seven." Say "perplexity five", not "five percent" and not "five nats".

**How to think.**

1. Is the loss a mean over tokens, in nats (natural logarithm)? If it was computed with $\log_2$, use $2^{\text{loss}}$ instead.
2. Compute $e^{\text{loss}}$.
3. Compare with $V$ (the uniform predictor's score) and with 1 (certain and correct on every scored target). Neither score alone measures what the model knows elsewhere.
4. Which split was the loss measured on? Perplexity inherits that.
5. What is one token here: a character, a subword, a word? Perplexities per character and per subword cannot be compared with each other.

**Worked by hand.** *What "perplexity 5" means.* A model that gives the true token probability $1/5$ at every position has loss $\ln 5\approx1.6094$ and perplexity $e^{\ln5}=5$ ($e^{1.6094}\approx5$ after rounding the loss to four decimal places). A model whose probabilities vary from position to position but whose mean loss is also $\ln5$ has perplexity 5 too: its *average* uncertainty equals that even five-way choice.

*An example with unequal probabilities.* Suppose a model gave the true token these probabilities at four positions: $1/2$, $1/4$, $1/8$, $1/8$. The four losses are $\ln2\approx0.6931$, $\ln4\approx1.3863$, $\ln8\approx2.0794$, $\ln8\approx2.0794$. Using the unrounded logarithms, their sum is $\ln512\approx6.2383$ and their mean is $(\ln512)/4\approx1.5596$ (four decimal places). The perplexity is $e^{1.5596}\approx4.757$.

A second route to the same number: multiply the four probabilities, $\frac12\times\frac14\times\frac18\times\frac18=\frac1{512}$. Take the fourth root, which is the **geometric mean**: $(1/512)^{1/4}\approx0.2102$. One over that is 4.757. So perplexity is one over the geometric mean of the probabilities given to the true tokens. This agrees with the textbook definition: "the inverse probability of the test set (one over the probability of the test set), normalized by the number of words (or tokens)" (source 10, Chapter 3).

*The numbers of this lesson.* The bigram table: $e^{0.2122}\approx1.236$. The tiny GPT at its best validation step: $e^{2.118}\approx8.3$. The uniform guess over 27 characters: 27. Chapter 19's model on the paper text reports best validation loss 2.277, perplexity 9.7.

**Python, line by line.** Unit `perplexity`:

```python
import math
for loss in [0.0, 0.2122, 0.6931, 1.6094, 2.118, 3.2958]:
    print(f"loss {loss:.4f} nats  ->  perplexity {math.exp(loss):.3f}")
print("ln 5 =", round(math.log(5), 4), "  exp(ln 5) =", round(math.exp(math.log(5)), 4))
given = [0.5, 0.25, 0.125, 0.125]
losses = []
for p in given:
    losses.append(-math.log(p))
mean_loss = sum(losses) / len(losses)
print("mean loss:", round(mean_loss, 4), "  perplexity:", round(math.exp(mean_loss), 4))
product = 1.0
for p in given:
    product = product * p
geometric_mean = product ** (1 / len(given))
print("geometric mean of the probabilities:", round(geometric_mean, 4), "  one over it:", round(1 / geometric_mean, 4))
wrong = sum(math.exp(one) for one in losses) / len(losses)
print("mean of the four separate perplexities (wrong):", round(wrong, 4))
```

- The first loop converts six losses. `math.exp(loss)` is $e^{\text{loss}}$ ([`math.exp`](https://docs.python.org/3/library/math.html#math.exp) [from docs]). The losses are 0, the bigram loss, $\ln 2$, $\ln 5$, the best validation loss of unit 4A.9 and $\ln 27$, each typed to four places.
- `math.exp(math.log(5))` shows that `exp` undoes `log`.
- `given` holds the four probabilities of the worked example. The loop appends $-\ln p$ for each to `losses`.
- `mean_loss = sum(losses) / len(losses)` is the mean; `math.exp(mean_loss)` is the perplexity.
- The next loop multiplies the four probabilities into `product`. `product ** (1 / len(given))` raises it to the power one quarter: the fourth root.
- `wrong` computes a perplexity for each position separately and averages those. It is printed to show that it is a different number.

**Predict first.** What perplexity belongs to loss 0.6931? What will the "wrong" line print? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/pretrain_steps.py --unit perplexity
```

```text
loss 0.0000 nats  ->  perplexity 1.000
loss 0.2122 nats  ->  perplexity 1.236
loss 0.6931 nats  ->  perplexity 2.000
loss 1.6094 nats  ->  perplexity 5.000
loss 2.1180 nats  ->  perplexity 8.314
loss 3.2958 nats  ->  perplexity 26.999
ln 5 = 1.6094   exp(ln 5) = 5.0
mean loss: 1.5596   perplexity: 4.7568
geometric mean of the probabilities: 0.2102   one over it: 4.7568
mean of the four separate perplexities (wrong): 5.5
```

The last value of the first block prints 26.999, not 27, because the loss was typed as 3.2958, which is $\ln 27$ rounded to four places.

**Common mistake.** Averaging perplexities instead of losses. The four positions have separate perplexities 2, 4, 8 and 8, whose ordinary mean is 5.5; the correct value is 4.757. Always average the token losses first and exponentiate once. Across batches, weight each batch's mean loss $L_i$ by its number of scored tokens $n_i$: $L=\sum_i n_iL_i/\sum_i n_i$, then perplexity is $\exp(L)$. Read it as "add each batch's total loss, divide by all scored tokens, then exponentiate". An ordinary mean of batch means works here because the evaluation batches have equal token counts. A second mistake is to compare perplexities measured on different kinds of token. Perplexity 8.3 per character and perplexity 20 per subword are not on the same scale, because a subword spans several characters.

**Check yourself.** A model has validation loss 1.386 nats per token on a vocabulary of 1000 tokens. What is its perplexity, and how do you say it in words? What was its perplexity before training?

<details><summary>Worked solution: open after your attempt</summary>

$e^{1.386}\approx4.0$, because $\ln4\approx1.386$. In words: "on held-back text the model is as uncertain as an even choice among 4 tokens, out of 1000". If its initial logits were near uniform, its starting loss would have been near $\ln1000\approx6.908$ and its perplexity near 1000. The stated final loss alone does not tell us its actual starting score.

</details>

Next: [4A.11 Sampling text](#u-sampling).

<a id="u-sampling"></a>
## 4A.11 Sampling text at checkpoints, and temperature

> **Mental model:** To write text, the model predicts, one token is drawn from the prediction, the token is appended, and the model predicts again. Temperature is a dial on the draw: low is cautious and repetitive, high is adventurous and error-prone.

**Plain words.** A **checkpoint** is a saved copy of all the weights at one moment of training. **Generating** text means using a trained model to write: give it a starting text called a **prompt**; the model produces probabilities for the next token; one token is drawn at random according to those probabilities (**sampling**, as in unit 4A.5); the token is appended; and the longer text becomes the new input. Repeat for as many tokens as you want. **Temperature** is a positive number that divides every logit before the softmax. Temperature 1 leaves the model's probabilities as they are. Below 1, large logits pull further ahead, so the likeliest tokens are chosen more often. Above 1, the probabilities move toward uniform. Temperature 0 is treated as a special case: always take the single likeliest token, which is called **greedy** decoding. [Math 4A unit 18](00_math_foundations_4a_chance_to_cross_entropy.md#u-temperature) works temperature by hand.

**Say it aloud.** "I sample from the checkpoint at step one hundred with temperature one half. The prompt is t, h, e, space. Each new character is drawn from the model's probabilities, sharpened by the temperature, and appended." Say "temperature zero point five", and "greedy" for temperature 0.

**How to think.**

1. Which checkpoint am I sampling from, and what were its train and validation losses?
2. What is the prompt, and is every character of it in the vocabulary?
3. What temperature? At 1 I see the model as it is. Below 1 I see its favourite continuations. Above 1 I see more of its mistakes.
4. Is the seed fixed, so that I can compare two checkpoints with the same random draws?
5. Do the samples improve in the order the loss improved: first letter frequencies, then letter pairs, then words?

**Worked by hand.** Temperature on two logits. Suppose the logits for two tokens are 2 and 0. At temperature 1: $e^2\approx7.389$ and $e^0=1$; the probabilities are $7.389/8.389\approx0.881$ and $0.119$. At temperature 0.5, divide the logits by 0.5, which doubles them: 4 and 0; $e^4\approx54.598$; the probabilities are $54.598/55.598\approx0.982$ and $0.018$. The favourite gained. At temperature 2, divide by 2: 1 and 0; $e^1\approx2.718$; the probabilities are $2.718/3.718\approx0.731$ and $0.269$. The two moved toward each other. As the temperature goes to 0 the favourite's probability goes to 1, which is why "temperature 0" means greedy.

**Python, line by line.** Unit `sampling`:

```python
import copy
import sys
sys.path.insert(0, "code/lab_gpt")
sys.path.insert(0, "code/nn")
import torch
import torch.nn.functional as F
from my_gpt import GPT, GPTConfig, generate
from train_gpt import CharTokenizer, split_data, get_batch
from pretrain_steps import CORPUS
tok = CharTokenizer(sorted(set(CORPUS)))
V = tok.vocab_size
train, val = split_data(tok.encode(CORPUS), val_fraction=0.2)
torch.set_num_threads(4)
torch.manual_seed(0)
model = GPT(GPTConfig(vocab_size=V, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=128, max_seq_len=32))
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
checkpoints = {}
for step in range(401):
    if step in (0, 25, 100, 400):
        checkpoints[step] = copy.deepcopy(model.state_dict())
    if step == 400:
        break
    x, y = get_batch(train, 16, 16)
    loss = F.cross_entropy(model(x).view(-1, V), y.view(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
prompt = torch.tensor([tok.encode("the ")])
for step in checkpoints:
    model.load_state_dict(checkpoints[step])
    torch.manual_seed(7)
    out = generate(model, prompt, max_new_tokens=50, temperature=1.0)
    print(f"step {step:>3}:", repr(tok.decode(out[0].tolist())))
model.load_state_dict(checkpoints[100])
for temperature in [0.0, 0.5, 1.0, 2.0]:
    torch.manual_seed(7)
    out = generate(model, prompt, max_new_tokens=50, temperature=temperature)
    print(f"temperature {temperature}:", repr(tok.decode(out[0].tolist())))
```

- Everything down to `optimizer = ...` is the setup of unit 4A.9: same corpus, same split, same seed, same model. The training loop is also the same, so this run passes through exactly the weights that unit 4A.9 measured.
- `checkpoints = {}` is a dictionary. At steps 0, 25, 100 and 400, `copy.deepcopy(model.state_dict())` stores an independent copy of all weights under the step number. `model.state_dict()` is PyTorch's table of a model's weights by name; `deepcopy` is needed because without it the stored entry keeps changing as training goes on (checked on this laptop; see the Sources section). Chapter 19 writes checkpoints to disk; here they stay in memory, so no file is written.
- `if step == 400: break` stops training as soon as checkpoint 400 is stored, before another batch or optimizer update.
- `prompt = torch.tensor([tok.encode("the ")])` encodes the four characters of the prompt as a batch with one row.
- `for step in checkpoints:` visits the saved steps in the order they were stored; a dictionary keeps insertion order ([`dict`](https://docs.python.org/3/library/stdtypes.html#mapping-types-dict-frozendict) [from docs]). `model.load_state_dict(checkpoints[step])` puts those weights back into the model.
- `torch.manual_seed(7)` resets the random draws before each sample, so all four checkpoints are given the same sequence of random numbers. Differences between the samples then come from the weights alone.
- `generate(model, prompt, max_new_tokens=50, temperature=1.0)` is Chapter 19's generator. It repeats 50 times: run the model, take the logits at the last position, divide by the temperature, apply softmax, draw one token with `torch.multinomial`, append it. `torch.multinomial` returns indices drawn according to the probabilities in its input ([`torch.multinomial`](https://docs.pytorch.org/docs/stable/generated/torch.multinomial.html) [from docs]).
- `tok.decode(out[0].tolist())` turns the 54 ids (4 of prompt, 50 new) back into text.
- The output can exceed `max_seq_len=32` because the generator keeps only a recent window as context. It stores attention keys and values in a **cache**, saved intermediate results used for the next prediction. When the window fills, it clears that cache and restarts from the last 16 tokens, half the context limit. Older characters stay in the returned text but no longer influence the next prediction. This reset comes from Chapter 19's `generate`; it does not make the model's context unlimited.
- The last loop reloads the step-100 checkpoint, the one with the lowest validation loss among the seven steps measured in unit 4A.9, and samples at four temperatures. (The true lowest point lies between measured steps: the notebook also measures step 150 and finds 2.110 there, a little below step 100's 2.118.) For temperature 0, Chapter 19's function takes the highest logit at each step instead of drawing.

**Predict first.** Which checkpoint will produce real words? What will temperature 0 look like? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/pretrain_steps.py --unit sampling
```

```text
step   0: 'the owsaxuuib vmklmvggnlwr ttohhhp rrdbyyzlglbfllaanyy'
step  25: 'the owsanueia gmslmvgtn wr ttohhhe rlnny zlgl f lainen'
step 100: 'the owsandein gmall gan ar ttellse rellat lolnealacny '
step 400: 'the model wit guses of ter moor charl chaines the mode'
temperature 0.0: 'the the the the the theat theace the teat t theace the'
temperature 0.5: 'the ows theiece thache larnode ace reace a alnf lach l'
temperature 1.0: 'the owsandein gmall gan ar ttellse rellat lolnealacny '
temperature 2.0: 'the owsanulia gmalmvht ler ttohhhe rhn,ytzlolnf lainy '
```

Read the four checkpoints against the losses of unit 4A.9.

- **Step 0** (validation loss 3.376, near $\ln 27$): characters drawn almost evenly, including x, z and b, which are rare in the corpus.
- **Step 25** (2.613): x, k, b and p have gone, and there are seven spaces among the new characters instead of three. The model is learning which characters are common.
- **Step 100** (2.118, the lowest): letter pairs and short fragments of the corpus appear: `and`, `all`, `ar`, `ell`, `at`.
- **Step 400** (train 0.537, validation 2.960): whole words from the training text: `the model`, `of`, `the mode`. This is the memorising model. Its samples look best because it is reciting the 789 characters it trained on. Its loss on unseen text is worse than at step 25 and at step 100. Samples that look good are not evidence that a model predicts unseen text well.

The first three samples begin `the ows` because all four were given the same random draws; where the probabilities differ enough, as at step 400, the drawn characters differ.

The temperature lines use the step-100 checkpoint. Temperature 0 falls into a loop, `the the the theat…`: the single likeliest continuation, repeated. Temperature 0.5 gives mostly common fragments. Temperature 1.0 is the same line as "step 100" above. Temperature 2.0 brings back rare characters and looks like an earlier checkpoint.

**Common mistake.** Judging a model by one sample at one temperature, or comparing two checkpoints with different random draws. One sample is one draw. Catch it by fixing the seed when comparing checkpoints, as the program does, by looking at several seeds, and by always reading samples next to the validation loss. A second mistake is to forget that a prompt must be encodable: a prompt containing a character outside the vocabulary fails with `KeyError` (unit 4A.2).

**Check yourself.** Two tokens have logits 3 and 1. Compute the probability of the first at temperature 1 and at temperature 2. Which temperature makes the model more likely to pick the second token?

<details><summary>Worked solution: open after your attempt</summary>

Temperature 1: $e^3\approx20.086$, $e^1\approx2.718$; first probability $20.086/22.804\approx0.881$. (It equals the worked example's value because only the difference between the logits, 2, matters.) Temperature 2: the logits become 1.5 and 0.5; $e^{1.5}\approx4.482$, $e^{0.5}\approx1.649$; first probability $4.482/6.131\approx0.731$. The second token has probability 0.119 at temperature 1 and 0.269 at temperature 2, so the higher temperature makes it more likely.

</details>

Next: [4A.12 What changes at scale](#u-scale).

<a id="u-scale"></a>
## 4A.12 What changes at scale

> **Mental model:** The loop does not change. Four numbers change: how much text, how many weights, how many tokens the model sees during training, and how much computing that costs.

**Plain words.** Everything in units 4A.1 to 4A.11 is also what a large language model does during pre-training: integer tokens, shifted targets, cross-entropy, the five-line loop. The GPT-2 paper describes its approach as language modelling, with the probability of a text written as a product of next-symbol probabilities (source 1, Section 2). What differs is size. Four quantities describe it. **Data**: how many tokens of text exist to train on. **Parameters**, written $N$: how many weights the model has. **Tokens seen**, written $D$: how many target tokens the model was scored on during training, which is steps × $B$ × $T$. **Compute**: how many arithmetic operations the training run cost, counted in floating-point operations, or FLOPs. A warning about the letter $N$: it has now had three meanings in this lesson. In unit 4A.4, $N$ was the number of tokens in the text. In unit 4A.7, PyTorch's documentation used $N$ for the number of positions scored, $B\times T$. In this unit, following the Chinchilla paper (source 3), $N$ is the number of *parameters* and $D$ is the number of training tokens. Papers reuse letters; say what $N$ counts each time you use it. This unit is arithmetic only. No large model is run here.

**Say it aloud.** "Our model has about seventy-six thousand parameters and saw about one hundred thousand tokens. GPT-3 has one hundred seventy-five billion parameters and was trained for three hundred billion tokens. Both ratios are a few million." For powers of ten: `1.75e+11` is read "one point seven five times ten to the eleventh", which is 175 billion.

**How to think.**

1. How many tokens did training see? Steps × $B$ × $T$.
2. How much training exposure is that relative to the corpus? Tokens seen ÷ tokens in the training text is the **equivalent number of passes**. Random windows overlap and are sampled with replacement, so windows can repeat or remain unseen. The ratio does not measure coverage or establish whether memorisation occurred.
3. How many parameters? What is tokens seen ÷ parameters?
4. Which numbers come from a paper, with a place I can point to, and which did I compute from them?

**Worked by hand.** *This lesson's model.* Tokens seen: $400\times16\times16=102{,}400$. The training split has 789 characters, so this is $102{,}400/789\approx129.8$ equivalent passes. It is not a count of completed traversals or of visits to every window. Unit 4A.9 supplies the observed evidence of overfitting: training loss falls while validation loss rises. Parameters: 75,776. Tokens seen per parameter: $102{,}400/75{,}776\approx1.35$.

*Numbers from the papers.* Each was confirmed in the paper on 2026-12-08.

| model | parameters | training tokens | other facts | source |
|---|---|---|---|---|
| GPT-2 (largest of four) | 1542 million | not stated in the paper | vocabulary 50,257; context 1024 tokens; four sizes: 117M, 345M, 762M, 1542M; training text WebText, "slightly over 8 million documents for a total of 40 GB of text" | source 1, Sections 2.1 and 2.3, Table 2 |
| GPT-3 | 175 billion | 300 billion ("All models were trained for a total of 300 billion tokens") | 96 layers; context 2048 tokens; largest dataset in the mix: Common Crawl, 410 billion tokens | source 2, abstract, Section 2.1, Tables 2.1 and 2.2 |
| Chinchilla | 70 billion | 1.4 trillion | compared with Gopher: 280 billion parameters, 300 billion tokens | source 3, Sections 1 and 4, Table 1 |

*Arithmetic from those numbers* (these ratios are computed here; the papers are not the source of the ratios themselves).

- GPT-3 parameters ÷ ours: $175\times10^9/75{,}776\approx2.31\times10^6$. About 2.3 million times more weights.
- GPT-3 tokens seen ÷ ours: $300\times10^9/102{,}400\approx2.93\times10^6$. About 2.9 million times more tokens.
- GPT-2's largest model ÷ ours: $1542\times10^6/75{,}776\approx20{,}300$.
- Tokens per parameter: GPT-3, $300/175\approx1.71$. Chinchilla, $1.4\times10^{12}/(70\times10^9)=20$.
- Exposure relative to the data: GPT-3's Table 2.2 lists Common Crawl at 410 billion tokens and 0.44 "epochs elapsed". Our model's exposure is about 130 equivalent passes. These ratios alone do not say how often each possible window was drawn.

*What the Chinchilla paper adds.* Its question is: for a fixed amount of compute, how should it be divided between a larger model and more training tokens? Its finding, in the paper's words: "for every doubling of model size the number of training tokens should also be doubled" (source 3, abstract). Chinchilla has $175/70=2.5$ times fewer parameters than GPT-3 and saw $1.4\times10^{12}/(300\times10^9)\approx4.67$ times more tokens.

*Compute.* The Chinchilla paper uses the approximation $\text{FLOPs}(N,D)\approx6ND$ and attributes it to Kaplan and others, 2020 (source 3, Section 3.3). Read it: "about six operations per parameter per training token". Applying it: GPT-3, $6\times175\times10^9\times300\times10^9=3.15\times10^{23}$. Chinchilla, $6\times70\times10^9\times1.4\times10^{12}=5.88\times10^{23}$. For this lesson's model the same formula gives $6\times75{,}776\times102{,}400\approx4.66\times10^{10}$; the formula was stated for large Transformers, so for a model this small treat the result as an order of magnitude only *(my estimate)*. The ratio is about $7\times10^{12}$: the GPT-3 run cost several trillion times the run of unit 4A.9.

**Python, line by line.** Unit `scale`:

```python
rows = [
    ("this lesson", 75_776, 400 * 16 * 16),
    ("GPT-3", 175e9, 300e9),
    ("Chinchilla", 70e9, 1.4e12),
]
print("tokens seen here = steps x B x T =", 400, "x", 16, "x", 16, "=", 400 * 16 * 16)
print("equivalent passes over the 789 training characters:", round(400 * 16 * 16 / 789, 1))
print(f"{'model':<12} {'parameters':>11} {'tokens seen':>12} {'tokens/param':>13} {'6 x N x D':>10}")
for name, params, tokens in rows:
    print(f"{name:<12} {params:>11.3g} {tokens:>12.3g} {tokens / params:>13.2f} {6 * params * tokens:>10.3g}")
print("GPT-3 parameters / ours:", f"{175e9 / 75_776:.3g}")
print("GPT-3 tokens seen / ours:", f"{300e9 / (400 * 16 * 16):.3g}")
print("GPT-2 largest / ours:", f"{1_542e6 / 75_776:.3g}")
print("Chinchilla has", 175e9 / 70e9, "times fewer parameters than GPT-3 and saw", round(1.4e12 / 300e9, 2), "times more tokens")
```

- `rows` is a list of three tuples: a name, a parameter count and a count of tokens seen. `75_776` is the number 75776; Python allows underscores in numbers as separators. `175e9` means $175\times10^9$.
- The first two print calls show this lesson's tokens seen and equivalent passes over the data.
- The header line and the loop print one row per model. `{params:>11.3g}` prints a number with three significant digits, right-aligned in 11 places; large values appear in the form `1.75e+11`. `tokens / params` is tokens per parameter. `6 * params * tokens` is the compute approximation.
- The last four lines print the ratios worked by hand.

**Predict first.** Which of the three models has the most tokens per parameter? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/pretrain_steps.py --unit scale
```

```text
tokens seen here = steps x B x T = 400 x 16 x 16 = 102400
equivalent passes over the 789 training characters: 129.8
model         parameters  tokens seen  tokens/param  6 x N x D
this lesson     7.58e+04     1.02e+05          1.35   4.66e+10
GPT-3           1.75e+11        3e+11          1.71   3.15e+23
Chinchilla         7e+10      1.4e+12         20.00   5.88e+23
GPT-3 parameters / ours: 2.31e+06
GPT-3 tokens seen / ours: 2.93e+06
GPT-2 largest / ours: 2.03e+04
Chinchilla has 2.5 times fewer parameters than GPT-3 and saw 4.67 times more tokens
```

**Common mistake.** Mixing up the three "token" numbers: tokens in the dataset, tokens seen during training, and tokens in one context window. For GPT-3 they are 410 billion for its largest dataset, 300 billion seen in total, and 2048 per window (source 2). Catch it by writing the unit after every number: "tokens available", "tokens seen", "tokens per window". A second mistake is to compare tokens across tokenizers without saying so: this lesson's tokens are characters, the papers' tokens are subword pieces, and one subword covers several characters. The ratios above compare counts of tokens, each in its own unit.

**Check yourself.** A run uses $B=32$, $T=128$ and 10,000 steps on a model with 10 million parameters and a training text of 50 million tokens. Compute tokens seen, equivalent passes over the data, tokens per parameter, and the $6ND$ estimate.

<details><summary>Worked solution: open after your attempt</summary>

Tokens seen: $10{,}000\times32\times128=40{,}960{,}000$, about 41 million. Equivalent passes: $40.96/50=0.8192\approx0.82$. This is less than one corpus-length of targets scored. It does not mean each token was seen once: random overlapping windows can repeat some targets and miss others. It also does not rule out memorisation. Tokens per parameter: $40.96\times10^6/10^7\approx4.1$. Compute: $6\times10^7\times4.096\times10^7\approx2.46\times10^{15}$ FLOPs.

</details>

Next: [4A.13 What pre-training does not give you](#u-limits).

<a id="u-limits"></a>
## 4A.13 What pre-training does not give you

> **Mental model:** A pre-trained model learns text continuation. That can include answering instructions and producing end tokens. The objective does not guarantee reliable, helpful or safe behaviour; post-training aims to improve those behaviours.

**Plain words.** The only thing pre-training rewards is giving high probability to the token that came next in the training text. A model trained this way is called a **base model**. Given a prompt, it writes a likely continuation. That can be an answer to an instruction if such patterns were learned from the data, but it can also be another question or more document text. Pre-training can also teach an **end token**, a special token marking a document or response boundary; GPT-3 used a document-ending token during training (source 2, Appendix B). A generator can stop when it sees such a token. Our toy vocabulary has no end token, and its generation loop has no early-stop condition. Its fixed output length is a property of this program. The next-token objective also does not guarantee safe or helpful output. **Post-training** means stages after pre-training that aim to improve these behaviours, such as fine-tuning on instructions with good answers and methods using human preferences. [Chapter 24](24_post_training.md) builds that pipeline.

Source 5 distinguishes predicting web text from following a user's request helpfully and safely. It also reports that "GPT-3 can perform these tasks but requires more careful prompting" (Section 4.3). The claim is about reliability, not an inability to follow any instruction.

**Say it aloud.** "A base model predicts a continuation. Its data can teach it to answer instructions and produce end tokens, but that does not guarantee dependable answers. Post-training aims to make helpful instruction following more reliable. Our toy generator always uses its full token budget because it has no stop condition."

**How to think.**

1. What was the model rewarded for during training? Only next-token probability on its training text.
2. Did any training example show "instruction, then a helpful answer, then stop"? If not, there is no reason to expect that behaviour.
3. When I prompt it, what would a document that begins with my prompt most likely contain next?
4. What can it not even read? Any token outside its vocabulary.
5. Which later stage could improve the behaviour, and what data would that stage need?

**Worked by hand.** Take the model of unit 4A.9 at step 100, the best checkpoint among that unit's measurements. Give it the prompt `tell me the rules of grammar. `. Trace the mechanism of unit 4A.11: encode the 30 characters; run the model; take the logits at the last position (after the final space); sample one character; append; repeat. The request is represented as context tokens, so responding appropriately would have to come from learned patterns. The words *rules*, *of* and *grammar* occur in its training text ("nobody tells the model the rules of spelling or grammar"), but that sentence does not teach an answer to this request. How many characters will this program produce? Exactly as many as `max_new_tokens` says. Its vocabulary has 27 tokens (space, comma, full stop, 24 letters), and none means "end". Its loop never checks for an ending. Even `stop. ` is four letters, a full stop and a space, continued like any other text.

**Python, line by line.** Unit `limits`:

```python
import sys
sys.path.insert(0, "code/lab_gpt")
sys.path.insert(0, "code/nn")
import torch
from my_gpt import generate
from pretrain_steps import train_tiny_gpt
model, tok = train_tiny_gpt(seed=0, steps=100)
for prompt in ["tell me the rules of grammar. ", "what is the loss. ", "stop. "]:
    torch.manual_seed(7)
    ids = torch.tensor([tok.encode(prompt)])
    out = generate(model, ids, max_new_tokens=45, temperature=0.5)
    reply = tok.decode(out[0].tolist())[len(prompt):]
    print(repr(prompt), "->", repr(reply), " new characters:", len(reply))
print("is '?' in the vocabulary?", "?" in tok.stoi)
try:
    tok.encode("why?")
except KeyError as error:
    print("KeyError:", error)
```

- `train_tiny_gpt(seed=0, steps=100)` is the training loop of units 4A.9 and 4A.11, packed into one function in this lesson's script. It applies 100 updates and returns the model and its tokenizer: the same weights unit 4A.11 stored as checkpoint 100.
- The loop tries three prompts: an instruction, a question (written with a full stop, because this vocabulary has no question mark) and the word stop.
- `torch.manual_seed(7)` fixes the draws. `tok.encode(prompt)` turns the prompt into ids; the outer brackets make a batch of one row.
- `generate(model, ids, max_new_tokens=45, temperature=0.5)` writes 45 more characters at a cautious temperature.
- `tok.decode(out[0].tolist())[len(prompt):]` decodes everything and slices off the prompt, leaving only the new characters. `len(reply)` counts them.
- `"?" in tok.stoi` asks whether the question mark is a key of the tokenizer's dictionary. The `try:` block encodes `why?` to show the error.

**Predict first.** Will any of the three replies answer its prompt? How many new characters will each have? Then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/pretrain_steps.py --unit limits
```

```text
'tell me the rules of grammar. ' -> 'ows theiacthellll at a the ace reach t ghathe'  new characters: 45
'what is the loss. ' -> 'oworndsin thalls theards on learrnsy thel f l'  new characters: 45
'stop. ' -> 'ows the a thele gunearnode ace rellat lalllle'  new characters: 45
is '?' in the vocabulary? False
KeyError: '?'
```

None of the replies responds to its prompt. Each is a continuation in the style of the corpus: fragments such as `the`, `at a`, `reach`, `on`. Each has exactly 45 new characters, including the reply to `stop. `. The question mark cannot even be encoded.

Be careful about what this run shows. This model was trained on 789 characters and failed on these three prompts. That does not establish what every base model can do, or what this model could learn from different training. Its output length is forced by the generator. Source 5 reports more reliable instruction following after post-training while acknowledging base-model capabilities. [Chapter 24](24_post_training.md) gives a separate sorting experiment; judge each claim by its own prompts, model and measurements.

**Common mistake.** Concluding that a base model that fails to follow one instruction "does not know" the answer. Capability and reliable instruction following are different things. Post-training can build on existing capabilities and can also teach new information; neither stage guarantees every answer. Ask two separate questions: "can the model produce this answer in an appropriate context?" and "does it answer this request reliably?"

**Check yourself.** A base model was pre-trained on a large collection of web pages. You prompt it with `What is the capital of France?`. Name two continuations that are plausible for a text predictor, other than a single correct answer followed by a stop. Which stage of training would make "answer once, then stop" the likely behaviour, and what kind of data does that stage need?

<details><summary>Worked solution: open after your attempt</summary>

Plausible continuations include more quiz questions ("What is the capital of Spain? What is the capital of Italy?"), or an answer followed by a page heading or forum reply. A concise correct answer is also possible. Post-training aims to make the requested behaviour more reliable: supervised fine-tuning can use instruction, answer and end-marker examples, and preference training can favour better answers (source 5). An end marker can already have been learned during pre-training; the generator must also implement stopping on it. [Chapter 24](24_post_training.md) builds a post-training pipeline.

</details>

Next: [how to say what pre-training is](#say-it).

<a id="say-it"></a>
## How to say what pre-training is

Rehearse these aloud until you can say them without the page. Each sentence maps to one unit, so if a sentence feels shaky, you know which unit to reread.

**The ten-second version.**

"Pre-training teaches a model to predict the next token of text. The text itself supplies the answers, so no labels are needed."

**The one-minute version.**

"First the text is turned into integers: each token gets an id from a vocabulary of size V. Then the text is cut into windows. The input is a window of T tokens, and the target is the same window shifted by one, so every position has a correct next token. A batch holds B such windows. The model outputs V logits at every position; softmax turns them into probabilities; the loss is cross-entropy, the average over all B times T positions of minus the log of the probability given to the true next token. An untrained model scores about l-n of V. Each training step runs forward, computes the loss, zeroes the gradients, runs backward, and steps the optimizer, which moves every weight slightly in the direction that lowers the loss. We hold back a validation split and watch both losses: both falling is learning, train falling while validation rises is overfitting. Perplexity is e to the loss: the effective number of equally likely choices."

**The two caveats, said plainly.**

"The loop is the same at every size; what changes is the amount of text, the number of parameters and the compute. Pre-training learns text continuation, which can include answers and endings. It does not guarantee reliable, helpful or safe instruction following; post-training aims to improve that."

**Three questions someone will ask, with answers to practise.**

- *"Why is it called self-supervised?"* "Because the targets are made from the input itself, by shifting it one token. Nobody writes labels."
- *"Your loss is 2.1. Is that good?"* "It depends on the vocabulary, split and starting loss. With V equal to 27 an even guess is 3.3, so 2.1 beats uniform; a fall from the initial loss on the same evaluation is evidence of learning. As perplexity it is about 8 choices instead of 27. And I would say which split: that number is validation."
- *"The samples look good. Is the model good?"* "Not necessarily. My best-looking sample came from the overfitted step-400 checkpoint, whose validation loss was worse than at steps 25 and 100. I read samples next to the validation loss."

<a id="act"></a>
## 📓 Act: record what you measured and what you can explain

Write a log entry in `work/day0/nn_foundations_4a_pretraining_one_idea_at_a_time/log.md`, using the [research log format](../code/research/research_log_template.md). Record:

- **Date** and **question**: the Do block's question, in your own words.
- **Prediction**: the hypothesis you chose, the step of lowest validation loss, and the validation loss at step 400, exactly as you wrote them before running.
- **Result**: for each seed, the step of lowest validation loss and its rise to step 400; separately, each paired change from step 100 to step 400 and the mean, smallest and largest of those changes. Also report the endpoint spread at step 400 without using it as a cutoff for a rise.
- **Prediction score**: write `Prediction score: hit`, `near` or `miss`. For the reference result, hit means you chose H2, placed the lowest validation loss at step 50 or 100, and predicted the mean step-400 loss with absolute error no greater than 0.5. Near means you chose H2 but missed either numerical condition. Miss means you chose H1 or H3. If your measurements support a different hypothesis, score against your observed curve and record that difference from the reference.
- **Surprise**: one sentence on anything you did not expect, such as the validation loss at step 400 being worse than at step 25.
- **Next**: one experiment you would run next, with the one thing you would change.

Then say aloud, and write in `work/day0/nn_foundations_4a_pretraining_one_idea_at_a_time/abstract.md`, the one-minute version from the section above in your own words, followed by three sentences that use this lesson's terms precisely: one about a loss (name the split and the unit), one about perplexity (name what one token is), and one about what a base model does with an instruction.

**Done when** this prints PASS (it fails until you have run the experiment and scored your prediction):

```bash
test -s work/day0/nn_foundations_4a_pretraining_one_idea_at_a_time/loss_curves.txt && grep -Eiq 'prediction score.*(hit|near|miss)' work/day0/nn_foundations_4a_pretraining_one_idea_at_a_time/log.md && echo "nn4a done-when: PASS"
```

**Submit for critique.** Render the fixed [critique prompt](../code/research/critique_prompt.md) with your files and paste it, with the [research rubric](../code/research/rubric.md), into Claude or Codex. Ask it to check, separately, whether your prediction was recorded before the result, whether your analysis reports paired changes and their spread separately from endpoint spread, and whether your three sentences use the terms correctly. Record what you accept, what you dispute with evidence, and your next step.

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/day0/nn_foundations_4a_pretraining_one_idea_at_a_time/log.md ABSTRACT=work/day0/nn_foundations_4a_pretraining_one_idea_at_a_time/abstract.md RAW=work/day0/nn_foundations_4a_pretraining_one_idea_at_a_time/loss_curves.txt RESULTS=work/day0/nn_foundations_4a_pretraining_one_idea_at_a_time/loss_curves.txt > work/day0/nn_foundations_4a_pretraining_one_idea_at_a_time/critique_prompt.txt
```

Open questions this lesson leaves:

- How does a model use the *whole* context, not only the last token? Chapter 19 builds attention, the causal mask and the rest of the model in its Steps 1 to 7: [Chapter 19](19_build_a_modern_gpt.md).
- Why does AdamW take different step sizes for different weights, and why does the learning rate warm up and decay? [Chapter 10](10_training_and_inference.md) and Chapter 19 Step 9.
- What changes when tokens are subword pieces instead of characters? [Chapter 14](14_tokenization_from_scratch.md).
- How is a base model turned into one that follows instructions? [Chapter 24](24_post_training.md).

<a id="check"></a>
## ✅ Check yourself

These questions mix the units. Answer each on paper before opening its solution.

1. The text is `go go go` (8 characters). Give $V$, the ids, and `x` and `y` for the window with $T=3$ starting at position 2.
2. For the same text with $T=3$: which starts are legal, and what do you pass to `torch.randint`?
3. In `go go go`, what does a bigram count table give for $P(\text{next}\mid\text{o})$? What is the loss contribution of each pair that starts with `o`?
4. A model with $V=50$ prints a loss of 3.91 at step 0 and 6.2 at step 100. What do you say about each?
5. A batch has $B=4$, $T=8$. How many single-position losses are averaged? What shape do the logits have before and after flattening, if $V=50$?
6. In the five-line training step, what goes wrong if `optimizer.step()` is placed before `loss.backward()`?
7. Train loss 0.4, validation loss 3.1, $V=27$. Give both perplexities and name the regime.

<details><summary>Worked solutions: open after your attempts</summary>

1. Distinct characters: g, o, space. Sorted: space, g, o. $V=3$; ids space→0, g→1, o→2. The text encodes to `[1, 2, 0, 1, 2, 0, 1, 2]`. `x = data[2:5] = [0, 1, 2]` (space, g, o). `y = data[3:6] = [1, 2, 0]` (g, o, space).
2. $N=8$, $T=3$. Legal starts are 0 to $N-T-1=4$; there are $N-T=5$. Pass 5 to `torch.randint`. Start 5 would need a target at position 8, which does not exist.
3. `o` is at positions 1, 4 and 7. Position 7 is last. Its followers are space (position 2) and space (position 5). So $P(\text{space}\mid\text{o})=2/2=1$ and each o→space pair contributes $\ln(1/1)=0$.
4. $\ln 50\approx3.912$, so 3.91 at step 0 is the expected starting loss. 6.2 at step 100 is far above 3.91: the model is now worse than an even guess, so training has gone wrong (for example a learning rate that is too large, or gradients accumulating because `zero_grad` is missing).
5. $B\times T=32$ single-position losses. Logits: $(4, 8, 50)$ before, $(32, 50)$ after `.view(-1, 50)`. Targets: $(4, 8)$ before, $(32)$ after.
6. Write the new order out: forward, loss, `zero_grad`, `step`, `backward`. Follow one gradient through it. `backward` stores the gradients at the end of a pass. The next pass runs `zero_grad` *before* `step`, so the stored gradients are erased before the optimizer ever reads them, and `step` finds nothing to apply (on the very first pass there is nothing stored yet either). The weights never change and the loss never moves: on the model of unit 4A.8 it is still 1.6094 after 50 passes. If the lines were instead ordered forward, loss, `step`, `zero_grad`, `backward`, the step would use the gradients computed on the *previous* pass: training still works, but every update is one batch out of date (0.3216 after 50 passes on the same model, where the batch never changes). Both orders were run for this answer (`runs/review_20261208/review-new4/check_pretrain.txt`). The order forward, loss, zero_grad, backward, step makes each update use the gradients of the batch just scored.
7. Train perplexity $e^{0.4}\approx1.49$; validation perplexity $e^{3.1}\approx22.2$. An even guess over 27 tokens has perplexity 27, so on unseen text this model is barely better than knowing nothing, while on its training text it is almost certain. That is strong overfitting. Go back to the checkpoint with the lowest validation loss.

</details>

<a id="sources"></a>
## Sources

The original citation checks are recorded in `runs/nn_pretrain_steps_20261208/sources_checked.md`. Sources 2 and 5 were reopened on 2026-12-08 for this repair; the supporting excerpts are in `runs/nn_pretrain_steps_20261208/outside_review_20261208/sources_checked.md`.

### Primary sources

Original papers:

1. Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever. "Language Models are Unsupervised Multitask Learners." OpenAI technical report, 2019. <https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf>. The GPT-2 paper. The PDF prints no date; 2019 is its creation date. Used in 4A.6 (vocabulary 50,257) and 4A.12 (model sizes, context, WebText, the language-modelling objective).
2. Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared Kaplan, Prafulla Dhariwal and others. "Language Models are Few-Shot Learners." arXiv:2005.14165, 2020. <https://arxiv.org/abs/2005.14165>. The GPT-3 paper. Used in 4A.12 (175 billion parameters, 96 layers, context 2048, 300 billion training tokens, the dataset table) and 4A.13 (document-ending tokens, Appendix B).
3. Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford and others. "Training Compute-Optimal Large Language Models." arXiv:2203.15556, 2022. <https://arxiv.org/abs/2203.15556>. The Chinchilla paper. Used in 4A.12 (70 billion parameters, 1.4 trillion tokens, Gopher, the doubling sentence, the approximation FLOPs ≈ 6ND).
4. Alec Radford, Karthik Narasimhan, Tim Salimans, Ilya Sutskever. "Improving Language Understanding by Generative Pre-Training." OpenAI, 2018. <https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf>. The GPT paper. The PDF prints no date; 2018 is its creation date. Used in the introduction (the two-stage procedure).
5. Long Ouyang, Jeff Wu, Xu Jiang, Diogo Almeida, Carroll L. Wainwright, Pamela Mishkin and others. "Training language models to follow instructions with human feedback." arXiv:2203.02155, 2022. <https://arxiv.org/abs/2203.02155>. Used in 4A.13 (instruction-following reliability and the capabilities of base GPT-3, Sections 1 and 4.3).
6. Yoshua Bengio, Réjean Ducharme, Pascal Vincent, Christian Jauvin. "A Neural Probabilistic Language Model." Journal of Machine Learning Research 3:1137–1155, 2003. <https://www.jmlr.org/papers/v3/bengio03a.html>. Used in the introduction (neural next-word prediction).
7. Claude E. Shannon. "A Mathematical Theory of Communication." Bell System Technical Journal 27:379–423 and 623–656, 1948; reprint with corrections at <https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf>. Used in the introduction and behind 4A.5 (approximations to English from letter and digram frequencies, Section 3).

Official documentation (Python 3 and PyTorch stable, which was version 2.15 on the day of access):

8. Python Software Foundation. The Python Standard Library. <https://docs.python.org/3/library/>. Pages used: [Built-in Functions](https://docs.python.org/3/library/functions.html) (`len`, `sorted`, `enumerate`; 4A.1, 4A.2), [Built-in Types](https://docs.python.org/3/library/stdtypes.html) (ranges, slices, sets, `str.join`, dictionaries; 4A.1 to 4A.4, 4A.11), [math](https://docs.python.org/3/library/math.html) (`math.log`, `math.exp`; 4A.5, 4A.7, 4A.10), [random](https://docs.python.org/3/library/random.html) (`random.seed`, `random.choices`; 4A.5).
9. The PyTorch Foundation. PyTorch documentation. <https://docs.pytorch.org/docs/stable/>. Pages used: [torch.nn.functional.cross_entropy](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html) and [torch.nn.CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) (4A.6, 4A.7), [torch.randint](https://docs.pytorch.org/docs/stable/generated/torch.randint.html) and [torch.stack](https://docs.pytorch.org/docs/stable/generated/torch.stack.html) (4A.4), [torch.Tensor.backward](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.backward.html), [Optimizer.zero_grad](https://docs.pytorch.org/docs/stable/generated/torch.optim.Optimizer.zero_grad.html), [Optimizer.step](https://docs.pytorch.org/docs/stable/generated/torch.optim.Optimizer.step.html) and [torch.optim.SGD](https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html) (4A.8), [torch.optim.AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html), [torch.set_num_threads](https://docs.pytorch.org/docs/stable/generated/torch.set_num_threads.html) and [Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html) (4A.9), [torch.multinomial](https://docs.pytorch.org/docs/stable/generated/torch.multinomial.html) (4A.11), and the pages for `torch.tensor`, `torch.zeros`, `Tensor.view`, `Tensor.item`, `torch.manual_seed` and `Generator.manual_seed` linked where they are used.

### Secondary sources to expand with

10. Daniel Jurafsky and James H. Martin. *Speech and Language Processing*, 3rd edition draft (online manuscript released August 19, 2026). Chapter 3, "N-gram Language Models": <https://web.stanford.edu/~jurafsky/slp3/3.pdf>. Adds the full treatment of count-based models, smoothing for pairs never seen, and perplexity; quoted in 4A.10.
11. Ian Goodfellow, Yoshua Bengio, Aaron Courville. *Deep Learning*. MIT Press, 2016. <https://www.deeplearningbook.org/>. Adds the general theory of training and validation error, underfitting and overfitting, and of gradient-based optimisation.
12. Andrej Karpathy. "Neural Networks: Zero to Hero" (video course). <https://karpathy.ai/zero-to-hero.html>. Adds a spoken, typed-live build of a bigram model and then a GPT; its companion code is nanoGPT, <https://github.com/karpathy/nanoGPT>.
13. In this program: [Math 4A](00_math_foundations_4a_chance_to_cross_entropy.md) (probability to cross-entropy by counting), [Chapter 10](10_training_and_inference.md) (loss, optimizer and schedule, formally), [Chapter 19](19_build_a_modern_gpt.md) (the full model and training script) and [Chapter 24](24_post_training.md) (post-training).

### Unverified claims

- The publication years of sources 1 and 4 rest on the PDFs' creation dates; neither PDF prints a date.
- The description of the usual causes of a step-0 loss far above ln V (unit 4A.6) and the use of 6ND for a model as small as this lesson's (unit 4A.12) are marked *(my estimate)* and have no cited source.
- The sentence in unit 4A.9 that different thread counts change the last decimal places was observed on this laptop (the run with one thread differed from the run with four from step 200 onward; see `NOTES.md` in the evidence folder). The PyTorch page cited there states only that results are not guaranteed to be reproducible across releases and platforms.
- The statements about `model.state_dict()`, `load_state_dict` and `copy.deepcopy` in unit 4A.11 were checked by running code on this laptop (a stored entry changed after one optimizer step when it was not deep-copied), not against a documentation page.
- Source 11 was opened at its home page only; no page of the book is quoted.

## Return routes

Continue with [Chapter 19: build a modern GPT](19_build_a_modern_gpt.md). Its Step 8 is units 4A.2 to 4A.4 at full size; its Step 9 is units 4A.8 and 4A.9 with a learning-rate schedule, gradient clipping and checkpoints on disk; its Step 7 is unit 4A.11 with top-k and top-p added. If a unit here felt fast, go back first: [Math 4A](00_math_foundations_4a_chance_to_cross_entropy.md) for probability, logarithms and cross-entropy, [Math 3A](00_math_foundations_3a_change_to_gradient.md) for gradients, and [NN 1A](00_nn_foundations_1a_prediction_and_update.md) for what a weight and an update are.

Next: [Chapter 19: build a modern GPT from scratch →](19_build_a_modern_gpt.md)
