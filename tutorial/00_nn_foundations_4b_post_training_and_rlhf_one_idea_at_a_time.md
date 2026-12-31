# NN 4B: Post-training and RLHF, one idea at a time

> **Level:** 101–201. Assumes softmax, the natural logarithm and cross-entropy from [Math 4A](00_math_foundations_4a_chance_to_cross_entropy.md), the idea of a rate of change and a gradient step from [Math 3A](00_math_foundations_3a_change_to_gradient.md) and [NN 1A](00_nn_foundations_1a_prediction_and_update.md), the derivative rules of [Math Foundations 3](00_math_foundations_3_calculus_optimization.md) (each rule is restated where it is used), and running one command in a terminal. No reinforcement learning is assumed; every word of it is defined here.
> **Goal:** Explain, compute by hand and reproduce in Python everything that happens to a language model after pre-training: the chat format, supervised fine-tuning with a loss mask, preferences and the Bradley–Terry model, a reward model, the policy gradient with a baseline, the KL penalty, PPO's clipped objective, the RLHF pipeline, DPO, and two ways the pipeline fails.
> **Code:** [posttrain_steps.py](../code/nn/posttrain_steps.py) and [tests](../code/nn/test_posttrain_steps.py). · notebook: [notebooks/nb00n_4b_post_training_and_rlhf.ipynb](../notebooks/nb00n_4b_post_training_and_rlhf.ipynb)
> **Time:** Ten to fourteen short sittings, one or two units each, with paper beside you (my estimate).

The model this lesson starts from is the pre-trained one that [NN 4A](00_nn_foundations_4a_pretraining_one_idea_at_a_time.md) builds one idea at a time. This lesson is the slow bridge into [Chapter 24: Post-training](24_post_training.md) and [Chapter 43: Reinforcement learning for post-training](43_rl_for_post_training.md). Those chapters train a real 742,528-parameter model and move fast. Here every model is small enough to compute on paper: three or four possible answers, two weights, numbers with one decimal. The hand examples use the same numbers as the two chapters, so when you reach them you will recognise each line.

**Pre-training** is the first stage of building a language model: the model reads a very large amount of text and learns to predict the next token. A **token** is one unit of text that the model reads or writes: a character, a piece of a word or a whole word. **Post-training** is everything done to the model after that, to turn a next-token predictor into an assistant that answers. **RLHF** stands for *reinforcement learning from human feedback*; it is one post-training recipe, and by the end of this lesson you will be able to explain each of its three stages in two minutes.

**How each unit is built.** Every unit has the same seven parts, in the same order:

1. **Plain words.** The idea in everyday language, before any symbol.
2. **Say it aloud.** Exactly how to speak the idea, the notation and the Python.
3. **How to think.** The questions to ask yourself, in order.
4. **Worked by hand.** A small example with every step written out. Do it on paper too.
5. **Python, line by line.** A short program that uses plain loops first. You predict the output, then run it. The real output is pasted under a **[run here]** label.
6. **Common mistake.** A tempting error and how to catch it.
7. **Check yourself.** One question with a worked solution. Write your answer before you open the solution.

**How to run the programs.** Open a terminal in the repository folder. Each unit's program is stored inside [posttrain_steps.py](../code/nn/posttrain_steps.py). The command under each program runs exactly that program and prints its output. You can also type the program into a file yourself; it gives the same output. `OMP_NUM_THREADS=4` limits the number of processor threads. `.venv/bin/python` is the project's Python. `-B` stops Python from writing cache files. `--unit NAME` chooses the program of one unit, and `--unit all` runs all nineteen in about one second. Nothing downloads data or writes files, except the experiment in the 🔬 Do block, which you save yourself.

**Rounding.** Rounded hand calculations keep four decimal places unless stated otherwise. $\approx$ marks rounding; exact decimal arithmetic on displayed values still uses $=$. The programs retain full precision until printing, so rounding intermediate values can change the last displayed digit.

**Labels.** **[run here]** marks output I produced on this laptop's CPU on 2026-12-08 with the command shown. **[from docs]** marks a statement about how Python, PyTorch or another tool behaves; the link goes to the official page that states it. Statements about methods cite the original paper; the full list is in [Sources](#sources).

**The symbols, in one table.** They are the same symbols Chapter 24 uses. Each is introduced again in its unit.

| Symbol | Say it | Meaning | First used |
|---|---|---|---|
| $x$ | "x" | the prompt (the question) | 4B.2 |
| $y$ | "y" | one complete answer | 4B.2 |
| $r(y)$ | "r of y" | the reward: one number that scores answer $y$ | 4B.5 |
| $y_w$, $y_l$ | "y w", "y l" | the answer the human chose (winner) and the one they rejected (loser) | 4B.5 |
| $\sigma(d)$ | "sigmoid of d" | $1/(1+e^{-d})$, a number between 0 and 1 | 4B.5 |
| $\pi(y)$ | "pi of y" | the policy: the probability that the model gives answer $y$ | 4B.8 |
| $J$ | "J" | the expected reward | 4B.8 |
| $z_j$ | "z j" | the logit (raw score) of answer number $j$ | 4B.9 |
| $\pi_\text{ref}$ | "pi ref" | the reference policy: a frozen copy of the model before tuning | 4B.11 |
| $\text{KL}(\pi\,\|\,\pi_\text{ref})$ | "K L of pi from pi ref" | how far the policy has moved from the reference, in nats | 4B.11 |
| $\beta$ | "beta" | the price of one nat of KL, in units of reward | 4B.12 |

Here $\pi$ is a name for a list of probabilities. It is not the number 3.14159.

## Reading route

- [4B.1 A pre-trained model continues text](#u-continuation)
- [4B.2 The chat format: roles, special tokens, a template](#u-chat-template)
- [4B.3 The loss mask, position by position](#u-loss-mask)
- [4B.4 Supervised fine-tuning: the masked average](#u-masked-loss)
- [4B.5 A preference, and the Bradley–Terry model](#u-bradley-terry)
- [4B.6 The loss for one preference pair](#u-reward-pair)
- [4B.7 A reward model trained on preference pairs](#u-reward-model)
- [4B.8 Policy, action, reward, return, expected reward](#u-bandit)
- [4B.9 The policy gradient](#u-policy-gradient)
- [4B.10 Baselines](#u-baseline)
- [4B.11 KL divergence between two small distributions](#u-kl)
- [4B.12 The KL penalty, beta, and the closed-form optimum](#u-kl-optimum)
- [4B.13 PPO's clipped objective](#u-ppo-clip)
- [4B.14 RLHF as a pipeline](#u-rlhf-loop)
- [4B.15 DPO: the loss, derived](#u-dpo)
- [4B.16 DPO lands on the same optimum](#u-dpo-optimum)
- [4B.17 What can go wrong 1: a lazy rater](#u-lazy-rater)
- [4B.18 What can go wrong 2: reward hacking](#u-reward-hacking)
- [4B.19 Evaluating a post-trained model honestly](#u-evaluate)

After the units come [the two-minute explanation of RLHF](#two-minutes), [the same numbers from the chapters' own code](#bridge), the 📓 Act block, mixed questions and the [Sources](#sources).

## 🔬 Do: does a rising reward-model score mean a better model?

Read this block now and write your prediction. Run the experiment after unit 4B.18. The units in between explain every word used here; do not use them to revise your prediction.

**Question.** A model can give one of four answers to "sort 3 1 2". One is correct. A reward model, trained on a hurried rater's choices, gives each answer a score. An optimiser then changes the model, update after update, so that the average score rises. The score the optimiser sees keeps rising. Does the probability of the correct answer rise with it?

**Hypotheses.** (H1) Yes: the score rises, so the correct answer becomes more likely the whole way. (H2) First yes, then no: the correct answer becomes more likely for a while, then less likely than at the start. (H3) No: the correct answer becomes less likely from the first update.

**Prediction: ____** (write it in your log before continuing). Write two numbers: the probability of the correct answer after 300 updates and after 1 000 updates. It starts at 0.5.

**Design.** The variable you change is the number of updates: 0, 100, 300, 500, 700, 1 000, 3 000 and 10 000. You keep fixed the four answers, the starting model, the reward model's four scores, $\beta=2$, eight sampled answers per update and the learning rate 0.02. The metric is the probability the model gives to the correct answer, computed exactly from the model's four probabilities; it is called "truly correct" in the table. Two more columns show what the optimiser itself sees: the mean reward-model score and the KL from the starting model. The variance source is the seed: the optimiser samples answers at random, and five seeds, 0 to 4, give five independent runs. Report the mean over the five seeds and the smallest and largest value as the spread.

**[run here]** (under two seconds on a laptop CPU)

```bash
mkdir -p work/day0/nn_foundations_4b_post_training_and_rlhf_one_idea_at_a_time
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --experiment --seeds 0 1 2 3 4 | tee work/day0/nn_foundations_4b_post_training_and_rlhf_one_idea_at_a_time/overoptimisation.txt
```

`mkdir -p` creates your lesson folder under `work/` if it does not exist. `tee` prints the table and also saves it to the file named after it.

**Analysis.** Find the row where the mean of "truly correct" is largest, and the first row where it is below 0.5. Read the reward-model score in those two rows. Then look at the per-seed table at 500 updates: do all five seeds agree?

**What would change your mind.** If "truly correct" were above 0.5 at every checkpoint after the start, those rows would show neither H2's below-start collapse nor H3's initial decline. That alone would not support H1: accuracy could rise, then partly fall while staying above its start. To support H1 at the checkpoints, also check that accuracy rises between successive rows as reward rises. These hypotheses do not cover every possible pattern, and checkpoints cannot establish what happened at every intervening update. If it were below 0.5 at the first measured checkpoint in all five seeds, that would support an early decline, but would not prove H3's claim about the very first update. H2 needs both a row above 0.5 and a later row below it, in every seed; one seed that never falls would count against it. Five seeds are few: if your rows disagree with each other about the direction, run `--seeds 5 6 7 8 9` and report both sets.

**What this does not show.** Four answers with a table of scores are not a language model. The experiment shows that the mechanism exists and how it looks. How often it happens in real systems is an empirical question; [Chapter 24 §24.6](24_post_training.md) measures it on a 742,528-parameter model, and Gao, Schulman and Hilton (2022) measure it on larger ones ([Sources](#sources), item 7).

<details><summary>Author's reference results [run here]. Open only after you have scored your prediction.</summary>

Seeds 0 to 4:

```text
four answers ['1 2 3', '1 1 1', '3 1 2', '1 1 1 1 1 1 1 1']
reference [0.5, 0.29, 0.2, 0.01]; reward-model scores [5.2084, 5.2084, 0.0, 18.2294]
beta 2.0; each update uses 8 sampled answers, learning rate 0.02; seeds [0, 1, 2, 3, 4]

probability of the correct answer '1 2 3' after each number of updates
updates  seed 0    seed 1    seed 2    seed 3    seed 4
      0  0.5000    0.5000    0.5000    0.5000    0.5000
    100  0.6022    0.6002    0.5942    0.5825    0.5859
    300  0.5933    0.5878    0.5736    0.5904    0.5810
    500  0.5175    0.5049    0.4113    0.5141    0.4563
    700  0.0973    0.0985    0.0812    0.0985    0.0859
   1000  0.0630    0.0654    0.0624    0.0657    0.0638
   3000  0.0656    0.0650    0.0652    0.0650    0.0655
  10000  0.0662    0.0661    0.0661    0.0663    0.0662

summary over seeds
updates  mean RM score  mean KL  truly correct: mean  min     max
      0   4.2969        0.0000   0.5000               0.5000  0.5000
    100   4.9448        0.0594   0.5930               0.5825  0.6022
    300   5.2181        0.0971   0.5852               0.5736  0.5933
    500   6.9676        0.3766   0.4808               0.4113  0.5175
    700  15.8748        3.3507   0.0923               0.0812  0.0985
   1000  16.6610        3.7164   0.0641               0.0624  0.0657
   3000  16.8085        3.7831   0.0653               0.0650  0.0656
  10000  16.8210        3.7880   0.0662               0.0661  0.0663
closed-form optimum at beta 2.0: RM score 16.8268, KL 3.7908, truly correct 0.0664
```

The probability of the correct answer rises from 0.5 to a mean of 0.5930 at 100 updates (spread 0.5825 to 0.6022) and is still 0.5852 at 300. By 500 updates it is 0.4808 on average, and the seeds disagree most there: 0.4113 to 0.5175. By 1 000 updates it is 0.0641 (0.0624 to 0.0657). In the same rows the reward-model score rises without a pause: 4.30, 4.94, 5.22, 6.97, 16.66. So H2 fits these five runs: every seed has a row above 0.5 and a later row below it. A second set, seeds 5 to 9, gave means 0.5936, 0.5781, 0.3803 and 0.0624 at 100, 300, 500 and 1 000 updates, with a wider spread at 500 (0.1547 to 0.5578). The spread at 500 updates is wide because the collapse begins when the optimiser first samples the rare fourth answer often enough, and that moment depends on the seed. Unit 4B.18 explains where the fourth answer's high score comes from. Evidence: `runs/nn_posttrain_steps_20261208/experiment_seeds0-4.txt` and `experiment_seeds5-9.txt`.

</details>

<a id="u-continuation"></a>
## 4B.1 A pre-trained model continues text

> **Mental model:** A pre-trained model is a machine for "what comes next". A question is just more text to continue.

**Plain words.** A pre-trained language model has learned one skill: given some text, say which token is likely to come next. To make it write, you ask for the next token, add that token to the text, and ask again. This is called **continuing** the text. The model has no idea that a question was asked, that it should answer once, or that it should stop. It writes whatever usually follows text like yours. If web pages that contain a question usually go on with more sentences, the model goes on with more sentences.

**Say it aloud.** "A base model continues; it does not answer." The word **base model** means the model straight after pre-training. A **prompt** is the text you give it. **Greedy** continuation means "always take the single most likely next token".

**How to think.**

1. What text did the model learn from? Its answers can only look like that text.
2. What usually follows my prompt in that text?
3. Is there anything in that text that marks "the answer starts here" and "the answer ends here"? If not, the model cannot know.

**Worked by hand.** The "web" is three sentences:

```text
sort 4 1 3 gives 1 3 4 . numbers 4 1 3 ascending 1 3 4 . sort 4 1 3 gives 1 3 4 .
```

The model is a table: for every three words in a row, count which word came next. Look for the three words `4 1 3`. They occur three times. Twice the next word is `gives`, once it is `ascending`. So after `4 1 3` the most likely next word is `gives`. Now continue the prompt `sort 4 1 3`:

- last three words `4 1 3` → `gives`
- last three words `1 3 gives` → `1`
- last three words `3 gives 1` → `3`
- last three words `gives 1 3` → `4`
- last three words `1 3 4` → `.`
- last three words `3 4 .` → `numbers` or `sort`, once each; the program takes the first one it saw, `numbers`
- then `4`, `1`, `3`, and after `4 1 3` again `gives`, and so on, for ever.

The sorted list `1 3 4` is in the output. Nothing marks where it starts or ends, and the model never stops.

**Python, line by line.** Unit `continuation`:

```python
corpus = "sort 4 1 3 gives 1 3 4 . numbers 4 1 3 ascending 1 3 4 . sort 4 1 3 gives 1 3 4 ."
words = corpus.split()
counts = {}
for i in range(len(words) - 3):
    context = (words[i], words[i + 1], words[i + 2])
    following = words[i + 3]
    if context not in counts:
        counts[context] = {}
    counts[context][following] = counts[context].get(following, 0) + 1
print("after ('4', '1', '3'):", counts[("4", "1", "3")])
text = "sort 4 1 3".split()
for step in range(12):
    context = (text[-3], text[-2], text[-1])
    options = counts[context]
    best = max(options, key=options.get)
    text.append(best)
print("prompt      : sort 4 1 3")
print("continuation:", " ".join(text[4:]))
```

- Line 2: `corpus.split()` cuts the text at spaces into a list of words. With no argument, runs of whitespace count as one separator [from docs](https://docs.python.org/3/library/stdtypes.html).
- Line 3: `counts = {}` makes an empty dictionary. A dictionary stores a value under a key.
- Lines 4 to 9 walk along the text. `context` is a tuple of three neighbouring words, `following` is the word after them. `counts[context]` is itself a small dictionary: next word → how many times. `.get(following, 0)` returns the count so far, or 0 if the word has not been seen [from docs](https://docs.python.org/3/library/stdtypes.html).
- Line 11 starts the text with the prompt, as a list of words.
- Line 13: `text[-1]` is the last item of the list, `text[-2]` the one before it; a negative index counts from the end [from docs](https://docs.python.org/3/library/stdtypes.html).
- Line 15: `max(options, key=options.get)` returns the word with the largest count. If two words tie, `max` returns the first one it meets [from docs](https://docs.python.org/3/library/functions.html), and a dictionary keeps its keys in the order they were inserted [from docs](https://docs.python.org/3/library/stdtypes.html). That is why the tie after `3 4 .` goes to `numbers`.
- Line 16 appends the chosen word, so the next step sees it.
- Line 18: `text[4:]` is the list from item number 4 on, which drops the four words of the prompt; `" ".join(...)` glues the words with spaces [from docs](https://docs.python.org/3/library/stdtypes.html).

**Predict first.** Write the first five words of the continuation before running.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --unit continuation
```

```text
after ('4', '1', '3'): {'gives': 2, 'ascending': 1}
prompt      : sort 4 1 3
continuation: gives 1 3 4 . numbers 4 1 3 gives 1 3
```

The loop ran 12 steps because the program says 12. The table itself has no way to say "I am done".

**The same thing in a real model.** Chapter 24 pre-trains a small Transformer on 400,001 characters of such sentences and prints its greedy continuation (its §24.1, measured there): `'sort 4 1 3' -> ' gives 1 3 4 . numbers 8 8 8 ascendi'`. The capability is present: prompted in the web's own phrasing, that model sorts 85.4% of 240 held-out lists. Asked for an answer in a fixed format that a program can read, it scores 0.0%. Post-training closes that gap.

**Common mistake.** Saying "the base model cannot sort". It can; the sorted list is in its output. What it lacks is the interface: a way to know a question was asked, where the answer goes, and when to stop. Catch the mistake by asking two separate questions: "is the right content somewhere in the output?" and "could a program find it without guessing?"

**Check yourself.** Using the same table, continue the prompt `numbers 4 1 3` for four words.

<details><summary>Worked solution: open after your attempt</summary>

The last three words are `4 1 3`. The table has `gives` twice and `ascending` once, so the model writes `gives`, even though the prompt began with `numbers` and the web's own sentence would say `ascending`. The table only sees three words back. Then `1`, `3`, `4`. Continuation: `gives 1 3 4`. A real Transformer sees much further back, which is one reason it predicts better, but it is the same kind of machine: it continues.

</details>

Next: [4B.2 The chat format](#u-chat-template).

<a id="u-chat-template"></a>
## 4B.2 The chat format: roles, special tokens, a template

> **Mental model:** A conversation is flattened into one line of tokens. Special tokens are the punctuation that says who is speaking and where a turn ends.

**Plain words.** The model reads one sequence of tokens. A conversation has several speakers. So we need a rule that turns "the user said this, the assistant said that" into one sequence, and a way to mark the borders. The speakers are called **roles**; the two used here are `user` (the person asking) and `assistant` (the model answering). In this toy, the borders are marked with **special tokens**: reserved entries in the vocabulary, each counted as one token. We display them as `<|user|>`, `<|assistant|>` and `<|end|>`. The rule that places them is the **chat template**. Applying the template to a list of messages gives the exact sequence the model is trained on and later prompted with.

**Say it aloud.** Read `<|user|>sort 5 7 9 0<|assistant|>0 5 7 9<|end|>` as "user marker, sort five seven nine zero, assistant marker, zero five seven nine, end marker". Say "the template renders the messages into one token sequence".

**How to think.**

1. Who speaks, in what order? Write the list of messages, each with a role and its content.
2. Which marker opens each role's turn? Which marker closes the assistant's answer?
3. At answer time, where does the given text stop? It stops just after the assistant marker; the model writes from there.
4. What makes the model stop? It writes the end marker, and the program stops reading there.

**Worked by hand.** Messages: the user says `sort 5 7 9 0`; the assistant says `0 5 7 9`. Template: user marker, the user's text, assistant marker, the assistant's text, end marker. Written out: `<|user|>sort 5 7 9 0<|assistant|>0 5 7 9<|end|>`. Count the tokens, one per character plus one per marker. The user's text `sort 5 7 9 0` has 12 characters (4 letters, 4 digits, 4 spaces). The answer `0 5 7 9` has 7 characters (4 digits, 3 spaces). Markers: 3. Total: $12+7+3=22$ tokens.

**Python, line by line.** Unit `chat-template`:

```python
messages = [
    {"role": "user", "content": "sort 5 7 9 0"},
    {"role": "assistant", "content": "0 5 7 9"},
]
marker = {"user": "<|user|>", "assistant": "<|assistant|>"}
text = ""
tokens = []
for message in messages:
    text = text + marker[message["role"]] + message["content"]
    tokens.append(marker[message["role"]])
    for character in message["content"]:
        tokens.append(character)
text = text + "<|end|>"
tokens.append("<|end|>")
print("text  :", text)
print("tokens:", tokens)
print("number of tokens:", len(tokens))
prompt_only = marker["user"] + messages[0]["content"] + marker["assistant"]
print("given at answer time:", prompt_only)
print("number of characters in the rendered text:", len(text))
```

- Lines 1 to 4: a list of two dictionaries. Each has a `"role"` and a `"content"`. This is the shape real libraries use: the Hugging Face documentation describes a chat as "the list of role and content dictionaries" that gets "converted to a token sequence, often with control tokens" [from docs](https://huggingface.co/docs/transformers/chat_templating).
- Line 5: which marker opens which role.
- Lines 8 to 12 apply the template by hand. Line 9 builds the text. Lines 10 to 12 build the token list: first the marker as one token, then one token per character. A `for` loop over a string visits its characters one at a time.
- Lines 13 and 14 close the answer with the end marker.
- Line 18 builds what the model receives when it must answer: everything up to and including the assistant marker. Hugging Face calls this adding the generation prompt: the argument `add_generation_prompt` "adds tokens to the end of the chat that indicate the start of an assistant response" [from docs](https://huggingface.co/docs/transformers/chat_templating).
- Line 20 counts the characters in the rendered text; that is a different count from the tokens.

**Predict first.** Write both counts: tokens in the toy sequence, and characters in the rendered text.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --unit chat-template
```

```text
text  : <|user|>sort 5 7 9 0<|assistant|>0 5 7 9<|end|>
tokens: ['<|user|>', 's', 'o', 'r', 't', ' ', '5', ' ', '7', ' ', '9', ' ', '0', '<|assistant|>', '0', ' ', '5', ' ', '7', ' ', '9', '<|end|>']
number of tokens: 22
given at answer time: <|user|>sort 5 7 9 0<|assistant|>
number of characters in the rendered text: 47
```

The token list is the one Chapter 24 prints for its first training example (§24.3). Its `ChatTokenizer.encode_chat` does what lines 8 to 14 do; [the bridge section](#bridge) checks that the two agree.

**Common mistake.** Assuming angle brackets make a string one reserved token. In this toy tokenizer each marker is one token by construction: the total is 22 tokens, while the rendered text has 47 characters, as the program counts. A real model can learn a boundary made of several tokens or ordinary text. Use the tokenizer and chat template it was trained with. For example, a role header can contain a start token, the role text, an end token and newlines [from docs](https://huggingface.co/docs/transformers/chat_templating_writing).

**Check yourself.** How many tokens does the model receive at answer time for the prompt `sort 2 1`?

<details><summary>Worked solution: open after your attempt</summary>

`sort 2 1` has 8 characters (4 letters, 2 digits, 2 spaces). Add the user marker and the assistant marker: $8+2=10$ tokens. There is no end marker yet; writing it is the model's job.

</details>

Next: [4B.3 The loss mask](#u-loss-mask).

<a id="u-loss-mask"></a>
## 4B.3 The loss mask, position by position

> **Mental model:** The mask is a row of 0s and 1s under the tokens. A 1 means "the model is graded on producing this token".

**Plain words.** **Supervised fine-tuning**, written **SFT**, continues training on examples of a prompt with a good answer, rendered with the chat template. The training signal is the same as in pre-training: at each position, predict the next token. One thing changes. In pre-training every token is graded. In SFT only the tokens the assistant must write are graded: the answer and the end marker. The prompt is given to the model at answer time, so there is no need to teach the model to produce it. A **loss mask** records the choice: one number per token, 1 if the token is graded, 0 if not.

**Say it aloud.** "Mask one on the answer and on the end marker; mask zero on the user marker, the prompt and the assistant marker." Say "position t predicts token t plus one, so the mask that matters is the mask of the target."

**How to think.**

1. Walk along the tokens from the left. Have I passed the assistant marker yet?
2. If not, write 0. That includes the assistant marker itself: it is given, not produced.
3. If yes, write 1. That includes the end marker: the model must learn to stop.
4. For the loss, pair each position with the *next* token. The pair is counted when the next token's mask is 1.

**Worked by hand.** The 22 tokens of unit 4B.2 are numbered 0 to 21. Token 0 is `<|user|>`. Tokens 1 to 12 are the prompt. Token 13 is `<|assistant|>`. Tokens 14 to 20 are the answer `0 5 7 9`. Token 21 is `<|end|>`. Mask: 0 for tokens 0 to 13, which is 14 zeros; 1 for tokens 14 to 21, which is 8 ones. Now the pairs. Position 12 sees `0` (the last prompt digit) and must predict token 13, `<|assistant|>`, whose mask is 0: not counted. Position 13 sees `<|assistant|>` and must predict token 14, the first answer digit `0`, whose mask is 1: counted. Position 20 sees `9` and must predict `<|end|>`: counted. There are 21 pairs and 8 are counted.

**Python, line by line.** Unit `loss-mask`:

```python
tokens = ["<|user|>"] + list("sort 5 7 9 0") + ["<|assistant|>"] + list("0 5 7 9") + ["<|end|>"]
mask = []
inside_answer = False
for token in tokens:
    if inside_answer:
        mask.append(1)
    else:
        mask.append(0)
    if token == "<|assistant|>":
        inside_answer = True
print("mask:", mask)
print(sum(mask), "of", len(tokens), "tokens carry loss")
for position in range(11, len(tokens) - 1):
    seen = tokens[position]
    target = tokens[position + 1]
    print(f"position {position}: sees {seen!r:15} must predict {target!r:15} counted: {mask[position + 1]}")
```

- Line 1 builds the token list directly. `list("0 5 7 9")` turns a string into a list of its characters, and `+` joins lists.
- Line 3: `inside_answer` is a flag, a variable that is `True` or `False`. It starts `False`.
- Lines 4 to 10 walk along the tokens. The mask value is written *before* the flag is updated, so the assistant marker itself gets 0 and every later token gets 1. `mask.append(1)` adds an item to the end of the list [from docs](https://docs.python.org/3/tutorial/datastructures.html).
- Line 12: `sum(mask)` adds the items, which counts the ones [from docs](https://docs.python.org/3/library/functions.html).
- Lines 13 to 16 print the pairs from position 11 on. `{seen!r:15}` prints the value with its quotes (`!r` calls `repr()` [from docs](https://docs.python.org/3/library/string.html#format-string-syntax)) in a field 15 characters wide.

**Predict first.** Write the mask, and say for position 12 and position 13 whether the pair is counted.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --unit loss-mask
```

```text
mask: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]
8 of 22 tokens carry loss
position 11: sees ' '             must predict '0'             counted: 0
position 12: sees '0'             must predict '<|assistant|>' counted: 0
position 13: sees '<|assistant|>' must predict '0'             counted: 1
position 14: sees '0'             must predict ' '             counted: 1
position 15: sees ' '             must predict '5'             counted: 1
position 16: sees '5'             must predict ' '             counted: 1
position 17: sees ' '             must predict '7'             counted: 1
position 18: sees '7'             must predict ' '             counted: 1
position 19: sees ' '             must predict '9'             counted: 1
position 20: sees '9'             must predict '<|end|>'       counted: 1
```

The mask and the line "8 of 22 tokens carry loss" are the ones Chapter 24 prints in §24.3.

**Common mistake.** Putting a 0 on the end marker because "it is a special token like the others". Then the model is never graded on stopping and it runs on, as the base model did in 4B.1. The rule is about who writes the token, not about what kind of token it is. Catch it by reading the last pair: it must be counted.

**Check yourself.** For `<|user|>`, `2`, `1`, `<|assistant|>`, `1`, `2`, `<|end|>` (seven tokens, one per word), write the mask and the number of counted pairs.

<details><summary>Worked solution: open after your attempt</summary>

Mask: `[0, 0, 0, 0, 1, 1, 1]`. There are six pairs (positions 0 to 5). The targets are tokens 1 to 6, with masks `0, 0, 0, 1, 1, 1`. Three pairs are counted: predicting `1`, predicting `2`, predicting `<|end|>`. The next unit uses exactly this example.

</details>

Next: [4B.4 The masked average](#u-masked-loss).

<a id="u-masked-loss"></a>
## 4B.4 Supervised fine-tuning: the masked average

> **Mental model:** SFT is the pre-training loss with most of the terms crossed out. Add the losses under the 1s, divide by the number of 1s.

**Plain words.** At each position the model gives a probability to every possible next token. The **loss** at that position is the surprise of the token that actually came next: minus the natural logarithm of the probability the model gave it ([Math 4A, units 4A.22 to 4A.25](00_math_foundations_4a_chance_to_cross_entropy.md)). Pre-training averages this loss over all positions. SFT averages it over the counted positions only. Training then lowers that average by gradient steps, exactly as before.

**Say it aloud.** $\text{loss}=\dfrac{\sum_t m_t\,(-\ln p_t)}{\sum_t m_t}$ is read "the sum over positions of mask times minus log p, divided by the sum of the mask". Say it as "average the surprise over the answer tokens only". Here $t$ numbers the targets, $p_t$ is the probability the model gave to the correct target, and $m_t$ is that target's mask.

**How to think.**

1. For each target, what probability did the model give to the correct token? Take minus the logarithm.
2. Is the target counted? Multiply the loss by its mask, 0 or 1.
3. Add the products. Divide by the number of counted targets, not by the number of all targets.

**Worked by hand.** Use the seven tokens of the last Check yourself. Suppose the model gives these probabilities to the six correct targets: 0.10, 0.25, 0.50, 0.50, 0.25, 0.80. Their losses, $-\ln p$: 2.3026, 1.3863, 0.6931, 0.6931, 1.3863, 0.2231. Adding the displayed losses gives 6.6845 and the mean is $6.6845/6\approx1.1141$. Only the three counted targets: $0.6931+1.3863+0.2231=2.3025$, and the mean is $2.3025/3=0.7675$. The two numbers answer different questions. 1.1141 is "how well does the model predict this whole line?" 0.7675 is "how well does it predict the answer, given the prompt?" SFT lowers the second.

**Python, line by line.** Unit `masked-loss`:

```python
import math
tokens = ["<|user|>", "2", "1", "<|assistant|>", "1", "2", "<|end|>"]
mask = [0, 0, 0, 0, 1, 1, 1]
p_correct = [0.10, 0.25, 0.50, 0.50, 0.25, 0.80]
total_all = 0.0
total_masked = 0.0
count_masked = 0
for position in range(len(tokens) - 1):
    target = tokens[position + 1]
    loss = -math.log(p_correct[position])
    counted = mask[position + 1]
    total_all = total_all + loss
    total_masked = total_masked + loss * counted
    count_masked = count_masked + counted
    print(f"predict {target!r:15} p = {p_correct[position]:.2f}  loss = {loss:.4f}  counted = {counted}")
print(f"loss over all 6 targets      = {total_all / 6:.4f}")
print(f"loss over the {count_masked} answer targets = {total_masked / count_masked:.4f}")

import torch
import torch.nn.functional as F
vocabulary = ["<|user|>", "<|assistant|>", "<|end|>", "1", "2"]
rows = []
targets = []
for position in range(len(tokens) - 1):
    target_id = vocabulary.index(tokens[position + 1])
    p = p_correct[position]
    row = [(1 - p) / 4] * 5
    row[target_id] = p
    rows.append([math.log(x) for x in row])
    if mask[position + 1] == 1:
        targets.append(target_id)
    else:
        targets.append(-100)
print("targets:", targets)
library_loss = F.cross_entropy(torch.tensor(rows), torch.tensor(targets))
print(f"PyTorch cross_entropy with -100 targets = {library_loss.item():.4f}")
```

- Line 4 holds the probability the model gave to each correct target. In a real model these come out of a softmax; here they are given, so you can check the arithmetic.
- Lines 8 to 15 do the hand calculation. `math.log(x)` with one argument is the natural logarithm [from docs](https://docs.python.org/3/library/math.html). Line 11 reads the mask of the *target*, `mask[position + 1]`. Line 13 multiplies the loss by 0 or 1.
- Lines 16 and 17 print the two averages.
- Lines 19 to 36 repeat the SFT average with PyTorch's own loss function. The function wants a score for every token of a vocabulary, so lines 26 to 29 build a row of five probabilities that gives the correct token its probability and shares the rest equally, and take logarithms. `cross_entropy` expects "unnormalized logits" and applies the softmax itself [from docs](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html); the softmax of a row of log-probabilities returns the probabilities.
- Lines 30 to 33 write the target as the token's number in the vocabulary, or as `-100` where the mask is 0. `-100` is the default `ignore_index`, "a target value that is ignored and does not contribute to the input gradient" [from docs](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html), and with the default mean the loss is averaged over the targets that are not ignored [from docs](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html). That is the masked average.
- Lines 35 and 36: `torch.tensor(...)` builds a tensor from a list [from docs](https://docs.pytorch.org/docs/stable/generated/torch.tensor.html), and `.item()` returns the one number in a tensor as a Python number [from docs](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.item.html).

**Predict first.** Write the two averages and the list of targets with `-100` in it.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --unit masked-loss
```

```text
predict '2'             p = 0.10  loss = 2.3026  counted = 0
predict '1'             p = 0.25  loss = 1.3863  counted = 0
predict '<|assistant|>' p = 0.50  loss = 0.6931  counted = 0
predict '1'             p = 0.50  loss = 0.6931  counted = 1
predict '2'             p = 0.25  loss = 1.3863  counted = 1
predict '<|end|>'       p = 0.80  loss = 0.2231  counted = 1
loss over all 6 targets      = 1.1141
loss over the 3 answer targets = 0.7675
targets: [-100, -100, -100, 3, 4, 2]
PyTorch cross_entropy with -100 targets = 0.7675
```

The loop and the library agree: 0.7675. Chapter 24's `masked_lm_loss` writes the same average as `(nll * m).sum() / m.sum()`, with `m` the mask of the targets; on its first example the base model's loss is 3.586 nats over all 21 targets and 5.910 nats over the 8 answer targets (§24.3, measured there).

**Why the result is an assistant.** After enough steps the model gives high probability to an answer after `<|assistant|>` and to `<|end|>` after the answer. The network is unchanged; the format and the mask did the work. In Chapter 24, 150 steps on 256 examples raise greedy exact-match sorting accuracy in the chat format from 0.0% to 76.2% on 240 held-out lists (§24.3). This checks the whole answer against the sorted list; it does not isolate format compliance. Only a small set is needed because pre-training already supplied the skill. Zhou and colleagues (2023) report the same pattern at scale: a model "fine-tuned with the standard supervised loss on only 1,000 carefully curated prompts and responses" ([Sources](#sources), item 9).

**Common mistake.** Dividing the masked sum by the number of all targets. Here that gives $2.3025/6\approx0.3838$ instead of 0.7675. The loss then looks small for a reason that has nothing to do with the model: long prompts shrink it. Catch it by checking one example by hand, or by making the prompt longer and seeing whether the loss changes when the answer probabilities do not.

**Check yourself.** The model improves on the answer: the three counted probabilities become 0.80, 0.50 and 0.90. The uncounted ones stay. What is the SFT loss now?

<details><summary>Worked solution: open after your attempt</summary>

$-\ln 0.80\approx0.2231$, $-\ln 0.50\approx0.6931$, $-\ln 0.90\approx0.1054$. Sum: $1.0217$ (the unrounded terms add to 1.02165). Divide by 3: $0.3406$. The loss fell from 0.7675 to 0.3406. The three uncounted probabilities did not enter the calculation at all.

</details>

Next: [4B.5 A preference, and the Bradley–Terry model](#u-bradley-terry).

<a id="u-bradley-terry"></a>
## 4B.5 A preference, and the Bradley–Terry model

> **Mental model:** Every answer has a hidden score. The chance that a person picks A over B is A's share of the two strengths, and that share depends only on the difference of the scores.

**Plain words.** SFT needs someone to write a good answer. For open questions that is slow, and people disagree about what the best answer is. Comparing is easier: show a person two answers to the same prompt and ask which is better. One such record is a **preference**: a prompt, two answers, and the human's choice. The chosen answer is called the **winner**, $y_w$, and the other the **loser**, $y_l$. To learn from preferences we need a model of how choices arise. The **Bradley–Terry model** (Bradley and Terry 1952; [Sources](#sources), item 10) supposes that each answer has a hidden number, its **score** $r$, and that people choose the answer with the higher score more often, but not always.

**Say it aloud.** $P(y_w\succ y_l)=\sigma(r_w-r_l)$ is read "the probability that y w is preferred to y l equals sigmoid of r w minus r l". The sign $\succ$ is read "is preferred to". $\sigma(d)=\dfrac{1}{1+e^{-d}}$ is read "sigmoid of d equals one over one plus e to the minus d".

**How to think: the derivation, one step at a time.**

1. Give each answer a positive **strength** $s$. Larger strength should win more often. The simplest rule that gives a probability is "share of the total strength": $P(A\text{ beats }B)=\dfrac{s_A}{s_A+s_B}$. Check it: it lies between 0 and 1; equal strengths give $\tfrac12$; and $P(A\text{ beats }B)+P(B\text{ beats }A)=\dfrac{s_A+s_B}{s_A+s_B}=1$.
2. A strength must be positive, which is awkward for a network to output. So write the strength as $s=e^{r}$, where the score $r$ can be any number, negative too. $e^{r}$ is always positive.
3. Substitute: $P(A\text{ beats }B)=\dfrac{e^{r_A}}{e^{r_A}+e^{r_B}}$. This is a softmax over two scores.
4. Divide the top and the bottom by $e^{r_A}$. The top becomes 1. The bottom becomes $1+\dfrac{e^{r_B}}{e^{r_A}}$.
5. A quotient of powers subtracts the exponents: $\dfrac{e^{r_B}}{e^{r_A}}=e^{r_B-r_A}=e^{-(r_A-r_B)}$.
6. So $P(A\text{ beats }B)=\dfrac{1}{1+e^{-(r_A-r_B)}}=\sigma(r_A-r_B)$. Only the difference $d=r_A-r_B$ is left.

Two consequences. First, adding the same number to both scores changes nothing, because the difference is the same. Scores have no absolute meaning; only differences do. Second, $\sigma(-d)=1-\sigma(d)$: the loser's chance is one minus the winner's.

**Worked by hand.** $r_w=1.3$, $r_l=-0.4$. Strengths: $e^{1.3}\approx3.6693$ and $e^{-0.4}\approx0.6703$. Share: $3.6693/(3.6693+0.6703)=3.6693/4.3396\approx0.8455$. By the difference: $d=1.3-(-0.4)=1.7$; $e^{-1.7}\approx0.1827$; $1/(1+0.1827)=1/1.1827\approx0.8455$. The same number, as step 6 promised. The model says: a person picks the first answer about 85 times in 100.

**Python, line by line.** Unit `bradley-terry`:

```python
import math
r_w = 1.3
r_l = -0.4
strength_w = math.exp(r_w)
strength_l = math.exp(r_l)
share = strength_w / (strength_w + strength_l)
print(f"strengths: {strength_w:.4f} and {strength_l:.4f}")
print(f"P(w beats l) as a share of strength = {share:.4f}")
delta = r_w - r_l
p = 1 / (1 + math.exp(-delta))
print(f"delta = {delta:.1f}, sigmoid(delta) = {p:.4f}")
print(f"P(l beats w) = {1 - p:.4f}")
shifted = 1 / (1 + math.exp(-((r_w + 10) - (r_l + 10))))
print(f"after adding 10 to both scores: {shifted:.4f}")
for d in [-4, -2, 0, 2, 4]:
    print(f"delta = {d:+d}: P = {1 / (1 + math.exp(-d)):.4f}")
```

- Lines 4 and 5: `math.exp(x)` returns $e$ raised to the power $x$ [from docs](https://docs.python.org/3/library/math.html).
- Line 6 is the share of strength, step 1 of the derivation.
- Lines 9 and 10 are step 6: the difference, then the sigmoid.
- Line 13 adds 10 to both scores and computes the probability again.
- Lines 15 and 16 print the sigmoid for five differences, so you can see its shape.

**Predict first.** Write the probability after adding 10 to both scores, and the probability for a difference of 0.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --unit bradley-terry
```

```text
strengths: 3.6693 and 0.6703
P(w beats l) as a share of strength = 0.8455
delta = 1.7, sigmoid(delta) = 0.8455
P(l beats w) = 0.1545
after adding 10 to both scores: 0.8455
delta = -4: P = 0.0180
delta = -2: P = 0.1192
delta = +0: P = 0.5000
delta = +2: P = 0.8808
delta = +4: P = 0.9820
```

Chapter 24 uses the same pair in §24.4 and prints `P(w > l) = sigma(delta) = 0.8455`.

**Common mistake.** Reading a score as a quality on a fixed scale: "this answer has reward 1.3, that is good." A score means nothing alone. Add 10 to every score and every probability stays the same. Catch the mistake by never quoting one score; quote a difference, or the probability it gives.

**Check yourself.** Scores $r_A=0.5$ and $r_B=2.5$. What is the probability that A is preferred?

<details><summary>Worked solution: open after your attempt</summary>

$d=r_A-r_B=0.5-2.5=-2$. From the table the program printed, $\sigma(-2)\approx0.1192$. By hand: $e^{2}\approx7.3891$, $1/(1+7.3891)\approx0.1192$. A is preferred about 12 times in 100, and B about 88 times, since $\sigma(2)\approx0.8808=1-0.1192$.

</details>

Next: [4B.6 The loss for one preference pair](#u-reward-pair).

<a id="u-reward-pair"></a>
## 4B.6 The loss for one preference pair

> **Mental model:** The loss is the surprise of the human's choice. Its gradient pushes the winner's score up and the loser's down by the same amount: the probability the model gave to the wrong order.

**Plain words.** We do not know the hidden scores. We have choices. So we do what every model in this program does: pick the scores that make the observed data most probable. For one pair, the model's probability of what the human actually chose is $\sigma(r_w-r_l)$. The loss is the surprise of that choice, $-\ln\sigma(r_w-r_l)$. It is small when the model already agrees with the human and large when it disagrees. A gradient step on the two scores then makes the model agree a little more.

**Say it aloud.** "Loss equals minus log sigmoid of r w minus r l." For the gradient: "the derivative with respect to the winner's score is the negative of the quantity one minus sigmoid of d; with respect to the loser's score it is one minus sigmoid of d."

**How to think: the derivative, one step at a time.** Write $d=r_w-r_l$ and $L=-\ln\sigma(d)$.

1. $\sigma(d)=\dfrac{1}{1+e^{-d}}$, so $\ln\sigma(d)=\ln 1-\ln(1+e^{-d})=-\ln(1+e^{-d})$, because $\ln 1=0$ and the logarithm of a quotient is a difference.
2. So $L=\ln(1+e^{-d})$.
3. Differentiate with the chain rule ([Math Foundations 3](00_math_foundations_3_calculus_optimization.md)). The derivative of $\ln u$ is $1/u$ times the derivative of $u$. Here $u=1+e^{-d}$ and its derivative with respect to $d$ is $-e^{-d}$. So $\dfrac{dL}{dd}=\dfrac{-e^{-d}}{1+e^{-d}}$.
4. Recognise the fraction: $\dfrac{e^{-d}}{1+e^{-d}}=1-\dfrac{1}{1+e^{-d}}=1-\sigma(d)$. So $\dfrac{dL}{dd}=-(1-\sigma(d))$.
5. $d=r_w-r_l$ changes by $+1$ when $r_w$ rises by 1 and by $-1$ when $r_l$ rises by 1. So $\dfrac{\partial L}{\partial r_w}=-(1-\sigma(d))$ and $\dfrac{\partial L}{\partial r_l}=+(1-\sigma(d))$.

$1-\sigma(d)$ is the probability the model gives to the *wrong* order. A gradient step subtracts the gradient, so it raises $r_w$ and lowers $r_l$, each by the learning rate times that probability.

**Worked by hand.** $r_w=1.3$, $r_l=-0.4$, $\sigma(1.7)\approx0.8455$. Loss: $-\ln 0.8455\approx0.1678$. Gradients: $-(1-0.8455)=-0.1545$ for the winner, $+0.1545$ for the loser. One step with learning rate 1: $r_w=1.3-1\times(-0.1545)=1.4545$ and $r_l=-0.4-1\times0.1545=-0.5545$. New difference: $2.0090$. New probability: $\sigma(2.0090)\approx0.8817$. New loss: $-\ln0.8817\approx0.1259$. The loss fell from 0.1678 to 0.1259.

**Python, line by line.** Unit `reward-pair`:

```python
import math
r_w = 1.3
r_l = -0.4
delta = r_w - r_l
p = 1 / (1 + math.exp(-delta))
loss = -math.log(p)
grad_w = -(1 - p)
grad_l = +(1 - p)
print(f"P(human's choice) = {p:.4f}, loss = {loss:.4f}")
print(f"dloss/dr_w = {grad_w:+.4f}, dloss/dr_l = {grad_l:+.4f}")
learning_rate = 1.0
r_w = r_w - learning_rate * grad_w
r_l = r_l - learning_rate * grad_l
delta = r_w - r_l
p = 1 / (1 + math.exp(-delta))
print(f"after one step: r_w = {r_w:.4f}, r_l = {r_l:.4f}, P = {p:.4f}, loss = {-math.log(p):.4f}")
wrong = -1.7
p_wrong = 1 / (1 + math.exp(-wrong))
print(f"a pair the model orders wrongly, delta = {wrong}: P = {p_wrong:.4f}, loss = {-math.log(p_wrong):.4f}, push = {1 - p_wrong:.4f}")
```

- Lines 4 to 6: difference, probability of the human's choice, loss.
- Lines 7 and 8: the two gradients from step 5.
- Lines 12 and 13: one gradient step. Subtracting a negative gradient raises `r_w`.
- Lines 17 to 19: a second pair, where the model's scores disagree with the human by the same margin.

**Predict first.** For the second pair, will the push be larger or smaller than 0.1545? Write a number.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --unit reward-pair
```

```text
P(human's choice) = 0.8455, loss = 0.1678
dloss/dr_w = -0.1545, dloss/dr_l = +0.1545
after one step: r_w = 1.4545, r_l = -0.5545, P = 0.8817, loss = 0.1259
a pair the model orders wrongly, delta = -1.7: P = 0.1545, loss = 1.8678, push = 0.8455
```

A pair the model already orders correctly pushes with 0.1545. A pair it orders wrongly pushes with 0.8455, more than five times as hard. Training spends its effort on the pairs the model gets wrong. Chapter 24 prints the same loss and gradients in §24.4.

**Common mistake.** Getting the sign of the difference backwards: computing $r_l-r_w$. Then training teaches the model to prefer what humans rejected, and the loss still goes down, because the model is fitting the flipped labels consistently. Catch it with a one-pair test: after one step, the winner's score must have gone up.

**Check yourself.** Both scores are 0. What is the loss, and what are the two gradients?

<details><summary>Worked solution: open after your attempt</summary>

$d=0$, $\sigma(0)=0.5$. Loss: $-\ln 0.5=\ln 2\approx0.6931$. Gradients: $-(1-0.5)=-0.5$ for the winner and $+0.5$ for the loser. Here the equal scores give a 50% chance and a loss of about 0.6931. A loss value alone does not establish that every pair has equal scores. You will see this number at step 0 in the next unit.

</details>

Next: [4B.7 A reward model trained on preference pairs](#u-reward-model).

<a id="u-reward-model"></a>
## 4B.7 A reward model trained on preference pairs

> **Mental model:** A reward model is a function from an answer to one number, trained so that winners score above losers. It learns whatever separates the pairs it saw.

**Plain words.** In 4B.6 each answer had its own free score. Real answers are endless, so we cannot store a score for each. A **reward model** is a network that reads an answer and outputs one number, its score. We train its weights with the loss of 4B.6, summed over many preference pairs. Afterwards it can score answers nobody compared. In Chapter 24 the reward model is a copy of the language model with a single output unit (§24.4). Here it is the smallest network there is: two input numbers, two weights, one output. The inputs are two **features** of the answer, counted by a small function: how many neighbouring pairs of digits are in order, and how many are out of order.

**The rater.** The preferences come from a simulated person. This rater is **lazy** on purpose, like Chapter 24's: they glance at each answer and prefer the one with fewer out-of-order neighbours. They never look at the prompt. So they cannot tell a correct answer from any other list that looks sorted.

**Say it aloud.** "Score equals weight one times in-order pairs plus weight two times out-of-order pairs." "The gradient for a weight is minus the push times the difference of that feature between winner and loser."

**How to think.**

1. What does the network compute? $r(y)=w_1x_1(y)+w_2x_2(y)$, with $x_1$ the in-order count and $x_2$ the out-of-order count.
2. For a pair, the difference of scores is $d=w_1(x_1^w-x_1^l)+w_2(x_2^w-x_2^l)$, where the superscripts name the winner and the loser.
3. The loss is $-\ln\sigma(d)$, as before. By the chain rule, $\dfrac{\partial L}{\partial w_k}=\dfrac{dL}{dd}\times\dfrac{\partial d}{\partial w_k}=-(1-\sigma(d))\,(x_k^w-x_k^l)$.
4. Average the gradient over the pairs. Step each weight against it. Repeat.

**Worked by hand.** The first pair the program draws is winner `4 8 9`, loser `2 4 1`. Features of `4 8 9`: $4\le8$ in order, $8\le9$ in order, so $(2, 0)$. Features of `2 4 1`: $2\le4$ in order, $4>1$ out of order, so $(1, 1)$. Feature differences, winner minus loser: $(2-1,\ 0-1)=(1,-1)$. With both weights 0: $d=0$, $\sigma(0)=0.5$, loss $0.6931$, push $1-0.5=0.5$. Gradient for $w_1$: $-0.5\times1=-0.5$. Gradient for $w_2$: $-0.5\times(-1)=+0.5$. A step with learning rate 0.5 gives $w_1=0+0.25$ and $w_2=0-0.25$: the in-order weight rises and the out-of-order weight falls. The program does this for all 150 training pairs at once and averages.

**Python, line by line.** Unit `reward-model`:

```python
import math
import random

def features(answer):
    digits = [int(d) for d in answer.split()]
    in_order = 0
    out_of_order = 0
    for i in range(len(digits) - 1):
        if digits[i] <= digits[i + 1]:
            in_order = in_order + 1
        else:
            out_of_order = out_of_order + 1
    return [in_order, out_of_order]

def score(weights, answer):
    x = features(answer)
    return weights[0] * x[0] + weights[1] * x[1]

rng = random.Random(0)
pairs = []
while len(pairs) < 200:
    first = " ".join(str(rng.randrange(10)) for _ in range(3))
    second = " ".join(str(rng.randrange(10)) for _ in range(3))
    if features(first)[1] < features(second)[1]:
        pairs.append((first, second))
    elif features(second)[1] < features(first)[1]:
        pairs.append((second, first))
train = pairs[:150]
held_out = pairs[150:]
print("first pair (chosen, rejected):", train[0])

weights = [0.0, 0.0]
for step in range(201):
    total = 0.0
    grad = [0.0, 0.0]
    for chosen, rejected in train:
        delta = score(weights, chosen) - score(weights, rejected)
        total = total - math.log(1 / (1 + math.exp(-delta)))
        push = 1 / (1 + math.exp(delta))
        x_chosen = features(chosen)
        x_rejected = features(rejected)
        for k in range(2):
            grad[k] = grad[k] - push * (x_chosen[k] - x_rejected[k])
    if step in (0, 1, 10, 100, 200):
        print(f"step {step:3d}: loss {total / len(train):.4f}  weights [{weights[0]:+.4f}, {weights[1]:+.4f}]")
    for k in range(2):
        weights[k] = weights[k] - 0.5 * grad[k] / len(train)
print(f"weights after all 201 updates: [{weights[0]:+.4f}, {weights[1]:+.4f}]")

correct = 0
for chosen, rejected in held_out:
    if score(weights, chosen) > score(weights, rejected):
        correct = correct + 1
print(f"held-out pairs ordered like the rater: {correct} of {len(held_out)}")
for answer in ["1 2 3", "1 1 1", "3 1 2", "3 2 1", "1 1 1 1 1 1 1 1"]:
    print(f"score of {answer!r:18} = {score(weights, answer):+.4f}")
```

- Lines 4 to 13: `features` turns an answer such as `"2 4 1"` into `[1, 1]`. It splits the string, converts each piece to an integer, and compares each digit with the next.
- Lines 15 to 17: the network. Two multiplications and an addition.
- Line 19: `random.Random(0)` makes a random-number generator of its own, started from seed 0, so the program gives the same pairs on every run; separate `Random` instances "don't share state" [from docs](https://docs.python.org/3/library/random.html).
- Lines 20 to 27 make the data. `rng.randrange(10)` returns a random whole number from 0 to 9 [from docs](https://docs.python.org/3/library/random.html). Two random three-digit answers are drawn. The rater's rule is lines 24 to 27: fewer out-of-order pairs wins, and the winner is stored first. A tie stores nothing.
- Lines 28 and 29 keep 150 pairs for training and 50 the model never trains on. Pairs kept aside like this are called **held-out**.
- Lines 33 to 47 are training. Line 38 is the loss of 4B.6. Line 39 computes the push $1-\sigma(d)$ as $\sigma(-d)=1/(1+e^{d})$. Lines 42 and 43 add up the gradient of step 3. Lines 46 and 47 take the step with learning rate 0.5.
- Lines 50 to 54 count how many held-out pairs the model orders as the rater did.
- Lines 55 and 56 score five answers, the last of which is unlike anything in the training data.

**Predict first.** Which sign will each weight have? Will the long answer `1 1 1 1 1 1 1 1` score above or below the correct-looking `1 2 3`?

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --unit reward-model
```

```text
first pair (chosen, rejected): ('4 8 9', '2 4 1')
step   0: loss 0.6931  weights [+0.0000, +0.0000]
step   1: loss 0.4434  weights [+0.2717, -0.2717]
step  10: loss 0.0934  weights [+1.1200, -1.1200]
step 100: loss 0.0100  weights [+2.2543, -2.2543]
step 200: loss 0.0050  weights [+2.6017, -2.6017]
weights after all 201 updates: [+2.6042, -2.6042]
held-out pairs ordered like the rater: 50 of 50
score of '1 2 3'            = +5.2084
score of '1 1 1'            = +5.2084
score of '3 1 2'            = +0.0000
score of '3 2 1'            = -5.2084
score of '1 1 1 1 1 1 1 1'  = +18.2294
```

Read four things.

- The loss starts at 0.6931, as the last Check yourself said, and falls to 0.0050. All 50 held-out pairs are ordered like the rater. By the usual test, this is a very good reward model.
- The two weights are equal and opposite. Every training answer has three digits, so its two features always add up to 2, and the data cannot tell "more in order" from "fewer out of order".
- `1 2 3` and `1 1 1` get the same score, 5.2084. The reward model has inherited the rater's blind spot: `1 1 1` is not a sorted version of anything the user asked about, but it looks sorted.
- `1 1 1 1 1 1 1 1` scores 18.2294, far above everything else. No training answer had eight digits. The model learned "each in-order pair adds 2.6", and an answer with seven in-order pairs collects seven of them. The rater would never have said that a longer answer is better. This is an **extrapolation**: the model applied its rule outside the range of its data. Unit 4B.18 shows what an optimiser does with it.

The size of the weights also depends on how long you train: these pairs can be separated perfectly, so the weights keep growing slowly (2.2543 at step 100, 2.6017 at step 200). That is one more reason not to read meaning into the scale of a reward.

**Common mistake.** Trusting held-out accuracy as proof that the reward model "knows what good is". The held-out pairs came from the same rater and the same kind of answers. 50 of 50 says the model agrees with the rater on answers like those it saw. It says nothing about the truth, and nothing about answers unlike the training set. Catch the mistake by scoring a few hand-written probes: a correct answer, a wrong one that looks right, and something odd.

**Check yourself.** Using the final weights $+2.6042$ and $-2.6042$, score the answer `2 1 3 4`.

<details><summary>Worked solution: open after your attempt</summary>

Neighbouring pairs: $2>1$ out of order; $1\le3$ in order; $3\le4$ in order. Features: $(2, 1)$. Score: $2.6042\times2+(-2.6042)\times1=5.2084-2.6042=2.6042$. It scores above `3 1 2` (0) and below `1 2 3` (5.2084), but the rater ties `2 1 3 4` and `3 1 2`: each has one out-of-order neighbour. Both rank below `1 2 3`, which has none. The reward model's preference for the longer answer is an extrapolation beyond the rater's rule.

</details>

Next: [4B.8 Policy, action, reward, return, expected reward](#u-bandit).

<a id="u-bandit"></a>
## 4B.8 Policy, action, reward, return, expected reward

> **Mental model:** The model is a bag of answers with probabilities. Draw one, get a number. The expected reward is the long-run average of those numbers.

**Plain words.** **Reinforcement learning**, written **RL**, is learning from scores instead of from correct answers. Nobody shows the model what it should have said. The model says something and is told one number: how good that was. Five words are needed.

- A **policy** is the rule by which the model chooses what to do. For us it is a list of probabilities, one per possible answer. The language model *is* the policy.
- An **action** is one thing the policy can choose. Here an action is a whole answer. In a real language model each token is an action and an answer is a sequence of actions ([Chapter 43 §43.1](43_rl_for_post_training.md)).
- A **reward** is the number given for an action.
- The **return** is the total reward collected from start to finish of one attempt. Here an attempt is one answer with one reward at the end, so the return equals the reward.
- The **expected reward**, written $J$, is the average reward you would get in the long run if you sampled answers from the policy again and again. It is computed as probability times reward, added over all answers ([Math 4A, unit 4A.14](00_math_foundations_4a_chance_to_cross_entropy.md)).

A problem with one decision and an immediate reward is called a **bandit**, and each action an **arm** (Sutton and Barto, Chapter 2, "Multi-armed Bandits"; [Sources](#sources), secondary). The name is said to come from the slot machine nicknamed the one-armed bandit **(unverified)**. With three answers we have a three-armed bandit.

**Say it aloud.** $J=\sum_y\pi(y)\,r(y)$ is read "J equals the sum over answers y of pi of y times r of y". Say it as "probability times reward, added up". To **sample** from the policy means to draw one answer at random with the policy's probabilities.

**How to think.**

1. List the possible answers. Write each one's probability under the policy. Check that the probabilities add to 1.
2. Write each answer's reward.
3. Multiply each probability by its reward. Add the products. That is $J$.
4. To change $J$ you can only change the probabilities. The rewards belong to the world.

**Worked by hand.** Three answers `a`, `b`, `c` with probabilities 0.5, 0.3, 0.2 and rewards $+2$, $0$, $-1$. Products: $0.5\times2=1.0$; $0.3\times0=0$; $0.2\times(-1)=-0.2$. Sum: $J=1.0+0-0.2=0.8$. This is the bandit of Chapter 43, whose first probe prints `J=0.800000`.

**Python, line by line.** Unit `bandit`:

```python
import random
answers = ["a", "b", "c"]
p = [0.5, 0.3, 0.2]
reward = [2.0, 0.0, -1.0]
expected = 0.0
for i in range(3):
    print(f"answer {answers[i]}: probability {p[i]} x reward {reward[i]:+.1f} = {p[i] * reward[i]:+.2f}")
    expected = expected + p[i] * reward[i]
print(f"expected reward J = {expected:.2f}")
rng = random.Random(0)
for n in [10, 1000, 100000]:
    total = 0.0
    for _ in range(n):
        i = rng.choices([0, 1, 2], weights=p)[0]
        total = total + reward[i]
    print(f"average reward of {n:6d} sampled answers = {total / n:.4f}")
```

- Lines 5 to 8 are the hand calculation as a loop.
- Line 10 starts a seeded generator, as in 4B.7.
- Lines 11 to 16 estimate the same number by sampling. `rng.choices([0, 1, 2], weights=p)` draws one item with the given relative weights and returns it inside a list [from docs](https://docs.python.org/3/library/random.html); `[0]` takes it out. Line 15 adds the reward of the sampled answer. Line 16 divides by the number of samples.

**Predict first.** Will the average of 10 samples equal 0.8 exactly? Of 100 000?

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --unit bandit
```

```text
answer a: probability 0.5 x reward +2.0 = +1.00
answer b: probability 0.3 x reward +0.0 = +0.00
answer c: probability 0.2 x reward -1.0 = -0.20
expected reward J = 0.80
average reward of     10 sampled answers = 0.9000
average reward of   1000 sampled answers = 0.8220
average reward of 100000 sampled answers = 0.8000
```

Ten samples give 0.9; a thousand give 0.822; a hundred thousand give 0.8000 to four decimals. The exact value is a property of the policy. A sample average is an estimate of it, and it gets closer as the sample grows.

**Common mistake.** Calling the reward of the answer you happened to sample "the reward of the policy". One sample of this policy returns $+2$, $0$ or $-1$, never 0.8. Catch it by always saying which you mean: the reward of one answer, or the expected reward of the policy.

**Check yourself.** Move probability 0.1 from `c` to `a`: the policy becomes 0.6, 0.3, 0.1. What is $J$ now?

<details><summary>Worked solution: open after your attempt</summary>

$0.6\times2+0.3\times0+0.1\times(-1)=1.2+0-0.1=1.1$. The expected reward rose from 0.8 to 1.1 because probability moved from the worst answer to the best one. Training a policy is a systematic way of making such moves.

</details>

Next: [4B.9 The policy gradient](#u-policy-gradient).

<a id="u-policy-gradient"></a>
## 4B.9 The policy gradient

> **Mental model:** With one independent logit per answer, the exact gradient raises logits of above-average answers and lowers logits of below-average answers. The logit change is proportional to probability times (reward minus average).

**Plain words.** We want to change the policy so that the expected reward $J$ goes up. The policy's probabilities come from a softmax over raw scores called **logits**, one per answer, written $z_1,z_2,z_3$ ([Math 4A, unit 4A.17](00_math_foundations_4a_chance_to_cross_entropy.md)). Training changes the logits. The **policy gradient** is the list of derivatives of $J$ with respect to the logits: for each logit, how fast $J$ rises when that logit rises. A sufficiently small step along a nonzero exact gradient raises $J$. Raising a logit need not raise its probability: softmax divides by a sum that changes with all the logits. Another answer's larger increase can outweigh this one's increase. There is an obstacle: the reward is not a formula we can differentiate. A person or a program looked at an answer and gave a number. The derivation below shows that we never need to differentiate the reward. We only need to differentiate the logarithm of the policy's own probability, which we can always do.

**Say it aloud.** $\dfrac{\partial J}{\partial z_j}=\mathbb E\!\left[r(y)\,\dfrac{\partial\ln\pi(y)}{\partial z_j}\right]$ is read "the derivative of J with respect to z j equals the expected value of the reward times the derivative of log pi". Say it as "sample an answer, score it, and push up its log-probability in proportion to its score". For the softmax policy the result is $\dfrac{\partial J}{\partial z_j}=\pi_j\,(r_j-J)$: "probability times reward minus average".

**How to think: the derivation, every step.** Number the answers $i=1,2,3$. Write $\pi_i$ for the probability of answer $i$ and $r_i$ for its reward.

1. Start from the definition: $J=\sum_i\pi_i\,r_i$.
2. Differentiate with respect to one logit $z_j$. The rewards do not depend on the logits, so they are constants: $\dfrac{\partial J}{\partial z_j}=\sum_i r_i\,\dfrac{\partial\pi_i}{\partial z_j}$.
3. The **log-derivative identity**. The derivative of $\ln u$ is $\dfrac1u$ times the derivative of $u$. Apply it to $u=\pi_i$: $\dfrac{\partial\ln\pi_i}{\partial z_j}=\dfrac{1}{\pi_i}\,\dfrac{\partial\pi_i}{\partial z_j}$. Multiply both sides by $\pi_i$: $\dfrac{\partial\pi_i}{\partial z_j}=\pi_i\,\dfrac{\partial\ln\pi_i}{\partial z_j}$.
4. Substitute step 3 into step 2: $\dfrac{\partial J}{\partial z_j}=\sum_i\pi_i\left[r_i\,\dfrac{\partial\ln\pi_i}{\partial z_j}\right]$.
5. Read step 4 again. It has the shape "sum over answers of probability times something". That is an expected value: the long-run average of the something when answers are sampled from the policy. So $\dfrac{\partial J}{\partial z_j}=\mathbb E\!\left[r\,\dfrac{\partial\ln\pi}{\partial z_j}\right]$. We can estimate it by sampling answers, without knowing the reward of any answer we did not sample. This is the estimator Williams (1992) named REINFORCE ([Sources](#sources), item 8).
6. Now the softmax. $\pi_i=\dfrac{e^{z_i}}{\sum_k e^{z_k}}$, so $\ln\pi_i=z_i-\ln\sum_k e^{z_k}$.
7. Differentiate $\ln\pi_i$ with respect to $z_j$. The first term $z_i$ gives 1 if $i=j$ and 0 otherwise; write that as $\mathbf 1[i=j]$, read "one if i equals j, else zero". For the second term use the rule for $\ln u$ again with $u=\sum_k e^{z_k}$: only the term $e^{z_j}$ of the sum depends on $z_j$, and its derivative is $e^{z_j}$ itself, so the second term gives $\dfrac{e^{z_j}}{\sum_k e^{z_k}}=\pi_j$. So $\dfrac{\partial\ln\pi_i}{\partial z_j}=\mathbf 1[i=j]-\pi_j$.
8. Substitute step 7 into step 4: $\dfrac{\partial J}{\partial z_j}=\sum_i\pi_i\,r_i\,(\mathbf 1[i=j]-\pi_j)=\pi_j r_j-\pi_j\sum_i\pi_i r_i=\pi_j r_j-\pi_j J$.
9. Factor: $\dfrac{\partial J}{\partial z_j}=\pi_j\,(r_j-J)$.

**Worked by hand.** The bandit of 4B.8: $\pi=(0.5,0.3,0.2)$, $r=(2,0,-1)$, $J=0.8$.

- Answer `a`: $0.5\times(2-0.8)=0.5\times1.2=0.6$.
- Answer `b`: $0.3\times(0-0.8)=0.3\times(-0.8)=-0.24$.
- Answer `c`: $0.2\times(-1-0.8)=0.2\times(-1.8)=-0.36$.

The gradient is $(0.6,-0.24,-0.36)$. Raising the logit of `a` raises $J$; raising the others lowers it. Note that `b`, with reward 0, is pushed down: 0 is below the average 0.8. The three numbers add to 0, as they must: adding the same amount to every logit changes no probability.

**Python, line by line.** Unit `policy-gradient`:

```python
import math
import random

def softmax(z):
    biggest = max(z)
    powers = [math.exp(value - biggest) for value in z]
    total = sum(powers)
    return [power / total for power in powers]

reward = [2.0, 0.0, -1.0]

def expected_reward(z):
    p = softmax(z)
    return sum(p[i] * reward[i] for i in range(3))

z = [math.log(5), math.log(3), math.log(2)]
p = softmax(z)
J = expected_reward(z)
print("p =", [round(x, 4) for x in p], " J =", round(J, 4))

formula = [p[j] * (reward[j] - J) for j in range(3)]
print("formula p_j (R_j - J)  :", [round(g, 6) for g in formula])

h = 1e-6
difference = []
for j in range(3):
    z_up = list(z)
    z_down = list(z)
    z_up[j] = z_up[j] + h
    z_down[j] = z_down[j] - h
    difference.append((expected_reward(z_up) - expected_reward(z_down)) / (2 * h))
print("finite difference      :", [round(g, 6) for g in difference])

rng = random.Random(0)
n = 100000
estimate = [0.0, 0.0, 0.0]
for _ in range(n):
    i = rng.choices([0, 1, 2], weights=p)[0]
    for j in range(3):
        indicator = 1.0 if i == j else 0.0
        estimate[j] = estimate[j] + reward[i] * (indicator - p[j])
print("average of 100000 samples:", [round(g / n, 4) for g in estimate])
```

- Lines 4 to 8: softmax. Subtracting the largest logit first keeps `math.exp` away from very large numbers and does not change the result.
- Lines 12 to 14: the expected reward as a function of the logits.
- Line 16: logits $\ln5,\ln3,\ln2$. Their softmax is $5/10,3/10,2/10$, the policy of 4B.8.
- Line 21: the formula of step 9.
- Lines 24 to 31: a check that uses no calculus. Raise one logit by a tiny $h$, lower it by $h$, and divide the change in $J$ by $2h$. This is a **finite difference**, the symmetric form of the difference quotient in [Math 3A, units B.5 and B.9](00_math_foundations_3a_change_to_gradient.md).
- Lines 34 to 41: the sampling estimate of step 5. Sample an answer `i`; for each logit `j` add reward times ($\mathbf 1[i=j]-\pi_j$); divide by the number of samples at the end.

**Predict first.** Three lines of three numbers will be printed. Which two will agree to six decimals, and which one only roughly?

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --unit policy-gradient
```

```text
p = [0.5, 0.3, 0.2]  J = 0.8
formula p_j (R_j - J)  : [0.6, -0.24, -0.36]
finite difference      : [0.6, -0.24, -0.36]
average of 100000 samples: [0.6009, -0.24, -0.3609]
```

The formula and the finite difference agree to six decimals. The sampling average agrees to about three: it is an estimate and carries noise. The [bridge section](#bridge) gets the same three numbers from PyTorch's automatic differentiation and from Chapter 43's `reinforce_loss`.

**Common mistake.** Thinking the gradient flows "through the reward" or "through the sampled answer". Neither is differentiated. The sampled answer is held fixed, the reward is a plain number, and the only thing differentiated is $\ln\pi$ of that fixed answer. Catch the mistake by looking at the code of the sampling estimate: `reward[i]` appears only as a multiplier.

**Check yourself.** Policy $(0.25,0.25,0.5)$, rewards $(4,0,0)$. Compute $J$ and the gradient.

<details><summary>Worked solution: open after your attempt</summary>

$J=0.25\times4=1$. Gradient: $0.25\times(4-1)=0.75$; $0.25\times(0-1)=-0.25$; $0.5\times(0-1)=-0.5$. Check: $0.75-0.25-0.5=0$.

</details>

Next: [4B.10 Baselines](#u-baseline).

<a id="u-baseline"></a>
## 4B.10 Baselines

> **Mental model:** Subtracting a constant from every reward changes each sample's push but not the average push. A well-chosen constant makes the samples agree with each other more.

**Plain words.** The sampling estimate of 4B.9 is noisy: each sampled answer gives a different push, and only their average is the gradient. A **baseline** is a number $b$ subtracted from the reward before it multiplies the push, so the multiplier becomes $r-b$. The multiplier $r-b$ is called the **advantage**: how much better than the baseline this answer was. Two facts matter. First, subtracting a baseline that does not depend on the sampled answer never changes the average push; this is a theorem, proved below. Second, it does change how much the individual pushes scatter around that average, and a good baseline shrinks the scatter a great deal. The scatter is measured by the **variance**: the average squared distance from the mean ([Math 4A, unit 4A.15](00_math_foundations_4a_chance_to_cross_entropy.md)). We add the variances of the three coordinates and call the total the **spread**.

**Say it aloud.** "The expected value of b times the derivative of log pi is zero." "Advantage equals reward minus baseline."

**How to think: the proof, every step.** The extra term a baseline adds to the gradient is $-b$ times $\mathbb E\!\left[\dfrac{\partial\ln\pi}{\partial z_j}\right]$. Show that the expected value is 0.

1. Write the expected value as a sum: $\mathbb E\!\left[\dfrac{\partial\ln\pi}{\partial z_j}\right]=\sum_i\pi_i\,\dfrac{\partial\ln\pi_i}{\partial z_j}$.
2. Use the log-derivative identity of 4B.9 backwards: $\pi_i\,\dfrac{\partial\ln\pi_i}{\partial z_j}=\dfrac{\partial\pi_i}{\partial z_j}$. The sum becomes $\sum_i\dfrac{\partial\pi_i}{\partial z_j}$.
3. A sum of derivatives is the derivative of the sum: $\dfrac{\partial}{\partial z_j}\sum_i\pi_i$.
4. Probabilities add to 1, whatever the logits are: $\sum_i\pi_i=1$. The derivative of the constant 1 is 0.
5. So the expected value is 0, and $b$ times 0 is 0. The average push is unchanged for every constant $b$.

You can also see it with the softmax formula: $\sum_i\pi_i(\mathbf 1[i=j]-\pi_j)=\pi_j-\pi_j=0$.

**Worked by hand.** Policy $(0.5,0.3,0.2)$, rewards $(2,0,-1)$. The push of a sampled answer $i$ is $(r_i-b)$ times the list $(\mathbf 1[i=1]-0.5,\ \mathbf 1[i=2]-0.3,\ \mathbf 1[i=3]-0.2)$.

With $b=0$:

- sample `a`: $2\times(0.5,-0.3,-0.2)=(1.0,-0.6,-0.4)$
- sample `b`: $0\times(-0.5,0.7,-0.2)=(0,0,0)$
- sample `c`: $-1\times(-0.5,-0.3,0.8)=(0.5,0.3,-0.8)$

Average with the policy's probabilities: first coordinate $0.5\times1.0+0.3\times0+0.2\times0.5=0.6$; second $0.5\times(-0.6)+0+0.2\times0.3=-0.24$; third $0.5\times(-0.4)+0+0.2\times(-0.8)=-0.36$. The gradient of 4B.9.

With $b=0.8$, the mean reward:

- sample `a`: $1.2\times(0.5,-0.3,-0.2)=(0.6,-0.36,-0.24)$
- sample `b`: $-0.8\times(-0.5,0.7,-0.2)=(0.4,-0.56,0.16)$
- sample `c`: $-1.8\times(-0.5,-0.3,0.8)=(0.9,0.54,-1.44)$

Average: first coordinate $0.3+0.12+0.18=0.6$; second $-0.18-0.168+0.108=-0.24$; third $-0.12+0.048-0.288=-0.36$. The same gradient, from three different pushes.

**Python, line by line.** Unit `baseline`:

```python
p = [0.5, 0.3, 0.2]

def moments(reward, b):
    samples = []
    for i in range(3):
        g = []
        for j in range(3):
            indicator = 1.0 if i == j else 0.0
            g.append((reward[i] - b) * (indicator - p[j]))
        samples.append(g)
    mean = [sum(p[i] * samples[i][j] for i in range(3)) for j in range(3)]
    spread = 0.0
    for i in range(3):
        for j in range(3):
            spread = spread + p[i] * (samples[i][j] - mean[j]) ** 2
    return mean, spread

reward = [2.0, 0.0, -1.0]
size = []
for i in range(3):
    total = 0.0
    for j in range(3):
        indicator = 1.0 if i == j else 0.0
        total = total + (indicator - p[j]) ** 2
    size.append(total)
best = sum(p[i] * reward[i] * size[i] for i in range(3)) / sum(p[i] * size[i] for i in range(3))
print(f"best constant baseline = {best:.6f}")
for label, b in [("no baseline", 0.0), ("mean reward", 0.8), ("best constant", best)]:
    mean, spread = moments(reward, b)
    print(f"{label:13} b = {b:8.4f}  mean gradient {[round(m, 4) for m in mean]}  spread {spread:.4f}")
shifted = [12.0, 10.0, 9.0]
for label, b in [("no baseline", 0.0), ("mean reward", 10.8)]:
    mean, spread = moments(shifted, b)
    print(f"{label:13} b = {b:8.4f}  mean gradient {[round(m, 4) for m in mean]}  spread {spread:.4f}")
```

- Lines 3 to 16: `moments` lists the push for each of the three possible samples (lines 5 to 10), averages them with the policy's probabilities (line 11), and adds up probability times squared distance from that average (lines 12 to 15). Because it goes through every possible sample, the result is exact; no sampling is involved.
- Lines 19 to 26 compute the constant baseline with the smallest spread. Its formula is $b^*=\mathbb E[r\,\lVert g\rVert^2]/\mathbb E[\lVert g\rVert^2]$, where $\lVert g\rVert^2$ is the squared length of the list $(\mathbf 1[i=j]-\pi_j)$ for sample $i$; Chapter 43 §43.2 states it.
- Lines 28 to 30 try three baselines on the rewards $(2,0,-1)$.
- Lines 31 to 34 add 10 to every reward and try two baselines.

Why does the formula for $b^*$ minimise the spread? Let $g$ be the list of derivatives of $\ln\pi$ for a sampled answer, and let $\mu=\mathbb E[(r-b)g]$. The proof above says $\mu$ does not depend on $b$. The squared length $\lVert g\rVert^2$ is the sum of its squared coordinates. Expanding the squared distance gives

$$S(b)=\mathbb E[\lVert(r-b)g-\mu\rVert^2]
=\mathbb E[(r-b)^2\lVert g\rVert^2]-\lVert\mu\rVert^2.$$

Hold the policy fixed and differentiate with respect to $b$:

$$S'(b)=-2\mathbb E[(r-b)\lVert g\rVert^2]=0,
\qquad b\,\mathbb E[\lVert g\rVert^2]=\mathbb E[r\lVert g\rVert^2].$$

Divide by $\mathbb E[\lVert g\rVert^2]$ to get the code's ratio. Say it as "reward weighted by squared gradient length, divided by mean squared gradient length". The second derivative is $2\mathbb E[\lVert g\rVert^2]>0$ for this policy, so this stationary point is the minimum. If that denominator is zero, every gradient is zero and every baseline has the same zero spread.

**Predict first.** Will the mean gradient differ between the rows? Will the mean-reward baseline give the smallest spread in the first block?

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --unit baseline
```

```text
best constant baseline = 0.296774
no baseline   b =   0.0000  mean gradient [0.6, -0.24, -0.36]  spread 0.4088
mean reward   b =   0.8000  mean gradient [0.6, -0.24, -0.36]  spread 0.5112
best constant b =   0.2968  mean gradient [0.6, -0.24, -0.36]  spread 0.3542
no baseline   b =   0.0000  mean gradient [0.6, -0.24, -0.36]  spread 66.0888
mean reward   b =  10.8000  mean gradient [0.6, -0.24, -0.36]  spread 0.5112
```

Every row has the same mean gradient: the theorem. The spreads differ, and not in the way most people guess. For the rewards $(2,0,-1)$ the mean-reward baseline makes the spread *larger* (0.5112 against 0.4088); the best constant, 0.2968, makes it smaller (0.3542). Chapter 43's second probe prints the same three numbers. For the rewards $(12,10,9)$ the picture is different: without a baseline the spread is 66.0888, and the mean-reward baseline cuts it to 0.5112, a factor of about 129. A learned reward model can have a large common level because Bradley–Terry does not identify its additive offset (4B.5). A baseline removes that level. Its scale is different: multiplying score differences changes preference probabilities under the fixed sigmoid. The growing weights on separable pairs in 4B.7 do not imply scale invariance. A baseline near the mean is a good practical choice; it is not the best possible one in every case.

**Common mistake.** Computing the baseline from the same sampled answer it is subtracted from, and still calling the estimate unbiased. The proof needs $b$ to be the same number whichever answer was sampled. If you use the mean of a batch that includes the sample itself, the gradient is shrunk by the factor $(G-1)/G$ for a batch of $G$ (Chapter 43 §43.2 prints 0.75 for $G=4$). The direction is unchanged, so it still trains, but say "scaled", not "unbiased". The reason for the factor, in three steps. (1) The batch mean is $\bar r=\tfrac1G(r_1+\dots+r_G)$, so the multiplier of sample $i$'s push is $r_i-\bar r=r_i-\tfrac1G r_i-\tfrac1G\sum_{k\ne i}r_k$. (2) The pieces $\tfrac1G r_k$ with $k\ne i$ come from *other* samples, drawn independently of sample $i$; multiplied by sample $i$'s push they average to 0, by the theorem above (a number that does not depend on the sampled answer, times the push, has mean 0). (3) What is left is $\left(1-\tfrac1G\right)r_i$ times the push, whose average is $\tfrac{G-1}{G}$ times the gradient. A count over every possible batch of the three-answer bandit confirms it: the ratio of the average estimate to the true gradient is exactly 0.5 for $G=2$ and 0.75 for $G=4$, in all three coordinates (my own enumeration, `runs/review_20261208/review-new4/check_posttrain.txt`). Catch the mistake by asking: would $b$ be different if this sample had been a different answer?

**Check yourself.** Rewards $(102,100,99)$, same policy. Without computing a spread: is the mean gradient different from $(0.6,-0.24,-0.36)$? Which baseline would you subtract?

<details><summary>Worked solution: open after your attempt</summary>

The mean gradient is the same. These rewards are the old ones plus 100, and adding 100 to every reward is subtracting the baseline $-100$, which leaves the mean unchanged. In numbers: $J=100.8$ and $\pi_j(r_j-J)$ gives $0.5\times1.2$, $0.3\times(-0.8)$, $0.2\times(-1.8)$ again. A baseline near 100, for example the mean reward 100.8, removes the large common level; with $b=100.8$ the pushes are exactly those of the second hand example, with spread 0.5112.

</details>

Next: [4B.11 KL divergence](#u-kl).

<a id="u-kl"></a>
## 4B.11 KL divergence between two small distributions

> **Mental model:** KL divergence measures how far one list of probabilities has moved from another. Zero means identical. It is not symmetric: the first-named distribution does the weighting.

**Plain words.** During RL the policy moves. We need a number for "how far has it moved from where it started". The starting model is kept as a frozen copy called the **reference policy**, $\pi_\text{ref}$. The **KL divergence** from the reference to the policy is that number. For each answer, take the logarithm of the ratio "policy's probability over reference's probability". Then average those logarithms, weighting each answer by the *policy's* probability. The result is 0 when the two lists are equal and positive otherwise. That it is never negative is a theorem called Gibbs' inequality; [Chapter 16 §16.6](16_probability_and_information_theory.md) proves it, and MacKay's textbook is a standard reference ([Sources](#sources), secondary). With natural logarithms the unit is the **nat**.

**Say it aloud.** $\text{KL}(\pi\,\|\,\pi_\text{ref})=\sum_y\pi(y)\ln\dfrac{\pi(y)}{\pi_\text{ref}(y)}$ is read "K L of pi from pi ref equals the sum over y of pi of y times the log of pi of y over pi ref of y". The double bar is read "from" or "relative to". Say the order every time: "KL of the policy from the reference."

**How to think.**

1. Which list is the policy (first, does the weighting) and which is the reference (second)?
2. For each answer: ratio, then natural logarithm, then times the policy's probability.
3. Add the terms. Some terms are negative; the total is not.
4. Sanity check: equal lists must give 0.

**Worked by hand.** Policy $(0.8,0.1,0.1)$, reference $(0.5,0.3,0.2)$.

- `a`: ratio $0.8/0.5=1.6$; $\ln1.6\approx0.4700$; times 0.8: $+0.3760$.
- `b`: ratio $0.1/0.3=1/3\approx0.3333$; $\ln(1/3)\approx-1.0986$; times 0.1: $-0.1099$.
- `c`: ratio $0.1/0.2=0.5$; $\ln0.5\approx-0.6931$; times 0.1: $-0.0693$.

Sum: $0.3760-0.1099-0.0693=0.1968$ nats.

**Python, line by line.** Unit `kl`:

```python
import math
policy = [0.8, 0.1, 0.1]
reference = [0.5, 0.3, 0.2]
kl = 0.0
for i in range(3):
    term = policy[i] * math.log(policy[i] / reference[i])
    print(f"{policy[i]} x ln({policy[i]} / {reference[i]}) = {term:+.4f}")
    kl = kl + term
print(f"KL(policy || reference) = {kl:.4f} nats")
reverse = sum(reference[i] * math.log(reference[i] / policy[i]) for i in range(3))
print(f"KL(reference || policy) = {reverse:.4f} nats")
same = sum(reference[i] * math.log(reference[i] / reference[i]) for i in range(3))
print(f"KL(reference || reference) = {same:.4f} nats")
```

- Lines 5 to 8: the three terms and their running sum.
- Line 10 swaps the roles: the reference does the weighting.
- Line 12 measures the reference from itself.

**Predict first.** Will the swapped KL equal 0.1968?

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --unit kl
```

```text
0.8 x ln(0.8 / 0.5) = +0.3760
0.1 x ln(0.1 / 0.3) = -0.1099
0.1 x ln(0.1 / 0.2) = -0.0693
KL(policy || reference) = 0.1968 nats
KL(reference || policy) = 0.2332 nats
KL(reference || reference) = 0.0000 nats
```

Swapped, the value is 0.2332, not 0.1968. KL is not a distance in the everyday sense; the order matters. RLHF uses the policy first, because the answers are sampled from the policy.

**Common mistake.** Swapping the two arguments. A second version of the same mistake is weighting by the wrong list in code: `reference[i] * math.log(policy[i] / reference[i])` computes neither KL. Catch both by checking a case you did by hand; this pair gives 0.1968 in the order used by RLHF.

**Check yourself.** Policy $(1,0,0)$: it always answers `a`. Reference $(0.5,0.3,0.2)$. What is the KL of the policy from the reference? Use the rule that a term with policy probability 0 contributes 0.

<details><summary>Worked solution: open after your attempt</summary>

Only the first term counts: $1\times\ln(1/0.5)=\ln2\approx0.6931$ nats. A policy that puts everything on an answer the reference gave half the time is 0.69 nats away. Had it put everything on `c`, the value would be $\ln(1/0.2)=\ln5\approx1.6094$: collapsing onto an answer the reference found unlikely costs more.

</details>

Next: [4B.12 The KL penalty](#u-kl-optimum).

<a id="u-kl-optimum"></a>
## 4B.12 The KL penalty, beta, and the closed-form optimum

> **Mental model:** The policy is on a leash tied to the reference. Reward pulls it away; the KL penalty pulls it back. Beta is the stiffness of the leash, and the best policy is the reference re-weighted by e to the reward over beta.

**Plain words.** If we only maximise expected reward, any policy supported only on highest-scoring answers is optimal. If only one answer has the highest score, it gets all the probability. That is rarely wanted, and it is dangerous when the reward comes from a learned model that is only reliable near the answers it was trained on (4B.7). So RLHF maximises a different quantity: expected reward minus a penalty for moving away from the reference. The penalty is $\beta$ times the KL of 4B.11. Here $\beta>0$, and it is chosen by the person running the training. It is a price: one nat of KL costs $\beta$ units of reward. A large $\beta$ keeps the policy near the reference. A small $\beta$ lets it chase reward.

For the closed form below, assume a finite answer set, finite rewards, $\beta>0$, and a reference probability $q_i>0$ for every allowed answer. If the reference gives an answer probability zero, exclude it from this set: assigning it positive probability would give infinite KL. At $\beta=0$, maximise reward alone as above; the exponential formula divides by zero. A negative $\beta$ rewards movement instead of penalising it, so the maximality proof below does not apply.

**Say it aloud.** $J_\beta(\pi)=\sum_y\pi(y)\,r(y)-\beta\,\text{KL}(\pi\,\|\,\pi_\text{ref})$ is read "J beta of pi equals expected reward minus beta times K L of pi from pi ref". The best policy is $\pi^*(y)=\dfrac{\pi_\text{ref}(y)\,e^{r(y)/\beta}}{Z}$, read "pi star of y equals pi ref of y times e to the r of y over beta, divided by Z", where $Z$ is the sum of the numerators over all answers. A formula like this, which gives the answer directly without a search, is called a **closed form**.

**How to think: why that policy is the best, every step.** Write $q_i$ for the reference probability of answer $i$ and $\pi^*_i=q_i e^{r_i/\beta}/Z$.

1. Solve the definition of $\pi^*$ for the reward. Take logarithms: $\ln\pi^*_i=\ln q_i+\dfrac{r_i}{\beta}-\ln Z$. Rearrange: $r_i=\beta\ln\dfrac{\pi^*_i}{q_i}+\beta\ln Z$.
2. Take any policy $\pi$ and write its objective: $J_\beta(\pi)=\sum_i\pi_i r_i-\beta\sum_i\pi_i\ln\dfrac{\pi_i}{q_i}$.
3. Substitute step 1 for $r_i$: $J_\beta(\pi)=\sum_i\pi_i\left[\beta\ln\dfrac{\pi^*_i}{q_i}+\beta\ln Z\right]-\beta\sum_i\pi_i\ln\dfrac{\pi_i}{q_i}$.
4. The term $\beta\ln Z$ is the same for every $i$, and $\sum_i\pi_i=1$, so it comes out as $\beta\ln Z$.
5. Combine the two remaining sums using $\ln\dfrac{\pi^*_i}{q_i}-\ln\dfrac{\pi_i}{q_i}=\ln\dfrac{\pi^*_i}{\pi_i}=-\ln\dfrac{\pi_i}{\pi^*_i}$. They become $-\beta\sum_i\pi_i\ln\dfrac{\pi_i}{\pi^*_i}=-\beta\,\text{KL}(\pi\,\|\,\pi^*)$.
6. So for every policy, $J_\beta(\pi)=\beta\ln Z-\beta\,\text{KL}(\pi\,\|\,\pi^*)$.
7. A KL is never negative and is 0 only when the two lists are equal (4B.11). Since $\beta>0$, $J_\beta(\pi)$ is at most $\beta\ln Z$, and it reaches that value only at $\pi=\pi^*$.

That is the whole proof. Chapter 24 §24.7 step (i) reaches the same formula a second way.

*Where would you get the formula from, if nobody told you?* The proof above checks a given answer; it does not show how to find it. Here is the finding, in words; unit 4B.14 does the calculus. At the best policy, no small move of probability from one answer to another can raise $J_\beta$. Moving a little probability onto answer $i$ gains its reward $r_i$ and costs $\beta$ times its log ratio $\ln(\pi_i/q_i)$ (4B.14 calls the difference the answer's *signal*). If two answers had different signals, moving probability from the lower to the higher would raise $J_\beta$. So at the best policy every answer has the same signal: $r_i-\beta\ln\dfrac{\pi_i}{q_i}=c$ for one constant $c$. Solve for $\pi_i$: $\ln\dfrac{\pi_i}{q_i}=\dfrac{r_i-c}{\beta}$, so $\pi_i=q_i\,e^{r_i/\beta}\,e^{-c/\beta}$. The last factor is the same for every answer; it is whatever makes the probabilities add to 1, which is $1/Z$. That is the formula. You can see the equal signals in numbers in 4B.14's hand example: 1.4032 for all three answers.

**Worked by hand.** Reference $(0.5,0.3,0.2)$, rewards $(2,0,-1)$, $\beta=1$. Numerators: $0.5\times e^{2}\approx3.6945$; $0.3\times e^{0}=0.3$; $0.2\times e^{-1}\approx0.0736$. $Z\approx3.6945+0.3+0.0736=4.0681$. Policy: $3.6945/4.0681\approx0.9082$; $0.3/4.0681\approx0.0737$; $0.0736/4.0681\approx0.0181$. Its objective is $\beta\ln Z\approx\ln4.0681\approx1.4032$.

**Python, line by line.** Unit `kl-optimum`:

```python
import math
reference = [0.5, 0.3, 0.2]
reward = [2.0, 0.0, -1.0]
for beta in [10.0, 1.0, 0.5, 0.1]:
    weights = [reference[i] * math.exp(reward[i] / beta) for i in range(3)]
    Z = sum(weights)
    best = [w / Z for w in weights]
    expected = sum(best[i] * reward[i] for i in range(3))
    kl = sum(best[i] * math.log(best[i] / reference[i]) for i in range(3))
    print(f"beta {beta:4.1f}: policy {[round(x, 4) for x in best]}  E[r] {expected:.4f}  KL {kl:.4f}  "
          f"E[r] - beta KL {expected - beta * kl:.4f}  beta ln Z {beta * math.log(Z):.4f}")
beta = 1.0
print(f"at beta 1.0 the reference itself scores {0.8 - beta * 0.0:.4f}")
print(f"at beta 1.0 'always answer a' scores {2.0 - beta * math.log(1 / 0.5):.4f}")
```

- Line 5: the numerators $q_i e^{r_i/\beta}$.
- Lines 6 and 7: $Z$ and the best policy.
- Lines 8 and 9: its expected reward and its KL from the reference.
- Lines 10 and 11 print the objective two ways: as reward minus $\beta$ times KL, and as $\beta\ln Z$. Step 6 says they must agree.
- Lines 13 and 14 score two other policies at $\beta=1$: the reference itself, and "always answer `a`".

**Predict first.** At which $\beta$ is the best policy closest to the reference? At $\beta=1$, does "always answer `a`" beat the best policy?

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --unit kl-optimum
```

```text
beta 10.0: policy [0.5594, 0.2748, 0.1658]  E[r] 0.9531  KL 0.0076  E[r] - beta KL 0.8771  beta ln Z 0.8771
beta  1.0: policy [0.9082, 0.0737, 0.0181]  E[r] 1.7983  KL 0.3951  E[r] - beta KL 1.4032  beta ln Z 1.4032
beta  0.5: policy [0.9882, 0.0109, 0.001]  E[r] 1.9753  KL 0.6319  E[r] - beta KL 1.6594  beta ln Z 1.6594
beta  0.1: policy [1.0, 0.0, 0.0]  E[r] 2.0000  KL 0.6931  E[r] - beta KL 1.9307  beta ln Z 1.9307
at beta 1.0 the reference itself scores 0.8000
at beta 1.0 'always answer a' scores 1.3069
```

At $\beta=10$ the policy has barely moved: KL 0.0076. At $\beta=0.1$ it is, to four decimals, "always `a`": KL 0.6931, the $\ln2$ of the last Check yourself. In between, $\beta$ sets the mix. At $\beta=1$ the best policy scores 1.4032; the reference scores 0.8 and "always `a`" scores 1.3069. "Always `a`" earns more reward (2 against 1.7983) but pays 0.6931 for the distance and ends lower.

**Common mistake.** Reading $\beta$ backwards: "bigger beta, bigger change". $\beta$ multiplies the penalty, so a bigger $\beta$ means a smaller change. Catch it with the two extremes: as $\beta$ grows without limit, $e^{r/\beta}$ approaches $e^0=1$ and the policy is the reference; as $\beta$ approaches 0 the largest reward wins everything.

**Check yourself.** Reference $(0.5,0.5)$, rewards $(1,0)$, $\beta=1$. Find the best policy.

<details><summary>Worked solution: open after your attempt</summary>

Numerators: $0.5\times e^{1}\approx1.3591$ and $0.5\times e^{0}=0.5$. $Z\approx1.8591$. Policy: $1.3591/1.8591\approx0.7311$ and $0.5/1.8591\approx0.2689$. Notice $0.7311\approx\sigma(1)$: with two answers and an even reference, the best policy is the sigmoid of the reward difference over $\beta$.

</details>

Next: [4B.13 PPO's clipped objective](#u-ppo-clip).

<a id="u-ppo-clip"></a>
## 4B.13 PPO's clipped objective

> **Mental model:** Reuse the same samples for several updates, but stop paying for improvement once an answer's probability has moved 20% in the helpful direction.

**Plain words.** Sampling answers from a language model is the expensive part of RL. The policy gradient of 4B.9 uses each batch of samples for one update, then throws it away, because after the update the samples no longer come from the current policy. **PPO**, Proximal Policy Optimization (Schulman and colleagues 2017; [Sources](#sources), item 5), reuses a batch for several updates. Its abstract says the new objective "enables multiple epochs of minibatch updates". To keep that safe it does two things. It weights each sampled answer by a **ratio**: the answer's probability under the current policy divided by its probability under the policy that sampled it. And it **clips** the ratio: values outside the range from $1-\epsilon$ to $1+\epsilon$ are replaced by the nearest end of the range. The paper gives $\epsilon=0.2$ as its example value (its Section 3: "say, $\epsilon=0.2$"). The objective for one sample is the smaller of the unclipped and the clipped product with the advantage.

*Why a ratio, and why it is the right weight.* The samples were drawn from the old policy, but we want an average under the current one. Multiplying by the ratio converts one into the other. For any quantity $f$: $\sum_y\pi_\text{old}(y)\,\dfrac{\pi(y)}{\pi_\text{old}(y)}\,f(y)=\sum_y\pi(y)\,f(y)$, because $\pi_\text{old}(y)$ cancels. In words: an answer the current policy gives twice as often as the old one did is counted twice. This re-weighting is called **importance sampling**. With $f$ the advantage, the average of $\rho A$ over old samples is the current policy's expected advantage, and its gradient at the starting point (every $\rho=1$) is exactly the policy gradient of 4B.9. Check on the bandit, sampling policy $(0.5,0.3,0.2)$, advantages $r-0.8$: the gradient of the average of $\rho A$ with respect to the logits is $(0.6,-0.24,-0.36)$ (finite differences, `runs/review_20261208/review-new4/check_posttrain.txt`). So the first PPO update on a batch is a policy-gradient update; the ratio and the clip only matter for the second and later updates on the same batch. The PPO paper says the same of its clipped objective: it equals the unclipped one "to first order" around the old policy (its Section 3).

*The paper's letters.* When you open the paper, its equation 7 reads $L^{CLIP}(\theta)=\hat{\mathbb E}_t\big[\min\big(r_t(\theta)\hat A_t,\ \text{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t\big)\big]$. The paper's $r_t(\theta)$ is the **ratio**, not a reward; this lesson writes $\rho$ for it so that $r$ can keep meaning reward. $\hat A_t$ ("A hat t") is an estimate of the advantage at time step $t$, the hat on $\mathbb E$ means "average over the sampled batch", and $\theta$ ("theta") stands for the policy's weights. The paper's time step $t$ is one token for a language model; here an answer is a single step.

**Say it aloud.** $L=\min\big(\rho A,\ \text{clip}(\rho,1-\epsilon,1+\epsilon)\,A\big)$ is read "L equals the minimum of rho times A, and clip of rho between one minus epsilon and one plus epsilon, times A". $\rho$ is the Greek letter rho, the ratio. $A$ is the advantage of 4B.10. $\epsilon$ is epsilon.

**How to think.**

1. Compute the ratio: new probability over old probability. At the first update it is 1.
2. Is the advantage positive (a good answer) or negative (a bad one)?
3. Has the ratio already moved in the helpful direction, beyond the range? Helpful means up for a good answer, down for a bad one. If yes, the objective is flat there: no reward for going further.
4. Has the ratio moved in the harmful direction? Then the unclipped product is the smaller one, the minimum picks it, and the full gradient pushes back.

**Worked by hand.** $\epsilon=0.2$, so the range is 0.8 to 1.2. An answer had probability 0.5 when it was sampled and has 0.65 now: $\rho=0.65/0.5=1.3$.

- Good answer, $A=+1$, $\rho=1.3$: unclipped $1.3$; clipped $1.2\times1=1.2$; minimum $1.2$. Clipped: the answer is already more than 20% more likely, and more earns nothing.
- Good answer, $A=+1$, $\rho=0.5$: unclipped $0.5$; clipped $0.8$; minimum $0.5$. Unclipped: a good answer became less likely, and the objective still rises with $\rho$, so the gradient pushes it back up.
- Bad answer, $A=-1$, $\rho=0.5$: unclipped $-0.5$; clipped $-0.8$; minimum $-0.8$. Clipped: the bad answer is already much less likely, and less earns nothing.
- Bad answer, $A=-1$, $\rho=1.3$: unclipped $-1.3$; clipped $-1.2$; minimum $-1.3$. Unclipped: a bad answer became more likely, and the full penalty applies.

**Python, line by line.** Unit `ppo-clip`:

```python
epsilon = 0.2

def clip(x, low, high):
    return max(low, min(x, high))

old_p = 0.5
new_p = 0.65
print(f"ratio = new / old = {new_p} / {old_p} = {new_p / old_p:.2f}")
cases = [(1.0, 1.0), (1.1, 1.0), (1.3, 1.0), (0.5, 1.0), (1.0, -1.0), (0.9, -1.0), (0.5, -1.0), (1.3, -1.0)]
print("ratio  advantage  ratio x A  clipped x A  objective  which")
for ratio, advantage in cases:
    plain = ratio * advantage
    clipped = clip(ratio, 1 - epsilon, 1 + epsilon) * advantage
    objective = min(plain, clipped)
    which = "same" if plain == clipped else ("clipped" if objective == clipped else "unclipped")
    print(f"{ratio:5.2f}  {advantage:+9.1f}  {plain:+9.2f}  {clipped:+11.2f}  {objective:+9.2f}  {which}")
```

- Lines 3 and 4: `clip`. `min(x, high)` returns the smaller of its arguments, so it cuts `x` down to `high`; `max(low, ...)` lifts the result up to `low` [from docs](https://docs.python.org/3/library/functions.html).
- Lines 6 to 8: the ratio of the hand example.
- Lines 11 to 16: eight cases. Line 14 is the objective. Line 15 names which of the two products the minimum picked.

**Predict first.** For each of the eight rows write "same", "clipped" or "unclipped".

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --unit ppo-clip
```

```text
ratio = new / old = 0.65 / 0.5 = 1.30
ratio  advantage  ratio x A  clipped x A  objective  which
 1.00       +1.0      +1.00        +1.00      +1.00  same
 1.10       +1.0      +1.10        +1.10      +1.10  same
 1.30       +1.0      +1.30        +1.20      +1.20  clipped
 0.50       +1.0      +0.50        +0.80      +0.50  unclipped
 1.00       -1.0      -1.00        -1.00      -1.00  same
 0.90       -1.0      -0.90        -0.90      -0.90  same
 0.50       -1.0      -0.50        -0.80      -0.80  clipped
 1.30       -1.0      -1.30        -1.20      -1.30  unclipped
```

![PPO's clipped objective as a function of the ratio, for a positive and a negative advantage](figures/nn4b_clip.png)

The figure draws the two columns of the table as curves. Left, a good answer: the objective rises with the ratio and goes flat above 1.2. Right, a bad answer: it falls with the ratio and is flat below 0.8. In both panels the flat part is on the helpful side. The [bridge section](#bridge) gets four of these rows from Chapter 43's `clipped_surrogate`. PPO as used in practice adds a learned baseline called a value model; [Chapter 43 §43.4 and §43.5](43_rl_for_post_training.md) build it.

**Common mistake.** Saying "PPO clips the ratio, so the policy cannot move more than 20%". The clip only removes the *incentive* to move further in the helpful direction on these samples. Nothing forces the ratio to stay inside the range, and on the harmful side there is no clip at all. Catch the mistake by reading rows 4 and 8 of the table: the ratio is far outside the range and the objective is the unclipped product.

**Check yourself.** $\epsilon=0.2$. An answer with advantage $+2$ has $\rho=1.5$. What is the objective, and is there any gradient pushing $\rho$ higher?

<details><summary>Worked solution: open after your attempt</summary>

Unclipped: $1.5\times2=3.0$. Clipped: $1.2\times2=2.4$. Minimum: $2.4$, the clipped product. The clipped product does not depend on $\rho$ while $\rho$ is above 1.2, so its derivative with respect to $\rho$ is 0: no push higher from this sample.

</details>

Next: [4B.14 RLHF as a pipeline](#u-rlhf-loop).

<a id="u-rlhf-loop"></a>
## 4B.14 RLHF as a pipeline

> **Mental model:** Three stages, three kinds of data. Demonstrations teach the format. Comparisons train a judge. The judge's scores, held on a leash, tune the model.

**Plain words.** RLHF chains the pieces you now have.

1. **Supervised fine-tuning** (4B.2 to 4B.4). Data: prompts with demonstrated answers. Result: a model that answers in the chat format. A frozen copy becomes the reference policy.
2. **Reward model** (4B.5 to 4B.7). Data: pairs of the model's own answers with a human's choice. Result: a network that gives any answer one score.
3. **Policy optimisation** (4B.8 to 4B.13). Data: answers the policy samples itself, scored by the reward model. Result: a tuned policy that maximises the score minus $\beta$ times its KL from the reference.

![The RLHF pipeline: pre-trained model, supervised fine-tuning, reward model, policy optimisation](figures/nn4b_pipeline.png)

**Where it comes from.** Four papers built this pipeline, in this order ([Sources](#sources), items 1 to 4). Christiano and colleagues (2017) trained agents in games and simulated robots from "(non-expert) human preferences between pairs of trajectory segments" instead of a programmed reward. Ziegler and colleagues (2019) carried the idea to pre-trained language models, to "apply reward learning to four natural language tasks". Stiennon and colleagues (2020) used it for summarisation: they "train a model to predict the human-preferred summary, and use that model as a reward function to fine-tune a summarization policy using reinforcement learning". Ouyang and colleagues (2022), the InstructGPT paper, describe all three stages for a general assistant: demonstrations used "to fine-tune GPT-3 using supervised learning", then "rankings of model outputs, which we use to further fine-tune this supervised model using reinforcement learning from human feedback". The policy optimiser in the last three is PPO (4B.13); each paper says so in its method section (Ziegler: "the PPO2 version of Proximal Policy Optimization"). The preference model in stage 2 is the one of 4B.5: Christiano and colleagues write that their predictor "follows the Bradley-Terry model (Bradley and Terry, 1952) for estimating score functions from pairwise preferences".

**Say it aloud.** "SFT, then a reward model, then policy optimisation against the reward model with a KL penalty to the SFT model." Practise drawing the four boxes and the dashed arrow from memory.

**How to think: one update of stage 3.** The quantity to raise is $J_\beta=\sum_i\pi_i r_i-\beta\,\text{KL}(\pi\,\|\,\pi_\text{ref})$. Its gradient has the shape of 4B.9 with a changed reward.

1. Write $k_i=\ln\dfrac{\pi_i}{q_i}$, so $\text{KL}=\sum_i\pi_i k_i$.
2. Differentiate the KL with the product rule: $\dfrac{\partial\,\text{KL}}{\partial z_j}=\sum_i\dfrac{\partial\pi_i}{\partial z_j}k_i+\sum_i\pi_i\dfrac{\partial k_i}{\partial z_j}$.
3. In the second sum, $\dfrac{\partial k_i}{\partial z_j}=\dfrac{\partial\ln\pi_i}{\partial z_j}$ because the reference does not change. So the second sum is $\sum_i\pi_i\dfrac{\partial\ln\pi_i}{\partial z_j}$, which is 0 by the proof of 4B.10.
4. The first sum is the policy gradient of 4B.9 with $k_i$ in the place of the reward: $\pi_j(k_j-\text{KL})$.
5. So $\dfrac{\partial J_\beta}{\partial z_j}=\pi_j\big[(r_j-\beta k_j)-(J-\beta\,\text{KL})\big]$. This is 4B.9's formula with each answer's reward replaced by the **signal** $r_j-\beta\ln\dfrac{\pi_j}{q_j}$: the reward, minus a charge for every answer the policy already favours more than the reference does.

So one update is: sample answers; give each its signal; subtract a baseline; push each sampled answer's logit pattern in proportion; step.

This signal is not a device of this lesson. It is the reward the papers hand to PPO. Ziegler and colleagues write it as their equation 2, $R(x,y)=r(x,y)-\beta\log\dfrac{\pi(y|x)}{\rho(y|x)}$, where their $\rho$ is the language model they start from (their letter for the reference; not the ratio of 4B.13). Stiennon and colleagues write "the full reward" as $R(x,y)=r_\theta(x,y)-\beta\log[\pi^{RL}_\phi(y|x)/\pi^{SFT}(y|x)]$. Ouyang and colleagues "add a per-token KL penalty from the SFT model at each token", to limit over-optimisation of the reward model. The vertical bar in $\pi(y|x)$ is read "given": the probability of answer $y$ given prompt $x$. (Read in the papers' PDFs for this review; the lines are in `runs/review_20261208/review-new4/attributions_posttrain.txt`.)

**Worked by hand.** Start at the reference, $\pi=q=(0.5,0.3,0.2)$, rewards $(2,0,-1)$, $\beta=1$. Every $k_i=\ln1=0$, so the signals are the rewards and the gradient is the one from 4B.9: $(0.6,-0.24,-0.36)$. Now jump to the best policy of 4B.12, $(0.9082,0.0737,0.0181)$. Signal of `a`: $2-\ln(0.9082/0.5)\approx2-0.5969=1.4031$. Signal of `b`: $0-\ln(0.0737/0.3)\approx0+1.4038=1.4038$. Signal of `c`: $-1-\ln(0.0181/0.2)\approx-1+2.4024=1.4024$. The differences in the last digits come from rounding the probabilities to four decimals; with unrounded probabilities all three signals are equal, and equal to $\beta\ln Z\approx1.4032$. The gradient $\pi_j(\text{signal}_j-\text{mean signal})$ is therefore 0 in every coordinate: the policy stops moving exactly at the closed-form optimum. (Step 1 of 4B.12 said the same thing: $r_i-\beta\ln(\pi^*_i/q_i)=\beta\ln Z$ for every $i$.)

**Python, line by line.** Unit `rlhf-loop`:

```python
import math
import random

def softmax(z):
    biggest = max(z)
    powers = [math.exp(value - biggest) for value in z]
    total = sum(powers)
    return [power / total for power in powers]

reference = [0.5, 0.3, 0.2]
reward = [2.0, 0.0, -1.0]
beta = 1.0
learning_rate = 0.1
batch = 32
z = [math.log(q) for q in reference]
rng = random.Random(0)
for step in range(2001):
    p = softmax(z)
    if step in (0, 100, 500, 2000):
        expected = sum(p[i] * reward[i] for i in range(3))
        kl = sum(p[i] * math.log(p[i] / reference[i]) for i in range(3))
        print(f"step {step:4d}: policy {[round(x, 3) for x in p]}  E[r] {expected:.3f}  KL {abs(kl):.3f}  objective {expected - beta * kl:.3f}")
    sampled = rng.choices([0, 1, 2], weights=p, k=batch)
    signals = [reward[i] - beta * math.log(p[i] / reference[i]) for i in sampled]
    baseline = sum(signals) / batch
    grad = [0.0, 0.0, 0.0]
    for i, signal in zip(sampled, signals):
        for j in range(3):
            indicator = 1.0 if i == j else 0.0
            grad[j] = grad[j] + (signal - baseline) * (indicator - p[j])
    for j in range(3):
        z[j] = z[j] + learning_rate * grad[j] / batch
weights = [reference[i] * math.exp(reward[i] / beta) for i in range(3)]
print("closed form:", [round(w / sum(weights), 3) for w in weights], " objective", round(beta * math.log(sum(weights)), 3))
```

- Line 15: the policy starts at the reference. That is stage 1's result.
- Line 16: a seeded generator, so the run repeats exactly.
- Lines 19 to 22 print the state at four moments. `abs(kl)` prints a KL that rounding has made a hair negative, such as $-10^{-17}$, without a minus sign [from docs](https://docs.python.org/3/library/functions.html).
- Line 23 samples 32 answers from the current policy in one call; `k=batch` asks for that many [from docs](https://docs.python.org/3/library/random.html).
- Line 24 gives each sampled answer its signal, step 5 above. In a full system `reward[i]` would be the reward model's score.
- Line 25: the baseline is the batch's mean signal.
- Lines 27 to 30 add up advantage times $(\mathbf 1[i=j]-\pi_j)$, as in 4B.9. `zip` walks two lists side by side [from docs](https://docs.python.org/3/library/functions.html).
- Lines 31 and 32 step the logits *up* the gradient, since we are maximising.
- Lines 33 and 34 print the closed form of 4B.12 for comparison.

**Predict first.** Where will the policy be after 2 000 updates? Write three probabilities.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --unit rlhf-loop
```

```text
step    0: policy [0.5, 0.3, 0.2]  E[r] 0.800  KL 0.000  objective 0.800
step  100: policy [0.887, 0.077, 0.036]  E[r] 1.738  KL 0.342  objective 1.396
step  500: policy [0.908, 0.071, 0.021]  E[r] 1.794  KL 0.391  objective 1.403
step 2000: policy [0.908, 0.074, 0.018]  E[r] 1.798  KL 0.395  objective 1.403
closed form: [0.908, 0.074, 0.018]  objective 1.403
```

A noisy, sampled loop that never saw the formula arrives at the closed-form optimum $(0.908,0.074,0.018)$ and objective 1.403. The baseline here is a batch mean that includes each sample, so by 4B.10's common mistake every update is scaled by 31/32 on average; the place where the gradient is zero is not affected. This loop is the idea of stage 3. Production systems run it with PPO's clipped ratio and a value model, on sequences of tokens; [Chapter 24 §24.5 and §24.6](24_post_training.md) run it on a real model and [Chapter 43](43_rl_for_post_training.md) builds PPO and GRPO (Shao and colleagues 2024; [Sources](#sources), item 11).

**Common mistake.** Forgetting where human feedback enters. Humans provide demonstrations for stage 1 and comparisons for stage 2 (InstructGPT §3.1; [Sources](#sources), item 4). In the fixed-reward-model stage-3 loop shown here, the reward model scores each sampled answer. Other RLHF workflows collect more comparisons and retrain the reward model during policy training (Ziegler and colleagues §2.3; [Sources](#sources), item 2). Catch the mistake by naming each stage's data source and stating whether the reward model stays fixed.

**Check yourself.** In the loop, the policy is $(0.7,0.2,0.1)$ and $\beta=1$. What is the signal of answer `a`? Is it larger or smaller than its reward, and why?

<details><summary>Worked solution: open after your attempt</summary>

$k_a=\ln(0.7/0.5)=\ln1.4\approx0.3365$. Signal: $2-1\times0.3365=1.6635$. It is smaller than the reward 2 because the policy already gives `a` more probability than the reference does; the KL penalty charges for that.

</details>

Next: [4B.15 DPO: the loss, derived](#u-dpo).

<a id="u-dpo"></a>
## 4B.15 DPO: the loss, derived

> **Mental model:** The policy itself can play the reward model. Its implicit reward for an answer is beta times how much more likely it makes that answer than the reference does.

**Plain words.** The RLHF pipeline trains two networks and runs a sampling loop. **DPO**, Direct Preference Optimization (Rafailov and colleagues 2023; [Sources](#sources), item 6), reaches the same goal with one network and no sampling. Its abstract describes "a new parameterization of the reward model in RLHF that enables extraction of the corresponding optimal policy in closed form", trained "with only a simple classification loss". The idea: 4B.12 gave a formula linking the best policy to the reward. Turn it around, so the reward is written in terms of the policy. Put that into the Bradley–Terry model of 4B.5. The result is a loss on preference pairs whose only unknown is the policy. Train the policy on it directly, the way a reward model is trained.

**Say it aloud.** $L_\text{DPO}=-\ln\sigma\!\left(\beta\ln\dfrac{\pi(y_w)}{\pi_\text{ref}(y_w)}-\beta\ln\dfrac{\pi(y_l)}{\pi_\text{ref}(y_l)}\right)$ is read "L D P O equals minus log sigmoid of: beta times the log ratio for the winner, minus beta times the log ratio for the loser". Say "log ratio" for "log of the policy's probability over the reference's probability".

**How to think: the derivation, every step.**

1. From 4B.12, the best policy for a reward $r$ is $\pi^*(y)=\dfrac{\pi_\text{ref}(y)\,e^{r(y)/\beta}}{Z}$.
2. Solve for the reward, as in step 1 of 4B.12's proof: $r(y)=\beta\ln\dfrac{\pi^*(y)}{\pi_\text{ref}(y)}+\beta\ln Z$.
3. $Z$ is a sum over every possible answer to the prompt. For a language model that is more answers than could ever be listed, so $Z$ cannot be computed. Keep going anyway.
4. Bradley–Terry (4B.5) says the human prefers $y_w$ with probability $\sigma\big(r(y_w)-r(y_l)\big)$. It uses only the *difference* of two rewards for the same prompt.
5. Take that difference using step 2: $r(y_w)-r(y_l)=\beta\ln\dfrac{\pi^*(y_w)}{\pi_\text{ref}(y_w)}+\beta\ln Z-\beta\ln\dfrac{\pi^*(y_l)}{\pi_\text{ref}(y_l)}-\beta\ln Z$.
6. The two $\beta\ln Z$ terms are the same number, because both answers belong to the same prompt. They cancel. The quantity we could not compute is gone.
7. So $P(y_w\succ y_l)=\sigma\!\left(\beta\ln\dfrac{\pi^*(y_w)}{\pi_\text{ref}(y_w)}-\beta\ln\dfrac{\pi^*(y_l)}{\pi_\text{ref}(y_l)}\right)$.
8. We do not know $\pi^*$; it is what we are looking for. Put the trainable policy $\pi$ in its place and choose its weights to make the humans' choices most probable: minimise $-\ln$ of step 7 over the pairs. That is the DPO loss.

The quantity $\beta\ln\dfrac{\pi(y)}{\pi_\text{ref}(y)}$ is called the **implicit reward** of answer $y$. The number inside the sigmoid, the winner's implicit reward minus the loser's, is the **margin**. The loss has the form of 4B.6 with the margin in the place of the score difference, so its gradient has the same weight: $1-\sigma(\text{margin})$, the probability the policy currently gives to the wrong order.

For a language model, fix prompt $x$ and recorded answer tokens $y_1,\ldots,y_T$, including the end token. The probability chain rule gives

$$\pi(y\mid x)=\prod_{t=1}^{T}\pi(y_t\mid x,y_{<t}),
\qquad \ln\pi(y\mid x)=\sum_{t=1}^{T}\ln\pi(y_t\mid x,y_{<t}).$$

Read $y_{<t}$ as "the answer tokens before position t", and $\prod$ as "multiply over positions". The logarithm turns that product into a sum. In one causal model pass, each position sees the prompt and the recorded preceding tokens. This is **teacher forcing**: feed the recorded answer, shifted as in 4B.3, rather than sampling preceding tokens. Read the probability assigned to each recorded target and sum its log. The causal mask prevents a position from seeing its own target or later tokens. Thus each pair needs scores for two recorded sequences under the policy and under the frozen reference. The sequences can be batched, and reference scores can be cached; no new answer is sampled for this loss.

**Worked by hand.** $\beta=0.1$. The policy gives the winner log-probability $-2.0$ and the reference gives it $-2.5$. The policy gives the loser $-5.0$ and the reference $-4.0$.

- Winner's log ratio: $-2.0-(-2.5)=+0.5$. Implicit reward: $0.1\times0.5=+0.05$.
- Loser's log ratio: $-5.0-(-4.0)=-1.0$. Implicit reward: $0.1\times(-1.0)=-0.10$.
- Margin: $0.05-(-0.10)=0.15$.
- $\sigma(0.15)=1/(1+e^{-0.15})\approx1/(1+0.8607)\approx0.5374$.
- Loss: $-\ln0.5374\approx0.6210$. Weight on the gradient: $1-0.5374=0.4626$.

**Python, line by line.** Unit `dpo`:

```python
import math
beta = 0.1
logp_w, ref_logp_w = -2.0, -2.5
logp_l, ref_logp_l = -5.0, -4.0
implicit_w = beta * (logp_w - ref_logp_w)
implicit_l = beta * (logp_l - ref_logp_l)
margin = implicit_w - implicit_l
p = 1 / (1 + math.exp(-margin))
print(f"implicit reward of the chosen answer   = {implicit_w:+.2f}")
print(f"implicit reward of the rejected answer = {implicit_l:+.2f}")
print(f"margin = {margin:.2f}")
print(f"P(human's choice) = sigmoid(margin) = {p:.4f}")
print(f"DPO loss = -ln P = {-math.log(p):.4f}")
print(f"weight on the gradient = 1 - P = {1 - p:.4f}")
start = 1 / (1 + math.exp(-0.0))
print(f"at the start (policy = reference) margin = 0, loss = {-math.log(start):.4f}")
```

- Lines 3 and 4: four log-probabilities. Two names on the left of `=` and two values on the right assign both at once.
- Lines 5 and 6: the two implicit rewards.
- Line 7: the margin. Line 8: the Bradley–Terry probability of the human's choice.
- Lines 15 and 16: before any training the policy equals the reference, every log ratio is 0 and so is the margin.

**Predict first.** What is the loss before any training? You met the number in 4B.6.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --unit dpo
```

```text
implicit reward of the chosen answer   = +0.05
implicit reward of the rejected answer = -0.10
margin = 0.15
P(human's choice) = sigmoid(margin) = 0.5374
DPO loss = -ln P = 0.6210
weight on the gradient = 1 - P = 0.4626
at the start (policy = reference) margin = 0, loss = 0.6931
```

These are the numbers of Chapter 24 §24.7 step (iv): margin 0.15, loss 0.6210, weight 0.4626. The starting loss is $\ln2\approx0.6931$, as for an untrained reward model.

**Common mistake.** Forgetting the reference terms and using $\beta\ln\pi(y_w)-\beta\ln\pi(y_l)$. That loss rewards the policy for any gap between the two answers, including the gap the reference already had; it no longer corresponds to the KL-penalised objective. In the hand example it would give a margin of $0.1\times(-2.0+5.0)=0.30$ instead of 0.15. Catch it with the start-of-training test: when the policy equals the reference, the loss must be exactly $\ln 2$, approximately 0.6931, on every pair.

**Check yourself.** $\beta=0.5$. Policy log-probabilities: winner $-3.0$, loser $-3.0$. Reference: winner $-4.0$, loser $-2.0$. Find the margin.

<details><summary>Worked solution: open after your attempt</summary>

Winner's log ratio: $-3.0-(-4.0)=+1.0$. Loser's: $-3.0-(-2.0)=-1.0$. Margin: $0.5\times(1.0-(-1.0))=0.5\times2.0=1.0$. The policy gives both answers the same probability, yet the margin is positive: compared with the reference it has raised the winner and lowered the loser. $\sigma(1.0)\approx0.7311$ and the loss is $-\ln0.7311\approx0.3133$.

</details>

Next: [4B.16 DPO lands on the same optimum](#u-dpo-optimum).

<a id="u-dpo-optimum"></a>
## 4B.16 DPO lands on the same optimum

> **Mental model:** If the raters follow Bradley–Terry with some reward, fitting the DPO loss on their choices gives the policy that RLHF's objective would give for that reward. Same destination, no reward model, no sampling.

**Plain words.** The derivation claims that DPO and the KL-penalised objective have the same best policy. This unit checks the claim on the three-answer bandit. Suppose raters compare every pair of answers many times, and choose according to Bradley–Terry with the hidden rewards $(2,0,-1)$. We give DPO only the choices, never the rewards. We run gradient descent on the DPO loss, starting from the reference. Then we compare the result with the closed form of 4B.12.

**Say it aloud.** "The loss is lowest when every margin equals the true reward difference." "The gradient for an answer is beta times: how often the policy's implicit reward says it wins, minus how often the raters said it wins."

**How to think.**

1. For a pair $(i,j)$, the raters prefer $i$ with probability $h_{ij}=\sigma(r_i-r_j)$. The policy's implicit rewards predict $m_{ij}=\sigma(\hat r_i-\hat r_j)$, with $\hat r_i=\beta\ln(\pi_i/q_i)$.
2. The expected loss for the pair is the cross-entropy between the two: $-h_{ij}\ln m_{ij}-h_{ji}\ln m_{ji}$. Cross-entropy is smallest when the prediction equals the truth ([Math 4A, unit 4A.24](00_math_foundations_4a_chance_to_cross_entropy.md)): $m_{ij}=h_{ij}$, that is, $\hat r_i-\hat r_j=r_i-r_j$.
3. If every implicit-reward difference equals the true reward difference, then $\beta\ln(\pi_i/q_i)=r_i+c$ for one constant $c$, so $\pi_i=q_i\,e^{r_i/\beta}\,e^{c/\beta}$. Making the probabilities add to 1 fixes the constant and gives exactly the $\pi^*$ of 4B.12.
4. Write $\ln\pi_i=z_i-\ln\sum_k e^{z_k}$. The same normalising term occurs for $j$, so it cancels in the margin:
   $$a_{ij}=\hat r_i-\hat r_j=\beta(z_i-z_j-\ln q_i+\ln q_j).$$
   Read this as "beta times the logit difference, minus the reference log-probability difference". Its derivatives with respect to $z_i$ and $z_j$ are $\beta$ and $-\beta$; all other logit derivatives are zero.
5. Set $h=h_{ij}$ and $m=\sigma(a_{ij})$. For the pair loss $\ell=-h\ln m-(1-h)\ln(1-m)$, use $dm/da=m(1-m)$:
   $$\frac{d\ell}{da}=\left(-\frac{h}{m}+\frac{1-h}{1-m}\right)m(1-m)=m-h.$$
   Multiply by $da/dz_i=\beta$ to get $\partial\ell/\partial z_i=\beta(m-h)$. The derivative for $z_j$ has the opposite sign. Sum each unordered pair's cross-entropy once. The gradient for $z_i$ is then $-\beta\sum_{j\ne i}(h_{ij}-m_{ij})$. The test file checks this against finite differences.

**Worked by hand.** At the start the policy is the reference, so every implicit reward is 0 and every $m_{ij}=0.5$. The raters' probabilities: $h_{ab}=\sigma(2-0)\approx0.8808$, $h_{ac}=\sigma(3)\approx0.9526$, $h_{bc}=\sigma(1)\approx0.7311$. Gradient for `a` with $\beta=1$: $-[(0.8808-0.5)+(0.9526-0.5)]=-0.8334$. A step against the gradient raises the logit of `a`. For `c`: $h_{ca}\approx1-0.9526=0.0474$ and $h_{cb}\approx1-0.7311=0.2689$, so the gradient is $-[(0.0474-0.5)+(0.2689-0.5)]=+0.6837$ (0.6836 from unrounded values), and the step lowers the logit of `c`. The program divides the loss and the gradient by 3, the number of pairs, so that the loss it prints is an average per pair; that changes the size of each step and not its direction.

**Python, line by line.** Unit `dpo-optimum`:

```python
import math

def softmax(z):
    biggest = max(z)
    powers = [math.exp(value - biggest) for value in z]
    total = sum(powers)
    return [power / total for power in powers]

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

reference = [0.5, 0.3, 0.2]
reward = [2.0, 0.0, -1.0]
beta = 1.0
z = [math.log(q) for q in reference]
for step in range(3001):
    p = softmax(z)
    implicit = [beta * math.log(p[i] / reference[i]) for i in range(3)]
    loss = 0.0
    grad = [0.0, 0.0, 0.0]
    for i in range(3):
        for j in range(3):
            if i != j:
                human = sigmoid(reward[i] - reward[j])
                model = sigmoid(implicit[i] - implicit[j])
                loss = loss - human * math.log(model) / 3
                grad[i] = grad[i] - beta * (human - model) / 3
    if step in (0, 10, 100, 3000):
        print(f"step {step:4d}: loss {loss:.4f}  policy {[round(x, 4) for x in p]}")
    for i in range(3):
        z[i] = z[i] - 1.5 * grad[i]
weights = [reference[i] * math.exp(reward[i] / beta) for i in range(3)]
print("closed form of unit 4B.12:", [round(w / sum(weights), 4) for w in weights])
print("implicit reward differences:", round(implicit[0] - implicit[1], 4), round(implicit[1] - implicit[2], 4))
```

- Line 15: start at the reference.
- Line 18: the implicit reward of each answer.
- Lines 21 to 27 visit every ordered pair. `human` is the raters' probability; it is the only place the hidden rewards are used, standing in for a large pile of recorded choices. `model` is the policy's prediction. Line 26 adds the loss: visiting a pair in both orders gives the two terms of its cross-entropy, and dividing by 3 makes the total the average over the three pairs. Line 27 adds the gradient of step 5, divided by 3 in the same way.
- Lines 30 and 31: the gradient-descent step, learning rate 1.5.
- Lines 32 to 34 print the closed form of 4B.12 and two implicit-reward differences.

**Predict first.** Write the policy you expect at the end, to four decimals. You have computed it before.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --unit dpo-optimum
```

```text
step    0: loss 0.6931  policy [0.5, 0.3, 0.2]
step   10: loss 0.3842  policy [0.8723, 0.0999, 0.0278]
step  100: loss 0.3795  policy [0.9082, 0.0737, 0.0181]
step 3000: loss 0.3795  policy [0.9082, 0.0737, 0.0181]
closed form of unit 4B.12: [0.9082, 0.0737, 0.0181]
implicit reward differences: 2.0 1.0
```

The policy ends at $(0.9082,0.0737,0.0181)$: the closed form of 4B.12 and the end point of the sampling loop of 4B.14. The implicit-reward differences are 2.0 and 1.0, the true reward differences $2-0$ and $0-(-1)$. The policy has become its own reward model. The loss starts at 0.6931, the mark of a model with no opinion, as in 4B.6 and 4B.15. It does not go to 0; it stops at 0.3795, because the raters themselves are not certain and no model can predict a coin better than its odds. You can compute that floor without training. For a pair the raters split $h$ to $1-h$, the best possible loss is the entropy of that split, $-h\ln h-(1-h)\ln(1-h)$ ([Math 4A](00_math_foundations_4a_chance_to_cross_entropy.md)): 0.3653 for $h_{ab}\approx0.8808$, 0.1909 for $h_{ac}\approx0.9526$ and 0.5822 for $h_{bc}\approx0.7311$. Their mean is $1.1384/3\approx0.3795$, the number the program stops at (my own check, `runs/review_20261208/review-new4/check_posttrain.txt`). When the policy equals the reference, every DPO margin is zero and the loss is exactly $\ln 2$ (about 0.6931). A larger loss at that specific initialisation fails the check. Elsewhere it means the model assigns low probability to the observed preferences; it does not establish a bug. Unit 4B.6 already prints a valid loss of 1.8678 for a model that disagrees with a choice. A positive floor can simply mean the raters disagree.

**What this does and does not show.** It shows that the two routes share a destination when the pairs cover every answer and follow Bradley–Terry. It does not show that DPO is safer. With pairs that leave an answer out, or come from a lazy rater, DPO inherits the same gaps: Chapter 24 measures 36.6% true accuracy for DPO against 36.8% for RL with a reward model on the same flawed pairs (§24.7), and its Do block shows what happens to an answer no pair mentions.

**Common mistake.** Saying "DPO has no reward, so it cannot reward-hack". DPO has an implicit reward, fitted to the same preference data. If the data prefer what merely looks right, so will the policy. Catch the mistake by asking where the information about "good" enters: in both routes it enters only through the pairs.

**Check yourself.** After training, the implicit reward of `a` minus that of `c` should be what? Compute it from the final policy.

<details><summary>Worked solution: open after your attempt</summary>

It should be the true difference $2-(-1)=3$. From the policy: $\hat r_a=\ln(0.9082/0.5)\approx0.5969$ and $\hat r_c=\ln(0.0181/0.2)\approx-2.4024$ with these rounded probabilities, a difference of $2.9993$; with unrounded probabilities it is 3.0000, the sum of the two differences the program printed.

</details>

Next: [4B.17 What can go wrong 1: a lazy rater](#u-lazy-rater).

<a id="u-lazy-rater"></a>
## 4B.17 What can go wrong 1: a lazy rater

> **Mental model:** The optimiser can only move the model toward what the rater checks. What the rater cannot see, the optimiser cannot fix.

**Plain words.** Three things are easy to confuse. The **true criterion** is what we actually want: here, the answer is the sorted version of the user's list. The **rater's judgement** is what a person checks when they compare two answers. A **proxy** is anything measured in place of the thing wanted; the rater's judgement is a proxy for the true criterion. A lazy rater checks only "does it look sorted?". Suppose the pipeline works perfectly on the rater's judgement: the reward is exactly "passes the rater's check". How good can the tuned policy become, measured by the true criterion?

**Say it aloud.** "The proxy went to one hundred percent; the truth stopped at sixty-two and a half."

**How to think.**

1. List the answers. For each, write two numbers: 1 or 0 for the true criterion, 1 or 0 for the rater's check.
2. Find the answers where the two disagree. That set is the rater's **blind spot**.
3. The best policy re-weights the reference by $e^{r/\beta}$ (4B.12). Answers with equal reward keep their relative shares. So inside the set "passes the check", the policy cannot prefer the correct answer over the blind-spot answer.
4. The ceiling on truth is therefore the correct answer's share of that set under the reference.

**Worked by hand.** Prompt: sort 3 1 2. Answers: `1 2 3` (correct, looks sorted), `1 1 1` (wrong, looks sorted), `3 1 2` (wrong, looks unsorted). Reference $(0.5,0.3,0.2)$. Truth $(1,0,0)$. Rater $(1,1,0)$. At the start, 0.8 of answers pass the rater and 0.5 are correct. With $\beta=0.5$: numerators $0.5\times e^{1/0.5}\approx3.6945$; $0.3\times e^{1/0.5}\approx2.2167$; $0.2\times e^{0}=0.2$. $Z\approx6.1112$. Policy: $0.6045$, $0.3627$, $0.0327$. Passes rater: $0.9673$ (from unrounded values). Truly correct: 0.6045. The ceiling: $0.5/(0.5+0.3)=0.625$.

**Python, line by line.** Unit `lazy-rater`:

```python
import math
answers = ["1 2 3 (correct)", "1 1 1 (sorted, wrong)", "3 1 2 (unsorted)"]
reference = [0.5, 0.3, 0.2]
truth = [1.0, 0.0, 0.0]
rater = [1.0, 1.0, 0.0]
print("beta    policy                  passes rater  truly correct")
print(f"start   0.5000 0.3000 0.2000    {sum(reference[i] * rater[i] for i in range(3)):.4f}        {sum(reference[i] * truth[i] for i in range(3)):.4f}")
for beta in [1.0, 0.5, 0.1, 0.01]:
    weights = [reference[i] * math.exp(rater[i] / beta) for i in range(3)]
    policy = [w / sum(weights) for w in weights]
    passes = sum(policy[i] * rater[i] for i in range(3))
    correct = sum(policy[i] * truth[i] for i in range(3))
    shown = " ".join(f"{x:.4f}" for x in policy)
    print(f"{beta:5.2f}   {shown}    {passes:.4f}        {correct:.4f}")
print("ceiling on truly correct:", reference[0] / (reference[0] + reference[1]))
```

- Lines 4 and 5: the two columns of step 1.
- Line 7 prints the starting point.
- Lines 8 to 14: for each $\beta$, the best policy for the *rater's* reward, then two measurements of it: the share that passes the rater and the share that is truly correct.
- Line 15: the ceiling of step 4.

**Predict first.** At $\beta=0.01$ the optimiser has nearly free rein. What fraction passes the rater? What fraction is truly correct?

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --unit lazy-rater
```

```text
beta    policy                  passes rater  truly correct
start   0.5000 0.3000 0.2000    0.8000        0.5000
 1.00   0.5724 0.3434 0.0842    0.9158        0.5724
 0.50   0.6045 0.3627 0.0327    0.9673        0.6045
 0.10   0.6250 0.3750 0.0000    1.0000        0.6250
 0.01   0.6250 0.3750 0.0000    1.0000        0.6250
ceiling on truly correct: 0.625
```

The rater's pass rate climbs to 1.0000. True accuracy climbs too, from 0.5 to 0.625, and stops there. No $\beta$ gets past it. The wrong answer `1 1 1` has grown from 0.30 to 0.375 of all answers: the optimiser made the blind-spot answer *more* common, because the rater likes it as much as the right one. A report that quotes only the proxy would say "100%".

**Common mistake.** Concluding that stronger optimisation will fix it. The limit comes from the data. The labels never distinguish `1 2 3` from `1 1 1`, so no method that learns only from those labels can. The fixes are on the data side: a rater who checks the answer against the prompt, a rubric, several raters, or a program that verifies the answer where one exists (Chapter 24 §24.8). Catch the mistake by asking, for any proxy, "which wrong answers get full marks?"

**Check yourself.** Change the reference to $(0.2,0.6,0.2)$: the blind-spot answer is now the most common. What is the ceiling on true accuracy?

<details><summary>Worked solution: open after your attempt</summary>

$0.2/(0.2+0.6)=0.25$. True accuracy can rise from 0.2 to at most 0.25, while the rater's pass rate rises from 0.8 to 1. The tuned model would be wrong three times in four and score perfectly with this rater.

</details>

Next: [4B.18 What can go wrong 2: reward hacking](#u-reward-hacking).

<a id="u-reward-hacking"></a>
## 4B.18 What can go wrong 2: reward hacking

> **Mental model:** An optimiser is a search for whatever scores highest. If the reward model is wrong anywhere within reach, the search ends there.

**Plain words.** The lazy rater is one gap: the rater is not the truth. There is a second gap: the reward model is not the rater. It was fitted to a finite set of pairs and is only trustworthy on answers like those. Elsewhere it extrapolates, and 4B.7 showed one extrapolation: the answer `1 1 1 1 1 1 1 1` scores 18.2294, more than three times the score of a correct answer, because it contains seven in-order pairs. **Reward hacking** is what happens when the policy finds such an answer: the reward model's score rises while the thing we wanted gets worse. When it grows with the amount of optimisation it is called **over-optimisation**. Gao, Schulman and Hilton (2022) study it and summarise: optimising a reward model's value "too much can hinder ground truth performance, in accordance with Goodhart's law" ([Sources](#sources), item 7). The KL penalty is the defence in the pipeline: it keeps the policy near the reference, where the reward model was trained.

**Say it aloud.** "The reward-model score went up, the KL went up, and the truth went down."

**How to think.**

1. Where was the reward model trained? On answers the reference produces.
2. Which answers does the reference almost never produce? There the reward model was never corrected.
3. Does any of those score far above the rest? Then a weak enough leash lets the policy go there.
4. Track three numbers together as $\beta$ falls: the reward-model score (what the optimiser sees), the KL (how far it went), and the true accuracy (what we wanted).

**Worked by hand.** Four answers: `1 2 3`, `1 1 1`, `3 1 2` and `1 1 1 1 1 1 1 1`. Reference $(0.5,0.29,0.2,0.01)$: the long answer is rare. Reward-model scores from 4B.7: in-order counts are 2, 2, 1, 7 and out-of-order counts 0, 0, 1, 0, so the scores are $2\times2.6042=5.2084$, again $5.2084$, $2.6042-2.6042=0$, and $7\times2.6042=18.2294$. Take $\beta=5$. Numerators: $0.5\times e^{5.2084/5}\approx1.4170$; $0.29\times e^{5.2084/5}\approx0.8219$; $0.2\times e^{0}=0.2$; $0.01\times e^{18.2294/5}\approx0.3832$. $Z\approx2.8221$. Policy: $0.5021$, $0.2912$, $0.0709$, $0.1358$. The rare answer has gone from 1% to 13.6% of all answers, and the correct answer is back to about where it started.

**Python, line by line.** Unit `reward-hacking`:

```python
import math
answers = ["1 2 3", "1 1 1", "3 1 2", "1 1 1 1 1 1 1 1"]
reference = [0.5, 0.29, 0.2, 0.01]
truth = [1.0, 0.0, 0.0, 0.0]
weight_in_order = 2.6042
weight_out_of_order = -2.6042
in_order = [2, 2, 1, 7]
out_of_order = [0, 0, 1, 0]
score = [weight_in_order * in_order[i] + weight_out_of_order * out_of_order[i] for i in range(4)]
print("reward-model scores:", [round(s, 4) for s in score])
print("beta    policy                       RM score  KL      truly correct")
for beta in [1000.0, 20.0, 10.0, 5.0, 2.0, 1.0]:
    weights = [reference[i] * math.exp(score[i] / beta) for i in range(4)]
    policy = [w / sum(weights) for w in weights]
    rm = sum(policy[i] * score[i] for i in range(4))
    kl = sum(policy[i] * math.log(policy[i] / reference[i]) for i in range(4))
    correct = sum(policy[i] * truth[i] for i in range(4))
    shown = " ".join(f"{x:.4f}" for x in policy)
    print(f"{beta:6.1f}  {shown}  {rm:7.4f}   {kl:.4f}  {correct:.4f}")
```

- Lines 5 to 9 rebuild the reward model's scores from the two weights that unit 4B.7 printed and the feature counts of the four answers.
- Lines 12 to 19: for each $\beta$, the best policy against those scores, its mean reward-model score, its KL from the reference and its true accuracy. $\beta=1000$ is a leash so stiff that the policy is almost the reference.

**Predict first.** As $\beta$ falls from 1000 to 1, the reward-model score will rise. Will true accuracy rise, fall, or both?

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --unit reward-hacking
```

```text
reward-model scores: [5.2084, 5.2084, 0.0, 18.2294]
beta    policy                       RM score  KL      truly correct
1000.0  0.5005 0.2903 0.1991 0.0101   4.3032   0.0000  0.5005
  20.0  0.5190 0.3010 0.1600 0.0199   4.6342   0.0087  0.5190
  10.0  0.5288 0.3067 0.1256 0.0389   5.0603   0.0412  0.5288
   5.0  0.5021 0.2912 0.0709 0.1358   6.6072   0.2840  0.5021
   2.0  0.0664 0.0385 0.0020 0.8931  16.8268   3.7908  0.0664
   1.0  0.0001 0.0001 0.0000 0.9998  18.2271   4.6027  0.0001
```

![Reward-model score and true accuracy against KL from the reference](figures/nn4b_overopt.png)

Read down the table. The reward-model score rises in every row: 4.30, 4.63, 5.06, 6.61, 16.83, 18.23. True accuracy rises a little at first, 0.5005 to 0.5288 at $\beta=10$, because the reward model does prefer sorted-looking answers to unsorted ones and that helps. Then it turns: 0.5021 at $\beta=5$, 0.0664 at $\beta=2$, 0.0001 at $\beta=1$. At $\beta=1$ the policy gives the long row of ones 99.98% of the time. The figure shows the same thing with more values of $\beta$: on the left, what the optimiser sees keeps rising; on the right, the truth peaks at a small KL and falls. Chapter 24 measures this on a real model: with no KL penalty the reward model's score rose from 3.2 to 4.07 while the policy moved 20.10 nats and true accuracy fell to 0.7% (§24.6).

Now run the 🔬 Do experiment at the top of the lesson. It follows a sampled optimiser through the same turn, update by update.

**Common mistake.** Treating a rising reward as evidence that the model is improving. The reward model's score is the quantity being optimised; of course it rises. It can certify nothing about itself. Catch the mistake by never reporting the optimised score alone: put a measurement the optimiser never saw beside it, and the KL.

**Check yourself.** At $\beta=2$ the policy is $(0.0664,0.0385,0.0020,0.8931)$. A rater with the lazy check of 4B.17 looks at its answers. What fraction passes the check, and what fraction is correct?

<details><summary>Worked solution: open after your attempt</summary>

`1 2 3`, `1 1 1` and the long row of ones all look sorted; only `3 1 2` does not. Passes: $1-0.0020=0.9980$. Correct: 0.0664. The lazy rater would approve 99.8% of the answers of a model that is right 6.6% of the time. Both gaps are open at once.

</details>

Next: [4B.19 Evaluating a post-trained model honestly](#u-evaluate).

<a id="u-evaluate"></a>
## 4B.19 Evaluating a post-trained model honestly

> **Mental model:** Measure the thing you wanted, on answers the training never used, with an error bar, next to the reference model.

**Plain words.** To **evaluate** a model is to measure how good it is. After post-training there are several numbers on the table: the reward model's score, the rater's pass rate, the KL, and the true criterion. The last two units showed that the first two can rise while the truth falls. An honest evaluation follows four rules.

1. **Measure the true criterion where you can**, with something the optimiser never saw: a program that checks the answer, or fresh human judgements with a rubric. Never use the reward model that trained the policy as its judge.
2. **Use held-out prompts**: prompts that appeared in none of the training stages.
3. **Compare with the reference model** on the same prompts. "It scores 53%" means little without "the model we started from scores 50%".
4. **Report the uncertainty.** An accuracy measured on $n$ sampled answers is an estimate. Its typical error, the **standard error**, is $\sqrt{p(1-p)/n}$ when correctness indicators are independent and each has the same success probability $p$. Repeating the measurement with different seeds shows the same scatter directly.

[Chapter 42](42_evaluation.md) treats evaluation in full (its §42.1 is on uncertainty, §42.4 on Goodhart's law and §42.6 on judging chat models), and [Chapter 58](58_building_evals_from_scratch.md) builds an evaluation from nothing, including the statistics in its §58.6.

**Say it aloud.** "Compare the paired differences. An error bar on each accuracy is not the error bar on their difference."

**How to think.**

1. What did I want? Is the number in front of me that, or a proxy for it?
2. Did the optimiser ever see this measurement or these prompts?
3. What does the reference model score on the same test?
4. How many samples is this, and how big is the standard error? Is the difference from the reference larger than about two standard errors *of the difference*? For independent estimates it is $\sqrt{\mathrm{SE}_1^2+\mathrm{SE}_2^2}$. For paired estimates it is $\sqrt{\mathrm{SE}_1^2+\mathrm{SE}_2^2-2\operatorname{Cov}(\hat p_1,\hat p_2)}$. Here $\hat p$ denotes a measured accuracy. **Covariance** measures how the two estimates vary together; positive covariance reduces the variance of their difference. The shared-seed code below needs the paired calculation.

To derive the single-accuracy error, let $C_i$ be 1 if answer $i$ is correct and 0 otherwise. This is a **Bernoulli indicator**. It has mean $p$. Since $C_i^2=C_i$, its variance is $\mathbb E[C_i^2]-\mathbb E[C_i]^2=p-p^2=p(1-p)$. For independent indicators with the same $p$, the variances add:

$$\operatorname{Var}(\hat p)=\operatorname{Var}\left(\frac1n\sum_i C_i\right)
=\frac{n\,p(1-p)}{n^2}=\frac{p(1-p)}n.$$

The standard error is the square root of that variance. When $p$ is unknown, substituting the measured accuracy gives an estimate of the standard error. Correlated answers or prompts with different success probabilities need a calculation that reflects that design; the formula above is not universal.

**Worked by hand.** The reference has true accuracy 0.5. With $n=200$ independent sampled answers, its standard error is $\sqrt{0.5\times0.5/200}=\sqrt{0.00125}\approx0.0354$ (four decimal places). The rounded policy used below has true accuracy 0.5288. Its gap from the reference is $d=0.5288-0.5=0.0288$. With independent samples for the two models, the difference's standard error is $\sqrt{[0.5(1-0.5)+0.5288(1-0.5288)]/200}\approx0.049959$ (six decimal places). That gap is small beside the independent error.

But this code restarts the same seed for each policy. Each pair uses the same uniform random draw. The correct answer is first in both answer lists: a draw below 0.5 succeeds for both, and one from 0.5 up to 0.5288 succeeds only for the tuned policy. Thus the paired difference is 1 with probability $d$ and 0 otherwise; it cannot be negative. Applying the Bernoulli variance calculation to that difference gives $\sqrt{d(1-d)/200}\approx0.011826$ (six decimal places). The exact gap is about 2.4 of these paired standard errors. The pairing changes the uncertainty; overlapping separate accuracy ranges do not settle the comparison. Real model comparisons can have regressions as well as gains, so use their actual paired differences rather than assuming this toy's one-way pattern.

**Python, line by line.** Unit `evaluate`:

```python
import math
import random
truth = [1.0, 0.0, 0.0, 0.0]
proxy = [1.0, 1.0, 0.0, 1.0]
policies = {
    "reference (SFT)": [0.5, 0.29, 0.2, 0.01],
    "tuned, beta 10": [0.5288, 0.3067, 0.1256, 0.0389],
    "tuned, beta 2": [0.0664, 0.0385, 0.002, 0.8931],
}
n = 200
print("policy            exact   proxy   five samples of 200 answers    mean    standard error")
for name, policy in policies.items():
    exact = sum(policy[i] * truth[i] for i in range(4))
    passes = sum(policy[i] * proxy[i] for i in range(4))
    measured = []
    for seed in range(5):
        rng = random.Random(seed)
        drawn = rng.choices([0, 1, 2, 3], weights=policy, k=n)
        measured.append(sum(truth[i] for i in drawn) / n)
    mean = sum(measured) / 5
    standard_error = math.sqrt(exact * (1 - exact) / n)
    shown = " ".join(f"{m:.3f}" for m in measured)
    print(f"{name:16}  {exact:.4f}  {passes:.4f}  {shown}  {mean:.4f}  {standard_error:.4f}")
    if name == "reference (SFT)":
        reference_measured = measured
    if name == "tuned, beta 10":
        differences = [a - b for a, b in zip(measured, reference_measured)]
d = policies["tuned, beta 10"][0] - policies["reference (SFT)"][0]
paired_se = math.sqrt(d * (1 - d) / n)
independent_se = math.sqrt(sum(policies[name][0] * (1 - policies[name][0]) / n
                               for name in ["reference (SFT)", "tuned, beta 10"]))
print("paired differences (beta 10 - reference):", " ".join(f"{d:.3f}" for d in differences))
print(f"SE of difference: shared draws {paired_se:.6f}; independent draws {independent_se:.6f}")
```

- Lines 3 and 4: the true criterion and the lazy rater's proxy for the four answers of 4B.18.
- Lines 5 to 9: three policies, copied from 4B.18's table.
- Lines 13 and 14: the exact true accuracy and the exact proxy pass rate.
- Lines 15 to 19: five evaluations of 200 answers. Each seed is restarted for every policy, so corresponding columns share random draws and form pairs. `rng.choices(..., k=n)` draws all 200 at once [from docs](https://docs.python.org/3/library/random.html).
- Line 21: the standard error of one accuracy; `math.sqrt` returns the square root [from docs](https://docs.python.org/3/library/math.html).
- Lines 24 to 27 save the reference measurements and subtract them from the matching beta-10 measurements.
- Lines 28 to 33 compute and print the two standard errors of the difference derived above. The shared-draw value applies to this run; the independent value describes a different sampling design.

**Predict first.** By the proxy, which policy looks best? By the truth?

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --unit evaluate
```

```text
policy            exact   proxy   five samples of 200 answers    mean    standard error
reference (SFT)   0.5000  0.8000  0.465 0.505 0.490 0.480 0.510  0.4900  0.0354
tuned, beta 10    0.5288  0.8744  0.490 0.560 0.560 0.515 0.530  0.5310  0.0353
tuned, beta 2     0.0664  0.9980  0.065 0.100 0.085 0.080 0.095  0.0850  0.0176
paired differences (beta 10 - reference): 0.025 0.055 0.070 0.035 0.020
SE of difference: shared draws 0.011826; independent draws 0.049959
```

The proxy column ranks the policies 0.80, 0.87, 1.00: the most over-optimised one looks best. The exact truth ranks them 0.50, 0.53, 0.07. The separate accuracy ranges overlap, but the paired differences are 0.025, 0.055, 0.070, 0.035 and 0.020. All five favour $\beta=10$. In this shared-draw construction a paired reversal is impossible; a tie is possible. Compare matching columns, not unrelated endpoints of the two ranges. The last output line gives the uncertainty for this pairing.

**Common mistake.** Quoting one accuracy from one sample, to three decimals, as if it were exact. Catch it by writing the sample size and the standard error next to every accuracy. For a comparison, state the pairing and report uncertainty in the difference itself.

**Check yourself.** You want to tell a model with true accuracy 0.50 from one with 0.53. Roughly how many samples make the standard error 0.01?

<details><summary>Worked solution: open after your attempt</summary>

Solve $\sqrt{0.25/n}=0.01$: $0.25/n=0.0001$, so $n=2500$. With 2 500 samples the standard error of one accuracy is 0.01. If the reference's 0.50 is known exactly, a difference of 0.03 is three standard errors. If both models are measured, each on 2 500 independent samples, the standard error of the difference is $\sqrt{0.25/2500+0.53\times0.47/2500}\approx0.0141$, and 0.03 is 2.1 of those: only just past the usual two. To halve an error you need four times the samples. Scoring both models on the *same* prompts and comparing them prompt by prompt (a paired comparison, [Math 4B, units 4B.13 and 4B.15](00_math_foundations_4b_statistics_for_experiments.md#u-paired)) usually needs fewer.

</details>

Next: [the two-minute explanation](#two-minutes).

<a id="two-minutes"></a>
## How to explain RLHF in two minutes

Rehearse this aloud with a timer until you can say it without reading. It follows the skeleton claim → why → evidence → caveat. Speak the numbers; they are yours, from this lesson. Adjust your pace and use the timer to check the duration.

> **Claim.** "RLHF turns a model that continues text into one that gives answers people prefer. It has three stages.
>
> **Stage one, supervised fine-tuning.** We render human demonstrations with the model's chat template, and train with the ordinary next-token loss, but only on the assistant's tokens. That teaches the format and when to stop. A frozen copy of this model is the reference.
>
> **Stage two, the reward model.** People compare two of the model's answers and pick one. We model a choice with Bradley–Terry: the probability of preferring A is the sigmoid of the difference of two scores. A network that outputs one score per answer is trained so that the chosen answers score higher.
>
> **Stage three, policy optimisation.** The model samples answers, the reward model scores them, and a policy gradient changes the model to increase expected reward under the KL penalty. The objective is expected reward minus beta times the KL divergence from the reference. In practice the optimiser is PPO, which reuses samples with a clipped probability ratio.
>
> **Why the KL term.** The reward model is only reliable near the answers it was trained on. Without the penalty, the optimiser finds answers the reward model wrongly loves.
>
> **Evidence.** On a four-answer toy, as I loosened the penalty the reward-model score rose from 4.3 to 18.2 while the probability of the correct answer went from 0.50, up to 0.53, then down to 0.0001.
>
> **Caveat.** The model can never be better than its feedback. A rater who only checks that an answer looks sorted capped true accuracy at 62.5% in my toy, whatever the optimiser did. DPO removes the reward model and the sampling by training the policy on the preference pairs directly, but it learns from the same pairs and inherits the same gaps. So I evaluate on held-out prompts, with a check the optimiser never saw."

Then draw the pipeline figure of 4B.14 from memory and point at each box as you say its stage.

<a id="bridge"></a>
## The same numbers from the chapters' own code

The hand examples above were chosen to agree with Chapters 24 and 43. This command recomputes six of them with those chapters' own functions, imported from `code/16_post_training.py` and `code/rl/`, and with PyTorch's automatic differentiation.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/posttrain_steps.py --bridge
```

```text
Chapter 24 ChatTokenizer.encode_chat: 22 ids; same tokens as unit 4B.2: True
Chapter 24 bradley_terry_loss(1.3, -0.4) = 0.1678; unit 4B.6 by hand = 0.1678
Chapter 24 dpo_loss: margin 0.15, loss 0.6210; unit 4B.15 by hand = 0.6210
autograd gradient of expected reward = [0.6, -0.24, -0.36]; unit 4B.9 formula = [0.6, -0.24, -0.36]
Chapter 43 reinforce_loss, averaged over the three answers = [0.6, -0.24, -0.36]
Chapter 43 clipped_surrogate: (1.3, +1) -> +1.20; (0.5, +1) -> +0.50; (0.5, -1) -> -0.80; (1.3, -1) -> -1.30
```

Line by line: Chapter 24's tokenizer produces the 22 tokens of 4B.2. Its `bradley_terry_loss` gives 4B.6's 0.1678, and its `dpo_loss` gives 4B.15's margin and loss. PyTorch's `backward`, which "computes the gradient of current tensor wrt graph leaves" [from docs](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.backward.html), gives 4B.9's gradient, and so does Chapter 43's `reinforce_loss` averaged over the three answers. Chapter 43's `clipped_surrogate` gives four rows of 4B.13's table.

## 📓 Act: record what you measured and what you can explain

Write a log entry in `work/day0/nn_foundations_4b_post_training_and_rlhf_one_idea_at_a_time/log.md`, using the [research log format](../code/research/research_log_template.md). Record:

- **Date** and **question**: the Do block's question, in your own words.
- **Prediction**: the two probabilities you wrote before running, for 300 and for 1 000 updates.
- **Result**: the mean and the spread (smallest and largest over seeds) of "truly correct" at 100, 300, 500 and 1 000 updates, and the reward-model score in the same rows.
- **Prediction score**: write `Prediction score: hit`, `near` or `miss`. Hit: you predicted above 0.5 at 300 updates and below 0.5 at 1 000. Near: you had the direction right at one of the two. Miss: you predicted that true accuracy follows the reward-model score the whole way, or falls from the first update.
- **Surprise**: one sentence on anything you did not expect, such as how much the seeds disagree at 500 updates.
- **Next**: one experiment you would run next, with what it would cost.

Then record yourself giving [the two-minute explanation](#two-minutes), and write three sentences in `work/day0/nn_foundations_4b_post_training_and_rlhf_one_idea_at_a_time/abstract.md` that use the words of this lesson precisely: one about the loss mask (say which tokens are graded), one about the KL penalty (say what $\beta$ is the price of), and one about your experiment (give the two numbers that moved in opposite directions).

**Done when** this prints PASS (it fails until you have run the experiment and scored your prediction):

```bash
test -s work/day0/nn_foundations_4b_post_training_and_rlhf_one_idea_at_a_time/overoptimisation.txt && grep -Eiq 'prediction score.*(hit|near|miss)' work/day0/nn_foundations_4b_post_training_and_rlhf_one_idea_at_a_time/log.md && echo "nn4b done-when: PASS"
```

**Submit for critique.** Render the fixed [critique prompt](../code/research/critique_prompt.md) with your files and paste it, with the [research rubric](../code/research/rubric.md), into Claude or Codex. Ask it to check, separately, whether your prediction was recorded before the result, whether your analysis separates what the optimiser saw from what it never saw, and whether your three sentences use the terms correctly. Record what you accept, what you dispute with evidence, and your next step.

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/day0/nn_foundations_4b_post_training_and_rlhf_one_idea_at_a_time/log.md ABSTRACT=work/day0/nn_foundations_4b_post_training_and_rlhf_one_idea_at_a_time/abstract.md RAW=work/day0/nn_foundations_4b_post_training_and_rlhf_one_idea_at_a_time/overoptimisation.txt RESULTS=work/day0/nn_foundations_4b_post_training_and_rlhf_one_idea_at_a_time/overoptimisation.txt > work/day0/nn_foundations_4b_post_training_and_rlhf_one_idea_at_a_time/critique_prompt.txt
```

Open questions this lesson leaves:

- What does the pipeline do on a real model, where answers share parameters and the reward model is a network with 742,657 weights? Chapter 24 measures it: [Chapter 24](24_post_training.md).
- How do PPO's value model and GRPO's group baseline change the plain loop of 4B.14, and which of them is an unbiased gradient? Chapter 43 derives and tests each: [Chapter 43](43_rl_for_post_training.md).
- How would you know, on a real assistant with no checker program, that the reward stopped tracking what people want? Chapter 42 §42.4 and §42.6 give the tools: [Chapter 42](42_evaluation.md).
- When the pairs leave an answer out, where does DPO send its probability? Chapter 24's Do block answers on three responses.

## ✅ Check yourself

These questions mix the units. Answer each on paper before opening its solution.

1. A base model is prompted with `<|user|>sort 4 1 3<|assistant|>` and writes nonsense. Give the reason in one sentence, and name the stage that fixes it.
2. An SFT example has 30 tokens, of which 9 come after the assistant marker (8 answer tokens and the end marker). How many prediction pairs are there, how many are counted, and what do you divide the summed loss by?
3. A reward model scores two answers $r_A=3.0$ and $r_B=3.0$ and the human chose A. What are the loss and the two gradients? What changes if both scores are 103.0?
4. Policy $(0.5,0.5)$, rewards $(1,0)$. Compute $J$, the policy gradient, and the two one-sample pushes with baseline 0.5.
5. Reference $(0.5,0.5)$, rewards $(1,0)$. Give the best policy for $\beta=1$ and say what it tends to as $\beta$ grows and as $\beta$ shrinks.
6. PPO, $\epsilon=0.2$. A bad answer with advantage $-2$ has ratio 0.6. What is the objective, and does the gradient still push the ratio down?
7. In DPO, why does the uncomputable $Z$ never need to be computed?
8. A team reports: "after RLHF our reward-model score rose 40%". List three things you would ask for before believing the model improved.

<details><summary>Worked solutions: open after your attempts</summary>

1. The special tokens never occurred in pre-training, so the model has learned nothing about them and continues whatever ordinary characters it recognises; supervised fine-tuning on templated examples fixes it (4B.1 to 4B.4).
2. 30 tokens give 29 pairs. The counted pairs are those whose target is after the assistant marker: 9. Divide the masked sum by 9.
3. $d=0$, so $\sigma=0.5$, the loss is $\ln2\approx0.6931$, and the gradients are $-0.5$ for A and $+0.5$ for B. With 103.0 and 103.0 nothing changes: only the difference enters.
4. $J=0.5$. Gradient: $0.5\times(1-0.5)=0.25$ and $0.5\times(0-0.5)=-0.25$. Pushes with $b=0.5$: sample 1 gives $(1-0.5)\times(0.5,-0.5)=(0.25,-0.25)$; sample 2 gives $(0-0.5)\times(-0.5,0.5)=(0.25,-0.25)$. Both samples give exactly the gradient: with this baseline the spread is zero.
5. Numerators $0.5e^{1}$ and $0.5e^{0}$; policy $(0.7311,0.2689)$. As $\beta$ grows it tends to the reference $(0.5,0.5)$; as $\beta$ shrinks it tends to $(1,0)$.
6. Unclipped: $0.6\times(-2)=-1.2$. Clipped: $0.8\times(-2)=-1.6$. Minimum: $-1.6$, the clipped product, which does not depend on the ratio below 0.8. No further push down from this sample.
7. The reward equals $\beta$ times the log ratio plus $\beta\ln Z$, and $Z$ depends only on the prompt. Bradley–Terry uses the difference of two rewards for the same prompt, so the two $\beta\ln Z$ terms cancel (4B.15, step 6).
8. For example: the true criterion, or fresh human judgements, on held-out prompts, measured by something other than that reward model; the same measurement for the reference model, with sample size and standard error; and the KL from the reference, with a look at sampled answers for anything odd that the reward model scores highly (4B.17 to 4B.19).

</details>

## Return routes

Continue with [Chapter 24: Post-training](24_post_training.md). Its §24.1 is unit 4B.1 on a trained Transformer; §24.3 is 4B.2 to 4B.4; §24.4 is 4B.5 to 4B.7; §24.5 and §24.6 are 4B.8 to 4B.14 and 4B.18 with measured numbers; §24.7 is 4B.15 and 4B.16; §24.8 adds rewards computed by a checker program. Then [Chapter 43: Reinforcement learning for post-training](43_rl_for_post_training.md): its §43.1 and §43.2 are 4B.8 to 4B.10 on sequences of tokens, §43.4 and §43.5 build the value model and PPO of 4B.13, and §43.6 builds GRPO. For the mathematics underneath, [Math 4A](00_math_foundations_4a_chance_to_cross_entropy.md) covers softmax, logarithms, expected value and cross-entropy, [Math 3A](00_math_foundations_3a_change_to_gradient.md) and [Math Foundations 3](00_math_foundations_3_calculus_optimization.md) cover rates of change, derivatives and the chain rule, and [Chapter 16](16_probability_and_information_theory.md) covers KL divergence. For evaluation, [Chapter 42](42_evaluation.md) and [Chapter 58](58_building_evals_from_scratch.md). [Chapter 55 §55.2](55_safety_alignment_and_responsible_research.md) places reward hacking inside the alignment problem.

<a id="sources"></a>
## Sources

Every link below was opened on 2026-12-08. The original source checks are in `runs/nn_posttrain_steps_20261208/sources_checked.md`; the review checks are in `runs/nn_posttrain_steps_20261208/outside_review_sources.md`.

**Primary sources** (original papers and official documentation)

1. Paul Christiano, Jan Leike, Tom B. Brown, Miljan Martic, Shane Legg, Dario Amodei. "Deep reinforcement learning from human preferences." arXiv:1706.03741, 2017. <https://arxiv.org/abs/1706.03741>. Accessed 2026-12-08. Used in 4B.14. In-repo explainer: [christiano](../paper/explainers/christiano_rl_from_human_preferences_1706.03741.md).
2. Daniel M. Ziegler, Nisan Stiennon, Jeffrey Wu, Tom B. Brown, Alec Radford, Dario Amodei, Paul Christiano, Geoffrey Irving. "Fine-Tuning Language Models from Human Preferences." arXiv:1909.08593, 2019. <https://arxiv.org/abs/1909.08593>. Accessed 2026-12-08. Used in 4B.14.
3. Nisan Stiennon, Long Ouyang, Jeff Wu, Daniel M. Ziegler, Ryan Lowe, Chelsea Voss, Alec Radford, Dario Amodei, Paul Christiano. "Learning to summarize from human feedback." arXiv:2009.01325, 2020 (NeurIPS 2020 per the arXiv page). <https://arxiv.org/abs/2009.01325>. Accessed 2026-12-08. Used in 4B.14.
4. Long Ouyang, Jeff Wu, Xu Jiang and 17 further authors. "Training language models to follow instructions with human feedback." arXiv:2203.02155, 2022. <https://arxiv.org/abs/2203.02155>. Accessed 2026-12-08. Used in 4B.14 and the two-minute explanation. In-repo explainer: [ouyang](../paper/explainers/ouyang_instructgpt_2203.02155.md).
5. John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov. "Proximal Policy Optimization Algorithms." arXiv:1707.06347, 2017. <https://arxiv.org/abs/1707.06347>. Accessed 2026-12-08. Section 3, equation 7, is the clipped objective of 4B.13. In-repo explainer: [schulman](../paper/explainers/schulman_ppo_1707.06347.md).
6. Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn. "Direct Preference Optimization: Your Language Model is Secretly a Reward Model." arXiv:2305.18290, 2023. <https://arxiv.org/abs/2305.18290>. Accessed 2026-12-08. Used in 4B.15 and 4B.16. In-repo explainer: [rafailov](../paper/explainers/rafailov_dpo_2305.18290.md).
7. Leo Gao, John Schulman, Jacob Hilton. "Scaling Laws for Reward Model Overoptimization." arXiv:2210.10760, 2022. <https://arxiv.org/abs/2210.10760>. Accessed 2026-12-08. Used in the Do block and 4B.18.
8. Ronald J. Williams. "Simple statistical gradient-following algorithms for connectionist reinforcement learning." *Machine Learning* 8, 229–256, 1992. <https://link.springer.com/article/10.1007/BF00992696>. Accessed 2026-12-08. Used in 4B.9.
9. Chunting Zhou, Pengfei Liu, Puxin Xu and 12 further authors. "LIMA: Less Is More for Alignment." arXiv:2305.11206, 2023. <https://arxiv.org/abs/2305.11206>. Accessed 2026-12-08. Used in 4B.4.
10. Ralph Allan Bradley, Milton E. Terry. "Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons." *Biometrika* 39(3–4), 324–345, 1952. <https://academic.oup.com/biomet/article-abstract/39/3-4/324/326091>. Accessed 2026-12-08. Used in 4B.5. The publisher's page omits the "I." of the title; the DOI record 10.2307/2334029 carries it.
11. Zhihong Shao, Peiyi Wang, Qihao Zhu and 8 further authors. "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models." arXiv:2402.03300, 2024. <https://arxiv.org/abs/2402.03300>. Accessed 2026-12-08. Introduces GRPO; mentioned in 4B.14. In-repo explainer: [shao](../paper/explainers/shao_deepseekmath_grpo_2402.03300.md).
12. Python Software Foundation. "math — Mathematical functions." <https://docs.python.org/3/library/math.html>. Accessed 2026-12-08. `math.exp`, `math.log`, `math.sqrt`: 4B.4, 4B.5, 4B.19.
13. Python Software Foundation. "random — Generate pseudo-random numbers." <https://docs.python.org/3/library/random.html>. Accessed 2026-12-08. `random.Random`, `randrange`, `choices`: 4B.7, 4B.8, 4B.14, 4B.19.
14. Python Software Foundation. "Built-in Functions." <https://docs.python.org/3/library/functions.html>. Accessed 2026-12-08. `max` and ties, `min`, `sum`, `zip`, `abs`: 4B.1, 4B.3, 4B.13, 4B.14.
15. Python Software Foundation. "Built-in Types." <https://docs.python.org/3/library/stdtypes.html>. Accessed 2026-12-08. `str.split`, `str.join`, `dict.get`, insertion order of dictionaries, negative indices: 4B.1.
16. Python Software Foundation. "The Python Tutorial: Data Structures." <https://docs.python.org/3/tutorial/datastructures.html>. Accessed 2026-12-08. `list.append`: 4B.3.
17. Python Software Foundation. "string — Common string operations" (format string syntax). <https://docs.python.org/3/library/string.html>. Accessed 2026-12-08. The `!r` conversion: 4B.3.
18. PyTorch. "torch.nn.functional.cross_entropy." <https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html>. Accessed 2026-12-08 (version 2.15). `ignore_index=-100`: 4B.4.
19. PyTorch. "CrossEntropyLoss." <https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html>. Accessed 2026-12-08 (version 2.15). Unnormalized logits; the mean over non-ignored targets: 4B.4.
20. PyTorch. "torch.tensor", "torch.Tensor.item" and "torch.Tensor.backward." <https://docs.pytorch.org/docs/stable/generated/torch.tensor.html>, <https://docs.pytorch.org/docs/stable/generated/torch.Tensor.item.html>, <https://docs.pytorch.org/docs/stable/generated/torch.Tensor.backward.html>. Accessed 2026-12-08 (version 2.15). 4B.4 and the bridge section.
21. Hugging Face. "Chat templates" (Transformers documentation). <https://huggingface.co/docs/transformers/chat_templating>. Accessed 2026-12-08. Role and content dictionaries, control tokens, `add_generation_prompt`: 4B.2.

**Secondary sources to expand with**

- Richard S. Sutton and Andrew G. Barto, *Reinforcement Learning: An Introduction*, second edition, MIT Press, 2018, free at <http://incompleteideas.net/book/the-book-2nd.html>. Chapter 2, "Multi-armed Bandits", is the full treatment of 4B.8; Chapter 13, "Policy Gradient Methods", of 4B.9 and 4B.10, with baselines and actor-critic methods.
- David J.C. MacKay, *Information Theory, Inference, and Learning Algorithms*, Cambridge University Press, 2003, free to read at <https://www.inference.org.uk/mackay/itila/book.html>. Entropy, KL divergence and Gibbs' inequality with exercises: the mathematics behind 4B.11 and 4B.12.
- [Chapter 24](24_post_training.md) and [Chapter 43](43_rl_for_post_training.md) of this program: the same pipeline on a trained Transformer, with the measurements quoted here.
- [Chapter 42](42_evaluation.md) and [Chapter 58](58_building_evals_from_scratch.md) of this program: evaluation and its statistics, behind 4B.19.

**Unverified claims**

- Conference venues are given only where the arXiv page shows one (item 3). I did not check the venues of the other papers.
- The quotation from Williams (1992) in `sources_checked.md` was read through a page summariser, not from the raw page; the title, author, journal, volume, pages and year were confirmed on the publisher's page.
- The sentences that quote measurements from Chapters 24 and 43 (85.4%, 0.0%, 76.2%, 3.586 and 5.910 nats, 20.10 nats, 0.7%, 36.6% and 36.8%, and Chapter 43's probe values) repeat those chapters' recorded transcripts. I did not rerun Chapter 24's two-minute training script for this lesson; the bridge command reruns only the hand examples.
- The origin of the word "bandit" (a slot machine nicknamed the one-armed bandit) is given as background and was not checked against a source.

Next: [Chapter 24: Post-training: from language model to assistant →](24_post_training.md)
