# The Transformer, line by line 7: greedy and beam decoding

> **Level:** 201. Assumes you can read a Python function and a tensor shape (Chapter 4). Everything else that this lesson needs from the earlier parts is taught again here in a few sentences.
> **Goal:** Read lines 352–411 of `code/transformer.py` aloud, line by line, and say for every line what each name holds, which mathematics it computes, and what breaks without it. Trace greedy decoding and a beam search of size 2 by hand, and explain why the two can disagree.
> **Code:** [code/transformer.py](../code/transformer.py) lines 352–411 (`greedy_decode`, `beam_search`), [code/transformer_lbl/part7.py](../code/transformer_lbl/part7.py) (prints every transcript below) and [its tests](../code/transformer_lbl/test_part7.py) · notebook: [notebooks/nb00t_7_greedy_and_beam_decoding.ipynb](../notebooks/nb00t_7_greedy_and_beam_decoding.ipynb)
> **Time:** Four sittings of about an hour: T7.1–T7.4 (the words, `no_grad`, `eval`), T7.5–T7.9 (greedy), T7.10–T7.13 (probability of a sequence, why greedy can lose), T7.14–T7.23 (beam search, cost, sampling).

---

## T7.0 Where you are, and what you need from the earlier parts

This is part 7 of eleven. Parts 1 to 5 built the model. Part 6 trained it. This part makes the trained model *write*: it turns a source sequence into an output sequence, one token at a time. The 60 lines that do it are the last functions of [`code/transformer.py`](../code/transformer.py) before the parameter counter.

You can read this lesson without the others. Here is what it uses from them, said once.

- A **token** is one item of a sequence, stored as a whole number called its **id**. Three ids are reserved in this lesson: `0` is `<pad>` (padding, a filler that makes all rows of a batch the same length), `1` is `<bos>` ("beginning of sequence", the start signal) and `2` is `<eos>` ("end of sequence", the stop signal).
- **Shape letters.** `B` is the batch size (how many sequences are processed together). `S` is the source length (tokens per source sequence). `T` is the target length (tokens of output written so far). `D` is the model width `d_model` (how many numbers represent one token). `V` is the vocabulary size (how many different token ids exist). A shape `(B, T, D)` is said "B by T by D".
- `model.encode(src, src_mask)` runs the **encoder**. It takes the source ids, shape `(B, S)`, and returns one vector of `D` numbers per source position, shape `(B, S, D)`. This lesson calls that tensor the **memory**, as the code does. ([Part 4](00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md) and [part 5](00_transformer_line_by_line_5_decoder_and_full_model.md) teach it.)
- `model.decode(tgt, memory, src_mask, tgt_mask)` runs the **decoder**. It takes the output written so far, shape `(B, T)`, and the memory, and returns one vector per output position, shape `(B, T, D)`. ([Part 5](00_transformer_line_by_line_5_decoder_and_full_model.md).)
- `model.generator` is one linear layer without a bias. It turns a vector of `D` numbers into `V` scores, one per vocabulary entry. The scores are called **logits**. A larger logit means "more likely". ([Part 5](00_transformer_line_by_line_5_decoder_and_full_model.md).)
- A **mask** is a tensor of `True`/`False` that says which positions attention may look at. `make_pad_mask` hides padding. `make_tgt_mask` also hides the future: position `i` may look only at positions `j <= i`. That second part is the **causal mask**. ([Part 2](00_transformer_line_by_line_2_attention_and_masks.md).)

The same ground is covered faster in [Chapter 10](10_training_and_inference.md) §10.8 (greedy, beam search, length penalty, sampling, key-value cache in two pages), [Chapter 9](09_build_it_yourself.md) Step 11 (you type a greedy decoder), [Chapter 5](05_sequences_before_transformers.md) §5.4 (the autoregressive idea) and [Chapter 16](16_probability_and_information_theory.md) §16.9 (sampling as an operation on a distribution). [Chapter 6](06_attention_intuition.md), [Chapter 7](07_transformer_architecture.md), [Chapter 8](08_math_deep_dive.md) and [Chapter 15](15_backprop_by_hand.md) cover the model itself. This lesson is the slow version of §10.8.

### How each line is taught

Every source line appears in a **listing**: a grey block announced by a comment such as `lbl:code/transformer.py:359-359`, which names the file and the line numbers. A test checks that each listing is an exact copy of those lines. Under each listing you will find, in this order: **Say it aloud** (the line as an English sentence), **What each name holds** (type, shape and real numbers), **The mathematics**, **The mechanics** (what the Python or PyTorch call does, shown first on three elements), **Why the line is there** (what happens without it, measured), **A common mistake** (with the real error message) and **Check yourself** (with a worked answer). Between lines, **How to think** passages list the questions an experienced reader asks.

Labels: **[run here]** marks output produced on the author's laptop CPU by the command shown above it. **[from docs]** marks a statement taken from official documentation, with its link.

### The two models this lesson uses

**The tiny model** is the section's shared model, `common.tiny_model()`: `V = 8`, `D = 4`, one layer, two heads, seeded and *untrained*. Its numbers are small enough to print in full, so every hand calculation uses it. Its example source is `[[3, 5, 4, 0]]`: one sentence (`B = 1`) of four positions (`S = 4`), the last of which is padding.

**The toy model** is trained inside `part7.py`, in a few seconds on the CPU, to reverse a string of digits. It calls the pieces of [`code/02_train_reverse_task.py`](../code/02_train_reverse_task.py) (the script that [part 6](00_transformer_line_by_line_6_loss_schedule_training_step.md) reads line by line): its `make_batch` and its vocabulary, with the loss and schedule from `transformer.py`. An untrained model writes noise. To see decoding decide something, you need a model that has learned something.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py setup
```

**[run here]**

<!-- p7:setup -->
```text
task: reverse a string of 3 to 10 digits; vocabulary V = 13 (0 <pad>, 1 <bos>, 2 <eos>, id = digit + 3)
model: d_model=32 n_layers=2 n_heads=2 d_ff=64 dropout=0.1; 43,168 parameters
training: seed 0, 600 updates of batch 64, label smoothing 0.1; last training loss 0.831
greedy exact match on 256 fresh inputs (seed 123): 224/256 = 87.5%
model.training after greedy_decode: False
```

Read the transcript. The vocabulary has 13 ids: the three reserved ones and the ten digits. A digit `d` has id `d + 3`, so the digit 4 is id 7. The model is deliberately under-trained (600 updates): it reverses 224 of 256 fresh inputs exactly. The 32 failures are what make the difference between decoders visible later. The last line is a first fact about `greedy_decode`: it leaves the model in evaluation mode (T7.4 explains).

The toy model's numbers come from one machine: an x86_64 laptop with torch 2.15.0, where training ends at a loss of 0.831. A processor of another kind rounds differently, so a model trained there ends at a different loss (0.855 on an aarch64 DGX Spark), and the examples that this lesson's searches find and the beam-minus-greedy differences will differ there too.

Every transcript in this lesson is printed by one named item of `part7.py`; `part7.py list` shows the names. The toy model is retrained from seed 0 each time a command needs it, so each command takes a few seconds.

### 🧠 Think: the question behind this chapter

The model answers one question: "given the source and the output so far, how likely is each next token?" A translation needs a whole output sequence. So someone must turn many small answers into one sequence. Which sequence should that be, and how much searching does it take to find it?

The paper that this code reproduces chose beam search: "We used beam search with a beam size of 4 and length penalty α = 0.6" (Vaswani et al. 2017, §6.1; explainer: [attention_is_all_you_need](../paper/explainers/attention_is_all_you_need_1706.03762.md)). It took the length penalty from Google's translation system (Wu et al. 2016; explainer: [wu_gnmt](../paper/explainers/wu_gnmt_1609.08144.md)). A natural belief (my estimate of the common view at the time) was that a wider search gives a better output, because it finds sequences that the model scores higher; Koehn and Knowles (2017, arXiv:1706.03872) list beam search among six open challenges for neural translation. The simplest decoder, **greedy** decoding, does no search at all: it takes the single most likely token at every step.

The 🔬 experiment in T7.19 tests that belief on the toy model: three training seeds, 200 fresh inputs each, greedy against beam search with beam size 4. The measured quantity is the exact-match count (how many of the 200 outputs are the correct reversal, `<eos>` included).

Write down two things now. First, a direction: will beam size 4 score higher than greedy on **all three** seeds, on **some**, or on **none**? Second: when the two decoders return different sequences, how often does the beam's sequence have the higher model probability: always, mostly, or about half the time?

Prediction: ____ (write it in your log before continuing)

---

## T7.1 Two words: "inference" and "autoregressive"

**Inference** means using a trained model to produce an output. No learning happens: no loss, no gradient, no weight changes. **Decoding** is the name for inference in a sequence model: the procedure that produces the output tokens. (The word is used twice in this field. The *decoder* is a part of the network. *Decoding* is the loop around it. `greedy_decode` is a decoding procedure that calls the decoder.)

**Autoregressive** means: the model produces its output one token at a time, and each token it has produced becomes part of its own input for the next one. "Auto" means self; "regressive" means predicting from earlier values. The paper says it in §3.1: "At each step the model is auto-regressive [10], consuming the previously generated symbols as additional input when generating the next."

For a single source, **this greedy loop calls the decoder once per generated token after `<bos>`**, including `<eos>` if it is produced. Beam search instead calls it once per expansion step over the open hypotheses. It can keep running after the eventual winner finishes; T7.18 shows that case. In a greedy batch, calls continue until every row finishes or the length limit is reached (T7.9).

### Why inference differs from training

During training the correct output is known. The training code gives the decoder the *whole* correct output at once, shifted one place to the right so that position `i` sees the correct tokens before `i`. That is called **teacher forcing** (the teacher supplies the right previous tokens, whatever the model would have guessed). The causal mask stops each position from seeing later positions. One decoder call then yields a prediction for every position at the same time. (Part 6 reads that call on line 79 of the training script.)

At inference there is no correct output to give. The future tokens do not exist yet: the model has not written them. So the only possible input is what the model itself has written so far, and the loop is forced.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py calls
```

**[run here]**

<!-- p7:calls -->
```text
TRAINING-STYLE CALL (teacher forcing): the whole target is given
  encoder calls 1, decoder calls 1, decoder input shapes [(1, 4)]
  logits shape (1, 4, 13): one row of 13 scores for each of the 4 positions
GREEDY DECODING: no target exists; the model writes it one token per call
  encoder calls 1, decoder calls 4, decoder input shapes [(1, 1), (1, 2), (1, 3), (1, 4)]
  output ids [1, 7, 4, 6, 2] = <bos> 4 1 3 <eos>
  tokens produced after <bos>: 4; decoder calls: 4
```

Read it line by line. In the training-style call the decoder ran once on 4 target positions and returned logits of shape `(1, 4, 13)`: for each of the 4 positions, 13 scores. In greedy decoding the encoder still ran once, but the decoder ran 4 times, on inputs of 1, 2, 3 and 4 positions. Four tokens came out (`4 1 3 <eos>`), so there were four calls.

**How to think.** When you meet any generation code, ask three questions in this order. (1) Where is the loop, and what grows inside it? (2) What is computed once, outside the loop? (3) What decides when the loop stops? Keep those three in mind for both functions below.

**Check yourself.** A source has 6 digits. How many decoder calls does greedy decoding make to reverse it, if the model is right? *(Seven. Six digits and one `<eos>` are seven tokens, and each token costs one call. T7.20 measures it: 7.)*

---

## T7.2 Lines 352–354: the banner

<!-- lbl:code/transformer.py:352-354 -->
```python
# ---------------------------------------------------------------------------
# Inference: greedy decoding and beam search (Sec 6.1)
# ---------------------------------------------------------------------------
```

**Say it aloud.** "Comment: a rule of dashes. Comment: Inference: greedy decoding and beam search, section six point one. Comment: a rule of dashes."

**What it is.** Three comment lines. Python ignores everything from `#` to the end of a line, so these lines do nothing when the file runs. They are a signpost for the human reader: every group of functions in this file opens with such a banner, and the banner names the part of the paper that the group implements.

**The paper.** "Sec 6.1" is §6.1, "Machine Translation", inside §6 "Results". The decoding settings take two sentences there: "We used beam search with a beam size of 4 and length penalty α = 0.6 [38]. These hyperparameters were chosen after experimentation on the development set. We set the maximum output length during inference to input length + 50, but terminate early when possible [38]." Reference [38] is the GNMT paper (Wu et al. 2016). Three things in those sentences become code below: the beam size (the default `beam_size=4`), the length penalty (the default `alpha=0.6`) and the maximum output length (the argument `max_len`, with the early stop on lines 371–372 and 405–406).

**A point the banner hides.** The paper does not mention greedy decoding. `greedy_decode` is here because it is the simplest decoder, because the training script uses it to measure progress, and because beam search with beam size 1 *is* greedy decoding (T7.18 proves it by experiment).

**Check yourself.** Which of the paper's three inference settings is not a default argument in this file? *(The maximum output length. The paper used "input length + 50"; here the caller chooses `max_len`. The reverse-task script passes `MAX_LEN + 2 = 12`.)*

---

## T7.3 Lines 355–358: the decorator, the signature and the docstring

<!-- lbl:code/transformer.py:355-358 -->
```python
@torch.no_grad()
def greedy_decode(model, src, max_len, bos_idx, eos_idx):
    """Greedily generate tokens; max_len must be an integer >= 1.
    src: (B, S). Returns (B, <=max_len), counting the leading BOS."""
```

**Say it aloud.** "At torch dot no-grad, called. Define greedy decode, taking model, source, max len, B-O-S index and E-O-S index. Docstring: generate one token at a time, always taking the most likely next token. Source is B by S. Returns B by at most max len, including the leading B-O-S."

### Line 356, the signature

`def` starts a function definition. The function has five **parameters** (names that receive the caller's values):

| Name | Type | Meaning | Value in the tiny example |
|---|---|---|---|
| `model` | a `Transformer` | the trained network | `common.tiny_model()` |
| `src` | integer tensor, shape `(B, S)` | the source token ids, one row per sentence | `[[3, 5, 4, 0]]`, shape `(1, 4)` |
| `max_len` | `int`, at least 1 | the longest output allowed, **counting `<bos>`** | `5` |
| `bos_idx` | `int` | the id of `<bos>` | `1` |
| `eos_idx` | `int` | the id of `<eos>` | `2` |

There are no default values, so the caller must pass all five. The function does not look the special ids up in the model: the model's configuration stores only the padding id, so the caller supplies the other two.

### Lines 357–358, the docstring

A string written directly under a `def` line is the function's **docstring**: Python stores it as `greedy_decode.__doc__` and `help(greedy_decode)` prints it. It makes two promises that you should check against the code: the input shape `(B, S)`, and the output shape `(B, <=max_len)` *including* the leading `<bos>`. The docstring explicitly requires an integer `max_len >= 1` for that length bound. The function does not validate it: `max_len=0` or `-1` still returns `[[1]]` on the tiny example, since it creates `<bos>` before the empty loop. With `max_len=1` it also returns only `<bos>`, now within the bound. T7.8 shows shape `(1, 5)` for `max_len=5`.

### Line 355, `@torch.no_grad()`

A line that starts with `@` directly above a `def` is a **decorator**. `@something` above `def f` means: "after defining `f`, replace it by `something(f)`". Here `something` is `torch.no_grad()`, an object that wraps the function so that gradient tracking is switched off while the function runs and switched back afterwards. **[from docs]** The decorator syntax is defined in the Python glossary, [docs.python.org/3/glossary.html#term-decorator](https://docs.python.org/3/glossary.html#term-decorator).

What is gradient tracking? During training PyTorch records every operation on tensors that need gradients, so that `loss.backward()` can later walk the record backwards and compute how to change each weight. The record is called the **computation graph**. Each recorded result carries `requires_grad=True` and a `grad_fn` (the operation that made it). Recording costs memory and time. At inference nobody will call `backward()`, so the record is waste.

**[from docs]** [torch.no_grad](https://docs.pytorch.org/docs/2.15/generated/torch.no_grad.html): "It will reduce memory consumption for computations that would otherwise have requires_grad=True."

**The mechanics, on three elements.**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py nograd
```

**[run here]**

<!-- p7:nograd -->
```text
outside no_grad:  y = 12.0  y.requires_grad = True  y.grad_fn is None: False
inside no_grad:   z = 12.0  z.requires_grad = False  z.grad_fn is None: True
decorated function: w = 12.0  w.requires_grad = False
torch.is_grad_enabled() after the call: True
tiny greedy decorated: logits.requires_grad per call = [False, False, False, False]
   ids.requires_grad = False; ids.grad_fn = None
tiny greedy unwrapped: logits.requires_grad per call = [True, True, True, True]
   ids.requires_grad = False; ids.grad_fn = None
z.backward() -> RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn
```

Line by line. `x` holds 1, 2, 3 and asks for gradients. Outside `no_grad`, the sum of the doubled values, 12, is recorded: `requires_grad` is `True` and there is a `grad_fn`. Inside `with torch.no_grad():` the same arithmetic gives the same 12, but nothing is recorded. The decorated function behaves like the `with` block. Gradient mode is back on after the call. The tiny model compares the same decoding loop with and without the decorator. Its intermediate floating-point logits require gradients only in the unwrapped call. The returned integer ids have `requires_grad=False` and `grad_fn=None` in both calls: `argmax` does not connect them to the logits through autograd. Token ids alone cannot demonstrate the decorator’s effect. The last line is what happens if you try to learn from an unrecorded result: a `RuntimeError`.

**What `no_grad` does not change.** The numbers. `y`, `z` and `w` are all 12. `no_grad` changes bookkeeping only.

**Why the line is there.** Without it the encoder and decoder build unnecessary computation graphs. The encoder memory can retain its graph during the loop, and this model stores attention tensors that can retain graphs even after the call returns. The integer tensor `ys` does not retain those graphs or join the decoding steps into one graph. Turning recording off saves this unused bookkeeping.

**A common mistake.** Writing `@torch.no_grad` without the parentheses. Recent PyTorch versions accept both spellings; older versions (before 2.0) do not, and the function is replaced by a context-manager object that cannot be called as intended. Write the parentheses, as this file does. (That older behaviour is not reproduced here; it is listed under "Unverified claims" in the sources.)

**Check yourself.** After `ys = greedy_decode(...)`, is gradient tracking on or off in the rest of your program? *(It returns to the caller’s previous mode. Here that mode was on, so the transcript prints `True`; if the caller already had gradients disabled, they stay disabled.)*

---

## T7.4 Line 359: `model.eval()`

<!-- lbl:code/transformer.py:359-359 -->
```python
    model.eval()
```

**Say it aloud.** "Model dot eval, called." Or in plain words: "Put the model in evaluation mode."

**What each name holds.** `model` is the `Transformer`. Before the line, its flag `model.training` may be `True` (the training loop sets it with `model.train()`). After the line, `model.training` is `False`, and so is the same flag on every layer inside the model.

**The mechanics.** Every `nn.Module` has a boolean attribute `training`. `module.eval()` sets it to `False` on the module and on all its sub-modules. **[from docs]** [torch.nn.Module.eval](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html): "This has an effect only on certain modules." Most layers ignore the flag. In this model exactly one kind of layer reads it: **dropout**.

**Dropout, in three sentences.** During training, a dropout layer with probability `p` sets each number that passes through it to zero with probability `p`, independently, and multiplies the survivors by `1/(1-p)` so the expected total is unchanged. It is a regulariser: the network cannot rely on any single number. In evaluation mode a dropout layer passes its input through unchanged. **[from docs]** [torch.nn.Dropout](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Dropout.html): "This means that during evaluation the module simply computes an identity function." (Paper: §5.4, "Residual Dropout", $P_{drop} = 0.1$ for the base model.)

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py evalmode
```

**[run here]**

<!-- p7:evalmode -->
```text
Dropout(p=0.5), train mode, call 1: [0.0, 0.0, 2.0, 0.0, 0.0, 0.0]
Dropout(p=0.5), train mode, call 2: [2.0, 2.0, 0.0, 2.0, 2.0, 2.0]
Dropout(p=0.5), eval mode,  call 1: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
Dropout(p=0.5), eval mode,  call 2: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
toy model, train mode + no_grad: model.training = True; two calls differ by at most 1.8008
   argmax of call 1 = 4, argmax of call 2 = 4
toy model, eval mode + no_grad:  model.training = False; two calls differ by at most 0.0000
eval mode WITHOUT no_grad: logits.requires_grad = True (eval() does not switch gradients off)
Dropout modules in the toy model: 21; all in eval mode: True
```

Line by line. A dropout layer with `p = 0.5` receives six ones. In train mode, each call zeroes a different random subset and scales the survivors to `1/(1-0.5) = 2.0`; two calls disagree. In eval mode the six ones come back untouched, every time. The toy model has 21 dropout layers. In train mode, two calls on the *same* input give logits that differ by up to 1.8008; in eval mode the difference is 0. The line before last matters: `eval()` does **not** switch gradients off. The result still has `requires_grad = True`.

**The two switches are independent.** Learn this table.

| Switch | What it changes | What it does not change |
|---|---|---|
| `torch.no_grad()` | stops recording operations for `backward()` | the numbers; dropout still drops in train mode |
| `model.eval()` | dropout becomes the identity (and batch normalisation, in models that have it, uses its stored statistics) | gradient recording stays on |

The transcript proves both rows: "train mode + no_grad" still gives two different answers, and "eval mode WITHOUT no_grad" still records gradients. `greedy_decode` uses both switches because it wants both effects.

**Why the line is there: the experiment.** `part7.py no_eval` makes line 359 do nothing and decodes the same 256 inputs three times with dropout active.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py no_eval
```

**[run here]**

<!-- p7:no_eval -->
```text
with model.eval()   : 224/256 exact, the same on every run
without model.eval(): 92/256, 112/256, 119/256 exact on three runs (dropout seeds 0, 1, 2)
```

With evaluation mode the model reverses 224 of 256 inputs, and it gives the same answer every run. Without it, dropout corrupts every decoder call; the score falls to 92, 112 and 119 of 256, and it changes from run to run. Errors also compound: one wrong token becomes part of the input of every later step.

**A side effect to know.** `model.eval()` is not undone when the function returns (the setup transcript printed `model.training after greedy_decode: False`). That is why the training script calls `model.train()` at the top of every training step: the progress check every 250 steps calls `greedy_decode`, which leaves the model in evaluation mode.

**A common mistake.** Believing that `torch.no_grad()` makes a model deterministic. It does not; the first toy-model line of the transcript shows a difference of 1.8008 under `no_grad`. If your generated text changes between two identical runs, check `model.training` first.

**Check yourself.** A colleague removes `model.eval()` "because `@torch.no_grad()` already handles inference". What changes? *(Dropout stays active whenever the caller left the model in train mode. Outputs become random and worse: here 92 to 119 of 256 instead of 224. Gradient recording is unaffected by either choice.)*

---

## T7.5 Lines 360–362: the padding id, the source mask and the memory

<!-- lbl:code/transformer.py:360-362 -->
```python
    pad = model.cfg.pad_idx
    src_mask = make_pad_mask(src, pad)
    memory = model.encode(src, src_mask)
```

**Say it aloud.** "Pad equals model dot config dot pad index. Source mask equals make pad mask of source and pad. Memory equals model dot encode of source and source mask."

These three lines are the work that is done **once**, before the loop. From here on, run the tiny model beside the text:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py g_setup
```

**[run here]**

<!-- p7:g_setup -->
```text
call: greedy_decode(model, src, max_len=5, bos_idx=1, eos_idx=2)   on the shared tiny model
src = [[3, 5, 4, 0]]  shape (1, 4)  (B = 1 sentence, S = 4 source positions, id 0 is <pad>)
after line 359: model.training = False
after line 360: pad = 0
after line 361: src_mask = [[[[True, True, True, False]]]]  shape (1, 1, 1, 4)  dtype torch.bool
after line 362: memory shape (1, 4, 4) = (B, S, D)
     [0.5286, 1.173, -0.1811, -1.5205]
     [0.6903, -0.7698, 1.2497, -1.1701]
     [0.3041, -0.9713, 1.5044, -0.8371]
     [0.3859, -1.6555, 1.025, 0.2446]
after line 363: ys = [[1]]  shape (1, 1)  dtype torch.int64
after line 364: done = [False]  shape (1,)  dtype torch.bool
```

The values in this transcript are not recomputed by `part7.py`. They are the function's own local variables, captured while the unchanged `greedy_decode` ran. (`part7.py` uses Python's `sys.settrace` for that: Python calls a watcher function before each line of the watched function, and the watcher copies the local variables. **[from docs]** [sys.settrace](https://docs.python.org/3/library/sys.html#sys.settrace).)

### Line 360

`model.cfg` is the configuration object stored by the model's constructor; `.pad_idx` is its padding id. After the line, `pad` is the Python integer `0`. The line exists so that the next lines can say `pad` instead of `model.cfg.pad_idx` four times.

### Line 361

`make_pad_mask(src, pad)` compares every source id with the padding id and reshapes the result. Before: `src = [[3, 5, 4, 0]]`, shape `(1, 4)` = `(B, S)`. After: `src_mask = [[[[True, True, True, False]]]]`, shape `(1, 1, 1, 4)` = `(B, 1, 1, S)`, type boolean. `True` means "a real token, attention may look here"; the fourth position is padding, so it is `False`. The two extra axes of size 1 let the mask broadcast over attention heads and over query positions (part 2 derives that).

*By hand:* `3 != 0` is `True`; `5 != 0` is `True`; `4 != 0` is `True`; `0 != 0` is `False`. That is the tensor.

### Line 362

`model.encode` embeds the four source ids, adds positions and runs the encoder layer. After the line, `memory` has shape `(1, 4, 4)` = `(B, S, D)`: for the one sentence, four positions, each a vector of four numbers. The transcript prints all sixteen. Row 0 is the vector for source token 3 at position 0, and so on. Row 3 belongs to the padding position; it is computed but the source mask stops the decoder from ever reading it.

**The mathematics.** In the paper's words (§3.1): "the encoder maps an input sequence of symbol representations $(x_1, \ldots, x_n)$ to a sequence of continuous representations $\mathbf{z} = (z_1, \ldots, z_n)$. Given $\mathbf{z}$, the decoder then generates an output sequence $(y_1, \ldots, y_m)$ of symbols one element at a time." Here $n = S = 4$, each $x_i$ is one source token, and each $z_i$ is one row of `memory`. $\mathbf{z}$ depends only on the source. It does not depend on any output token.

**Why line 362 is outside the loop.** Because $\mathbf{z}$ does not depend on the output, computing it again at every step would give the same tensor. T7.21's ablation transcript measures it: encoding the same source twice changes the memory by `0.0e+00`. So the code encodes once and **reuses the memory** in every decoder call. This is the first saving in the function, and it is free.

**How to think.** Ask of every line before a loop: "does this depend on anything that changes inside the loop?" `pad`: no. `src_mask`: no, the source is fixed. `memory`: no. Then it belongs outside.

**A common mistake.** A padding id that does not match the data. The function does not receive the padding id as an argument; it reads it from `model.cfg.pad_idx`. So the mistake is made elsewhere: the model was built with one `pad_idx` and the source was padded with a different id. Then `src_mask` is `True` on padding, the encoder attends to filler tokens, and the output for a short sentence depends on how much padding its batch happened to add. The symptom is a sentence that decodes differently alone and in a batch.

**Check yourself.** For `src = [[6, 0, 0]]` and `pad = 0`, write `src_mask` and its shape. *(`[[[[True, False, False]]]]`, shape `(1, 1, 1, 3)`.)*

---

## T7.6 Lines 363–364: the start token and the "finished" flags

<!-- lbl:code/transformer.py:363-364 -->
```python
    ys = torch.full((src.size(0), 1), bos_idx, dtype=torch.long, device=src.device)
    done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
```

**Say it aloud.** "Y-s equals torch dot full, of the shape source-size-zero by one, filled with B-O-S index, data type torch long, on the source's device. Done equals torch dot zeros, of source-size-zero elements, data type torch bool, on the source's device."

**What each name holds** (from the transcript above). `ys` is the output written so far. After line 363 it is `[[1]]`, shape `(1, 1)` = `(B, 1)`, type `int64`: one row per sentence, one column, holding `<bos>`. `done` is one boolean per sentence: "has this sentence already produced `<eos>`?". After line 364 it is `[False]`, shape `(1,)` = `(B,)`.

**The pieces.**

- `src.size(0)` is the length of axis 0 of `src`, the batch size `B`. Here `1`.
- `torch.full(size, fill_value)` makes a tensor of the given shape with every element equal to `fill_value`. **[from docs]** [torch.full](https://docs.pytorch.org/docs/2.15/generated/torch.full.html).
- `dtype=torch.long` asks for 64-bit integers. Token ids must be integers because the embedding layer uses them as row numbers.
- `device=src.device` puts the new tensor where `src` lives (CPU here; a GPU if the caller moved the source there). Two tensors on different devices cannot be combined.
- `torch.zeros(n, dtype=torch.bool)` makes `n` values that are all `False` (zero means `False`). **[from docs]** [torch.zeros](https://docs.pytorch.org/docs/2.15/generated/torch.zeros.html).

**Why start from `<bos>`.** The decoder needs at least one input position to produce its first prediction. During training every target began with `<bos>` (the "shifted right" input; paper §3.1 and Figure 1). So the model has learned what should follow `<bos>`: the first real output token. Starting from the same token at inference puts the model in the situation it was trained for.

**The mechanics on small examples** (this transcript serves lines 363–372):

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py mechanics_greedy
```

**[run here]**

<!-- p7:mechanics_greedy -->
```text
torch.full((2, 1), 1, dtype=torch.long)      -> [[1], [1]]
torch.zeros(3, dtype=torch.bool)             -> [False, False, False]
scores                                       -> [[0.1, 2.0, -1.0], [3.0, 0.5, 0.2]]  shape (2, 3)
scores.argmax(-1)                            -> [1, 0]  (one column number per row)
scores.argmax()                              -> 3  (no dim: position in the flattened tensor)
x = torch.arange(24).view(2, 3, 4); x[:, -1] -> [[8, 9, 10, 11], [20, 21, 22, 23]]  shape (2, 4)
x[-1] (a different thing)                    -> shape (3, 4)
tok.masked_fill(done, 0)                     -> [7, 0, 9]  (tok itself is still [7, 2, 9] )
tok.unsqueeze(1)                             -> [[7], [2], [9]]  shape (3, 1)
torch.cat([ys, tok.unsqueeze(1)], dim=1)     -> [[1, 7], [1, 2], [1, 9]]
tok == 2                                     -> [False, True, False]
done |= tok == 9                             -> [False, True, True]  same object as before: True
done.all()                                   -> False   bool(done.all()) -> False
list(range(5 - 1))                           -> [0, 1, 2, 3]
```

Keep this transcript open; the next sections point back to its lines.

**A common mistake.** Making `ys` with shape `(B,)` instead of `(B, 1)`, for example by writing `torch.full((src.size(0),), bos_idx)`. The decoder expects two axes, `(B, T)`: axis 0 counts sentences and axis 1 counts tokens. A tensor with one axis has no axis 1. This code does not go on silently. The first pass of the loop stops on line 366, inside `make_tgt_mask`, which asks for `tgt.size(1)`: `IndexError: Dimension out of range (expected to be in range of [-1, 0], but got 1)`. Read that message as "you asked for axis 1 of a tensor that has only axis 0". The cure is the extra `1` in the shape `(src.size(0), 1)`. (Checked on the tiny model with three sources; output in `runs/review_20261208/review-tlbl-b/part7/check_1d_ys_out.txt`.)

**Check yourself.** For a batch of 3 sources, what are `ys` and `done` after lines 363–364? *(`ys = [[1], [1], [1]]`, shape `(3, 1)`; `done = [False, False, False]`, shape `(3,)`.)*

---

## T7.7 Lines 365–367: the loop, one decoder call and the choice

<!-- lbl:code/transformer.py:365-367 -->
```python
    for _ in range(max_len - 1):
        out = model.decode(ys, memory, src_mask, make_tgt_mask(ys, pad))
        next_tok = model.generator(out[:, -1]).argmax(-1)
```

**Say it aloud.** "For underscore in range of max len minus one. Out equals model dot decode of y-s, memory, source mask, and make target mask of y-s and pad. Next tok equals model dot generator of out, all rows, last position; arg max over the last axis."

### Line 365, the loop

With the required `max_len >= 1`, `range(max_len - 1)` produces the integers `0, 1, …, max_len - 2`: exactly `max_len - 1` values (the mechanics transcript shows `list(range(5 - 1))` is `[0, 1, 2, 3]`). The loop variable is named `_`, a Python convention for "I do not use this value". The body runs at most `max_len - 1` times. Why minus one? `ys` already holds one token, `<bos>`. Each pass adds one token. After `max_len - 1` passes `ys` has `max_len` tokens. That is the docstring's promise "`<=max_len`, counting the leading BOS". **[from docs]** [range](https://docs.python.org/3/library/stdtypes.html#range).

### Line 366, one decoder call

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py g_step1
```

**[run here]**

<!-- p7:g_step1 -->
```text
iteration 1 of the loop (the variable _ is 0)
line 366 inputs: ys = [[1]] -> make_tgt_mask(ys, pad) = [[[[True]]]]
after line 366: out shape (1, 1, 4) = (B, T, D);  out = [[[1.4102, -1.3169, -0.4159, 0.3226]]]
line 367, piece by piece:
   out[:, -1]                  shape (1, 4) = (B, D): [[1.4102, -1.3169, -0.4159, 0.3226]]
   model.generator(out[:, -1]) shape (1, 8) = (B, V): [[0.6711, 0.962, -0.169, 0.8673, -0.7397, 0.5883, 0.7742, 1.2039]]
   .argmax(-1)                 shape (1,) = (B,): [7]
after line 368: next_tok = [7]  (done was [False], so nothing was replaced)
after line 369: ys = [[1, 7]]  shape (1, 2)
after line 370: done = [False]
line 371: done.all() = False -> the loop continues
```

The call has four arguments.

1. `ys`: everything written so far, shape `(B, T)`. In iteration 1, `[[1]]`, so `T = 1`.
2. `memory`: the encoder's output, shape `(B, S, D)`, the same tensor in every iteration.
3. `src_mask`: tells the decoder's cross-attention which memory rows are padding.
4. `make_tgt_mask(ys, pad)`: the mask for the decoder's self-attention, built **fresh in every iteration** because `ys` has grown. Its shape is `(B, 1, T, T)`. In iteration 1 it is the 1-by-1 mask `[[[[True]]]]`.

The result `out` has shape `(B, T, D)`: one vector of `D = 4` numbers for each of the `T` positions written so far. In iteration 1 that is one vector, `[1.4102, -1.3169, -0.4159, 0.3226]`.

**The growing target mask.** In iteration `t` the mask is `t` by `t` and lower-triangular. T7.8's transcript prints the last one, for `T = 4`. At inference the mask may look pointless: no future tokens exist, so what is there to hide? The answer is in T7.21's ablation: the model was *trained* with every position blind to later positions. If position 1 is allowed to look at position 3 at inference, it computes a vector it never produced in training, and the positions after it read that vector. With an all-`True` mask the toy model falls from 224 to 107 exact outputs of 256.

### Line 367, three operations in one line

Read the line from the inside out.

**(a) `out[:, -1]`** — "out, all rows, last position". Indexing a `(B, T, D)` tensor with `[:, -1]` keeps every row of axis 0 (the colon), takes the last index of axis 1 (the `-1`), and keeps all of axis 2 (not mentioned, so kept). The result has shape `(B, D)`: for each sentence, the vector of its **last** position. The mechanics transcript shows it on `x = torch.arange(24).view(2, 3, 4)`: `x[:, -1]` is `[[8, 9, 10, 11], [20, 21, 22, 23]]`, the last row of each block.

Why the last position? Position `i` of the decoder output predicts token `i + 1`. Positions `0 … T-2` predict tokens that are already written. Only position `T - 1`, the last, predicts a token that does not exist yet. The other `T - 1` vectors are computed and thrown away. (T7.21 counts that waste.)

**(b) `model.generator(...)`** — the linear layer from `D` to `V`. It multiplies the vector by the weight matrix `W` of shape `(V, D)`: for each vocabulary entry `v`, $\text{logit}_v = \sum_{d=0}^{D-1} h_d\,W_{v,d}$, where $h$ is the last-position vector. There is no bias term (the constructor passes `bias=False`). The result has shape `(B, V)` = `(1, 8)`: eight scores.

**(c) `.argmax(-1)`** — "arg max over the last axis". `argmax` returns the **index** of the largest value, not the value. With `-1` it works along the last axis, so each row of `(B, V)` becomes one integer: shape `(B,)`. **[from docs]** [torch.argmax](https://docs.pytorch.org/docs/2.15/generated/torch.argmax.html): "If there are multiple maximal values then the indices of the first maximal value are returned."

**The mathematics.** Write $x$ for the source and $y_{<t}$ for the output tokens before step $t$. The model defines a probability for every candidate next token $v$:

$$P(y_t = v \mid y_{<t}, x) = \text{softmax}(\text{logits})_v = \frac{e^{\text{logit}_v}}{\sum_{u=0}^{V-1} e^{\text{logit}_u}}.$$

Say it: "the probability that token t is v, given the earlier tokens and the source, is e to the logit of v, divided by the sum of e to every logit." Greedy decoding chooses

$$\hat{y}_t = \arg\max_v P(y_t = v \mid \hat{y}_{<t}, x).$$

Say it: "y-hat t is the v that makes the probability largest." The hat marks a chosen value.

**Why the code calls `argmax` on logits and never computes the softmax.** The exponential function is increasing: if $a > b$ then $e^a > e^b$. The denominator is the same positive number for every $v$. So the largest logit gives the largest probability, and the *index* of the maximum is the same. Skipping the softmax saves work and changes nothing. The check:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py g_hand
```

**[run here]**

<!-- p7:g_hand -->
```text
h = out[0, -1] = [1.4102, -1.3169, -0.4159, 0.3226]
row 7 of the generator weight W (shape (8, 4) = (V, D)) = [0.4657, -0.2034, -0.4546, 0.2798]
using the displayed four-decimal operands:
   (1.4102)(0.4657) + (-1.3169)(-0.2034) + (-0.4159)(-0.4546) + (0.3226)(0.2798)
 = (0.65673014) + (0.26785746) + (0.18906814) + (0.09026348)
 = 1.20391922; rounded once to four decimals: 1.2039
rounding each product first: 0.6567 + 0.2679 + 0.1891 + 0.0903 = 1.2040
tensor entry model.generator(out[:, -1])[0, 7] = 1.2039
all 8 logits: [0.6711, 0.962, -0.169, 0.8673, -0.7397, 0.5883, 0.7742, 1.2039]
largest logit: 1.2039 at index 7 -> next_tok = [7]
softmax of the logits (not computed by greedy_decode; shown to prove the order is the same):
   [0.1256, 0.168, 0.0542, 0.1528, 0.0306, 0.1156, 0.1392, 0.214] -> argmax 7
```

**One entry by hand.** Treat the displayed four-decimal entries of $h$ and row 7 of $W$ as exact inputs to this hand calculation. Their products are:

- $1.4102 \times 0.4657 = 0.65673014$
- $(-1.3169) \times (-0.2034) = 0.26785746$
- $(-0.4159) \times (-0.4546) = 0.18906814$
- $0.3226 \times 0.2798 = 0.09026348$
- sum: $0.65673014 + 0.26785746 + 0.18906814 + 0.09026348 = 1.20391922 \approx 1.2039$.

Round only the final sum to four decimal places. If you round each product first, you instead add $0.6567 + 0.2679 + 0.1891 + 0.0903 = 1.2040$. The transcript computes both routes with exact decimal arithmetic. The model uses the unrounded tensor entries; its logit also rounds to `1.2039`. This agreement is at the displayed precision, not an exact equality of the underlying calculations.

Among the eight logits, index 7 is largest, so `next_tok = [7]`. The last two transcript lines show that index 7 also has the largest probability, about 0.214. For an untrained model with 8 tokens, a flat guess is $1/8 = 0.125$ each; the larger probability does not show that the model has learned this task.

**Ties.** If two logits were exactly equal and largest, `argmax` returns the first (the docs sentence above). With real-valued logits that almost never happens.

**A common mistake: `out[-1]` instead of `out[:, -1]`.** `out[-1]` takes the last *sentence* of the batch, not the last *position*. T7.22's transcript produces it: with `B = 1`, `T = 3` the correct expression gives one token, shape `(1,)`; `out[-1]` gives shape `(3,)`, three tokens, one per position. With `B = 1` no error is raised until the next line fails to concatenate.

**A second mistake: `argmax()` without the axis.** The mechanics transcript shows `scores.argmax()` returning `3` for a 2-by-3 tensor: the position in the *flattened* tensor, a single number for the whole batch.

**Check yourself.** In iteration 3, `ys` is `[[1, 7, 7]]`. Give the shapes of `make_tgt_mask(ys, pad)`, `out`, `out[:, -1]`, the generator output and `next_tok`. *(`(1, 1, 3, 3)`; `(1, 3, 4)`; `(1, 4)`; `(1, 8)`; `(1,)`.)*

---

## T7.8 Lines 368–373: keep finished rows quiet, append, stop

<!-- lbl:code/transformer.py:368-370 -->
```python
        next_tok = next_tok.masked_fill(done, pad)
        ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
        done |= next_tok == eos_idx
```

**Say it aloud.** "Next tok equals next tok, masked fill, where done, with pad. Y-s equals torch dot cat of the list y-s and next tok unsqueezed at one, along dimension one. Done or-equals next tok equals-equals E-O-S index."

### Line 368

`tensor.masked_fill(mask, value)` returns a copy of the tensor in which every element whose mask is `True` is replaced by `value`. **[from docs]** [torch.Tensor.masked_fill](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.masked_fill.html). The mechanics transcript: `tok = [7, 2, 9]`, `done = [False, True, False]` gives `[7, 0, 9]`, and `tok` itself is unchanged, so the code assigns the result back to `next_tok`.

Meaning: for every sentence that already produced `<eos>`, throw away what the model just predicted and write `<pad>` instead. A finished sentence stays in the batch (a tensor must stay rectangular), but from now on it only collects padding. In iteration 1, `done` is `[False]`, so nothing is replaced. T7.9 shows the line at work on a batch of two.

### Line 369

`next_tok` has shape `(B,)`. `ys` has shape `(B, T)`. To glue a new column onto `ys`, the new piece must have shape `(B, 1)`.

- `next_tok.unsqueeze(1)` inserts an axis of length 1 at position 1: `(B,)` becomes `(B, 1)`. The mechanics transcript: `[7, 2, 9]` becomes `[[7], [2], [9]]`. **[from docs]** [torch.unsqueeze](https://docs.pytorch.org/docs/2.15/generated/torch.unsqueeze.html).
- `torch.cat([a, b], dim=1)` joins tensors along an existing axis; here axis 1, the time axis. All other axes must have equal lengths. **[from docs]** [torch.cat](https://docs.pytorch.org/docs/2.15/generated/torch.cat.html): "All tensors must either have the same shape (except in the concatenating dimension) or be a 1-D empty tensor with size (0,)."

After the line `ys` has shape `(B, T + 1)`: in iteration 1, `[[1, 7]]`. `torch.cat` builds a *new* tensor each time; the old `ys` is not modified, and the name `ys` is rebound to the new one.

### Line 370

`next_tok == eos_idx` compares element by element and gives booleans, shape `(B,)`. `a |= b` is the in-place "or": each element of `done` becomes `done or (next_tok == eos)`. Once `True`, a flag can never become `False` again, because `True or anything` is `True`. The mechanics transcript confirms that `|=` changes the existing tensor (`same object as before: True`). **[from docs]** Python's rule for `|=`: [augmented assignment](https://docs.python.org/3/reference/simple_stmts.html#augmented-assignment-statements).

**The order of lines 368 and 370 matters.** Line 368 uses the flags from *previous* iterations. So the `<eos>` token itself is kept in `ys` (the flag for that row is still `False` when 368 runs), and only later tokens are replaced by padding.

<!-- lbl:code/transformer.py:371-373 -->
```python
        if done.all():
            break
    return ys
```

**Say it aloud.** "If done dot all, break. Return y-s."

`done.all()` is `True` only when every element of `done` is `True`: every sentence in the batch has produced `<eos>`. **[from docs]** [torch.all](https://docs.pytorch.org/docs/2.15/generated/torch.all.html). `break` leaves the `for` loop immediately. Line 373 returns the token ids, shape `(B, T_final)`, with `<bos>` in column 0.

**There are exactly two ways out of the loop.** (1) Every sentence has produced `<eos>` (lines 371–372). (2) The loop has run `max_len - 1` times (line 365). The second exit protects against a model that never predicts `<eos>`; without a maximum length such a model would loop forever. This is the paper's "maximum output length … but terminate early when possible" (§6.1).

Here is the whole run on the tiny model:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py g_rest
```

**[run here]**

<!-- p7:g_rest -->
```text
it  ys going in        tgt mask shape  out shape   logits of the last position                                        next_tok  ys coming out       done
1   [[1]]              (1, 1, 1, 1)    (1, 1, 4)   [0.6711, 0.962, -0.169, 0.8673, -0.7397, 0.5883, 0.7742, 1.2039]   [7]       [[1, 7]]            [False]
2   [[1, 7]]           (1, 1, 2, 2)    (1, 2, 4)   [0.5963, 1.0497, -0.0362, 1.0076, -0.7589, 0.6855, 1.0881, 1.1899] [7]       [[1, 7, 7]]         [False]
3   [[1, 7, 7]]        (1, 1, 3, 3)    (1, 3, 4)   [0.5668, 1.0644, -0.0037, 0.993, -0.7846, 0.8059, 1.1904, 1.1257]  [6]       [[1, 7, 7, 6]]      [False]
4   [[1, 7, 7, 6]]     (1, 1, 4, 4)    (1, 4, 4)   [0.5254, 1.0894, 0.0538, 1.0298, -0.7905, 0.8662, 1.3209, 1.0911]  [6]       [[1, 7, 7, 6, 6]]   [False]
returned: [[1, 7, 7, 6, 6]]  shape (1, 5)
loop iterations: 4 = max_len - 1 = 5 - 1; encoder calls: 1; decoder calls: 4
the last causal mask, make_tgt_mask(ys going into iteration 4)[0, 0], as 0/1:
    [1, 0, 0, 0]
    [1, 1, 0, 0]
    [1, 1, 1, 0]
    [1, 1, 1, 1]
```

Read the table row by row. `ys` grows by one column per iteration. The target mask grows from 1×1 to 4×4. `out` grows from one vector to four, but only the last one is used. The untrained model writes `7, 7, 6, 6` and never `<eos>` (id 2 has one of the smallest logits in every row), so `done` stays `[False]` and the loop ends by the second exit after `max_len - 1 = 4` iterations. The returned tensor has shape `(1, 5)`: `<bos>` and four tokens. The encoder ran once; the decoder ran four times.

**Why lines 371–372 are there.** T7.21's ablation transcript: source `1 2 3` needs 4 decoder calls; without the `break` the loop would run all 11 iterations that `max_len = 12` allows. The output would be the same up to padding; the extra 7 calls would be pure waste.

**A common mistake: forgetting `.unsqueeze(1)`.** T7.22 produces the real message: `RuntimeError: Tensors must have same number of dimensions: got 2 and 1`.

**A second mistake: reading `max_len` as "number of new tokens".** `max_len` counts `<bos>`. T7.22 shows `max_len=3` on a three-digit source: the output is `<bos> 4 1`, two tokens, cut before the third digit and before `<eos>`. The reverse-task script passes `MAX_LEN + 2`: ten digits, plus `<bos>`, plus `<eos>`.

**Check yourself.** A batch has `done = [True, False]` and the model predicts `next_tok = [9, 2]`, with `eos_idx = 2` and `pad = 0`. Give `next_tok` after line 368, `done` after line 370, and say whether the loop stops. *(After 368: `[0, 2]`: row 0 was already finished, so its 9 is replaced by pad. After 370: `[True, True]`. `done.all()` is `True`, so the loop stops.)*

### The function, whole

You have now read every line. Here it is again in one piece.

<!-- lbl:code/transformer.py:355-373 -->
```python
@torch.no_grad()
def greedy_decode(model, src, max_len, bos_idx, eos_idx):
    """Greedily generate tokens; max_len must be an integer >= 1.
    src: (B, S). Returns (B, <=max_len), counting the leading BOS."""
    model.eval()
    pad = model.cfg.pad_idx
    src_mask = make_pad_mask(src, pad)
    memory = model.encode(src, src_mask)
    ys = torch.full((src.size(0), 1), bos_idx, dtype=torch.long, device=src.device)
    done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
    for _ in range(max_len - 1):
        out = model.decode(ys, memory, src_mask, make_tgt_mask(ys, pad))
        next_tok = model.generator(out[:, -1]).argmax(-1)
        next_tok = next_tok.masked_fill(done, pad)
        ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
        done |= next_tok == eos_idx
        if done.all():
            break
    return ys
```

Your first run, in your own file or an interactive Python session started in the repository folder:

```python
import sys
sys.path.insert(0, "code")
from transformer_lbl import common
from transformer import greedy_decode

model = common.tiny_model()
src, tgt_in, tgt_out = common.tiny_batch()
ys = greedy_decode(model, src, max_len=5, bos_idx=1, eos_idx=2)
print(ys.tolist(), tuple(ys.shape))
```

<!-- p7:pyout -->
```text
[[1, 7, 7, 6, 6]] (1, 5)
```

---

## T7.9 How the code handles a batch

`greedy_decode` accepts `B` sentences at once. They share every decoder call. Sentences finish at different times, and lines 368 and 370–372 manage that. Here are two sources of different lengths on the toy model:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py batch
```

**[run here]**

<!-- p7:batch -->
```text
src = [[10, 5, 0, 0, 0], [4, 5, 6, 7, 8]]  (row 0: digits 7 2 then 3 pads; row 1: digits 1 2 3 4 5)
it  raw argmax (line 367)   after masked_fill (line 368)   done after line 370   done.all()
1   ['2', '5']              ['2', '5']                     [False, False]        False
2   ['7', '4']              ['7', '4']                     [False, False]        False
3   ['<eos>', '3']          ['<eos>', '3']                 [True, False]         False
4   ['<eos>', '2']          ['<pad>', '2']                 [True, False]         False
5   ['<eos>', '1']          ['<pad>', '1']                 [True, False]         False
6   ['<eos>', '<eos>']      ['<pad>', '<eos>']             [True, True]          True
returned ys (shape (2, 7)):
    [1, 5, 10, 2, 0, 0, 0] = <bos> 2 7 <eos> <pad> <pad> <pad>
    [1, 8, 7, 6, 5, 4, 2] = <bos> 5 4 3 2 1 <eos>
decoder calls: 6 (both rows are decoded in every call until BOTH are done)
```

Row 0 is the two-digit source `7 2`; row 1 is the five-digit source `1 2 3 4 5`. Follow the columns.

- Iterations 1–2: both rows write digits.
- Iteration 3: row 0 writes `<eos>`. Line 370 sets its flag: `done = [True, False]`. `done.all()` is `False`, so the loop goes on for row 1.
- Iterations 4–6: the decoder still computes row 0. Its raw argmax is `<eos>` again each time (second column), and line 368 replaces it with `<pad>` (third column). Without line 368, row 0 would read `2 7 <eos> <eos> <eos> <eos>`: whatever the model predicts after its own end, which is undefined behaviour as far as training is concerned. Here it happens to be `<eos>`; nothing guarantees that.
- Iteration 6: row 1 writes `<eos>`; both flags are `True`; the loop stops.

The returned tensor is rectangular, shape `(2, 7)`. Row 0 is padded on the right. A caller must cut each row at its first `<eos>` (the reverse-task script's `show` function does that).

**What the batch costs.** Six decoder calls, each on both rows. Row 0 needed only three. A finished row is still computed until the slowest row finishes. Batching trades that waste for parallel speed.

**Do the padded tokens inside `ys` confuse row 0's later predictions?** `make_tgt_mask(ys, pad)` marks pad positions as not attendable, so the padding does not leak into other positions. And row 0's later predictions are discarded by line 368 anyway.

**Check yourself.** A batch of three sources needs 4, 9 and 6 output tokens (including `<eos>`). How many decoder calls are made, and how many (row, position) results belong to rows that were already finished? *(9 calls: the slowest row decides. The first row finished after call 4, so calls 5–9 compute it uselessly; the third row finished after call 6, so calls 7–9 compute it uselessly. That is 5 + 3 = 8 useless row-calls.)*

---

## T7.10 A full hand trace of greedy decoding on the trained toy model

The tiny model showed the mechanics. The toy model shows a decoder that knows its task. The symbol $\ln$, read “natural log”, is the inverse of the exponential: $\ln p$ is the power to which $e$ must be raised to get $p$. Here `log` and $\ln$ mean the same thing. Logs turn products into sums, so the trace can accumulate a whole-sequence score by adding step log-probabilities (T7.11). The source is the digit string `3 1 4 1 5`; the correct output is `5 1 4 1 3 <eos>`. For every step the transcript prints the three most probable next tokens with their probabilities (the softmax of the last position's logits, T7.7), the token greedy chose, its log-probability, and the running sum.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py greedy_trace
```

**[run here]**

<!-- p7:greedy_trace -->
```text
source digits: 3 1 4 1 5   -> src ids [6, 4, 7, 4, 8, 0, 0, 0, 0, 0]
target (the reversal): 5 1 4 1 3 <eos>

step  decoder input (ys)        top-3 next tokens: token (probability)          chosen  log p     running sum
1     <bos>                         5 (0.9153)      1 (0.0104)      0 (0.0098)  5        -0.0885   -0.0885
2     <bos> 5                       1 (0.9234)      5 (0.0139)      4 (0.0096)  1        -0.0796   -0.1681
3     <bos> 5 1                     4 (0.9196)      0 (0.0103)      2 (0.0087)  4        -0.0838   -0.2520
4     <bos> 5 1 4                   1 (0.9198)      2 (0.0132)      4 (0.0109)  1        -0.0836   -0.3355
5     <bos> 5 1 4 1                 3 (0.9088)      4 (0.0140)      1 (0.0106)  3        -0.0956   -0.4311
6     <bos> 5 1 4 1 3           <eos> (0.9219)      3 (0.0174)      9 (0.0084)  <eos>    -0.0813   -0.5125

returned ys: [1, 8, 4, 7, 4, 6, 2] = <bos> 5 1 4 1 3 <eos>
decoder calls: 6; encoder calls: 1
log P(sequence | source) ≈ -0.5125;  P = exp(unrounded log P) ≈ 0.5990
the same number from ONE teacher-forced call on the finished sequence: -0.5125
```

Trace it with a pencil.

- **Step 1.** The decoder input is `<bos>` alone. The model gives the digit 5 a probability of 0.9153; the runners-up, 1 and 0, get about 0.01 each. Greedy takes 5. $\ln 0.9153 \approx -0.0885$ (four decimal places).
- **Step 2.** The input is now `<bos> 5`: the 5 that the model just wrote has become input. That is "autoregressive" happening. The model gives 1 a probability of 0.9234. Running sum: $-0.0885 + (-0.0796) = -0.1681$.
- **Steps 3–5.** `4`, `1`, `3`, each near 0.92.
- **Step 6.** The input holds all five digits. The most probable next token is `<eos>` (0.9219). Greedy takes it, `done` becomes `[True]`, and the loop stops by the first exit.

Six tokens, six decoder calls, one encoder call. Why is every winning probability near 0.92 and never near 1? The model was trained with label smoothing 0.1 (part 6): the training target gives the correct token 0.9 and spreads 0.1 over the others, so a well-trained model's confidence settles near 0.9.

The last two lines prepare T7.11. The running sum, $-0.5125$, is the log-probability of the whole sequence. One teacher-forced call on the finished sequence gives the same number. That is the bridge between training and inference: teacher forcing scores a *given* sequence in one call; this greedy loop must *find* the sequence, one call per generated token.

**Check yourself.** At step 6 the runner-up is the digit 3, with probability 0.0174. If a decoder took it in place of `<eos>`, would the loop stop? *(No. Line 370 sets the flag only for `<eos>`, so `done` stays `[False]` and the loop goes on, until the model writes `<eos>` or `ys` reaches `max_len = 12` tokens.)*

---

## T7.11 The probability of a sequence: a product; its logarithm: a sum

**The rule.** The probability of a whole output sequence $Y = (y_1, \ldots, y_n)$ given the source $x$ is the product of the step probabilities:

$$P(Y \mid x) = \prod_{t=1}^{n} P(y_t \mid y_{<t}, x).$$

Say it: "the probability of Y given x is the product, for t from 1 to n, of the probability of token t given the earlier tokens and x." The symbol $\prod$ is a capital pi and means "multiply all of these". This is the **chain rule of probability**: the chance of "5, then 1, then 4" is the chance of 5, times the chance of 1 *given* 5, times the chance of 4 *given* 5 and 1. (Chapter 5 §5.4 and Chapter 16 derive it.)

**Take the logarithm.** The natural logarithm $\ln$ turns a product into a sum, because $\ln(ab) = \ln a + \ln b$:

$$\log P(Y \mid x) = \sum_{t=1}^{n} \log P(y_t \mid y_{<t}, x).$$

Each term is the logarithm of a number between 0 and 1, so each term is zero or negative. A **log-probability** nearer to zero means a more probable sequence: $-0.5$ beats $-3$.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py logsum
```

**[run here]**

<!-- p7:logsum -->
```text
per-step probabilities: [0.9153, 0.9234, 0.9196, 0.9198, 0.9088, 0.9219]
product of the probabilities        = 0.599020
per-step log-probabilities: [-0.0885, -0.0796, -0.0838, -0.0836, -0.0956, -0.0813]
sum of the log-probabilities        = -0.512461
exp(sum)                            = 0.599020   (the product again)
why sums: multiply 400 probabilities of 0.1
   product as a Python float          = 0.0
   sum of 400 copies of log(0.1)      = -921.0340
   0.9 ** 400 (the same length)        = 4.977414122938541e-19
   smallest positive normal float     = 2.2250738585072014e-308
   smallest positive subnormal float  = 5e-324
```

By hand, for the trace above: $0.9153 \times 0.9234 \times 0.9196 \times 0.9198 \times 0.9088 \times 0.9219 \approx 0.5990$ (four decimal places). And $-0.0885 - 0.0796 - 0.0838 - 0.0836 - 0.0956 - 0.0813 = -0.5124$ (the transcript's $-0.512461$ uses unrounded terms), with $e^{-0.512461} \approx 0.5990$ (four decimal places). Using unrounded inputs, the product and the exponential of the log-sum agree to numerical precision.

**Why code uses sums.** Three reasons.

1. **Underflow.** A computer's floating-point number cannot be arbitrarily close to zero. The transcript multiplies 400 probabilities of 0.1; the true answer is $10^{-400}$, but the stored result is exactly `0.0`. Other sufficiently small products also round to zero and become indistinguishable. Length alone does not cause this: the same transcript shows that `0.9 ** 400` stays positive. The sum of logs, $-921.034$, is an ordinary number. (The last two lines distinguish normal and subnormal floats. `sys.float_info.min` is the smallest positive normal float. Smaller subnormal values have less relative precision; `math.ulp(0.0)` gives the smallest positive one. A positive exact result below that can round either to this smallest value or to zero, depending on how close it is.)
2. **Order is preserved.** $\ln$ is increasing, so the sequence with the largest probability is the sequence with the largest log-probability. Ranking by one is ranking by the other.
3. **Adding is what the loop needs.** Extending a sequence by one token adds one term. Line 395 of beam search does exactly that.

Run it yourself:

```python
import math

probs = [0.9153, 0.9234, 0.9196, 0.9198, 0.9088, 0.9219]
product = 1.0
for p in probs:
    product = product * p
log_sum = sum(math.log(p) for p in probs)
print(round(product, 4), round(log_sum, 4), round(math.exp(log_sum), 4))
print(0.1 ** 400, 400 * math.log(0.1))
```

<!-- p7:pyout -->
```text
0.599 -0.5126 0.599
0.0 -921.0340371976182
```

(This block starts from probabilities rounded to four places, so its sum, $-0.5126$, differs from the transcript's $-0.512461$ in the fourth place. Rounded inputs give rounded outputs; the tests compare unrounded values.)

**Check yourself.** Two sequences have step probabilities (0.5, 0.9, 0.9) and (0.6, 0.6, 0.9). Which is more probable? *(First: 0.5 × 0.9 × 0.9 = 0.405. Second: 0.6 × 0.6 × 0.9 = 0.324. The first wins although its first step is the less likely one. Keep this in mind for the next section.)*

---

## T7.12 Why greedy can be wrong

Greedy decoding maximises each **step**. The goal is to maximise the **product**. Those are different problems. A slightly less likely token now can lead to much more likely tokens later, and greedy never looks ahead and never goes back.

`part7.py` searches fresh inputs for a case on the toy model: an input where another finished sequence *of the same length* has a higher total log-probability than the greedy sequence.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py greedy_wrong
```

**[run here]**

<!-- p7:greedy_wrong -->
```text
searched 300 fresh inputs (seed 7) with beam_search(beam_size=4, alpha=0.0) as the challenger
inputs where the challenger's finished sequence has a HIGHER total log-probability than greedy's: 4
of those, challenger and greedy have the same length: 1

first such input: source digits 8 7 2 7 3 8 1 1 8 4   target 4 8 1 1 8 3 7 2 7 8 <eos>
greedy: 4 8 1 8 1 3 7 2 7 8 <eos>
        per-step probability: 0.9242  0.9036  0.9185  0.4625  0.4808  0.4390  0.8993  0.9387  0.8673  0.8600  0.9248
        per-step log-prob   : -0.0788 -0.1013 -0.0850 -0.7712 -0.7324 -0.8232 -0.1062 -0.0633 -0.1424 -0.1508 -0.0782   sum = -3.1328   P = 0.0436
other : 4 8 1 1 8 3 7 2 7 8 <eos>
        per-step probability: 0.9242  0.9036  0.9185  0.4201  0.8619  0.9078  0.9005  0.9377  0.8644  0.8600  0.9248
        per-step log-prob   : -0.0788 -0.1013 -0.0850 -0.8674 -0.1487 -0.0967 -0.1048 -0.0643 -0.1457 -0.1509 -0.0782   sum = -1.9218   P = 0.1463
they first differ at step 4: greedy took 8 (p = 0.4625) over 1 (p = 0.4201),
but the whole sequence that starts with the smaller step wins: -1.9218 > -3.1328
greedy is the correct reversal: False ; the other sequence is the correct reversal: True
```

Read the example. The source is `8 7 2 7 3 8 1 1 8 4`; the correct reversal starts `4 8 1 1 8 …`. Both sequences agree for three steps. At step 4 the model is unsure whether the next digit is 8 (probability 0.4625) or 1 (0.4201). The source holds `… 8 1 1 8 …`, and an under-trained model loses its place among the repeated digits.

- Greedy takes 8, the larger number. That was the wrong digit. The model then stays unsure for two more steps (0.4808, 0.4390). Sum of logs: $-3.1328$; probability 0.0436.
- The other sequence takes 1, the *smaller* number, at step 4. That was right, and the following steps are confident again (0.8619, 0.9078). Sum of logs: $-1.9218$; probability 0.1463.

The sequence that starts with the less likely step is more than three times as probable as greedy's sequence ($0.1463 / 0.0436 \approx 3.4$), and it is the correct answer. Greedy committed at step 4 and could not undo it.

**How rare is it?** On this model, in 300 inputs the challenger had a higher-probability finished sequence 4 times. Greedy is usually fine on a task where each step is nearly certain. The risk grows when steps are uncertain.

**A caution about the word "wrong".** Greedy is *wrong as a search*: it failed to find the most probable sequence. Whether the most probable sequence is the *correct output* is a separate question about the model. Here the two happen to coincide. T7.13 and T7.19 show cases where they do not.

**Check yourself.** In the transcript, compute the log-probability gap opened by steps 4–6 alone. *(Greedy: $-0.7712 - 0.7324 - 0.8232 = -2.3268$. Other: $-0.8674 - 0.1487 - 0.0967 = -1.1128$. Gap: 1.2140 in favour of the other sequence, which is almost the whole final gap of $-1.9218 - (-3.1328) = 1.2110$.)*

---

## T7.13 The true best sequence, and why short sequences win

On the tiny model the vocabulary has 8 tokens and `max_len = 5` allows 4 tokens after `<bos>`. That is small enough to score **every** possible output. A sequence is *complete* when it ends in `<eos>` or has 4 tokens.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py exhaustive
```

**[run here]**

<!-- p7:exhaustive -->
```text
tiny model, src = [[3, 5, 4, 0]], max_len = 5: at most 4 tokens after <bos>
complete sequences (end in <eos>, or are 4 tokens long): 2801
their probabilities sum to 1.000000
greedy returns          [7, 7, 6, 6]  log P = -6.4313  P = 0.0016
most probable sequence  [2]  log P = -2.9149  P = 0.0542
most probable sequence of greedy's own length (4 tokens): [5, 6, 6, 6]  log P = -6.3265
greedy's sequence ranks 20 of 2801 by probability

best complete sequence of each length (n = tokens after <bos>, <eos> counted):
n   best sequence      log P     lp(n) a=0.6  log P / lp   lp(n) a=1.0  log P / lp
1   [2]                 -2.9149  1.0000         -2.9149    1.0000         -2.9149
2   [7, 2]              -4.4163  1.0969         -4.0262    1.1667         -3.7854
3   [7, 7, 2]           -6.0518  1.1884         -5.0924    1.3333         -4.5388
4   [5, 6, 6, 6]        -6.3265  1.2754         -4.9603    1.5000         -4.2176
```

Count first: 1 complete sequence of one token (`<eos>`), 7 of two (a non-`<eos>` token, then `<eos>`), 49 of three, and $7^3 \times 8 = 2744$ of four. Total $1 + 7 + 49 + 2744 = 2801$. Their probabilities sum to 1.000000, as the probabilities of all outcomes must.

Three facts follow.

1. **Greedy is not optimal even among sequences of its own length.** Greedy returns `[7, 7, 6, 6]` with $\log P = -6.4313$. The best 4-token sequence is `[5, 6, 6, 6]` with $-6.3265$. Greedy's sequence ranks 20th of 2801.
2. **The most probable sequence of all is `[2]`: `<eos>` immediately, the empty output**, with probability 0.0542. No 4-token sequence comes close (greedy's has 0.0016).
3. **The best score falls as the length grows**: $-2.9149$, $-4.4163$, $-6.0518$, $-6.3265$ for lengths 1 to 4.

Fact 3 has a general part and a part that belongs to this untrained model. Keep them apart.

*The general part.* Each extra token multiplies the probability by a number at most 1, that is, adds a term at most 0 to the log-probability. So a sequence can never be more probable than its own beginning: $\log P(y_1, \ldots, y_{n+1}) \le \log P(y_1, \ldots, y_n)$. A longer sequence starts with a handicap of one more negative term. This holds for every model.

*The part that depends on the model.* The table compares the best *complete* sequence of each length, and those are different sequences, not one sequence growing. Whether the shortest of them wins depends on how large the terms are. In an untrained model every term is near $\ln(1/8) \approx -2.08$ (two decimal places), so every extra token costs about 2 and the empty output wins. A trained model can reverse the order, because its `<eos>` is very unlikely in the wrong place: on the toy model with source `3 1 4 1 5`, stopping at once (`<eos>` as the first token) has log-probability $-4.76$, and the correct six-token output has $-0.5125$ (T7.10). There the long output wins by a wide margin. (The $-4.76$ is in `runs/review_20261208/review-tlbl-b/part7/check_part7_out.txt`.)

**How to think.** Do not say "longer sequences always score lower". Say: "every extra token adds a negative term, so when two finished outputs are about equally good per token, the shorter one has the higher raw score." That is a bias toward short outputs, and its size depends on the model.

In real translation models the bias is strong enough to matter: Stahlberg and Byrne (2019) searched exactly and found that "for more than 50% of the sentences, the model in fact assigns its global best score to the empty translation".

So a decoder that compares finished sequences of **different lengths** by raw log-probability prefers short ones. Beam search does compare different lengths. That is why it needs a length penalty (T7.17). The last columns of the table preview it: dividing by `lp(n)` with α = 0.6 lifts the 4-token sequence ($-4.9603$) above the 3-token one ($-5.0924$), reversing their raw order.

**Check yourself.** Why does greedy decoding not need a length penalty? *(It never compares two sequences. It builds one, and the model itself decides when to stop by making `<eos>` the most likely token.)*

---

## T7.14 Beam search: the idea, then lines 374–388

**The idea in plain words.** Greedy keeps one unfinished output and extends it by its best token. **Beam search** keeps the `k` best unfinished outputs. At each step it extends every one of them by every possible token, scores all the results, and keeps only the best `k`. The number `k` is the **beam size** (also called beam width). An unfinished output is called a **hypothesis**: a guess that may or may not turn into the final answer. The set of hypotheses kept is the **beam**. Throwing the rest away is **pruning**.

Beam search sits between two extremes. `k = 1` is greedy (T7.18). `k` so large that nothing is ever thrown away is the exhaustive search of T7.13, which is impossible for a real vocabulary: with $V = 37{,}000$ and 20 tokens there are $37{,}000^{20}$ sequences.

<!-- lbl:code/transformer.py:374-381 -->
```python


@torch.no_grad()
def beam_search(model, src, max_len, bos_idx, eos_idx, beam_size=4, alpha=0.6):
    """Beam search for src: (1, S); integer max_len >= 1 counts the BOS.
    Keeps `beam_size` best partial translations; ranks finished ones with
    GNMT penalty lp(Y) = ((5+|Y|)/6)^alpha (paper: beam 4, alpha 0.6).
    Returns the best token sequence (1-D tensor)."""
```

**Say it aloud.** "Two blank lines. At torch dot no-grad, called. Define beam search, taking model, source, max len, B-O-S index, E-O-S index, beam size defaulting to four, and alpha defaulting to zero point six. Docstring: beam search for a single source sentence; source is one by S. Keeps the beam-size best partial translations; ranks finished ones with the G-N-M-T length penalty, l-p of Y equals five plus the length of Y, over six, to the power alpha, used by the paper, beam four, alpha zero point six. Returns the best token sequence, a one-dimensional tensor."

**Lines 374–375** are blank. Python's style guide puts two blank lines between top-level functions. They do nothing.

**Line 376** is the decorator from T7.3: no gradient recording inside.

**Line 377.** The first five parameters are those of `greedy_decode`, including its requirement that `max_len` be an integer at least 1. Two more have **default values**, used when the caller omits them: `beam_size=4` and `alpha=0.6`, the paper's §6.1 settings ("a beam size of 4 and length penalty α = 0.6").

**Lines 378–381, the docstring, repeat the integer `max_len >= 1` requirement, counting BOS, and state three differences from `greedy_decode`.**

| | `greedy_decode` | `beam_search` |
|---|---|---|
| input | `(B, S)`: any number of sentences | `(1, S)`: exactly one sentence |
| output | 2-D tensor `(B, <=max_len)` | 1-D tensor of token ids |
| batch axis used for | sentences | hypotheses of the one sentence |

The third row is the key to reading the function: beam search reuses the model's batch axis. The `k` hypotheses are decoded together as if they were `k` sentences.

<!-- lbl:code/transformer.py:382-385 -->
```python
    model.eval()
    pad = model.cfg.pad_idx
    src_mask = make_pad_mask(src, pad)
    memory = model.encode(src, src_mask)
```

**Say it aloud.** As in T7.4 and T7.5: "Model dot eval. Pad equals model dot config dot pad index. Source mask equals make pad mask of source and pad. Memory equals model dot encode of source and source mask."

These four lines are lines 359–362 again, character for character. Evaluation mode; the padding id; the source mask, shape `(1, 1, 1, S)`; the memory, shape `(1, S, D)`, computed once.

<!-- lbl:code/transformer.py:386-388 -->
```python
    beams = [(torch.tensor([bos_idx], device=src.device), 0.0)]  # (tokens, logp)
    finished = []
    lp = lambda n: ((5 + n) / 6) ** alpha
```

**Say it aloud.** "Beams equals a list holding one tuple: a tensor holding B-O-S index, and zero point zero. Comment: tokens, log p. Finished equals an empty list. L-p equals lambda n: five plus n, over six, to the power alpha."

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py b_setup
```

**[run here]**

<!-- p7:b_setup -->
```text
call: beam_search(model, src, max_len=5, bos_idx=1, eos_idx=2, beam_size=2, alpha=0.6)   on the tiny model
after line 386: beams = [([1], 0.0)]  (a list holding one (tokens, logp) tuple)
after line 387: finished = []
after line 388: lp is a function; lp(1) = 1.0  lp(2) = 1.0969  lp(4) = 1.2754
memory shape (1, 4, 4)  src_mask shape (1, 1, 1, 4)  (lines 382-385 are lines 359-362 again)
```

### Line 386: the beam is a list of (sequence, score) pairs

`beams` is a Python **list**. Each element is a **tuple** of two things: a 1-D tensor of token ids (the hypothesis) and a Python float (its score). The comment names them: `(tokens, logp)`. At the start there is one hypothesis: the sequence `[1]` (just `<bos>`), with score `0.0`.

Why 0.0? The score is the log-probability of the tokens written so far. Nothing has been written. An empty sum is 0, and $\ln 1 = 0$: the empty prefix has probability 1.

### Line 387: finished hypotheses live in a second list

`finished` collects hypotheses that have produced `<eos>`. They leave the beam: they are never extended again. Their scores are stored already divided by the length penalty.

### Line 388: the length penalty as a one-line function

`lambda n: expr` creates a small unnamed function of `n` that returns `expr`. Assigning it to `lp` gives it a name; `lp(4)` then computes `((5 + 4) / 6) ** alpha`. `**` is Python's power operator. The function reads `alpha` from the enclosing function's arguments at the moment it is called. **[from docs]** [lambda expressions](https://docs.python.org/3/reference/expressions.html#lambda).

The transcript: `lp(1) = 1.0`, `lp(2) = 1.0969`, `lp(4) = 1.2754`. T7.17 derives the formula. For now: it is a number that is 1 for a one-token output and grows slowly with length.

**How to think.** Before reading a loop, name its **state**: the variables that survive from one iteration to the next. Here the state is two lists, `beams` (open hypotheses with raw scores) and `finished` (closed hypotheses with normalised scores). Everything else in the loop is recomputed from them.

**The mechanics on small examples** (this transcript serves lines 389–409):

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py mechanics_beam
```

**[run here]**

<!-- p7:mechanics_beam -->
```text
torch.stack([tensor([1, 5]), tensor([1, 7])])   -> [[1, 5], [1, 7]]  shape (2, 2)
m = [[[1.0, 2.0], [3.0, 4.0]]] ; m.expand(3, -1, -1) = [[[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0], [3.0, 4.0]]]
m shape (1, 2, 2); m.expand(3, -1, -1) shape     -> (3, 2, 2) ; shares memory with m: True
scores = [-1.0, -3.0] ; logp = [[-0.5, -2.0, -4.0], [-0.1, -3.0, -5.0]]
scores[:, None] shape                             -> (2, 1)
scores[:, None] + logp  (broadcast (2,1)+(2,3))   -> [[-1.5, -3.0, -5.0], [-3.1, -6.0, -8.0]]
total.view(-1)                                    -> [-1.5, -3.0, -5.0, -3.1, -6.0, -8.0]
total.view(-1).topk(2)                            -> values [-1.5, -3.0]  indices [0, 1]
   flat index 0: row = 0 // 3 = 0,  column = 0 % 3 = 0
   flat index 1: row = 1 // 3 = 0,  column = 1 % 3 = 1
tensor([2., 1., 0.]).log_softmax(-1)              -> [-0.4076, -1.4076, -2.4076]  exp of it sums to 1.0
lp = lambda n: ((5 + n) / 6) ** 0.6; lp(1), lp(7)  -> 1.0 1.5157
max(pairs, key=lambda x: x[1])[0]                 -> b
list(zip([0.5, 0.25], [3, 4]))                    -> [(0.5, 3), (0.25, 4)]
not [] -> True    not [1] -> False
```

The expansion example prints `m` before and after expansion: the same matrix appears in each row of the new batch axis. For broadcasting, the first row adds its parent score `-1.0` to each entry of `[-0.5, -2.0, -4.0]`; the second adds `-3.0` to each entry of `[-0.1, -3.0, -5.0]`. These are arbitrary arithmetic inputs, not a normalised model distribution.

**Check yourself.** What is `lp(1)` for any `alpha`, and why? *($((5 + 1)/6)^\alpha = 1^\alpha = 1$. The constants 5 and 6 are chosen so that a one-token output is not penalised or rewarded.)*

---

## T7.15 Lines 389–397: expand every hypothesis, then take the top k

<!-- lbl:code/transformer.py:389-391 -->
```python
    for _ in range(max_len - 1):
        seqs = torch.stack([b[0] for b in beams])                         # (k, t)
        k = seqs.size(0)
```

**Say it aloud.** "For underscore in range of max len minus one. Seqs equals torch dot stack of the list: b-zero for b in beams. Comment: k by t. K equals seqs dot size of zero."

**Line 389** is line 365: at most `max_len - 1` steps, under the same `max_len >= 1` requirement.

**Line 390.** `[b[0] for b in beams]` is a **list comprehension**: it walks through `beams` and collects element 0 (the token tensor) of every tuple. `torch.stack` then piles those 1-D tensors on top of each other along a **new** first axis. `k` tensors of length `t` become one tensor of shape `(k, t)`. This works because all open hypotheses have the same length: each has been extended exactly once per step. **[from docs]** [torch.stack](https://docs.pytorch.org/docs/2.15/generated/torch.stack.html): "Concatenates a sequence of tensors along a new dimension." The mechanics transcript: stacking `[1, 5]` and `[1, 7]` gives `[[1, 5], [1, 7]]`, shape `(2, 2)`. (`torch.cat` joins along an existing axis; `torch.stack` makes a new one.)

**Line 391.** `k` is the number of open hypotheses **right now**. It is not always `beam_size`: it is 1 in the first step, and it shrinks when hypotheses finish.

<!-- lbl:code/transformer.py:392-394 -->
```python
        out = model.decode(seqs, memory.expand(k, -1, -1),
                           src_mask.expand(k, -1, -1, -1), make_tgt_mask(seqs, pad))
        logp = model.generator(out[:, -1]).log_softmax(-1)                # (k, V)
```

**Say it aloud.** "Out equals model dot decode of seqs, memory expanded to k, minus one, minus one, source mask expanded to k, minus one, minus one, minus one, and make target mask of seqs and pad. Log p equals model dot generator of out, all rows, last position; log softmax over the last axis. Comment: k by V."

**Lines 392–393** are one statement on two lines (the open parenthesis lets it continue). It is line 366 with `seqs` in place of `ys`, and with one new problem: the decoder needs the memory once per row, but there is only one memory, shape `(1, S, D)`, and `k` rows.

`memory.expand(k, -1, -1)` solves it. `expand` makes an axis of length 1 *behave* as if it had length `k`, without copying any data. `-1` means "leave this axis as it is". So `(1, S, D)` becomes `(k, S, D)`: the same memory, seen `k` times. The source mask goes from `(1, 1, 1, S)` to `(k, 1, 1, S)` the same way. **[from docs]** [torch.Tensor.expand](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.expand.html): "Passing -1 as the size for a dimension means not changing the size of that dimension." The mechanics transcript confirms that the expanded tensor shares memory with the original.

**Line 394** is line 367 with `log_softmax` in place of `argmax`. Greedy needed only the *position* of the best token. Beam search needs the *score* of every token, on a scale that can be added across steps. That scale is the log-probability:

$$\text{logp}_{i,v} = \log P(y_t = v \mid \text{hypothesis } i, x) = \text{logit}_{i,v} - \ln \sum_{u=0}^{V-1} e^{\text{logit}_{i,u}}.$$

Say it: "log p for hypothesis i and token v is the logit, minus the log of the sum of e to every logit of that row." The formula follows from the softmax in T7.7 by taking the logarithm: $\ln(e^{a} / s) = a - \ln s$. `log_softmax` computes it in one stable operation. **[from docs]** [log_softmax](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.log_softmax.html): "While mathematically equivalent to log(softmax(x)), doing these two operations separately is slower and numerically unstable." The result has shape `(k, V)`: for each hypothesis, a log-probability for each possible next token.

<!-- lbl:code/transformer.py:395-397 -->
```python
        total = torch.tensor([b[1] for b in beams], device=src.device)[:, None] + logp
        top_v, top_i = total.view(-1).topk(beam_size)
        V = logp.size(-1)
```

**Say it aloud.** "Total equals torch dot tensor of the list b-one for b in beams, on the source's device, indexed all, None; plus log p. Top v, top i equals total, viewed as minus one, top k of beam size. V equals log p dot size of minus one."

### Line 395: expansion

`[b[1] for b in beams]` collects the `k` scores. `torch.tensor(...)` makes them a tensor of shape `(k,)`. `[:, None]` inserts an axis of length 1: shape `(k, 1)`, a column. Adding the column to `logp`, shape `(k, V)`, **broadcasts**: the single number in row `i` of the column is added to every entry of row `i` of `logp`. **[from docs]** [broadcasting semantics](https://docs.pytorch.org/docs/2.15/notes/broadcasting.html).

The mathematics is T7.11's sum, one step further:

$$\text{total}_{i,v} = \underbrace{\text{score}_i}_{\log P(\text{hypothesis } i)} + \underbrace{\text{logp}_{i,v}}_{\log P(v \mid \text{hypothesis } i)} = \log P(\text{hypothesis } i \text{ followed by } v).$$

`total` holds the log-probability of **every** one-token extension of **every** hypothesis: `k × V` candidates. This is the **expansion**.

### Line 396: `topk` over the flattened table

`total.view(-1)` flattens the `(k, V)` table into one long row of `k·V` numbers, row after row (`-1` means "work out this length for me"). `.topk(beam_size)` returns the `beam_size` largest values and their positions in the flat row, largest first. **[from docs]** [torch.topk](https://docs.pytorch.org/docs/2.15/generated/torch.topk.html): "Returns the k largest elements of the given input tensor along a given dimension."; [torch.Tensor.view](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.view.html). Two results come back and are unpacked into two names: `top_v` (the values) and `top_i` (the flat positions).

This single line is the **pruning**. Of `k·V` candidates, `beam_size` survive. Candidates from different parents compete in one ranking, so a strong hypothesis may contribute several survivors and a weak one none.

### Line 397

`V` is the vocabulary size, read from the last axis of `logp`. It is needed to translate a flat position back into (row, column).

### The first two iterations on the tiny model

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py b_step1
```

**[run here]**

<!-- p7:b_step1 -->
```text
iteration 1
beams going in: [([1], 0.0)]
after line 390: seqs = [[1]]  shape (1, 1) = (k, t)
after line 391: k = 1
after lines 392-393: out shape (1, 1, 4) = (k, t, D)
after line 394: logp shape (1, 8) = (k, V)
     [-2.0748, -1.7839, -2.9149, -1.8785, -3.4855, -2.1576, -1.9717, -1.542]
after line 395: total shape (1, 8)
     [-2.0748, -1.7839, -2.9149, -1.8785, -3.4855, -2.1576, -1.9717, -1.542]
after line 396: top_v = [-1.542, -1.7839]  top_i = [7, 1]
after line 397: V = 8
   idx 7: row 7 // 8 = 0 (parent [1]), token 7 % 8 = 7; score -1.5420; open -> beams
   idx 1: row 1 // 8 = 0 (parent [1]), token 1 % 8 = 1; score -1.7839; open -> beams
at line 405: beams = [([1, 7], -1.542), ([1, 1], -1.7839)]
             finished = []
```

Iteration 1. One hypothesis, `[1]`. `logp` has shape `(1, 8)`. Its score is 0.0, so `total` equals `logp`. The two largest entries are $-1.5420$ at flat position 7 and $-1.7839$ at flat position 1. Both come from row 0 (there is only one row). The beam is now `[1, 7]` with score $-1.5420$ and `[1, 1]` with score $-1.7839$. (Token 1 is `<bos>`; an untrained model sees nothing odd in writing it.)

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py b_step2
```

**[run here]**

<!-- p7:b_step2 -->
```text
iteration 2
beams going in: [([1, 7], -1.542), ([1, 1], -1.7839)]
after line 390: seqs = [[1, 7], [1, 1]]  shape (2, 2) = (k, t)
after line 391: k = 2
after lines 392-393: out shape (2, 2, 4) = (k, t, D)
after line 394: logp shape (2, 8) = (k, V)
     [-2.2419, -1.7885, -2.8743, -1.8306, -3.597, -2.1526, -1.75, -1.6483]
     [-2.2349, -1.789, -2.8757, -1.8132, -3.5828, -2.199, -1.771, -1.6221]
after line 395: total shape (2, 8)
     [-3.7839, -3.3305, -4.4163, -3.3726, -5.139, -3.6946, -3.292, -3.1903]
     [-4.0188, -3.5729, -4.6596, -3.5971, -5.3667, -3.983, -3.5549, -3.4061]
after line 396: top_v = [-3.1903, -3.292]  top_i = [7, 6]
after line 397: V = 8
   idx 7: row 7 // 8 = 0 (parent [1, 7]), token 7 % 8 = 7; score -3.1903; open -> beams
   idx 6: row 6 // 8 = 0 (parent [1, 7]), token 6 % 8 = 6; score -3.2920; open -> beams
at line 405: beams = [([1, 7, 7], -3.1903), ([1, 7, 6], -3.292)]
             finished = []
```

Iteration 2. Two hypotheses, so `seqs` has shape `(2, 2)` and `logp` has shape `(2, 8)`. Line 395 adds $-1.5420$ to all of row 0 and $-1.7839$ to all of row 1. Of the 16 totals, the two largest are $-3.1903$ (flat position 7) and $-3.2920$ (flat position 6). **Both are in row 0.** Hypothesis `[1, 1]` has no survivor: its best total is $-3.4061$, worse than both. It is pruned, and the beam now holds two children of `[1, 7]`.

### Two entries by hand

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py b_hand
```

**[run here]**

<!-- p7:b_hand -->
```text
iteration 2, row 0. The 8 logits of the last position:
   [0.5963, 1.0497, -0.0362, 1.0076, -0.7589, 0.6855, 1.0881, 1.1899]
exp of each logit:
   [1.8153, 2.8567, 0.9645, 2.7389, 0.4682, 1.9848, 2.9687, 3.2866]
exp of the displayed four-decimal logits instead:
   [1.8154, 2.8568, 0.9644, 2.739, 0.4682, 1.9848, 2.9686, 3.2868]
sum of the exps = 17.0838;  log of the sum = 2.8381
log_softmax entry [0, 7] = logit - log(sum); using unrounded values ≈ -1.6483
using displayed operands: 1.1899 - 2.8381 = -1.6482
tensor entry logp[0, 7]            = -1.6483
total[0, 7] by hand = parent score + logp = -1.5420 + (-1.6483) = -3.1903
tensor entry total[0, 7]           = -3.1903
```

*The log-softmax entry.* Row 0's eight logits are listed. Raise $e$ to each unrounded logit. The transcript rounds those results to four places. Starting instead from the displayed logits gives $e^{0.5963} \approx 1.8154$, …, $e^{1.1899} \approx 3.2868$ at four places. Keep these two input precisions separate. Add the eight displayed results from the unrounded logits: $1.8153 + 2.8567 + 0.9645 + 2.7389 + 0.4682 + 1.9848 + 2.9687 + 3.2866 = 17.0837$ (the transcript's 17.0838 adds unrounded values). Its logarithm rounds to $2.8381$ at four decimal places. The entry for token 7 is $1.1899 - 2.8381 = -1.6482$ by these rounded figures; the tensor holds $-1.6483$. They agree to the rounding of the last digit.

*The total.* Parent score $-1.5420$ plus $-1.6483$ is $-3.1903$. The tensor entry is $-3.1903$.

**A common mistake: `softmax` in place of `log_softmax` on line 394.** The score starts at zero and now follows `score_t = score_(t-1) + p_t`. Parent scores become sums of ordinary probabilities too. This ranks sums of probabilities instead of products (or sums of log-probabilities). A larger sum need not mean a larger product. The code still runs, but it optimises a different quantity.

**Check yourself.** With `k = 3` open hypotheses and `V = 13`, what are the shapes of `seqs` at step `t = 5`, of `logp`, of `total`, of `total.view(-1)` and of `top_v` when `beam_size = 4`? *(`(3, 5)`; `(3, 13)`; `(3, 13)`; `(39,)`; `(4,)`.)*

---

## T7.16 Lines 398–411: rebuild the beam, collect the finished, stop, choose

<!-- lbl:code/transformer.py:398-400 -->
```python
        beams = []
        for score, idx in zip(top_v.tolist(), top_i.tolist()):
            seq = torch.cat([seqs[idx // V], torch.tensor([idx % V], device=src.device)])
```

**Say it aloud.** "Beams equals an empty list. For score, idx in zip of top v as a list and top i as a list. Seq equals torch dot cat of the list: seqs at idx floor-divided by V, and a tensor holding idx modulo V on the source's device."

**Line 398** empties the beam. The old hypotheses are no longer needed: their token rows are still in `seqs`, and their scores are already inside `top_v`.

**Line 399.** `.tolist()` turns a tensor into ordinary Python numbers. `zip(a, b)` pairs the first elements, then the second elements, and so on (mechanics transcript: `[(0.5, 3), (0.25, 4)]`). The loop therefore visits the survivors best first, with `score` a float and `idx` an int. **[from docs]** [zip](https://docs.python.org/3/library/functions.html#zip), [torch.Tensor.tolist](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.tolist.html).

**Line 400: from a flat position back to (parent, token).** The table had `V` columns and was flattened row after row. So flat position `idx` sits in

- row `idx // V` — "idx floor-divided by V": how many whole rows of `V` fit before it. That is the **parent hypothesis**.
- column `idx % V` — "idx modulo V": the remainder. That is the **new token**.

**[from docs]** Python guarantees `x == (x//y)*y + (x%y)`: [binary arithmetic operations](https://docs.python.org/3/reference/expressions.html#binary-arithmetic-operations). By hand with `V = 8`: flat position 6 is row $6 // 8 = 0$, column $6 \% 8 = 6$. Flat position 13 would be row $13 // 8 = 1$, column $13 \% 8 = 5$; check: $1 \times 8 + 5 = 13$.

```python
V = 8
for idx in (7, 6, 13, 15, 16):
    print(idx, "-> row", idx // V, "column", idx % V, "check", (idx // V) * V + idx % V)
```

<!-- p7:pyout -->
```text
7 -> row 0 column 7 check 7
6 -> row 0 column 6 check 6
13 -> row 1 column 5 check 13
15 -> row 1 column 7 check 15
16 -> row 2 column 0 check 16
```

`seqs[idx // V]` is the parent's token row, shape `(t,)`. `torch.tensor([idx % V])` is the new token as a one-element tensor. `torch.cat` joins them into the child hypothesis, shape `(t + 1,)`.

<!-- lbl:code/transformer.py:401-404 -->
```python
            if idx % V == eos_idx:
                finished.append((seq, score / lp(len(seq) - 1)))
            else:
                beams.append((seq, score))
```

**Say it aloud.** "If idx modulo V equals E-O-S index: finished dot append the tuple seq, and score divided by l-p of the length of seq minus one. Else: beams dot append the tuple seq, score."

Each survivor goes to exactly one of the two lists.

- **Its new token is `<eos>`** (line 401). The hypothesis is complete. Line 402 stores it in `finished` with its score **divided by the length penalty**. The length passed to `lp` is `len(seq) - 1`: the number of tokens after `<bos>`, with `<eos>` counted. This is $|Y|$ in the formula.
- **Otherwise** (lines 403–404). It stays open and joins the new beam with its **raw** score.

Three consequences that are easy to miss.

1. A finished hypothesis used up one of the `beam_size` slots of `topk`. So the beam of open hypotheses can hold fewer than `beam_size` entries. That is why `k` is re-read on line 391.
2. Open hypotheses are always compared by raw score (line 396). The length penalty acts only on finished ones. All open hypotheses have the same length, so a penalty would not change their order.
3. A finished hypothesis is never extended again, so nothing can follow `<eos>`.

<!-- lbl:code/transformer.py:405-406 -->
```python
        if not beams or len(finished) >= beam_size:
            break
```

**Say it aloud.** "If not beams, or the length of finished is at least beam size: break."

`not beams` is `True` when the list is empty: Python treats an empty list as false (mechanics transcript: `not []` is `True`). **[from docs]** [truth value testing](https://docs.python.org/3/library/stdtypes.html#truth-value-testing).

**Termination.** The loop ends in one of three ways.

1. `not beams`: every survivor of this step ended in `<eos>`; nothing is left to extend.
2. `len(finished) >= beam_size`: enough finished hypotheses have been collected.
3. Line 389's `range` runs out: `max_len - 1` steps were made.

Rule 2 is a design choice of this implementation, and it is a **heuristic** (a rule of thumb that is not guaranteed to be best). It stops even when an open hypothesis could still finish with a better score. T7.19 shows that happening. The paper says only "terminate early when possible" (§6.1); the GNMT paper describes its own stopping rules, which differ (see the sources).

<!-- lbl:code/transformer.py:407-411 -->
```python
    if not finished:  # nothing hit EOS: fall back to best open beam
        finished = [(s, sc / lp(len(s) - 1)) for s, sc in beams]
    return max(finished, key=lambda x: x[1])[0]


```

**Say it aloud.** "If not finished — comment: nothing hit E-O-S, fall back to best open beam — finished equals the list of tuples s, and s-c divided by l-p of the length of s minus one, for s, s-c in beams. Return the max of finished, with key lambda x: x at one; element zero. Two blank lines."

**Lines 407–408, the fallback.** If the loop ended by rule 3 and no hypothesis ever produced `<eos>`, `finished` is empty. The code then treats the open hypotheses as if they were finished, with the same normalisation. Without these lines, line 409 would call `max` on an empty list and raise `ValueError`.

Read the condition on line 407 exactly: the fallback runs only when `finished` is **empty**. If the loop ends with at least one finished hypothesis, every hypothesis that is still open is dropped without being compared with the finished ones, whatever its score. An open hypothesis and a finished one are never ranked against each other anywhere in this function. T7.19 shows what that costs.

**Line 409, the choice.** `max(finished, key=lambda x: x[1])` returns the tuple whose element 1 (the normalised score) is largest. `key=` tells `max` what to compare; without it, Python would try to compare the tuples themselves, starting with the tensors. The final `[0]` takes that tuple's element 0: the token tensor. The score is dropped; the caller receives only the tokens, `<bos>` included. **[from docs]** [max](https://docs.python.org/3/library/functions.html#max): "If multiple items are maximal, the function returns the first one encountered."

**Lines 410–411** are the two blank lines before the next function.

### The rest of the tiny run

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py b_rest
```

**[run here]**

<!-- p7:b_rest -->
```text
end of iteration 1: beams = [([1, 7], -1.542), ([1, 1], -1.7839)]
                    finished = []
                    not beams = False, len(finished) >= beam_size = False -> continue
end of iteration 2: beams = [([1, 7, 7], -3.1903), ([1, 7, 6], -3.292)]
                    finished = []
                    not beams = False, len(finished) >= beam_size = False -> continue
end of iteration 3: beams = [([1, 7, 6, 6], -4.8171), ([1, 7, 7, 6], -4.8577)]
                    finished = []
                    not beams = False, len(finished) >= beam_size = False -> continue
end of iteration 4: beams = [([1, 7, 6, 6, 6], -6.4174), ([1, 7, 7, 6, 6], -6.4313)]
                    finished = []
                    not beams = False, len(finished) >= beam_size = False -> continue
at the return: finished = [([1, 7, 6, 6, 6], -5.0316), ([1, 7, 7, 6, 6], -5.0425)]
returned: [1, 7, 6, 6, 6]  (a 1-D tensor, shape (5,) )
decoder calls: 4, with (rows, positions) = [(1, 1), (2, 2), (2, 3), (2, 4)]; encoder calls: 1
greedy on the same input: [1, 7, 7, 6, 6]  log P = -6.4313
beam-2 result:            [1, 7, 6, 6, 6]  log P = -6.4174
```

The untrained model never puts `<eos>` in the top 2, so `finished` stays empty and the loop ends by rule 3 after 4 steps. The fallback divides both unrounded raw scores by `lp(4)`, which rounds to `1.2754`. The resulting scores round to `-5.0316` and `-5.0425`. Dividing only the displayed inputs gives about `-5.0317` and `-5.0426` instead; rounding the inputs can change the last displayed digit. The larger is the first, and its tokens `[1, 7, 6, 6, 6]` are returned.

Compare with greedy on the same input: `[1, 7, 7, 6, 6]`, $\log P = -6.4313$. Beam search with only two hypotheses found a sequence with higher probability, $-6.4174$. Look at where: after iteration 2 the beam held `[1, 7, 7]` ($-3.1903$, greedy's path, in front) and `[1, 7, 6]` ($-3.2920$). After iteration 3 the order had flipped: `[1, 7, 6, 6]` ($-4.8171$) led `[1, 7, 7, 6]` ($-4.8577$). The second-best prefix became the best. Greedy had already discarded it.

Neither found the best 4-token sequence, `[5, 6, 6, 6]` at $-6.3265$ (T7.13): token 5 was sixth at step 1 and never entered a beam of 2. A beam search is still a heuristic.

The decoder ran 4 times, on 1, 2, 2 and 2 rows.

**A common mistake.** Passing two source sentences. `beam_search` handles exactly one; T7.22 shows the real error message, which comes from `expand` on line 392.

**Check yourself.** `beam_size = 4`. A step's four survivors are: two that end in `<eos>` and two that do not. Before the step, `finished` held one entry. After lines 399–404, how long are `beams` and `finished`, and does the loop stop? *(`beams` has 2 entries, `finished` has 3. `not beams` is `False` and `3 >= 4` is `False`, so the loop continues with `k = 2`.)*

### The function, whole

<!-- lbl:code/transformer.py:376-409 -->
```python
@torch.no_grad()
def beam_search(model, src, max_len, bos_idx, eos_idx, beam_size=4, alpha=0.6):
    """Beam search for src: (1, S); integer max_len >= 1 counts the BOS.
    Keeps `beam_size` best partial translations; ranks finished ones with
    GNMT penalty lp(Y) = ((5+|Y|)/6)^alpha (paper: beam 4, alpha 0.6).
    Returns the best token sequence (1-D tensor)."""
    model.eval()
    pad = model.cfg.pad_idx
    src_mask = make_pad_mask(src, pad)
    memory = model.encode(src, src_mask)
    beams = [(torch.tensor([bos_idx], device=src.device), 0.0)]  # (tokens, logp)
    finished = []
    lp = lambda n: ((5 + n) / 6) ** alpha
    for _ in range(max_len - 1):
        seqs = torch.stack([b[0] for b in beams])                         # (k, t)
        k = seqs.size(0)
        out = model.decode(seqs, memory.expand(k, -1, -1),
                           src_mask.expand(k, -1, -1, -1), make_tgt_mask(seqs, pad))
        logp = model.generator(out[:, -1]).log_softmax(-1)                # (k, V)
        total = torch.tensor([b[1] for b in beams], device=src.device)[:, None] + logp
        top_v, top_i = total.view(-1).topk(beam_size)
        V = logp.size(-1)
        beams = []
        for score, idx in zip(top_v.tolist(), top_i.tolist()):
            seq = torch.cat([seqs[idx // V], torch.tensor([idx % V], device=src.device)])
            if idx % V == eos_idx:
                finished.append((seq, score / lp(len(seq) - 1)))
            else:
                beams.append((seq, score))
        if not beams or len(finished) >= beam_size:
            break
    if not finished:  # nothing hit EOS: fall back to best open beam
        finished = [(s, sc / lp(len(s) - 1)) for s, sc in beams]
    return max(finished, key=lambda x: x[1])[0]
```

---

## T7.17 The length penalty

### The formula in the code and in the GNMT paper

Line 388 computes

$$lp(n) = \left(\frac{5 + n}{6}\right)^{\alpha},$$

and line 402 ranks a finished hypothesis $Y$ of $|Y|$ tokens by

$$s(Y) = \frac{\log P(Y \mid x)}{lp(|Y|)}.$$

Say it: "l-p of n is five plus n, over six, all to the power alpha. The score of Y is its log-probability divided by l-p of its length."

**How to think: which way does the division push?** This is the step where people guess wrong, so do it slowly. A log-probability is negative (or zero). For $\alpha > 0$ and $n > 1$, $lp(n)$ is larger than 1. Dividing a negative number by a number larger than 1 moves it **toward zero**, and for log-probabilities "nearer to zero" means "better" (T7.11). Example: $-3.0 / 1.5 = -2.0$, and $-2.0 > -3.0$. A longer output has a larger $lp$, so it is moved further toward zero. So the "length penalty" does not punish length. It **gives back** to long outputs part of what their extra negative terms cost them. "Length normalisation" describes it better, and the GNMT sentence quoted below says "length-normalization". Two checks on your understanding: (1) $\alpha = 0$ gives $lp = 1$ for every length, so nothing is given back; (2) a larger $\alpha$ gives back more, so it favours longer outputs.

The GNMT paper (Wu et al. 2016, §7 "Decoder", Eq. 14) writes the penalty as $lp(Y) = \dfrac{(5 + |Y|)^{\alpha}}{(5 + 1)^{\alpha}}$ and the score as $s(Y, X) = \log(P(Y \mid X)) / lp(Y) + cp(X; Y)$. Compare the two.

- **The penalty is the same function.** A power of a quotient is the quotient of the powers: $(a/b)^{\alpha} = a^{\alpha} / b^{\alpha}$. With $a = 5 + |Y|$ and $b = 6 = 5 + 1$ the two forms are equal. The transcript below checks one value: both give 1.5157 at $n = 7$, $\alpha = 0.6$.
- **The code has no coverage penalty.** GNMT's second term, $cp(X; Y)$, rewards outputs whose attention covers the whole source. `beam_search` leaves it out. The Transformer paper mentions only the length penalty.
- **The value of α differs between the two papers.** The Transformer paper used α = 0.6: "We used beam search with a beam size of 4 and length penalty α = 0.6 [38]" (§6.1). The GNMT paper reports for its own Eq. 14: "we use α=0.2 and β=0.2 in our experiments, unless noted otherwise" (β scales the coverage penalty). Its remark that values in $[0.6, 0.7]$ were usually best belongs to an earlier, simpler rule (dividing by $\text{length}^{\alpha}$). It also states the baseline: "When α=0 and β=0, our decoder falls back to pure beam search by probability."
- **What counts as $|Y|$.** The code passes `len(seq) - 1`: every token after `<bos>`, including `<eos>`.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py length_penalty
```

**[run here]**

<!-- p7:length_penalty -->
```text
lp(n) = ((5 + n) / 6) ** alpha
n     alpha=0.0   alpha=0.6   alpha=1.0
1     1.0000      1.0000      1.0000     
2     1.0000      1.0969      1.1667     
5     1.0000      1.3587      1.6667     
10    1.0000      1.7329      2.5000     
20    1.0000      2.3544      4.1667     
50    1.0000      3.7786      9.1667     
by hand, n = 7, alpha = 0.6: (5 + 7) / 6 = 2.0;  2.0 ** 0.6 = exp(0.6 * ln 2) ≈ exp(0.6 * 0.693147) ≈ 1.5157
GNMT's form (5 + n)**alpha / (5 + 1)**alpha at n = 7, alpha = 0.6: 1.5157 ; the code's form: 1.5157

toy model, source 3 1 4 1 5: running log-probability of the correct output, token by token
   after 1 token(s) (5):  -0.0885
   after 2 token(s) (5 1):  -0.1681
   after 3 token(s) (5 1 4):  -0.2520
   after 4 token(s) (5 1 4 1):  -0.3355
   after 5 token(s) (5 1 4 1 3):  -0.4311
   after 6 token(s) (5 1 4 1 3 <eos>):  -0.5125
every step adds a number <= 0, so the running sum can only fall as the sequence grows

per-token probability 0.9, sequences of n tokens: raw score n*ln(0.9) and the score the code ranks by
n     raw score   / lp, alpha=0.6   / lp, alpha=1.0
1       -0.1054     -0.1054           -0.1054
5       -0.5268     -0.3877           -0.3161
10      -1.0536     -0.6080           -0.4214
20      -2.1072     -0.8950           -0.5057
```

### Why a penalty is needed

T7.13 showed it on every sequence of the tiny model. The middle of this transcript shows it on the trained model: the running log-probability of the *correct* output falls with every token, from $-0.0885$ after one token to $-0.5125$ after six. Each step adds a number that is zero or negative. The GNMT paper says the same: "Without some form of length-normalization regular beam search will favor shorter results over longer ones on average since a negative log-probability is added at each step, yielding lower (more negative) scores for longer sentences" (§7).

Greedy never meets the problem because it never compares lengths. Beam search does: line 409 picks among finished hypotheses of different lengths.

### Deriving what the penalty does

Take the simplest case: every token has the same probability $p$, so a sequence of $n$ tokens has raw score $n \ln p$ (a negative number, for $0 < p < 1$, since $\ln p < 0$).

**Step 1, α = 0.** $lp(n) = (\ldots)^0 = 1$. The score is the raw $n \ln p$: twice the length, twice as bad. No correction.

**Step 2, α = 1.** $lp(n) = (5 + n)/6$. The score is

$$\frac{n \ln p}{(5 + n)/6} = 6 \ln p \cdot \frac{n}{n + 5}.$$

For large $n$ the fraction $n/(n+5)$ approaches 1, so the score approaches the constant $6 \ln p$. It no longer grows without bound: for long sequences it behaves like an **average** log-probability per token (times 6). Length is almost fully forgiven.

**Step 3, 0 < α < 1.** The score is $\ln p$ times $g(n) = \dfrac{n}{((5+n)/6)^{\alpha}} = 6^{\alpha}\, n\,(5+n)^{-\alpha}$. Does $g$ still grow with $n$? To answer, temporarily let $n$ vary continuously. A **derivative** measures the local rate at which a function changes as its input increases. Write $g'(n)$ and say “g prime of n”; a positive derivative means $g$ increases. The **product rule** says $(uv)' = u'v + uv'$. For a slower introduction, read [Math Foundations 3](00_math_foundations_3_calculus_optimization.md), especially its derivative and product-rule sections. Apply that rule to $n(5+n)^{-\alpha}$:

$$g'(n) = 6^{\alpha}\left[(5+n)^{-\alpha} - \alpha\, n\,(5+n)^{-\alpha-1}\right] = 6^{\alpha}\,(5+n)^{-\alpha-1}\,\big[(5+n) - \alpha n\big] = 6^{\alpha}\,(5+n)^{-\alpha-1}\,\big[5 + (1-\alpha)\,n\big].$$

Each step: the derivative of $n$ is 1, giving the first term; the derivative of $(5+n)^{-\alpha}$ is $-\alpha(5+n)^{-\alpha-1}$, giving the second; then factor out $(5+n)^{-\alpha-1}$. For $0 \le \alpha \le 1$ and $n \ge 0$ the bracket $5 + (1-\alpha)n$ is positive, so $g'(n) > 0$: $g$ grows. So with constant per-token probability, **a longer sequence still scores worse for every α up to 1**; the penalty softens the bias, it does not remove it. For large $n$, $g(n)$ grows like $n^{1-\alpha}$: with α = 0.6, like $n^{0.4}$ instead of $n$.

**Check against the table.** With $p = 0.9$, raw scores for $n = 1, 5, 10, 20$ are $-0.1054, -0.5268, -1.0536, -2.1072$: twenty times the length, twenty times the score. Divided by $lp$ with α = 0.6 they are $-0.1054, -0.3877, -0.6080, -0.8950$: still falling (as the derivative says), but the 20-token sequence is 8.5 times worse than the 1-token one, not 20 times. With α = 1 the values level off toward $6 \ln 0.9 \approx -0.632$ (three decimal places).

**One value by hand.** $n = 7$, α = 0.6: $(5 + 7)/6 = 2$; $2^{0.6} = e^{0.6 \ln 2} \approx e^{0.6 \times 0.693147} \approx e^{0.415888} \approx 1.5157$ (six decimal places in the log and exponent; four in the final result). A 7-token hypothesis with raw score $-3.0$ is ranked at $-3.0 / 1.5157 \approx -1.979$ (three decimal places).

**Why 5 and 6?** The 6 makes $lp(1) = 1$. The 5 makes the penalty gentle for short outputs: with a plain $n^{\alpha}$ a 2-token output would be divided by $2^{0.6} \approx 1.52$ (two decimal places); here only by $(7/6)^{0.6} \approx 1.0969$ (four decimal places). The constants are GNMT's empirical choice; that paper does not derive them.

### Does α matter on the toy model?

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py alpha
```

**[run here]**

<!-- p7:alpha -->
```text
300 fresh inputs (seed 7), beam_size = 4: alpha = 0.0 and alpha = 0.6 return different sequences on 0
   alpha = 0.0 returned the SHORTER sequence on 0 of them, the longer on 0
the experiment's inputs (T7.19): 200 per training seed, data seed 1000 + training seed
   training seed 0: different on 2
      input 23: |Y| 7 -> 8, correct alpha 0.0 False, alpha 0.6 True
      input 153: |Y| 3 -> 8, correct alpha 0.0 False, alpha 0.6 False
   training seed 1: different on 0
   training seed 2: different on 2
      input 26: |Y| 5 -> 6, correct alpha 0.0 True, alpha 0.6 False
      input 61: |Y| 10 -> 11, correct alpha 0.0 False, alpha 0.6 False
   total: 4 of 600
```

On the first 300 inputs it does not: α = 0 and α = 0.6 return the same sequence every time. That is an honest null result for this sample, and it has a reason. This task has one correct length (the source's length plus one), and the trained model is nearly certain where `<eos>` belongs. Competing finished hypotheses of different lengths usually differ in score by far more than the penalty can shift. The penalty matters where many lengths are plausible, as in translation.

**Do not read "0 of 300" as "never".** A null result on one sample is a statement about that sample. The second half of the transcript makes the same comparison on the 600 inputs of T7.19's experiment (three training seeds, 200 inputs each). It finds 4 inputs where α changes the returned sequence: 2 on seed 0, none on seed 1, 2 on seed 2. In all four, α = 0.6 returns the *longer* sequence, as the "How to think" passage above predicts. It is the correct output in one of the four, and α = 0 is correct in one other. So on this task α matters rarely (4 of 900 inputs over both samples), not never. The tiny model's table in T7.13 shows the same mechanism on paper: lengths 3 and 4 swap.

**Check yourself.** Two finished hypotheses: A has 4 tokens and raw score $-2.0$; B has 9 tokens and raw score $-2.6$. Which does the code return for α = 0, and for α = 0.6? *(α = 0: A, since $-2.0 > -2.6$. α = 0.6: $lp(4) = 1.5^{0.6} \approx 1.2754$ gives A $\approx -1.568$; $lp(9) = (14/6)^{0.6} \approx 1.6626$ gives B $\approx -1.564$ (penalties shown to four places, scores to three). B wins, narrowly. The penalty reversed the order.)*

Compute the penalty yourself:

```python
def lp(n, alpha=0.6):
    return ((5 + n) / 6) ** alpha

for n in (1, 4, 7, 9):
    print(n, round(lp(n), 4))
print(round(-2.0 / lp(4), 3), round(-2.6 / lp(9), 3))
```

<!-- p7:pyout -->
```text
1 1.0
4 1.2754
7 1.5157
9 1.6626
-1.568 -1.564
```

---

## T7.18 A beam search of size 2, traced in full; and beam size 1

The tiny model never finished a hypothesis. The toy model does. Source `9 0 4`, correct output `4 0 9 <eos>`, beam size 2. After every step the transcript prints the four best candidates (two are kept, the rest pruned) and then the state: open hypotheses with raw scores, finished ones with both scores.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py beam_trace
```

**[run here]**

<!-- p7:beam_trace -->
```text
source digits: 9 0 4   target: 4 0 9 <eos>   beam_size = 2, alpha = 0.6

STEP 1: 1 open hypothesis x 13 tokens = 13 candidates. The best four:
  rank  parent hypothesis      + token   parent score   log p(token)   total     kept?
  1     <bos>                  4            0.0000        -0.0933      -0.0933  yes
  2     <bos>                  0            0.0000        -4.0711      -4.0711  yes
  3     <bos>                  2            0.0000        -4.5341      -4.5341  no (pruned)
  4     <bos>                  <bos>        0.0000        -4.8383      -4.8383  no (pruned)
  beam after this step:
    status     hypothesis                     score (sum of log p)   length |Y|   score / lp(|Y|)
    open       <bos> 4                          -0.0933
    open       <bos> 0                          -4.0711

STEP 2: 2 open hypotheses x 13 tokens = 26 candidates. The best four:
  rank  parent hypothesis      + token   parent score   log p(token)   total     kept?
  1     <bos> 4                0           -0.0933        -0.1513      -0.2446  yes
  2     <bos> 4                4           -0.0933        -2.9283      -3.0216  yes
  3     <bos> 0                4           -4.0711        -0.0906      -4.1617  no (pruned)
  4     <bos> 4                6           -0.0933        -4.5172      -4.6105  no (pruned)
  beam after this step:
    status     hypothesis                     score (sum of log p)   length |Y|   score / lp(|Y|)
    open       <bos> 4 0                        -0.2446
    open       <bos> 4 4                        -3.0216

STEP 3: 2 open hypotheses x 13 tokens = 26 candidates. The best four:
  rank  parent hypothesis      + token   parent score   log p(token)   total     kept?
  1     <bos> 4 0              9           -0.2446        -0.1297      -0.3743  yes
  2     <bos> 4 4              0           -3.0216        -0.0961      -3.1178  yes
  3     <bos> 4 0              4           -0.2446        -3.9310      -4.1757  no (pruned)
  4     <bos> 4 0              2           -0.2446        -4.3280      -4.5726  no (pruned)
  beam after this step:
    status     hypothesis                     score (sum of log p)   length |Y|   score / lp(|Y|)
    open       <bos> 4 0 9                      -0.3743
    open       <bos> 4 4 0                      -3.1178

STEP 4: 2 open hypotheses x 13 tokens = 26 candidates. The best four:
  rank  parent hypothesis      + token   parent score   log p(token)   total     kept?
  1     <bos> 4 0 9            <eos>       -0.3743        -0.0846      -0.4590  yes
  2     <bos> 4 4 0            9           -3.1178        -0.1509      -3.2686  yes
  3     <bos> 4 0 9            9           -0.3743        -4.1911      -4.5654  no (pruned)
  4     <bos> 4 0 9            3           -0.3743        -4.7400      -5.1143  no (pruned)
  beam after this step:
    status     hypothesis                     score (sum of log p)   length |Y|   score / lp(|Y|)
    open       <bos> 4 4 0 9                    -3.2686
    finished   <bos> 4 0 9 <eos>                -0.4590              4              -0.3599

STEP 5: 1 open hypothesis x 13 tokens = 13 candidates. The best four:
  rank  parent hypothesis      + token   parent score   log p(token)   total     kept?
  1     <bos> 4 4 0 9          <eos>       -3.2686        -0.0813      -3.3500  yes
  2     <bos> 4 4 0 9          9           -3.2686        -4.3280      -7.5966  yes
  3     <bos> 4 4 0 9          3           -3.2686        -4.7546      -8.0232  no (pruned)
  4     <bos> 4 4 0 9          8           -3.2686        -4.9372      -8.2058  no (pruned)
  beam after this step:
    status     hypothesis                     score (sum of log p)   length |Y|   score / lp(|Y|)
    open       <bos> 4 4 0 9 9                  -7.5966
    finished   <bos> 4 0 9 <eos>                -0.4590              4              -0.3599
    finished   <bos> 4 4 0 9 <eos>              -3.3500              5              -2.4657

returned: <bos> 4 0 9 <eos>   (ids [1, 7, 3, 12, 2] )
decoder calls: 5, with (rows, positions) = [(1, 1), (2, 2), (2, 3), (2, 4), (1, 5)]
```

Trace it by hand.

- **Step 1.** One hypothesis, 13 candidates. Best: token 4 ($-0.0933$). Second: token 0 ($-4.0711$), far behind. Both are kept, because the beam has two places.
- **Step 2.** Two hypotheses, 26 candidates. Check one sum: $-0.0933 + (-0.1513) = -0.2446$. The top two both extend `<bos> 4`. The candidate `<bos> 0 4` ($-4.1617$) is third: pruned. The step-1 runner-up has died out, as in T7.16.
- **Step 3.** `<bos> 4 0 9` leads at $-0.3743$. The second place is `<bos> 4 4 0`, a wrong path that the beam carries along.
- **Step 4.** The best candidate ends in `<eos>`: `4 0 9 <eos>` with raw score $-0.3743 + (-0.0846) = -0.4589$ (the transcript's $-0.4590$ adds unrounded values). Lines 401–402 move it to `finished` with $|Y| = 4$: $lp(4) = (9/6)^{0.6} \approx 1.2754$ and $-0.4590 / 1.2754 \approx -0.3599$ (four decimal places). One open hypothesis remains. `len(finished)` is 1, less than 2: continue.
- **Step 5.** Only one row is decoded now (`k = 1`). Its best extension is `<eos>`: `4 4 0 9 <eos>`, raw $-3.3500$, $|Y| = 5$, $lp(5) = (10/6)^{0.6} \approx 1.3587$ (four decimal places), normalised $-2.4657$. `finished` now has 2 entries, and $2 \ge 2$: rule 2 stops the search, although one hypothesis is still open.
- **The choice.** $-0.3599 > -2.4657$. The function returns `<bos> 4 0 9 <eos>`: the correct reversal.

The decoder ran 5 times, on 1, 2, 2, 2 and 1 rows.

### Beam size 1 is greedy decoding: the argument, then the experiment

*Argument.* With `beam_size = 1`, `topk(1)` on the one row of `total` keeps the single largest entry. `total` is one number (the parent score) plus `logp`, and `logp` is the logits minus one number, so the largest entry of `total` sits at the same position as the largest logit: greedy's `argmax`. If that token is `<eos>`, `finished` has one entry, $1 \ge 1$, and the search stops, as greedy does. If no `<eos>` ever comes, the fallback returns the one open hypothesis. The length penalty divides a single candidate and cannot change which one is returned.

*Experiment.* An argument about code should be checked by running the code.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py beam1
```

**[run here]**

<!-- p7:beam1 -->
```text
toy model, 200 fresh inputs (seed 11): beam_search(beam_size=1) == greedy_decode on 200/200
tiny untrained model, all 125 sources of three tokens from 3..7: identical on 125/125
```

325 inputs, 325 identical outputs. (The argument has one gap: two exactly equal logits, where `argmax` and `topk` might break the tie differently. No such tie occurred.) Try it:

```python
import sys
sys.path.insert(0, "code")
from transformer_lbl import common
from transformer import beam_search, greedy_decode

model = common.tiny_model()
src, _, _ = common.tiny_batch()
g = greedy_decode(model, src, 5, 1, 2)
b = beam_search(model, src, 5, 1, 2, beam_size=1)
print(g[0].tolist(), b.tolist(), g[0].tolist() == b.tolist())
```

<!-- p7:pyout -->
```text
[1, 7, 7, 6, 6] [1, 7, 7, 6, 6] True
```

**Check yourself.** In step 2 of the trace, why is `<bos> 0 4` pruned although its last step is nearly certain ($\log p = -0.0906$)? *(Candidates are ranked by total score. Its parent carries $-4.0711$ from step 1, so its total is $-4.1617$, behind two candidates near $-0.24$ and $-3.02$. A good last step cannot repay a bad start.)*

---

## T7.19 The experiment: does a wider search give a better output?

### 🔬 Do: an experiment, end to end

**Research move: a paired comparison across training seeds.** The same model and the same inputs are decoded two ways, so any difference comes from the decoder. Repeating over training seeds shows whether the difference is larger than the seed-to-seed variation.

- **Hypothesis.** On the under-trained toy model, beam search with beam size 4 reverses more inputs exactly than greedy decoding, because it finds higher-probability sequences.
- **Prediction.** You wrote it in the 🧠 block: beam 4 better on all, some or none of three seeds; and how often the beam's sequence has the higher model probability.
- **Design.** Three models that differ only in training seed (0, 1, 2), each trained for 600 updates. For each, 200 fresh inputs (data seed 1000 + training seed). The variable is the decoder: greedy, and beam search with beam size 1, 2, 4, 8 at α = 0.6. Greedy is the baseline; beam size 1 is a control that must equal greedy.
- **Metric.** Exact-match count out of 200: the output equals the correct reversal, `<eos>` included. Secondary: for beam 4, the number of inputs where its output differs from greedy's, split by which has the higher log-probability under the model.
- **Error bar.** The range of "beam 4 minus greedy" over the three training seeds. Three seeds give a range, not a confidence interval.
- **What would change your mind.** The hypothesis has two parts. The first is wrong if beam 4 minus greedy is zero or negative on at least one seed, that is, if the range includes 0. The second is wrong if, among inputs where the two decoders differ, the beam's sequence does not have the higher log-probability in most cases.

Run it (about half a minute on the CPU). The output directory `work/day0/transformer_lbl/part7/mine` keeps your run apart from the author's reference.

```bash
mkdir -p work/day0/transformer_lbl/part7
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py experiment --out work/day0/transformer_lbl/part7/mine
```

Fill this table from your own output before you read the reference.

| seed | greedy | beam 1 | beam 2 | beam 4 | beam 8 | beam 4 − greedy | my prediction |
|---|---|---|---|---|---|---|---|
| 0 | | | | | | | |
| 1 | | | | | | | |
| 2 | | | | | | | |

Reference output **[run here]** (author's copy: `runs/transformer_lbl_20261208/part7/experiment_raw.txt`):

<!-- p7:experiment -->
```text
seed  train_loss  greedy  beam1  beam2  beam4  beam8  beam4-greedy  beam4!=greedy  beam4 higher logP  beam4 lower logP
0     0.831       178     178    174    181    182    +3            8              2                  6
1     0.8753      172     172    175    177    175    +5            5              3                  2
2     0.8419      156     156    156    153    156    -3            9              4                  5
exact-match counts are out of 200 inputs per seed; beam4 - greedy: min -3, max +5, mean +1.67 (range over 3 training seeds)
```

**Analysis.**

1. *The control holds.* Beam 1 equals greedy on every seed (178, 172, 156).
2. *The first part of the hypothesis is not supported.* Beam 4 minus greedy is $+3$, $+5$ and $-3$: the range includes zero. On seed 2 beam search is worse. Beam 8 is not reliably better than beam 4 either (182, 175, 156 against 181, 177, 153). The differences are a few inputs in 200, the same size as the variation between seeds.
3. *The second part is wrong, and this is the surprise.* Where beam 4 and greedy differ (8, 5 and 9 inputs), the beam's sequence has the **lower** model probability more often than the higher (13 against 9 over the three seeds: 6, 2, 5 lower against 2, 3, 4 higher). These are **raw** probabilities, while this beam search ranks finished outputs by $s(Y) = \log P(Y \mid x)/lp(|Y|)$. A lower raw probability alone does not establish a search error: T7.17’s A/B example improves the normalised score while reducing raw probability. Compare that actual objective first. The trace below checks one case and then identifies why the search stopped.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py early_stop
```

**[run here]**

<!-- p7:early_stop -->
```text
seed-0 toy model, the experiment's 200 inputs: beam-4 returned a sequence with LOWER log P than greedy on 6
   the beam's sequence was shorter on 4, longer on 1, the same length on 1
first such input: source digits 4 6 4 0 0 2
   greedy : 2 0 4 6 4 6 4 <eos>    log P = -1.7169   correct: False
   beam-4 : 2 0 0 4 6 4 <eos>      log P = -1.9643   correct: True
   actual objective log P / lp(|Y|), alpha = 0.6: greedy -1.0796; beam-4 -1.2960
the search, at line 405 of each step: open hypotheses (raw score) | finished (score / lp)
   step 1: 2 (-0.070); 5 (-4.709); 8 (-4.941)
           finished: <eos> (-4.728)
   step 2: 2 0 (-0.166); 2 4 (-4.319); 2 8 (-4.667); 2 6 (-4.756)
           finished: <eos> (-4.728)
   step 3: 2 0 4 (-0.607); 2 0 0 (-1.547); 2 0 6 (-4.373); 2 4 0 (-4.412)
           finished: <eos> (-4.728)
   step 4: 2 0 4 6 (-0.715); 2 0 0 4 (-1.637); 2 0 6 4 (-4.468); 2 4 0 4 (-4.511)
           finished: <eos> (-4.728)
   step 5: 2 0 4 6 4 (-0.819); 2 0 0 4 6 (-1.732); 2 0 6 4 6 (-4.572); 2 4 0 4 6 (-4.606)
           finished: <eos> (-4.728)
   step 6: 2 0 4 6 4 6 (-1.238); 2 0 0 4 6 4 (-1.852); 2 0 4 6 4 4 (-3.750)
           finished: <eos> (-4.728); 2 0 4 6 4 <eos> (-1.790)
   step 7: 2 0 4 6 4 6 4 (-1.625)
           finished: <eos> (-4.728); 2 0 4 6 4 <eos> (-1.790); 2 0 0 4 6 4 <eos> (-1.296); 2 0 4 6 4 6 <eos> (-1.876); 2 0 4 6 4 4 <eos> (-2.537)
stopped after step 7: len(finished) = 5 >= beam_size = 4, with 1 hypothesis still open: 2 0 4 6 4 6 4 (-1.625)
```

Read the search. The source `4 6 4 0 0 2` has the repeated pattern `4 6 4`, and the model's favourite path, `2 0 4 6 4 6 4 …`, is wrong (it drops a 0 and loops). That path leads the beam at every step. Meanwhile the `finished` list fills up: the empty output at step 1, one finished hypothesis at step 6, three more at step 7. After step 7 there are 5 finished hypotheses, $5 \ge 4$, and line 405 stops the search **while the leading hypothesis is still open** at $-1.625$. Greedy follows that same path to its end ($\log P = -1.7169$). Beam search never lets it finish, and returns the best finished hypothesis instead: `2 0 0 4 6 4 <eos>`, which has a *lower* raw probability ($-1.9643$) and is the *correct* answer.

The added objective comparison shows that greedy’s completed path also has a higher **normalised** score than the beam’s result. Its prefix was still open at termination, so this trace identifies an early-stop search error. That error happened to improve exact-match accuracy by cutting off a wrong path. The other raw-score disagreements need their own normalised comparisons and traces; being shorter alone does not diagnose the cause.

**What this does not show.** One task, one small model at one training budget, three seeds. It does not show that beam search is useless: the paper tuned beam size and α on real translation, where outputs have many plausible lengths. It does show that "wider search finds higher probability, and higher probability is better" bundles two separate claims, and that the stop rule is part of the decoder.

---

## T7.20 The cost in model calls

Count what each decoder asks of the model. The unit is one (row, position) pair: one hypothesis-position that the decoder stack computes in one call.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py cost
```

**[run here]**

<!-- p7:cost -->
```text
source digits 1 2 3 4 5 6 (the output has 7 tokens after <bos>: six digits and <eos>)
decoder            encoder calls  decoder calls  rows per call            (row, position) pairs computed
greedy             1              7              [1, 1, 1, 1, 1, 1, 1]    28
beam, beam_size=1  1              7              [1, 1, 1, 1, 1, 1, 1]    28
beam, beam_size=2  1              8              [1, 2, 2, 2, 2, 2, 2, 1] 63
beam, beam_size=4  1              8              [1, 4, 4, 4, 4, 4, 4, 3] 133
beam, beam_size=8  1              8              [1, 7, 8, 8, 8, 8, 8, 6] 263
beam_size=4, rows x positions per call: 1x1 + 4x2 + 4x3 + 4x4 + 4x5 + 4x6 + 4x7 + 3x8 = 133
greedy, rows x positions per call:      1x1 + 1x2 + 1x3 + 1x4 + 1x5 + 1x6 + 1x7 = 28
```

- **Encoder calls:** always 1, for every decoder and every beam size. The memory is reused.
- **Decoder calls:** greedy needs 7 for the 7 output tokens. Beam search with `beam_size >= 2` needs 8 here: after the best hypothesis finishes at step 7, the stop rule is not yet satisfied, so one more step runs.
- **Rows per call:** greedy decodes 1 row (per sentence). Beam search decodes `k` rows: 1 in the first step, then up to `beam_size`, fewer once hypotheses finish. With `beam_size = 8` the second step has only 7 rows; T7.22 explains why in mistake 5.
- **Work:** greedy computes $1 + 2 + \cdots + 7 = 28$ pairs. Beam 4 computes $1{\times}1 + 4{\times}2 + \cdots + 4{\times}7 + 3{\times}8 = 133$, about 4.75 times greedy.

**The rule of thumb.** For an output of $n$ tokens, greedy makes $n$ decoder calls and computes $n(n+1)/2$ pairs. Beam search of size $k$ makes about the same number of calls and computes about $k$ times as many pairs. The number of *calls* barely changes; each call is $k$ rows wide. This lesson counts pairs; it does not measure seconds. As a rule of thumb (my estimate, not measured here): on a GPU a wider call costs little extra time while the rows fit in one parallel batch; on a CPU the time grows roughly with the work.

**Check yourself.** Greedy on a 50-token output: how many decoder calls and how many pairs? *(50 calls; $50 \times 51 / 2 = 1275$ pairs.)*

---

## T7.21 What a key-value cache would save, and three small ablations

### The redundant work, measured

Look again at the positions per call: 1, 2, 3, …, 7. At step `t` the decoder recomputes the vectors of all `t` positions, and line 367 uses only the last one.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py kvcache
```

**[run here]**

<!-- p7:kvcache -->
```text
greedy on source 1 2 3 4 5 6: 7 decoder calls, positions per call [1, 2, 3, 4, 5, 6, 7]
positions computed: 28;  positions that were new (one per call): 7;  recomputed: 21 (75% of the work)
largest change in any earlier position's decoder output from one call to the next: 1.19e-06
encoder calls: 1 (the memory is already reused; the source is not re-encoded)
with a cache, a step costs 1 new position; without one, step t costs t positions:
output length n    positions without cache n(n+1)/2    with cache n    ratio
7                  28                                  7               4.0x
50                 1275                                50              25.5x
500                125250                              500             250.5x
```

Of 28 positions computed, 7 were new and 21 were recomputations: 75% of the decoder work. And the recomputed vectors are mathematically the *same* vectors: the largest change in any earlier position's output from one call to the next is `1.19e-06`, which is floating-point rounding. The causal mask is the reason. Position `i` may look only at positions `j <= i`, so appending a token after it cannot change its exact-arithmetic result. Different floating-point operation shapes can still round differently.

### The idea of the cache

Inside each attention layer, every position is turned into a **key** vector and a **value** vector (part 2 and part 3). A new token's **query** is compared with the keys of all earlier positions, and the result mixes their values. In exact arithmetic, earlier positions and their keys and values never change in evaluation mode. A **key-value cache** (KV cache) stores them. Each step then computes the query, key and value for **one new position**, appends the key and value to the cache, and attends over the cache. Work per step drops from `t` positions to 1; total work from $n(n+1)/2$ to $n$. The transcript's last table: 4 times less for 7 tokens, 25.5 times for 50, 250.5 times for 500.

Be exact about the unit. The table counts **positions pushed through the decoder stack** (the linear layers, the feed-forward network, the normalisations). The one new position still attends over all `t` cached keys, so its attention step costs `t` dot products, not one. A cache removes the recomputation of old positions; it does not make a step independent of the length written so far.

The same idea applies to cross-attention: the keys and values computed from the encoder memory are the same at every step, so they can be computed once per layer.

`greedy_decode` and `beam_search` have no cache. They recompute everything, which keeps them short and easy to check. [Chapter 10](10_training_and_inference.md) §10.8 explains KV caching and its complexity; [Chapter 19](19_build_a_modern_gpt.md) Step 3 implements one, and its Step 10 measures the speed-up.

### Three ablations

An **ablation** removes or changes one part to see what it was doing.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py ablations
```

**[run here]**

<!-- p7:ablations -->
```text
unchanged greedy_decode:                               224/256 exact
line 366 with an all-True target mask (no causal mask):  107/256 exact
lines 371-372 (early stop): source 1 2 3 needs 4 decoder calls; without the break the loop would run max_len - 1 = 11 times
line 362 (encode once): encoding the same source again changes the memory by 0.0e+00; re-encoding at every step would buy nothing
```

- **No causal mask on line 366.** Exact matches fall from 224 to 107 of 256. The reason is in T7.7: the model was trained with the mask, so each position must compute at inference what it computed in training.
- **No early stop (lines 371–372).** The output is the same; a three-digit source would cost 11 decoder calls, not 4.
- **Re-encoding (line 362).** Encoding twice gives the identical memory, so encoding inside the loop would only add cost.

**Check yourself.** Would a KV cache change which tokens `greedy_decode` returns? *(A correct cache preserves the mathematical computation. Floating-point rounding can change `argmax` when logits are close, so token equality must be checked on the cached implementation. The transcript’s `1.19e-06` compares earlier positions in successive **uncached** calls; it does not measure or bound cached-versus-uncached logit differences.)*

---

## T7.22 Six mistakes, with their real messages

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py mistakes
```

**[run here]**

<!-- p7:mistakes -->
```text
1. forgetting .unsqueeze(1) on line 369:
   torch.cat([ys, next_tok], dim=1) -> RuntimeError: Tensors must have same number of dimensions: got 2 and 1
2. writing out[-1] for out[:, -1] on line 367 (B = 1, T = 3):
   out[:, -1] shape (1, 32) -> argmax shape (1,) = [6]
   out[-1]    shape (3, 32) -> argmax shape (3,) = [7, 4, 6]  (three tokens: one per POSITION, not one per sentence)
3. max_len counts <bos>: greedy_decode(..., max_len=3) on source 3 1 4:
   <bos> 4 1  (cut after 2 tokens; no <eos>)
4. beam_search with two source sentences (it takes exactly one):
   RuntimeError: The expanded size of the tensor (1) must match the existing size (2) at non-singleton dimension 0.  Target sizes: [1, -1, -1].  Tensor sizes: [2, 3, 32]
5. beam_size larger than the vocabulary (V = 13):
   beam_size=14 -> RuntimeError: selected index k out of range
   beam_size=13 -> <bos> 4 1 3 <eos>
6. comparing a beam_search result (1-D) with a greedy result (2-D):
   greedy shape (1, 5)  beam shape (5,)  -> compare g[0] with b: True
```

1. **No `unsqueeze`** (line 369). `ys` has two axes, `next_tok` one. The message names the two counts.
2. **`out[-1]`** (line 367). No error here: just three tokens where one was wanted, because the index selected a sentence, not a position.
3. **`max_len` counts `<bos>`.** `max_len=3` leaves room for two tokens.
4. **Two sentences into `beam_search`.** `expand` can only stretch an axis of length 1; the memory's batch axis has length 2. The message comes from line 392, not from a friendly check.
5. **`beam_size` larger than `V`.** In the first step there is one hypothesis, so `total.view(-1)` has only `V = 13` entries, and `topk(14)` fails. A beam size of 13 works. This also explains T7.20's "7 rows" for `beam_size = 8`: the first step has 13 candidates, 8 survive, and one of them was `<eos>`.
6. **Comparing results.** Greedy returns shape `(1, 5)`, beam search shape `(5,)`. Compare `g[0]` with `b`.

---

## T7.23 Sampling: the alternative to searching

Greedy and beam search look for a *most probable* output. For translation, where the source nearly determines the target, that is the right aim. For open-ended text (a story, a chat reply) the most probable text is repetitive and dull, and systems **sample** instead: they draw the next token at random according to the model's probabilities. Three controls shape the draw.

- **Temperature** $\tau > 0$: divide the logits by $\tau$ before the softmax. $0 < \tau < 1$ sharpens the distribution toward the best token; $\tau > 1$ flattens it. As $\tau \to 0^+$, probability concentrates on the largest logit. With a unique maximum this approaches greedy’s choice; tied maxima can still be sampled.
- **Top-k** (Fan et al. 2018), with integer `1 <= k <= V`: keep the `k` most probable tokens, set the rest to zero, renormalise, then draw.
- **Top-p**, or nucleus sampling (Holtzman et al. 2020), with `0 < p <= 1`: keep the smallest set of most probable tokens whose probabilities sum to at least `p`, renormalise, then draw.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py sampling
```

**[run here]**

<!-- p7:sampling -->
```text
toy model, source 3 1 4 1 5, prefix <bos> 5 1: the distribution over the third output token
   temperature 0.5        4: 0.9993  0: 0.0001  2: 0.0001  1: 0.0001
   temperature 1.0        4: 0.9196  0: 0.0103  2: 0.0087  1: 0.0083
   temperature 2.0        4: 0.4959  0: 0.0525  2: 0.0482  1: 0.0471
   top-k, k = 2           4: 0.9889  0: 0.0111
   top-p, p = 0.9 keeps the 1 most likely token(s): ['4']
   10 draws at temperature 2.0 (seed 0): 9 4 4 8 4 4 1 4 4 3
   greedy (argmax) picks: 4 every time
```

On one step of the toy model: at temperature 1 the digit 4 has probability 0.9196. At 0.5 it has 0.9993; at 2.0 only 0.4959, and ten draws at that temperature include four wrong digits. Top-k with `k = 2` keeps two tokens and renormalises (0.9889 and 0.0111). Top-p with `p = 0.9` keeps a single token here, because 4 alone already exceeds 0.9.

This section is deliberately short, and `transformer.py` contains no sampler: the paper's task is translation, decoded by beam search. [Chapter 19](19_build_a_modern_gpt.md) Step 7 builds `generate()` with temperature, top-k and top-p, line by line; [Chapter 16](16_probability_and_information_theory.md) §16.9 derives what each does to the distribution.

---

### 🛠 Build: the artefact

Build a **decoding trace sheet** for an input of your own, under `work/day0/transformer_lbl/part7/`.

1. Choose a digit string of 4 to 6 digits that this lesson did not use.
2. In a script of your own, `work/day0/transformer_lbl/part7/my_trace.py`, use the import setup below (so `part7` supplies `toy()`, `digits_to_src`, `record`, `step_logps`) and print for your input: the greedy trace with top-3 probabilities, and the beam after every step for `beam_size=2`.
3. On paper, check three numbers of your output by hand: one running sum of the greedy trace, one `total = parent score + log p` of the beam, and one division by `lp(|Y|)`. Write the three calculations in `work/day0/transformer_lbl/part7/trace.md`, with one paragraph that says whether greedy and beam agreed on your input and how you know which has the higher log-probability.
4. Run the 🔬 experiment into `work/day0/transformer_lbl/part7/mine` and write your concise abstract in `work/day0/transformer_lbl/part7/abstract.md`.

Run your script from the repository root so the relative `code` path resolves. Start it with:

```python
import sys
sys.path.insert(0, "code")
from transformer_lbl import part7
```

Write your own paragraph and abstract; the author's reference under `runs/transformer_lbl_20261208/part7/` is there to compare with afterwards. Do not copy it.

**Done when** this prints `ok`. It fails on a fresh clone, because none of these files exist there. It requires your own experiment output with three seeds and a passing control, a trace sheet that mentions the length penalty and shows a hand calculation, an abstract with your own `Claim:`, `Evidence:` and `Limit:` lines, and a scored prediction (the last `grep` rejects the unedited template line).

```bash
.venv/bin/python -c "import json; r=json.load(open('work/day0/transformer_lbl/part7/mine/results.json')); assert [x['seed'] for x in r]==[0,1,2] and all(x['beam1_exact']==x['greedy_exact'] for x in r)" \
  && test -s work/day0/transformer_lbl/part7/my_trace.py \
  && grep -qi "lp(" work/day0/transformer_lbl/part7/trace.md && grep -q "=" work/day0/transformer_lbl/part7/trace.md \
  && grep -Eq "^Claim: +[^[:space:]]" work/day0/transformer_lbl/part7/abstract.md \
  && grep -Eq "^Evidence: +[^[:space:]]" work/day0/transformer_lbl/part7/abstract.md \
  && grep -Eq "^Limit: +[^[:space:]]" work/day0/transformer_lbl/part7/abstract.md \
  && grep -E "^Prediction score: *(hit|near|miss)" work/day0/transformer_lbl/part7/log.md | grep -vq "hit / near" && echo ok
```

### 🗣 Speak: explain it out loud

**1. The 2-minute explanation.** Fill it in from your own run, record it, listen once, and cross out any sentence your numbers do not support.

- *Claim (20 s):* "For one source, this greedy loop writes one token per decoder call. Beam search makes one call per expansion step over its open hypotheses. Greedy decoding keeps one hypothesis; beam search keeps ____ and ranks finished ones by ____."
- *Why (40 s):* "The probability of a sequence is the ____ of its step probabilities, so its log is a ____. Greedy maximises each step, which can miss the best ____. Longer sequences score ____ because ____, so finished hypotheses are divided by ____."
- *Evidence (40 s):* "On my toy model, greedy scored ____, ____, ____ of 200 on three seeds and beam 4 scored ____, ____, ____. Where they differed, the beam's sequence had the higher model probability in ____ of ____ cases."
- *Caveat (20 s):* "This is one small model on digit reversal, where the output length is fixed by the input. It does not show ____." Close with the one experiment you would run next.

**2. Whiteboard, from memory.** Draw the beam-size-2 search of T7.18 as a tree: one node per kept hypothesis, each edge labelled with its token and log-probability, pruned branches crossed out, finished hypotheses boxed with their score divided by `lp`. Then derive on the board why $(a/b)^{\alpha} = a^{\alpha}/b^{\alpha}$ makes the code's penalty equal to GNMT's.

**3. Abstract (concise, paper voice).** Write yours in `work/day0/transformer_lbl/part7/abstract.md` from your numbers. Use `Claim:`, `Evidence:` and `Limit:` lines to state the claim, your measured results and what they do not show. A model to compare with afterwards:

> We compared greedy decoding with beam search (beam sizes 1, 2, 4, 8; length penalty α = 0.6) on a two-layer Transformer trained for 600 updates on digit reversal, using three training seeds and 200 held-out inputs per seed. Beam size 1 reproduced greedy decoding on every input. Beam size 4 changed exact-match counts by +3, +5 and −3 out of 200, a range that includes zero. Where the two decoders disagreed (8, 5 and 9 inputs), the beam output had lower model log-probability than the greedy output in 6, 2 and 5 cases; comparison of normalised scores and inspection of one trace identified an early-stop search error. The other raw-score disagreements alone do not establish search errors. Varying α between 0 and 0.6 changed no output on 300 inputs and 4 outputs on the experiment's 600 inputs. The results concern one small model and a task with a fixed output length; they do not address translation.

**4. The senior researcher's follow-up question.** After your two minutes, expect: *"Your beam search sometimes returns a lower-probability sequence than greedy. Is that a bug in the search or a property of the model? How would you tell them apart?"* Answer aloud before reading on. *(A good answer separates search error from model error. Score both sequences with one teacher-forced call each, then divide each log-probability by `lp` of its own length using the search’s `alpha`. If the returned sequence has the lower normalised score than a valid alternative, it is suboptimal under this objective. Inspect the trace to distinguish pruning from early stopping. A lower raw probability alone proves neither. If the objective prefers a wrong output over a correct alternative, the model score or the chosen length normalisation is misaligned with the task. To test the stopping explanation, change only the stop rule and compare normalised scores again; this still does not make a finite beam exhaustive.)*

**5. More research-discussion questions.**

- "Why not always use a very large beam?" *Cost grows with the beam, and the most probable sequence can be a bad output: on the tiny model the global best is the empty sequence. A wider search can therefore return worse outputs; the length penalty exists to counter part of that.*
- "What breaks if the length penalty were applied to open hypotheses too?" *Nothing in the ranking: at any step all open hypotheses have the same length, so dividing each by the same number keeps their order. It matters only when different lengths are compared.*
- "How would you test whether α matters for a task?" *Decode a held-out set at several α values with the beam size fixed, count outputs that change, and compare a task metric with its seed-to-seed range. On this task the count was zero on one sample of 300 and 4 on another 600.*

### 📓 Act: the researcher's log

Create `work/day0/transformer_lbl/part7/log.md` with this entry (the fields of [`research_log_template.md`](../code/research/research_log_template.md)):

```text
# Research log entry: Transformer line by line 7, greedy and beam decoding
Date (include timezone):
Question:    Does a wider search give a better output? When beam and greedy differ, which sequence does the model score higher?
Prediction:  (🧠) beam 4 beats greedy on: all / some / none of three seeds: __ ; beam's sequence has higher log P: always / mostly / about half: __
Setup:       code/transformer_lbl/part7.py experiment --out work/day0/transformer_lbl/part7/mine; CPU, OMP_NUM_THREADS=4; training seeds 0, 1, 2; 200 inputs each
Result:      greedy __, __, __ ; beam 4 __, __, __ ; beam 4 - greedy __, __, __ ; differing inputs __, __, __ ; of those with lower log P __, __, __
             (reference: 178, 172, 156; 181, 177, 153; +3, +5, -3; 8, 5, 9; 6, 2, 5)
Interpretation (what you saw, kept apart from why you think it happened):
Surprise:    the number I got most wrong, and why I think I got it wrong
Prediction score: hit / near / miss
Decision:    continue / revise / stop, and why
Next:        one experiment that would tell two explanations apart, its cost in minutes, and a stopping rule
Critique received:
My response (agree / disagree, with evidence / next step):
```

**Score the prediction** before you plan anything else, and do not change what counts as success after seeing the output. Replace the template line with one word and a reason. "hit": you predicted "some" seeds *and* "about half". "near": one of the two. "miss": neither.

**Open questions this lesson leaves** (pick one for "Next").

- For each lower-raw-probability return, does the normalised score also fall? Where it does, can the trace distinguish pruning from early stopping? Change the stop rule in a copy under `work/day0/transformer_lbl/part7/` and rerun. (The GNMT explainer, [wu_gnmt](../paper/explainers/wu_gnmt_1609.08144.md), describes a different rule.)
- Where does α start to matter? Train on a task with a variable output length and repeat T7.17's α comparison. ([Chapter 23](23_reproducing_the_paper.md) decodes real translation.)
- How much time does a KV cache save on this model? ([Chapter 19](19_build_a_modern_gpt.md) Step 3 and Step 10.)
- Why is the most probable sequence often empty in real models? ([Chapter 16](16_probability_and_information_theory.md) §16.9; Stahlberg and Byrne 2019 in the sources.)

**Submit for critique.** Fill [`critique_prompt.md`](../code/research/critique_prompt.md) with your log entry, abstract, results table and raw output, and paste it into Claude Code or Codex together with [`rubric.md`](../code/research/rubric.md) (claim precision, design validity, evidence, communication, next step):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/day0/transformer_lbl/part7/log.md ABSTRACT=work/day0/transformer_lbl/part7/abstract.md \
  RESULTS=work/day0/transformer_lbl/part7/trace.md RAW=work/day0/transformer_lbl/part7/mine/raw.txt > work/day0/transformer_lbl/part7/critique_prompt.txt
```

Read the critique, wait at least an hour, save it under "Critique received" with the model and date, and write three lines under "My response": **agree** / **disagree, with evidence** / **next step**.

---

## ✅ Check yourself

1. What does "autoregressive" mean, in one sentence, and what does it cost? *(The model's own earlier output tokens are part of its input for the next token; this greedy loop runs once per generated token for a single source, while beam search runs once per expansion step and may continue after its winner finishes.)*
2. Name the two switches `greedy_decode` sets and what each changes. *(`torch.no_grad()` stops recording operations for gradients; `model.eval()` turns dropout into the identity. Neither does the other's job.)*
3. Which three things are computed once, before the loop, in both functions? *(`pad`, the source mask and the encoder memory.)*
4. Why does line 367 use `out[:, -1]`? *(Only the last position predicts a token that is not written yet.)*
5. Why can `argmax` be applied to logits without a softmax, but beam search needs `log_softmax`? *(Softmax keeps the order, so the position of the maximum is the same. Beam search adds scores across steps and across hypotheses, so it needs real log-probabilities.)*
6. A flat index 31 with `V = 13`: which hypothesis and which token? *(Row $31 // 13 = 2$, token $31 \% 13 = 5$; check $2 \times 13 + 5 = 31$.)*
7. Give the three ways `beam_search`'s loop can end. *(No open hypotheses; at least `beam_size` finished; `max_len - 1` steps done.)*
8. State the length penalty and say in one sentence why it exists. *($lp(n) = ((5+n)/6)^{\alpha}$; the log-probability is divided by it because every extra token adds a negative term, which makes raw scores favour short outputs.)*
9. Is the code's penalty the same as GNMT's? Is the paper's α GNMT's α? *(The same function, by $(a/b)^{\alpha} = a^{\alpha}/b^{\alpha}$. Not the same value: the Transformer paper used 0.6; GNMT reports 0.2 for its experiments, with a coverage penalty that this code omits.)*
10. Greedy on an $n$-token output computes how many (row, position) pairs, and how many would a KV cache need? *($n(n+1)/2$ against $n$.)*

---

## Sources

All web pages were opened on 2026-12-08. The PyTorch "stable" documentation address redirected to version 2.15 on that date; the links below are the version-2.15 pages. The original supporting phrases are recorded in `runs/transformer_lbl_20261208/part7/sources_checked.md`. The corrected `masked_fill` citation was checked again on 2026-12-08; its supporting quote is in `runs/transformer_lbl_20261208/part7/outside_review_20261208/sources_checked.md`.

**Primary sources**

1. Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin. "Attention Is All You Need." NeurIPS 2017. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762); text on disk: `paper/attention_is_all_you_need.txt`. §3.1 (auto-regressive; encoder and decoder), §5.4 (dropout), §6.1 (beam size 4, α = 0.6, maximum length). Used in T7.0–T7.2, T7.4, T7.5, T7.8, T7.14, T7.17.
2. Wu, Schuster, Chen, Le, Norouzi, et al. "Google's Neural Machine Translation System: Bridging the Gap between Human and Machine Translation." 2016. [arXiv:1609.08144](https://arxiv.org/abs/1609.08144) (full text read at [ar5iv](https://ar5iv.labs.arxiv.org/html/1609.08144)). §7 "Decoder", Eq. 14: length penalty, coverage penalty, α and β values, stopping rules. Used in T7.16, T7.17.
3. PyTorch documentation, version 2.15: [torch.no_grad](https://docs.pytorch.org/docs/2.15/generated/torch.no_grad.html) (T7.3); [torch.nn.Module — `eval`, `register_forward_hook`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html) (T7.4, `part7.py`); [torch.nn.Dropout](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Dropout.html) (T7.4); [torch.full](https://docs.pytorch.org/docs/2.15/generated/torch.full.html), [torch.zeros](https://docs.pytorch.org/docs/2.15/generated/torch.zeros.html) (T7.6); [torch.argmax](https://docs.pytorch.org/docs/2.15/generated/torch.argmax.html) (T7.7); [torch.Tensor.masked_fill](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.masked_fill.html), [torch.unsqueeze](https://docs.pytorch.org/docs/2.15/generated/torch.unsqueeze.html), [torch.cat](https://docs.pytorch.org/docs/2.15/generated/torch.cat.html), [torch.all](https://docs.pytorch.org/docs/2.15/generated/torch.all.html) (T7.8); [torch.stack](https://docs.pytorch.org/docs/2.15/generated/torch.stack.html), [torch.Tensor.expand](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.expand.html), [torch.nn.functional.log_softmax](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.log_softmax.html), [broadcasting semantics](https://docs.pytorch.org/docs/2.15/notes/broadcasting.html), [torch.topk](https://docs.pytorch.org/docs/2.15/generated/torch.topk.html), [torch.Tensor.view](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.view.html) (T7.15); [torch.Tensor.tolist](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.tolist.html) (T7.16); [torch.multinomial](https://docs.pytorch.org/docs/2.15/generated/torch.multinomial.html) (T7.23).
4. Python documentation, version 3.15: [decorator](https://docs.python.org/3/glossary.html#term-decorator) (T7.3); [sys.settrace](https://docs.python.org/3/library/sys.html#sys.settrace) (T7.5); [range](https://docs.python.org/3/library/stdtypes.html#range) (T7.7); [augmented assignment](https://docs.python.org/3/reference/simple_stmts.html#augmented-assignment-statements) (T7.8); [lambda](https://docs.python.org/3/reference/expressions.html#lambda) (T7.14); [zip](https://docs.python.org/3/library/functions.html#zip), [max](https://docs.python.org/3/library/functions.html#max), [`//` and `%`](https://docs.python.org/3/reference/expressions.html#binary-arithmetic-operations), [truth value testing](https://docs.python.org/3/library/stdtypes.html#truth-value-testing) (T7.16).
5. Holtzman, Buys, Du, Forbes, Choi. "The Curious Case of Neural Text Degeneration." ICLR 2020 (per the arXiv comment). [arXiv:1904.09751](https://arxiv.org/abs/1904.09751). Nucleus (top-p) sampling. Used in T7.23.
6. Fan, Lewis, Dauphin. "Hierarchical Neural Story Generation." ACL 2018. [arXiv:1805.04833](https://arxiv.org/abs/1805.04833). Top-k sampling. Used in T7.23.
7. Stahlberg, Byrne. "On NMT Search Errors and Model Errors: Cat Got Your Tongue?" EMNLP-IJCNLP 2019. [arXiv:1908.10090](https://arxiv.org/abs/1908.10090). The empty translation as the model's global best. Used in T7.13.

**Secondary sources to expand with**

- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) (Harvard NLP): a second, independent `greedy_decode` to compare with this one line by line; it has no beam search.
- [Dive into Deep Learning, "Decoding and Generation"](https://d2l.ai/chapter_recurrent-modern/beam-search.html): greedy, beam search and sampling with diagrams and a cost discussion.
- Jurafsky and Martin, [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/) (3rd ed. draft), the machine translation chapter: beam search as an algorithm with length normalisation, in textbook form.
- In this program: [Chapter 10](10_training_and_inference.md) §10.8 (the short version), [Chapter 16](16_probability_and_information_theory.md) §16.9 (sampling as mathematics), [Chapter 19](19_build_a_modern_gpt.md) Steps 3, 7 and 10 (a KV cache and a sampler, built and measured).

**Unverified claims**

- The typography of GNMT's Eq. 14 was read through a text rendering of the paper, not checked character by character against the PDF. The structure (the two forms of `lp`, the coverage term) is as reported there.
- "`@torch.no_grad` without parentheses fails on PyTorch versions before 2.0" (T7.3) was not reproduced; only the installed version was run.
- The ICLR 2020 venue for Holtzman et al. rests on the arXiv comment field.
- The GNMT remark about the constants 5 and 6 ("does not derive them") reflects the passages read in §7, not a search of the whole paper.

Next: [The Transformer, line by line 8: the backward pass, part 1 →](00_transformer_line_by_line_8_backward_pass_part_1.md)
