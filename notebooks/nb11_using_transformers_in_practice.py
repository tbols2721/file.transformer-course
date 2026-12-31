# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Notebook 11: Using Transformers in practice — tokenize, model, decode, one step at a time
#
# Companion to [Chapter 11: Using Transformers in practice](../tutorial/11_using_transformers_in_practice.md).
# The code comes from the chapter's scripts, imported and not copied:
# `code/04_use_pretrained.py` (as `up`: one function per model family),
# `code/06_finetune_classifier.py` (its `train` and `test` sentences and its `predict` function, picked out with
# `load_defs` because the file trains a model as soon as it is imported), and the chapter's experiment
# `code/research/experiments/ch11_padding.py` (as `pad_exp`).
#
# **What you can tinker with** (look for `# <- edit me`)
# - the sentences given to a tokenizer, and the scores of a small attention row that a padding mask acts on (§11.3)
# - the English sentences that are translated (§11.4 part 1)
# - the sentence with a `[MASK]` in it, and a second version without its right-hand half (part 2)
# - the prompt of the decoder-only model, how many candidates are shown, how many tokens the hand-written
#   generation loop adds, and which attention layer and head are drawn (part 3)
# - the number of epochs and the learning rate of fine-tuning, and the test sentences (§11.5)
# - the two sentences of the padding experiment (🔬)
# - the parameter count and the number format of the memory rule (§11.7)
# - `FORCE_STAND_IN`, which makes the notebook behave as it would on a machine without the model files
#
# **Run time:** about 15 seconds on a laptop CPU with 4 threads when the model files are in the local Hugging Face
# cache, a few seconds otherwise. No network (`HF_HUB_OFFLINE=1`), no GPU, nothing written to disk.
#
# **Which path runs here.** The chapter's examples use four downloaded models. A notebook must run offline, so the
# first cell looks in the local Hugging Face cache for each one and never downloads.
#
# - **Cached path:** the model's files are on this machine. The chapter's own function runs, and the cells after it
#   repeat its steps one at a time on the real model.
# - **Stand-in path:** the files are absent. The same cells run the same steps on a **small untrained model built
#   in this notebook** (same architecture family, a few thousand weights, a word-level tokenizer), and print the
#   **chapter's recorded transcript**, labelled as recorded. An untrained model shows shapes, masks and loops
#   correctly; its words and probabilities mean nothing.
#
# Every cell prints which path it took.
#
# **How to read this notebook.** Before each code cell a text cell says what the cell does, gives a *Say it aloud*
# line (the key expression in words you could speak) and a *Predict first* prompt. Write your prediction down, then
# run the cell. After it, *What to notice* points at the result. The statements in *What to notice* describe the
# default values on the cached path; when you edit a value, the printed numbers are the truth.

# %% [markdown]
# ## 0. Setup: import the chapter's code, look in the cache, build the stand-ins
#
# Four things happen in this long cell. Read the comments; nothing here is the lesson itself.
#
# 1. Two environment variables tell Hugging Face never to use the network.
# 2. The chapter's scripts are imported. `load_module` imports a file whose name starts with a digit.
# 3. `cached(name)` asks whether a model's `config.json` is in the local cache. It returns `True` or `False` and
#    never downloads.
# 4. `WordTokenizer` and `tiny_model` build the stand-ins: a tokenizer that splits on words, and small untrained
#    models made from a configuration object instead of from downloaded weights.
#
# **Say it aloud:** "`from_pretrained(name)` builds the architecture the config describes and fills it with saved
# weights. Building from a config object alone gives the same architecture with random weights."
#
# **Predict first:** the chapter uses three model names in `04_use_pretrained.py`. Which three families do they
# belong to?

# %%
import contextlib
import io
import math
import os
import re
import sys
import time
import warnings

os.environ["HF_HUB_OFFLINE"] = "1"               # never contact the Hugging Face Hub
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, ".")
from nbhelpers import CODE, load_defs, load_module

sys.path.insert(0, str(CODE / "research" / "experiments"))

import matplotlib.pyplot as plt
import numpy as np
import torch

with warnings.catch_warnings():                  # the libraries warn about a missing progress-bar widget; not needed
    warnings.simplefilter("ignore")
    import transformers
    from huggingface_hub import try_to_load_from_cache
    from transformers import (AutoModelForCausalLM, AutoModelForMaskedLM, AutoModelForSeq2SeqLM,
                              AutoModelForSequenceClassification, AutoTokenizer, BatchEncoding)

# %matplotlib inline
torch.set_num_threads(4)
transformers.logging.set_verbosity_error()       # no progress bars or load reports on the screen
transformers.utils.logging.disable_progress_bar()
T_START = time.perf_counter()
ROOT = CODE.parent

FORCE_STAND_IN = False                           # <- edit me: True = pretend no model file is cached

up = load_module("04_use_pretrained.py", "use_pretrained")
import ch11_padding as pad_exp


@contextlib.contextmanager
def quiet():
    """Run library code without its warnings and progress messages (they go to stderr)."""
    with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        yield


def cached(name):
    """True when this model's config file is in the local Hugging Face cache. Never downloads."""
    if FORCE_STAND_IN:
        return False
    try:
        return isinstance(try_to_load_from_cache(name, "config.json"), str)
    except Exception:
        return False


class WordTokenizer:
    """Stand-in tokenizer: one id per lower-cased word or punctuation mark. Not a pretrained tokenizer."""
    pad_token, cls_token, eos_token, mask_token, unk_token = "[PAD]", "[CLS]", "[EOS]", "[MASK]", "[UNK]"

    def __init__(self, words, lead=True, end=True):
        special = [self.pad_token, self.cls_token, self.eos_token, self.mask_token, self.unk_token]
        self.itos = special + sorted(set(words) - set(special))
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.pad_token_id, self.cls_token_id, self.eos_token_id, self.mask_token_id, self.unk_token_id = range(5)
        self.lead, self.end = lead, end

    @staticmethod
    def split(text):
        return re.findall(r"\[MASK\]|\w+|[^\w\s]", text.replace("[MASK]", " [MASK] ").lower().replace("[mask]", "[MASK]"))

    def __len__(self):
        return len(self.itos)

    def __call__(self, texts, padding=True, return_tensors="pt"):
        texts = [texts] if isinstance(texts, str) else list(texts)
        rows = [([self.cls_token_id] if self.lead else []) + [self.stoi.get(w, self.unk_token_id) for w in self.split(t)]
                + ([self.eos_token_id] if self.end else []) for t in texts]
        width = max(len(r) for r in rows)
        ids = torch.tensor([r + [self.pad_token_id] * (width - len(r)) for r in rows])
        mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows])
        return BatchEncoding({"input_ids": ids, "attention_mask": mask})

    def convert_ids_to_tokens(self, ids):
        return [self.itos[int(i)] for i in ids]

    def decode(self, ids, skip_special_tokens=False):
        ids = [int(ids)] if isinstance(ids, int) or getattr(ids, "ndim", 1) == 0 else [int(i) for i in ids]
        return " ".join(self.itos[i] for i in ids if not (skip_special_tokens and i < 5))

    def batch_decode(self, batch, skip_special_tokens=False):
        return [self.decode(row, skip_special_tokens) for row in batch]


def tiny_model(kind, vocab_size, seed=0):
    """A small UNTRAINED model of the same family as the chapter's, built from a config (no files needed)."""
    torch.manual_seed(seed)
    if kind == "seq2seq":
        config = transformers.MarianConfig(vocab_size=vocab_size, d_model=32, encoder_layers=2, decoder_layers=2,
                                           encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=64,
                                           decoder_ffn_dim=64, max_position_embeddings=64, pad_token_id=0,
                                           eos_token_id=2, decoder_start_token_id=0)
        return transformers.MarianMTModel(config).eval()
    if kind in ("masked", "classifier"):
        config = transformers.DistilBertConfig(vocab_size=vocab_size, dim=32, n_layers=2, n_heads=2, hidden_dim=64,
                                               max_position_embeddings=64, dropout=0.0, attention_dropout=0.0,
                                               seq_classif_dropout=0.0, num_labels=2, pad_token_id=0)
        cls = transformers.DistilBertForMaskedLM if kind == "masked" else transformers.DistilBertForSequenceClassification
        return cls(config).eval()
    config = transformers.GPT2Config(vocab_size=vocab_size, n_embd=32, n_layer=2, n_head=2, n_positions=64,
                                     bos_token_id=1, eos_token_id=2, attn_implementation="eager")
    return transformers.GPT2LMHeadModel(config).eval()


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


NAMES = {"encoder-decoder": "Helsinki-NLP/opus-mt-en-de", "encoder-only": "distilbert-base-uncased", "decoder-only": "gpt2"}
print("chapter scripts:", os.path.relpath(up.__file__, ROOT), "and", os.path.relpath(pad_exp.__file__, ROOT))
print("functions in the first script:", [n for n in vars(up) if callable(getattr(up, n)) and getattr(getattr(up, n), "__module__", "") == up.__name__])
print("FORCE_STAND_IN =", FORCE_STAND_IN)
for family, name in NAMES.items():
    print(f"  {family:<16} {name:<28} -> {'cached: the real model runs' if cached(name) else 'not cached: small stand-in + recorded transcript'}")

# %% [markdown]
# **What to notice.** One model name per family: an encoder–decoder (the paper's own shape), an encoder-only model
# (the BERT family), a decoder-only model (the GPT family). The lines above say which path each later section will
# take on this machine.

# %% [markdown]
# ## 11.3 Step 1 of 3: what a tokenizer returns
#
# A model computes with integers, so text becomes **token ids**. A **batch** is several sentences stacked in one
# table, and a table needs rows of equal length, so shorter sentences are filled up with a **padding** id. The
# tokenizer returns two tables of the same shape `(B, T)`: `B` sentences, `T` tokens each.
#
# - `input_ids`: the token ids, padded.
# - `attention_mask`: 1 where there is a real token, 0 where there is padding.
#
# **Say it aloud:** "`tok(sentences, padding=True, return_tensors='pt')` returns input ids and an attention mask,
# both of shape batch by longest length."
#
# **Predict first:** two sentences, one clearly shorter. Which row of `attention_mask` contains zeros, and at which
# end?

# %%
SENTENCES = ["The cat sat on the mat.",
             "Attention is all you need.",
             "The agreement on the European Economic Area was signed in August 1992."]   # <- edit me

if cached(NAMES["encoder-decoder"]):
    with quiet():
        mt_tok = AutoTokenizer.from_pretrained(NAMES["encoder-decoder"])
    print("path: cached tokenizer of", NAMES["encoder-decoder"])
else:
    mt_tok = WordTokenizer([w for s in SENTENCES for w in WordTokenizer.split(s)], lead=False)
    print("path: stand-in word tokenizer built from the sentences above (not a pretrained tokenizer)")

batch = mt_tok(SENTENCES, return_tensors="pt", padding=True)
print("keys:", list(batch.keys()))
print("input_ids shape:", tuple(batch["input_ids"].shape), "= (B sentences, T tokens)")
for row, (ids, mask) in enumerate(zip(batch["input_ids"], batch["attention_mask"])):
    print(f"\nsentence {row}: {SENTENCES[row]!r}")
    print("  tokens        :", mt_tok.convert_ids_to_tokens(ids))
    print("  input_ids     :", ids.tolist())
    print("  attention_mask:", mask.tolist(), f" ({int(mask.sum())} real, {int((1 - mask).sum())} padding)")

fig, ax = plt.subplots(figsize=(9, 1.2 + 0.45 * len(SENTENCES)))
ax.imshow(batch["attention_mask"], cmap="Blues", vmin=0, vmax=1.4, aspect="auto")
for i, ids in enumerate(batch["input_ids"]):
    for j, token in enumerate(mt_tok.convert_ids_to_tokens(ids)):
        ax.text(j, i, token[:9], ha="center", va="center", fontsize=6.5)
ax.set_yticks(range(len(SENTENCES))); ax.set_yticklabels([f"sentence {i}" for i in range(len(SENTENCES))])
ax.set_xlabel("token position"); ax.set_title("attention_mask: dark = real token (1), white = padding (0)", fontsize=9)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Every row has the length of the longest sentence. The padding is at the right-hand end and
# the mask's zeros sit exactly on it. On the cached path the tokens are **subwords**: `▁` marks the start of a
# word, and the last real token is `</s>`, "end of sentence". The model never sees text, only these two tables.

# %% [markdown]
# ### What the model does with the mask: forbidden scores become minus infinity
#
# Inside attention, every token gives every other token a **score**, and a softmax turns each row of scores into
# weights that sum to 1. A padding position must get weight 0. The library does that by replacing its score with
# `-inf` **before** the softmax, because `exp(-inf) = 0`. The cell does it for one row of scores, by hand.
#
# **Say it aloud:** "where the mask is zero, set the score to minus infinity; then softmax."
#
# **Predict first:** scores `[2.0, 1.0, 3.0, 3.0]` and mask `[1, 1, 1, 0]`. Without the mask, which positions get
# the most weight? With it?

# %%
scores = [2.0, 1.0, 3.0, 3.0]                    # <- edit me: one token's scores for four keys
key_mask = [1, 1, 1, 0]                          # <- edit me: 0 = this key is padding


def softmax_list(values):
    exps = [math.exp(v) for v in values]         # math.exp(-inf) is 0.0
    return [e / sum(exps) for e in exps]


masked_scores = [s if m == 1 else -math.inf for s, m in zip(scores, key_mask)]
print("scores           :", scores)
print("weights, no mask :", [round(w, 4) for w in softmax_list(scores)])
print("masked scores    :", masked_scores)
print("weights, masked  :", [round(w, 4) for w in softmax_list(masked_scores)], " sum:", round(sum(softmax_list(masked_scores)), 6))
check = torch.tensor(scores).masked_fill(torch.tensor(key_mask) == 0, float("-inf")).softmax(-1)
print("PyTorch agrees   :", [round(w, 4) for w in check.tolist()])

# %% [markdown]
# **What to notice.** Without the mask the padding position takes as much attention as the best real token. With
# the mask its weight is exactly 0 and the other weights still sum to 1. The promise of the `attention_mask`
# interface is that padding becomes invisible; the experiment near the end of this notebook measures that promise.

# %% [markdown]
# ## 11.4 Part 1 — Encoder–decoder: translate (steps 2 and 3: model, decode)
#
# First the chapter's own function, `up.encoder_decoder_translation()`, exactly as `python code/04_use_pretrained.py`
# runs it. On the stand-in path the recorded transcript is printed instead.
#
# **Say it aloud:** "tokenize, generate, decode."
#
# **Predict first:** the model is said to have "essentially the paper's base config". How many encoder and decoder
# layers, what `d_model`, how many heads?

# %%
RECORDED_PART1 = """layers enc/dec=6/6  d_model=512  heads=8  d_ff=2048  vocab=58101  -> essentially the paper's base config
subword tokens of sentence 3: ['▁The', '▁agreement', '▁on', '▁the', '▁European', '▁Economic', '▁Area', ...]
  EN: The cat sat on the mat.
  DE: Die Katze saß auf der Matte.
  EN: Attention is all you need.
  DE: Achtung ist alles, was du brauchst.
  EN: The agreement on the European Economic Area was signed in August 1992.
  DE: Das Abkommen über den Europäischen Wirtschaftsraum wurde im August 1992 unterzeichnet."""

if cached(NAMES["encoder-decoder"]):
    print("path: cached model; the chapter's function runs now")
    with quiet():
        up.encoder_decoder_translation()
else:
    print("path: model not cached. RECORDED transcript from the chapter (not run here):\n")
    print(RECORDED_PART1)

# %% [markdown]
# **What to notice.** Six encoder layers, six decoder layers, width 512, eight heads: the shape of the paper's base
# model. The second translation is literal: "attention" became "Achtung", the word shouted as a warning. Models
# translate statistics of text, not intent.

# %% [markdown]
# ### The same three steps, one at a time
#
# 1. **Tokenize**: text to `input_ids` and `attention_mask` (done above: `batch`).
# 2. **Model**: `model.generate(**batch, num_beams=4)` runs the encoder once, then the decoder one token at a time,
#    keeping the 4 best partial translations (**beam search**, the paper's setting). It returns token ids.
# 3. **Decode**: `tok.batch_decode(ids, skip_special_tokens=True)` turns ids back into text.
#
# `**batch` unpacks the dictionary: it is the same as writing
# `input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]`.
#
# **Say it aloud:** "generate returns a table of token ids, one row per sentence; decoding turns each row into
# text."
#
# **Predict first:** the output rows must again have equal length. What fills the shorter translations?

# %%
if cached(NAMES["encoder-decoder"]):
    with quiet():
        mt_model = AutoModelForSeq2SeqLM.from_pretrained(NAMES["encoder-decoder"]).eval()
    print("path: cached", NAMES["encoder-decoder"])
else:
    mt_model = tiny_model("seq2seq", len(mt_tok))
    print("path: small UNTRAINED stand-in (same family). Its output tokens are meaningless; watch the shapes.")

config = mt_model.config
print(f"layers enc/dec={config.encoder_layers}/{config.decoder_layers}  d_model={config.d_model}  "
      f"heads={config.encoder_attention_heads}  d_ff={config.encoder_ffn_dim}  vocab={config.vocab_size}"
      f"  parameters={count_parameters(mt_model):,}")
with quiet(), torch.no_grad():
    generated = mt_model.generate(**batch, num_beams=4, max_length=128 if cached(NAMES["encoder-decoder"]) else 12)
print("step 2, generate -> ids of shape", tuple(generated.shape))
for row in generated:
    print("  ", row.tolist())
print("pad token id:", config.pad_token_id, "  decoder start token id:", config.decoder_start_token_id)
print("step 3, decode:")
for source, target in zip(SENTENCES, mt_tok.batch_decode(generated, skip_special_tokens=True)):
    print(f"  EN: {source}\n  DE: {target}")

# %% [markdown]
# **What to notice.** Each output row starts with the decoder's start token and shorter rows are filled with the
# pad id; `skip_special_tokens=True` removes both when decoding. The text never passes through the model: ids go
# in, ids come out, and the tokenizer stands at both ends.

# %% [markdown]
# ## Part 2 — Encoder-only: fill in the blank
#
# An encoder-only model was trained to guess hidden words. Put the special token `[MASK]` in a sentence; the model
# outputs, **at that position**, one score per vocabulary entry (a **logit**). A softmax turns the scores into
# probabilities.
#
# The cell first runs the chapter's function, then repeats its steps: find the position of the mask, take that row
# of logits, softmax, sort.
#
# **Say it aloud:** "`logits[0, pos]` is the row of scores for sentence zero at the mask's position; softmax over
# the last axis gives one probability per vocabulary entry."
#
# **Predict first:** "Paris is the [MASK] of France, and Berlin is the capital of Germany." What is the top word,
# and is the model nearly certain?

# %%
MASK_TEXT = "Paris is the [MASK] of France, and Berlin is the capital of Germany."   # <- edit me (keep one [MASK])
TOP_K = 5                                        # <- edit me

RECORDED_PART2 = """Paris is the [MASK] of France, and Berlin is the capital of Germany.
       capital  0.997
    birthplace  0.001"""

if cached(NAMES["encoder-only"]):
    print("path: cached model; the chapter's function runs now")
    with quiet():
        up.encoder_only_fill_mask()
        mlm_tok = AutoTokenizer.from_pretrained(NAMES["encoder-only"])
        mlm = AutoModelForMaskedLM.from_pretrained(NAMES["encoder-only"]).eval()
else:
    print("path: model not cached. RECORDED transcript from the chapter (not run here):\n")
    print(RECORDED_PART2)
    mlm_tok = WordTokenizer(WordTokenizer.split(MASK_TEXT) + ["capital", "city", "king", "river", "the"])
    mlm = tiny_model("masked", len(mlm_tok))
    print("\nthe steps below run on a small UNTRAINED stand-in: its probabilities are meaningless; watch the shapes.")


def fill_mask(text, k):
    """Probabilities of the k most likely vocabulary entries at the [MASK] position."""
    encoded = mlm_tok(text.replace("[MASK]", mlm_tok.mask_token), return_tensors="pt")
    with torch.no_grad():
        logits = mlm(**encoded).logits                                  # (1, T, vocabulary)
    position = (encoded["input_ids"][0] == mlm_tok.mask_token_id).nonzero().item()
    probabilities = logits[0, position].softmax(-1)                     # (vocabulary,)
    top = probabilities.topk(k)
    return encoded, logits, position, [(mlm_tok.decode(i).strip(), float(p)) for p, i in zip(top.values, top.indices)]


encoded, logits, position, top_words = fill_mask(MASK_TEXT, TOP_K)
print("\ntokens:", mlm_tok.convert_ids_to_tokens(encoded["input_ids"][0]))
print("logits shape:", tuple(logits.shape), "= (sentences, tokens, vocabulary)")
print("position of the mask:", position)
for word, p in top_words:
    print(f"  {word:>12s}  {p:.3f}")

LEFT_ONLY = MASK_TEXT.split(",")[0].rstrip(".") + "."            # the sentence cut after its first clause
_, _, _, top_left = fill_mask(LEFT_ONLY, TOP_K)
print("\nwithout the right-hand half:", LEFT_ONLY)
for word, p in top_left:
    print(f"  {word:>12s}  {p:.3f}")

fig, axs = plt.subplots(1, 2, figsize=(10, 2.8), sharex=True)
for ax, words, title in zip(axs, [top_words, top_left], ["whole sentence", "right-hand half removed"]):
    ax.barh([w for w, _ in words][::-1], [p for _, p in words][::-1], color="tab:blue")
    ax.set_xscale("log"); ax.set_title(title, fontsize=9); ax.set_xlabel("probability at the [MASK] position (log scale)")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The model outputs a full row of scores at *every* position; we read only the row at the mask.
# Compare the two bar charts: the words to the **right** of the blank changed the answer's probability. An encoder
# reads both sides. The next cell tests exactly that property, and its opposite, on models small enough to check.

# %% [markdown]
# ### Bidirectional or causal? Change a later token and watch an earlier position
#
# This cell always runs on two small untrained models built here, one encoder-only and one decoder-only, because
# the question is about the **mask inside the architecture**, not about what the weights have learned. We change the
# **last** token of a sequence and ask: did the model's output at an **earlier** position change?
#
# **Say it aloud:** "in an encoder every position reads every position; in a decoder position t reads only
# positions up to t."
#
# **Predict first:** for which of the two models will the output at position 2 change when token 5 changes?

# %%
SEQUENCE = [5, 6, 7, 8, 9, 10]                   # <- edit me: token ids below 20
WATCH = 2                                        # <- edit me: the earlier position we watch

changed_sequence = SEQUENCE[:-1] + [SEQUENCE[-1] + 1]            # only the last token differs
small_encoder = tiny_model("masked", 20)
small_decoder = tiny_model("causal", 20)
with torch.no_grad():
    for label, small in [("encoder-only (bidirectional)", small_encoder), ("decoder-only (causal)", small_decoder)]:
        first = small(input_ids=torch.tensor([SEQUENCE])).logits[0]
        second = small(input_ids=torch.tensor([changed_sequence])).logits[0]
        per_position = (first - second).abs().max(-1).values
        print(f"{label:<30} largest change of the output at each position: {[round(float(v), 4) for v in per_position]}")
        print(f"{'':<30} position {WATCH} changed: {bool(per_position[WATCH] > 0)}")

# %% [markdown]
# **What to notice.** The encoder's output changes at every position: each one could see the token we changed. The
# decoder's output is exactly unchanged everywhere before the changed token, and differs only at the last position.
# That is the causal mask, and it is why a decoder can be trained to predict the next token without seeing it.

# %% [markdown]
# ## Part 3 — Decoder-only: next-token prediction, by hand
#
# A decoder-only model outputs, at every position, a row of scores for the **next** token. To continue a prompt we
# read the row at the **last** position. The cell runs the chapter's function, then repeats the first step.
#
# **Say it aloud:** "`logits[0, -1]` is the row of scores at the last position of sentence zero: the model's
# opinion about the token that comes next."
#
# **Predict first:** the prompt is "The Transformer is a neural network architecture that". Name two words that
# could follow. Will the most likely one have a probability near 0.9 or below 0.1?

# %%
PROMPT = "The Transformer is a neural network architecture that"   # <- edit me
SHOW = 5                                         # <- edit me: how many candidates to list

RECORDED_PART3 = """prompt: 'The Transformer is a neural network architecture that'
most likely next tokens:
           ' is'  0.079
          ' can'  0.072
       ' allows'  0.048
attention tensors: 12 layers x (1, 12, 9, 9) (B, heads, T, T)
upper triangle of layer-0 head-0 is all zero (causal mask): True"""

if cached(NAMES["decoder-only"]):
    print("path: cached model; the chapter's function runs now (its last block samples at random with a fixed seed)")
    torch.manual_seed(0)
    with quiet():
        up.decoder_only_generation()
        lm_tok = AutoTokenizer.from_pretrained(NAMES["decoder-only"])
        lm = AutoModelForCausalLM.from_pretrained(NAMES["decoder-only"], attn_implementation="eager").eval()
    prompt_ids = lm_tok(PROMPT, return_tensors="pt").input_ids
else:
    print("path: model not cached. RECORDED transcript from the chapter (not run here):\n")
    print(RECORDED_PART3)
    lm_tok = WordTokenizer(WordTokenizer.split(PROMPT) + ["is", "can", "allows", "uses", "learns"], lead=False, end=False)
    lm = tiny_model("causal", len(lm_tok))
    prompt_ids = lm_tok(PROMPT)["input_ids"]
    print("\nthe steps below run on a small UNTRAINED stand-in: its words are meaningless; watch the shapes and the mask.")

with torch.no_grad():
    output = lm(prompt_ids, output_attentions=True)
print("\nprompt ids shape:", tuple(prompt_ids.shape), " tokens:", lm_tok.convert_ids_to_tokens(prompt_ids[0]))
print("logits shape:", tuple(output.logits.shape), "= (sentences, tokens, vocabulary)")
next_probabilities = output.logits[0, -1].softmax(-1)
top = next_probabilities.topk(SHOW)
print("most likely next tokens:")
for p, i in zip(top.values, top.indices):
    print(f"  {lm_tok.decode(i)!r:>14s}  {p:.3f}")
print("probability of everything else:", round(1 - float(top.values.sum()), 3))

# %% [markdown]
# **What to notice.** Many continuations are reasonable, so the probability is spread thinly: even the best
# candidate is far from certain, and most of the probability is on words outside the short list. The model gives a
# distribution over the whole vocabulary; choosing one token from it is a separate step.

# %% [markdown]
# ### The attention maps are lower-triangular
#
# `output_attentions=True` returns, per layer, a tensor of shape `(B, heads, T, T)`: for each head, a `T × T` table
# whose row `i` holds the weights that token `i` puts on every token `j`. With a causal mask, token `i` may only
# read tokens `j <= i`, so everything above the diagonal is 0.
#
# **Say it aloud:** "row i, column j: how much token i reads from token j. Above the diagonal j is later than i, so
# the weight is zero."
#
# **Predict first:** what is the weight in row 0? (Token 0 can read only one token.)

# %%
LAYER, HEAD = 0, 0                               # <- edit me

attentions = output.attentions
print(f"attention tensors: {len(attentions)} layers x {tuple(attentions[0].shape)} (B, heads, T, T)")
table = attentions[LAYER][0, HEAD]
print("largest weight above the diagonal:", float(torch.triu(table, diagonal=1).abs().max()))
print("every row sums to 1:", bool(torch.allclose(table.sum(-1), torch.ones(table.shape[0]), atol=1e-5)))
print("row 0:", [round(float(v), 3) for v in table[0]])

token_names = [t.replace("Ġ", "") for t in lm_tok.convert_ids_to_tokens(prompt_ids[0])]
fig, ax = plt.subplots(figsize=(5.2, 4.4))
image = ax.imshow(table, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(token_names))); ax.set_xticklabels(token_names, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(token_names))); ax.set_yticklabels(token_names, fontsize=8)
ax.set_xlabel("key: the token being read"); ax.set_ylabel("query: the token that reads")
ax.set_title(f"layer {LAYER}, head {HEAD}: nothing above the diagonal", fontsize=9)
fig.colorbar(image, ax=ax, shrink=0.8); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The first token can read only itself, so its row is a single 1. Every row sums to 1 and the
# upper triangle is exactly zero. This is the mask your `make_tgt_mask` produced in the lab, inside a real model.

# %% [markdown]
# ### Generation is a loop: pick a token, append it, run again
#
# Two versions of the same loop, which must give the same tokens.
#
# - **Plain:** feed the whole sequence each time, take the most likely next token (**greedy**), append it.
# - **With a key–value cache:** feed only the newest token and hand back the keys and values the model already
#   computed for earlier tokens (`past_key_values`). Same result, much less work. This is the chapter's loop.
#
# Then `model.generate(..., do_sample=False)`, the library's version of the same greedy loop.
#
# **Say it aloud:** "argmax over the last position's logits gives the next token id; concatenate it to the
# sequence; repeat."
#
# **Predict first:** will the three versions produce exactly the same token ids?

# %%
NEW_TOKENS = 12                                  # <- edit me

with quiet(), torch.no_grad():
    plain = prompt_ids
    for _ in range(NEW_TOKENS):
        next_id = lm(plain).logits[:, -1].argmax(-1, keepdim=True)        # the whole sequence, every time
        plain = torch.cat([plain, next_id], dim=1)

    with_cache, past = prompt_ids, None
    for _ in range(NEW_TOKENS):
        step = lm(with_cache[:, -1:] if past is not None else with_cache, past_key_values=past, use_cache=True)
        past = step.past_key_values                                       # cached K, V of earlier tokens
        next_id = step.logits[:, -1].argmax(-1, keepdim=True)             # greedy
        with_cache = torch.cat([with_cache, next_id], dim=1)

    library = lm.generate(prompt_ids, max_new_tokens=NEW_TOKENS, do_sample=False, pad_token_id=lm_tok.eos_token_id)

print("new token ids, plain loop :", plain[0, prompt_ids.shape[1]:].tolist())
print("new token ids, with cache :", with_cache[0, prompt_ids.shape[1]:].tolist())
print("new token ids, generate() :", library[0, prompt_ids.shape[1]:].tolist())
print("plain == cached:", torch.equal(plain, with_cache), "  cached == generate():", torch.equal(with_cache, library))
print("\nhand-written greedy loop:\n  " + lm_tok.decode(with_cache[0]))

# %% [markdown]
# **What to notice.** Three ways of writing one loop, identical ids. `generate()` is not magic: it is this loop
# with options (beam search, sampling). The cache changes the cost, not the answer. Greedy text tends to repeat
# itself, which is why real systems sample instead.

# %% [markdown]
# ## 11.5 Fine-tuning: a pretrained model, 24 sentences, a few steps
#
# **Pre-training** taught the model language in general. **Fine-tuning** continues training on a small labelled set
# for one task. The chapter's file `06_finetune_classifier.py` holds 24 labelled training sentences, 4 test
# sentences that share almost no words with them, and a function `predict`. We take those three definitions from
# the file with `load_defs` (the file itself would start training as soon as it was imported). The loop is the
# chapter's loop: mini-batches of 8, AdamW, a small learning rate.
#
# **Say it aloud:** "forward with labels gives the loss; zero the gradients; backward; step."
#
# **Predict first:** before any training the classifier head is random. What will `P(positive)` be for the four
# test sentences? After training, will the model be right on sentences about a battery and a waiter, which it never
# saw with a label?

# %%
EPOCHS = 6                                       # <- edit me (the chapter uses 6)
LEARNING_RATE = 5e-5                             # <- edit me (the chapter uses 5e-5)

RECORDED_FINETUNE = """Before fine-tuning, P(positive): ['0.49', '0.48', '0.49', '0.50'] (the head is random)
epoch 0  loss 0.683
...
epoch 5  loss 0.059
After fine-tuning:
  0.96  POSITIVE  What a lovely, charming little film
  0.04  negative  The battery died within an hour, very annoying
  0.96  POSITIVE  Our waiter was kind and the dessert was excellent
  0.04  negative  I regret buying this, total rubbish"""

lesson = load_defs("06_finetune_classifier.py", ["train", "test"], {})
train_pairs, test_sentences = lesson["train"], lesson["test"]
print(len(train_pairs), "training sentences, for example:", train_pairs[0], "and", train_pairs[12])
print(len(test_sentences), "test sentences, for example:", repr(test_sentences[1]))

torch.manual_seed(0)                             # the chapter's script seeds once, here
if cached(NAMES["encoder-only"]):
    print("\npath: cached distilbert-base-uncased, the chapter's settings")
    with quiet():
        clf_tok = AutoTokenizer.from_pretrained(NAMES["encoder-only"])
        clf = AutoModelForSequenceClassification.from_pretrained(NAMES["encoder-only"], num_labels=2)
    learning_rate, epochs = LEARNING_RATE, EPOCHS
else:
    print("\npath: model not cached. RECORDED transcript from the chapter (not run here):\n")
    print(RECORDED_FINETUNE)
    print("\nthe same loop now runs on a small UNTRAINED stand-in with a word tokenizer, a larger learning rate and more epochs.")
    print("It has no pre-training, so watch whether what it learns carries over to the unseen test sentences.")
    clf_tok = WordTokenizer([w for s, _ in train_pairs for w in WordTokenizer.split(s)])
    clf = tiny_model("classifier", len(clf_tok))
    learning_rate, epochs = 1e-2, max(EPOCHS, 40)   # starting from nothing needs larger and more steps

predict = load_defs("06_finetune_classifier.py", ["predict"], {"torch": torch, "model": clf, "tok": clf_tok})["predict"]
before = predict(test_sentences).tolist()
print("parameters:", f"{count_parameters(clf):,}")
print("Before fine-tuning, P(positive):", [f"{p:.2f}" for p in before], "(the head is random)")

texts, labels = [t for t, _ in train_pairs], torch.tensor([y for _, y in train_pairs])
optimizer = torch.optim.AdamW(clf.parameters(), lr=learning_rate, weight_decay=0.01)
batch_losses, epoch_losses = [], []
for epoch in range(epochs):
    clf.train()
    order = torch.randperm(len(texts))
    total = 0.0
    for start in range(0, len(texts), 8):                                # mini-batches of 8
        chosen = order[start:start + 8]
        encoded_batch = clf_tok([texts[j] for j in chosen], padding=True, return_tensors="pt")
        result = clf(**encoded_batch, labels=labels[chosen])             # the library computes the cross-entropy
        optimizer.zero_grad()
        result.loss.backward()
        optimizer.step()
        total += result.loss.item()
        batch_losses.append(result.loss.item())
    epoch_losses.append(total / 3)
    if epoch < 6 or epoch == epochs - 1:
        print(f"epoch {epoch}  loss {total / 3:.3f}")

after = predict(test_sentences).tolist()
print("\nAfter fine-tuning:")
for sentence, p in zip(test_sentences, after):
    print(f"  {p:.2f}  {'POSITIVE' if p > 0.5 else 'negative':8s}  {sentence}")
train_accuracy = float(((predict(texts) > 0.5).long() == labels).float().mean())
print("accuracy on the 24 training sentences:", round(train_accuracy, 3))

fig, axs = plt.subplots(1, 2, figsize=(11, 3.2))
axs[0].plot(range(1, len(batch_losses) + 1), batch_losses, "o-", ms=3)
axs[0].axhline(math.log(2), color="gray", ls="--", label="ln 2: a coin flip")
axs[0].set_xlabel("training step (one mini-batch of 8)"); axs[0].set_ylabel("cross-entropy loss"); axs[0].legend(fontsize=8)
axs[0].set_title("the loss during fine-tuning", fontsize=9)
positions = np.arange(len(test_sentences))
axs[1].bar(positions - 0.2, before, width=0.4, label="before", color="tab:gray")
axs[1].bar(positions + 0.2, after, width=0.4, label="after", color="tab:blue")
axs[1].axhline(0.5, color="k", lw=0.5)
axs[1].set_xticks(positions); axs[1].set_xticklabels([" ".join(s.split()[:3]) + "…" for s in test_sentences], fontsize=7)
axs[1].set_ylabel("P(positive)"); axs[1].set_ylim(0, 1); axs[1].legend(fontsize=8)
axs[1].set_title("four test sentences the training never showed", fontsize=9)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Before training every probability sits near one half: the new head knows nothing. The loss
# starts near `ln 2`, the loss of a coin flip between two classes, and falls. On the cached path the four unseen
# sentences move to the correct side although "battery", "waiter" and "regret" never appeared with a label: the
# pretrained encoder's knowledge of English carried over. That is evidence about *these four sentences* in *one
# run*; it does not say how often the classifier is right. (On the stand-in path there is no pre-training to carry
# anything over, and the test sentences are made mostly of words the model has never seen; compare its training
# accuracy with its four test answers.)

# %% [markdown]
# ## 🔬 Can putting a sentence in a batch change its answer?
#
# The chapter's experiment, run by its own driver `pad_exp.run()`. It is offline by design: three small untrained
# DistilBERT classifiers (seeds 0, 1, 2) in 64-bit floats, a fixed word tokenizer, and the chapter's unchanged
# `predict`. Three measurements per seed for the sentence "good film":
#
# - **solo**: alone, no padding;
# - **masked**: in a batch next to a longer sentence, with the attention mask;
# - **unmasked**: the same batch with every mask entry set to 1, so the model reads the padding. This arm is the
#   **positive control**: it must show a change, or the test could not see one.
#
# **Say it aloud:** "masked delta is the absolute difference between the probability in the masked batch and the
# probability alone."
#
# **Predict first:** with the mask: exactly zero, tiny, or large? Without it?

# %%
rows = pad_exp.run()
print("path: the chapter's driver, run now (no model files needed)")
print("seed | solo_p | masked_delta | unmasked_delta")
for row in rows:
    print(f"{row['seed']} | {row['solo_p']:.6g} | {row['masked_delta']:.6g} | {row['unmasked_delta']:.6g}")
reference = ROOT / "runs" / "research" / "reference" / "ch11" / "raw.txt"
if reference.exists():
    print("\nrecorded reference (read from runs/research/reference/ch11/raw.txt):")
    print(reference.read_text().rstrip())

# %% [markdown]
# **What to notice.** With the mask the change is exactly 0 on every seed. Without it the probability moves. The
# movement is small in absolute terms because an untrained model's probabilities all sit near one half; what
# matters is that it is not zero while the masked one is. The numbers agree with the recorded reference.

# %% [markdown]
# ### The same test on the classifier you just fine-tuned
#
# Now with your own sentences and the classifier from §11.5 (the real fine-tuned DistilBERT on the cached path).
# The tokenizer makes the batch; for the unmasked arm we overwrite the mask with ones.
#
# **Predict first:** this model is trained and confident. Will reading the padding move its answer by more or by
# less than it moved the untrained models above?

# %%
SHORT = "good film"                              # <- edit me
LONG = "a much longer film review that goes on and on"   # <- edit me

clf.eval()
with torch.no_grad():
    solo_encoding = clf_tok([SHORT], padding=True, return_tensors="pt")
    pair_encoding = clf_tok([SHORT, LONG], padding=True, return_tensors="pt")
    solo_p = float(clf(**solo_encoding).logits.softmax(-1)[0, 1])
    masked_p = float(clf(**pair_encoding).logits.softmax(-1)[0, 1])
    all_ones = torch.ones_like(pair_encoding["attention_mask"])
    unmasked_p = float(clf(input_ids=pair_encoding["input_ids"], attention_mask=all_ones).logits.softmax(-1)[0, 1])
print("mask of the short sentence inside the batch:", pair_encoding["attention_mask"][0].tolist())
print(f"P(positive) alone            : {solo_p:.6f}")
print(f"P(positive) in a masked batch: {masked_p:.6f}   change {abs(masked_p - solo_p):.2e}")
print(f"P(positive), mask set to ones: {unmasked_p:.6f}   change {abs(unmasked_p - solo_p):.2e}")

fig, ax = plt.subplots(figsize=(7.5, 3))
names = [f"seed {r['seed']}\n(untrained)" for r in rows] + ["your classifier"]
masked_changes = [r["masked_delta"] for r in rows] + [abs(masked_p - solo_p)]
unmasked_changes = [r["unmasked_delta"] for r in rows] + [abs(unmasked_p - solo_p)]
floor = 1e-17                                    # a change of exactly 0 is drawn at the bottom edge
where = np.arange(len(names))
ax.bar(where - 0.2, [max(v, floor) for v in masked_changes], width=0.4, label="with the mask")
ax.bar(where + 0.2, [max(v, floor) for v in unmasked_changes], width=0.4, label="mask set to ones")
ax.set_yscale("log"); ax.set_ylim(floor, 1); ax.set_xticks(where); ax.set_xticklabels(names, fontsize=8)
ax.set_ylabel("change of P(positive)\n(log scale; bottom edge = 0)"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** With the mask the change is zero or at the level of floating-point rounding (this model
# computes in 32-bit floats, and a wider table adds its numbers in a different order). With the mask overwritten,
# the change is many orders of magnitude larger. So: yes, a batch can change a sentence's answer, **if** you drop
# the mask the tokenizer gave you. Always pass `attention_mask`.

# %% [markdown]
# ## 11.7 Will it fit? Memory = parameters × bytes per parameter
#
# A model's weights need `parameters × bytes per parameter` of memory. The number of bytes depends on the number
# format: 4 for 32-bit floats, 2 for 16-bit, 1 for 8-bit integers, one half for 4-bit.
#
# **Say it aloud:** "seven billion parameters times two bytes is fourteen billion bytes, fourteen gigabytes."
#
# **Predict first:** a 7-billion-parameter model in 16-bit floats: how many gigabytes? Will it fit on a 16 GB card
# with room to work?

# %%
PARAMETERS = 7e9                                 # <- edit me
FORMATS = {"float32": 4, "bfloat16 / float16": 2, "int8": 1, "int4": 0.5}

print(f"{'format':<20} {'bytes/param':>11} {'GB for your model':>18}")
for name, size in FORMATS.items():
    print(f"{name:<20} {size:>11} {PARAMETERS * size / 1e9:>18.2f}")

print("\nthe models loaded in this notebook, in float32:")
for label, loaded in [("translation model", mt_model), ("masked-word model", mlm), ("next-token model", lm), ("classifier", clf)]:
    n = count_parameters(loaded)
    stored = sum(p.numel() * p.element_size() for p in loaded.parameters())
    print(f"  {label:<18} {n:>12,} parameters x 4 bytes = {n * 4 / 1e6:>8.2f} MB   (PyTorch reports {stored / 1e6:.2f} MB)")

# %% [markdown]
# **What to notice.** The rule and PyTorch's own count agree. Holding the weights is the floor, not the total:
# inference also needs room for activations and the key–value cache, and training needs several times more, for
# gradients and the optimizer's two moment estimates per parameter.

# %% [markdown]
# ## Try it
#
# Four exercises. Predict, run the answer cell, then change it.
#
# 1. **Padding by hand.** Three token lists of lengths 2, 5 and 3. Write the padded `input_ids` and the
#    `attention_mask` with plain Python. Predict the shape and the number of zeros in the mask.
# 2. **The mask inside attention.** One row of scores `[1, 1, 1, 1]`. Predict the weights with masks `[1, 1, 1, 1]`,
#    `[1, 1, 0, 0]` and `[1, 0, 0, 0]`.
# 3. **Greedy versus sampling.** From the next-token distribution of §11.4 part 3, pick the next token 1,000 times
#    at temperatures 0.5, 1 and 2. Predict how often the greedy choice is drawn at each.
# 4. **Left padding.** Build the batch of the padding test with the padding on the **left**. Predict whether a
#    masked model still gives exactly the solo answer.

# %% [markdown]
# **Answer 1.** The table is as wide as the longest list; the mask has a 1 for every real token.

# %%
token_lists = [[7, 8], [9, 10, 11, 12, 13], [14, 15, 16]]
PAD = 0
width = max(len(row) for row in token_lists)
padded = [row + [PAD] * (width - len(row)) for row in token_lists]
mask = [[1] * len(row) + [0] * (width - len(row)) for row in token_lists]
for ids, m in zip(padded, mask):
    print("input_ids", ids, "  attention_mask", m)
print("shape:", (len(padded), width), "  zeros in the mask:", sum(row.count(0) for row in mask),
      "= cells", len(padded) * width, "- real tokens", sum(len(row) for row in token_lists))

# %% [markdown]
# **Answer 2.** Equal scores share the weight equally among the keys that are allowed. With one key left it gets
# everything.

# %%
for allowed in [[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]]:
    row = [s if m else -math.inf for s, m in zip([1.0, 1.0, 1.0, 1.0], allowed)]
    print("mask", allowed, "-> weights", [round(w, 3) for w in softmax_list(row)])

# %% [markdown]
# **Answer 3.** Dividing the logits by a temperature below 1 sharpens the distribution, so the greedy token is
# drawn more often; above 1 flattens it. `torch.multinomial` draws token ids with the given probabilities.

# %%
last_logits = output.logits[0, -1]
greedy_id = int(last_logits.argmax())
generator = torch.Generator().manual_seed(0)
for temperature in [0.5, 1.0, 2.0]:
    probabilities = (last_logits / temperature).softmax(-1)
    draws = torch.multinomial(probabilities, 1000, replacement=True, generator=generator)
    print(f"temperature {temperature}: P(greedy token {lm_tok.decode(greedy_id)!r}) = {float(probabilities[greedy_id]):.3f};"
          f" drawn {int((draws == greedy_id).sum())} times in 1000; distinct tokens drawn: {len(set(draws.tolist()))}")

# %% [markdown]
# **Answer 4.** Padding on the left moves the real tokens to later **positions**, and this model adds a learned
# vector for each position. The mask still hides the padding, yet the real tokens now carry different position
# vectors, so the answer changes. The chapter's experiment is about right padding only, and says so.

# %%
torch.manual_seed(0)
probe = transformers.DistilBertForSequenceClassification(transformers.DistilBertConfig(
    vocab_size=8, max_position_embeddings=32, n_layers=2, n_heads=2, dim=16, hidden_dim=32, dropout=0,
    attention_dropout=0, seq_classif_dropout=0, num_labels=2)).double().eval()
solo_ids = torch.tensor([[1, 2, 3]])                               # leading token, "good", "film"
right_ids = torch.tensor([[1, 2, 3, 0, 0, 0]]); right_mask = torch.tensor([[1, 1, 1, 0, 0, 0]])
left_ids = torch.tensor([[0, 0, 0, 1, 2, 3]]); left_mask = torch.tensor([[0, 0, 0, 1, 1, 1]])
with torch.no_grad():
    p_solo = float(probe(input_ids=solo_ids).logits.softmax(-1)[0, 1])
    p_right = float(probe(input_ids=right_ids, attention_mask=right_mask).logits.softmax(-1)[0, 1])
    p_left = float(probe(input_ids=left_ids, attention_mask=left_mask).logits.softmax(-1)[0, 1])
print(f"solo {p_solo:.6f}")
print(f"right padding, masked: {p_right:.6f}  change {abs(p_right - p_solo):.2e}")
print(f"left padding, masked : {p_left:.6f}  change {abs(p_left - p_solo):.2e}")
print("note: with left padding this model also reads its summary from position 0, which is now a padding token")
print(f"\ntotal run time: {time.perf_counter() - T_START:.1f} s")
