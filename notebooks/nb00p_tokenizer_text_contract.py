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
# # Notebook 0p-tokenizer-contract: a token's label is not its identity
#
# Companion to [Raw text, control identity and exact round trips](../tutorial/00_primer_tokenizer_text_contract.md).
#
# The lesson's code is `code/tokenizer_text_contract.py`. That script loads the tutorial's tokenizer, `code/08_bpe_from_scratch.py`, as its attribute `bpe`, and its `main()` prints the lesson's checked examples. This notebook **imports** the script (nothing is copied), so `tc.main()` is the lesson's run and `tc.bpe.BPETokenizer` is the very tokenizer the lesson describes.
#
# Like the lesson's script, the notebook reads two private tables of the tokenizer (`_id_to_symbol`, whose entries have a `text` payload and an `end` flag) only to *show* identities. They are a teaching view, not a public interface.
#
# **What you can tinker with**
# - the raw text that is encoded and decoded, and the words and counts the tokenizer is trained on
# - the merge budget (how many BPE merges are learned)
# - the list of IDs handed to `decode`, and whether controls are skipped
# - the explicit alphabet (to leave a character uncovered on purpose)
# - your own marker-rich word and whitespace character in the lesson's boundary-case experiment
#
# Every value you can change is marked `# <- edit me`. Change it and re-run that cell (`Shift+Enter`).
#
# **Run time:** about two seconds on a laptop CPU. Nothing is written to disk; the procedure has no randomness, so every run prints the same values.
#
# **How to use each step.** Before each code cell: what the cell does in plain words, a **Say it aloud** line, and a **Predict first** prompt. After the cell, **What to notice**.

# %% [markdown]
# ## Step 0: import the lesson's script and run its checks
#
# `import tokenizer_text_contract as tc` runs the file once. `tc.bpe` is the tokenizer module it loaded; `tc.main()` prints the lesson's examples and asserts the answers to its practice questions. The cell runs `main()`, then compares what it printed with the transcript the lesson cites (`runs/bpe_identity_fix/supplement_examples.txt`, read only).
#
# The helper `show(t, ids)` is used in every later section. For each ID it prints four things:
#
# - **label**: the printable description (`t.id_to_token[i]`);
# - **kind**: `control` (pad, beginning, end, unknown), `boundary` (the end-of-word mark that BPE appends), or `data` (characters of the text);
# - **payload**: the exact characters this token gives back when decoded;
# - **end flag**: whether the token carries an end-of-word boundary.
#
# **Say it aloud:** "token ID seven has the label a, kind data, payload a, end flag false."
#
# **Predict first:** the lesson says its script's output is byte-identical to the saved transcript. Will the comparison print `True`?

# %%
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "../code")           # the lesson's script lives here

import contextlib
import io
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import tokenizer_text_contract as tc    # the lesson's script; tc.bpe is code/08_bpe_from_scratch.py
# %matplotlib inline

bpe = tc.bpe
REPO = Path("..").resolve()


def kind_of(t, i):
    """'control', 'boundary' or 'data' for token ID i of tokenizer t."""
    symbol = t._id_to_symbol[i]
    if symbol is None:
        return "control"
    return "boundary" if symbol.text == "" and symbol.end else "data"


def show(t, ids, title=None):
    """Print one row per token ID: its label, kind, payload and end flag."""
    if title:
        print(title)
    print(f"  {'ID':>3}  {'label':<12} {'kind':<9} {'payload':<12} end flag")
    for i in ids:
        symbol = t._id_to_symbol[i]
        payload = "(none)" if symbol is None else repr(symbol.text)
        flag = "-" if symbol is None else str(symbol.end)
        print(f"  {i:>3}  {t.id_to_token[i]!r:<12} {kind_of(t, i):<9} {payload:<12} {flag}")


out = io.StringIO()
with contextlib.redirect_stdout(out):
    tc.main()
printed = out.getvalue()
print(printed)
saved = (REPO / "runs" / "bpe_identity_fix" / "supplement_examples.txt").read_text(encoding="utf-8")
print("identical to runs/bpe_identity_fix/supplement_examples.txt:", printed == saved, f"({len(printed.splitlines())} lines)")

# %% [markdown]
# **What to notice.** The comparison is `True`. The first six lines are the output block the lesson shows in T.5; the rest are the traces and practice answers the lesson discusses. The last line, `changed-input solutions: checked`, is printed only if every `assert` in the script passed. The sections below rebuild each of these lines slowly.

# %% [markdown]
# ## 1. T.1: the characters you receive are data
#
# Vocabulary first, in the lesson's words. **Raw text** is the string handed to the tokenizer. A **token ID** is an integer naming one entry of the fitted tokenizer. A **data token** stands for characters of the text. A **control token** directs the program around the text: pad (fill unused positions), beginning, end, unknown. A **display label** is a printable description of an entry.
#
# The cell trains a tokenizer on a few words and prints the whole vocabulary with `show`, then encodes a text you can edit.
#
# `train_from_counts(counts, n_merges)` takes a dictionary from word to how often it occurs, and the number of BPE merges to learn. A **merge** joins two neighbouring symbols that occur together often into one new symbol (Chapter 14.2).
#
# **Say it aloud:** `t.encode("low")` is "encode low": text in, list of IDs out. `t.decode(ids)` is "decode": IDs in, text out.
#
# **Predict first:** with zero merges, how many IDs does the three-letter word `low` become? (Remember the end-of-word boundary.)

# %%
counts = {"low": 5, "lower": 2}         # <- edit me: word -> how many times it occurs
n_merges = 0                            # <- edit me: try 1, 2, 3
text = "low"                            # <- edit me

t = bpe.BPETokenizer().train_from_counts(counts, n_merges)
show(t, range(len(t)), f"the whole vocabulary ({len(t)} entries):")
ids = t.encode(text)
print(f"\nencode({text!r}) = {ids}")
show(t, ids)
print(f"decode({ids}) = {t.decode(ids)!r}   equal to the input: {t.decode(ids) == text}")
print("merges learned:", t.merges)

# %% [markdown]
# **What to notice.** IDs 0 to 3 are the four controls; they exist in every tokenizer and have no payload. Then come the single characters, then one **boundary** entry whose payload is the empty string and whose end flag is `True`. The word became its letters plus that boundary: one more ID than it has letters. Decoding joins the payloads; the boundary contributes nothing, so the text comes back exactly. Raise `n_merges` and the same word becomes fewer IDs with longer payloads.

# %% [markdown]
# ## 2. T.2: the literal boundary counterexample, `a</w>b`
#
# The end-of-word boundary is *displayed* as `</w>`. Now suppose the raw text itself contains those four characters, as a document about tokenizers would. The lesson's word is `a</w>b`, trained with no merges.
#
# The cell prints the identities, then performs the **historical** decoding (the old, wrong one) step by step: join the display labels, then delete every `</w>`. Then the current decoding: join the payloads.
#
# **Say it aloud:** "symbol with text a and end flag false"; "symbol with empty text and end flag true" (the boundary).
#
# **Predict first:** the old decoder joins the labels into `a</w>b</w>` and deletes every `</w>`. What is left? Did any character map to unknown?

# %%
raw = "a</w>b"                          # <- edit me: try "x</w>" or "</w>"

t = bpe.BPETokenizer().train_from_counts({raw: 1}, 0)
ids = t.encode(raw)
show(t, ids, f"encode({raw!r}) = {ids}")

labels = [t.id_to_token[i] for i in ids]
joined_labels = "".join(labels)
historical = joined_labels.replace(bpe.EOW, "")
print("\nhistorical decoding (the bug):")
print("  step 1  display labels        :", labels)
print("  step 2  join them             :", repr(joined_labels))
print(f"  step 3  delete every {bpe.EOW!r}    :", repr(historical), " equal to the input:", historical == raw)

payloads = [t._id_to_symbol[i].text for i in ids]
print("\ncurrent decoding:")
print("  step 1  payloads              :", payloads)
print("  step 2  join them             :", repr("".join(payloads)), " equal to the input:", "".join(payloads) == raw)
print("  t.decode(ids)                 :", repr(t.decode(ids)))
print("\nunknown IDs in the encoding:", ids.count(t.unk_id), "| characters lost by the historical decoder:", len(raw) - len(historical))

# %% [markdown]
# **What to notice.** Two entries display as text containing `</w>`: the four literal characters `<`, `/`, `w`, `>` (data, end flag `False`) and the appended boundary (empty payload, end flag `True`). Deleting by *spelling* cannot tell them apart, so the old decoder removed both and lost characters, although no ID was unknown. That is the lesson's first check-yourself answer: "no unknown IDs" does not prove exact decoding. The current decoder never searches the string; it joins payloads, and the boundary's payload is empty.

# %% [markdown]
# ## 3. T.2 continued: what a merge does to payload and flag, and two data tokens with one label
#
# A merge adds two symbols: the payloads are concatenated, and the end flag is `True` if either part had it. The tokenizer's `_Symbol` type implements exactly that with `+`.
#
# The second half of the cell trains on the words `b` and `b</w>` and looks for labels that occur more than once in the vocabulary.
#
# **Say it aloud:** `Symbol("b", False) + Symbol("", True)` is "the symbol b joined with the boundary gives the symbol with text b and end flag true".
#
# **Predict first:** the merged symbol `('b', True)` displays as `b</w>`. The literal five characters `b</w>`, merged into one data symbol, also display as `b</w>`. What does each decode to?

# %%
Symbol = bpe._Symbol
left, right = Symbol("b", False), Symbol("", True)       # <- edit me
merged = left + right
print(f"{tuple(left)} + {tuple(right)} = {tuple(merged)}   label {merged.label!r}   payload {merged.text!r}")

counts = {"b": 3, "b</w>": 1}           # <- edit me
budget = 5                              # <- edit me: fewer merges and the second 'b</w>' has not been built yet
t = bpe.BPETokenizer().train_from_counts(counts, budget)
print(f"\nmerges learned ({len(t.merges)}):", t.merges)
label_counts = {}
for label in t.id_to_token:
    label_counts[label] = label_counts.get(label, 0) + 1
repeated = [label for label, n in label_counts.items() if n > 1]
print("labels that occur more than once in the vocabulary:", repeated)
for label in repeated:
    same = [i for i, entry in enumerate(t.id_to_token) if entry == label]
    show(t, same, f"IDs whose label is {label!r}:")
    for i in same:
        print(f"     decode([{i}]) = {t.decode([i])!r}")
print("\nvocab[label] can name only one of them:", {label: t.vocab[label] for label in repeated})
for word in counts:
    print(f"encode({word!r}) = {t.encode(word)} -> decode -> {t.decode(t.encode(word))!r}")

# %% [markdown]
# **What to notice.** Two different IDs print the same label. One is the letter `b` that ends a word (payload `b`, flag `True`); the other is the literal text `b</w>` (payload of five characters, flag `False`). They decode to different strings. A dictionary from label to ID (`t.vocab`) can hold only one of them, which is why the lesson says: do not reconstruct IDs by looking up printed labels, and do not treat a list of labels as a saved tokenizer. `encode` uses the full identity (payload and flag), so each word still gets its own IDs and round-trips.

# %% [markdown]
# ## 4. T.3: a control-label collision, the literal word `<pad>`
#
# Train on the literal word `<pad>` with four merges. `encode_word_trace` prints the word's symbols after each learned merge (these are display labels). The learned data symbol ends up displaying as `<pad>`, the same label as the real pad control.
#
# **Say it aloud:** "ID zero is the pad control; ID thirteen is data whose payload is the five characters less-than, p, a, d, greater-than."
#
# **Predict first:** `decode([0, 13, 9])` receives the real pad control, the literal data, and the boundary. What string comes back with the default settings?

# %%
word = "<pad>"                          # <- edit me: try "<eos>" or "<unk>"
budget = 4                              # <- edit me

t = bpe.BPETokenizer().train_from_counts({word: 1}, budget)
for line, labels in t.encode_word_trace(word):
    print(line + ":", labels)
ids = t.encode(word)
print(f"\nencode({word!r}) = {ids}")
control_id = t.vocab[word] if word in bpe.SPECIAL_TOKENS else None
print(f"t.vocab[{word!r}] = {control_id}   (the control; t.pad_id = {t.pad_id})")
show(t, ([control_id] if control_id is not None else []) + ids, "the control and the literal, side by side:")

mixed = ([t.pad_id] + ids)              # <- edit me: any list of IDs below len(t)
print(f"\ndecode({mixed})                      = {t.decode(mixed)!r}")
print(f"decode({mixed}, skip_special=False)  = {t.decode(mixed, skip_special=False)!r}")
with_controls = t.encode(word, add_special=True)
print(f"\nencode({word!r}, add_special=True) = {with_controls}")
print(f"decoded, controls skipped : {t.decode(with_controls)!r}")
print(f"decoded, controls visible : {t.decode(with_controls, skip_special=False)!r}")

# %% [markdown]
# **What to notice.** The trace and the IDs are the lesson's: control ID `0`, literal data ID `13`, boundary `9`. Default decoding skips the real pad control and keeps the literal, so the word comes back. With `skip_special=False` the control's *label* is printed too, and the string then shows the same spelling twice for two different identities. Raw `<pad>` in a document is data to preserve; it never asks the program to pad anything.
#
# The picture draws the last encoding (`add_special=True`) as boxes coloured by kind.

# %%
def draw_ids(ax, t, ids, title):
    """One box per token ID, coloured by kind, showing the ID, the label and the payload."""
    colours = {"control": "#f4a582", "data": "#92c5de", "boundary": "#d9d9d9"}
    for position, i in enumerate(ids):
        kind = kind_of(t, i)
        ax.add_patch(plt.Rectangle((position, 0), 0.94, 1, facecolor=colours[kind], edgecolor="black"))
        symbol = t._id_to_symbol[i]
        payload = "no payload" if symbol is None else "payload " + repr(symbol.text)
        ax.text(position + 0.47, 0.78, f"ID {i}", ha="center", va="center", fontsize=10, fontweight="bold")
        ax.text(position + 0.47, 0.50, f"label {t.id_to_token[i]!r}", ha="center", va="center", fontsize=9, family="monospace")
        ax.text(position + 0.47, 0.22, f"{kind}: {payload}", ha="center", va="center", fontsize=8)
    ax.set_xlim(-0.05, max(len(ids), 1)); ax.set_ylim(-0.05, 1.05); ax.axis("off"); ax.set_title(title, fontsize=10, loc="left")
    return colours


fig, axes = plt.subplots(2, 1, figsize=(11, 4.2))
colours = draw_ids(axes[0], t, with_controls, f"encode({word!r}, add_special=True) = {with_controls}: equal labels, different identities")
draw_ids(axes[1], bpe.BPETokenizer().train_from_counts({"a</w>b": 1}, 0), bpe.BPETokenizer().train_from_counts({"a</w>b": 1}, 0).encode("a</w>b"),
         "encode('a</w>b') with no merges: the literal '<', '/', 'w', '>' are data; only the last box is the boundary")
handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="black") for c in colours.values()]
fig.legend(handles, list(colours), loc="lower center", ncol=3, fontsize=9, frameon=False)
plt.tight_layout(rect=(0, 0.06, 1, 1)); plt.show()

# %% [markdown]
# **What to notice.** Colour is identity; the text inside a box is only its label. In the top row the orange boxes are controls inserted by `add_special=True`, and the blue box is the document's own characters. In the bottom row the grey box is the boundary; the four blue boxes before `b` are literal characters of the text.

# %% [markdown]
# ## 5. T.4: the reconstruction contract, $D(E(x)) = x$
#
# $x$ ("ex") is the raw text, $E$ is encode, $D$ is decode. The equation says: decode the encoding and you get back *exactly* the input string, every space and symbol included. The lesson's sufficient condition: every character of $x$, whitespace included, belongs to the fitted alphabet $A$ ("capital A").
#
# The helper `round_trip` reports the two measurements the lesson keeps apart: **exact reconstruction** (string equality) and the **unknown-ID count**. The cell runs it on the lesson's three causes of a changed string.
#
# **Say it aloud:** "D of E of x equals x": "decoding the encoding of ex gives ex".
#
# **Predict first:** a tokenizer is fitted on the single word `cd` with no explicit alphabet. Which character of the text `c d` is not in its alphabet, and what will that character decode to?

# %%
def round_trip(t, x):
    """Encode x and decode it again; return (decoded text, exact?, number of unknown IDs, number of IDs)."""
    ids = t.encode(x)
    decoded = t.decode(ids)
    return decoded, decoded == x, ids.count(t.unk_id), len(ids)


full_alphabet = sorted(set("c</w>d<eos> \t\n"))                              # the lesson's explicit alphabet
covered = bpe.BPETokenizer().train_from_counts({"c</w>d": 2, "<eos>": 1, "cd": 1}, 2, alphabet=full_alphabet)
sparse = bpe.BPETokenizer().train_from_counts({"cd": 1}, 0)                  # alphabet = just the letters seen

original = "c\t d\n"                    # <- edit me
normalized = bpe.normalize_ws(original)                                      # the caller collapses whitespace first

cases = [("full coverage, raw text", covered, original, original),
         ("intentional normalization N(x)", covered, normalized, original),
         ("missing character coverage", sparse, "c d", "c d"),
         ("literal markers, full coverage", covered, "c</w>d\t<eos>\n", "c</w>d\t<eos>\n")]
print(f"{'case':<32} {'encoded text':<18} {'decoded':<18} {'= encoded text':<15} {'= original x':<13} unknown IDs")
for name, tokenizer, encoded_text, original_text in cases:
    decoded, exact, unknown, _ = round_trip(tokenizer, encoded_text)
    print(f"{name:<32} {encoded_text!r:<18} {decoded!r:<18} {str(exact):<15} {str(decoded == original_text):<13} {unknown}")
print("\nalphabet of the sparse tokenizer:", [s.text for s in sparse._id_to_symbol if s is not None and s.text])

# %% [markdown]
# **What to notice.** Read the three causes off the table.
# - **Intentional normalization.** The caller changed the string *before* encoding. The tokenizer reconstructs what it was given ($D(E(N(x))) = N(x)$); the original tab and newline were lost earlier and cannot be recovered from the normalized string.
# - **Missing coverage.** The space is not in the sparse alphabet, so it becomes the unknown control, which decodes visibly as `<unk>`. The unknown count is 1 and equality fails: the two measurements agree here.
# - **Identity collision** was the *bug* of sections 2 and 4; with it fixed, literal markers under full coverage round-trip exactly (last row).
#
# In section 2 the two measurements disagreed for the historical decoder (zero unknown IDs, yet characters lost). That is why the lesson's metric is string equality, with the unknown count reported beside it.

# %% [markdown]
# ## 6. Merges change the segmentation, never the reconstructed text
#
# The lesson's argument: each merge replaces two neighbouring payloads by their concatenation, so the joined payloads never change. The cell trains at every merge budget from zero up, encodes the same text, and records the number of IDs and whether the round trip is exact. `truncated(k)` is not used here; each budget is a fresh fit with the same counts.
#
# **Say it aloud:** "more merges, fewer and longer tokens; the same characters."
#
# **Predict first:** as the merge budget grows, does the number of IDs for the text go up, down, or stay? Does `exact` ever become `False`?

# %%
counts = {"c</w>d": 2, "<eos>": 1, "cd": 1}             # <- edit me
alphabet = sorted(set("c</w>d<eos> \t\n"))              # <- edit me: remove "\t" to leave the tab uncovered
text = "c</w>d\t<eos>\n"                                # <- edit me
budgets = list(range(0, 15)) + [20]                     # <- edit me

rows = []
print(f"{'budget':>6} {'merges learned':>15} {'IDs':>4} {'exact':>6} {'unknown':>8}  labels of the encoding")
for budget in budgets:
    t = bpe.BPETokenizer().train_from_counts(counts, budget, alphabet=alphabet)
    decoded, exact, unknown, n_ids = round_trip(t, text)
    rows.append((budget, len(t.merges), n_ids, exact, unknown))
    print(f"{budget:>6} {len(t.merges):>15} {n_ids:>4} {str(exact):>6} {unknown:>8}  {[t.id_to_token[i] for i in t.encode(text)]}")
print("\nexact at every budget:", all(row[3] for row in rows), "| budgets at which fewer merges were learned than requested:",
      [row[0] for row in rows if row[1] < row[0]])

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.step([row[0] for row in rows], [row[2] for row in rows], where="mid", color="tab:blue", label="number of IDs for the text")
for budget, _, n_ids, exact, _ in rows:
    ax.plot(budget, n_ids, "o" if exact else "x", color="tab:green" if exact else "tab:red", markersize=9)
ax.plot([], [], "o", color="tab:green", label="round trip exact")
ax.plot([], [], "x", color="tab:red", label="round trip NOT exact")
ax.axhline(len(text), color="gray", linestyle=":", label=f"characters in the text: {len(text)}")
ax.set(xlabel="merge budget requested", ylabel="token IDs", title="More merges: fewer IDs, the same reconstructed text")
ax.set_ylim(bottom=0); ax.legend(fontsize=8); ax.grid(alpha=0.3)
plt.show()

# %% [markdown]
# **What to notice.** The count of IDs falls as merges join neighbours and then levels off: a later merge may join symbols of a training word that does not occur in this text, and once no pair is left at all, training stops before the requested budget (the last printed line lists the budgets at which that happened, as the lesson's solution 1 mentions). At zero merges there are *more* IDs than characters, because every word also gets a boundary ID. Every marker is green: the literal `</w>` and `<eos>` inside the text survive at every budget, because they are payload, not metadata.

# %% [markdown]
# ## 7. The lesson's experiment (🔬 Do): your own marker-rich word, with and without coverage
#
# The lesson asks you to choose a marker-rich word and a whitespace character, write a prediction, then fit once with full character coverage and once with that whitespace character left out of the alphabet, at several merge budgets. The metric is **exact reconstruction**; the unknown-ID count and the decoded string are reported beside it. There are no seeds: the procedure is deterministic, and what varies is the input, the alphabet and the budget.
#
# The lesson has you save your probe under `work/day0/primer_tokenizer_text_contract/code/`; this notebook only runs it in memory.
#
# **Say it aloud:** "covered: every character of the text is in the alphabet."
#
# **Predict first:** in the run *without* the whitespace character, what appears in its place in the decoded string? Does the merge budget change that?

# %%
my_word = "x</w><pad>y"                 # <- edit me: a word containing marker spellings
my_space = "\t"                         # <- edit me: one whitespace character
my_budgets = [0, 3, 30]                 # <- edit me
probe = my_word + my_space + my_word    # the text that is encoded: the word, the whitespace, the word again

results = []
print(f"probe text: {probe!r}\n")
print(f"{'alphabet':<22} {'budget':>6} {'exact':>6} {'unknown IDs':>12} {'IDs':>4}  decoded")
for name, alphabet in (("full coverage", sorted(set(probe))), (f"without {my_space!r}", sorted(set(my_word)))):
    for budget in my_budgets:
        t = bpe.BPETokenizer().train_from_counts({my_word: 1}, budget, alphabet=alphabet)
        decoded, exact, unknown, n_ids = round_trip(t, probe)
        results.append((name, budget, exact, unknown, n_ids))
        print(f"{name:<22} {budget:>6} {str(exact):>6} {unknown:>12} {n_ids:>4}  {decoded!r}")

fig, ax = plt.subplots(figsize=(7.5, 2.4))
names = list(dict.fromkeys(row[0] for row in results))
grid = np.array([[next(r[2] for r in results if r[0] == name and r[1] == b) for b in my_budgets] for name in names], dtype=float)   # (alphabets, budgets)
ax.imshow(grid, cmap=matplotlib.colors.ListedColormap(["#f4b6ae", "#b7e1b0"]), vmin=0, vmax=1, aspect="auto")   # pale red = not exact, pale green = exact
for i, name in enumerate(names):
    for j, b in enumerate(my_budgets):
        row = next(r for r in results if r[0] == name and r[1] == b)
        ax.text(j, i, f"{'exact' if row[2] else 'NOT exact'}\n{row[3]} unknown, {row[4]} IDs", ha="center", va="center", fontsize=9)
ax.set_xticks(range(len(my_budgets))); ax.set_xticklabels([f"budget {b}" for b in my_budgets])
ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
ax.set_title("Exact reconstruction by alphabet and merge budget")
plt.show()

# %% [markdown]
# **What to notice.** With full coverage every budget is exact, markers and all. Without the whitespace character, it decodes as the visible `<unk>` at every budget: the budget changes how many IDs the *words* take, not whether an uncovered character is known. The lesson's falsification test is the top row: a covered character disappearing at any budget would refute the payload-preservation claim. And its caveat: nothing here says that more merges make a better language model.

# %% [markdown]
# ## Try it
#
# These are the lesson's independent-practice questions (T.5). Predict each on paper, then run the answer cell. Each answer cell computes the answer; the lesson's script asserts the same answers.
#
# ### Try it 1 (lesson's question 2): inserted controls beside a literal `<eos>`
# For the tokenizer fitted on `{'c</w>d': 2, '<eos>': 1, 'cd': 1}` with full coverage, predict `decode(encode('<eos>', add_special=True))` with `skip_special=True` and with `skip_special=False`.

# %%
alphabet = sorted(set("c</w>d<eos> \t\n"))
t = bpe.BPETokenizer().train_from_counts({"c</w>d": 2, "<eos>": 1, "cd": 1}, 20, alphabet=alphabet)   # <- edit me: the budget
ids = t.encode("<eos>", add_special=True)
show(t, ids, f"encode('<eos>', add_special=True) = {ids}")
print("skip_special=True  ->", repr(t.decode(ids)))
print("skip_special=False ->", repr(t.decode(ids, skip_special=False)))

# %% [markdown]
# **Worked answer.** The first and last IDs are the inserted beginning and end *controls*; what lies between them is data whose payload is the document's literal characters. Default decoding drops the controls and returns the literal `<eos>`. Keeping controls prints their labels too, so the end spelling appears twice: once from data, once from the control. Equal spellings, different identities.
#
# ### Try it 2 (lesson's question 3): an unseen character
# Fit only `{'cd': 1}` with no explicit alphabet. Predict `decode(encode('c d'))` and `decode(encode('z'))`.

# %%
sparse = bpe.BPETokenizer().train_from_counts({"cd": 1}, 0)
for x in ("c d", "z", "dc"):            # <- edit me
    decoded, exact, unknown, n_ids = round_trip(sparse, x)
    print(f"{x!r:<6} -> IDs {sparse.encode(x)} -> {decoded!r:<10} exact: {exact}   unknown IDs: {unknown}")

# %% [markdown]
# **Worked answer.** The alphabet holds only `c` and `d`. The space and the `z` are absent, so each becomes the unknown control and decodes as `<unk>`. The text `dc` was never seen as a word, yet it round-trips: a *covered unseen combination* is fine, an *unseen character* is not. That is the lesson's "ready for the next step" distinction.
#
# ### Try it 3 (lesson's question 5): empty text
# Predict `encode('')` and `encode('', add_special=True)`, and what each decodes to. Does an empty decoded string prove no controls were present?

# %%
for add_special in (False, True):
    ids = t.encode("", add_special=add_special)
    print(f"encode('', add_special={add_special}) = {ids} -> decode: {t.decode(ids)!r} -> with controls visible: {t.decode(ids, skip_special=False)!r}")

# %% [markdown]
# **Worked answer.** Without inserted controls there are no IDs at all. With them there are two, the beginning and end controls, and default decoding still returns the empty string. So an empty result does not prove the controls were absent; `skip_special=False` makes them visible.
#
# ### Try it 4: find the collision yourself
# Using section 3's idea: pick a word and a budget so that the vocabulary contains the *control* label `<bos>` twice. Predict which ID `t.vocab['<bos>']` names.

# %%
word, budget = "<bos>", 4               # <- edit me
t2 = bpe.BPETokenizer().train_from_counts({word: 1}, budget)
same = [i for i, label in enumerate(t2.id_to_token) if label == word]
show(t2, same, f"IDs whose label is {word!r}:")
print(f"t2.vocab[{word!r}] = {t2.vocab[word]}   t2.bos_id = {t2.bos_id}   encode({word!r}) = {t2.encode(word)}")
print("round trip of the literal word exact:", round_trip(t2, word)[1])

# %% [markdown]
# **Worked answer.** After enough merges the five literal characters become one data symbol whose label equals the control's. `vocab[...]` names the control (the lower ID); the literal is reached only through `encode`. With a smaller budget the literal has not been fully merged yet and the label occurs once. Either way the literal word round-trips, because encoding and decoding use identities, not labels.
