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
# # Notebook 60: Testing ML code, one assertion at a time
#
# Companion to [Chapter 60: Testing ML code](../tutorial/60_testing_ml_code.md).
# The code comes from the chapter: the test suite in `code/evals/tests_examples/` (run here for real, by pytest,
# started from Python), `code/evals/shrink_demo.py` (the deliberately false property), `code/evals/mutation_ch60.py`
# (the deliberate defect), `code/evals/train_checks.py` (the training smoke test) and the attention function those
# tests examine, `scaled_dot_product_attention` in `code/transformer.py`. Nothing is copied; the small test files
# this notebook *writes* go to a scratch folder made by `tempfile`, printed as `$TMP`.
#
# **Which path runs:** everything here is the real thing on the CPU. No model is downloaded (`HF_HUB_OFFLINE=1` is
# set in the first cell), no server is started, no GPU is used. The only recorded evidence that is read (never
# written) is `runs/60/training.json`, `runs/60/shrink.txt` and `runs/60/mutation.txt`, to compare with what this
# notebook computes.
#
# **What you can tinker with** (look for `# <- edit me`)
# - the function under test and its expected answers in the first test file (`N`, `BLOCK`, the test cases)
# - the planted bug in the failing test, and which pytest flags print its report
# - the three token vectors of the attention example, and which token gets disturbed
# - the strategy (the description of inputs) and the claim of the property-based test
# - the list of mutants and the list of tests in the mutation table
# - the seed and the number of steps of the training smoke test
#
# **Run time:** about 15 seconds (most of it is pytest starting four times).
#
# **How to read this notebook.** Before each code cell a text cell says what the cell does, gives a *Say it aloud*
# line and a *Predict first* prompt. Write your prediction down, then run the cell. After it, *What to notice*
# points at the result. The remarks describe the default values.
#
# **Four words used all the way through.**
# - A **test** is a small program that runs some code on an input it chose and then checks the result.
# - The **oracle** is the rule that decides whether the result is acceptable. It must come from somewhere *other*
#   than the code being tested (arithmetic you did by hand, a mathematical identity, a specification).
# - An **assertion** is the line that applies the oracle: `assert something_true`. If the thing is false, Python
#   raises an `AssertionError` and the test **fails**.
# - **pytest** is the program that finds test functions, runs each one, and reports which passed and which failed.

# %% [markdown]
# ## 0. Setup
#
# This cell imports the chapter's code and makes the scratch folder. Three details, spelled out:
#
# - `sys.path` is the list of folders Python searches when it sees `import something`. The chapter's scripts live
#   in `code/` and `code/evals/`, so both folders are put at the front of that list.
# - `tempfile.mkdtemp()` asks the operating system for a new, empty folder with a random name. Its real path is
#   different on every run, so every printout replaces it with the fixed text `$TMP`.
# - `run_pytest(...)` starts pytest as a **child process** with `subprocess.run`, exactly as if you had typed
#   `python -m pytest ...` in a terminal inside `$TMP`, and returns the **exit code**: the small whole number a
#   program hands back when it ends. `-p no:cacheprovider` tells pytest not to leave a `.pytest_cache` folder and
#   `--color=no` asks for plain text without colour codes.
#   The elapsed time pytest prints ("in 0.03s") changes from run to run, so it is shown as `in <time>`.
#
# **Say it aloud:** "`subprocess.run([python, '-m', 'pytest', file])` starts pytest on that file and waits for it
# to finish; `returncode` is its exit code."
#
# **Predict first:** the scratch folder has just been made. How many files are in it?

# %%
import math
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"                 # never reach for the network
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"        # child processes leave no __pycache__ behind

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, ".")
from nbhelpers import CODE

sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "evals"))

from transformer import make_causal_mask
from transformer import scaled_dot_product_attention as attention

# %matplotlib inline
torch.manual_seed(0)
torch.set_printoptions(precision=3, sci_mode=False)
ROOT = CODE.parent
TMP = Path(tempfile.mkdtemp(prefix="nb60_"))
os.environ["HYPOTHESIS_STORAGE_DIRECTORY"] = str(TMP / "hypothesis")   # Hypothesis keeps its caches in $TMP too
CHILD_ENV = {k: v for k, v in os.environ.items() if k not in ("FORCE_COLOR", "CLICOLOR_FORCE", "PY_COLORS")}


def clean(text):
    """Make output repeatable: hide the random folder name, the repository's location and the stopwatch."""
    text = text.replace(str(TMP), "$TMP").replace(str(ROOT) + os.sep, "")
    return re.sub(r"in \d+\.\d+s", "in <time>", text)


def write(name, source):
    """Write a small Python file into the scratch folder and show it with line numbers."""
    path = TMP / name
    path.write_text(textwrap.dedent(source).lstrip())
    print(f"--- $TMP/{name} ---")
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        print(f"{number:2d} | {line}")
    return path


def run_pytest(*args, show=True):
    """Run `python -m pytest <args>` inside $TMP. Returns (exit code, cleaned output)."""
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--color=no", *map(str, args)]
    done = subprocess.run(command, cwd=TMP, capture_output=True, text=True, env=CHILD_ENV)
    output = clean(done.stdout + done.stderr)
    if show:
        print("$ python -m pytest -p no:cacheprovider --color=no", clean(" ".join(map(str, args))))
        print(output.rstrip())
        print(f"[exit code {done.returncode}]")
    return done.returncode, output


print("scratch folder: $TMP   files in it:", len(list(TMP.iterdir())))
print("code under test comes from:", (CODE / "transformer.py").relative_to(ROOT), "and", (CODE / "evals").relative_to(ROOT))

# %% [markdown]
# **What to notice.** The folder is empty: zero files. Everything this notebook creates lands there, and the last
# cell deletes it. The repository itself is only read.

# %% [markdown]
# ## 1. The smallest possible test: one `assert`, no pytest yet
#
# Take the fact the chapter's property test is built on. A language model learns "given these tokens, predict the
# next one". From a list of `N` tokens, a training **window** of `BLOCK` input tokens also needs one more token
# after it, to be the target of the last input. So the number of places a window can start is `N - BLOCK`, not
# `N - BLOCK + 1`.
#
# The cell writes that as a function, then checks it the way every test does, in three steps:
# **arrange** (choose the input), **act** (call the code), **assert** (compare with the oracle).
# Here the oracle is a count done by hand: with tokens `[10, 11, 12, 13, 14]` and windows of 3, the windows are
# `[10, 11, 12] -> target ends at 13` and `[11, 12, 13] -> target ends at 14`. That is 2.
#
# **Say it aloud:** "`assert count == 2` means: if `count` is 2, do nothing and carry on; if it is anything else,
# stop with an `AssertionError`."
#
# **Predict first:** the second half of the cell asserts something false on purpose and catches the error. What
# text will the error carry?

# %%
N = 5            # <- edit me: how many tokens there are
BLOCK = 3        # <- edit me: how many input tokens one window holds


def count_windows(n, block):
    """Number of start positions for a window of `block` inputs that still has a next-token target."""
    return max(0, n - block)


tokens = list(range(10, 10 + N))                                   # arrange
count = count_windows(len(tokens), BLOCK)                          # act
by_hand = [(tokens[i:i + BLOCK], tokens[i + 1:i + BLOCK + 1])      # the oracle: list every window explicitly
           for i in range(len(tokens)) if i + BLOCK + 1 <= len(tokens)]
for inputs, targets in by_hand:
    print("inputs", inputs, "-> targets", targets)
print("count_windows says", count, "| listing them by hand gives", len(by_hand))
assert count == len(by_hand)                                       # assert
print("assertion held: nothing happened, which is what a pass looks like\n")

try:
    assert count == len(by_hand) + 1, "an input window needs one additional target token"
except AssertionError as error:
    print("AssertionError caught. Its message:", error)

# %% [markdown]
# **What to notice.** A passing assertion is silent. A failing one raises `AssertionError`, and the text after the
# comma becomes the message. Notice also that the oracle (`by_hand`) did not call `count_windows`: it listed the
# windows by slicing. A test whose "expected" value is computed by the same code it checks can never fail, and so
# it tells you nothing. The chapter calls that a **circular** assertion.

# %% [markdown]
# ## 2. The same check as a pytest file
#
# pytest's rules for finding tests are short: it opens files named `test_*.py`, and inside them runs every function
# whose name starts with `test_`. A test function takes no arguments here and returns nothing; it passes if it
# finishes without raising.
#
# The cell writes two files into `$TMP`: `windows.py` (the code under test) and `test_windows.py` (three tests),
# then runs pytest on the test file. `-q` means "quiet": one character per test instead of one line.
#
# **Say it aloud:** "pytest collected three tests, ran them, and printed one dot for each pass."
#
# **Predict first:** how many dots, and what exit code?

# %%
write("windows.py", '''
    def count_windows(n, block):
        """Start positions for a window of `block` inputs that still has a next-token target."""
        return max(0, n - block)
''')
print()
write("test_windows.py", '''
    from windows import count_windows

    def test_five_tokens_block_three():
        assert count_windows(5, 3) == 2          # <- edit me: (n, block) and the hand-counted answer

    def test_exact_fit_has_no_target():
        assert count_windows(3, 3) == 0          # three tokens, block three: no token left to be the target

    def test_too_short_is_zero_not_negative():
        assert count_windows(2, 4) == 0
''')
print()
code_pass, out_pass = run_pytest("-q", "test_windows.py")

# %% [markdown]
# **What to notice.** Three dots, then `[100%]`, then `3 passed`. The exit code is 0. That number is how *other
# programs* learn the result: a continuous-integration service, a `make` rule or a Git hook does not read the
# dots, it reads the exit code. Zero means "every collected test passed".

# %% [markdown]
# ## 3. A failing test, and how to read its report
#
# Now the bug the chapter plants in `shrink_demo.py` is planted here: a second implementation that forgets the
# target token and returns `n - block + 1`. The test file is otherwise the same three tests.
#
# **Say it aloud:** "An `F` in the row of dots is a failed test. Below it, pytest prints one report per failure."
#
# **Predict first:** work out `n - block + 1` for the three test cases `(5, 3)`, `(3, 3)`, `(2, 4)` and compare
# with the expected `2`, `0`, `0`. Which tests fail? What will the line of dots and `F`s look like?

# %%
write("windows_buggy.py", '''
    def count_windows(n, block):
        return max(0, n - block + 1)             # <- edit me: the planted bug (the "+ 1" forgets the target)
''')
print()
write("test_windows_buggy.py", '''
    from windows_buggy import count_windows

    def test_five_tokens_block_three():
        assert count_windows(5, 3) == 2

    def test_exact_fit_has_no_target():
        assert count_windows(3, 3) == 0

    def test_too_short_is_zero_not_negative():
        assert count_windows(2, 4) == 0
''')
print()
code_fail, out_fail = run_pytest("-q", "test_windows_buggy.py")

# %% [markdown]
# **What to notice.** Read the report in this order; the next cell labels each kind of line for you.
#
# 1. **The progress line** `FF.`: first test failed, second failed, third passed. The third passes *with the bug
#    present*, because `max(0, 2 - 4 + 1)` is `max(0, -1)`, which is 0 either way. A test can pass for a reason
#    that has nothing to do with the code being right.
# 2. **`___ test_name ___`**: the start of one failure's report.
# 3. **The line starting with `>`**: the exact line of the test that raised.
# 4. **The lines starting with `E`**: the error. pytest rewrites `assert` so that it can show the two sides:
#    `assert 3 == 2` is "the left side was 3, the right side was 2". The `where 3 = count_windows(5, 3)` line says
#    where the 3 came from. Left is what the code produced; right is what the oracle wanted.
# 5. **`file.py:LINE: AssertionError`**: the file and line number, in the form editors turn into a link.
# 6. **`short test summary info`**: one line per failure. Read this first when there are many.
# 7. **The last line** counts failures and passes. The exit code is 1.

# %%
def label(line):
    """Name the role of one line of a pytest failure report."""
    if re.fullmatch(r"[.FEsx]+\s+\[\s*\d+%\]", line.strip()):
        return "progress: . pass, F fail"
    if line.startswith("=") and "FAILURES" in line:
        return "start of the failure reports"
    if line.startswith("_"):
        return "which test this report is about"
    if line.startswith(">"):
        return "the line that raised"
    if line.startswith("E "):
        return "the error: left = got, right = wanted"
    if re.match(r"\S+\.py:\d+: ", line):
        return "file:line: kind of error"
    if line.startswith("FAILED"):
        return "summary: one line per failure"
    if re.match(r"\d+ (failed|passed)", line):
        return "totals"
    return ""


for line in out_fail.splitlines():
    print(f"{label(line):40s}| {line}")

failed_names = re.findall(r"^FAILED \S+::(\w+)", out_fail, flags=re.M)
print("\nfailed tests, read from the summary lines:", failed_names)
print("left and right sides, read from the E lines:", re.findall(r"^E\s+assert (\d+) == (\d+)", out_fail, flags=re.M))

# %% [markdown]
# ## 4. Exit codes: what a calling program sees
#
# The cell runs pytest three more times, silently, and collects only the exit codes: the passing file, the failing
# file, and a file with no test functions in it at all.
#
# **Say it aloud:** "Exit code zero: all passed. One: at least one test failed. Five: no tests were collected."
#
# **Predict first:** a file that contains no tests cannot fail. Does pytest report it as success (0)?

# %%
write("test_empty.py", '''
    # A file pytest will open (its name starts with test_) but that defines no test function.
    VALUE = 1
''')
print()
codes = {"3 passing tests": run_pytest("-q", "test_windows.py", show=False)[0],
         "2 failing, 1 passing": run_pytest("-q", "test_windows_buggy.py", show=False)[0],
         "no tests in the file": run_pytest("-q", "test_empty.py", show=False)[0],
         "stop at the first failure (-x)": run_pytest("-q", "-x", "test_windows_buggy.py", show=False)[0]}
for what, code in codes.items():
    print(f"exit code {code}   {what}")
print("\nlast line with -x:", run_pytest("-q", "-x", "test_windows_buggy.py", show=False)[1].strip().splitlines()[-1])

# %% [markdown]
# **What to notice.** "No tests collected" is its own exit code, 5, and it is **not** success. That protects you
# from the commonest silent mistake: a mistyped path or a renamed file, after which a suite "passes" because it
# ran nothing. `-x` ("exit first") stops at the first failure, so the totals line reports one failure instead of
# two: useful when the first failure is the cause of the rest.

# %% [markdown]
# ## 5. Run the chapter's real suite from Python
#
# The chapter's own tests are in `code/evals/tests_examples/`: five files grouped by the contract they check.
# The cell runs all of them with pytest (still as a child process, still on the CPU) and asks for a machine-readable
# report with `--junitxml=FILE`, a standard XML format with one `<testcase>` element per test. The XML goes to
# `$TMP`; the cell reads it back and counts tests per file.
#
# **Say it aloud:** "`--junitxml` writes one record per test, so a program can count passes and failures without
# parsing dots."
#
# **Predict first:** the chapter's §60.5 receipt says how many tests this folder holds. Find the number in the
# lesson before you run the cell.

# %%
suite = CODE / "evals" / "tests_examples"
report = TMP / "suite.xml"
suite_code, suite_out = run_pytest("-q", suite, f"--junitxml={report}")

cases = ET.parse(report).getroot().iter("testcase")
per_file, not_passed = {}, 0
for case in cases:
    name = case.get("classname").split(".")[-1]
    per_file[name] = per_file.get(name, 0) + 1
    not_passed += len(case)                        # a passing test has no child elements (failure/skipped/error)
total = sum(per_file.values())
print()
for name, n in per_file.items():
    print(f"{name:22s} {n:2d} tests")
print(f"{'total':22s} {total:2d} tests, {not_passed} not passed, exit code {suite_code}")

fig, ax = plt.subplots(figsize=(6.4, 2.8))
names = list(per_file)
ax.barh(names, [per_file[n] for n in names], color="#4878a8")
for i, n in enumerate(names):
    ax.text(per_file[n] + 0.1, i, str(per_file[n]), va="center")
ax.invert_yaxis()
ax.set_xlabel("number of tests pytest ran")
ax.set_title(f"code/evals/tests_examples: {total} tests, exit code {suite_code}", fontsize=10)
ax.set_xlim(0, max(per_file.values()) + 1.5)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The total printed above is the same count as the lesson's `runs/60/pytest-final` receipt for
# this folder ("31 passed" in §60.5), now produced on your machine. A count larger than the number of `def test_`
# lines in a file is normal: `@pytest.mark.parametrize` runs one function several times with different arguments,
# and each run is counted as its own test. The rest of this notebook takes three of these tests apart by hand.

# %% [markdown]
# ## 6. A unit test, taken apart: "a token must not see the future"
#
# `test_models.py` checks causal attention. Attention produces, for each token (a row), a set of weights over all
# tokens (the columns) that add up to 1. The **causal mask** forbids a token from putting weight on tokens that
# come after it. In the weight matrix that means: everything **above the diagonal is exactly zero**.
#
# The cell calls the real function on three small token vectors twice: with the mask and without it.
# The tensor has shape `(B, H, T, D)`: batch 1, heads 1, `T = 3` tokens, `D = 2` numbers per token.
#
# **Say it aloud:** "`w.triu(1)` keeps the part of `w` strictly above the diagonal and zeroes the rest;
# `count_nonzero` of that must be zero."
#
# **Predict first:** in the masked matrix, what is row 0 (the first token's weights)? It may only look at itself.

# %%
x = torch.tensor([[[[1.0, 0.0],
                    [0.0, 1.0],
                    [2.0, 3.0]]]])                                # <- edit me: three token vectors, shape (1, 1, 3, 2)
T = x.shape[2]
out_masked, w_masked = attention(x, x, x, make_causal_mask(T))
out_open, w_open = attention(x, x, x, None)

print("mask (True = may look):\n", make_causal_mask(T)[0, 0].int())
print("\nweights WITH the causal mask:\n", w_masked[0, 0])
print("\nweights WITHOUT a mask:\n", w_open[0, 0])
print("\nrow sums with mask:", w_masked.sum(-1).flatten().tolist())
print("non-zero entries above the diagonal: with mask", int(torch.count_nonzero(w_masked.triu(1))),
      "| without", int(torch.count_nonzero(w_open.triu(1))))

fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))
for ax, w, title in ((axes[0], w_masked, "with causal mask"), (axes[1], w_open, "without a mask")):
    grid = w[0, 0].numpy()
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=1)
    for i in range(T):
        for j in range(T):
            ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center",
                    color="white" if grid[i, j] > 0.5 else "black")
    ax.set_xticks(range(T)); ax.set_yticks(range(T))
    ax.set_xlabel("token looked at (column)"); ax.set_ylabel("token asking (row)")
    ax.set_title(title, fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** With the mask, row 0 is `[1, 0, 0]`: the first token can only look at itself, so all its
# weight is there. Without the mask the first two rows put most of their weight on the last column, a token from
# their future. Both matrices have rows that sum to 1, so "rows sum to 1" alone cannot tell them apart. Keep that
# in mind for section 8.

# %% [markdown]
# ### The stronger oracle: disturb the future and check the past did not move
#
# Looking at the weights is one check. The test in the chapter adds a second one that does not look inside at all.
# It is a **metamorphic** test: instead of knowing the right output, you know how the output must *relate* to the
# output for a changed input. Here: change the last token only; the outputs for the earlier tokens must be
# **identical**, because they are not allowed to depend on it.
#
# **Say it aloud:** "Add ten to token two. Outputs zero and one must not change."
#
# **Predict first:** without the mask, will outputs 0 and 1 change a little or a lot?

# %%
DISTURB = 2                                        # <- edit me: which token to change (0, 1 or 2)
changed = x.clone()
changed[:, :, DISTURB] += 10

for name, mask in (("with causal mask", make_causal_mask(T)), ("without a mask", None)):
    before, _ = attention(x, x, x, mask)
    after, _ = attention(changed, changed, changed, mask)
    moved = (after - before)[0, 0, :DISTURB].abs().max().item() if DISTURB else 0.0
    print(f"{name:17s}: largest change in the outputs before token {DISTURB} = {moved:.6f}")
    try:
        torch.testing.assert_close(before[:, :, :DISTURB], after[:, :, :DISTURB], atol=1e-6, rtol=1e-5)
        print(f"{'':17s}  assert_close: PASS")
    except AssertionError as error:
        print(f"{'':17s}  assert_close: FAIL ->", str(error).splitlines()[0])

# %% [markdown]
# **What to notice.** With the mask the earlier outputs move by exactly zero. Without it they move by several
# units: the future leaked into the past. `torch.testing.assert_close(a, b, atol=..., rtol=...)` is the assertion
# for floating-point tensors: it passes when every entry satisfies `|a - b| <= atol + rtol * |b|` (`atol` is an
# absolute allowance, `rtol` a relative one). Plain `==` on floats is usually too strict; the chapter calls the
# choice of tolerance "a policy, not a ritual".

# %% [markdown]
# ## 7. Property-based testing: let a tool search for the counterexample
#
# An example test checks the inputs you thought of. A **property-based test** states a claim about a whole family
# of inputs and lets a library, **Hypothesis**, generate members of the family and look for one that breaks the
# claim. Two new words:
#
# - a **strategy** describes the family: `st.lists(st.integers(0, 9), min_size=1, max_size=8)` is "lists of one to
#   eight whole numbers, each from 0 to 9";
# - **shrinking**: when Hypothesis finds a failing input, it keeps trying simpler versions of it and reports the
#   simplest one that still fails.
#
# The chapter's `shrink_demo.py` holds a deliberately false claim, the same "+ 1" mistake as in section 3. The
# cell imports that file and calls its test function directly (a function decorated with `@given` can be called
# like any other; it then runs once per generated input).
#
# **Say it aloud:** "Given any list from the strategy, the claim must hold. Hypothesis reports the smallest list
# for which it does not."
#
# **Predict first:** with `block = 1`, what is the shortest list for which `len - 1` and `len - 1 + 1` differ after
# `max(0, ...)`? That is what shrinking should arrive at.

# %%
import shrink_demo

try:
    shrink_demo.wrong_window_count()
    print("no counterexample found")
except AssertionError as error:
    print("AssertionError:", error)
    for note in getattr(error, "__notes__", []):
        print(note)

recorded = (ROOT / "runs" / "60" / "shrink.txt").read_text().rstrip().splitlines()[-4:]
print("\nthe lesson's recorded receipt (runs/60/shrink.txt, last 4 lines):")
print("\n".join(recorded))

# %% [markdown]
# **What to notice.** The report names a concrete input, `tokens=[0]`: a single token. With a block of one it
# supplies an input and no target, so the true count is 0 while the wrong formula says 1. Hypothesis did not
# report the first failing list it met; it shrank it to the shortest list holding the smallest number. The live
# output and the lesson's recorded receipt name the same case.

# %% [markdown]
# ### What did Hypothesis actually try?
#
# To see the search, the cell writes its own property with the **correct** claim and makes the test function
# write down every input it is given. The settings match the lesson's: a fixed number of examples,
# `derandomize=True` (the same inputs on every run) and `database=None` (do not save examples to disk).
#
# The claim is checked against the lesson's real loader, not a formula of our own: `shards(folder, (n,), block)`
# from `tests_examples/support.py` writes `n` tokens to a file in `$TMP` and opens them with `ShardLoader`, whose
# `cumulative[-1]` is the number of legal window starts it found.
#
# **Say it aloud:** "For every block length and every positive surplus, the loader finds exactly `surplus` window
# starts."
#
# **Predict first:** the strategy generates `block` and `extra` separately and builds `n = block + extra`. Why not
# generate `n` and `block` and throw away the pairs where `n <= block`?

# %%
from hypothesis import given, settings
from hypothesis import strategies as st
from tests_examples.support import shards

MAX_EXAMPLES = 40                                  # <- edit me: how many inputs Hypothesis generates
tried = []


@settings(max_examples=MAX_EXAMPLES, derandomize=True, database=None, deadline=None)
@given(st.integers(1, 8), st.integers(1, 8))       # <- edit me: the ranges of block and extra
def loader_window_count(block, extra):
    n = block + extra
    loader = shards(TMP / f"shard_{block}_{extra}", (n,), block=block)
    tried.append((block, extra))
    assert int(loader.cumulative[-1]) == n - block  # the claim: N - T legal starts


loader_window_count()
print("inputs generated:", len(tried), "| distinct:", len(set(tried)))
print("first eight (block, extra):", tried[:8])
print("smallest tried:", min(tried), "| largest tried:", max(tried))

grid = np.zeros((8, 8), dtype=int)
for block, extra in tried:
    grid[extra - 1, block - 1] += 1
fig, ax = plt.subplots(figsize=(4.6, 3.8))
ax.imshow(grid > 0, cmap="Greens", origin="lower", extent=(0.5, 8.5, 0.5, 8.5), vmin=0, vmax=1.3)
ax.set_xlabel("block (window length T)"); ax.set_ylabel("extra (tokens beyond the window)")
ax.set_title(f"dark = tried: {len(set(tried))} of {grid.size} possible pairs; all passed", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** No error: the correct claim held for every generated pair, on the real loader. The picture
# shows what "generated" means: not a regular sweep in order, and not every possible pair, but a scattered sample
# of the family that includes the extreme corners (the printed smallest and largest pairs). Raise `MAX_EXAMPLES`
# and more of the grid fills in. And the answer to the prediction: generating `block` and a positive `extra` makes every input
# **valid by construction**. Generating `n` and `block` freely would waste most examples on pairs the loader is
# supposed to reject, which is a different test (the suite has it: `test_loader_rejects_no_targets`).
#
# A passing property is evidence over the inputs that were tried. It is not a proof.

# %% [markdown]
# ## 8. Mutation testing: is the test able to fail?
#
# A green test is only worth something if it would have turned red for a wrong program. **Mutation testing** checks
# that directly: make a small deliberate defect (a **mutant**), run the test, and see whether it fails. If the
# test fails, the mutant is **killed** (good). If the test still passes, the mutant **survived**: the test cannot
# see that defect.
#
# The chapter's `mutation_ch60.py` does this once: it wraps the real attention function so that the mask is thrown
# away, and demands that the future-token check rejects it. The script runs when it is imported, so importing it
# here executes it; its two printed lines are the result. `mutation_ch60.check` is its test, reused below.
#
# **Say it aloud:** "The original must pass and the mutant must fail. Only then has the test shown that it can
# tell the two apart."
#
# **Predict first:** why does the script check the *original* first?

# %%
import mutation_ch60

print("\nthe lesson's recorded receipt (runs/60/mutation.txt):")
print((ROOT / "runs" / "60" / "mutation.txt").read_text().rstrip())

# %% [markdown]
# **What to notice.** Two lines, the same as the recorded receipt. The original is checked first because a test
# that rejects *everything* would also "kill" the mutant; that would prove nothing.

# %% [markdown]
# ### A weak test and the mutants it misses
#
# Now the full picture: several mutants against several tests. Every mutant is a thin wrapper around the real
# `attention` function (nothing is reimplemented):
#
# - `no mask`: the mask is ignored (the chapter's mutant);
# - `mask off by one`: each token may also see the *next* token;
# - `no 1/sqrt(d) scaling`: the scores are not divided by the square root of the vector width (the wrapper
#   multiplies the query by that square root, which cancels the division inside the function);
# - `mask copied`: the mask is cloned before use. This changes the code and not the behaviour.
#
# And five tests, from weak to strong. Each takes a function `fn` and raises `AssertionError` if it objects:
#
# - `shape only`: the output has the input's shape;
# - `rows sum to 1`: every row of weights adds up to 1;
# - `nothing above diagonal`: the weights strictly above the diagonal are zero;
# - `future perturbation`: the chapter's `mutation_ch60.check`;
# - `hand-worked value`: for two tokens `[1, 0]` and `[0, 1]`, the second row of weights is computed
#   independently with `math.exp`: scores `0` and `1/sqrt(2)`, so the weights are `1/(1+e^(1/sqrt 2))` and the rest.
#
# **Say it aloud:** "A cell of the table says: this test, run on this mutant, failed (killed) or passed (survived)."
#
# **Predict first:** which mutants will `rows sum to 1` kill? Which mutant will nothing kill?

# %%
def original(q, k, v, mask):
    return attention(q, k, v, mask)


MUTANTS = {                                                                     # <- edit me: add a mutant
    "no mask": lambda q, k, v, mask: attention(q, k, v, None),
    "mask off by one": lambda q, k, v, mask: attention(
        q, k, v, torch.tril(torch.ones(q.shape[2], q.shape[2], dtype=torch.bool), diagonal=1)),
    "no 1/sqrt(d) scaling": lambda q, k, v, mask: attention(q * math.sqrt(q.shape[-1]), k, v, mask),
    "mask copied": lambda q, k, v, mask: attention(q, k, v, mask.clone()),
}


def test_shape_only(fn):
    out, _ = fn(x, x, x, make_causal_mask(3))
    assert out.shape == x.shape


def test_rows_sum_to_one(fn):
    _, w = fn(x, x, x, make_causal_mask(3))
    torch.testing.assert_close(w.sum(-1), torch.ones_like(w.sum(-1)))


def test_nothing_above_diagonal(fn):
    _, w = fn(x, x, x, make_causal_mask(3))
    assert torch.count_nonzero(w.triu(1)) == 0


def test_hand_worked_value(fn):
    two = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])                             # (1, 1, 2, 2)
    _, w = fn(two, two, two, make_causal_mask(2))
    e = math.exp(1 / math.sqrt(2))                                               # token 1's score with itself
    expected = torch.tensor([[1.0, 0.0], [1 / (1 + e), e / (1 + e)]])
    torch.testing.assert_close(w[0, 0], expected, atol=1e-6, rtol=1e-5)


TESTS = {                                                                       # <- edit me: add a test
    "shape only": test_shape_only,
    "rows sum to 1": test_rows_sum_to_one,
    "nothing above diagonal": test_nothing_above_diagonal,
    "future perturbation": mutation_ch60.check,
    "hand-worked value": test_hand_worked_value,
}


def fails(test, fn):
    try:
        test(fn)
    except AssertionError:
        return True
    return False


print("Step 1: every test must PASS on the original, or its verdicts mean nothing.")
for name, test in TESTS.items():
    print(f"  {name:24s} on the original: {'FAIL' if fails(test, original) else 'pass'}")

killed = np.array([[fails(test, mutant) for mutant in MUTANTS.values()] for test in TESTS.values()])
print("\nStep 2: each test against each mutant.")
print(f"  {'':24s}" + "".join(f"{m:>22s}" for m in MUTANTS))
for name, row in zip(TESTS, killed):
    print(f"  {name:24s}" + "".join(f"{'KILLED' if k else 'survived':>22s}" for k in row))
print("\nmutants each test kills:", dict(zip(TESTS, killed.sum(1).tolist())))
print("mutants no test kills:", [m for m, column in zip(MUTANTS, killed.T) if not column.any()])

# %%
fig, ax = plt.subplots(figsize=(7.6, 3.6))
ax.imshow(killed, cmap="RdYlGn", vmin=-0.4, vmax=1.4, aspect="auto")
ax.set_xticks(range(len(MUTANTS))); ax.set_xticklabels(MUTANTS, fontsize=9)
ax.set_yticks(range(len(TESTS))); ax.set_yticklabels(TESTS, fontsize=9)
for i in range(killed.shape[0]):
    for j in range(killed.shape[1]):
        ax.text(j, i, "killed" if killed[i, j] else "survived", ha="center", va="center", fontsize=9)
ax.set_xlabel("mutant (a deliberate defect in attention)")
ax.set_title("Which test notices which defect", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.**
#
# - `shape only` and `rows sum to 1` kill nothing. They are true statements about attention, they execute every
#   line of it, and they are blind to all four defects. This is the chapter's point about coverage: lines
#   *executed* is not the same as behaviour *checked*.
# - `nothing above diagonal` and `future perturbation` kill both mask defects and miss the missing scaling: with
#   or without the division, the mask still works.
# - Only the test with an independently computed number kills the scaling mutant. A relationship ("the past does
#   not move") cannot catch a defect that preserves the relationship; a hand-worked value can.
# - `mask copied` survives everything, correctly: it behaves identically. This is an **equivalent mutant**. A
#   survivor is a prompt to look, and the three possible findings are the chapter's: the test is weak, the mutant
#   is equivalent, or the contract was never written down.

# %% [markdown]
# ## 9. A test for training: bands, not exact values
#
# The last kind of test in the chapter checks a training loop. There is no single right number for a loss, so the
# oracle is a set of **bands** decided beforehand. `train_checks.train(seed, steps)` trains the lesson's tiny GPT
# (vocabulary of 16 tokens) on one fixed batch and asserts, among other things:
#
# - the first loss is within 0.3 of `ln(16)`: an untrained model should be about as good as guessing uniformly
#   among 16 tokens, whose cross-entropy is `-ln(1/16) = ln(16)`;
# - the final loss is below 0.05: the model can memorise one small batch.
#
# **Say it aloud:** "Initial loss near the natural log of the vocabulary size; final loss near zero on a batch it
# has seen sixty times."
#
# **Predict first:** compute `ln(16)` in your head from `ln(2) ≈ 0.693` and `16 = 2**4`.

# %%
import json

import train_checks

SEED = 0         # <- edit me
STEPS = 60       # <- edit me: the lesson uses 60

result = train_checks.train(seed=SEED, steps=STEPS)
print(f"ln(16)        = {math.log(16):.6f}   (4 * ln 2 = {4 * math.log(2):.6f})")
for key in ("initial_loss", "final_loss", "grad_min", "grad_max"):
    print(f"{key:13s} = {result[key]:.6f}")
print(f"|initial - ln(16)| = {abs(result['initial_loss'] - math.log(16)):.6f}   (band: below 0.3)")

rows = json.loads((ROOT / "runs" / "60" / "training.json").read_text())
row = next((r for r in rows if r["seed"] == SEED and r["steps"] == STEPS), None)
if row is None:
    print("\nno recorded row in runs/60/training.json for this seed and step count")
else:
    print("\nthe lesson's recorded run (runs/60/training.json), same seed:")
    for key in ("initial_loss", "final_loss"):
        print(f"{key:13s} = {row[key]:.6f}   difference from this run: {abs(row[key] - result[key]):.2e}")

# %% [markdown]
# **What to notice.** The function returned, so all of its assertions held. The initial loss sits a little above
# `ln(16)`, inside the band. The initial loss depends only on the seed, so it should agree with the lesson's
# recorded value to many digits; the final loss comes after sixty updates and may differ in its last digits
# between machines, which is exactly why the test uses a band and not an equality.

# %% [markdown]
# ### How the final loss depends on the number of steps
#
# The band "final loss below 0.05" is a choice tied to 60 steps. The cell sweeps the step count and, for each
# value, records whether `train` returned or raised. On a failure it reads the loss out of the error itself:
# `train` writes `assert condition, result`, so the result dictionary travels with the `AssertionError` as
# `error.args[0]`.
#
# **Say it aloud:** "The assertion message is data: the failing run's numbers are inside the exception."
#
# **Predict first:** at 5 steps, which assertion fails: the initial-loss band or the final-loss band?

# %%
STEP_GRID = [5, 10, 20, 30, 40, 60]                # <- edit me
finals, verdicts = [], []
for steps in STEP_GRID:
    try:
        r = train_checks.train(seed=SEED, steps=steps)
        verdicts.append("pass")
    except AssertionError as error:
        r = error.args[0]
        verdicts.append("FAIL")
    finals.append(r["final_loss"])
    print(f"steps {steps:3d}: final loss {r['final_loss']:.5f}   train() -> {verdicts[-1]}")

fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.semilogy(STEP_GRID, finals, color="0.4", zorder=1)
for steps, final, verdict in zip(STEP_GRID, finals, verdicts):
    ax.scatter(steps, final, color="#2a9d3a" if verdict == "pass" else "#c0392b", zorder=2, s=50)
    ax.annotate(verdict, (steps, final), textcoords="offset points", xytext=(6, 6), fontsize=9)
ax.axhline(0.05, color="#c0392b", linestyle="--", linewidth=1)
ax.text(STEP_GRID[-1], 0.05, "band: final loss < 0.05 ", ha="right", va="bottom", color="#c0392b", fontsize=9)
ax.axhline(math.log(16), color="0.6", linestyle=":", linewidth=1)
ax.text(STEP_GRID[-1], math.log(16), "ln(16): uniform guessing ", ha="right", va="top", color="0.4", fontsize=9)
ax.set_xlabel("training steps"); ax.set_ylabel("final loss on the fixed batch (log scale)")
ax.set_title("The training smoke test passes only once the loss is under its band", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Short runs fail the *final-loss* band (the red points above the dashed line), longer ones
# pass. Nothing is wrong with the model in the failing runs: the test's question ("can it memorise this batch?")
# was asked too early. A failing test is a finding to interpret: the code is wrong, or the test is wrong, or the
# band was chosen for a different budget. The chapter's §60.9 works through that distinction.

# %% [markdown]
# ## Try it
#
# Four exercises. For each: change the thing, **write your prediction down**, run, compare. A worked answer cell
# follows each one and runs for real.
#
# ### Try it 1: a test that can never fail
#
# Write a test for the buggy `count_windows` of section 3 whose expected value is computed by calling the same
# buggy function. Predict: pass or fail? What does that tell you about the code?

# %%
write("test_circular.py", '''
    from windows_buggy import count_windows

    def test_circular():
        expected = count_windows(5, 3)            # the "oracle" is the code under test
        assert count_windows(5, 3) == expected
''')
print()
circular_code, _ = run_pytest("-q", "test_circular.py")
print("\nThe buggy function passes: exit code", circular_code,
      "- the test compares the code with itself, so it would pass for any deterministic function.")

# %% [markdown]
# ### Try it 2: one function, many cases
#
# Rewrite the three tests of section 2 as **one** function with `@pytest.mark.parametrize`, add the case from the
# shrunk counterexample (`n = 1`, `block = 1`, expected 0), and run it against the buggy module with `-v`
# (verbose: one line per test). Predict how many tests pytest reports and how many fail.

# %%
write("test_param.py", '''
    import pytest
    from windows_buggy import count_windows

    @pytest.mark.parametrize("n, block, expected", [(5, 3, 2), (3, 3, 0), (2, 4, 0), (1, 1, 0)])
    def test_count(n, block, expected):
        assert count_windows(n, block) == expected
''')
print()
param_code, param_out = run_pytest("-v", "--tb=line", "test_param.py")
print("\ntests reported:", len(re.findall(r"^test_param\.py::", param_out, flags=re.M)),
      "| failed:", len(re.findall(r" FAILED", param_out)), "| passed:", len(re.findall(r" PASSED", param_out)))

# %% [markdown]
# One function became four tests, each named with its arguments in square brackets (`test_count[5-3-2]`), so the
# report says *which case* failed. `--tb=line` shrinks each failure report to one line. The `(2, 4, 0)` case still
# passes on the buggy code; the shrunk counterexample `(1, 1, 0)` fails, as Hypothesis said it would.

# %% [markdown]
# ### Try it 3: let Hypothesis find the bug in the buggy module
#
# State the true claim, "the count equals the number of windows you can list by slicing", as a property over lists
# and block lengths, and run it against the **buggy** function. Predict the shrunk counterexample before running.

# %%
sys.path.insert(0, str(TMP))
import windows_buggy


@settings(max_examples=60, derandomize=True, database=None, deadline=None)
@given(st.lists(st.integers(0, 9), min_size=0, max_size=8), st.integers(1, 4))
def buggy_matches_listing(tokens, block):
    listed = [tokens[i:i + block] for i in range(len(tokens)) if i + block + 1 <= len(tokens)]
    assert windows_buggy.count_windows(len(tokens), block) == len(listed)


try:
    buggy_matches_listing()
    print("no counterexample found")
except AssertionError as error:
    print("AssertionError; Hypothesis reports:")
    print("\n".join(getattr(error, "__notes__", [])))

# %% [markdown]
# The shrunk case is as small as the two inputs allow: a one-token list and `block=1`. It is the same case the
# lesson's `shrink_demo.py` reports. The oracle here is independent of the function: it lists the windows.

# %% [markdown]
# ### Try it 4: write a mutant of your own and find the weakest test that kills it
#
# Mutant: attention that returns the right weights but uses the *query* in place of the *value* when mixing
# (`attention(q, k, q, mask)` instead of `attention(q, k, v, mask)`). Predict which of the five tests of section 8
# kill it. Hint: every one of those tests calls the function with `q`, `k` and `v` all equal.

# %%
def value_swapped(q, k, v, mask):
    return attention(q, k, q, mask)                 # the mutant: v is ignored


for name, test in TESTS.items():
    print(f"{name:24s} -> {'KILLED' if fails(test, value_swapped) else 'survived'}")


def test_distinct_value(fn):
    """A new test: give the function a value tensor that differs from the query."""
    two = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    value = torch.tensor([[[[5.0, 7.0], [11.0, 13.0]]]])
    out, w = fn(two, two, value, make_causal_mask(2))
    torch.testing.assert_close(out[0, 0, 0], value[0, 0, 0])      # token 0 sees only itself: output = its value row


print(f"\n{'distinct value (new)':24s} on the original: {'FAIL' if fails(test_distinct_value, original) else 'pass'}")
print(f"{'distinct value (new)':24s} on the mutant:   {'KILLED' if fails(test_distinct_value, value_swapped) else 'survived'}")

# %% [markdown]
# Every existing test lets the mutant through, because each calls attention with the same tensor as query, key and
# value: on that input the mutant and the original agree. This is the third kind of survivor: the *inputs* of the
# suite never visit the region where the defect shows. The new test uses a value tensor different from the query
# and an oracle you can check by eye (the first token only sees itself, so its output must be its own value row).
# It passes on the original and kills the mutant.

# %% [markdown]
# ## Clean up
#
# The scratch folder is deleted, and with it the test files, the XML report, the token files and Hypothesis's caches.

# %%
import shutil

sys.path.remove(str(TMP))
shutil.rmtree(TMP)
print("scratch folder removed:", not TMP.exists())
print("Hypothesis kept its cache files inside the scratch folder:",
      Path(os.environ["HYPOTHESIS_STORAGE_DIRECTORY"]).parent == TMP)
