# Editing the mathematics worksheet

> **In this repository (note of 2026-12-09).** Use the commands here instead of the author's `uv` commands below. Choose the block for your current folder. `-B` prevents Python from writing bytecode cache files.
>
> Open [foundations.py](foundations.py) in your text editor. Work on paper first, then replace each `None` with your answer as the question directs. Keep the answer names and the Fraction import. Save the file before checking it.
>
> From the course folder `prereq/`:
> ```bash
> OMP_NUM_THREADS=4 ../.venv/bin/python -B tools/check_foundations.py
> ```
> From the repository root:
> ```bash
> OMP_NUM_THREADS=4 .venv/bin/python -B prereq/tools/check_foundations.py
> ```
> The empty worksheet prints `Worksheet: 0 correct, 0 incorrect, 16 incomplete.` and exits with status 1. The worksheet has 12 numbered questions but 16 answer entries: questions 2, 11, and 12 have several entries. Save your edits in the linked worksheet, then run the same command again.
>
> Only after your attempt, check the reference. From `prereq/`:
> ```bash
> OMP_NUM_THREADS=4 ../.venv/bin/python -B tools/check_foundations.py --reference
> ```
> Or from the repository root:
> ```bash
> OMP_NUM_THREADS=4 .venv/bin/python -B prereq/tools/check_foundations.py --reference
> ```
> This prints `Worksheet: 16 correct, 0 incorrect, 0 incomplete.` and exits with status 0. Both forms were run on 2026-12-09.
>
> To restart, first save any answers you want to keep in your notes. The following command discards edits to the worksheet and restores its empty version. From `prereq/`:
> ```bash
> git restore exercises/foundations.py
> ```
> Or from the repository root:
> ```bash
> git restore prereq/exercises/foundations.py
> ```
> Both path forms were tested in a throwaway repository. Do not run both: they are alternatives.

The worksheet is a place to enter answers from paper calculations. It is not a test of programming knowledge. All programming syntax you need for it is described here; the later Python course will teach the broader language.

Open [foundations.py](foundations.py) in your usual text editor. Keep an original copy if you want to restart. Save changes as plain text, preserving the `.py` filename extension. The worksheet already imports `Fraction` for you.

In a line such as `addition = None`, replace `None` with your number or arithmetic expression. The name to the left of `=` labels an answer; `=` assigns the calculated value to it. An answer of three quarters can be entered as `Fraction(3, 4)`. Python uses `*` for multiplication and `**` for powers. Text needs quotation marks, so an inequality comparison can be `"<="`. Lines beginning with `#` explain the question and are comments rather than calculations.

**Added 2026-12-09.** Question 4 asks for an exact `Fraction`. Questions 5–7 accept an exact `Fraction` or a float proportion; do not multiply a proportion by 100. For those three questions, a float is accepted if its distance from `float(exact_result)` is at most `1e-12` times the larger absolute value of the two. This small allowance covers rounding in the calculation. It does not mean a float equals the exact fraction; lessons 004 and 005 distinguish the two. Keep intermediate results unrounded. Question 11 puts `x` on the left; comparison text may use `"<="` or `"≤"`, with surrounding spaces ignored.

Use an answer variable for each question. Save the file, then run from the course root:

```bash
uv run --offline python tools/check_foundations.py
```

The checker reports correct, incorrect, and incomplete entries. It returns a nonzero exit status if any answer is incomplete or incorrect; this is expected before you finish. `None` means no answer supplied. A result of zero is a real answer and is checked normally.

For a `SyntaxError`, read the last line of the message and inspect the indicated worksheet line. Check parentheses, quotation marks, and accidental edits to answer names. For a `NameError`, check spelling and whether you removed the import. If you are unsure about the editing mechanics, compare with the unedited file before revisiting the mathematics.

Only after attempting your answers, read [the reference worksheet](../solutions/foundations.py) and run:

```bash
uv run --offline python tools/check_foundations.py --reference
```

Correct worksheet entries are one checkpoint. You also need to explain why the method works and which denominator or domain restriction applies.
