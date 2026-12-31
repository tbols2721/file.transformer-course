# Foundation calculator labs

> **In this repository (note of 2026-12-09).** Use these commands instead of the author's `uv` commands below. Choose the block for your current folder. Predict first, then run each lab. `-B` prevents bytecode cache files.
>
> From the course folder `prereq/`:
> ```bash
> OMP_NUM_THREADS=4 ../.venv/bin/python -B labs/foundations/01_arithmetic.py
> OMP_NUM_THREADS=4 ../.venv/bin/python -B labs/foundations/02_fractions.py
> OMP_NUM_THREADS=4 ../.venv/bin/python -B labs/foundations/03_rates_and_scale.py
> OMP_NUM_THREADS=4 ../.venv/bin/python -B labs/foundations/04_lines.py
> ```
> Or from the repository root:
> ```bash
> OMP_NUM_THREADS=4 .venv/bin/python -B prereq/labs/foundations/01_arithmetic.py
> OMP_NUM_THREADS=4 .venv/bin/python -B prereq/labs/foundations/02_fractions.py
> OMP_NUM_THREADS=4 .venv/bin/python -B prereq/labs/foundations/03_rates_and_scale.py
> OMP_NUM_THREADS=4 .venv/bin/python -B prereq/labs/foundations/04_lines.py
> ```
> For an edited experiment, keep the supplied lab intact and copy it into your own folder first. Here is the arithmetic lab example. From `prereq/`:
> ```bash
> mkdir -p ../work/prereq
> cp -i labs/foundations/01_arithmetic.py ../work/prereq/01_arithmetic.py
> ```
> Open `../work/prereq/01_arithmetic.py` in your editor, change your prediction and the intended inputs, save, then run from `prereq/`:
> ```bash
> OMP_NUM_THREADS=4 ../.venv/bin/python -B ../work/prereq/01_arithmetic.py
> ```
> Or use this copy command from the repository root:
> ```bash
> mkdir -p work/prereq
> cp -i prereq/labs/foundations/01_arithmetic.py work/prereq/01_arithmetic.py
> ```
> Open `work/prereq/01_arithmetic.py`, edit and save it, then run from the repository root:
> ```bash
> OMP_NUM_THREADS=4 .venv/bin/python -B work/prereq/01_arithmetic.py
> ```
> For another lab, replace `01_arithmetic.py` in both copy paths and in the run path with its filename from the list above. `mkdir -p` creates the folder if needed. `cp -i` asks before replacing an existing copy; answer `n` to keep earlier work. Assertions may need new expected values when inputs change; understand each check before editing it. All supplied labs and both copy/run forms were tested on 2026-12-09, using scratch paths for the copies.

These files are complete calculator experiments. They support the mathematics before the programming sequence. Predict the results, run the file, and compare with your paper calculations. You are not expected to write functions or understand all Python syntax yet.

Run from the course root:

```bash
uv run --offline python labs/foundations/01_arithmetic.py
uv run --offline python labs/foundations/02_fractions.py
uv run --offline python labs/foundations/03_rates_and_scale.py
uv run --offline python labs/foundations/04_lines.py
```

Each command selects the course environment, starts Python, and runs one file. The initial lab uses lessons 001 through 003. Fractions use lesson 004; its final text/float representation examples are optional until lesson 005. Rates and scale use 005 and 006; lines use 007 and 008.

## Reading the small amount of code

`print(...)` displays values. Text in quotation marks is a label. `#` begins a comment ignored by Python. `name = expression` assigns the resulting value to a name. `from fractions import Fraction` provides an exact fraction operation. `Fraction(3, 4)` constructs three quarters. `assert condition` checks a claim and stops with an error if it is false.

`float(...)` converts an exact fraction to an approximate decimal value. `round(..., 3)` rounds a value for display to three decimal places. The underlying exact fractions remain available. In lab 002, `Fraction("2.375")` reads an exact decimal from text, while `Fraction(0.1)` captures the binary float already stored by Python; it is not exactly one tenth. This is a numerical representation example, not a measurement uncertainty example. See the [official Fraction documentation](https://docs.python.org/3.12/library/fractions.html).

**Added 2026-12-09.** “Lab 002” in the preceding paragraph means `02_fractions.py`. It does not mean lesson 002.

## Changing one calculation

Open a lab in your usual text editor, or copy it into `learner/` before editing. Save the file as plain text ending in `.py`. Run the file with `uv run --offline python` followed by its path. If you intentionally change inputs, update your paper prediction first. Some assertions contain known answers for the original input and should fail after an incompatible change; understand the check before editing it.

An error message often ends with an error type and description. A `SyntaxError` points to code Python cannot parse. A `NameError` often means a name was misspelled or used before assignment. An `AssertionError` means a checked condition was false. Later Python lessons will teach systematic debugging. At this stage, use the original files to separate an editing problem from a mathematical question.

The labs establish their displayed small examples. They are not trained models or reproductions of research papers.


**Added 2026-12-09.** After making your predictions, compare the supplied inputs with these outputs, captured with the repository interpreter. An edited input can produce different output.

<details>
<summary>01_arithmetic.py: supplied-input output</summary>

```text
Three notebooks plus two notebooks: 5
Undo the addition: 3
Four pencils at two each plus a three unit notebook: 11
134 records, boxes of 12: complete boxes: 11
134 records, boxes of 12: remaining records: 2
Check the partition: 134
Signed movement, start 3 and move left 5: -2
A negative times a negative: 6
Without grouping, 2 + 3 * 4: 14
With grouping, (2 + 3) * 4: 20
Signed prediction error, 8 - 11: -3
Absolute prediction error: 3
All included arithmetic checks passed.
```

</details>

<details>
<summary>02_fractions.py: supplied-input output</summary>

```text
One half plus one third: 5/6
Unassigned proportion: 1/6
Three quarters minus one sixth: 7/12
How many halves fit in three quarters: 3/2
Remove another quarter of the ORIGINAL total: 7/20
Remove another quarter of the REMAINING total: 9/20
Exact decimal 2.375 converted from TEXT: 19/8
Exact one tenth: 1/10
Fraction of the stored float 0.1: 3602879701896397/36028797018963968
All included fraction checks passed.
```

</details>

<details>
<summary>03_rates_and_scale.py: supplied-input output</summary>

```text
Pooled record accuracy: 39/110
Equal group accuracy: 3/5
Pooled percent, rounded for DISPLAY only: 35.455
Time reduction proportion: 1/3
Speedup: 3/2
Throughput increase proportion: 1/2
1000 by 1000 matrix raw bytes: 4000000
Raw decimal MB: 4
Raw MiB: 15625/4096
Doubling both dimensions multiplies size by: 4
All included rate and scale checks passed.
```

</details>

<details>
<summary>04_lines.py: supplied-input output</summary>

```text
Slope: 2
Intercept: 3
Prediction at x=4: 11
Prediction at x=50, an EXTRAPOLATION: 103
Observed value at x=4: 12
Signed error at x=4: -1
The line fits the two supplied points exactly.
This does not establish that a measured process follows the line elsewhere.
```

</details>
