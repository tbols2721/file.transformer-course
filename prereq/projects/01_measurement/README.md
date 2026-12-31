# Measuring rates and validating data

> **In this repository (note of 2026-12-09).** Use these commands instead of the author's `uv` commands and `learner/` paths below. Choose the block for your current folder. `-B` prevents bytecode cache files.
>
> Run the supplied data from the course folder `prereq/`:
> ```bash
> OMP_NUM_THREADS=4 ../.venv/bin/python -B projects/01_measurement/analyze.py
> ```
> Or from the repository root:
> ```bash
> OMP_NUM_THREADS=4 .venv/bin/python -B prereq/projects/01_measurement/analyze.py
> ```
> Both print the JSON in REPORT.md (not included in public edition).
>
> For your own measurements and the deliberate failure experiments, create your folder and copy the input first. From `prereq/`:
> ```bash
> mkdir -p ../work/prereq
> cp -i projects/01_measurement/measurements.csv ../work/prereq/my_measurements.csv
> ```
> Edit `../work/prereq/my_measurements.csv` in your text editor and save. Then run from `prereq/`:
> ```bash
> OMP_NUM_THREADS=4 ../.venv/bin/python -B projects/01_measurement/analyze.py ../work/prereq/my_measurements.csv
> ```
> Or copy from the repository root:
> ```bash
> mkdir -p work/prereq
> cp -i prereq/projects/01_measurement/measurements.csv work/prereq/my_measurements.csv
> ```
> Edit `work/prereq/my_measurements.csv` and save. Then run from the repository root:
> ```bash
> OMP_NUM_THREADS=4 .venv/bin/python -B prereq/projects/01_measurement/analyze.py work/prereq/my_measurements.csv
> ```
> `mkdir -p` creates the folder if needed. `cp -i` asks before replacing an existing file; answer `n` to keep your measurements. Choose one folder form, not both. Make each deliberate error in your copy, run the same command, then undo that edit before trying the next error. After restoring valid values, the same command must succeed. Write your own report beside your CSV as `my_measurement_report.md`, following the acceptance criteria below.
>
> The automated reference check from `prereq/` is:
> ```bash
> OMP_NUM_THREADS=4 ../.venv/bin/python -B tools/check_foundations.py --reference
> ```
> Or from the repository root:
> ```bash
> OMP_NUM_THREADS=4 .venv/bin/python -B prereq/tools/check_foundations.py --reference
> ```
> It ends with `Worksheet: 16 correct, 0 incorrect, 0 incomplete.` Both analyzer forms, both copy/run forms and both checker forms were tested on 2026-12-09. Copies and deliberate errors used scratch paths.

Use the first eight lessons to produce a report whose denominators, units, and assumptions are clear. This is a mathematics project with a supplied Python implementation. You can calculate it entirely on paper first; writing a CSV parser is not an entry requirement.

## The question and data

Five synthetic runs processed different numbers of records and took different times. Each has a count of correct outputs. The practice data in [measurements.csv](measurements.csv) was authored for this course. It is not a model benchmark or an observation from a real system. No external data is downloaded.

| Run | Records | Elapsed seconds | Correct |
| --- | --- | --- | --- |
| A | 10 | 1 | 9 |
| B | 10 | 9 | 3 |
| C | 20 | 5 | 14 |
| D | 60 | 15 | 42 |
| E | 40 | 10 | 32 |

The **schema**, the input's required structure, has the exact header `run_id,records,elapsed_seconds,correct`. Each run ID must be nonempty and unique. Records must be a positive integer. Correct must be an integer between zero and records. Time must be positive finite decimal text; scientific notation is allowed. A zero denominator, missing field, or invalid count should stop the analysis rather than quietly disappear from the report.

## Tasks before running the code

1. Calculate each run's accuracy and throughput, with units.
2. Calculate total records, total correct, and total elapsed time.
3. Calculate pooled record accuracy and sequential throughput from the totals.
4. Calculate the equally weighted mean of per run accuracy and per run throughput.
5. Explain why the two accuracy summaries and the two throughput summaries differ.
6. Write the conditions under which adding the elapsed times measures a total processing duration. What if the runs overlap in time?
7. Explain what this synthetic dataset cannot tell you about future performance or uncertainty.

## Run and inspect the implementation

From the course root:

```bash
uv run --offline python projects/01_measurement/analyze.py
```

The report prints JSON, a text format that pairs field names with values. Fields ending in `_exact` preserve fraction values as text. The display percentage is rounded and is not the exact internal value. Compare the output with the worked report (not included in public edition).

To analyze your own file without replacing the supplied one, copy the CSV into `learner/`, edit it with your usual text editor, and supply its path:

```bash
uv run --offline python projects/01_measurement/analyze.py learner/my_measurements.csv
```

This example requires you to create that learner file first. A missing file produces an error. A comma separates fields; preserve the header and one row per run. Include only data you are authorized to collect and record where it came from in your own notes.

## How the program implements the mathematics

`read_runs` opens the input, checks the header, validates each row, and keeps exact decimal times as fractions. It rejects invalid inputs with a line number. It does not silently impute missing values or drop bad runs. The CLI then exits with status two on an invalid file.

**Added 2026-12-09.** A bad data row is reported with its physical line number. An invalid header or a file with no runs produces a file-level message without a line number. Both stop the analysis with status two and no JSON report.

`summarize` first adds counts and times. Pooled accuracy divides total correct by total records; pooled throughput divides total records by total time. The equal run summaries divide the sum of individual rates by the number of runs. The code keeps these formulas separate because they measure different quantities.

`main` accepts the optional file path, runs validation and summarization, and prints the report. A final guard runs `main` when the file is launched as a script. Imports provide standard library tools for file paths, CSV, fractions, and JSON. The later Python sequence will teach these programming details; the mathematical project requires you to understand the formulas and reject misleading interpretations now.

## Deliberate failure experiment

In a copy of the input, change one elapsed time to zero. Predict why the rate is undefined before running the program. Check that it stops and identifies the bad row. Repeat with correct greater than records, a repeated ID, and a missing time. Restore valid input and verify that it runs.

The automated reference check exercises these invalid cases too:

```bash
uv run --offline python tools/check_foundations.py --reference
```

## Collect a small measurement yourself

Choose a harmless repeatable manual task, such as counting a fixed number of marks on paper. Define the start and stop conditions before timing. Record count, elapsed seconds, and correctly counted marks in at least five trials. Keep the raw measurements; do not discard slow trials because they look inconvenient. Note timing precision, practice effects, interruptions, and any change in the procedure.

Compute the same summaries, then explain whether the runs have comparable conditions and whether they were sequential. A manual timing experiment does not measure a neural network, but it makes data collection assumptions visible. Later dataset chapters will generalize these practices to actual model training data.

## Acceptance criteria

Your report must contain exact pooled values, clearly labeled equal run values, units, the input validation rules, and at least two limitations. You must explain why an arithmetic average of individual throughputs differs from sustained sequential throughput. A passing script alone does not satisfy this project.
