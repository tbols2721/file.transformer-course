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
# # Notebook 0p-data-tools: from log files to a table to an answer, in pandas and in SQL
#
# Companion to [Day 0 primer: data tools](../tutorial/00_primer_data_tools.md).
#
# The lesson's code is two files, and this notebook **imports** both (nothing is copied):
#
# - `code/day0/data_tools_demo.py` loads one archived training log (`runs/36/seed-0/metrics.jsonl`) into a pandas table called `df`, converts the archived multi-GPU logs (`runs/multigpu`) into a long table called `tidy`, opens a DuckDB connection `con`, and holds the lesson's 20 one-line commands in a list `commands`. The lesson runs them with `data_tools_demo.py N`.
# - `code/day0/logs_to_table.py` holds `flatten` and `logs_to_table`, the converter from JSON/JSONL files to that long table.
#
# The archived logs are only **read**. The lesson's script writes its CSV, Parquet and PNG files to `work/day0/p0i`; it also honours an environment variable `DATA_TOOLS_OUT` that names another folder, and this notebook sets it to a temporary folder (printed as `$TMP`).
#
# **What you can tinker with**
# - which of the lesson's 20 entries runs, and your own filter threshold, sort column and selected columns
# - a nested record given to `flatten`, and your own small log folder given to `logs_to_table`
# - a merge whose keys are not unique (to see `validate` refuse it)
# - any SQL query against the two tables
# - which metric and which sources are plotted
# - how many times the pandas-versus-DuckDB benchmark is repeated
#
# Every value you can change is marked `# <- edit me`. Change it and re-run that cell (`Shift+Enter`).
#
# **Run time:** about five seconds on a laptop CPU.
#
# **How to use each step.** Before each code cell: what the cell does in plain words, a **Say it aloud** line, and a **Predict first** prompt. After the cell, **What to notice**.

# %% [markdown]
# ## Step 0: import the lesson's script (three things have to be arranged first)
#
# The script does real work the moment it is imported, so the cell prepares for it:
#
# 1. It reads `runs/36/seed-0/metrics.jsonl` by a **relative path**, which means "relative to the current working directory". The lesson runs it from the repository root, so the cell changes directory there with `os.chdir`.
# 2. It creates its output folder at import time. Setting the environment variable `DATA_TOOLS_OUT` *before* the import sends that folder to a temporary directory.
# 3. Its entry 20 switches matplotlib to the file-only `Agg` backend; `%matplotlib inline` is re-issued after that entry runs.
#
# The helper `entry(n)` prints the entry's title, the exact Python the lesson shows as "Python executed", and its output.
#
# **Say it aloud:** `os.environ["DATA_TOOLS_OUT"] = str(TMP)` is "in the environment, set DATA_TOOLS_OUT to the temporary folder's path".
#
# **Predict first:** the list `commands` holds the lesson's entries. How many items will it have?

# %%
import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

REPO = Path("..").resolve()                       # the notebook starts in notebooks/; the repository root is one level up
TMP_HOLDER = tempfile.TemporaryDirectory(prefix="nb00p_data_tools_")
TMP = Path(TMP_HOLDER.name)
os.environ["DATA_TOOLS_OUT"] = str(TMP)           # the script's output folder (instead of work/day0/p0i)
os.chdir(REPO)                                    # the script reads runs/... relative to the repository root
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO / "code" / "day0"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
# %matplotlib inline

import data_tools_demo as dt
import logs_to_table as ltt

df, tidy, con = dt.df, dt.tidy, dt.con            # short names for the script's two tables and its DuckDB connection


def captured(function, *args):
    """Call function(*args) and return what it printed, with the temporary folder written as $TMP."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        function(*args)
    return out.getvalue().rstrip().replace(str(TMP), "$TMP")


def entry(number, show_code=True):
    """Run entry `number` of the lesson (what `data_tools_demo.py number` does) and print its output."""
    title, command = dt.commands[number - 1]
    print(f"--- entry {number}: {title} ---")
    if show_code:
        print("Python executed:", command.replace(str(TMP), "$TMP"))
    print(captured(dt.entry, number))
    print()


print("entries in dt.commands:", len(dt.commands))
print("output folder is the temporary one:", dt.OUT == TMP, "| working directory is the repository root:", Path.cwd() == REPO)
print("df   :", type(df).__name__, df.shape, "(rows, columns)")
print("tidy :", type(tidy).__name__, tidy.shape)

# %% [markdown]
# **What to notice.** Two tables exist already. `df` is small and **wide** (one row per logged step, one column per measurement). `tidy` is **long** (one row per single measurement). Most of this notebook is about the difference.

# %% [markdown]
# ## 1. Load, look, check types (lesson entries 1–3)
#
# **JSONL** is a text file with one JSON object per line. `pd.read_json(path, lines=True)` turns each line into a row and each key into a column. A `DataFrame`'s `shape` is `(rows, columns)`. `dtypes` lists each column's type: `int64` is a whole number, `float64` a number with a fractional part.
#
# Before the lesson's entries, the cell prints the first line of the raw file, so you can see what a row was before it was a row.
#
# **Say it aloud:** `df[["step", "train_loss"]].head(2)` is "from df, the columns step and train loss, first two rows". The double brackets are a *list* of column names inside the selection brackets.
#
# **Predict first:** the first line of the file is one JSON object. How many keys must it have for `df.shape` to be `(6, 6)`?

# %%
first_line = Path("runs/36/seed-0/metrics.jsonl").read_text(encoding="utf-8").splitlines()[0]
print("first line of runs/36/seed-0/metrics.jsonl:")
print(" ", first_line)
print("keys:", list(json.loads(first_line)), "\n")

for number in (1, 2, 3):
    entry(number)
print("the whole table (what one row represents: one evaluation point of one training run):")
print(df.to_string(index=False))

# %% [markdown]
# **What to notice.** Each key of the JSON line became a column, and the file's lines became the rows. The lesson's rule before any analysis: say what one row represents. Here it is "the state of one run at one logged step".

# %% [markdown]
# ## 2. Select columns, filter rows, sort (lesson entries 4, 5, 7)
#
# **Selecting** keeps some columns. **Filtering** keeps the rows where a condition is true: `df.step >= 250` is a column of `True`/`False` values (a **mask**), and `df.loc[mask, columns]` keeps the `True` rows and the named columns. **Sorting** reorders rows by a column.
#
# **Say it aloud:** `df.loc[df.step >= 250, ["step", "val_loss"]]` is "the rows of df where step is at least two hundred fifty, columns step and val loss".
#
# **Predict first:** the steps are 50, 100, ..., 300. How many rows pass `step >= 250`? Which step has the smallest validation loss?

# %%
for number in (4, 5, 7):
    entry(number)

threshold = 150                         # <- edit me
columns = ["step", "val_loss", "lr"]    # <- edit me: any of the columns printed above
sort_by = "val_loss"                    # <- edit me

mask = df.step >= threshold
print(f"the mask df.step >= {threshold}:", mask.tolist(), f"-> {int(mask.sum())} of {len(df)} rows kept")
print(df.loc[mask, columns].sort_values(sort_by).to_string(index=False))

# %% [markdown]
# **What to notice.** The mask has one `True`/`False` per row; filtering is "keep the `True` rows". The count of kept rows is the number of `True` values. Sorting by validation loss puts the best evaluation first, which here is the last step.

# %% [markdown]
# ## 3. From nested records to a long table: `flatten` and `logs_to_table`
#
# Real logs are nested (a dictionary inside a dictionary, a list inside that). The lesson's `flatten` walks a record and yields one `(name, value)` pair per leaf, joining nested names with dots and list positions with `[i]`. `logs_to_table(directory)` applies that to every `.json` and `.jsonl` file under a folder and keeps the **numeric** leaves, one per row, with columns `run`, `source`, `record`, `step`, `metric`, `value`.
#
# The cell flattens a record you can edit, then builds a tiny log folder in `$TMP` and converts it.
#
# **Say it aloud:** "long format: one row per measurement, with a column that says which metric it is."
#
# **Predict first:** the record below has a string, a boolean, and numbers at several depths. How many rows will it contribute to the long table? (`step` is kept as its own column, not as a metric.)

# %%
record = {"step": 10, "loss": 2.5, "note": "warmup", "ok": True,
          "opt": {"lr": 0.001, "betas": [0.9, 0.95]}}                    # <- edit me

print("flatten(record):")
for name, value in ltt.flatten(record):
    print(f"   {name:<14} {value!r:<10} {type(value).__name__}")

my_logs = TMP / "my_logs"
(my_logs / "run_a").mkdir(parents=True)
(my_logs / "run_a" / "metrics.jsonl").write_text(
    json.dumps(record) + "\n" + json.dumps({"step": 20, "loss": 2.1, "opt": {"lr": 0.001}}) + "\n", encoding="utf-8")
small = ltt.logs_to_table(my_logs)
print("\nlogs_to_table($TMP/my_logs):")
print(small.to_string(index=False))
print("rows:", len(small), "| metrics:", sorted(small.metric.unique()))

# %% [markdown]
# **What to notice.** Text (`note`) and booleans (`ok`) are dropped: the table holds numeric measurements only. `step` became a column of its own. Each remaining number is one row, labelled by its dotted name, and `source` and `record` say which file and which line it came from, so every value can be traced back (its **provenance**).

# %% [markdown]
# ## 4. The archived multi-GPU logs as a long table: group and pivot (lesson entries 6, 9, 12)
#
# `tidy` is `logs_to_table("runs/multigpu")`. **Groupby** gathers the rows that share a label and reduces each group to one number (here the mean). **Pivot** turns long back into wide: one column per metric.
#
# **Say it aloud:** `tidy.groupby("metric").value.mean()` is "group tidy by metric, take the value column, and average it within each group".
#
# **Predict first:** `tidy` has 3 metrics and every record has all 3. If the pivoted table has one row per record, how many rows will it have?

# %%
print("first rows of tidy:")
print(tidy.head(4).to_string(index=False))
print(f"\nrows = {len(tidy)}, sources = {tidy.source.nunique()}, metrics = {tidy.metric.nunique()}"
      f"  (the lesson's converter prints: rows={len(tidy)} sources={tidy.source.nunique()} metrics={tidy.metric.nunique()})")
print("rows per source:", tidy.groupby("source").size().to_dict(), "\n")

for number in (6, 9, 12):
    entry(number)

wide = tidy.pivot(index=["source", "record", "step"], columns="metric", values="value")
print("the pivoted (wide) table, first rows:")
print(wide.head(3).to_string())
print(f"rows of long table / number of metrics = {len(tidy)} / {tidy.metric.nunique()} = {len(tidy) // tidy.metric.nunique()} = rows of wide table: {len(wide)}")

# %% [markdown]
# **What to notice.** Long has one row per (record, metric); wide has one row per record, so it is shorter by the number of metrics. The lesson's gotcha for entry 6 applies: the mean of `loss` over *all* sources pools different runs and weights longer runs more heavily; it demonstrates the syntax, it is not a fair comparison. Entry 12 reads a *different* folder (`runs/multigpu2`), which is why its source names differ from those of `tidy`.

# %% [markdown]
# ## 5. Merge safely, count missing values, measure memory (lesson entries 8, 10, 11)
#
# A **merge** (a join) matches rows of two tables through a shared **key** column. `validate="one_to_one"` makes pandas check that the key is unique on both sides and raise an error if it is not. Without it, a duplicated key silently multiplies rows.
#
# **Say it aloud:** `left.merge(right, on="step", validate="one_to_one")` is "merge left with right on step, and insist each step appears once on each side".
#
# **Predict first:** the right-hand table below has the key `100` twice. Without `validate`, how many rows will the merge of a 2-row left table produce?

# %%
for number in (8, 11, 10):
    entry(number)

left = pd.DataFrame({"step": [50, 100], "val_loss": [3.4, 3.1]})
right = pd.DataFrame({"step": [50, 100, 100], "lr": [0.001, 0.001, 0.002]})      # <- edit me: remove the duplicate 100
unchecked = left.merge(right, on="step")
print(f"left has {len(left)} rows, right has {len(right)} rows; unchecked merge has {len(unchecked)} rows:")
print(unchecked.to_string(index=False))
try:
    left.merge(right, on="step", validate="one_to_one")
    print("validate='one_to_one' accepted the merge")
except pd.errors.MergeError as error:
    print("validate='one_to_one' refused it: MergeError:", error)

# %% [markdown]
# **What to notice.** The unchecked merge produced more rows than the left table had: step 100 now appears once per matching right-hand row, and any later mean would count it more than once. With `validate` the mistake becomes an error at the line that caused it. Entry 10's two byte counts show that storing a repeated label as a `category` (a small table of distinct labels plus integer codes) takes less memory than storing the text in every row.

# %% [markdown]
# ## 6. The same questions in SQL (lesson entries 13–17)
#
# **SQL** is a language for asking questions of tables. DuckDB runs SQL directly on a pandas table that has been *registered* under a name: the script registered `df` as `metrics` and `tidy` as `tidy`. The pieces of a query, in the order they are written:
#
# `SELECT` columns · `FROM` table · `WHERE` row condition · `GROUP BY` label · `ORDER BY` column · `LIMIT` n
#
# **Say it aloud:** `SELECT step, val_loss FROM metrics WHERE step >= 250 ORDER BY step` is "select step and val loss from metrics where step is at least two hundred fifty, ordered by step".
#
# **Predict first:** entry 14 is entry 5 in SQL and entry 15 is entry 6 in SQL. Will the numbers be identical?

# %%
for number in (13, 14, 15, 16, 17):
    entry(number)

pairs = [("filter (entries 5 and 14)", df.loc[df.step >= 250, ["step", "val_loss"]].reset_index(drop=True),
          con.sql("SELECT step, val_loss FROM metrics WHERE step >= 250 ORDER BY step").df()),
         ("group mean (entries 6 and 15)", tidy.groupby("metric").value.mean().reset_index(drop=True).to_frame("mean"),
          con.sql("SELECT avg(value) AS mean FROM tidy GROUP BY metric ORDER BY metric").df())]
for label, from_pandas, from_sql in pairs:
    same = np.allclose(from_pandas.to_numpy(dtype=float), from_sql.to_numpy(dtype=float), rtol=1e-12, atol=0)
    print(f"pandas and SQL agree on {label}: {same}")

# %% [markdown]
# **What to notice.** Same tables, same questions, same numbers; only the spelling differs. Entry 17 is a **window function**: `lag(val_loss) OVER (ORDER BY step)` is "the value of val_loss on the previous row when ordered by step", so the query prints the change from one evaluation to the next. The first row has no previous row, hence `NaN` ("not a number", the marker for a missing value).
#
# Now your own query. The two tables are `metrics` (columns: the ones printed in section 1) and `tidy` (columns `run, source, record, step, metric, value`).
#
# **Predict first:** the stored query asks for the smallest and the final loss per source. Which source do you expect to have the most rows?

# %%
my_query = """
SELECT source,
       count(*)             AS n_rows,
       round(min(value), 4) AS lowest_loss,
       max(step)            AS last_step
FROM tidy
WHERE metric = 'loss'
GROUP BY source
ORDER BY source
"""                                     # <- edit me

print(con.sql(my_query).df().to_string(index=False))

# %% [markdown]
# **What to notice.** `WHERE` filtered rows *before* grouping (only the `loss` rows are counted), and each output row is one group. If you ask for a column that is neither in `GROUP BY` nor inside an aggregate such as `min(...)`, DuckDB refuses the query, because it would not know which row's value to show.

# %% [markdown]
# ## 7. Save and reload: CSV, Parquet, SQLite (lesson entries 18, 19 and "SQLite in five lines")
#
# **CSV** is comma-separated text: readable anywhere, but it stores no types. **Parquet** is a typed, column-oriented, compressed binary format. DuckDB can query a Parquet file directly, without loading it into pandas first. **SQLite** is a small SQL database that ships with Python.
#
# **Say it aloud:** `tidy.to_parquet(path, index=False)` is "write tidy to a Parquet file at path, without the row index".
#
# **Predict first:** the same table is saved both ways. Which file is smaller? When each is read back, will the `step` column have the same dtype as in `tidy`?

# %%
for number in (18, 19):
    entry(number)
print("--- the lesson's SQLite demonstration (data_tools_demo.py sqlite) ---")
print(captured(dt.sqlite_demo), "<- the row count of the metrics table, as a one-item tuple\n")

sizes = {path.name: path.stat().st_size for path in sorted(TMP.glob("multi.*"))}
from_csv, from_parquet = pd.read_csv(TMP / "multi.csv"), pd.read_parquet(TMP / "multi.parquet")
print("file sizes in $TMP (bytes):", sizes, f"-> CSV is {sizes['multi.csv'] / sizes['multi.parquet']:.1f} times larger")
print("dtype of step  in tidy:", tidy.step.dtype, "| after CSV:", from_csv.step.dtype, "| after Parquet:", from_parquet.step.dtype)
print("values identical after Parquet:", from_parquet.equals(tidy), "| after CSV (values only):",
      bool(np.allclose(from_csv.value, tidy.value, rtol=0, atol=0)))

# %% [markdown]
# **What to notice.** The Parquet file is several times smaller and brings the column types back exactly. The CSV brings the *values* back but not the nullable integer type of `step`: that is the lesson's gotcha ("CSV does not preserve nullable integer types automatically; specify types when reading back").

# %% [markdown]
# ## 8. Plot from the table (lesson entry 20), then plot the long table by group
#
# Entry 20 draws training and validation loss against step and saves `loss.png`. The cell runs the entry (the file goes to `$TMP`), switches matplotlib back to the notebook's inline backend, and draws the same picture under the cell with columns you can change.
#
# **Say it aloud:** `df.plot(x="step", y=["train_loss", "val_loss"])` is "plot the train loss and val loss columns of df against the step column".
#
# **Predict first:** which of the two curves do you expect to be lower at the last step, the training loss or the validation loss?

# %%
entry(20, show_code=False)
# %matplotlib inline

y_columns = ["train_loss", "val_loss"]  # <- edit me: try ["lr"] or ["tokens_per_second"]

ax = df.plot(x="step", y=y_columns, marker="o", figsize=(6.5, 3.8))
ax.set_xlabel("Optimizer step (count)"); ax.set_ylabel("loss (nats)" if "loss" in y_columns[0] else y_columns[0])
ax.set_title("runs/36/seed-0: one archived training run"); ax.grid(alpha=0.3)
plt.show()
print(df[["step"] + y_columns].tail(1).to_string(index=False))

# %% [markdown]
# **What to notice.** One call drew both columns because the table is wide: one column per curve. The last row of the table is printed under the figure so that the reading of the final point can be checked against a number.
#
# The long table needs one more step: choose a metric, then draw one line per source. The lesson's warning is the reason for the legend: these sources are different multi-GPU runs, and a chart that merged them into one unlabelled line would hide that.
#
# **Predict first:** how many lines will the next plot have?

# %%
metric = "loss"                         # <- edit me: one of the metrics printed in section 4
sources = sorted(tidy.source.unique())  # <- edit me: a shorter list draws fewer runs

fig, ax = plt.subplots(figsize=(7.5, 4))
for source in sources:
    rows = tidy[(tidy.metric == metric) & (tidy.source == source)].sort_values("step")
    ax.plot(rows.step, rows.value, label=f"{source} ({len(rows)} points)")
ax.set_xlabel("Optimizer step (count)"); ax.set_ylabel(metric)
ax.set_title(f"runs/multigpu: '{metric}' per source file"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
plt.show()
print("lines drawn:", len(sources))

# %% [markdown]
# **What to notice.** One line per source file, each with its own number of points. The filter `(tidy.metric == metric) & (tidy.source == source)` combines two masks with `&` ("and"); each mask needs its own parentheses.

# %% [markdown]
# ## 9. The lesson's experiment: pandas `groupby` versus DuckDB on a million rows
#
# The lesson's `benchmark()` builds a seeded table of one million rows in 100 groups, checks that both engines compute the same group means, then times each engine five times and prints the **median** (the middle of the sorted timings). It also times reading the CSV and the Parquet file written by entry 18. The lesson's research move is to run the whole thing three times and ask whether one engine wins *every* run by more than its own run-to-run movement.
#
# The lesson uses three fresh processes; this cell calls `dt.benchmark()` several times in one process, which is close but not identical (the second and later calls find memory already warm).
#
# **Say it aloud:** "median of five timings; range of the medians across runs."
#
# **Predict first** (the lesson's prediction): name the engine you expect to win, and yes or no: "it wins every run, and its lead is larger than the spread of its own medians."

# %%
runs = 3                                # <- edit me

results = {"pandas": [], "duckdb": [], "csv": [], "parquet": []}
for run in range(1, runs + 1):
    text = captured(dt.benchmark)
    if run == 1:
        print("output of the first run:\n" + text + "\n")
    for line in text.splitlines():
        label, _, rest = line.partition(" ")
        if label in results:
            results[label].append(float(rest.split("=")[1].split()[0]))

print(f"{'what':<8} " + " ".join(f"{'run ' + str(i) + ' (ms)':>12}" for i in range(1, runs + 1)) + f" {'range (ms)':>16}")
for label, values in results.items():
    print(f"{label:<8} " + " ".join(f"{1000 * v:>12.3f}" for v in values) + f" {1000 * min(values):>7.3f}-{1000 * max(values):<8.3f}")
wins = sum(d < p for p, d in zip(results["pandas"], results["duckdb"]))
separated = max(results["duckdb"]) < min(results["pandas"]) or max(results["pandas"]) < min(results["duckdb"])
print(f"\nDuckDB was faster in {wins} of {runs} runs; the two engines' ranges are separated (no overlap): {separated}")

fig, ax = plt.subplots(figsize=(6.5, 3.6))
for position, label in enumerate(("pandas", "duckdb")):
    ax.plot([position] * runs, [1000 * v for v in results[label]], "o", markersize=9, alpha=0.7)
ax.set_xticks([0, 1]); ax.set_xticklabels(["pandas groupby", "DuckDB GROUP BY"]); ax.set_xlim(-0.6, 1.6); ax.set_ylim(bottom=0)
ax.set_ylabel("median time of 5 calls (ms)"); ax.set_title("Group mean of 1,000,000 rows: one dot per run"); ax.grid(alpha=0.3)
plt.show()

# %% [markdown]
# **What to notice.** These are timings, so the numbers differ on every run and every machine; read your own table. The decision rule is the lesson's: a winner counts only if it wins every run *and* the two ranges do not overlap (the last printed line tests both). The lesson records that the answer changed with library versions: with the versions of its first recording the ranges overlapped and there was no winner; with the newer versions of its later re-run DuckDB won every run. The line "means agree" in the first run's output matters more than either timing: a speed comparison between two engines that compute different answers is worthless.

# %% [markdown]
# ## Try it
#
# Four exercises. Predict, then run the answer cell.
#
# ### Try it 1: the step where validation loss improved the most
# Using pandas only: for each step, compute the change in `val_loss` from the previous step, and find the step with the largest drop. Predict whether it is an early or a late step.

# %%
changes = df[["step", "val_loss"]].copy()
changes["change"] = changes.val_loss.diff()          # .diff() is "this row minus the previous row" (pandas' lag)
print(changes.round(4).to_string(index=False))
best = changes.loc[changes.change.idxmin()]          # <- edit me: idxmax() finds the smallest improvement instead
print(f"largest drop: {best.change:.4f} arriving at step {int(best.step)}")

# %% [markdown]
# **Worked answer.** `.diff()` is the pandas spelling of SQL's `val_loss - lag(val_loss) OVER (ORDER BY step)` from entry 17; the first three changes match that entry's output. The first row is `NaN` because it has no previous row. Loss falls fastest early in training, so the largest drop is at an early step.
#
# ### Try it 2: a fair per-source mean instead of a pooled one
# Entry 6 pools all sources. Predict whether the mean loss differs between sources, then compute the mean per source.

# %%
per_source = tidy[tidy.metric == "loss"].groupby("source").value.agg(["count", "mean", "min"]).round(4)   # <- edit me
print(per_source.to_string())
pooled = tidy[tidy.metric == "loss"].value.mean()
print(f"\npooled mean (entry 6's number for loss): {pooled:.4f}; mean of the per-source means: {per_source['mean'].mean():.4f}")

# %% [markdown]
# **Worked answer.** `groupby("source")` gives each run its own row. The pooled mean and the mean of the per-source means are equal only when every source has the same number of rows; when the counts differ, the pooled mean leans toward the longer runs. That is the lesson's gotcha, visible in numbers.
#
# ### Try it 3: write the same thing in SQL
# Write a query that returns, for the `metrics` table, the step with the lowest `val_loss` (entry 7 in SQL). Predict the answer from section 2.

# %%
answer_query = "SELECT step, val_loss FROM metrics ORDER BY val_loss LIMIT 1"      # <- edit me
print(con.sql(answer_query).df().to_string(index=False))
print("pandas says:", df.sort_values("val_loss")[["step", "val_loss"]].head(1).to_dict("records"))

# %% [markdown]
# **Worked answer.** "Smallest" is "sort ascending and take the first row": `ORDER BY val_loss LIMIT 1`. `ORDER BY val_loss DESC` would give the largest.
#
# ### Try it 4: what does `flatten` do with a list of records?
# Predict the names `flatten` yields for the nested value below, then check.

# %%
nested = {"eval": [{"acc": 0.5}, {"acc": 0.75}], "step": 3}        # <- edit me
for name, value in ltt.flatten(nested):
    print(f"{name:<14} {value}")

# %% [markdown]
# **Worked answer.** A list contributes its position in square brackets and a dictionary contributes its key after a dot, so the two accuracies get different names (`eval[0].acc`, `eval[1].acc`) and stay distinguishable in the long table.

# %% [markdown]
# ## Clean up

# %%
con.unregister("big")
TMP_HOLDER.cleanup()
print("temporary folder still exists:", TMP.exists())
