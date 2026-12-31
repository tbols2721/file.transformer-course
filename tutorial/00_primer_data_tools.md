# Day 0 primer: data tools

> **Time:** ~90 min · **You need:** the laptop, this repository, `.venv/bin/python`, pandas, PyArrow and DuckDB · **Deep dive:** Chapters 39, 42 and 36. · notebook: [notebooks/nb00p_data_tools.ipynb](../notebooks/nb00p_data_tools.ipynb)

Today you will turn training logs into a table, ask the same question in Python and SQL, and save a plot. You do not need a GPU. A log is a file of observations written while a program runs. A metric is a measured quantity such as loss or elapsed time. Loss describes prediction error under a particular training objective; smaller values are useful only when the objective and evaluation conditions match. This primer teaches you to handle the observations, not to declare a winning model from an attractive curve.

Use the laptop repository at `/home/learner/Research/file.transformer`. The Spark copy is at `~/file.transformer` when you are logged into `learner@192.0.2.11`. A pathname belongs to the machine running the command. The laptop's long path is not a command to type on the Spark. Keep the original logs unchanged and put today's derived files in `work/day0/p0i/`.

## 1. Mental model

> **Model:** a table gives each observation a row and each property a named column.
>
> `JSONL / JSON logs → table → question → smaller table → CSV / Parquet / plot`
>
> **Misconception:** a spreadsheet-shaped object automatically contains comparable observations. It does not: different metrics, datasets and runs can have different meanings.
>
> **One-command proof [run here]:** `.venv/bin/python code/day0/data_tools_demo.py 1`
>
> **Output [run here]:** `(6, 6)`

A DataFrame is pandas' table object: rows have an index, columns have names, and each column has a data type. pandas is a Python package for manipulating tables. An index is a row label, not necessarily an experiment identifier. Here the shape means rows followed by columns. The actual observations came from `runs/36/seed-0/metrics.jsonl`. JSON, JavaScript Object Notation, represents named values with dictionaries and lists. JSONL stores one JSON value per line; it lets a training program append observations without rewriting the whole file.

“Tidy” means each variable occupies a column and each observation occupies a row (Hadley Wickham, [“Tidy Data”](https://www.jstatsoft.org/article/view/v059i10), *Journal of Statistical Software* 59(10), 2014). We use a long table: `run, source, record, step, metric, value`. A record is one source observation; step is the training update when present. Source preserves the filename. A row then means one numeric metric at one record in one file. A wide table instead puts loss and learning rate in separate columns. Both layouts are useful; name the observation unit before transforming either.

`code/day0/logs_to_table.py` recursively reads JSONL and JSON files in a directory. It supports arrays of records, single objects and nested numeric fields, flattening nested names with dots and list positions with brackets. It keeps only numeric leaves, excludes booleans, and stores absent steps as nullable integers. Text descriptions remain in the original logs. It does not infer that a field called loss is validation loss. It reports malformed input with its filename rather than silently skipping damaged evidence. Empty directories yield an empty table with the same columns.

## 2. The 20 things you will use every day

Each entry has a short executable command and its real output. The companion script contains the Python expression shown underneath. Run from the repository root. It loads the same original files on each invocation, so these commands do not depend on hidden notebook state. Its DuckDB connection is an in-memory database, meaning its temporary tables disappear when the Python process exits. Entries that save files write only derived files under today's output directory.

### 1. Load JSONL

Read a line-delimited file into a DataFrame. `lines=True` tells pandas this is JSONL, rather than one JSON array ([from docs](https://pandas.pydata.org/docs/reference/api/pandas.read_json.html)).
Command **[run here]**: `.venv/bin/python code/day0/data_tools_demo.py 1`
Python executed: `print(df.shape)`
Output **[run here]**:
```text
(6, 6)
```
Gotcha: Do not omit lines=True for metrics.jsonl; the file format matters.

### 2. Inspect rows

Head means the first rows. Selecting step and loss keeps this first inspection small enough to read.
Command **[run here]**: `.venv/bin/python code/day0/data_tools_demo.py 2`
Python executed: `print(df[['step','train_loss']].head(2).to_string(index=False))`
Output **[run here]**:
```text
 step  train_loss
   50    3.311660
  100    3.073495
```
Gotcha: A preview can hide late failures; inspect the tail too.

### 3. Inspect types

A dtype is a column’s representation: integer, floating point, text or another type. Float values can represent fractional losses.
Command **[run here]**: `.venv/bin/python code/day0/data_tools_demo.py 3`
Python executed: `print(df[['step','train_loss']].dtypes.to_string())`
Output **[run here]**:
```text
step            int64
train_loss    float64
```
Gotcha: Numeric-looking strings are still strings until converted.

### 4. Select columns

Double brackets select a table of named columns. Tail means the final rows in current order.
Command **[run here]**: `.venv/bin/python code/day0/data_tools_demo.py 4`
Python executed: `print(df[['step','val_loss']].tail(1).to_string(index=False))`
Output **[run here]**:
```text
 step  val_loss
  300  2.729665
```
Gotcha: Last row means file order, not automatically latest timestamp.

### 5. Filter rows

A Boolean mask is a true-or-false decision per row. loc selects matching rows and the requested columns.
Command **[run here]**: `.venv/bin/python code/day0/data_tools_demo.py 5`
Python executed: `print(df.loc[df.step >= 250, ['step','val_loss']].to_string(index=False))`
Output **[run here]**:
```text
 step  val_loss
  250  2.743702
  300  2.729665
```
Gotcha: Use & with parenthesized pandas conditions; Python and is not a rowwise operator.

### 6. Group observations

Groupby gathers equal labels and applies a reduction, such as mean, to each group. Here it combines metric values in the multi-GPU logs.
Command **[run here]**: `.venv/bin/python code/day0/data_tools_demo.py 6`
Python executed: `print(tidy.groupby('metric').value.mean().round(4).to_string())`
Output **[run here]**:
```text
metric
gnorm    2.5240
loss     2.6036
lr       0.0006
```
Gotcha: Pooling steps across runs weights longer runs more heavily; this is a syntax lesson, not a fair comparison.

### 7. Sort results

Sorting orders rows by a named value. This finds the lowest recorded validation loss within one trajectory.
Command **[run here]**: `.venv/bin/python code/day0/data_tools_demo.py 7`
Python executed: `print(df.sort_values('val_loss')[['step','val_loss']].head(1).to_string(index=False))`
Output **[run here]**:
```text
 step  val_loss
  300  2.729665
```
Gotcha: Choosing the best step after looking at all results is a selection decision; report that protocol.

### 8. Merge safely

A merge is a join: match rows through a shared key, here step. one_to_one checks that each side has unique keys ([from docs](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.merge.html)).
Command **[run here]**: `.venv/bin/python code/day0/data_tools_demo.py 8`
Python executed: `print(df[['step','val_loss']].merge(df[['step','lr']],on='step',validate='one_to_one').tail(1).to_string(index=False))`
Output **[run here]**:
```text
 step  val_loss     lr
  300  2.729665 0.0001
```
Gotcha: Duplicate keys multiply rows; do not remove the validation merely to make an error disappear.

### 9. Pivot to wide

Pivot rotates metric labels into columns. The combined source, record and step key preserves the observation identity.
Command **[run here]**: `.venv/bin/python code/day0/data_tools_demo.py 9`
Python executed: `print(tidy.pivot(index=['source','record','step'], columns='metric', values='value').shape)`
Output **[run here]**:
```text
(320, 3)
```
Gotcha: Duplicate keys make pivot fail; decide whether they are repeats or damaged data before aggregating.

### 10. Measure memory

Deep memory accounting includes text storage. A category stores repeated labels through a dictionary of distinct values.
Command **[run here]**: `.venv/bin/python code/day0/data_tools_demo.py 10`
Python executed: `print('bytes=', int(tidy.memory_usage(deep=True).sum())); compact=tidy.copy(); compact['metric']=compact.metric.astype('category'); print('category_bytes=',int(compact.memory_usage(deep=True).sum()))`
Output **[run here]**:
```text
bytes= 61312
category_bytes= 51108
```
Gotcha: A compact dtype can discard precision or overflow; never downcast measurements blindly.

### 11. Count missing values

isna marks missing values; sum counts the true values in each column. A missing observation is different from zero loss.
Command **[run here]**: `.venv/bin/python code/day0/data_tools_demo.py 11`
Python executed: `print(df[['step','val_loss']].isna().sum().to_string())`
Output **[run here]**:
```text
step        0
val_loss    0
```
Gotcha: Do not fill missing validation values with zero: that invents a perfect model.

### 12. Read JSON arrays

The converter also reads JSON arrays from runs/multigpu2. Grouping by source audits where the rows came from.
Command **[run here]**: `.venv/bin/python code/day0/data_tools_demo.py 12`
Python executed: `print(logs_to_table('runs/multigpu2').groupby('source').size().to_string())`
Output **[run here]**:
```text
source
big-ddp-1.json     180
big-ddp-2.json     180
big-ddp-4.json     180
big-fsdp-2.json     60
```
Gotcha: Run-directory names do not prove hardware identity; retain the session logs and configurations.

### 13. SQL SELECT

SQL is Structured Query Language, a way to describe the table result you want. SELECT names columns and LIMIT caps output.
Command **[run here]**: `.venv/bin/python code/day0/data_tools_demo.py 13`
Python executed: `print(con.sql('SELECT step, train_loss FROM metrics ORDER BY step LIMIT 2').df().to_string(index=False))`
Output **[run here]**:
```text
 step  train_loss
   50    3.311660
  100    3.073495
```
Gotcha: Without ORDER BY, SQL does not promise row order.

### 14. SQL WHERE

WHERE filters individual rows before aggregation. This asks exactly the same late-step question as pandas loc.
Command **[run here]**: `.venv/bin/python code/day0/data_tools_demo.py 14`
Python executed: `print(con.sql('SELECT step, val_loss FROM metrics WHERE step >= 250 ORDER BY step').df().to_string(index=False))`
Output **[run here]**:
```text
 step  val_loss
  250  2.743702
  300  2.729665
```
Gotcha: SQL uses AND for conditions and = for equality; Python syntax differs.

### 15. SQL GROUP BY

GROUP BY collects equal labels; avg computes their arithmetic mean. AS gives a result column a readable name.
Command **[run here]**: `.venv/bin/python code/day0/data_tools_demo.py 15`
Python executed: `print(con.sql('SELECT metric, round(avg(value),4) AS mean FROM tidy GROUP BY metric ORDER BY metric').df().to_string(index=False))`
Output **[run here]**:
```text
metric   mean
 gnorm 2.5240
  loss 2.6036
    lr 0.0006
```
Gotcha: An average of different metrics is meaningless; group through meaningful units.

### 16. SQL JOIN

JOIN combines rows with matching keys. Aliases a and b are short names for the two input relations.
Command **[run here]**: `.venv/bin/python code/day0/data_tools_demo.py 16`
Python executed: `print(con.sql('SELECT a.step,a.val_loss,b.lr FROM metrics a JOIN metrics b ON a.step=b.step ORDER BY a.step DESC LIMIT 1').df().to_string(index=False))`
Output **[run here]**:
```text
 step  val_loss     lr
  300  2.729665 0.0001
```
Gotcha: A SQL join also multiplies duplicates; uniqueness is your responsibility.

### 17. SQL window

A window function calculates across related rows while retaining each row. lag reads the previous loss in step order.
Command **[run here]**: `.venv/bin/python code/day0/data_tools_demo.py 17`
Python executed: `print(con.sql('SELECT step, round(val_loss-lag(val_loss) OVER (ORDER BY step),4) AS change FROM metrics ORDER BY step LIMIT 3').df().to_string(index=False))`
Output **[run here]**:
```text
 step  change
   50     NaN
  100 -0.2679
  150 -0.2192
```
Gotcha: The first change has no predecessor, so NULL becomes NaN in pandas.

### 18. Write CSV and Parquet

CSV is comma-separated text; Parquet is a typed column-oriented file format. Both saves contain the same tidy observations.
Command **[run here]**: `.venv/bin/python code/day0/data_tools_demo.py 18`
Python executed: `tidy.to_csv(OUT/'multi.csv',index=False); tidy.to_parquet(OUT/'multi.parquet',index=False); print('csv_bytes=',(OUT/'multi.csv').stat().st_size,'parquet_bytes=',(OUT/'multi.parquet').stat().st_size)`
Output **[run here]**:
```text
csv_bytes= 41044 parquet_bytes= 11553
```
Gotcha: CSV does not preserve nullable integer types automatically; specify types when reading back.

### 19. Query Parquet directly

DuckDB can query a Parquet file directly without first loading it through pandas. count counts rows.
Command **[run here]**: `.venv/bin/python code/day0/data_tools_demo.py 19`
Python executed: `print(con.sql("SELECT count(*) AS rows FROM read_parquet('work/day0/p0i/multi.parquet')").df().to_string(index=False))`
Output **[run here]**:
```text
 rows
  960
```
Gotcha: A relative file path is resolved from the process working directory. This entry's query names `work/day0/p0i/multi.parquet`, the file entry 18 wrote, so run entry 18 first; the author's saved copy, `runs/day0/p0i/multi.parquet`, holds the same 960 rows. Reading a Parquet file inside `FROM` is DuckDB's documented route ([from docs](https://duckdb.org/docs/2.0/data/parquet/overview.html)).

### 20. Plot from pandas

pandas plotting delegates drawing to Matplotlib. The Agg backend writes a file without needing a desktop window.
Command **[run here]**: `.venv/bin/python code/day0/data_tools_demo.py 20`
Python executed: `import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; ax=df.plot(x='step',y=['train_loss','val_loss']); ax.set_ylabel('loss (nats)'); plt.savefig(OUT/'loss.png'); plt.close(); print('wrote', (OUT/'loss.png').as_posix())`
Output **[run here]**:
```text
wrote work/day0/p0i/loss.png
```
Gotcha: Axis labels and units matter; a curve alone cannot tell the reader what was measured. The printed line names the file the script saved; the author's copy is `runs/day0/p0i/loss.png`.

## 3. Do it now: a 30-minute sequence

**First ten minutes: locate the evidence.** Open a terminal, change to the laptop repo and confirm the Python environment. A virtual environment is a directory holding project-specific Python packages; calling its Python explicitly avoids accidentally using another installation. pandas and PyArrow were already installed here. DuckDB was missing, so this installation was executed successfully:

```bash
# [run here]
UV_CACHE_DIR=/tmp/day0-uv-cache uv pip install --python .venv/bin/python duckdb
```

Output excerpt **[run here]**:
```text
Installed 1 package in 25ms
 + duckdb==1.5.6
```

The cache is where a package manager keeps downloaded files for reuse. The default cache was read-only in this authoring session; the environment variable directs it to a writable temporary directory. A hardlink warning means uv used a file copy instead of linking cached bytes. You do not need to change system Python or install anything with sudo.

Run entries one through five. Say what a row represents before proceeding. Then run entry twelve and inspect the source names. Distributed training uses multiple processes to cooperate on updates; DDP means distributed data parallel training. FSDP means fully sharded data parallel training. You do not need those algorithms today: you need to avoid accidentally mixing their logs with one seed's validation trajectory. Chapter 36 §36.7 explains the algorithms and §36.8 explains these real sessions.

**Next ten minutes: preserve a reusable table.** Type this exact converter invocation on the laptop:

```bash
# [run here]
.venv/bin/python code/day0/logs_to_table.py runs/multigpu --out work/day0/p0i/tidy.parquet
```

Output **[run here]**:
```text
rows=960 sources=4 metrics=3
wrote work/day0/p0i/tidy.parquet
```

Read the converter source. `rglob` walks through subdirectories. The order is sorted for repeatability. The output value column uses floating point for numeric measurements; extremely large integer counters can lose exactness in that representation. Preserve the originals when exact integer identity matters. `step` is separate and nullable, meaning it can represent “not supplied” without pretending the step was zero.

The output directory should sit outside the input tree when converting repeatedly. Otherwise an earlier derived JSON result could be treated as fresh input. This converter is a starting tool for any run directory, not a promise to understand every arbitrary application's schema. A dataset of images or checkpoints alone contains no numeric JSON observations and therefore yields no measurement rows. Never load executable checkpoint formats merely to inventory a directory.

Check the Spark without changing it. The ordinary SSH command failed during this session because of a local system configuration permission error. The following read-only command bypassed that configuration and succeeded:

```bash
# [run here; remote output run on the Spark]
ssh -F /dev/null -o BatchMode=yes learner@192.0.2.11 'cd ~/file.transformer && hostname && uname -m && test -d runs && echo runs-present'
```

Output **[run on the Spark]**:
```text
example-gpu-host
aarch64
runs-present
```

SSH means Secure Shell, an encrypted connection to another computer. BatchMode disallows interactive password prompts. `-F /dev/null` bypasses the laptop SSH configuration; it may also bypass a custom identity file or proxy, so prefer the normal command when your configuration works. This check shows that the remote run directory exists. It does not establish that its contents match the laptop. Downloading a selected log later needs a separate filename and provenance check; Chapter 27b §27b.6 teaches transfers.

**Final ten minutes: make the result visible.** Run entries eighteen through twenty. Open `work/day0/p0i/loss.png` in your file manager. You should see training and validation losses against recorded updates. Keep the generated CSV and Parquet alongside the figure. Explain aloud which input created the plot: it is the seed-zero Chapter 36 trajectory, while the saved multi table comes from the multi-GPU directory. Combining both into one unlabelled chart would hide that distinction.

A learning rate is the size factor applied to an optimizer update. The optimizer changes model parameters, the learned numbers inside a model. A validation set is data withheld from these updates. You may compare validation observations only when the held-out data and scoring method agree. This Day 0 sequence gives you a visible file and a traceable table, not a conclusion about which model generalizes best.

### SQL in 60 minutes: repeat the same questions

Use this as the focused route through the same examples within today's reading time, or repeat it as a separate practice session. Spend the opening part on SELECT and WHERE, the middle on GROUP BY and JOIN, and the final part on windows and file queries. A relation is SQL's table-like input. DuckDB is an embedded analytical database: your Python process runs it locally rather than contacting a database server ([from docs](https://duckdb.org/why_duckdb)). `con.register('metrics', df)` exposes the pandas table as a relation. Registration does not make a durable database file.

Read entries thirteen through nineteen in order. Type the expressions into a Python session after importing the companion script, or edit a copy under `work/day0/` to ask another question. Quoted SQL text is passed as an argument; Python does not interpret SELECT itself. A SQL string constant uses single quotes. An identifier needing protection uses double quotes, as with the benchmark column named group. A query result can become a DataFrame with `.df()`.

WHERE happens before grouping. To filter aggregate results, use HAVING after GROUP BY. An inner JOIN keeps matching keys; a LEFT JOIN retains every left row and fills unmatched right fields with NULL, SQL's missing-value marker. Before a comparison, count rows before and after the join and inspect unmatched identifiers. A window's ORDER BY belongs inside OVER when defining the predecessor; a final ORDER BY separately controls display. Filtering steps before calculating lag changes which row counts as the predecessor.

You have learned enough SQL when you can express a question in plain words, name its input rows, predict its columns, and verify it with a tiny pandas equivalent. Do not memorize every clause before asking your first useful question. Querying Parquet directly is especially convenient when you want a small summary from an on-disk table without creating an intermediate notebook object.

### SQLite in five lines

SQLite is an embedded database suited to small transactional records: a transaction is a set of changes committed together. This five-line body runs inside the companion script, where df is already loaded:

```python
# [run here: .venv/bin/python code/day0/data_tools_demo.py sqlite]
import sqlite3
db = sqlite3.connect(':memory:')
df.to_sql('metrics', db, index=False)
print(db.execute('SELECT count(*) FROM metrics').fetchone())
db.close()
```

Output **[run here]**: `(6,)`. The comma marks a one-element Python tuple. `:memory:` stores this database only until the connection closes ([from docs](https://www.sqlite.org/inmemorydb.html)). A filename instead gives persistent storage. SQLite is useful for a local catalog with keyed updates; DuckDB is useful for analytical scans and aggregations. Neither makes an unvalidated metric meaningful.

### Arrow, and choosing a tool

Arrow specifies typed columnar memory ([from docs](https://arrow.apache.org/docs/format/Columnar.html)): values from a column can be laid out in buffers rather than individual Python objects, with separate metadata and missing-value information. PyArrow is a Python implementation used here to write Parquet. Arrow describes memory exchange; Parquet describes durable columnar files ([from docs](https://parquet.apache.org/docs/overview/)). They are related, but naming one does not imply you have saved the other. Some operations can share buffers rather than copy them; conversion costs depend on types and the consuming library. For today's work, retain column names and dtypes when moving between tools, and measure memory rather than assuming “columnar” always means smaller.

| Need | Start with | Why |
|---|---|---|
| Inspect a few logs interactively | pandas | Familiar Python expressions and previews |
| Readable export to another person | CSV | Plain text; communicate types separately |
| Repeated analysis of typed tables | Parquet | Preserves column structure and supports selective reads |
| Aggregate several on-disk tables | DuckDB | SQL can read Parquet directly |
| Maintain a small editable catalog | SQLite | Transactions and keys fit local recordkeeping |
| Draw a loss trajectory | pandas + Matplotlib | Table and plot share column names |

This table answers a practical question (which tool fits which need), and its evidence is design, not measurement: no row says one tool is *faster*. Section 4 turns the speed question into an experiment and shows how much a single benchmark run can mislead.

Go deeper on plot design in [the graphing primer](00_primer_graphing.md). For data engineering, Chapter 39 §39.4 covers cleaning and §39.6 covers loader boundaries. Those concern training data; today we are handling measurement logs. Keep those two roles distinct in your directory names.

## 4. Research practice

### 🔬 Do: pandas groupby versus DuckDB

**Question.** On a seeded table of one million rows, is DuckDB's SQL aggregation faster than pandas' `groupby`, by more than the difference between two runs of the same command?

**Research move: a replication with a stated tolerance.** A benchmark that prints one median per engine invites you to declare a winner. Running the whole command three times, each in a fresh process, measures how much that median moves on its own. A winner counts only if it wins every run by more than that movement.

**Hypothesis and prediction (write both in your log before running).** Name the engine you expect to win, and predict yes/no: "it wins all three runs, and its lead in each run is larger than the spread of its own three medians."

**Design.** The independent variable is the aggregation engine. Held fixed: the same seeded table (seed 0, one million rows, 100 groups), the same group mean, DuckDB capped at four threads, five timed calls per engine after the data is built. A **seed** fixes the pseudo-random generator's starting state so the data can be regenerated. The **baseline** is pandas. This is synthetic data for a performance check, separate from the real logs above. The script first checks that both engines' means agree (relative and absolute tolerance 1e-12, which allows harmless rounding differences in floating-point sums); a disagreement voids the timing.

**Metric.** Median seconds per engine per run, measured with a monotonic timer (one that cannot jump backward when the wall clock is corrected).

**Variance source (the error bar).** The range of each engine's three run medians. Background load, frequency scaling and memory allocation differ between processes.

**Command [run here]** (run entry eighteen first, which writes the CSV and Parquet files; the loop takes a few seconds):

```bash
mkdir -p work/day0/data_tools
for i in 1 2 3; do
  OMP_NUM_THREADS=4 .venv/bin/python code/day0/data_tools_demo.py benchmark \
    | tee work/day0/data_tools/bench_run$i.txt
done
grep -h median_s work/day0/data_tools/bench_run*.txt
```

**Results table** (copy into your log):

| Engine | Run 1 median s | Run 2 | Run 3 | Range of medians | Won how many runs? |
|---|---|---|---|---|---|
| pandas | | | | | |
| DuckDB | | | | | |

<details><summary>Author's reference outputs (open after you have written your prediction and run yours)</summary>

The single run first recorded for this primer **[run here; this authoring run]**:

```text
pandas median_s=0.004805 rows=1000000
duckdb median_s=0.004608 rows=1000000
means agree within rtol=1e-12 atol=1e-12
csv warm_read_median_s=0.000451
parquet warm_read_median_s=0.000638
```

The three-run loop on the same laptop, 2026-10-06, `grep` lines only **[run here]**:

```text
pandas median_s=0.004952 rows=1000000
duckdb median_s=0.004905 rows=1000000
csv warm_read_median_s=0.000467
parquet warm_read_median_s=0.000685
pandas median_s=0.005088 rows=1000000
duckdb median_s=0.004939 rows=1000000
csv warm_read_median_s=0.000500
parquet warm_read_median_s=0.000946
pandas median_s=0.004743 rows=1000000
duckdb median_s=0.005102 rows=1000000
csv warm_read_median_s=0.000477
parquet warm_read_median_s=0.000898
```

Library versions change this result. A re-run of the same loop on the same laptop on 2026-12-08, with DuckDB 2.0.1 and pandas 3.1.2, printed pandas medians of 0.005306, 0.005649 and 0.005299 s and DuckDB medians of 0.001900, 0.002043 and 0.002232 s: DuckDB won all three runs by more than either range. The analysis below describes the 2026-10-06 runs with DuckDB 1.5.6.

DuckDB won the first two runs and lost the third. The engines' medians span 4.74–5.09 ms (pandas) and 4.61–5.10 ms (DuckDB, counting the first single run): the ranges overlap almost completely. At this size there is no winner. Had the author stopped at the first run, "DuckDB is 4% faster" would have gone into the log.

</details>

**Analysis questions.** Did one engine win every run? Is the lead larger than the range? The warmed CSV read is faster than the Parquet read here; is that also inside the noise, and why might Parquet's advantage only appear for larger or wider files?

**What would change your mind.** One engine winning all three runs by more than the spread of its own medians would support a real difference *for this table and these settings*. A winner that changes between runs means the single-run comparison was measuring noise.

**What this does not show.** Cold reads from disk or network (the file reads are warmed and the operating system may cache the bytes), larger tables, more groups, joins, or result conversion beyond what the script times. Do not extrapolate either result to every workload; change the input size or group count only as a separately logged experiment.

### 📓 Act: the researcher's log

Append an entry to your one Day 0 log, `work/day0/log.md`, in the [research log format](../code/research/research_log_template.md):

```text
### Day 0: data tools, pandas versus DuckDB
Date (with timezone), machine:
Question: on 1M seeded rows, does one engine win every run by more than the run-to-run range?
Prediction (written before running): winner ____ ; wins 3/3 beyond the range: yes / no
Result: pandas medians ____ s; DuckDB medians ____ s; means agree: ____ ; raw: work/day0/data_tools/bench_run{1,2,3}.txt
Surprise:
Prediction score (hit = engine and yes/no both right; near = one right; miss = neither): ____
Next (one change, e.g. 10M rows or 10,000 groups, with the seed and timing method fixed):
Critique and my response:
```

**Score the prediction** against the line you wrote before running. "No winner" is a legitimate outcome and a legitimate prediction.

**Open questions** (one line each):

1. At what table size does a difference appear, if any? Chapter 36 §36.4's experiment directories are how you would organise that sweep.
2. Should the benchmark time the conversion back to a pandas frame, given how you would use the result? [Chapter 32](32_profiling_and_optimization.md) discusses choosing what a timer includes.
3. How does this five-call median compare with how training throughput is reported? [Chapter 36 §36.1–36.5](36_experiments_one_gpu_to_many.md).

**Submit for critique.** Render the prompt, replace its `TASK:` line with the Day 0 variant from [critique_prompt.md](../code/research/critique_prompt.md), and ask for a review against [rubric.md](../code/research/rubric.md) dimensions 1 and 5:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY="$(sed -n '/^### Day 0: data tools/,$p' work/day0/log.md)" ABSTRACT=none RESULTS=none \
  RAW="$(cat work/day0/data_tools/bench_run*.txt)" > work/day0/data_tools_critique_prompt.txt
```

Record the critique and a three-line response (agree / disagree with evidence / next step) in the entry.

**Done when** this prints `ok` (it fails on a fresh clone):

```bash
test -s work/day0/data_tools/bench_run3.txt && test -s work/day0/data_tools_critique_prompt.txt \
  && sed -n '/^### Day 0: data tools/,/^### /p' work/day0/log.md | grep -Eq '^Prediction score[^:]*: *(hit|near|miss)' && echo ok
```

## 5. When it breaks

| Symptom | Likely cause | First action |
|---|---|---|
| ModuleNotFoundError | Wrong Python or missing package | Use .venv/bin/python; install into that environment |
| Trailing-data JSON error | JSONL read as one JSON value | Add lines=True or use the converter |
| Converter names a malformed file | Partial or invalid JSON | Inspect that file; preserve it before correcting |
| Empty table | No numeric JSON observations | Confirm directory and inspect input extensions |
| KeyError for a column | Different log schema | Print column names before selecting |
| Pivot or validated merge fails | Duplicate observation keys | Inspect duplicates; do not silently discard them |
| SQL table does not exist | Connection restarted or table not registered | Register the DataFrame in this connection |
| Spark SSH permission error | Local configuration rejected | Try the documented read-only bypass; see Chapter 27 |

## 6. Go deeper

| Next question | Chapter and section |
|---|---|
| What should a run directory contain? | [Chapter 36 §36.1](36_experiments_one_gpu_to_many.md#361-an-experiment-starts-with-a-question) |
| How do I compare repetitions fairly? | Chapter 36 §36.4–36.5 |
| What do the multi-GPU logs mean? | Chapter 36 §36.7–36.8 |
| How do I clean and pack training data? | [Chapter 39 §39.4–39.6](39_data_engineering.md) |
| How do I evaluate an experiment directory? | [Chapter 42 §42.8](42_evaluation.md) |
| Why is an attractive score insufficient? | Chapter 42 §42.1 and §42.4 |

## 7. ✅ Check yourself

1. What is one row in the converter output? **One numeric metric from one record, preserving its source and optional step.**
2. Why validate a merge? **Repeated keys can multiply rows and alter the comparison.**
3. Does Parquet always read faster than CSV? **No; measure your files, including setup and cache conditions.**
4. Why is the first lag change missing? **There is no predecessor in the ordered window.**
5. Is the lowest loss across all logs necessarily the best run? **No; objectives, datasets, steps and selection rules must match.**

## Sources

Accessed 2026-12-08. All twenty entries, the `sqlite` section, the converter command and the benchmark were re-run that day on the laptop (pandas 3.1.2, PyArrow 26.0.1, DuckDB 2.0.1); transcripts are `runs/review_20261208/aud-primers/py_c_net/data_tools.txt` and `data_tools_bench3.txt`.

**Primary sources**

1. *pandas.read_json*, pandas documentation, <https://pandas.pydata.org/docs/reference/api/pandas.read_json.html>. `lines`. Used in section 1 and entry 1.
2. *pandas.DataFrame.merge*, pandas documentation, <https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.merge.html>. `validate="one_to_one"`. Used in entry 8.
3. *Why DuckDB*, DuckDB Foundation, <https://duckdb.org/why_duckdb>. In-process, no server, analytical workloads. Used in “SQL in 60 minutes”.
4. *Reading and Writing Parquet Files*, DuckDB 2.0 documentation, <https://duckdb.org/docs/2.0/data/parquet/overview.html>. `read_parquet` in `FROM`. Used in entry 19.
5. *In-Memory Databases*, SQLite, <https://www.sqlite.org/inmemorydb.html>. `:memory:`. Used in “SQLite in five lines”.
6. *Arrow Columnar Format*, Apache Arrow, <https://arrow.apache.org/docs/format/Columnar.html>. In-memory layout and validity bitmaps. Used in “Arrow, and choosing a tool”.
7. *Apache Parquet: Overview*, Apache Software Foundation, <https://parquet.apache.org/docs/overview/>. “Column-oriented data file format.” Used in entry 18 and “Arrow, and choosing a tool”.
8. Hadley Wickham, “Tidy Data”, *Journal of Statistical Software* 59(10), 2014, <https://www.jstatsoft.org/article/view/v059i10>. Used in section 1.

**Secondary sources to expand with**

- Wes McKinney, *Python for Data Analysis* (free online): pandas from its author.
- The DuckDB documentation's SQL introduction (duckdb.org/docs): SELECT, GROUP BY, JOIN and window functions with runnable examples.
- Mark Raasveldt and Hannes Mühleisen, “DuckDB: an Embeddable Analytical Database”, SIGMOD 2019: the design paper.
- Martin Kleppmann, *Designing Data-Intensive Applications*, chapter 3: row stores versus column stores.

**Unverified claims**

- The SQL ordering rules (no promised row order without `ORDER BY`, `WHERE` before `GROUP BY`, `HAVING` after) are standard SQL; the DuckDB pages for them were not opened for this section. (unverified)
- “CSV does not preserve nullable integer types automatically” (entry 18) was not tested here. (unverified)
