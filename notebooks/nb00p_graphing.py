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
# # Notebook 0p-graphing: build a figure one line at a time, and read it honestly
#
# Companion to [Day 0 primer: graphing](../tutorial/00_primer_graphing.md).
#
# The lesson's code is `code/day0/plot_basics.py`. This notebook **imports** it (nothing is copied) and uses four of its functions:
#
# - `scaling_rows()` reads the archived 1-, 2- and 4-GPU training records in `runs/multigpu2/` and returns a small table (a pandas `DataFrame`);
# - `metrics_frame()` reads the archived `metrics.jsonl` files of Chapter 36 into one table;
# - `ten_lines(target)` is the lesson's "first plot in ten Python lines";
# - `lesson(number)` prints the one-line check the lesson shows for each of its 20 entries.
#
# The archived files are only **read**. The lesson's script saves its pictures under `work/day0/p0d`; here every saved file goes to a temporary folder instead, and the figures are drawn inside the notebook.
#
# **What you can tinker with**
# - the points, labels, marker style and y limits of the ten-line plot
# - the seed, the number of values and the number of bins of the scatter and histogram
# - the values drawn on a linear and on a logarithmic axis, and the power of the log-log line
# - the y limits and scales of the lesson's two-panel scaling figure, and a hypothetical extra GPU count
# - which archived runs are drawn in the validation-loss plot
# - your own readings in the lesson's linear-versus-log perception experiment (the answers stay hidden until you score)
#
# Every value you can change is marked `# <- edit me`. Change it and re-run that cell (`Shift+Enter`).
#
# **Run time:** about five seconds on a laptop CPU.
#
# **How to use each step.** Before each code cell: what the cell does in plain words, a **Say it aloud** line, and a **Predict first** prompt. After the cell, **What to notice**.

# %% [markdown]
# ## Step 0: import the lesson's script
#
# Two details matter here, and both are things the lesson explains:
#
# 1. A **backend** is the part of matplotlib that actually draws. The lesson's script selects `Agg`, a backend that only writes image files. A notebook wants the `inline` backend, which shows the figure under the cell. So right after the import, `%matplotlib inline` switches back.
# 2. The script has a module-level name `OUT`, the folder where entry 16 saves a PNG. We rebind `pb.OUT` to a temporary folder so that nothing lands in `work/`.
#
# **Say it aloud:** `fig, ax = plt.subplots()` is "make a figure and one axes; call them fig and ax". The **figure** is the whole picture; the **axes** is one plotting area inside it, with its x axis and y axis.
#
# **Predict first:** after `import plot_basics`, which backend will `matplotlib.get_backend()` report?

# %%
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "../code/day0")      # the lesson's script lives here

import contextlib
import io
import tempfile
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display

import plot_basics as pb
backend_after_import = matplotlib.get_backend()
# %matplotlib inline

TMP_HOLDER = tempfile.TemporaryDirectory(prefix="nb00p_graphing_")
TMP = Path(TMP_HOLDER.name)
pb.OUT = TMP                            # entry 16 of the lesson saves its PNG here instead of work/day0/p0d

print("backend right after importing the lesson's script:", backend_after_import)
print("backend now:", "inline" if "inline" in matplotlib.get_backend() else matplotlib.get_backend())
print("functions used from the script:", ", ".join(name for name in ("scaling_rows", "metrics_frame", "ten_lines", "lesson") if hasattr(pb, name)))

# %% [markdown]
# **What to notice.** The import switched the backend to the file-only one; the magic line switched it back. If a plot ever "does nothing" in a notebook, check the backend first.

# %% [markdown]
# ## 1. The lesson's 20 one-line checks
#
# The lesson runs `plot_basics.py --lesson N` for N from 1 to 20. Each prints one small fact about a plotting operation. The cell calls the same function, `pb.lesson(N)`, for all 20 and prints the results in one list.
#
# **Say it aloud:** `for number in range(1, 21):` is "for each number from one up to but not including twenty-one", that is, 1 to 20.
#
# **Predict first:** entry 9 puts the values `[1, 1, 2, 3]` into three bins with edges `0.5, 1.5, 2.5, 3.5`. How many values land in each bin?

# %%
titles = {1: "read axes before the line", 2: "inspect the source table", 3: "observations", 4: "convert units visibly",
          5: "draw a line", 6: "draw a scatter plot", 7: "logarithmic axis", 8: "log-log", 9: "histogram",
          10: "error bars", 11: "fix a random seed", 12: "limits", 13: "legend", 14: "units in labels",
          15: "two panels", 16: "save a PNG", 17: "read JSONL", 18: "group runs", 19: "ideal reference", 20: "efficiency"}


def lesson_output(number):
    """Return what `plot_basics.py --lesson number` prints."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        pb.lesson(number)
    return out.getvalue().rstrip()


for number in range(1, 21):
    text = lesson_output(number)
    if "\n" in text:
        print(f"{number:>2}. {titles[number]}:")
        print("\n".join("      " + line for line in text.splitlines()))
    else:
        print(f"{number:>2}. {titles[number]}: {text}")
print("\nfiles written (all in $TMP):", [p.name for p in TMP.iterdir()])

# %% [markdown]
# **What to notice.** Entry 9: two values fall in the first bin and one in each of the others. Entry 16's `PNG signature` is the first eight bytes of the saved file in hexadecimal; every PNG file begins with those same bytes, which is how a program recognizes one. Entries 2, 3, 19 and 20 come from the archived GPU measurements; the next section opens that table.

# %% [markdown]
# ## 2. Inspect the source table before drawing anything (lesson entries 1–4, 19, 20)
#
# `pb.scaling_rows()` returns a `DataFrame`: a table with named columns. Each row is one archived training run on 1, 2 or 4 GPUs. `tokens_per_second` was measured. The other two columns are **calculated**:
#
# - `ideal` = (number of GPUs) × (the one-GPU rate): what perfect scaling would give;
# - `efficiency` = measured rate ÷ ideal rate: 1.0 means perfect.
#
# **Say it aloud:** `frame["tokens_per_second"]` is "the tokens-per-second column of frame". `frame.gpus * one_gpu_rate` is "the gpus column times the one-GPU rate", done row by row.
#
# **Predict first:** if 1 GPU does about 198 thousand tokens per second, what would 4 GPUs ideally do? The measured 4-GPU rate is about 417 thousand; is the efficiency nearer 1.0 or 0.5?

# %%
frame = pb.scaling_rows()
print(frame.to_string(index=False, float_format=lambda v: f"{v:.6f}"))

one_gpu_rate = int(frame.tokens_per_second.iloc[0])     # .iloc[0] is "the first row by position"
print(f"\none-GPU rate = {one_gpu_rate:,} tokens/s = {one_gpu_rate / 1000:.3f} thousand tokens/s")
print(f"{'gpus':>4} {'measured':>10} {'ideal = gpus * one-GPU rate':>30} {'efficiency = measured / ideal':>32}")
for gpus, measured in zip(frame.gpus, frame.tokens_per_second):
    ideal = gpus * one_gpu_rate
    print(f"{gpus:>4} {measured:>10,} {f'{gpus} * {one_gpu_rate:,} = {ideal:,}':>30} {f'{measured:,} / {ideal:,} = {measured / ideal:.6f}':>32}")

# %% [markdown]
# **What to notice.** The hand-computed columns equal the table's `ideal` and `efficiency` columns, and the table is the one in the lesson's recorded output. Three rows means three observations: whatever line a plot draws between them is a connection the plot adds, not something that was measured.

# %% [markdown]
# ## 3. The first plot in ten lines (lesson: "Make your first plot in ten Python lines")
#
# First the lesson's own function, `pb.ten_lines(target)`, which saves a PNG; the cell shows that file. Then the same ten steps written out with values you can edit, one call per line:
#
# 1. `plt.subplots()` makes the figure and the axes;
# 2. `ax.plot(x, y, 'o-', label=...)` draws round markers (`o`) joined by a line (`-`);
# 3. `ax.set_xlabel` / `ax.set_ylabel` name the quantity **and its unit**;
# 4. `ax.set_ylim(bottom=0)` starts the y axis at zero;
# 5. `ax.legend()` shows the labels.
#
# **Say it aloud:** `ax.plot(x, y, 'o-', label='illustrative')` is "on ax, plot y against x with circle markers joined by a line, labelled illustrative".
#
# **Predict first:** the x values are `1, 2, 4`. Will the three markers be equally spaced left to right?

# %%
pb.ten_lines(TMP / "line.png")
print("the lesson's function saved $TMP/line.png,", (TMP / "line.png").stat().st_size > 0 and "shown here at reduced size:")
display(Image(filename=str(TMP / "line.png"), width=380))

# %%
x = [1, 2, 4]                           # <- edit me
y = [2, 3, 5]                           # <- edit me (same length as x)
style = "o-"                            # <- edit me: "o" markers only, "-" line only, "s--" squares and dashes
y_bottom = 0                            # <- edit me: try 1.9 and see section 7

fig, ax = plt.subplots(figsize=(5, 3.4))
ax.plot(x, y, style, label="illustrative")
ax.set_xlabel("Input size (items)")
ax.set_ylabel("Time (s)")
ax.set_ylim(bottom=y_bottom)
ax.legend()
plt.show()
print("number of points drawn:", len(ax.lines[0].get_xdata()), "| x limits:", tuple(round(float(v), 2) for v in ax.get_xlim()),
      "| y limits:", tuple(round(float(v), 2) for v in ax.get_ylim()))

# %% [markdown]
# **What to notice.** The markers are *not* equally spaced: an ordinary (linear) axis places `4` twice as far from `2` as `2` is from `1`. The axis is a ruler, and position means value. The label says "illustrative" because these three points were made up; the lesson's rule is to never present invented values as measurements.

# %% [markdown]
# ## 4. Scatter and histogram: the same numbers, two different questions (lesson entries 6, 9, 11)
#
# A **scatter plot** shows each observation as a dot (here, value against the order it was drawn in). A **histogram** forgets the order and counts how many values fall in each **bin** (interval). A **seed** fixes the random generator, so the "random" values are the same on every run.
#
# **Say it aloud:** `rng = np.random.default_rng(0)` is "rng is a random generator seeded with zero". `rng.normal(size=100)` is "draw one hundred values from the standard normal distribution".
#
# **Predict first:** the values come from a bell-shaped distribution centred at 0. Which bin of the histogram will be tallest? Will the scatter show any trend from left to right?

# %%
seed = 0                                # <- edit me
n_values = 100                          # <- edit me
n_bins = 10                             # <- edit me

values = np.random.default_rng(seed).normal(size=n_values)        # (n_values,)
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
left.scatter(np.arange(n_values), values, s=12)
left.set(xlabel="Observation index", ylabel="Synthetic value (unitless)", title="Scatter: individual observations")
counts, edges, _ = right.hist(values, bins=n_bins, edgecolor="white")
right.set(xlabel="Synthetic value (unitless)", ylabel="Count", title="Histogram: a distribution")
plt.tight_layout(); plt.show()

tallest = int(np.argmax(counts))
print("first five values:", np.round(values[:5], 3).tolist())
print("counts per bin   :", counts.astype(int).tolist(), " total:", int(counts.sum()))
print(f"tallest bin      : from {edges[tallest]:.2f} to {edges[tallest + 1]:.2f} with {int(counts[tallest])} values")
print("lesson entry 11  :", lesson_output(11))

# %% [markdown]
# **What to notice.** The scatter shows no trend (order carries no information here); the histogram shows the shape: most values near 0, few far away. The counts add up to the number of values, always. Re-run the cell: with the same seed you get the same picture. Change `n_bins` to 3 and to 40 to see that the bin choice changes the impression, not the data.

# %% [markdown]
# ## 5. A logarithmic axis (lesson entries 7 and 8)
#
# On a **log axis** the position of a value is proportional to its logarithm. Equal *distances* then mean equal *ratios*: 1 → 10 is as far as 10 → 100. On a **log-log** plot (both axes logarithmic) a power law $y = x^p$ becomes a straight line whose slope is the power `p`.
#
# **Say it aloud:** `np.log10(100)` is "log base ten of one hundred", the power of ten that gives 100. `ax.loglog(x, y)` is "plot y against x with both axes logarithmic".
#
# **Predict first:** the values are 1, 10, 100, 1000. On the linear panel, where will the first three sit? On the log panel?

# %%
values = [1, 10, 100, 1000]             # <- edit me (positive numbers)
power = 2                               # <- edit me: the p of y = x**p in the right-hand panel

print("value          :", values)
print("log10 of value :", np.round(np.log10(values), 3).tolist(), " <- the position on a log axis")
print("lesson entry 7 :", lesson_output(7))

xs = np.array([1, 2, 4, 8, 16])
ys = xs.astype(float) ** power
slope = np.polyfit(np.log10(xs), np.log10(ys), 1)[0]              # the slope of the straight line in log-log coordinates

fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
axes[0].plot(range(len(values)), values, "o-"); axes[0].set_title("linear y axis")
axes[1].semilogy(range(len(values)), values, "o-"); axes[1].set_title("log y axis: equal ratios, equal steps")
for ax in axes[:2]:
    ax.set(xlabel="point", ylabel="value"); ax.grid(alpha=0.3, which="both")
axes[2].loglog(xs, ys, "o-")
axes[2].set(xlabel="Input size (items)", ylabel="Work (operations)", title=f"log-log: y = x**{power}, slope {slope:.2f}")
axes[2].grid(alpha=0.3, which="both")
plt.tight_layout(); plt.show()
print(f"slope measured in log-log coordinates: {slope:.3f} (the power was {power})")

# %% [markdown]
# **What to notice.** On the linear axis the three smallest values are crushed against the bottom and only the largest is readable. On the log axis the four points are evenly spaced, because each is ten times the one before. In the third panel the measured slope equals the power you set: on log-log axes, "how steep" answers "which power".

# %% [markdown]
# ## 6. The lesson's deliverable: archived 4×L40S scaling, linear and log panels (lesson section 3)
#
# This is the lesson's two-panel figure, built from the table of section 2 with the same calls the script uses in `draw_all`. Measured points are drawn as round markers joined by a solid line; the calculated ideal is a dashed line, so the two cannot be confused (the lesson's rule 6).
#
# **Say it aloud:** "aggregate throughput in tokens per second against the number of GPUs; solid is measured, dashed is one-GPU rate times GPUs."
#
# **Predict first:** on which panel is the *gap* between measured and ideal at 4 GPUs easier to judge as an absolute number of tokens per second? On which is it easier to judge as a ratio?

# %%
linear_y_limits = (0, 850_000)          # <- edit me: the script uses (0, 850000)
right_scale = "log"                     # <- edit me: "log" or "linear"

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), layout="constrained")
for ax in axes:
    ax.plot(frame.gpus, frame.tokens_per_second, "o-", label="Archived cumulative rate")
    ax.plot(frame.gpus, frame.ideal, "--", label="Ideal: one-GPU rate × GPUs")
    ax.set(xlabel="GPUs (count)", ylabel="Aggregate throughput (tokens/s)")
    ax.set_xticks([1, 2, 4]); ax.legend(fontsize=8); ax.grid(alpha=0.2)
axes[0].set(title="Linear axes", ylim=linear_y_limits)
axes[1].set(xscale=right_scale, yscale=right_scale, title=f"{right_scale.capitalize()} axes: identical observations")
axes[1].set_xticks([1, 2, 4]); axes[1].set_xticklabels(["1", "2", "4"]); axes[1].minorticks_off()
if right_scale == "log":                # a log axis needs its tick positions named when the range is under one decade
    y_ticks = [200_000, 400_000, 800_000]
    axes[1].set_yticks(y_ticks); axes[1].set_yticklabels([f"{t:,}" for t in y_ticks])
plt.show()

gap = frame.ideal - frame.tokens_per_second
print("efficiency (lesson entry 20):", [round(v, 6) for v in frame.efficiency])
print("gap, ideal minus measured (tokens/s):", gap.astype(int).tolist())
print(f"caption: Aggregate training throughput of {len(frame)} archived DDP runs (runs/multigpu2, {int(frame.step.iloc[0])} steps each) on "
      f"{', '.join(str(g) for g in frame.gpus)} GPUs. Solid: measured. Dashed: one-GPU rate × GPUs (calculated, not a run). "
      f"One run per GPU count, so no error bars. Left: linear axes from zero. Right: {right_scale} axes.")

# %% [markdown]
# **What to notice.** Both panels hold the same six numbers. The linear panel shows the gap in tokens per second; the log panel shows it as a ratio (a constant ratio would be a constant vertical distance), and there the ideal is a straight line because it is proportional to the GPU count. The efficiency list is the lesson's entry 20, and it is the same whichever axis draws it. The printed caption follows the lesson's rule 8: workload, source, axes, scale, uncertainty convention, limitation.

# %% [markdown]
# ## 7. Choose limits honestly (lesson entry 12 and rule 3)
#
# The same two bars drawn twice: once with the y axis starting at zero, once starting just below the smaller value. Nothing about the data changes; only `set_ylim` does.
#
# **Say it aloud:** `ax.set_ylim(bottom, top)` is "show the y axis from bottom to top".
#
# **Predict first:** the two values differ by a few percent. In the truncated panel, how many times taller will the second bar *look*?

# %%
value_a, value_b = 100.0, 104.0         # <- edit me
truncated_bottom = 99.0                 # <- edit me

fig, (left, right) = plt.subplots(1, 2, figsize=(8.5, 3.3))
for ax, bottom, title in ((left, 0.0, "y axis from zero"), (right, truncated_bottom, f"y axis from {truncated_bottom:g}")):
    ax.bar(["run A", "run B"], [value_a, value_b], color=["tab:blue", "tab:orange"])
    ax.set_ylim(bottom, value_b * 1.02); ax.set_ylabel("Throughput (illustrative units)"); ax.set_title(title)
plt.tight_layout(); plt.show()

print(f"true ratio B / A                         = {value_b / value_a:.3f}  ({100 * (value_b / value_a - 1):.1f}% larger)")
print(f"ratio of the bar heights from zero       = {(value_b - 0) / (value_a - 0):.3f}")
print(f"ratio of the bar heights from {truncated_bottom:g}         = {(value_b - truncated_bottom) / (value_a - truncated_bottom):.1f}")

# %% [markdown]
# **What to notice.** A bar's height is measured from the bottom of the axis, so cutting the axis changes the ratio of heights without changing a single value. The lesson's rule: start at zero, or say why not. A narrow range can be the right choice for a detailed loss curve; then the caption must say so.

# %% [markdown]
# ## 8. Read JSONL, group by run, then plot (lesson entries 17 and 18)
#
# **JSONL** is a text file with one JSON object per line. `pb.metrics_frame()` reads every archived `metrics.jsonl` it finds into one table and adds a `run` column saying which file each row came from. It also returns a **provenance** string: `real archived metrics`, or `synthetic demonstration` if no archive is present on this machine (the notebook prints which one you got). `groupby("run")` splits the table into one piece per run, so that each run becomes its own line.
#
# **Say it aloud:** `for name, group in metrics.groupby("run"):` is "for each run name and the rows that belong to it".
#
# **Predict first:** if you plotted all rows as *one* line without grouping, what would the line do at the boundary between two runs?

# %%
metrics, provenance = pb.metrics_frame()
sizes = metrics.groupby("run").size()
print("provenance:", provenance)
print("rows:", len(metrics), "| runs:", metrics.run.nunique(), "| columns:", ", ".join(sorted(metrics.columns)))
print("rows per run:", sorted(sizes.tolist()))

show_runs = 6                           # <- edit me: how many runs to draw (the ones with the most rows first)
chosen = sizes.sort_values(ascending=False, kind="stable").index[:show_runs]

fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
ordered = metrics[metrics.run.isin(chosen)]
left.plot(range(len(ordered)), ordered.val_loss, "o-", color="gray")
left.set(xlabel="Row number in the table", ylabel="Validation cross-entropy (nats/token)", title="Wrong: every row joined into one line")
for name in chosen:
    group = metrics[metrics.run == name].sort_values("step")
    right.plot(group.step, group.val_loss, "o-", label=Path(name).name)
right.set(xlabel="Optimizer step (count)", ylabel="Validation cross-entropy (nats/token)", title=f"Right: one line per run ({provenance})")
right.legend(fontsize=7)
plt.tight_layout(); plt.show()
curves = {tuple(metrics[metrics.run == name].sort_values("step").val_loss.round(6)) for name in chosen}
print(f"runs drawn: {len(chosen)}; different curves among them: {len(curves)}")

# %% [markdown]
# **What to notice.** Without grouping, the line jumps back up wherever one run ends and the next begins: a zigzag that no training run produced. Grouped, each run is its own curve against its own step count. The last printed line counts how many of the drawn runs have *different* numbers: when it is smaller than the number of runs, some runs recorded identical validation losses and their lines lie exactly on top of each other, so the legend lists more entries than you can see lines. The row and run counts are the ones in the lesson's `metrics:` line when the Chapter 36 archive is present.

# %% [markdown]
# ## 9. The lesson's experiment: do you read a log axis more accurately than a linear one?
#
# The lesson draws six hidden values between 10 and 10,000 on a linear axis (seed 0) and six others on a log axis (seed 1), has you read all twelve by eye, and then scores your percent error. The cell below draws the same figure with the lesson's code. **The true values are not printed.**
#
# **Say it aloud:** `10 ** rng.uniform(1, 4, 6)` is "ten to the power of six numbers drawn evenly between one and four": values between 10 and 10,000 with every decade equally likely.
#
# **Predict first** (the lesson's prediction): which panel gives you the smaller median percent error? Is your log-panel error less than half your linear-panel error?

# %%
lin_seed, log_seed = 0, 1               # <- edit me: use 2, 3 for the lesson's replicate round

truth = {}
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
for ax, scale, seed in ((axes[0], "linear", lin_seed), (axes[1], "log", log_seed)):
    hidden = 10 ** np.random.default_rng(seed).uniform(1, 4, 6)   # six values between 10 and 10,000
    truth[scale] = [round(float(v), 1) for v in hidden]
    ax.plot(range(1, 7), hidden, "o-")
    ax.set_yscale(scale)
    ax.grid(True, which="both", alpha=0.3)
    ax.set(title=f"{scale} y axis", xlabel="point", ylabel="value")
    if scale == "linear":
        ax.set_ylim(bottom=0)
plt.tight_layout(); plt.show()
print("read the six values of each panel, left to right, and type them into the next cell")

# %% [markdown]
# Now type your twelve readings. The stored numbers are the **lesson author's** readings of this same figure (from the lesson's reference block), so that the notebook runs as stored; replace them with yours. The scoring lines are the lesson's.
#
# **Say it aloud:** `100 * np.abs(g - t) / t` is "one hundred times the absolute difference between guess and truth, divided by truth": the percent error.

# %%
estimates = {
    "linear": [820, 70, 20, 15, 2750, 5480],    # <- edit me: your six readings of the left panel
    "log": [340, 7000, 27, 6800, 85, 185],      # <- edit me: your six readings of the right panel
}

errors = {}
for scale in ("linear", "log"):
    t, g = np.array(truth[scale]), np.array(estimates[scale], dtype=float)
    err = 100 * np.abs(g - t) / t                       # percent error per point
    errors[scale] = (t, err)
    print(f"{scale:6s} median_error={np.median(err):6.1f}% min={err.min():6.1f}% max={err.max():7.1f}%  "
          f"small_values(<100)={np.median(err[t < 100]) if (t < 100).any() else float('nan'):6.1f}%")
ratio = np.median(errors["log"][1]) / np.median(errors["linear"][1])
print(f"log median error / linear median error = {ratio:.2f}  (the lesson's threshold: below 0.5 -> {ratio < 0.5})")

fig, ax = plt.subplots(figsize=(7, 3.8))
for scale, marker in (("linear", "o"), ("log", "s")):
    t, err = errors[scale]
    ax.loglog(t, np.maximum(err, 0.05), marker, markersize=8, label=f"read from the {scale} panel")
ax.axvline(100, color="gray", linestyle=":", label="the lesson's 'small values' boundary: 100")
ax.set(xlabel="true value", ylabel="reading error (percent)", title="Where the reading errors are")
ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
plt.show()

# %% [markdown]
# **What to notice.** With the stored readings, the two score lines are the ones in the lesson's reference block. The last plot shows *where* the error comes from: on the linear panel the small true values (left of the dotted line) carry the large errors, because they all sit in the bottom few pixel rows; the large values are read about equally well on both panels. This is one reader and one round; the lesson's replicate uses seeds 2 and 3.

# %% [markdown]
# ## Try it
#
# Four exercises. Predict, then run the answer cell.
#
# ### Try it 1: what would 8 GPUs need to deliver?
# Suppose a hypothetical 8-GPU run kept the 4-GPU efficiency. Predict its throughput. Then: what throughput would it need for an efficiency of 0.9?

# %%
hypothetical_gpus = 8                   # <- edit me
target_efficiency = 0.9                 # <- edit me

ideal = hypothetical_gpus * one_gpu_rate
last_efficiency = float(frame.efficiency.iloc[-1])
print(f"ideal at {hypothetical_gpus} GPUs = {hypothetical_gpus} * {one_gpu_rate:,} = {ideal:,} tokens/s")
print(f"at the {int(frame.gpus.iloc[-1])}-GPU efficiency {last_efficiency:.6f}: {ideal * last_efficiency:,.0f} tokens/s (a guess, not a measurement)")
print(f"for efficiency {target_efficiency}: {ideal * target_efficiency:,.0f} tokens/s")

# %% [markdown]
# **Worked answer.** Efficiency = measured ÷ ideal, so measured = efficiency × ideal. The first number is an **extrapolation**: nothing was measured at 8 GPUs, and the archive's efficiency fell from 2 to 4 GPUs, so it would be drawn (if at all) as a clearly labelled hypothetical, never as a data point.
#
# ### Try it 2: read a power off a log-log plot
# The points below follow $y = 3x^{1.5}$. Predict the slope in log-log coordinates. Does the factor 3 change the slope?

# %%
factor, power = 3.0, 1.5                # <- edit me
xs = np.array([1.0, 10.0, 100.0, 1000.0])
ys = factor * xs ** power
slope, intercept = np.polyfit(np.log10(xs), np.log10(ys), 1)
print(f"slope = {slope:.3f} (the power);  10**intercept = {10 ** intercept:.3f} (the factor)")

# %% [markdown]
# **Worked answer.** $\log y = \log 3 + 1.5 \log x$: the power is the slope, and the factor only shifts the line up or down (it is the intercept). Two methods whose lines are parallel on a log-log plot differ by a constant factor at every size.
#
# ### Try it 3: bins change the picture, not the data
# Predict how many of the 100 values of section 4 land in the tallest bin when there are 4 bins, and when there are 50.

# %%
values = np.random.default_rng(0).normal(size=100)
for bins in (4, 10, 50):                # <- edit me
    counts, _ = np.histogram(values, bins=bins)
    print(f"{bins:>3} bins: tallest holds {counts.max():>2} values; empty bins: {(counts == 0).sum():>2}; total {counts.sum()}")

# %% [markdown]
# **Worked answer.** Fewer, wider bins each hold more values; many narrow bins hold few and some are empty, which makes a smooth distribution look ragged. The total never changes. State the bin count (or width) when a conclusion depends on the histogram's shape.
#
# ### Try it 4: error bars that mean something (lesson entry 10 and rule 5)
# Measure the mean of 25 random values under several seeds, at several sizes of noise, and draw mean ± standard deviation across seeds. Predict which point has the longest bar.

# %%
noise_levels = [0.5, 1.0, 2.0]          # <- edit me
seeds = range(10)                       # <- edit me

means = np.array([[np.random.default_rng(s).normal(3.0, noise, 25).mean() for s in seeds] for noise in noise_levels])   # (levels, seeds)
centre, spread = means.mean(axis=1), means.std(axis=1)
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.errorbar(noise_levels, centre, yerr=spread, fmt="o", capsize=4, label=f"mean ± standard deviation over {len(seeds)} seeds")
for i, noise in enumerate(noise_levels):
    ax.plot([noise] * len(seeds), means[i], ".", color="gray")
ax.set(xlabel="Noise level (standard deviation of one value)", ylabel="Mean of 25 values (unitless)", title="Error bars with a stated meaning")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
plt.show()
for noise, c, s in zip(noise_levels, centre, spread):
    print(f"noise {noise}: mean {c:.3f} ± {s:.3f}")

# %% [markdown]
# **Worked answer.** The bar grows with the noise level, and the gray dots show the individual seeds the bar summarizes. The legend says what the bar *is* (a standard deviation over a stated number of seeds). The lesson's entry 10 draws an "illustrative interval" and labels it as such; the archived scaling runs have one run per GPU count, which is why section 6 has no bars at all.

# %% [markdown]
# ## Clean up

# %%
TMP_HOLDER.cleanup()
print("temporary folder still exists:", TMP.exists())
