# Day 0 primer: graphing

> **Time:** ~90 min · **You need:** the laptop checkout, existing `.venv/bin/python` with matplotlib, NumPy and pandas, a way to open a PNG, and optional read-only Spark SSH · **Deep dive:** Chapters 18 §18.10, 22 §22.3, 32 §32.9, 36 §§36.4–36.8, 49 §49.4, 50 §50.3. · notebook: [notebooks/nb00p_graphing.ipynb](../notebooks/nb00p_graphing.ipynb)

A **plot** places data into a picture so you can inspect a relationship. A **figure** is the complete picture; a **panel** is one plotting area; a **caption** explains its evidence and claim. Today you will read existing tutorial figures, draw a few small pictures, and turn archived measurements into a scaling figure. You will not train a model or use a GPU. The laptop can graph measurements made elsewhere: displaying a GPU result does not require a GPU.



This primer uses the imported course's attention to units, coordinates, and extrapolation. See [prereq/README.md](../prereq/README.md) for its provenance in `file.oai`. Its original environment commands refer to another checkout; today's commands use the existing root environment here. The final experiment compares two views of the same data.

## 1. Mental model

> ```text
> raw observations -> checked table -> axes + marks -> caption -> limited claim
>                           |             |
>                        keep units    show choices
> ```
> **One-sentence model:** A plot is a chosen view of a table, and every scale, unit, and selection changes what a viewer can easily see.
> **Misconception:** A smooth line is stronger evidence than a table. Connecting points does not create measurements between them.
> **One-command proof [run here]:** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/plot_basics.py --lesson 2`
> **Actual output [run here]:**
> ```text
>  gpus  tokens_per_second
>     1             197956
>     2             358191
>     4             416601
> ```

These are archived cumulative rates, calculated over the elapsed portion of each run, not fresh measurements on this laptop or on the Spark. **Throughput** means processed work per unit time; here the work unit is a token, a piece of text seen by the model, and the time unit is a second. “Aggregate” means total across all participating GPUs. A **GPU** is the parallel processor used for later training. Nothing in this primer asks it to compute.

### Read six existing figures before making one

Open each link and say the horizontal axis, vertical axis, units, and visible comparison aloud. An **axis** is a coordinate scale; horizontal position is usually called x and vertical position y. A **legend** maps line or marker styles to series, the groups of observations being compared. Do not guess a curve's meaning from its color alone.

1. [Optimization paths: `opt_toy_surface.png`](figures/opt_toy_surface.png), Chapter 18 §18.2. A **loss** is a number the training algorithm tries to reduce. This figure shows movement on a toy loss landscape. Position represents parameter coordinates, the adjustable numbers in a model, rather than training time. The paths compare update methods. A path that looks straighter is not automatically faster on a real transformer; this is a deliberately small mathematical example.
2. [Activation memory: `sys_activation_memory.png`](figures/sys_activation_memory.png), Chapter 22 §22.3. **Activations** are intermediate values stored during a model calculation. Read memory units and sequence-length labels before comparing series. This is a resource figure: its message concerns storage growth, not prediction quality. A curve can look almost straight over a narrow range even when another dimension changes its growth.
3. [Batch sweep: `ch32_batch_sweep.png`](figures/ch32_batch_sweep.png), Chapter 32 §32.9. A **batch** is a group of examples processed together, and a **sweep** systematically tries several settings. Step time and tokens per second answer different questions. Increasing the batch can increase both latency, the wait for one step, and throughput. Labeling the units prevents those statements from seeming contradictory.
4. [Learning-rate sweep: `36_lr_sweep.png`](figures/36_lr_sweep.png), Chapter 36 §36.4. The **learning rate** controls the size of an update to parameters. **Validation** evaluates held-out data, observations not used to fit that update. Read optimizer step on x and validation loss on y. A falling training curve alone is not evidence that performance on held-out data improved.
5. [Scaling frontier: `49_scaling_frontier.png`](figures/49_scaling_frontier.png), Chapter 49 §49.4. A **frontier** summarizes the best observed outcomes under a chosen constraint. This plot separates observed endpoints and a fitted relationship, a mathematical approximation to those observations. Points are evidence; the fit expresses assumptions. Extending the fitted line beyond the measurements is **extrapolation**, which needs new evidence.
6. [Archived DDP scaling: `50_ddp_scaling.png`](figures/50_ddp_scaling.png), Chapter 50 §50.3. **DDP**, distributed data parallel training, uses several processes with their own data portions and synchronized model updates. The measured line and ideal reference answer whether throughput keeps pace with device count. This Chapter 50 figure uses the smaller workload in `runs/multigpu/`; today's guided task uses the larger workload in `runs/multigpu2/`. Their shapes differ. Do not mix the baselines or claim one plot describes every workload.

A descending loss curve suggests improving fit under that loss definition. A **plateau**, a nearly flat region, may indicate slow progress, a learning rate problem, or a task limit. Spikes may reflect unusual batches or unstable updates. A training curve descending while validation rises can suggest **overfitting**, improving the training data at the expense of held-out performance. These shapes are clues, not diagnoses. Chapter 18 §18.10 connects them to other measurements. Do not choose a story before checking what was logged, what changed, and whether the comparison uses the same data.

## 2. The 20 things you will use every day

**Matplotlib** is the Python plotting library. **NumPy** supplies numerical arrays, ordered collections of numbers. **Pandas** supplies a DataFrame, a table with named columns and indexed rows. Inspect [plot_basics.py](../code/day0/plot_basics.py) as the names become familiar. Every command below ran on this laptop. Each output is its captured output, not a prediction.

### 1. Read axes before the line

Name both quantities and their units. A horizontal change only has meaning after you know whether it means examples, tokens, seconds, or optimizer updates. This check states the chosen axes for our throughput picture; it does not infer them from the numbers.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/plot_basics.py --lesson 1`

**[run here: actual output]** `GPUs (count) -> Aggregate throughput (tokens/s)`

**Gotcha:** An unlabeled axis forces readers to guess. A title is not a substitute for an axis label.

### 2. Inspect the source table

A table exposes the plotted values before a picture adds visual choices. Check whether device count and throughput actually belong to the same run. Here the three rows are paired observations from the larger archived workload, not synthetic samples.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/plot_basics.py --lesson 2`

**[run here: actual output]** 

```text
 gpus  tokens_per_second
    1             197956
    2             358191
    4             416601
```

**Gotcha:** The JSON alone contains no throughput. The script matches its final loss and step to the companion terminal log.

### 3. Separate observations from connections

A marker denotes an observed pair; a connecting line guides the eye. With these GPU counts, there is no measured intermediate-device run. Read the list as recorded rates rather than a continuous law.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/plot_basics.py --lesson 3`

**[run here: actual output]** `[197956, 358191, 416601]`

**Gotcha:** A line between two observations does not certify the behavior at an unmeasured input.

### 4. Convert units visibly

Unit conversion rescales a quantity without changing it. Dividing tokens per second by a thousand gives thousand tokens per second. Use that shorter unit only if the axis names it explicitly.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/plot_basics.py --lesson 4`

**[run here: actual output]** `197.956 thousand tokens/s`

**Gotcha:** Writing tok/s beside values divided by a thousand misstates the measurement by that factor.

### 5. Draw a line

A line plot suits ordered observations such as loss versus step. `plot` makes a line and can add markers with a style string. The check uses illustrative values, so the point count is evidence about the plotting operation only.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/plot_basics.py --lesson 5`

**[run here: actual output]** `line points: 3`

**Gotcha:** Sort observations by the horizontal coordinate before connecting them; file order may not be time order.

### 6. Draw a scatter plot

A scatter plot places separate markers at pairs of values without asserting a connecting path. `scatter` returns an object holding their positions. The shape means one row per point and one column for each coordinate.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/plot_basics.py --lesson 6`

**[run here: actual output]** `scatter shape: (3, 2)`

**Gotcha:** Overlapping points can hide multiplicity. A sparse-looking picture can contain many coincident observations.

### 7. Read a logarithmic axis

A logarithmic scale spaces equal ratios equally. The check transforms consecutive powers of ten into consecutive log coordinates. The plotted values stay in their original units even though spacing changes.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/plot_basics.py --lesson 7`

**[run here: actual output]** `scale: log ; log10: [0.0, 1.0, 2.0]`

**Gotcha:** A standard real log scale cannot display zero or negative values. Matplotlib's default clips them to a tiny positive number, so the point leaves the visible range without an error (`matplotlib.scale.LogScale`, `nonpositive='clip'`, read from the installed 3.11 docstring). Do not quietly delete them to make a plot work.

### 8. Use log-log for scaling

Log-log means both axes are logarithmic. A power relationship becomes a straight line in these coordinates. This check draws illustrative square growth and reports the actual chosen scales.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/plot_basics.py --lesson 8`

**[run here: actual output]** `scales: log log`

**Gotcha:** A short straight segment does not establish a universal scaling law. Axes and sampled range constrain the evidence.

### 9. Use a histogram for distributions

A histogram counts values in intervals called bins. The heights show counts, rather than a sequence of values over time. The example supplies explicit bin edges so you can reconstruct each count by hand.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/plot_basics.py --lesson 9`

**[run here: actual output]** `bin counts: [2.0, 1.0, 1.0]`

**Gotcha:** Changing bin boundaries can change the apparent shape. State whether heights are counts or normalized densities.

### 10. Say what error bars mean

An error bar marks a declared interval around an estimate. It might represent variation among seeds or uncertainty about a mean. This interval is deliberately illustrative and has no repeated-trial claim.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/plot_basics.py --lesson 10`

**[run here: actual output]** `illustrative interval: [1.5, 2.5]`

**Gotcha:** A standard deviation, a standard error, and a confidence interval are different objects. Label which one you computed.

### 11. Fix a random seed

A seed initializes a pseudo-random generator, an algorithm producing repeatable number sequences. Keeping it fixed makes this demo reproducible. The integers are a captured synthetic sample, not training measurements.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/plot_basics.py --lesson 11`

**[run here: actual output]** `fixed seed values: [8, 6, 5, 2, 3]`

**Gotcha:** One fixed seed cannot describe variation across seeds. Reproducibility and uncertainty are separate questions.

### 12. Choose limits honestly

Axis limits define the visible range. A zero baseline gives a direct view of absolute magnitudes. The check explicitly sets both limits rather than relying on automatic padding.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/plot_basics.py --lesson 12`

**[run here: actual output]** `y limits: (np.float64(0.0), np.float64(10.0))`

**Gotcha:** A cropped y range can exaggerate a small difference. If useful for loss detail, disclose the crop and its purpose.

### 13. Use a legend

A legend tells a viewer which marks represent each named series. Supply the label when drawing the series, then ask for a legend. The check reads the label back from the actual axes object.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/plot_basics.py --lesson 13`

**[run here: actual output]** `legend: ['measured']`

**Gotcha:** Ambiguous labels such as run A need configuration details in the caption or nearby table.

### 14. Put units in labels

A label should name the measured quantity and the unit. “Speed” is less informative than aggregate throughput in tokens per second. The check retrieves the labels assigned to the axes.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/plot_basics.py --lesson 14`

**[run here: actual output]** `GPUs (count) / Throughput (tokens/s)`

**Gotcha:** Two series with different units should not share an unexplained y axis. A conversion must be explicit.

### 15. Make two panels

Separate panels let you compare related views without mixing coordinate meanings. `subplots` makes a figure and its axes. The returned shape shows a pair of plotting areas side by side.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/plot_basics.py --lesson 15`

**[run here: actual output]** `panels: (2,)`

**Gotcha:** Panels with different limits can mislead direct visual comparisons. State shared or different scales.

### 16. Save a PNG

A PNG is a raster image, a grid of colored pixels. `savefig` writes it; `dpi` controls pixels per inch at the specified figure size ([from docs](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.savefig.html)). The check inspects the real saved file signature rather than asserting that a file was created.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/plot_basics.py --lesson 16`

**[run here: actual output]** `PNG signature: 89504e470d0a1a0a`

**Gotcha:** Save before closing the figure. A successful import of matplotlib does not guarantee an output file.

### 17. Read JSONL with pandas

JSON is a text format for structured values. JSONL stores one JSON object per line; `read_json(..., lines=True)` makes it a table ([from docs](https://pandas.pydata.org/docs/reference/api/pandas.read_json.html)). The script reads real archived rows and adds their source run name.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/plot_basics.py --lesson 17`

**[run here: actual output]** `real archived metrics ; columns: lr, run, seconds, step, tokens_per_second, train_loss, val_loss`

**Gotcha:** A JSON list stored in one document and JSONL are different formats; choose the parser deliberately.

### 18. Group runs before plotting

Grouping keeps observations from different runs separate. Sort each group by step, then draw one series per run. The authoring run found only one eligible row in one Chapter 36 run (`rows per run: [1]`); after the Chapter 36 sweep metrics were pulled into this checkout, a re-run finds 55 rows in 11 runs.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/plot_basics.py --lesson 18`

**[run here: actual output, re-run after the Chapter 36 metrics were pulled]** `rows per run: [1, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6]`

**Gotcha:** Four to six points per run show a short trend, but one seed per learning rate is not enough to rank several learning rates; a one-row run only tests the pipeline.

### 19. Draw an ideal reference

An ideal reference multiplies the measured one-GPU rate by device count. It is a calculated comparison, not another observation. The check prints the reference values used by the dashed line.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/plot_basics.py --lesson 19`

**[run here: actual output]** `ideal tokens/s: [197956, 395912, 791824]`

**Gotcha:** Use the baseline for the same workload. A baseline from the smaller archive answers another question.

### 20. Compute efficiency

Weak-scaling efficiency is aggregate throughput divided by GPU count times the baseline rate. Weak scaling keeps work per GPU fixed. A value near one means throughput kept pace with added devices under this workload.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/day0/plot_basics.py --lesson 20`

**[run here: actual output]** `efficiency: [1.0, 0.904724, 0.526128]`

**Gotcha:** These cumulative rates include warmup and timing overhead. A ratio alone does not identify the source of inefficiency.

### Make your first plot in ten Python lines

The function `ten_lines` in the supplied script uses these ten executable lines. A **function** is a named block of code you can call; its `target` argument supplies the output filename. The data are illustrative, so the series label says so. The full script selects `Agg`, a backend that renders image files without needing a desktop window. A **backend** is the mechanism matplotlib uses to draw or display a figure ([from docs](https://matplotlib.org/stable/users/explain/figure/backends.html)).

**[run here: code executed by `plot_basics.py`]**

```python
import matplotlib.pyplot as plt
x = [1, 2, 4]
fig, ax = plt.subplots()
ax.plot(x, [2, 3, 5], 'o-', label='illustrative')
ax.set_xlabel('Input size (items)')
ax.set_ylabel('Time (s)')
ax.set_ylim(bottom=0)
ax.legend()
fig.savefig(target, dpi=150, bbox_inches='tight')
plt.close(fig)
```

`fig` names the complete figure; `ax` names its plotting area. The `'o-'` style requests round markers connected by a line. `bbox_inches='tight'` crops unnecessary outer space without changing the data limits. The full script also saves a scatter plot, log-log plot, histogram, illustrative error bars, and a two-panel comparison. They practice different questions: relationship, scaling, distribution, declared uncertainty, and alternative views. Do not choose a histogram to show time order or a connected line to imply independent categories form a continuous process.

### Eight rules for a figure that tells one truth

1. **Choose one claim.** Write a sentence before plotting, such as “aggregate throughput grows less than the ideal reference over this archived device-count range.” Remove series that do not help check that sentence.
2. **Label quantities and units.** “Loss” should identify training or validation and its definition. Here cross-entropy is measured in nats per token, where a nat uses natural logarithms to quantify prediction surprise. Hardware rates must distinguish total from per-device throughput.
3. **Start y at zero or explain the choice.** A zero baseline helps compare absolute rates. A detailed loss plot may benefit from a narrower range; say why that range is useful and do not hide bad observations outside it.
4. **Use logs for ratio questions.** Log axes reveal multiplicative scaling across a broad range. Linear axes reveal absolute differences. Neither is inherently more truthful; the caption must expose the choice and preserve omitted-domain information.
5. **Show seed variation when you have it.** A training seed selects randomized initialization or data order. Repeat a controlled configuration with declared seeds and summarize the variation. Do not draw measured-looking error bars from invented values. Today's archive has no repeated trials for the plotted configurations.
6. **Keep observed and calculated series distinct.** Mark measurements with points and label fits or ideal references explicitly. Do not call the ideal line a benchmark run. Connecting observed points should not conceal how few observations there are.
7. **Make comparisons share a definition.** Check data, token counts, timing windows, units, and budgets. Larger global work per step is not a matched-token quality comparison. A lower final loss after more tokens does not alone establish a better training method.
8. **Write a caption that stands alone.** State the workload, source, axes, scale, uncertainty convention, and limitation. A reader should understand the figure when it is separated from your notebook. Chapter 50 §50.3 develops this into a public technical claim.

## 3. Do it now: graph archived 4×L40S scaling

Spend about thirty minutes here. Your visible endpoint is a saved two-panel PNG and a short caption stating exactly what it shows. You can inspect historical GPU results with CPU-only arithmetic. Do not launch the archived training commands, rent a cloud instance, or recreate the measurements as part of this primer.

**Orient yourself on the laptop.** This session's local checkout is `/home/learner/Research/file.transformer`. The Spark's checkout is `~/file.transformer`. 

**[run here]**

```bash
cd /home/learner/Research/file.transformer
OMP_NUM_THREADS=4 .venv/bin/python code/day0/plot_basics.py
```

**[run here: actual output; the `metrics:` line is from a re-run after the Chapter 36 metrics were pulled — the authoring run printed `metrics: 1 rows; 1 run(s)`]**

```text
gpus  tokens_per_second  step  ideal  efficiency
    1             197956    60 197956    1.000000
    2             358191    60 395912    0.904724
    4             416601    60 791824    0.526128
metrics: 55 rows; 11 run(s); real archived metrics
saved work/day0/p0d/line.png
saved work/day0/p0d/types.png
saved work/day0/p0d/scaling.png
saved work/day0/p0d/metrics.png
```

**Check the evidence join.** Open `runs/multigpu2/big-ddp-1.json`, then its companion `.txt`. A JSON observation contains step, loss, learning rate, and gradient norm, the length of the vector holding the loss's rate of change with respect to every parameter. It does not contain elapsed time or throughput. The script checks that the final logged step and rounded loss agree with the JSON's final observation, then extracts the rate from that line. It repeats this for the other device counts. This implements the evidence rule used by [code/nvidia/plot_multigpu.py](../code/nvidia/plot_multigpu.py), without running its training or writing into existing chapter figures.



**Read the scaling figure.** Your copy is `work/day0/p0d/scaling.png`. The picture below is the author's saved copy of the same figure.

Two views of the same archived larger-workload weak-scaling rates (local/historical artifact omitted)

Caption: archived `runs/multigpu2/` DDP weak scaling on the author's 4×L40S system, using fixed work per GPU. Markers show cumulative aggregate tokens per second from final terminal-log lines validated against the JSON observations. The dashed line multiplies the one-GPU rate by device count; it is calculated, not measured. Left: linear axes with a zero y baseline. Right: logarithmic axes. Each configuration has one archived trial, so no measured uncertainty interval is available. These observations do not measure Spark performance or isolate communication cost.

In this larger workload the aggregate rate rises with added GPUs, while efficiency falls. Read the figure as the answer to a research question: does throughput keep pace with the number of GPUs? The measurement that answers it is the efficiency column of the table above, and what it rules out is perfect scaling for this workload; what it cannot rule out, with one trial per configuration, is that a repeat would move those numbers. That distinction matters: “four GPUs have lower efficiency” is different from “four GPUs have lower total throughput.” The Chapter 50 smaller-workload figure has a different total-throughput shape. Workload is part of the claim, so do not generalize one curve to all model sizes, sequence lengths, or device arrangements.

**Open the other artifacts.** In your file browser, navigate to the checkout and open `work/day0/p0d/line.png`, `types.png`, and `metrics.png`. In an editor that previews images, these Markdown links open the author's saved copies of the same three files: line (local/historical artifact omitted), plot types (local/historical artifact omitted), metrics (local/historical artifact omitted). This authoring run verified the saved pixels directly; your desktop viewer depends on your session. No graphical viewer command is claimed as observed terminal output.

**Read metrics, then decide whether a sweep exists.** The script reads `metrics.jsonl` with pandas, adds the source run identifier, groups by run, and sorts each group by step. It looks under `runs/36/`, then under `work/` if the first location has no files. When no suitable validation metrics exist, it explicitly marks a synthetic fallback. At authoring time it found real data, but only one eligible observation; the checkout now holds 11 Chapter 36 runs with 1–6 observations each. A one-point picture verifies loading and plotting; it cannot show a learning curve or support a comparison of settings, and a single seed per setting cannot rank settings either. The exact load-and-plot route is:

**[run here: executed inside the supplied script]**

```python
frame = pd.read_json(path, lines=True)
frame['run'] = str(path.parent.relative_to(ROOT))
for name, group in metrics.groupby('run'):
    group = group.sort_values('step')
    ax.plot(group.step, group.val_loss, 'o-', label=name)
```



**Make one read-only connection to the Spark.** This command reports its architecture and checks CPU arithmetic. 

**[run on the Spark; typed here]**

```bash
ssh -F /dev/null -o BatchMode=yes learner@192.0.2.11 'cd ~/file.transformer && OMP_NUM_THREADS=4 .venv/bin/python -c "import platform, math; print(platform.node(), platform.machine()); print(math.log2(1024)); print(6 * 63_000_000 * 2_500_000_000)"'
```

**[run on the Spark: actual output]**

```text
example-gpu-host aarch64
10.0
945000000000000000
```

The default SSH configuration failed here due to a system configuration file's ownership or permissions. The empty-configuration `-F /dev/null` invocation worked without editing any files. No plotting script was copied to the Spark and no remote output was written. Your figure remains a local artifact backed by archived observations.

### TensorBoard in two lines

**TensorBoard** is a local dashboard for recorded metrics. It reads event files, which are different from JSONL. Chapter 36 §36.4 explains exporting the same observations to those files. Start with your saved PNGs today; use this optional dashboard recipe when that chapter has created its event directory.

**[expected; optional reader commands, not executed here]**

```bash
.venv/bin/tensorboard --logdir work/chapters/ch36 --host 127.0.0.1 --port 6006
# Open http://127.0.0.1:6006/ in this laptop's browser; stop the server with Ctrl+C.
```

The second line is a shell comment giving the browser action. **Localhost**, `127.0.0.1`, refers to the machine running the browser or server. A server on Spark's localhost is not automatically available at the laptop's localhost. Chapter 27 teaches a port tunnel, an SSH connection carrying local traffic to a remote port. This optional dashboard session and its browser behavior are **(unverified: `tensorboard` is not installed in the laptop `.venv` of this checkout; Chapter 36 installed it in the Spark venv)**; this primer does not imply that saved JSONL magically becomes TensorBoard events.

### Save figures the chapters' way

The tutorial convention is `tutorial/figures/NN_description.png`, linked from a chapter as `figures/NN_description.png`; NN identifies the chapter. A future Chapter 36 plotting script would choose a path such as `tutorial/figures/36_my_sweep.png`, then save there. Today's assignment writes artifacts under `work/day0/`, so it deliberately uses that directory and leaves existing chapter figures intact. Keep the script, input data, and caption together so the picture can be regenerated. The PNG alone does not preserve parsing assumptions or experimental configuration.

### 🔬 Do: linear versus log axes

**Question.** Rule 4 above says to use logs for ratio questions and linear axes for absolute differences. Is that true *for your eyes*: when you read values off a plot, does the axis scale change how accurate you are, and for which values?

**Research move: a small perception experiment with hidden answers.** You measure your own reading error against values you cannot see while reading. William Cleveland and Robert McGill ran the classic version of this in 1984 ("Graphical Perception: Theory, Experimentation, and Application to the Development of Graphical Methods", *Journal of the American Statistical Association* 79(387), 531–554, [doi:10.1080/01621459.1984.10478080](https://doi.org/10.1080/01621459.1984.10478080); volume and pages (unverified)) and ranked visual encodings by how accurately people decode them. You run a six-point version on yourself.

**Hypothesis and prediction (write both in your log before running).** Predict which panel gives you the smaller median percent error, and predict yes/no with a threshold: "my median error on the log panel is less than half my median error on the linear panel." Also predict where the linear panel will hurt most: large values or small ones?

**Design.** One figure, two panels, six points each. Values are drawn between 10 and 10,000 from a fixed seed (log-uniform, so every decade is equally likely). The left panel uses a linear y axis from zero; the right panel uses a log y axis. The two panels use different seeds so that reading one does not tell you the other. Held fixed: figure size, grid, markers, and the reader (you). The answers are written to a file you open only after recording your estimates.

**Metric.** Percent error per point, `100 × |estimate − true| / true`; summarised as the median per panel, and separately for the small values (below 100).

**Variance source (the error bar).** The six points per panel give a min–max range. A second round with fresh seeds (`2 3`, so you have not seen those answers) is a replicate: if the panel ranking flips between rounds, your first result was luck of the draw.

**Commands [run here].** Draw the test figure (under a second):

```bash
mkdir -p work/day0/graphing
OMP_NUM_THREADS=4 .venv/bin/python - 0 1 <<'EOF'
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
lin_seed, log_seed = map(int, sys.argv[1:3])
tag = f"{lin_seed}{log_seed}"
out = "work/day0/graphing/"
truth = {}
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
for ax, scale, seed in ((axes[0], "linear", lin_seed), (axes[1], "log", log_seed)):
    y = 10 ** np.random.default_rng(seed).uniform(1, 4, 6)   # six values between 10 and 10,000
    truth[scale] = [round(float(v), 1) for v in y]
    ax.plot(range(1, 7), y, "o-")
    ax.set_yscale(scale)
    ax.grid(True, which="both", alpha=0.3)
    ax.set(title=f"{scale} y axis", xlabel="point", ylabel="value")
    if scale == "linear":
        ax.set_ylim(bottom=0)
fig.savefig(out + f"reading_{tag}.png", dpi=120, bbox_inches="tight")
json.dump(truth, open(out + f"answers_{tag}_open_after_reading.json", "w"))
print("saved", out + f"reading_{tag}.png")
EOF
```

Open `work/day0/graphing/reading_01.png` (not the answers file). Read all twelve values and save them, in point order, to `work/day0/graphing/estimates_01.json` in your editor, in this shape:

```text
{"linear": [p1, p2, p3, p4, p5, p6], "log": [p1, p2, p3, p4, p5, p6]}
```

Then score yourself:

```bash
.venv/bin/python - 01 <<'EOF' | tee work/day0/graphing/score_01.txt
import json, sys
import numpy as np
d, tag = "work/day0/graphing/", sys.argv[1]
truth = json.load(open(d + f"answers_{tag}_open_after_reading.json"))
guess = json.load(open(d + f"estimates_{tag}.json"))
for scale in ("linear", "log"):
    t, g = np.array(truth[scale]), np.array(guess[scale], dtype=float)
    err = 100 * np.abs(g - t) / t                       # percent error per point
    print(f"{scale:6s} median_error={np.median(err):6.1f}% min={err.min():6.1f}% max={err.max():7.1f}%  "
          f"small_values(<100)={np.median(err[t < 100]) if (t < 100).any() else float('nan'):6.1f}%")
EOF
```

For the replicate, run the first command with `2 3` in place of `0 1`, read `reading_23.png` into `estimates_23.json`, and score with `23` in place of `01`.

| Round | Linear median % error (range) | Log median % error (range) | Small values: linear vs log |
|---|---|---|---|
| seeds 0 1 | | | |
| seeds 2 3 | | | |

<details><summary>Author's reference (open after you have written your prediction and scored yours)</summary>

The author read `reading_01.png` once, by eye, before opening the answers **[run here]**, 2026-10-06. Estimates `{"linear": [820, 70, 20, 15, 2750, 5480], "log": [340, 7000, 27, 6800, 85, 185]}`; score:

```text
linear median_error=   4.6% min=   0.1% max=   50.4%  small_values(<100)=  33.9%
log    median_error=   1.1% min=   0.4% max=    3.0%  small_values(<100)=   0.9%
```

The log panel's median error was about a quarter of the linear panel's, and the difference came almost entirely from the small values: on the linear axis, 11, 13 and 65 all sit in the bottom pixel rows, and the reading error there was 34% against under 1% on the log axis. Large values were read about equally well on both. One reader, one round: the replicate was not run.

</details>

**Analysis questions.** Was your linear-panel error concentrated in the small values, as rule 4 predicts? Did the log panel produce any *large* errors (misreading which gridline is 2,000 versus 5,000 is a common one)? Now look again at the archived scaling figure above: which question about it does each panel answer better?

**What would change your mind.** If your log-panel error is not below half your linear-panel error in both rounds, the rule "log axes for values spanning decades" does not hold for you as a reader, and you would need to show readers the numbers (a table or labels) rather than trust the axis choice. If the two rounds rank the panels differently, six points are too few to decide, and the next step is more points, not a conclusion.

**What this does not show.** How other readers perform (you are one rater), which scale is better for *comparing* two lines rather than reading single values, or anything about the DDP measurements themselves. The efficiency numbers from entry 20 (`[1.0, 0.904724, 0.526128]`) are the same whichever axis draws them.

### 📓 Act: the researcher's log

Append an entry to your one Day 0 log, `work/day0/log.md`, in the [research log format](../code/research/research_log_template.md). Preserve your first prediction even if it was wrong.

```text
### Day 0: graphing, linear versus log reading error
Date (with timezone):
Question: does the y-axis scale change how accurately I read values that span 10 to 10,000?
Prediction (written before running): better panel ____ ; log error < half of linear: yes / no ; linear hurts most on large / small values
Result: linear median ____% (range ____); log median ____% (range ____); small values ____% vs ____%; replicate ____ ; raw: work/day0/graphing/score_01.txt
Surprise:
Prediction score (hit = all three parts right; near = two right; miss = one or none): ____
Next (one change, e.g. ask a second reader to take the same test so the rater varies, not the figure):
Critique and my response:
```

**Score the prediction** against the lines you wrote before running.

**Open questions** (one line each):

1. Does labelling every point with its value make the axis choice irrelevant, and what does it cost in clutter? [Chapter 54](54_communicating_like_a_researcher.md) treats figure captions and labels as part of the claim.
2. For a scaling plot, should efficiency or total throughput go on the y axis? Chapter 50 §50.3's DDP figure makes one choice; argue for the other.
3. How would you show the uncertainty of a single archived trial honestly? [Chapter 36 §36.4](36_experiments_one_gpu_to_many.md) produces repeated runs that make error bars possible.

**Submit for critique.** Render the prompt, replace its `TASK:` line with the Day 0 variant from [critique_prompt.md](../code/research/critique_prompt.md), and ask for a review against [rubric.md](../code/research/rubric.md) dimensions 1 and 5:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY="$(sed -n '/^### Day 0: graphing/,$p' work/day0/log.md)" ABSTRACT=none RESULTS=none \
  RAW=work/day0/graphing/score_01.txt > work/day0/graphing_critique_prompt.txt
```

Record the critique and a three-line response (agree / disagree with evidence / next step) in the entry. This adapts [MENTOR.md](../MENTOR.md) and the imported course's prediction → check → correction method.

**Done when** this prints `ok` (it fails on a fresh clone and on a copy of the author's estimates, because your `estimates_01.json` must differ from them):

```bash
test -s work/day0/graphing/score_01.txt && test -s work/day0/graphing_critique_prompt.txt \
  && test -s work/day0/graphing/estimates_01.json \
  && ! grep -q '\[820, 70, 20, 15, 2750, 5480\]' work/day0/graphing/estimates_01.json \
  && sed -n '/^### Day 0: graphing/,/^### /p' work/day0/log.md | grep -Eq '^Prediction score[^:]*: *(hit|near|miss)' && echo ok
```

## 4. When it breaks

| Symptom | Likely cause | First useful action |
|---|---|---|
| Interpreter cannot open script | Wrong working directory | Use the laptop `cd` command above |
| `ModuleNotFoundError` | Used a different Python | Retry with the existing root `.venv/bin/python` |
| Matplotlib warns about home cache | Home configuration path is unwritable | Use this script's writable `work/day0/p0d/mplconfig` cache |
| No desktop plot window | File-rendering backend selected | Open the saved PNG in your file browser |
| Log axis loses a point | Value is zero or negative | Inspect the table; choose another scale and disclose the reason |
| JSON parser rejects metrics | JSON array confused with JSONL | Check the file format and `lines=True` choice |
| Source join raises an error | Final step or loss does not match | Inspect the exact JSON and companion `.txt`; do not suppress the check |
| Metrics plot has one marker | Only one eligible observation exists | Keep that limitation; run a sweep later through Chapter 36 |

## 5. Go deeper

| Need | Tutorial depth | Imported-course depth or tool |
|---|---|---|
| Coordinates, slopes, interpolating versus extrapolating | [Chapter 2 §2.10](02_math_from_zero.md#210-derivatives-how-a-change-in-input-changes-the-output) | [Lesson 008](../prereq/lessons/01_foundations/008_functions_coordinates_and_lines.md); assessment 01 item 18 |
| Units, pooled rates, honest denominators | Chapter 22 §22.5; Chapter 36 §36.7 | [Lesson 005](../prereq/lessons/01_foundations/005_ratios_percentages_and_units.md); assessment 01 item 10 |
| Logarithmic scales and growth | Chapter 8 §8.13; Chapter 49 §49.4 | [Lesson 014](../prereq/lessons/02_algebra/014_exponentials_and_logarithms.md); resource-growth project |
| Loss-curve reading | [Chapter 18 §18.10](18_optimization_deep_dive.md) | [Language and mental models](../prereq/references/LANGUAGE_AND_MENTAL_MODELS.md): observation versus hypothesis |
| Memory versus batch and sequence length | [Chapter 22 §22.3](22_scaling_and_systems.md) | Lesson 006 on dimensional growth |
| Profiling and throughput plots | [Chapter 32 §32.9](32_profiling_and_optimization.md) | `code/nvidia/plot_multigpu.py` for validated archived rates |
| JSONL, dashboard, and sweep | [Chapter 36 §§36.4–36.5](36_experiments_one_gpu_to_many.md) | Pandas route in `code/day0/plot_basics.py` |
| Fits, frontier claims, repeated trials | [Chapter 49 §49.4](49_reproducing_papers.md) | [Lesson 027](../prereq/lessons/03_linear_algebra/027_orthogonality_least_squares_and_qr.md) for least squares; `code/research/audit49.py` |
| A caption suitable for public work | [Chapter 50 §50.3](50_producing_public_work.md) | `code/research/analyze_scaling_50.py` and claim-checking tools |



Assessment 01 item 20 asks what would justify extrapolation. Lessons 027–029 go deeper into fitting and variation.

## ✅ Check yourself

1. What does equal spacing on a log axis mean? **Answer:** Equal ratios, rather than equal differences in the original units.
2. Where does today's throughput come from? **Answer:** The archived terminal logs, joined to the final step and loss in companion JSON files.
3. Why omit measured error bars here? **Answer:** Repeated trials are unavailable. Illustrative bars are explicitly labeled and do not estimate this benchmark's uncertainty.
4. Can this checkout's metrics figure establish a loss trend? **Answer:** At authoring time, no: it contained one eligible observation and validated the pipeline only. The re-run now plots 11 Chapter 36 runs; each shows a short within-run trend, but one seed per learning rate still cannot rank the learning rates.
5. Does a lower weak-scaling efficiency mean lower aggregate throughput? **Answer:** Not necessarily. Efficiency compares throughput with the device-count-scaled baseline; total throughput can still rise, as in today's larger workload.

## Sources

Accessed 2026-12-08. All twenty `plot_basics.py --lesson` outputs, the full `plot_basics.py` run and the linear-versus-log scoring of the author's estimates were re-run that day; transcripts are in `runs/review_20261208/aud-primers/py_c_net/plot_basics.txt`.

**Primary sources**

1. *matplotlib.figure.Figure.savefig*, Matplotlib 3.11 documentation, <https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.savefig.html>. `dpi` and `bbox_inches='tight'`. Used in entry 16 and the ten-line plot.
2. *Backends*, Matplotlib documentation, <https://matplotlib.org/stable/users/explain/figure/backends.html>. Agg is a non-interactive backend that writes files. Used in the ten-line plot and section 4.
3. `matplotlib.scale.LogScale` docstring in the installed Matplotlib 3.11.2 (`.venv/bin/python -c "import matplotlib.scale as s; help(s.LogScale)"`). Non-positive values are clipped or masked. Used in entry 7.
4. *pandas.read_json*, pandas documentation, <https://pandas.pydata.org/docs/reference/api/pandas.read_json.html>. `lines=True` reads one JSON object per line. Used in entry 17.
5. W. S. Cleveland and R. McGill, “Graphical Perception: Theory, Experimentation, and Application to the Development of Graphical Methods”, *Journal of the American Statistical Association* 79(387), 1984, <https://doi.org/10.1080/01621459.1984.10478080>. Used in the 🔬 experiment.

**Secondary sources to expand with**

- Edward Tufte, *The Visual Display of Quantitative Information*: the standard text on honest figures.
- Claus Wilke, *Fundamentals of Data Visualization* (free online): axes, scales and uncertainty with worked figures.
- William Cleveland, *The Elements of Graphing Data*: the book-length version of the 1984 paper.
- The Matplotlib “Quick start guide” (matplotlib.org): the figure/axes model used in entry 15.

**Unverified claims**

- The Cleveland and McGill volume, issue and page numbers: the DOI resolves to the publisher, but the publisher page refused an automated fetch on 2026-12-08, so the bibliographic details were not read from the page. (unverified)
- The TensorBoard recipe stays `[expected]`: `tensorboard` is not installed in the laptop `.venv`.
