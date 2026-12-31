# Writing 3: From draft to published — process, figures, tables, LaTeX, submission, review response, thesis

> **Level:** 101 → 301. Assumes [Writing 1: Grammar and style](00_writing_1_grammar_and_style.md) and [Writing 2: The research paper](00_writing_2_the_research_paper.md). You need a draft and its evidence, not a publication record.
> **Goal:** Turn a research draft into an inspectable submission, answer reviews with evidence, and carry the resulting paper into a public version and a coherent thesis chapter.
> **Code:** [`submission_check.py`](../code/writing/submission_check.py), [`figure_check.py`](../code/writing/figure_check.py), [templates](../code/writing/templates/), [tests](../code/writing/test_writing_3.py).
> **Time:** Plan several focused sessions, then repeat the process on your own paper. The calendar below is a planning example, not a measured time-to-publication prediction.

A draft becomes publishable through a sequence of decisions. What does the evidence support? What does the reader need to see? Which details belong in the main paper? Which files will a reviewer actually receive? What changes when a reviewer identifies a real weakness? Those decisions are connected: a beautiful figure that encodes the wrong comparison can make the final paper worse.

Writing 1 handles sentences and editing. Writing 2 handles the research argument and the jobs of individual sections. This part handles production: getting an argument through revision, visualization, typesetting, submission, review and release without losing its meaning. For section anatomy, return to Writing 2 instead of trying to solve a weak introduction with formatting. For public repositories and posts, use [Chapter 50 §§50.2–50.6b](50_producing_public_work.md#502-the-repository-standard-make-the-evidence-executable); for maintained code and review practice, use [Chapter 51 §51.4](51_contributing_to_open_source.md#514-the-mechanics-make-the-work-reproducible-and-reviewable). We build the manuscript-side connections here.

**Evidence labels.** `[run here]` means a CPU command was executed in this checkout. `[from docs]` identifies a fetched primary documentation page, checked on 2026-10-06 and opened again on 2026-12-08 (see Sources). `[expected]` means an illustrative command was not executed. Constructed examples are labelled; they are not measurements of a research method. The author evidence is under `runs/research/reference/writing/part3/` (local/historical artifact omitted). Your work belongs under `work/writing/`. The checkers refuse report destinations inside `runs/research/reference`, including destinations reached through symlinks.

## W3.1 A writing process that exposes uncertainty

> **Mental model:** A draft is a testable arrangement of claims and evidence; this replaces the idea that writing is polishing sentences until they sound professional; write the claim that your next revision must make checkable.

A **zero draft** is a complete but rough account of the argument, with explicit gaps. It is useful because it exposes dependencies. If you cannot write the caption without inventing an uncertainty estimate, you have discovered missing analysis. If you cannot explain why a baseline belongs in the table, you may have an experimental-design problem. Discovering either problem early is productive writing.

Begin with an evidence inventory. Make a row for each intended claim and record the observation, the file containing it, the analysis that produced the displayed value, and the scope within which the claim is justified. Add a column for the most plausible competing explanation. This inventory is private working material. It is not another Related Work section, and it need not be pretty. Its purpose is to stop a familiar failure: drafting the attractive conclusion first and searching selectively for numbers that appear to support it.

Next make a claim outline. Each major block should have a sentence stating what the reader will know afterward. Under that sentence put the table, figure, proof or source that earns it. Where support is missing, write a visible action such as “check whether the evaluation split was fixed.” Do not write a plausible value. A visible gap can be assigned and resolved; a guessed number becomes difficult to distinguish from real evidence once several people edit the document.

Then write the zero draft through to the end. Use ordinary sentences, provisional captions and simple tables. A rough complete argument is easier to diagnose than a polished introduction attached to an empty results section. You are not committing to the final section order. You are discovering whether the sections connect. Keep terminology stable enough that a collaborator can follow the draft, but defer disputes over a synonym until the underlying claim is settled.

**Claim-first revision** asks whether every important conclusion follows from something the reader can inspect. Read only the topic sentences, headings and captions. This compressed document should still reveal the question, comparison, result and boundary. If it reads like a travel diary—“we next tried,” “we also explored,” “finally we noticed”—reorder it around the reader's questions. The chronology can remain in the research log. The paper needs the dependencies of the argument.

After claim revision, perform a reproducibility read. Pick a stranger's viewpoint: which data split, which checkpoint, which metric denominator, which selection rule, and which environment would they need? Follow one headline value back to the raw record. Follow the plotting command forward to the figure. Check whether the text refers to the same configuration. This is where you catch a table copied before a rerun or a caption still describing an earlier smoothing choice.

Only then polish the prose with [Writing 1 §W1.10](00_writing_1_grammar_and_style.md#w110-editing-method). Polishing includes shortening, improving transitions, fixing grammar and making terms consistent. It should not increase the confidence of the claim. A common destructive edit changes “was lower in this screen” to “improves performance.” The latter is shorter, but its scope and causal meaning differ. When accepting an edit, ask what changed in the proposition, not merely whether the sentence reads more smoothly.

The passes can overlap, but distinguish their goals. During a claim pass, leave a marker for a punctuation issue and continue. During a style pass, reopen the claim pass if you discover a real ambiguity. This prevents both extremes: endless polishing that avoids hard reasoning, and perpetual restructuring that never produces a readable document. A revision pass ends when its explicit question has been answered, not when you feel tired of looking at the file.

### Make daily writing observable

“Write today” is too vague to recover after an interruption. “Explain why Figure A uses processed tokens rather than optimizer steps” is an action with an observable result. End each session with a restart note: the next sentence to write, the unresolved question, and the file needed to answer it. Keep these notes in `work/writing/process.md`, separate from submission prose. They let you resume without rereading the entire paper.

Use output goals that match the stage. During outlining, a claim–evidence map is progress. During drafting, a rough section is progress. During revision, deleting a misleading paragraph is progress. Word count is a useful budget but a poor measure of scientific progress. A long draft that hides a confounder is less ready than a shorter draft that states it plainly.

When blocked, classify the block. An **evidence block** means you do not know the answer; inspect the run or narrow the claim. A **structure block** means you know the pieces but not their order; write the reader's next question between paragraphs. A **language block** means the meaning is settled but difficult to express; use Writing 1's editing method. A **decision block** means collaborators disagree about what the paper claims; resolve that disagreement before smoothing the prose around it.

A useful private change log records claim changes separately from copyedits. “Replaced universal learning-rate recommendation with a screen-specific ranking” deserves a note because it affects the title, abstract, conclusion and caption. “Fixed article before acronym” usually does not. This distinction helps coauthors review the consequential changes without rereading every comma. It also protects against accidentally restoring an overclaim from an older draft.

### A revision exercise with an answer

Constructed working note: “The results look good. Make the plots nicer and submit.” Rewrite it as actions that can fail. A defensible answer is: “Check that the validation split and metric match across the compared runs. Regenerate the figure from archived logs. State the tested budget in the caption. Ask a reader to recover the comparison without the surrounding paragraph. Submit only after the draft and its references pass the package check.”

The revision is longer because the original note contained no operational meaning. Later you can compress the action list into your project tracker. The important change is that a collaborator can now tell whether the work is finished. “Nicer” has become “the intended comparison can be recovered,” and “good” has become a check of the evidence contract.

## W3.2 Work backward from a real deadline

> **Mental model:** A deadline is the end of a dependency chain; this replaces planning by the number of blank pages; put the earliest external dependency on your calendar now.

A **dependency** is a task whose output another task needs. Caption review needs a stable figure. Figure generation needs a verified analysis table. The analysis table needs completed and interpretable runs. Author approval needs the final argument and the actual PDF. Submission-account approval may need lead time unrelated to any of those. A writing calendar is therefore more useful when it schedules dependencies than when it assigns an equal number of pages to every day.

Use the existing [conference calendar](../code/research/phd/templates/conference_calendar.md) and [PhD Part 3 §P3.2](00_phd_research_3_phd_research_in_ai.md#p32-the-conference-cycle-one-year-on-a-page) for the field's cycle. Here we work backward from one real date to demonstrate project planning. Choosing this example does not imply that a language-model screen belongs at a vision conference. Venue fit comes before convenience of deadline.

**[from docs]** The [CVPR 2027 dates page](https://cvpr.thecvf.com/Conferences/2027/Dates) lists paper registration on November 10, 2026, submission on November 16, and supplementary material on November 23, all Anywhere on Earth. The earlier calendar agrees on these dates. All three dates had passed when this page was reopened on 2026-12-08, so read the calendar below as a dated worked example. Recheck your actual track before using them; do not infer that another venue gives extra time for supplementary files.

The remaining dates below are deliberately chosen planning offsets, not venue requirements. They are computed by `figure_check.py --timeline`, which uses calendar arithmetic rather than a remembered day of the week. The evidence-inventory date is already just before the documentation date for this chapter. If you start late, that signals a compressed schedule; it does not make the prerequisite disappear.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/writing/figure_check.py --timeline
```

```text
2026-10-05 evidence inventory
2026-10-12 zero draft
2026-10-19 claim revision
2026-10-26 external read
2026-11-02 figures and template
2026-11-09 submission rehearsal
2026-11-10 registration deadline
2026-11-14 internal freeze
2026-11-16 paper deadline
2026-11-23 supplement deadline
```

At the evidence-inventory checkpoint, decide what result the paper can honestly claim now. Separate essential missing evidence from desirable extensions. An experiment is essential when the main interpretation would remain unsupported without it. An extension is desirable when it explores a new scope beyond the present claim. Calling every extension essential makes any deadline impossible; calling every difficult control an extension makes the paper unreliable.

At the zero-draft checkpoint, require a readable route through the entire argument. Figures may still have provisional styling, but their data and intended message should be identified. Give collaborators the whole draft with a question such as “Which main claim lacks a sufficient comparison?” Asking for general feedback on an unfinished fragment often produces sentence edits because those are the only things the reader can assess.

At the claim-revision checkpoint, freeze the main scope. A freeze is a coordination decision, not a ban on correcting mistakes. If a serious flaw appears, change the scope or delay submission. Otherwise, record attractive new ideas in a later-work file rather than repeatedly rebuilding the paper around them. The closer the deadline, the more expensive a scope change becomes because it propagates through figures, tables, abstract, checklist and author approval.

At the external-read checkpoint, recruit a reader who did not build the experiment. Send a complete PDF or readable Markdown, a precise question, and a realistic return date. A useful request is “Tell me what you think the main claim is and identify the first place you could not verify it.” This tests communication and evidence together. It is more informative than asking whether the paper seems impressive.

At the figures-and-template checkpoint, place actual exports into the venue layout. Read them at their final size. A figure that works in a notebook can fail inside a narrow column. A table that fit in Markdown can overflow in LaTeX. Leave time for these discoveries, because they may require choosing a different display rather than reducing fonts.

At the submission rehearsal, complete the form fields as far as the system allows, check author profiles and conflicts, upload a candidate, and download it again. Save the returned file separately from the local build so you can compare them. Know which fields lock at registration. Treat the form and supplementary upload as part of the submission, not as clerical work after the scientific writing is finished.

The internal freeze leaves room for a broken reference, corrupted upload, absent coauthor or time-zone misunderstanding. It is a planning buffer, not evidence that you can solve a scientific flaw overnight. Keep one person responsible for the final upload and one person responsible for checking the downloaded result. They can be the same person in an independent project, but those should remain separate actions.

### Plan a failure path

A fallback is not a second venue to which you simultaneously send an overlapping archival submission. It is the next action if the current submission is not ready or is rejected, subject to the venues' rules. Write the fallback before the deadline. That makes “we need another control” a research decision rather than a crisis about losing the only opportunity you imagined.

Use a readiness table with columns for claim, essential dependency, owner, latest useful completion date, and action if missing. For example, if the seed check is missing, the action might be to present a descriptive screen with an explicit uncertainty limitation, provided that narrower contribution is meaningful. If the data provenance is missing, the action may be to stop the submission. These are different kinds of incompleteness and should not share a generic “pending” label.

Plan reviewer response and release work too. The paper deadline does not end the project. Keep the exact submitted version and a copy of the analysis environment accessible during review. A reviewer may ask about a number months later, when your working branch has changed. If you cannot reconstruct the submitted figure, even a simple clarification becomes unnecessarily risky.

## W3.3 Figures are measurements arranged for a reader

> **Mental model:** A figure is a visual claim with a decoding key; this replaces treating plotting as decoration; write its one message before selecting its colours.

A figure has several jobs at once. It must represent the observations faithfully, make the important comparison easy to find, and expose the information needed to interpret that comparison. A visually clean plot can fail all three jobs if its axis units are ambiguous. A crowded plot can contain correct values and still fail because the reader cannot tell which curve answers the paper's question.

Start with a sentence: “In this screen, training and validation losses separate as optimization continues.” That sentence suggests a shared horizontal axis, clearly distinguished training and validation traces, and units that identify the loss. It does not suggest a decorative network diagram or a bar chart of the final values alone. The representation follows the question.

A **mark** is a visible element such as a point, line or rectangle. An **encoding** maps a quantity or category onto a visual property such as position, length, colour or marker shape. Position on a shared axis is useful for comparing values. Colour can group categories, but it should not carry the only distinction between two important traces. A line connects observations in an order; that connection can imply interpolation or continuity even when you did not intend it.

For each axis, identify quantity, unit, direction and transform. “Step” is not a complete budget definition if batch size or accumulation differs. “Loss” is not a complete unit if one tokenizer produces characters and another produces subwords. “Compute” is not enough if the plotted value is an analytical FLOP proxy rather than elapsed time. These are scientific distinctions expressed through labels.

The program's [`plot_curves.py`](../code/data/plot_curves.py) is a useful starting point. It reads preserved observations instead of retraining, labels optimizer steps, separates train and validation series, and places the character-level history in its own panel. The original [Chapter 39 figure](figures/39_data_curves.png) distinguishes nats per subword token from nats per character. Preserve that distinction in a redesign. Equal words in a y-axis title do not make incompatible denominators comparable.

### Audit real program figures before redesigning them

The following audit concerns suitability for a particular paper layout. It does not label the original authors or the original teaching displays as wrong. A wide explanatory figure may be useful in a tutorial and too dense in a paper column. A redesign must state which information it removes.

| Source inspected | What already works | Risk when reused in a paper | Redesign and remaining limit |
|---|---|---|---|
| `tutorial/figures/39_data_curves.png` | Separate token units; explicit training/validation traces | Three panels shrink together; reader must search for the intended observation | Extract the paper-control panel, add redundant markers and a claim title; disclose that other panels were omitted |
| `tutorial/figures/36_lr_sweep.png` | Held-out metric and seed in legend; observed points visible | Colour is the primary trace distinction; a screening winner can be overread as a stable optimum | Use distinct markers and line styles; title it an observed seed-specific screen |
| `tutorial/figures/49_scaling_frontier.png` | Compute proxy labelled; title rejects a universal scaling law | Multiple views and a fitted line compete with the bounded message in a narrow column | Show the observed envelope alone without the fitted exponent; retain the full source figure as context |

The first redesign uses the records already consumed by `plot_curves.py`. The additional program audits read Chapter 36 JSONL records and Chapter 49's preserved frontier, not pixels digitized from a screenshot. No training is performed. Provenance sidecars record source paths and hashes, so a future reader can distinguish a new display from a new experiment.

**[run here]**

```bash
OMP_NUM_THREADS=4 MPLCONFIGDIR=/tmp/writing3-mpl \
  .venv/bin/python code/writing/figure_check.py --program \
  --out /tmp/writing3-figures
```

```text
Ch36 LR=0.0003 final validation=3.2199
Ch36 LR=0.001 final validation=2.9058
Ch36 LR=0.003 final validation=3.0184
Ch49 observed envelope points=6; no fitted law or seed error bars
```

For your own run, set `--out work/writing/figures`. The reference exports were copied from the temporary rendering directory into the protected author archive after execution. The CLI itself does not gain an exception for author evidence.

Three learning-rate traces distinguished by markers and line styles, with an explicitly seed-specific title. (local/historical artifact omitted)

**Caption.** Learning-rate ranking in the archived Chapter 36 screen is conditional on the displayed optimizer-step budget and seed. Points show held-out cross-entropy in nats per character; colours, shapes and line styles identify learning rates. The display contains observed checkpoints from the preserved run logs. It has no across-seed error bars because these traces do not provide independent seed repeats. The lower endpoint is a screen result, not evidence for a universal learning-rate recommendation.

Observed loss envelope against a logarithmic training-compute proxy, without an extrapolating fit. (local/historical artifact omitted)

**Caption.** The Chapter 49 archive's observed envelope associates larger training-compute proxies with lower validation losses over the selected points. The horizontal axis is logarithmic and represents the analytical proxy `6ND`; the vertical axis is validation cross-entropy in nats per UTF-8 byte. The dashed connection guides the eye between archived points and is not a fitted law. This extracted view omits non-envelope configurations and cannot establish the continuous compute optimum or seed uncertainty; consult the original full-grid figure for the omitted comparisons.

### Design for the final physical size

Matplotlib's `figsize` is specified in inches. Font sizes are in points. A raster export also has a pixel density, usually described as DPI, dots per inch. These quantities are related but not interchangeable. Enlarging the pixel count does not make tiny text larger relative to the figure. If you export a physically wide figure and then shrink it into a narrow column, every label shrinks with it.

Choose the intended placement first. Use one coherent font scale for labels, ticks, legend and annotations. Inspect the resulting PDF at ordinary reading size, then inspect a printed or otherwise reduced copy if that is how the paper will be read. Zooming until the plot looks pleasant is not a readability test. The reader should not need to compensate for your layout.

The demo uses an explicit native size and exports both PNG and PDF. Its metadata records that size before export. It avoids a tight bounding-box export that would change the canvas dimensions without changing the recorded figure size. A tight export can be useful, but then you should measure the exported dimensions and account for the new placement. “The source says this width” is weaker evidence than inspecting the actual file used in the paper.

A **vector** file stores drawing instructions such as paths and text. A **raster** file stores a grid of pixels. PDF can contain vector graphics, raster images, or both; the extension alone does not prove that every element is resolution independent. SVG is useful for web displays, while a venue's LaTeX workflow may prefer PDF for line plots. PNG is convenient for previews and lossless screenshots. JPEG compression is generally a poor choice for sharp labels and line art because it can introduce visible artifacts.

For a raster image, effective density at placement is pixel width divided by placed width in inches. Metadata DPI is only a suggested physical interpretation of those pixels. Changing the DPI tag cannot recover missing detail. The checker therefore treats its threshold as a screening rule and explicitly asks for placed-size inspection. It is not enforcing a universal publication standard.

### Colour that survives different readers

**[from docs]** The [Okabe–Ito colour universal design guidance](https://jfly.uni-koeln.de/color/) explains why colour choices and redundant distinctions matter for readers with different colour vision. This chapter uses selected colours from that palette, including blue `#0072B2`, vermilion `#D55E00`, and bluish green `#009E73` (the page gives the palette values in a figure, so compare the codes with that figure), together with marker and line-style differences. No palette makes every combination accessible on every background; verify contrast and decoding in the final display.

**[from docs]** Matplotlib's [colormap guide](https://matplotlib.org/stable/users/explain/colors/colormaps.html) distinguishes sequential, diverging and other map families and discusses perceptual properties. Use a sequential map for ordered nonnegative magnitude, a diverging map when deviations around a meaningful center matter, and categorical colours for unordered identities. The demo uses `cividis` for an ordered heatmap. A rainbow map can create apparent boundaries that do not correspond to equal changes in the data.

Do not solve accessibility by changing colour alone. Keep symbols large enough to identify, make lines distinguishable in grayscale, place labels near what they identify when practical, and write useful alternative text. Alternative text should explain the comparison and conclusion, not merely say “graph.” It should also avoid asserting a result that the visible plot and caption do not support.

## W3.4 Six bad-figure patterns, repaired in code

> **Mental model:** A plotting repair should correct the inference a reader is likely to make; this replaces choosing a prettier style sheet; name the misleading inference before changing the code.

The examples below are **constructed failure patterns that can occur in AI papers**, not accusations about named papers or estimates of their frequency. The first group deliberately degrades a display of real Chapter 39 observations. The uncertainty, scale and heatmap examples use constructed data. Their purpose is to teach diagnosis. You must not insert their values into a research results section.

All six pairs are implemented in [`figure_check.py`](../code/writing/figure_check.py), using the noninteractive `Agg` backend. A **backend** is the component that renders a figure; `Agg` renders to files without requiring a display server. The same function used by the demo is exercised by the tests. The excerpts below explain the changes rather than defining separate plotting programs that could drift from the tested implementation.

**[run here]**

```bash
OMP_NUM_THREADS=4 MPLCONFIGDIR=/tmp/writing3-mpl \
  .venv/bin/python code/writing/figure_check.py --demo \
  --out /tmp/writing3-figures
```

```text
source runs/39/paper_control/metrics.jsonl
final step=1000 train=0.0420 validation=8.7972
constructed seed means 2.9150 3.0004
constructed seed SD 0.0749 0.0978
rendered 6 bad/fixed pairs; 12 PNG + 12 PDF; Agg backend
```

The reference files live in the figure archive (local/historical artifact omitted). To reproduce them as reader work, replace the output argument with `work/writing/figures`. If the archived Chapter 39 logs are absent, the demo explicitly announces and records a constructed fallback. That fallback keeps the teaching program runnable; it must not be described as a replay of the research observations.

### Pattern A: axes that make the reader guess

Bad display: curves appear under a title such as “Results,” with no units or series key. The reader may infer that lower is better, but cannot know whether the horizontal axis counts updates, tokens, epochs or elapsed seconds. Even a correct trend becomes uninterpretable if the comparison budget is unclear.

Repair: identify the horizontal budget, vertical measurement and series. In the code, the relevant operations are:

```python
ax.set(xlabel='Optimizer step', ylabel='Loss (nats / subword token)')
ax.legend(fontsize=9)
ax.set_title('Training and validation diverge', fontsize=11)
```

Constructed bad display of real Chapter 39 observations: missing labels leave both curves ambiguous. (local/historical artifact omitted)

Repaired display identifies optimizer steps, loss units, and the training and validation traces. (local/historical artifact omitted)

The fix does more than add words. “Subword token” prevents the reader from comparing this y-axis directly to the character-level panel in the original figure. “Optimizer step” states what has actually been aligned. The title directs attention to the separation of traces without claiming that the plot alone identifies its cause. A reader can now ask the next scientific question: what in the dataset or protocol explains that separation?

A useful audit question is whether a unit could be recovered from the code without interpreting a variable name. A variable called `loss` might contain batch means, a token-weighted mean, or a sum. Inspect the evaluator. The plot is the last stage of that measurement pipeline, so labeling cannot repair an undefined estimator upstream.

### Pattern B: colour is the only identity channel

Bad display: red and green lines have the same style, no markers, and similar brightness. Some readers cannot reliably distinguish them. Even readers who can distinguish the screen colours may struggle after grayscale printing or when the plot is projected badly.

Repair: pair colour with shape and line style. The tested plotting loop uses the same ordered tuples for labels, colours, markers and styles, keeping their association explicit:

```python
# Excerpt from demo(): y and label are selected by the same loop.
ax.plot(x, y, label=label, color=colour,
        marker=marker if fixed else None,
        linestyle=style if fixed else '-')
```

In the fixed case, circles and a solid line identify training, while squares and a dashed line identify validation. The bad export (local/historical artifact omitted) and fixed export (local/historical artifact omitted) preserve the observations. The change is entirely in the encoding. That makes it possible to test comprehension without confounding the design change with new results.

Do not use a different colour for the same method in every figure. Establish a paper-wide visual vocabulary. If blue means baseline in the main result, preserve that mapping in the ablation unless there is a strong reason to change it. Consistency reduces the amount of legend decoding the reader must repeat. If a panel necessarily uses another mapping, state it visibly.

### Pattern C: a notebook-sized figure shrunk into a column

Bad display: a large canvas contains tiny labels and a crowded legend. It looks tolerable when opened full-screen, then becomes illegible after reduction. The figure is technically high resolution, so a file-size check alone will not expose the failure.

Repair: design the native canvas for the intended reading size and use explicit type sizes. The demo changes the physical size and removes the deliberately tiny fonts:

```python
fig, ax = plt.subplots(figsize=(5.4, 3.5))
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(path, dpi=300)
```

Compare the bad (local/historical artifact omitted) and fixed (local/historical artifact omitted) exports at equal placed width. The native dimensions here are teaching choices, not a claim about a venue's column width. Read the target template to determine placement. If the plot remains too dense, simplify its content or use a wider figure rather than repeatedly reducing the text.

An annotation is part of the figure's type system too. A careful axis font does not help if the only statement of an exclusion is an unreadable note in a corner. Put essential exclusions in the caption and use annotations to point to observations. Long methodological qualifications usually belong in the caption or main text, where they can be read at the document's normal size.

### Pattern D: uncertainty disappears behind a winner

Bad display: two bars show means, the y-axis is truncated, and the title announces a winner. The bars hide the spread of the underlying observations. Their lengths also invite a ratio interpretation from an arbitrary baseline. A small vertical difference can look decisive without any estimate of how variable it is.

Repair: show individual constructed observations, a mean marker and an explicitly defined dispersion measure. The executable code computes sample standard deviation across the rows and labels that choice:

```python
mean = observations.mean(axis=0)
ax.errorbar([0, 1], mean,
            yerr=observations.std(axis=0, ddof=1),
            fmt='o', color='#0072B2', capsize=4)
for row in observations:
    ax.scatter([0, 1], row, color='#777777', s=12)
```

Constructed mean-only bars with a truncated baseline visually overstate a winner. (local/historical artifact omitted)

Constructed observations and sample standard deviations make the spread visible. (local/historical artifact omitted)

A **standard deviation**, SD, summarizes the spread of observations. A **standard error**, SE, describes uncertainty in an estimator under assumptions about sampling and dependence. A **confidence interval** is produced by a specified procedure with a stated coverage interpretation. These are not interchangeable labels for the same whisker. The demo shows sample SD, not a confidence interval, and makes no significance claim.

Define the unit of replication. Different seeds can expose training variation; different evaluation examples expose another source of variation. Checkpoints from one trajectory are not independent training runs. Repeatedly evaluating a deterministic model on the same data does not estimate training-seed variability. The correct uncertainty analysis depends on the inference you want, not on which plotting function is convenient.

If the scientific question is a paired difference, plot or analyze those differences. Marginal error bars around two means can conceal the dependence induced by shared seeds, examples or machines. For inference and comparisons, use [Chapter 63](63_evaluating_research_claims.md), [Writing 2 §W2.8](00_writing_2_the_research_paper.md#w28-experimental-setup-define-the-conditions-of-the-claim), and [§W2.9](00_writing_2_the_research_paper.md#w29-results-report-the-comparison-that-answers-the-question). Here the production duty is to preserve the meaning of the chosen analysis in labels, marks and captions.

When repeats are absent, state that absence. You may show the observed trace and restrict the conclusion. You may not invent a band from neighboring checkpoints and call it seed uncertainty. A beautifully shaded confidence region with the wrong replication unit is more misleading than an honest single-run plot.

### Pattern E: the axis hides the budget structure

Bad display: budgets separated by multiplicative factors are plotted on a linear horizontal axis. Most observations crowd near the origin. The reader sees almost no detail where the budget choices actually differ, while the longest interval dominates the visual slope.

Repair: use a logarithmic axis when ratios are the relevant spacing, and name that transformation in the caption:

```python
ax.set_xscale('log')
ax.set(xlabel='Constructed training tokens', ylabel='Loss (nats / token)')
```

The bad (local/historical artifact omitted) and fixed (local/historical artifact omitted) plots contain the same constructed points. On a log axis, equal distances represent equal ratios rather than equal additive differences. That is useful for budget comparisons across scales. It does not make a relationship a power law; a scientific claim about scaling requires appropriate fitting, uncertainty and scope.

A logarithmic axis cannot display zero or negative values. Do not silently replace zero with a small positive value to make a plot render. Determine whether zero is meaningful, missing, below a detection threshold or a data error. Use a different representation or explicitly explain any justified transformation. A transform changes how distances are read, so it belongs in the caption contract.

Do not confuse taking the logarithm of a measurement with using a log display axis. If you plot logged values on an ordinary axis, the labels should name the transformed quantity. If you use a logarithmic axis, tick labels may remain in the original units. Taking a log and then using a log axis changes the representation again. Verify the code rather than guessing from the appearance of tick labels.

### Pattern F: a heatmap invents visual boundaries

Bad display: a rainbow map converts smoothly changing values into abrupt-looking colour bands, and no colorbar states the mapping. The reader can recognize shapes but cannot recover what colour differences mean. In an attention plot this encourages unsupported stories about “strong” or “specialized” regions.

Repair: use an ordered map appropriate to the quantity and expose the numeric mapping:

```python
im = ax.imshow(grid, cmap='cividis', vmin=0, vmax=1)
fig.colorbar(im, ax=ax, label='Constructed value (arbitrary units)')
ax.set(xlabel='Key position', ylabel='Query position')
```

Compare the bad (local/historical artifact omitted) and fixed (local/historical artifact omitted) versions. Both are constructed diagnostic grids, not outputs of a trained attention head. The fixed limits make the mapping explicit. Across panels, keep identical limits when colour is meant to support a direct value comparison; if normalization differs, state it prominently.

Even the repaired map does not prove a mechanistic explanation. A visual association can motivate a test, but a claim about causal importance requires more than an attractive attention pattern. Figure production should make that distinction easier to see. A caption that leaps from “high weight” to “the model relies on this token” can undo an otherwise careful visualization.

### The caption contract

A caption should answer the questions a careful reader asks when the figure is separated from the paper: what is shown, under which conditions, how marks encode quantities, what aggregation or uncertainty means, and what the display cannot establish. Start with the bounded message, then supply the decoding key. Do not repeat every sentence in the results paragraph.

Use [`figure_caption.md`](../code/writing/templates/figure_caption.md). Its fields are prompts, not a required final writing style. A finished caption should read as connected prose. Put detailed provenance in a short final sentence or a linked supplement when permitted. Keep units and uncertainty definitions close enough that the reader does not have to search the methods section to decode a whisker.

Constructed weak caption: “Results on the dataset. Our method is better.” Constructed repair: “The observed learning-rate ranking depends on the selected checkpoint in this seed-specific screen. Points show held-out cross-entropy in nats per character at the archived optimizer steps; markers and line styles identify learning rates. Lines connect observed checkpoints and do not represent repeated trials. No across-seed uncertainty is available for these traces.” The repair makes a different, narrower claim and tells the reader how to inspect it.

Caption length should follow ambiguity, not habit. A simple schematic may need little statistical explanation. A multi-panel empirical figure may need a longer caption because its panels encode different quantities. If a caption becomes a methods appendix, ask whether the figure is trying to answer too many questions. Splitting the display may improve both reading and scientific interpretation.

### What the checker can and cannot know

For a Python input, `figure_check.py` parses the abstract syntax tree: a structured representation of source code. It looks for explicit labels, font settings, size, DPI, legend calls and suspicious colormap literals. It does not execute the input script. This avoids unexpected training or arbitrary side effects during an audit. It also means settings hidden inside helpers or configuration files can produce false warnings.

For a saved image, the checker reads format, pixels and available DPI information. PNG/PDF exports from this demo also have JSON sidecars containing artist metadata captured before export. The sidecar includes a hash of the exact file. A mismatched hash is reported as stale metadata. This protects against accidentally auditing labels from yesterday's figure while displaying today's image.

A sidecar is not independent proof that a caption is true. It can tell you that an axis is labelled, not that the label matches the evaluator. Without such metadata, a saved raster does not reliably reveal font sizes, legends or axis semantics through ordinary file metadata. The checker says those properties are unknown and requires visual inspection. Do not interpret a lack of machine-detected issues as a completed figure review.

## W3.5 Tables: let the reader recover exact comparisons

> **Mental model:** A table is a structured lookup and comparison tool; this replaces treating it as a compact spreadsheet dump; write the question a reader will answer by scanning one row or column.

Use a table when exact values, conditions or categorical distinctions matter more than the shape of a trend. Use a figure when the relationship across an ordered variable is the main result. A table can be better for configuration details, per-dataset scores, exclusions, or a small set of resource–quality tradeoffs. A figure can be better for learning trajectories, distributions, calibration curves or scaling behavior. Sometimes both are justified: the figure explains the pattern and the supplementary table preserves exact values.

A table needs a reading direction. If rows are methods and columns are datasets, the reader compares down a column. If rows are budgets and columns are quantities, the reader may compare across a row. Avoid mixing these tasks without visual grouping. A row should represent one well-defined experimental condition, not an informal collection of favorable settings from different runs.

Put units in headers where they apply to all entries. Mark whether higher or lower is preferred when that is not obvious. Separate measured values from unavailable values. A dash can mean not measured, not applicable or missing; define which. Never replace an unavailable baseline with zero, because zero is a measurement with a numerical meaning.

Report a selection rule. Is each row the final checkpoint, the best validation checkpoint, or the mean of runs chosen by a declared protocol? If one method receives a larger tuning budget, make that visible. Formatting cannot make unequal comparisons fair. A table that is pleasant to scan may still conceal the most consequential difference between its rows.

### Digits are claims about resolution

Keep raw precision in the machine-readable archive. Choose display precision that is useful for the comparison and consistent with uncertainty. Printing many digits can imply a level of stability the experiment does not possess. Printing too few can conceal a small but meaningful difference. The answer is not “always use the same number of decimals”; it is “use a declared, consistent rule appropriate to the metric.”

The constructed demo output can be displayed as follows. These values are computed from generated teaching observations, not model results. No statistical ranking is claimed.

| Constructed configuration | Mean loss (nats/token) | Sample SD across constructed seeds |
|---|---:|---:|
| A | 2.9150 | 0.0749 |
| B | 3.0004 | 0.0978 |

If you write `mean ± SD` instead of separate columns, define the symbol in the caption. The plus/minus sign does not specify an interval method by itself. For asymmetric intervals, show both endpoints rather than forcing them into symmetric notation. If different columns use different uncertainty definitions, label each one; otherwise the common symbol invites an incorrect common interpretation.

Rounding can create ties. Decide whether emphasis follows unrounded values or the displayed precision, and state the rule if the distinction matters. A tiny unrounded difference should not receive visually decisive treatment when the experiment cannot resolve it. Preserve the underlying numbers so a reader can recompute another display without guessing what was rounded away.

### Bold-best rules that do not oversell

Bold is a visual instruction: “look here.” It is not a statistical test. If you bold the lowest mean, say that bold indicates the lowest observed mean under the stated comparison. Do not let readers infer significance or robustness from typography. When multiple values are effectively tied under your declared criterion, either mark the tie consistently or avoid bolding altogether.

Keep comparisons within valid groups. A result trained with extra data should not silently compete for the same bold-best marker as a restricted-data result. Group rows or add an explicit condition column. Likewise, a published number measured with another evaluator is not automatically comparable to your rerun. Use a source/status column where necessary: reported, reproduced, or newly measured.

Avoid making your own method visually privileged before the results are read. An extra thick rule, a tinted background and bold in every row can turn a table into advertising. Ordinary grouping is enough to distinguish the proposed method from baselines. Let the caption explain the scientific distinction. If your method loses, preserve that row and explain what the loss teaches about scope.

### A booktabs table and a numeric column

**[from docs]** [`booktabs`](https://ctan.org/pkg/booktabs) provides table-rule commands and spacing intended for publication tables. [`siunitx`](https://ctan.org/pkg/siunitx) provides consistent quantity formatting and numeric alignment. In the following constructed LaTeX example, `S` columns align numerical entries, while braced headers are text. The numerical values come from the demo transcript above. A complete teaching document with this table, an algorithm and subfigures is included in the [caption template](../code/writing/templates/figure_caption.md#optional-latex-teaching-document). This is `[expected; compilation unverified]` here.

```latex
\begin{table}[t]
\centering
\caption{Constructed teaching observations. Values are mean and sample
standard deviation across the generated seeds; no significance claim is made.}
\label{tab:constructed}
\begin{tabular}{l S[table-format=1.4] S[table-format=1.4]}
\toprule
Configuration & {Mean loss} & {Sample SD} \\
\midrule
A & 2.9150 & 0.0749 \\
B & 3.0004 & 0.0978 \\
\bottomrule
\end{tabular}
\end{table}
```

The table has no vertical rules. Horizontal space groups the columns; the top, middle and bottom rules establish the structure. Do not add a rule after every row unless it encodes a meaningful grouping. The objective is that a reader can follow a row without a cage of lines competing with the values.

A table caption must state the comparison conditions and any aggregation rule. A table note can define exceptional cells, shared training settings or unavailable entries. If the note is doing all the scientific work, bring the most important condition into the header or row label. Readers often inspect a table before reading its surrounding paragraph.

### Table editing as a reasoning exercise

Take a draft table and hide the caption. Ask a colleague which values are comparable. Then reveal the caption and ask whether their answer changes. A change can expose a missing condition in the visible structure. Repair the table so its primary grouping agrees with the intended comparison, while keeping the caption for details.

Next hide the values and read only the labels. Can you identify the baseline, treatment, metric, budget and direction of preference? If not, the table is relying on knowledge that a new reader lacks. Finally, compare the table to the figure generated from the same records. A mismatch in row filtering, units or rounding should stop release until its cause is understood.

## W3.6 LaTeX: a build system for the manuscript

> **Mental model:** LaTeX source, assets and bibliography build one versioned PDF; this replaces treating the PDF as an isolated document; identify the source file and command that produced your current copy.

LaTeX is a text-based typesetting system. Commands describe structure, mathematical notation and layout. A **preamble** is the material before `\begin{document}`; it selects the document class, packages and settings. An **environment** begins and ends with named commands, such as `figure` or `table`. A **float** is an object whose placement the typesetter may move to fit the page. These definitions explain many beginner surprises: `[h]` is a placement request, not a guarantee that a figure will appear exactly where its source occurs.

Start with the actual venue/year template for a real submission. The repository's `main.tex` (not included in public edition) is a portable teaching scaffold, and its [README](../code/research/paper_skeleton/README.md) explicitly says that it is not submission-ready. It also says the Chapter 49 evidence has not been imported into the template. The existence of a results archive elsewhere does not update this manuscript automatically.

Keep the supplied skeleton unchanged. Copy it into your own writing directory before editing. The copying step establishes which version you are adapting and prevents an exercise from silently changing the teaching source for everyone else. Once you adopt a venue template, move the argument into that template instead of changing margins and headings until the generic article looks approximately correct.

### The existing skeleton, line by line

The table covers every line of the inspected source; ranges group consecutive prose lines that perform one operation. Line numbers refer to the version read for this chapter. Use the file contents, not a memorized line number, if the scaffold later changes.

| Line(s) | What the source does | What you must understand before reusing it |
|---|---|---|
| 1 | `\documentclass[11pt]{article}` selects a generic article and base font size | This is a teaching class, not a venue style or page-limit decision |
| 2 | `fontenc` selects T1 font encoding | Encoding affects text rendering; preserve the template's own font setup when migrating |
| 3 | `graphicx` enables image inclusion | An included path is resolved by the build environment, not by the file's location alone |
| 4 | `amsmath` provides mathematical structures | It does not verify equations or define their symbols |
| 5 | `hyperref` provides PDF links | Link appearance and metadata still require inspection |
| 6 | `\title` stores the title | It is printed later by `\maketitle` |
| 7 | `\author` stores an identity-pending author string | This is neither an actual public author list nor a proper anonymous venue author block |
| 8 | `\date` explicitly marks a draft protocol | Remove or replace it only when the manuscript's status changes truthfully |
| 9 | `\begin{document}` starts content | Preamble-only commands generally belong before this boundary |
| 10 | `\maketitle` typesets the stored front matter | A venue class may replace this mechanism |
| 11 | Opens the abstract environment | The abstract is content, not a comment or metadata field |
| 12–20 | States a planned bounded study and missing imported results | Preserve the distinction between planned comparison and executed evidence |
| 21 | Closes the abstract | Environment boundaries must match |
| 22 | Opens Question and scope | This heading is a scaffold choice; Writing 2 explains the paper argument |
| 23–26 | Distinguishes a local trend from a transferable exponent | Formatting cannot resolve that scientific distinction |
| 27 | Opens Related work | The citation commands that follow need corresponding bibliography keys |
| 28–34 | Describes related scaling work with `\cite{kaplan}` and `\cite{hoffmann}` | The tilde before a citation requests a nonbreaking space |
| 35 | Opens Methods and evidence contract | This section currently names work to recover, not completed imported methods |
| 36–43 | Names missing configuration details and the `6ND` proxy | Inline `$...$` enters math mode; the proxy is not elapsed time or energy |
| 44 | Opens Results: evidence pending | The heading is a status statement that must not be silently dropped |
| 45 | Opens a centered block | Centering changes presentation, not table semantics |
| 46 | Opens `tabular` with three left-aligned columns | `lll` specifies alignment for each column |
| 47 | Defines column headers, separated by `&`, ending with `\\` | Ampersands delimit cells; a literal ampersand requires escaping |
| 48–50 | Lists unimported evidence and forbidden inferences | These are status rows, not numerical results |
| 51 | Closes the tabular environment | The table here lacks a numbered `table` float and caption |
| 52 | Closes the centered block | This completes the unnumbered display |
| 53 | Opens a figure float with `[h]` | Placement is a request; inspect the output |
| 54 | Centers content inside the figure | It avoids an additional centered environment inside the float |
| 55 | Tests whether the expected figure file exists | Existence is a build convenience, not evidence validation |
| 56 | Includes the figure at a fraction of the current line width | The relative path assumes the original skeleton build directory |
| 57–59 | Provides a framed fallback paragraph if the file is absent | A successful compile can therefore contain a missing-evidence box |
| 60–61 | Supplies a caption warning about the publication gate | It does not claim that the depicted result has been verified |
| 62 | Closes the figure float | A `\label` would normally follow the caption if referenced |
| 63 | Opens Limitations and competing explanations | This is substantive argument, not boilerplate |
| 64–67 | Lists sparse-grid and variation limits | The prose must be revised against imported evidence before release |
| 68 | Opens Next discriminating experiment | A next step should address a specific unresolved interpretation |
| 69–71 | Proposes repeats near the frontier | It is a proposal, not a completed result |
| 72 | Opens Reproducibility and author contribution | Submission mode may require different placement or anonymization |
| 73–76 | States provenance and pending credit/venue checks | This does not replace actual author approval |
| 77 | Opens a manual bibliography | The argument supplies a label-width example, not the count of references |
| 78–79 | Defines the `kaplan` entry and URL | The key links `\cite` to the entry; metadata still needs verification |
| 80–81 | Defines the `hoffmann` entry and URL | A live URL is not a substitute for complete venue-required metadata |
| 82 | Closes the bibliography | Do not also print a second bibliography accidentally |
| 83 | Ends the document | Text after this command is not part of the manuscript |

This walkthrough reveals why “it compiles” is a weak readiness criterion. The skeleton is designed to compile a truthful warning when a figure is missing. It can also include an existing figure while its own prose still says the analysis has not been imported. Those are useful teaching states, but neither is a finished empirical paper.

### References inside the paper

Give each figure, table, equation and section a semantic label, such as `fig:lr-screen` rather than `fig:3`. The label should remain meaningful when numbering changes. Place a figure or table label after its caption so it captures the correct counter. Refer to the object by label instead of typing a number into prose.

**[from docs]** [`cleveref`](https://ctan.org/pkg/cleveref) formats references according to object type. With `\usepackage{cleveref}` loaded after `hyperref` (the load order comes from the package manual, which was not reopened for this check), `\cref{fig:lr-screen}` can supply the object name and number; `\Cref` provides a sentence-initial form. Check the venue template's compatibility instructions before adding packages. These examples are `[expected; compilation unverified]` in this environment.

```latex
\caption{Observed learning-rate screen; no across-seed interval is available.}
\label{fig:lr-screen}
% Elsewhere in the document:
\Cref{fig:lr-screen} shows the observed checkpoint ranking.
```

A reference should tell the reader why to look. “See Figure 2” is weaker than “The later checkpoints reverse the early ranking in Figure 2,” when that observation is true. Labels prevent numbering errors; they do not supply the interpretive sentence. Writing 2's results discussion remains the place to decide what the display supports.

### Packages have distinct jobs

**[from docs]** [`hyperref`](https://ctan.org/pkg/hyperref) supports hypertext links in output documents. Check PDF metadata and link destinations as well as visible text. An anonymous author block does not guarantee anonymous metadata. A public version should have accurate title and author metadata rather than an anonymous value inherited accidentally from submission mode.

**[from docs]** [`algorithm2e`](https://ctan.org/pkg/algorithm2e) provides an algorithm environment and configurable pseudocode constructs. Use an algorithm box when ordered steps and control flow clarify reimplementation. It is not a place to hide undefined operations behind impressive notation. The reader still needs to know inputs, outputs, stopping conditions and how ties or missing values are handled.

**[from docs]** [`subcaption`](https://ctan.org/pkg/subcaption) supports subcaptions. Use subfigures when panels form one comparison and share enough context to justify a common caption. Label each panel and explain its role. Do not add it blindly to a venue class that already imposes incompatible caption handling; inspect the template and compile a minimal example first.

Here is a constructed pseudocode sketch for a publication audit. It is presentation code, not the implementation of the Python checker. The distinction matters: a pseudocode box should explain a procedure, while the executable checker defines its actual behavior.

```latex
\begin{algorithm}[t]
\caption{Audit a manuscript package}
\KwIn{Draft, bibliography, referenced figures, optional PDF}
\KwOut{Issues and manual-review notes}
Read the draft and resolve referenced assets\;
Check bibliography fields and anonymity cues\;
Inspect available figure metadata\;
\If{a PDF is supplied}{Inspect total page count and metadata\;}
Return issues without certifying scientific validity\;
\end{algorithm}
```

For a two-panel layout, create two subfigure blocks inside one figure, include each image relative to the block's `\linewidth`, and place the overall caption afterward. Keep panel captions short enough that they do not compete with the shared caption. When panels have different units or scales, label them locally as well as explaining the difference in prose. A shared y-axis label is appropriate only if the quantities are truly shared.

### Bibliography: connect to the citation workflow

A `.bib` file is a structured bibliography database. A citation key identifies an entry; it is not the published citation itself. The bibliography processor and style determine the rendered form. The skeleton uses `thebibliography` manually, so moving to BibTeX requires replacing that block with the venue's supported bibliography commands rather than simply adding a `.bib` file beside it.

Use [PhD Part 5: Citations and sources](00_phd_research_5_citations_and_sources.md) for the full source-verification and BibTeX workflow, including `cite_tool.py` and direct source-metadata verification. This chapter's checker is deliberately narrower: it flags missing fields, malformed entries and duplicate keys; it does not establish that a source exists or supports a claim.

Nested braces in a BibTeX title protect capitalization. Author fields also have syntax that differs from ordinary prose. Do not “clean up” a bibliography with a global punctuation replacement. Keep the source identifier, title, author list, publication year and venue consistent with the actual work. If you cite a version-specific result, record the version you read in your evidence notes.

### Local build, online build, and honest verification

**[run here]** The environment check was:

```bash
command -v pdflatex
command -v latexmk
command -v pdfinfo
```

Only the following executable was found:

```text
/usr/bin/pdfinfo
```

No TeX packages were installed. Therefore local LaTeX compilation is **(unverified)**. The next commands are `[expected]`, for a reader whose existing environment includes the tools. Run from the skeleton directory so its relative image path has the intended meaning, and write output to reader work:

```bash
mkdir -p work/writing/latex-build
cd code/research/paper_skeleton
pdflatex -interaction=nonstopmode -halt-on-error \
  -output-directory=../../../work/writing/latex-build main.tex
pdflatex -interaction=nonstopmode -halt-on-error \
  -output-directory=../../../work/writing/latex-build main.tex
```

Repeated runs resolve cross-references in many simple documents. A bibliography workflow may require the bibliography processor between LaTeX passes. `latexmk`, when installed and configured for the project, can manage dependencies. Follow the venue template rather than assuming every project uses the same engine or bibliography backend.

Read build warnings. Undefined citations and references are visible defects even if a PDF was produced. Overfull boxes can indicate text escaping the margin. Font substitution may change symbols or layout. Inspect the final PDF itself; a clean log does not guarantee that a float appears where readers need it, or that the supplied figure is the current one.

An online editor such as Overleaf can make collaboration and compilation convenient. It does not remove the need to preserve source, assets, bibliography and the final PDF together. A successful online build is evidence about that online environment. Download the source archive at the submission freeze so that future changes in editor state do not erase the exact manuscript version you submitted.

## W3.7 Anonymization, page limits and the checklist

> **Mental model:** Submission compliance concerns the complete package a reviewer receives; this replaces checking only the title page; inspect a downloaded candidate as if you did not know its authors.

**Anonymization** removes or rewrites identifying information where the venue requires anonymous review. It does not mean concealing relevant prior work or falsely claiming no connection to earlier research. Cite your work as scholarship, using the venue's instructions for public and unpublished material. The goal is a fair technical comparison without unnecessary author identification.

A local preflight is useful because identity can leak through several layers. The manuscript may contain a name or affiliation. A figure may include a laboratory watermark. A hyperlink may reveal an account handle. A supplement may contain a notebook path or a repository history. The PDF may contain an author metadata field even though the visible author block is anonymous. These layers require different checks.

**[from docs]** For NeurIPS 2026 main track, the [handbook](https://neurips.cc/Conferences/2026/MainTrackHandbook) specifies nine content pages; references, appendices and checklist are outside that content limit. It requires the year's style, anonymous linked/supplementary material, and no submission acknowledgements. Its rebuttal limit is 10,000 characters per review; paper/supplement revisions and ordinary response links are disallowed. New results can be discussed, but the original submission remains the decision basis. These are dated track rules, not defaults for every venue.

Use that policy snapshot as an example of how specific a compliance record should be. Record the track, year, source URL, fetch date, applicable limit and the exact file or form it governs. Do not write only “NeurIPS rules.” A main-track paper, position paper and workshop submission may have different instructions. If instructions conflict, seek clarification from the official venue channel before the deadline rather than choosing the interpretation that makes the draft easiest to submit.

### Perform an identity pass with a finite search list

Create a private list of your author names, surnames where distinctive, affiliations, email addresses, laboratory names and account handles. Pass explicit terms to the checker with repeated `--identity` arguments. The script cannot infer every collaborator's identity from arbitrary prose. A detected surname in a bibliography may be a legitimate citation; a missing warning does not prove anonymity.

The default heuristics also flag email-like strings, common affiliation words, author fields, GitHub account URLs, and “our previous work.” These are prompts for review. A GitHub link to a baseline can be legitimate, while a link to your new repository may identify you. Inspect the function of the link. Do not remove attribution to third-party software simply to make a regular expression stop matching.

Constructed before: “In our previous work, we introduced the benchmark used here.” Constructed after: “The benchmark introduced by the cited study is used here under the same evaluation protocol.” The repair must still point to the correct source and describe any meaningful overlap. If the earlier study is anonymous and under submission, follow the venue's particular process. Anonymization is not permission to make related work uncheckable.

Inspect figures separately. A screenshot can contain a desktop username, an experiment-tracking account or a browser tab with a personal page. An SVG can contain metadata not visible in the rendered view. A PDF plot can retain creator fields. The checker has limited image-level knowledge and does not recursively inspect every embedded object. Make visual and metadata inspection an explicit task, not an assumed consequence of a passing manuscript scan.

For a supplementary archive, unpack a copy into a temporary directory and browse it as a reviewer would. Check filenames, README links, comments, configuration paths, notebooks and logs. Keep the material needed to reproduce the work. If removing identity would also remove a necessary scientific detail, follow the venue's instructions for that case instead of quietly weakening the evidence.

### Page limits require a content boundary

`pdfinfo` can tell you the total number of PDF pages. It cannot infer which pages a venue counts as main content. A manuscript may contain allowed appendices after the main text, and the first appendix page may share space with references depending on the style. You must inspect the boundary according to the actual rules.

The checker's `--max-pages` means a cap on total PDF pages, exactly as its help text says. Do not supply a venue's main-text limit when your PDF legitimately includes extra reference and appendix pages, then interpret the resulting failure as a venue verdict. Use the total count as a factual report and record your manual content-page audit separately.

When the main text is too long, first remove duplication and unnecessary background. Then ask whether a display contains more information than the central claim needs. Move secondary analyses to the permitted supplementary location while keeping essential evidence in the main argument. Do not solve length by making the scientific comparison impossible to judge without searching a large appendix.

Avoid margin, line-spacing and font-size tricks. They create compliance risk and usually reduce readability. A page budget is a forcing function for deciding which argument the paper actually makes. If every detail is indispensable, you may need a different format or a narrower claim. Compressing every label into illegibility does not create a shorter argument; it creates an inaccessible one.

Keep a page-budget note during drafting. Assign provisional space to the question, method, core evidence and limitations. Treat those allocations as planning choices, not fixed proportions. A theory paper and a systems measurement paper need different distributions. Reallocate space when feedback shows that readers cannot follow a crucial step, rather than preserving an arbitrary template at the expense of understanding.

### Use the NeurIPS checklist as an evidence map

**[from docs]** The fetched [NeurIPS paper checklist](https://nips.cc/public/guides/PaperChecklist) belongs in the submission and does not consume the content-page allowance. Answers may be yes, no or not applicable, with justified negative answers permitted. Its themes include claims and limitations; theory; reproducibility and code/data access; experimental settings, uncertainty and compute; ethics and impacts; safeguards, licences and new assets; human participants and approvals; and LLM usage. The official template provides the exact questions. Use it rather than reconstructing the form from this summary.

Answer each item by pointing to evidence. “Yes, reproducible” is not a useful working note. “The appendix gives the data split, resolved configuration and evaluator command; the archive contains the logs used for Figure A” is checkable. If the path or section is missing, that is a production task. If the requested evidence was never collected, that is an experimental limitation, not a typesetting task.

Keep the checklist consistent with the manuscript. If the caption says there are no repeated runs, a checklist claim that every main result has seed uncertainty deserves inspection. If the paper says code will be released later, do not answer a present-access question as if reviewers already have it. Future intent and current availability are different statements.

Use negative answers precisely. Explain what is unavailable, why, and how that limits interpretation or reproduction. A justification should help the reviewer evaluate the paper, not ask them to ignore the omission. For example, unavailable training data may require a narrower reproducibility claim and an alternative verification route. The correct response depends on the actual research, not on the desire to make every box look complete.

The local checker only recognizes a checklist section heading. That mechanical presence check is intentionally modest. It does not validate the official form, answers or evidence. A heading followed by empty promises can pass that one check while failing a scientific review. You remain responsible for completing the real template and verifying each answer.

### The final package read

Use a separate read for production defects after the science is settled. Open the candidate PDF from the upload destination, not from your editor's preview. Follow cross-references, inspect every figure, check that equations and special characters render, and read the first and last sentences around page breaks. Search for placeholders and comments that should not be public.

Then compare the abstract, title, keywords and author list in the submission form with the manuscript. Differences are easy to introduce when a collaborator updates the PDF after another person completed the portal. Designate one version as final, and keep the receipt with that version. A paper can be scientifically ready and still be submitted incorrectly.

## W3.8 Submission mechanics and the public preprint

> **Mental model:** Submission is a recorded transfer of a specific version under specific rules; this replaces assuming that uploading a PDF finishes the job; save the receipt and download the submitted file.

The submission system implements a venue's process. It does not define one universal process of its own. OpenReview and Microsoft CMT can host different forms, deadlines and visibility settings for different events. The same button name can appear in workflows with different consequences. Read the current venue instructions before acting, and verify the final state afterward.

**[from docs]** [OpenReview's FAQ](https://docs.openreview.net/getting-started/frequently-asked-questions) covers profiles and author questions such as changing the author list, linking a profile to a submission, and withdrawing a submission. It has no step-by-step submission guide; the venue's own instructions supply that. The NeurIPS handbook linked above points authors to profile setup and conflict information. Do that work early. An account used only for reading public reviews may not yet contain the information required for submission or reviewer matching.

**[from docs]** [CMT's author-submission guide](https://cmt3.research.microsoft.com/docs/help/author/author-submission-form.html) walks through creating a submission and completing configured fields. The form can include title, abstract, authors, subject areas, files and additional questions. Follow the venue's actual form rather than expecting it to match a screenshot from another conference.

Prepare metadata in a plain-text working file. It should contain the current title and abstract, author order, contacts, subject choices and answers that require coordination. This prevents last-minute retyping and makes author review possible before the portal opens. Do not put private conflict information into a public repository merely because it is part of submission preparation.

Check author identities individually. Ask collaborators to verify names, affiliations and account identifiers rather than guessing their preferred spelling. A correct identity record matters for credit and conflicts. Do not create someone else's profile or claim their agreement. Within a team, make one person responsible for collecting these confirmations and recording that they were received.

### A rehearsal that catches actual mistakes

First, assemble the exact files to upload in one directory. Include only intended submission material. Keep drafts and debug exports elsewhere so that a filename chooser cannot easily select them by mistake. Prefer descriptive, stable filenames to a sequence of files named “final,” “final2,” and “really-final.” Version history belongs in the archive and log.

Second, upload a candidate while time remains. Use the system preview or downloaded copy to inspect the actual PDF. A local file can be correct while the wrong version is attached. A successful upload can still leave a required questionnaire unanswered. Read the submission status and validation messages instead of equating a completed file transfer with a completed submission.

Third, have another author inspect the portal state when practical. They should confirm that the title, abstract, author order, files and required declarations match the approved package. This is a focused review, not another round of unrestricted writing edits. If they discover a substantive error, reopen the relevant checks and record the change.

Finally, save the confirmation, identifier and exact files. Record the submission time and time zone as shown by the service. Keep a copy of the rules you followed or a dated source note. These records help resolve later questions about which version was reviewed and what changes occurred during revision.

No real OpenReview, CMT or arXiv submission is performed by this chapter. The commands below audit local reader work. That boundary keeps the exercise repeatable and prevents a teaching fixture from becoming a public research claim.

### Supplementary material should answer a named question

A supplement is supporting material outside the main narrative: additional methods, proofs, robustness analyses, examples, code or data as allowed by the venue. Its value depends on navigation. Give each part a descriptive heading and refer to it from the main text where it matters. A large unindexed archive shifts reconstruction work onto the reviewer.

Decide which details are essential to evaluating the main claim. Those belong in the main paper or in a clearly signposted, permitted location that the main argument can summarize. Do not hide an unfavorable result in the supplement while presenting a universal claim in the abstract. Supplement placement changes reading priority, not evidential relevance.

For code release and executable evidence, follow [Chapter 50 §50.2](50_producing_public_work.md#502-the-repository-standard-make-the-evidence-executable) and [§50.6b](50_producing_public_work.md#506b-engineering-practice-for-research-code). For reviewable maintenance and contributions, follow [Chapter 51 §51.4](51_contributing_to_open_source.md#514-the-mechanics-make-the-work-reproducible-and-reviewable). Those chapters already cover the repository contract; here your job is to ensure the submitted manuscript points to the correct version and accurately describes what can be reproduced.

Give the reviewer a short entry point: what the supplement contains, which claim each part supports, what command checks it, and what resources it needs. Separate a quick verification command from a full retraining command. A reviewer should not discover an expensive or unavailable dependency only after following a generic “run everything” instruction.

### arXiv category, timing and endorsement

Use [PhD Part 4 §P4.6](00_phd_research_4_a_self_directed_phd.md#p46-public-outputs) for the current endorsement discussion and its policy sources. Endorsement and moderation are not peer review. A preprint can make a result available without certifying it as accepted research. State the status explicitly in the paper's public description.

**[from docs]** The [arXiv classification guide](https://blog.arxiv.org/2019/12/05/arxiv-machine-learning-classification-guide/) distinguishes statistical machine-learning work from other computer-science and application-focused work. Choose the category from the paper's contribution and audience, not from which label seems most prestigious. A language application may belong with its application community even when it uses a general learning method. Cross-listing is not a substitute for an appropriate primary category.

**[from docs]** The [endorsement help page](https://info.arxiv.org/help/endorsement.html), also cited in PhD Part 4, explains endorsement for a first submission or a new category and explicitly distinguishes it from peer review. Begin this dependency before your desired posting date. Follow the current process and ask an appropriate scholar to assess the completed manuscript; do not treat endorsement as a purchased stamp or a favor owed by a stranger.

**[from docs]** The [availability schedule](https://info.arxiv.org/help/availability.html) distinguishes submission processing from public announcement. A desired announcement date is not guaranteed merely because you started an upload. Allow for moderation, source-processing problems and missing prerequisites. Check the current schedule and the venue's preprint policy rather than assuming immediate publication or a universal anonymity rule.

For timing, separate scientific readiness, venue compatibility and announcement preference. Scientific readiness comes first: do the files and claims pass your evidence review? Venue compatibility asks whether and how public posting interacts with the current submission. Announcement preference concerns when collaborators want the public object available. A convenient announcement time cannot repair an unresolved result.

### Versions should make correction visible

**[from docs]** arXiv's [replacement guidance](https://info.arxiv.org/help/replace.html) explains how a new version relates to earlier versions: earlier versions stay public, and the reason for a replacement belongs in the Comments field. Keep a clear change note and update bibliographic information when appropriate. The public record should let a reader understand which version contains a correction or accepted revision, rather than forcing them to infer it from file dates.

Maintain a small version ledger with columns for public identifier, date, manuscript status, source archive and consequential changes. Distinguish a typo correction from a changed result or narrowed claim. If a correction affects the conclusion, update the abstract, figures, blog and other public summaries that repeat it. Do not leave the strongest obsolete version as the easiest one to find.

Source packaging is another reproducibility task. Include the files the build actually uses and exclude unrelated drafts, private notes and redundant assets. Test the archive in the target build environment where possible. A local build may rely on an installed font, external bibliography path or generated figure that was not included. Inspect the processed PDF rather than assuming that successful source upload implies identical rendering.

## W3.9 Read reviews as a set of testable concerns

> **Mental model:** A rebuttal reduces uncertainty for the decision maker; this replaces treating it as a contest of confidence; restate the strongest technical objection before writing a defense.

A review is a reader's account of what they understood, what they found convincing, and what they believe is missing or wrong. Some concerns will be correct. Some will arise from unclear writing. Some may ask for evidence outside the paper's scope. Some may be mistaken. Your first job is to distinguish those cases without turning the reviewer's tone into the subject of the response.

Read the reviews once for the overall decision risks, then build a concern ledger. Give each substantive concern an identifier. Record the claim being challenged, the evidence already in the submission, the proposed response type and the change needed. Group shared concerns, but preserve each reviewer's specific question. A shared theme does not justify answering only the easiest version of an objection.

Separate **correctness**, **scope**, **clarity** and **significance**. A correctness concern says the result or method is wrong. A scope concern says the conclusion extends beyond the evidence. A clarity concern says the paper does not make the necessary information recoverable. A significance concern asks why the supported result matters. These concerns can overlap, but they require different responses. More enthusiastic prose does not answer a correctness objection.

Before writing, decide what the original paper actually claims. Use the submitted version, not the version you wish you had submitted. A response that quotes a newly narrowed claim as if it had always been there can appear evasive. State the correction openly: the original wording was too broad, the supported claim is narrower, and the revision will make that boundary explicit if changes are allowed later.

### Agree, clarify, defend or narrow

**Agree and change** when the reviewer identifies an error or an omission you can repair. Answer directly before discussing context. State the corrected fact and its consequences for the paper. If the correction changes a conclusion, say so. An honest correction gives the decision maker information they need; minimizing it can make the whole response less trustworthy.

**Clarify with a locator** when the necessary evidence is already present but difficult to find. Cite the section, equation, table or appendix. Explain the implication in the response itself. “It is in the paper” makes the reviewer repeat the search that already failed. Treat repeated confusion as evidence that the presentation needs improvement even if the underlying experiment is sound.

**Defend with evidence** when the objection rests on a false premise or asks the paper to prove a different claim. State the point of disagreement precisely, then show the evidence or logical distinction. Avoid arguing from your experience, reputation or effort. The reviewer cannot inspect how hard the work felt; they can inspect a comparison or a definition.

**Narrow the claim** when a fair request cannot be met within the evidence or response rules. Explain what the current result supports and what remains untested. Do not promise a major experiment casually to make the concern disappear. A promise is not evidence. If the missing experiment is essential to the main contribution, acknowledge that limitation rather than presenting a narrower claim that no longer has any meaningful contribution.

Use [`rebuttal_response.md`](../code/writing/templates/rebuttal_response.md) to keep the private ledger separate from the submitted response. The submitted response should be readable without your planning notes. It should not contain placeholders, assigned owners or unresolved disagreements between coauthors.

### Structure a response for a busy reader

Open with the main clarification only if it helps all reviewers. Then use short headings tied to concerns. Each answer should contain a direct response, evidence, action and remaining boundary. The order matters: a reviewer should not have to read a long defense before learning whether you agree with the premise.

Distinguish changes already made from changes proposed for a future allowed revision. If the venue forbids manuscript replacement during rebuttal, write “we will clarify” rather than “we have revised the submitted paper.” Keep any private revised draft clearly separate from the official record. If new results are permitted, identify them as new and provide enough setup to interpret them.

Count the actual response unit. Some venues count characters per review; others limit combined text or a PDF. Markdown syntax, spaces and line breaks may count. Leave room for a final clarification instead of filling the limit with background. The exact field preview is more authoritative than an informal word count in an editor. Consult [PhD Part 3 §P3.3](00_phd_research_3_phd_research_in_ai.md#p33-openreview-rebuttals-and-the-decision) for differences between venues, and re-fetch any rule you quote.

Never speculate about reviewer identity or motives in the response. If a review appears procedurally improper, use the venue's appropriate confidential channel and describe the observable issue. Keep the technical rebuttal focused on the paper. The aim is to make the decision more accurate, not to produce the most satisfying reply to an upsetting sentence.

### Complete worked example: a constructed review set

This worked response was drafted before Part 2's `worked_capstone_paper.md` existed, so the example uses *Attention Is All You Need*. The reviews and author responses below are **constructed teaching text**, not the historical reviews or the authors' actual replies. Facts and numbers are checked against [`paper/attention_is_all_you_need.txt`](../paper/README.md), especially §6.1 and Tables 2–3. No new training or translation evaluation was performed.

The exercise is intentionally difficult in one respect: the stored paper text contains a discrepancy in the English-to-French score. Table 2 reports one value while §6.1 gives another. A useful rebuttal must disclose that unresolved conflict instead of inventing an explanation. This tests whether the response writer can preserve uncertainty under pressure to sound definitive.

**Constructed Reviewer 1 — scope and robustness.** “The reported translation results are promising, but the paper appears to claim that attention-only models are generally superior to recurrent alternatives. The table does not establish that claim outside the tested translation tasks. I also cannot find variation across independent training seeds. Please show that the reported ranking is stable, or explain why the comparison should be trusted without that evidence.”

**Constructed Reviewer 2 — measurement and consistency.** “The English-to-French result in the prose does not match the table. This makes the headline result difficult to verify. The training-cost comparison also seems to use estimated FLOPs rather than a directly measured common workload. Please identify the authoritative score and explain exactly what the cost column measures. I would not accept a general efficiency claim based on mixed hardware measurements without a clearer accounting.”

**Constructed Reviewer 3 — ablations and reproducibility.** “The attention-head ablation changes several dimensions at once. It is unclear whether the result isolates the effect of head count. The development perplexities are not directly comparable to word-level perplexities from other papers. Please clarify what is held fixed, define the metric denominator, and state the decoding/checkpoint selection details needed to interpret the final translation scores.”

Before reading the answer, classify the concerns. Reviewer 1 combines scope with missing uncertainty. Reviewer 2 identifies an actual source inconsistency and a limitation in a resource proxy. Reviewer 3 asks for controlled interpretation and missing decoding context. None can be answered responsibly by repeating “our method outperforms prior work.”

| Concern | Response decision | Evidence available | What cannot be claimed |
|---|---|---|---|
| R1.a general superiority | Narrow scope | Evaluated tasks in §6.1 | Universal superiority across tasks and budgets |
| R1.b stable ranking | Acknowledge missing evidence | No across-seed interval supplied in the cited table | A seed-stable ranking or significance claim |
| R2.a score mismatch | Acknowledge unresolved discrepancy | Table 2 and §6.1 disagree | An invented authoritative correction |
| R2.b cost meaning | Clarify and narrow | §6.1 explains the estimation procedure | Direct matched-hardware timing or energy superiority |
| R3.a heads | Clarify controlled dimensions | Table 3 group A | An effect of head count independent of per-head dimension |
| R3.b perplexity | Clarify denominator | Table 3 caption | Comparability with per-word perplexity |
| R3.c decoding | Supply locator and details | §6.1 | A new decoding experiment or unreported variance |

### Constructed response to Reviewer 1

Thank you for distinguishing the translation evidence from the broader architectural claim. We agree that the reported experiments do not establish general superiority of attention-only models across tasks, data regimes or training budgets. Our supported empirical claim is that the tested Transformer configurations achieved the reported translation results under the settings described in the paper. We would revise broad comparative wording to retain that task and configuration scope.

**R1.a — Generality.** Section 6.1 and Table 2 concern the evaluated machine-translation settings. They support a comparison within those reported settings, not a universal statement about recurrent models. The architectural design motivates further testing beyond translation, but motivation is not evidence of successful generalization. We would make that distinction explicit in the introduction and conclusion rather than presenting untested applications as established results.

**R1.b — Training-seed variation.** The cited result table does not provide a distribution over independently trained seeds or a confidence interval for the ranking. We therefore cannot substantiate the requested stability claim from the submitted evidence. Checkpoint averaging, described in §6.1, is part of the reported evaluation procedure; it is not a substitute for independent training repeats. We would state this limitation directly and avoid language suggesting statistical significance or seed robustness.

A discriminating follow-up would repeat the compared configurations under a fixed evaluation pipeline and declared budget, then analyze the variability of their differences. We have not performed that experiment for this response and do not present it as evidence. The current contribution should be judged on the reported translation comparisons and the specified architecture, with the missing robustness evidence kept visible.

### Constructed response to Reviewer 2

You are right that the stored manuscript is internally inconsistent about the English-to-French score. Table 2 lists 41.8 for Transformer (big), while §6.1 states 41.0. We cannot identify the authoritative value from these passages alone. We would reconcile the discrepancy against the original evaluation records before publishing a corrected numerical claim. This response does not invent a new score or a reason for the discrepancy.

**R2.a — Consequence for the claim.** Until that reconciliation is complete, we would not repeat an exact English-to-French headline value as settled. The inconsistency should be identified explicitly in the revision record, and every affected location—abstract, results prose, table and public summary—should be checked together. Correcting only the most visible occurrence would leave readers with contradictory evidence.

**R2.b — Training-cost column.** Section 6.1 describes an estimate obtained from training time, number of GPUs and an estimate of sustained single-precision capacity for the device. It is not a directly measured, matched-hardware timing comparison, nor is it an energy measurement. We would label the column and accompanying prose as estimated training FLOPs and make that construction visible near the comparison.

We agree that this accounting does not establish a general hardware-independent efficiency advantage under every implementation or workload. It provides the paper's stated resource estimate for the reported systems. A stronger claim would require a separately controlled comparison with consistent counting and execution conditions. We have not run such a comparison for this response. The proposed revision narrows the inference while preserving the reported resource-accounting method for inspection.

### Constructed response to Reviewer 3

Thank you for asking which dimensions the ablation changes. Table 3 group A varies attention-head count while adjusting the per-head key and value dimensions. The comparison therefore concerns that configuration family, not an isolated head-count intervention with every per-head dimension fixed. We would clarify this immediately beside the ablation discussion so that readers do not attribute the entire change to head count alone.

**R3.a — Interpreting the ablation.** The table exposes the relevant dimensions, but the prose should make their dependence explicit. Holding total representation capacity approximately structured in this way answers a different question from holding each head's dimensions fixed while increasing the number of heads. The latter would also alter other resource quantities. We do not claim that the submitted ablation identifies a head-count effect independent of those choices.

**R3.b — Perplexity denominator.** The Table 3 caption specifies per-wordpiece perplexity under the paper's byte-pair encoding and warns against comparison with per-word perplexities. We would retain that warning in any extracted table and state the denominator in the corresponding header. A numerically lower value under another tokenization is not, by itself, evidence of a better language model.

**R3.c — Evaluation procedure.** Section 6.1 describes averaging the last five checkpoints for the base models and the last twenty for the big models. It also reports beam size four and length penalty 0.6, selected using the development set, with the stated output-length rule. These are features of the published evaluation procedure, not new experiments. We would place a compact reference to those details beside the result table and distinguish checkpoint averaging from independent-run uncertainty.

The requested clarifications improve interpretability, but they do not resolve the missing seed analysis or the score discrepancy identified in the other concerns. Those limitations remain part of the evidence assessment. We would not use a more complete methods description to imply that the unresolved numerical conflict has been settled.

### Why this response is complete but not triumphant

Every substantive concern receives an answer. Some answers are corrections or limitations, not victories. The response does not claim that the paper must be accepted. It gives the decision maker a clearer account of what the evidence supports and what remains unresolved. That is the appropriate objective even when the honest response weakens the case for acceptance.

The worked answer is preserved separately in the author rebuttal reference (local/historical artifact omitted), including its constructed status. The submitted-text blocks contain section/table locators rather than external links, which also makes them useful for practicing a venue that restricts rebuttal links. A private analysis note can contain URLs; the actual response must follow the response field's rules.

To adapt this exercise to your own paper, replace each concern with a faithful restatement from the real review and trace each answer to your submitted version. Do not copy the Transformer facts or its limitations into an unrelated project. If Part 2's capstone example is available in your checkout, it is a useful second practice target: write a new review set about its learning-rate screen and answer using only its preserved evidence.

## W3.10 Camera-ready, copyright, arXiv and the blog

> **Mental model:** Acceptance starts a controlled release; this replaces treating camera-ready as a quick author-name edit; map every required revision to a location in the final PDF.

**Camera-ready** means the final version prepared for publication under the venue's instructions. It should incorporate required corrections, restore the appropriate author information, and match the version approved by all authors. Acceptance does not verify every number or guarantee that your last-minute edits are harmless. Run the claim and package checks again on the final candidate.

Start from the exact accepted submission and the decision letter. Make a revision ledger: requested change, response, final location, and person who verified it. Separate mandatory corrections from optional improvements. A seemingly small optional addition can introduce a new claim requiring experiments, references and page space. Keep the camera-ready focused on the accepted argument unless the venue explicitly permits a broader change.

Restore names, affiliations, acknowledgements and contribution information using the authors' verified details. Remove anonymous placeholders from visible text and PDF metadata. Update links to the intended public code or supplement version. Check that de-anonymization does not accidentally point readers to a moving development branch whose results differ from those in the paper.

Use [`camera_ready_checklist.md`](../code/writing/templates/camera_ready_checklist.md). It is a release worksheet, not a universal publisher policy. Copy it to `work/writing/` and replace each unchecked item with a completed check or an explicit action and owner. The final author should inspect the downloaded publication candidate, not merely approve a chat message saying that everything was fixed.

### Read the publication agreement as part of the release

A copyright transfer, publication licence and open-access licence are different arrangements. Do not assume what a form does from its title or from a prior conference. Read the actual agreement for this venue and version, confirm who can sign for the authors, and record the permitted reuse and required notices relevant to your planned release. The precise current form for a future submission is **(unverified)** here; this chapter does not claim to supply its legal terms.

For third-party material, separate citation from permission. A citation identifies a source; it does not automatically grant permission to reproduce a figure. Keep a rights note for each reused figure, substantial quotation or externally supplied asset. If the right to reuse is unclear, resolve it through the responsible author or rights holder before publication rather than hoping that the bibliography is sufficient.

Keep publication records with the manuscript archive: the approved final PDF, source, bibliography, figures, supplement, author approvals and applicable agreement receipt. Do not expose private signatures or personal administrative details in the public research repository. Public reproducibility and private publication administration belong to the same project but need not have identical access settings.

### One result, different public reading paths

The arXiv version should make the full research record easy to inspect. Update its version and bibliographic status accurately, using the arXiv guidance in W3.8. If the accepted version changes the conclusion, describe the substantive change. Do not label an unreviewed expansion as though every added result had been accepted by the venue.

The blog version should help a broader reader understand the same bounded result. Follow [Chapter 50 §50.3](50_producing_public_work.md#503-writing-a-technical-post-that-people-can-check) rather than reproducing the entire paper in a different font. Choose one main figure, explain its setup and implication, and link the paper and executable evidence. Preserve the caveat that makes the headline true. Public accessibility is not a reason to turn a conditional observation into a universal recommendation.

For presentation, use [Chapter 54 §54.7](54_communicating_like_a_researcher.md#547-talks). A talk requires a timed explanation and rehearsal, which that section teaches directly. Bring the same claim–evidence discipline to slides: enlarging a plot does not fix a misleading caption, and omitting a limitation from speech does not make it less relevant. Prepare backup details for questions without forcing all of them into the main narrative.

After release, keep a correction path. If a reader identifies an error, recover the technical issue, verify it against the archive and update affected artifacts consistently. Record what changed and why. A public paper is durable, but its surrounding evidence and explanations can still be maintained responsibly.

## W3.11 Turn papers into a thesis argument

> **Mental model:** A thesis is one sustained claim supported by connected chapters; this replaces concatenating accepted PDFs; write what each chapter contributes to the same thesis statement.

A thesis chapter has a different reader contract from a conference paper. A conference paper assumes a specialized audience and a strict space budget. A thesis must show the candidate's contribution, explain the connections among projects and sustain the argument across a longer document. A paper can become part of a thesis, but its original introduction and conclusion rarely provide all the framing that the thesis needs.

For institutional rules about monographs and theses by papers, use [PhD Part 1 §P1.4](00_phd_research_1_what_a_phd_is.md#p14-what-a-dissertation-is). That section links actual regulations and explains why a familiar phrase such as “three papers” is not a universal degree requirement. For the broader dissertation workflow and committee management, use [PhD Part 2 §P2.10](00_phd_research_2_the_craft_of_doctoral_research.md#p210-the-dissertation-as-an-artefact). Here we focus on producing the manuscript.

### Build a chapter map before moving text

Write the thesis statement in one sentence: the proposition the whole document supports. Then make a map with columns for chapter question, contribution, evidence, dependence on earlier chapters and unresolved question passed forward. If the chapters share only a tool or dataset, ask whether their conclusions actually add up to a thesis. A common implementation library is not automatically a common intellectual argument.

A workable structure often contains an introduction, shared background and definitions, research chapters, and a synthesis or conclusion. The exact chapter count and required front matter depend on the institution. Choose structure by logical dependency. Put a definition before the chapters that need it; put the synthesis after the evidence it synthesizes. Do not preserve paper order simply because that was the order of acceptance.

Each research chapter needs a local opening that explains why it appears at this point in the thesis. It also needs a local ending that states what was established and what remains unresolved. These bridges are new writing. They make the reader's progress cumulative instead of forcing them to start over with each imported paper's broad motivation.

### Adapt a paper rather than pasting it

Begin with a relationship-to-publication note. Identify the source paper, publication status, coauthors and candidate's contribution. Describe substantive additions or corrections. This helps examiners distinguish the thesis author's work from collaborative work and understand which material has already undergone external review. Agree the contribution description with collaborators rather than writing it from memory at the end.

Unify notation. If one paper uses the same symbol for a different quantity, revise it or clearly scope the notation. Unify terminology and bibliography keys as well. Repeated background can move into a shared chapter, but retain enough local context that a research chapter remains readable. Removing duplication should improve the argument rather than create a maze of cross-references.

Expand details that a paper omitted for space when they help the thesis claim. These may include failed approaches, derivations, measurement validation, additional limitations or the rationale for a design choice. Do not add every experiment merely because the thesis has more pages. Select material that explains the contribution or tests an alternative interpretation.

Use [`thesis_chapter.md`](../code/writing/templates/thesis_chapter.md). Its central sequence is relationship to thesis, relationship to published work, question, necessary background, method, results, competing explanations, limitations and synthesis. The final bridge should make the next chapter necessary. If it only says “the next chapter presents another project,” the connection may still be weak.

### Write the introduction early as a hypothesis, last as a conclusion

“The introduction last” does not mean leaving the thesis direction unspecified until the final week. Write a provisional framing early so you can test whether the projects belong together. Revisit it as the evidence changes. Write the final introduction after the research chapters and synthesis are stable enough that you know what the thesis actually establishes.

A common failure is keeping the original proposal's broad promise after the completed work supports a narrower or different claim. The final introduction must introduce the thesis you have, including surprises and boundaries. It should prepare the reader for the actual chapter sequence, not advertise an agenda that was abandoned.

The thesis abstract is likewise a summary of the completed argument. It needs the problem, approach, central contributions and their significance within scope. It is not a compressed table of contents or a list of paper titles. Avoid packing it with unrelated headline scores. Choose evidence that represents what the chapters jointly establish and define any specialized quantity a broader examiner needs to understand.

### A committee read is a planned test

A committee reader brings expertise, obligations and limited time. Send a complete, stable version with a clear request and an agreed return date. Ask different readers questions suited to their roles: whether the central thesis follows, whether the technical argument is sound, whether the candidate's contribution is clear, or whether the chapter transitions make sense. Do not assume that silence means approval.

Track comments in a response ledger with the location, issue, action and resolution. Resolve contradictory advice by identifying the underlying reader need. One reader asking for more background and another asking for less may be reacting to different sections. A shared background chapter or a short local reminder can sometimes satisfy both without simply averaging their preferred length.

Keep formatting review separate from intellectual review. The thesis office may specify margins, front matter, pagination, heading hierarchy, signature pages or deposit formats. Verify the current institutional instructions. Passing a university template check does not establish originality, and a technically excellent thesis can still require administrative formatting corrections before deposit.

Before the final read, inspect cross-chapter references, figure numbering, bibliography duplication and reused permissions. Check that the abstract, introduction and conclusion state compatible versions of the thesis. Then prepare to defend the argument orally using Chapter 54's communication practice. The document should make your reasoning inspectable before the defense begins.

## W3.12 Co-writing and accountable use of LLMs

> **Mental model:** Co-writing assigns responsibility for claims as well as text; this replaces assuming that a shared editor creates shared understanding; name the person who verifies each consequential change.

Agree on working conventions before the deadline becomes urgent. Decide where the authoritative draft lives, how comments are assigned, who may change the main claim, and when edits freeze for a review pass. If you use Overleaf, avoid simultaneous restructuring of the same section. Give one person temporary ownership of a major revision and ask others to comment until the structure stabilizes.

Use comments that identify a problem and an action. Constructed weak comment: “Unclear.” Better: “I cannot tell whether this value is final-checkpoint or best-validation loss; please state the selection rule here.” The second comment can be resolved by a concrete change. Do not resolve comments merely because they are inconvenient to see. Reply with the action or the evidence for disagreement, then close them when the issue is settled.

Distinguish suggestions from decisions. A collaborator's alternative sentence may be a proposal, not approval to change the scientific scope. For major edits, explain what the claim now says and why. Keep a brief decision note when a choice affects multiple sections. That note is especially useful when an old passage is later restored and reintroduces a resolved ambiguity.

For contribution statements, use [PhD Part 2 §P2.8](00_phd_research_2_the_craft_of_doctoral_research.md#p28-collaboration-and-authorship), including its CRediT discussion and [NISO taxonomy source](https://credit.niso.org/). CRediT describes roles; it does not by itself decide author eligibility or order. Maintain the contribution record while work occurs, then review it with the team before publication. Do not infer contributions solely from who wrote the most visible paragraphs.

### Separate author assistance from confidential reviewing

**[from docs]** NeurIPS 2026's [main-track author-use policy](https://neurips.cc/Conferences/2026/MainTrackHandbook) permits writing tools but keeps authors responsible for correctness and originality; important methodological LLM use must be described, while ordinary editing/basic code assistance need not be declared under that policy. LLMs cannot be authors, and review-manipulation prompts are prohibited. The separately fetched [NeurIPS 2025 LLM policy](https://neurips.cc/Conferences/2025/LLM) is historical context, not authority for a later track.

**[from docs]** The [ICML 2026 call](https://icml.cc/Conferences/2026/CallForPapers) permits generative assistance with human responsibility and encourages explanation of notable research use. Its [LLM reviewing policy](https://icml.cc/Conferences/2026/LLM-Policy) is a different document: Policy A prohibits LLM reviewing; Policy B allows limited assistance with privacy conditions but forbids delegating evaluative judgment. Read the policy assigned to the actual review. Permission to edit your own paper is not permission to upload someone else's confidential submission.

These dated rules do not establish a universal permission for every conference track. The [NeurIPS 2026 position-track explanation](https://blog.neurips.cc/2026/06/02/ai-generated-papers-in-the-neurips-2026-position-paper-track/) describes a more restrictive writing policy than the main track. That is a concrete reason to record venue, year, track and role before using a tool.

### Use assistance where you can verify the result

Useful tasks include identifying an ambiguous referent, proposing a clearer caption structure, listing missing definitions, or critiquing a public practice draft against a supplied rubric. Keep the source text and inspect the changes. A rewrite can silently strengthen a claim, change the comparator, remove a limitation or introduce a citation that does not exist.

Use a verification checklist after any substantial assisted edit: Are all numbers traceable to raw evidence? Do units and denominators match? Are all cited sources real and relevant? Did the scope or causal language change? Does the caption describe the actual plotted data? Are method details faithful to the implementation? Are contributions and acknowledgements accurate? Does the applicable policy require a disclosure? The questions concern the final content, not the tool's confidence.

A disclosure should state the actual role and the verification performed, without claiming that a tool deserves authorship or that human responsibility disappeared. Constructed example: “We used a language model to suggest wording changes to captions. The authors checked each caption against the plotted data and retained responsibility for the final text.” Use this only if it describes what happened and complies with the venue's placement rules.

If an LLM is part of the research method, a generic editing disclosure is insufficient. The method may need model identification, version, prompts, selection rules, input handling and evaluation details so another researcher can understand the experiment. Return to Writing 2's methods and experimental-setup sections for that scientific reporting job. Here the production task is to ensure the disclosure and manuscript accurately reflect the workflow.

The critique loop in [`MENTOR.md`](../MENTOR.md) uses your own practice work. Apply it to public or authorized material, and check policy before including confidential reviews. Record the critique and your response. The model's suggestion is a hypothesis about how to improve the draft; verify it against the evidence instead of accepting it as an authority.

## W3.13 The reader's submission gate and figure-reading experiment

> **Mental model:** A useful gate rejects missing work before it accepts a completed package; this replaces passing on the author's archived examples; run the gate before creating your submission directory.

The local done-when checks a modest, explicit contract: your submission directory contains a substantive `.md` or `.tex` draft, a parseable bibliography and at least two distinct referenced figure files without detected file/metadata defects. It also checks the checklist heading, obvious placeholders and selected anonymity cues. It does not certify scientific quality, actual venue compliance or completion of human review.

Run this from the repository root before doing the exercise:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/writing/submission_check.py --check
```

A fresh reader directory should fail because the draft does not yet exist. Put your work in `work/writing/submission/`. Keep the gate report outside that directory so it is not mistaken for another draft. Place your bibliography beside the draft and reference the figures using relative paths. If your real LaTeX project uses several `\input` files, audit the assembled source manually too: this small checker does not expand arbitrary TeX macros or recursively interpret the full project.

Then run the same command with identity terms relevant to you. When a compiled paper PDF is available, supply it explicitly:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/writing/submission_check.py --check \
  --identity 'Your Full Name' --identity 'your-github-handle'
# With your actual compiled PDF:
OMP_NUM_THREADS=4 .venv/bin/python code/writing/submission_check.py --check \
  --pdf work/writing/submission/paper.pdf
```

Replace the example identity strings. They are not automatic account detection. Use `--non-anonymous` for a public version where acknowledgements and author information are appropriate. Acknowledgements are permitted in that mode, not required for every paper. Inspect the report's notes even on success: unavailable PDF checks or unknown saved-image semantics remain manual tasks.

### Verification of the fresh-reader behavior

**[run here]** A fresh local Git clone with a sparse checkout, only these new checker
files overlaid, and no reader/reference artifacts, produced the following. The
second run adds a constructed fixture from `test_writing_3.write_fixture`; it
verifies packaging behavior, not a research contribution. The exact transcript
is archived here (local/historical artifact omitted).

```text
fresh: exit=1
FAIL: 1 issue(s); report work/writing/submission_check.md
- done-when needs exactly one .md or .tex draft in work/writing/submission

after fixture: exit=0
PASS: 0 issue(s); report work/writing/submission_check.md

protected output: exit=2
ERROR: refusing to write under runs
```

The automated version of that demonstration is `test_cli_fresh_copy` in the
Part 3 test file. The whole writing folder was also tested with:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/writing -q -p no:cacheprovider
```

The final saved run reported `82 passed in 2.07s`. Other course parts may add tests
later; the archived output (local/historical artifact omitted)
identifies this run. These tests include missing assets, incomplete references,
identity cues, page counting, stale figure metadata and headless demo rendering.

### The progression ladder

| Rung | Artifact in `work/writing/` | Done when |
|---|---|---|
| Evidence | Claim–evidence map and process note | Each main claim has a source and a scope boundary |
| Draft | Complete rough manuscript | A reader can state the argument without author narration |
| Displays | Regenerated figures and table | Units, uncertainty and selection rules survive an isolated read |
| Package | `submission/` draft, `.bib`, figures | `submission_check.py --check` passes and manual findings are resolved |
| Response | Concern ledger and rebuttal | Every substantive concern has an evidence-based answer or explicit limit |
| Release | Camera-ready worksheet and archive | Authors approve the exact PDF, status and publication arrangement |
| Thesis | Adapted chapter and bridge | The chapter advances the same thesis as the surrounding chapters |

### 🔬 Do: a figure-reading experiment, end to end

Save this experiment in `work/writing/figure_reading.md`, with the images and raw responses beside it. **Question:** does the repaired Chapter 39 display help a second reader recover its one intended message under a short viewing limit? **Hypothesis:** labels and redundant series encodings improve message recovery. Write your prediction before showing either image.

Generate the pairs with `OMP_NUM_THREADS=4 .venv/bin/python code/writing/figure_check.py --demo --out work/writing/figures` (§W3.4). Use `01_labels_bad.png` and `01_labels_fixed.png` generated by the demo from the program records. State the target answer privately in advance: training loss falls toward a small value while validation loss remains much higher and rises after its early decline in this recorded run. The answer must identify the two series and the divergence; an unsupported claim about generalization across datasets does not count as correct.

Show each version to a willing second reader for **10 seconds**, then hide it and ask, “What is the one message of this figure?” Do not explain the axes before the trial. Save their words verbatim and record whether they met the scoring rule. The treatment is the display version; the observations, viewing device and requested task are controls. The baseline is the deliberately degraded display.

Your **metric** is correct message recovery, scored separately for each version, with the raw response retained. Also record mistaken units or reversed series as diagnostic errors. The main **variance sources** are prior plotting knowledge, visual conditions, interpretation of the scoring rule, and order effects. Seeing the same data twice creates learning, so this small within-reader comparison cannot establish a general causal effect of the redesign.

Choose the presentation order before the trial. With additional readers, balance order and keep the scoring rule unchanged. Do not calculate a persuasive-looking error bar from one person's two answers. Report the actual responses and limitation. If you cannot recruit a reader now, mark the human test pending; do not substitute a language model's answer and call it a second human reader.

| Reader alias | Order | Version | Raw answer | Correct under prior rule? | Unit/series error | Viewing note |
|---|---|---|---|---|---|---|
| Fill after trial | | | | | | |

**What would change your mind (falsifier):** if the fixed version produces an incorrect message while the degraded version is understood, reconsider the chosen repair; if both are misunderstood, inspect the message and task before celebrating the styling. If both are understood, the result gives no evidence that this reader needed the repair under these conditions. A successful rendering is not a successful comprehension experiment.

The author run verifies rendering and file audits only. Human comprehension results are **(unverified; reader experiment not performed by the author)**. That separation is intentional: software tests can establish that files were created, but cannot invent the response of another person.

### 📓 Act: the researcher's log

Keep the log in `work/writing/log.md` using the [research log template](../code/research/research_log_template.md). Record date, question, prior prediction, image provenance, presentation order, raw responses, scoring decision, surprise and next action. Score your prediction as hit, near or miss with evidence. If the human trial is pending, write pending instead of assigning a success score from your own impression.

Then record the package audit separately: command, exit status, report location, issues fixed and remaining manual checks. Explain the most consequential revision to your paper in one sentence. Open questions should lead somewhere concrete: Does uncertainty change the ranking ([Chapter 63](63_evaluating_research_claims.md))? Does the revised figure work in a talk ([§54.7](54_communicating_like_a_researcher.md#547-talks))? Can a stranger reproduce the table ([§50.2](50_producing_public_work.md#502-the-repository-standard-make-the-evidence-executable))?

**Submit for critique.** Paste your log, a short summary of the result, the response table and raw observations with [`critique_prompt.md`](../code/research/critique_prompt.md) and [`rubric.md`](../code/research/rubric.md). Ask the mentor to check claim precision, design validity, evidence, communication and next-step quality. Save the critique and your three-line response: agree; disagree with evidence; next step. Keep all resulting reader artifacts under `work/writing/`.

## W3.14 FAQ and troubleshooting

> **Mental model:** A warning identifies a question to resolve; this replaces suppressing warnings until a tool turns green; distinguish a false positive from an unperformed check.

| Question or symptom | What it usually means | Action |
|---|---|---|
| The fresh gate fails immediately | Reader work is absent | Create your own draft, bibliography and referenced figures |
| It finds multiple drafts | The submission directory contains alternatives or reports | Keep one candidate draft there and reports outside |
| A name in Related Work is flagged | Identity matching is literal, not contextual | Verify legitimate citation and inspect actual author leaks |
| A baseline GitHub URL is flagged | The heuristic cannot determine repository ownership | Review the link under the venue rule; do not erase attribution blindly |
| The checker passes without a PDF | Source checks ran; PDF checks did not | Read the note, compile when possible, inspect and supply the PDF |
| Total pages exceed my main-text limit | Total and counted content pages differ | Inspect the venue's content boundary manually |
| A `.bib` entry lacks `journal` | An article entry is incomplete or mistyped | Verify the source and entry type; do not invent a venue |
| BibTeX uses `crossref` | This parser does not resolve inheritance | Validate with the real bibliography tool and inspect inherited fields |
| DPI is unknown | The file has no usable density metadata | Compute effective density from pixels and placed size |
| A PDF figure has no DPI | It is a container that may include vectors and rasters | Inspect embedded raster content and final rendering |
| Metadata hash differs | A figure changed after its sidecar was written | Regenerate figure and metadata together |
| A script warning misses helper settings | Static analysis cannot follow every configuration | Inspect the live figure or supply captured metadata |
| The repaired plot still looks crowded | Layout cannot rescue too much content | Split the scientific question or use a wider justified placement |
| Error bars overlap | Overlap alone does not answer your comparison question | Use the appropriate analysis in Chapter 63 |
| Can I bold the best mean? | Bold can identify an observed extreme | Define the rule and avoid implying significance |
| A reviewer requests impossible experiments | The request may expose scope or missing essential evidence | Narrow honestly, or acknowledge that the main claim remains unsupported |
| The rebuttal limit is unclear | Venue response units differ | Check the current field and official track rules |
| Can I reuse the accepted PDF as a chapter? | Intellectual framing and reuse rules still apply | Adapt notation, contributions and bridges; verify institutional rules |
| Can an LLM write my review? | Author-writing permission does not govern reviewing | Follow the assigned venue policy and confidentiality restrictions |
| The reference directory is refused | Author evidence is protected from reader outputs | Write to `work/writing/` |

## ✅ Check yourself

1. Why write a zero draft before polishing? *It exposes missing evidence and broken dependencies while changes are still cheap.*
2. What does a figure's one-message sentence control? *The comparison, encodings, labels and scope that the display must make recoverable.*
3. Why can a high-DPI figure still be unreadable? *Text and marks may be too small at the placed physical size; more pixels do not fix that.*
4. What must `±` mean in a caption? *A specified quantity such as sample SD, SE or an interval procedure, with its replication unit and relevant conditions.*
5. What does bold best establish? *Only the declared visual selection rule, not significance or robustness.*
6. Why is a compiling skeleton not submission-ready? *It can contain placeholders, missing-evidence fallbacks, wrong scope or the wrong venue style.*
7. What can `pdfinfo` verify about a page limit? *Total pages; it cannot decide the venue-specific content boundary.*
8. How should a rebuttal handle an unresolved numerical inconsistency? *Identify it, state what evidence is missing, and avoid inventing the authoritative correction.*
9. What turns a set of papers into a thesis? *A common thesis, explicit contributions, coherent notation and framing that connects the chapters' evidence.*
10. Who is responsible for an LLM-assisted citation or figure? *The human authors, who must verify it and follow the applicable disclosure and venue rules.*

## Sources

Access date for every link below: 2026-12-08 (first checked 2026-10-06; the first fetch record is `runs/research/reference/writing/part3/sources.md`). The evidence file for the recheck is `runs/review_20261208/aud-phd-writing/sources_checked_writing.md`.

**Primary sources**

1. CVPR 2027, [Dates](https://cvpr.thecvf.com/Conferences/2027/Dates). Registration, submission and supplementary deadlines. Used in W3.2.
2. NeurIPS 2026, [Main Track Handbook](https://neurips.cc/Conferences/2026/MainTrackHandbook). Nine content pages, checklist and references outside the limit, no acknowledgements at submission, 10,000 characters per review, no links or revisions in the rebuttal, author LLM policy. Used in W3.7, W3.9 and W3.12.
3. NeurIPS, [Paper Checklist Guidelines](https://nips.cc/public/guides/PaperChecklist). Sixteen items; “no” with a justification is acceptable. Used in W3.7.
4. NeurIPS 2025, [Policy on the Use of Large Language Models](https://neurips.cc/Conferences/2025/LLM). Historical context in W3.12.
5. NeurIPS blog, [AI-generated papers in the NeurIPS 2026 position paper track](https://blog.neurips.cc/2026/06/02/ai-generated-papers-in-the-neurips-2026-position-paper-track/). Used in W3.12.
6. ICML 2026, [Call for Papers](https://icml.cc/Conferences/2026/CallForPapers) and [LLM reviewing policy](https://icml.cc/Conferences/2026/LLM-Policy). Author use; reviewer Policies A and B. Used in W3.12.
7. OpenReview, [Frequently asked questions](https://docs.openreview.net/getting-started/frequently-asked-questions). Used in W3.8.
8. Microsoft CMT, [Author submission form](https://cmt3.research.microsoft.com/docs/help/author/author-submission-form.html). Used in W3.8.
9. arXiv, [machine learning classification guide](https://blog.arxiv.org/2019/12/05/arxiv-machine-learning-classification-guide/), [endorsement](https://info.arxiv.org/help/endorsement.html), [availability schedule](https://info.arxiv.org/help/availability.html) and [replacing an article](https://info.arxiv.org/help/replace.html). Used in W3.8 and W3.10.
10. Okabe and Ito, [Color Universal Design](https://jfly.uni-koeln.de/color/). Used in W3.3.
11. Matplotlib, [Choosing Colormaps](https://matplotlib.org/stable/users/explain/colors/colormaps.html). Colormap classes; `cividis` is listed as perceptually uniform sequential. Used in W3.3 and W3.4.
12. CTAN package pages: [booktabs](https://ctan.org/pkg/booktabs), [siunitx](https://ctan.org/pkg/siunitx), [cleveref](https://ctan.org/pkg/cleveref), [hyperref](https://ctan.org/pkg/hyperref), [algorithm2e](https://ctan.org/pkg/algorithm2e), [subcaption](https://ctan.org/pkg/subcaption). Used in W3.5 and W3.6.
13. NISO, [CRediT contributor roles taxonomy](https://credit.niso.org/). Fourteen roles. Used in W3.12.
14. Vaswani et al., *Attention Is All You Need*, 2017, [arXiv:1706.03762](https://arxiv.org/abs/1706.03762); local text `paper/attention_is_all_you_need.txt`. Section 6.1 and Tables 2–3 support every fact in the W3.9 worked rebuttal.

**Secondary sources to expand with**

- Edward Tufte, *The Visual Display of Quantitative Information* — data-ink and graphical integrity.
- Claus Wilke, *Fundamentals of Data Visualization* — encodings, colour and figure types, free online.
- Rougier, Droettboom and Bourne, “Ten Simple Rules for Better Figures” (PLOS Computational Biology, 2014).
- Simon Fear, “Publication quality tables in LaTeX” — the booktabs manual.
- Tobias Oetiker et al., *The Not So Short Introduction to LaTeX* — a first LaTeX reference.

**Unverified claims**

- Local LaTeX compilation is `(unverified)`: this environment has no TeX installation (W3.6).
- The `cleveref`-after-`hyperref` load order comes from the package manual, which was not reopened (W3.6).
- The terms of any venue's current publication agreement are `(unverified)` (W3.10).
- Human figure-reading results are `(unverified)`; the author ran only rendering and file audits (W3.13).

Next: [Chapter 54: Communicating like a researcher →](54_communicating_like_a_researcher.md)
