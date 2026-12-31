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
# # Notebook 47: Seeds, variance and "how many runs do I need?", step by step
#
# Companion to [Chapter 47: How research actually works](../tutorial/47_how_research_works.md).
# The code is imported, not copied: `paired_summary` comes from `code/research/ch47_experiment.py` (the chapter's analysis helper), `simulate` from `code/research/power_sim.py` (the power simulation), and the model and batch functions from the Chapter 19 lab GPT in `code/lab_gpt/`. The chapter's recorded results are **read** from `runs/47/` and never written.
#
# The chapter's real experiment takes about five seconds per run and writes run folders. This notebook does **not** run it. It runs a **miniature** of the same design (same model code, same data, two learning rates paired within a seed, but a far smaller model, fewer updates and its own pair of rates) so that one run takes a fraction of a second and you can afford many seeds.
#
# **What you can tinker with**
# - two numbers whose mean and sample standard deviation are worked out by hand
# - the list of **seeds** the miniature experiment is repeated over, its two learning rates, its number of updates
# - how many of those seeds you "could afford": watch the mean, SD and standard error move
# - the **effect size** `delta`, the **spread** `sigma` and the number of seeds `n` of a power simulation: how often would a study of that size detect that effect?
# - the number of configurations compared at once (the multiple-comparisons trap) with and without a Bonferroni correction
# - your own **prediction** (a probability and a predicted mean) and the result it is scored against
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** about ten seconds on a laptop CPU (the miniature runs dominate). Nothing is written to disk.
#
# **How to use each step.** Before each code cell: what it does, a **Say it aloud** line for the key expression, and a **Predict first** prompt (write the prediction down before running). After it: **What to notice**.

# %% [markdown]
# ## Step 0: import the chapter's code
#
# `sys.path.insert(0, folder)` puts a folder at the front of the list of places Python searches when it sees `import name`. We add the chapter's folder and the lab GPT's folder, then import by name.
#
# **Say it aloud:** `from power_sim import simulate` is "from the file power_sim.py, bring the function named simulate into this notebook".

# %%
import sys
sys.path.insert(0, "../code/research")   # ch47_experiment.py, power_sim.py
sys.path.insert(0, "../code/lab_gpt")    # my_gpt.py, train_gpt.py (the Chapter 19 lab)
sys.path.insert(0, ".")

import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from ch47_experiment import paired_summary
from power_sim import simulate
from my_gpt import GPT, GPTConfig
from train_gpt import CharTokenizer, get_batch, load_text, lr_at, make_optimizer, split_data
# %matplotlib inline

torch.set_num_threads(4)
RUNS47 = Path("../runs/47")              # recorded evidence: read only
print("paired_summary:", paired_summary.__doc__)
print("simulate arguments:", simulate.__code__.co_varnames[:simulate.__code__.co_argcount])

# %% [markdown]
# **What to notice.** `paired_summary(a, b)` takes two lists of losses, control `a` and candidate `b`, and a **positive** difference means the candidate has the **lower** (better) loss. `simulate` takes the number of seeds `n`, the number of configurations, the true effect `delta`, the spread `sigma`, and the number of simulated studies `trials`.

# %% [markdown]
# ## Step 1: the mean and the sample standard deviation, by hand
#
# Two runs gave two losses. The **mean** is the sum divided by the count. The **sample standard deviation** (SD) says how far a typical observation sits from the mean. Its recipe, one line at a time:
#
# 1. subtract the mean from each observation (the **deviations**);
# 2. square each deviation (so negatives do not cancel positives);
# 3. add the squares;
# 4. divide by the count **minus one** (one is used up estimating the mean);
# 5. take the square root (to get back to the original unit).
#
# **Say it aloud:** `math.sqrt(sum((x - mean) ** 2 for x in xs) / (len(xs) - 1))` is "the square root of the sum of squared deviations from the mean, divided by n minus one".
#
# **Predict first:** the chapter's invented example is two losses, 3.0 and 2.8. Each sits 0.1 from the mean. Is the sample SD 0.1, smaller, or larger?

# %%
xs = [3.0, 2.8]                                        # <- edit me: any list of two or more numbers

n = len(xs)
mean = sum(xs) / n
deviations = [x - mean for x in xs]
squares = [d ** 2 for d in deviations]
variance = sum(squares) / (n - 1)
sd = math.sqrt(variance)

print("observations         :", xs)
print("count n              :", n)
print("mean = sum / n       :", round(mean, 6))
print("deviations x - mean  :", [round(d, 6) for d in deviations])
print("squared deviations   :", [round(s, 6) for s in squares])
print("sum of squares / (n-1):", round(variance, 6), " (the sample variance)")
print("square root          :", round(sd, 6), " (the sample SD)")
print("statistics.stdev says:", round(statistics.stdev(xs), 6))

# %% [markdown]
# **What to notice.** The SD is larger than the distance of either point from the mean, because we divided by `n - 1 = 1`, not by `n = 2`. With only two observations the SD is just their gap divided by the square root of two. It describes **these two numbers**; it does not yet tell you where a third run would land. The last line checks our hand recipe against Python's `statistics.stdev`: the two agree. The chapter's `ch47_numbers.py` prints the same mean and SD for this example.

# %% [markdown]
# ## Step 2: the chapter's recorded table, read from disk
#
# The chapter ran three learning rates on two seeds and saved one record per run in `runs/47/sweep/summary.json`. We read that file (reading cannot change it) and print the final validation loss of each run. The loss is the **negative log-likelihood** (NLL) in nats per character: lower is better.
#
# **Say it aloud:** `[r for r in rows if r["lr"] == 0.001]` is "the list of every record r in rows whose learning rate equals 0.001".
#
# **Predict first:** the registered prediction was "0.003 beats 0.001 by at least 0.05 in **both** seeds". Look at the table when it prints: does it hold?

# %%
rows = json.loads((RUNS47 / "sweep" / "summary.json").read_text())
print("lr       seed  final_val")
for r in rows:
    print(f"{r['lr']:<8g} {r['seed']:4d}  {r['final_val']:.6f}")

control = [r["final_val"] for r in sorted(rows, key=lambda r: r["seed"]) if r["lr"] == 0.001]
candidate = [r["final_val"] for r in sorted(rows, key=lambda r: r["seed"]) if r["lr"] == 0.003]
print("\ncontrol   (lr 0.001), seeds 0 and 1:", [round(v, 6) for v in control])
print("candidate (lr 0.003), seeds 0 and 1:", [round(v, 6) for v in candidate])

# %% [markdown]
# **What to notice.** Six runs, two per learning rate. For the two rates we care about, the two lists are in the same seed order, so position 0 of each list is seed 0 and position 1 is seed 1. That alignment is what "paired" will mean in the next step.

# %% [markdown]
# ## Step 3: a paired difference, one seed at a time
#
# Within one seed, both learning rates start from the same initial weights and see the same batches. So the fair comparison is **inside** a seed: `d = loss(0.001) - loss(0.003)`. Positive `d` means the larger rate won. We compute each `d` by hand, then let the chapter's `paired_summary` do it, then compare with the `effect.json` the chapter saved.
#
# **Say it aloud:** `[a - b for a, b in zip(control, candidate)]` is "walk the two lists side by side; for each pair, control minus candidate".
#
# **Predict first:** will the mean of the two differences be positive or negative? Will their SD be small or large compared with the 0.05 threshold?

# %%
THRESHOLD = 0.05                                       # the registered practical threshold, nats/character

by_hand = [a - b for a, b in zip(control, candidate)]
for seed, d in enumerate(by_hand):
    print(f"seed {seed}: {control[seed]:.6f} - {candidate[seed]:.6f} = {d:+.6f}   clears {THRESHOLD}? {d >= THRESHOLD}")

summary = paired_summary(control, candidate)
print("\npaired_summary mean     :", round(summary["mean"], 6))
print("paired_summary sample_sd:", round(summary["sample_sd"], 6))

saved = json.loads((RUNS47 / "sweep" / "effect.json").read_text())
print("effect.json on disk     :", round(saved["mean"], 6), round(saved["sample_sd"], 6))
print("same as recomputed here?", math.isclose(saved["mean"], summary["mean"]) and math.isclose(saved["sample_sd"], summary["sample_sd"]))
print("\nprediction 'both seeds clear the threshold' held?", all(d >= THRESHOLD for d in by_hand))

# %% [markdown]
# **What to notice.** One seed clears the threshold and the other reverses by several times as much. The mean of two differences that disagree describes neither of them, and the SD is larger than the effect we were looking for. These are the same numbers as the chapter's `analysis.txt` line "paired improvement 0.003 vs 0.001". The honest reading is the chapter's: the registered prediction **failed**, and two seeds cannot tell us which rate is better. So how many seeds would? The rest of the notebook builds that answer.

# %% [markdown]
# ## Step 4: a miniature experiment you can afford to repeat
#
# We build one function, `tiny_run(lr, seed)`, that does what the chapter's `train` does, shrunk: load the same text, build the lab GPT (one small layer instead of six), train for a few dozen updates with the lab's own schedule and optimizer, and return the validation loss on fixed windows.
#
# Read the function top to bottom. The **seed** is used twice: `torch.manual_seed(seed)` fixes the initial weights, and `torch.Generator().manual_seed(seed)` fixes which batches are drawn. Two calls with the same seed and different `lr` therefore differ in the learning rate **only**.
#
# The miniature compares its own pair of rates, `LR_CONTROL` and `LR_CANDIDATE`, chosen so that the comparison is a close call at this tiny budget (Try it 2 runs the chapter's pair, which is not a close call here).
#
# **Say it aloud:** `F.cross_entropy(logits.flatten(0, 1), y.flatten())` is "the average, over every position, of the negative log of the probability the model gave the correct next character".
#
# **Predict first:** an untrained model that knows nothing spreads its probability evenly over the vocabulary, so its loss is near `log(vocabulary size)`. The cell prints the vocabulary size: what loss is that?

# %%
STEPS = 40                                             # <- edit me: updates per miniature run
LR_CONTROL, LR_CANDIDATE = 0.01, 0.02                  # <- edit me: the two learning rates compared
BLOCK, BATCH = 32, 8                                   # context length and batch size

text = load_text("../paper/attention_is_all_you_need.txt")
tok = CharTokenizer(sorted(set(text)))
train_ids, val_ids = split_data(tok.encode(text))     # first 90% / last 10%
starts = list(range(0, len(val_ids) - BLOCK, BLOCK))[:64]          # 64 fixed validation windows
VX = torch.stack([val_ids[i:i + BLOCK] for i in starts])           # (64, 32) inputs
VY = torch.stack([val_ids[i + 1:i + BLOCK + 1] for i in starts])   # (64, 32) targets: inputs shifted by one


def tiny_run(lr, seed, steps=STEPS):
    """One miniature training run. Returns (initial validation NLL, final validation NLL)."""
    torch.manual_seed(seed)                                         # fixes the initial weights
    cfg = GPTConfig(tok.vocab_size, d_model=32, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=64, max_seq_len=BLOCK)
    model = GPT(cfg)
    opt = make_optimizer(model, lr, 0.1)
    g = torch.Generator().manual_seed(seed)                         # fixes the stream of batches

    @torch.no_grad()
    def validate():
        model.eval()
        loss = F.cross_entropy(model(VX).flatten(0, 1), VY.flatten())
        model.train()
        return float(loss)

    initial = validate()
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, lr, lr / 10, 4, steps)        # warm up 4 steps, then cosine decay
        x, y = get_batch(train_ids, BLOCK, BATCH, generator=g)      # (8, 32) inputs and targets
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return initial, validate()


t0 = time.perf_counter()
init_a, final_a = tiny_run(LR_CONTROL, seed=0)
init_b, final_b = tiny_run(LR_CANDIDATE, seed=0)
print("vocabulary size:", tok.vocab_size, "-> log(vocabulary size) =", round(math.log(tok.vocab_size), 3))
print(f"seed 0, lr {LR_CONTROL}: initial {init_a:.4f} -> final {final_a:.4f}")
print(f"seed 0, lr {LR_CANDIDATE}: initial {init_b:.4f} -> final {final_b:.4f}")
print("same starting loss for both rates (same seed, same weights)?", init_a == init_b)
print(f"paired difference d = {final_a:.4f} - {final_b:.4f} = {final_a - final_b:+.4f}")
print(f"two runs took {time.perf_counter() - t0:.2f} s")

# %% [markdown]
# **What to notice.** Both runs start from exactly the same loss, close to `log(vocabulary size)`: same seed, same weights. They end at different losses, and the difference `d` is the miniature's version of the chapter's paired improvement. This miniature is **not** the chapter's experiment (different model size, budget and rates), so its numbers are not comparable with `runs/47`; only the design is the same. One seed gave one `d`. Is that `d` typical? We cannot know from one.

# %% [markdown]
# ## Step 5: the same experiment across many seeds
#
# We repeat the pair of runs for every seed in a list you can edit, and collect one paired difference per seed.
#
# **Say it aloud:** `for seed in SEEDS:` is "for each seed in the list SEEDS, in order, do the indented lines".
#
# **Predict first:** will every seed give a difference with the same sign? Guess how many of the seeds will be positive.

# %%
SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]                 # <- edit me: any list of at least two whole numbers

t0 = time.perf_counter()
loss_control, loss_candidate = [], []
print("seed  lr_control  lr_candidate  d = control - candidate")
for seed in SEEDS:
    a = tiny_run(LR_CONTROL, seed)[1]
    b = tiny_run(LR_CANDIDATE, seed)[1]
    loss_control.append(a)
    loss_candidate.append(b)
    print(f"{seed:4d}  {a:10.4f}  {b:12.4f}  {a - b:+.4f}")
diffs = [a - b for a, b in zip(loss_control, loss_candidate)]
print(f"\n{len(SEEDS)} seeds x 2 rates took {time.perf_counter() - t0:.1f} s")
print("number of seeds where the candidate won (d > 0):", sum(d > 0 for d in diffs), "of", len(diffs))
print("smallest d:", round(min(diffs), 4), "  largest d:", round(max(diffs), 4))

# %% [markdown]
# **What to notice.** The differences are not one number repeated: they scatter, and the count line says how many seeds favoured each rate. The gap between the smallest and the largest printed `d` is the seed-to-seed noise of this comparison. Anyone who had run only the luckiest seed would report the largest `d`; anyone who had run only the unluckiest would report the smallest. Both would be telling the truth about one run and misleading you about the method.

# %% [markdown]
# ## Step 6: mean, SD and standard error of the differences
#
# Three numbers summarise the list of differences, and they answer three different questions:
#
# - the **mean**: the typical size of the improvement;
# - the **SD**: how much one seed's difference varies around that mean (it does **not** shrink as you add seeds);
# - the **standard error** (SE) `= SD / sqrt(n)`: how uncertain the **mean** is (it **does** shrink as you add seeds).
#
# **Say it aloud:** `sd / math.sqrt(n)` is "the standard deviation divided by the square root of the number of seeds", the standard error of the mean.
#
# **Predict first:** to halve the standard error, how many times as many seeds do you need: two times or four times?

# %%
s = paired_summary(loss_control, loss_candidate)       # the chapter's helper, on the miniature's losses
n_seeds = len(diffs)
mean_d, sd_d = s["mean"], s["sample_sd"]
se_d = sd_d / math.sqrt(n_seeds)

print("n (seeds)                 :", n_seeds)
print("mean of d                 :", round(mean_d, 4))
print("sample SD of d            :", round(sd_d, 4))
print("standard error = SD/sqrt(n):", round(sd_d, 4), "/", round(math.sqrt(n_seeds), 4), "=", round(se_d, 4))
print("mean - 2 SE, mean + 2 SE  :", round(mean_d - 2 * se_d, 4), "to", round(mean_d + 2 * se_d, 4))
print("mean / SE                 :", round(mean_d / se_d, 2), " (how many standard errors the mean sits from zero)")

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.axhline(0, color="gray", lw=1)
ax.plot(range(n_seeds), diffs, "o", label="one seed's paired difference d")
ax.errorbar([n_seeds + 0.5], [mean_d], yerr=[sd_d], fmt="ks", capsize=6, label="mean ± SD (spread of single seeds)")
ax.errorbar([n_seeds + 1.5], [mean_d], yerr=[2 * se_d], fmt="r^", capsize=6, label="mean ± 2 SE (uncertainty of the mean)")
ax.set_xticks(list(range(n_seeds)) + [n_seeds + 0.5, n_seeds + 1.5])
ax.set_xticklabels([str(x) for x in SEEDS] + ["SD", "2 SE"])
ax.set(xlabel="seed", ylabel="d = loss(control) - loss(candidate)", title="Miniature experiment: one paired difference per seed")
ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The black bar (SD) covers most of the single dots: it describes **one more seed**. The red bar (two standard errors) is narrower: it describes how well these seeds pin down the **mean**. The rough "mean ± 2 SE" range is a normal-approximation sketch, not an exact interval for a handful of seeds (Chapter 63 does that properly). Because SE is SD over the **square root** of n, halving it costs four times the seeds.

# %% [markdown]
# ## Step 7: what you would have reported with fewer seeds
#
# Pretend you could only afford the first `k` seeds of your list. We recompute mean, SD and SE for `k = 2, 3, ...` so you can watch the estimate settle.
#
# **Say it aloud:** `diffs[:k]` is "the first k items of the list diffs".
#
# **Predict first:** will the mean at `k = 2` be close to the mean with all seeds? Will the SE go down at every single step?

# %%
print(" k   mean of first k   sample SD   SE = SD/sqrt(k)")
ks, means, ses = [], [], []
for k in range(2, len(diffs) + 1):
    first = diffs[:k]
    m, sdk = statistics.mean(first), statistics.stdev(first)
    ks.append(k); means.append(m); ses.append(sdk / math.sqrt(k))
    print(f"{k:2d}   {m:+.4f}           {sdk:.4f}      {sdk / math.sqrt(k):.4f}")

fig, ax = plt.subplots(figsize=(7, 3))
ax.axhline(0, color="gray", lw=1)
ax.errorbar(ks, means, yerr=[2 * e for e in ses], fmt="o-", capsize=4)
ax.set(xlabel="number of seeds used (the first k)", ylabel="mean d ± 2 SE", title="The estimate settles as seeds are added")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** With two or three seeds the mean jumps around and its bar is wide; the story you would tell depends on which seeds you happened to run. The SE does not have to fall at every step, because the SD itself is being re-estimated each time and one unusual seed can raise it. This is the chapter's two-seed screen seen from the outside.

# %% [markdown]
# ## Step 8: power, by simulation: "would a study this size have noticed?"
#
# **Power** is the probability that a study detects an effect **that is really there**. `power_sim.simulate` computes it under a deliberately simple model, stated in its docstring: each seed's paired difference is drawn from a normal (bell-shaped) distribution with true mean `delta` and a **known** SD `sigma`. The study "detects" the effect when its mean difference is more than about two standard errors from zero (the 5% two-sided cutoff). The function simulates `trials` such studies and reports the fraction that detect.
#
# The quantity that matters is `delta * sqrt(n) / sigma`: the true effect measured in standard errors.
#
# **Say it aloud:** `simulate(n, configs, delta, sigma, trials)` is "simulate `trials` studies, each with `n` paired seeds and `configs` comparisons, where the true effect is `delta` and the seed-to-seed SD is `sigma`".
#
# **Predict first:** take the chapter's threshold as the true effect and the chapter's two-seed SD (printed in Step 3) as the spread. With `n = 2` seeds, is the power closer to 5%, 50% or 95%?

# %%
DELTA = 0.05                                           # <- edit me: the true effect you want to be able to detect
SIGMA = round(summary["sample_sd"], 4)                 # <- edit me: seed-to-seed SD of d (default: the chapter's two-seed SD)
N = 2                                                  # <- edit me: number of paired seeds

result = simulate(n=N, configs=1, delta=DELTA, sigma=SIGMA, trials=20000, seed=0)[0]   # row 0: no correction
print("delta (true effect)            :", DELTA)
print("sigma (SD of one seed's d)     :", SIGMA)
print("n (paired seeds)               :", N)
print("standard error sigma/sqrt(n)   :", round(SIGMA / math.sqrt(N), 4))
print("effect in standard errors      :", round(DELTA * math.sqrt(N) / SIGMA, 3))
print("simulated power                :", round(result["power"], 4), "+/-", round(result["mc_se"], 4), "(Monte Carlo SE)")
print("power from the normal formula  :", round(result["analytic_power"], 4))
print("false alarms when delta is 0   :", round(result["null_any"], 4), "(should be near 0.05)")

# %% [markdown]
# **What to notice.** With the chapter's spread and two seeds, the true effect is a fraction of one standard error, so the power is barely above the false-alarm rate: the study would miss a real effect of that size almost every time. A two-seed screen at this noise level could not have confirmed the hypothesis even if it were true. A caution the chapter also makes: an SD estimated from two seeds is itself very uncertain, so treat `SIGMA` as a planning assumption you state, not as a measured fact.

# %% [markdown]
# ## Step 9: how many seeds does a given effect need?
#
# We call `simulate` for a range of `n` and plot power against `n`. The usual planning target is 80% power. There is also a closed formula for the `n` that reaches it, the one `power_sim.py` prints as `approx_n_for_80pct_single_contrast`:
#
# `n = ceil( ((z_alpha + z_power) * sigma / delta) ** 2 )`
#
# where `z_alpha` is the cutoff for a 5% two-sided test and `z_power` the cutoff for 80% power.
#
# **Say it aloud:** `((z_alpha + z_power) * SIGMA / DELTA) ** 2` is "the two cutoffs added, times the spread over the effect, all squared": halve the effect and the seeds needed go up four times.
#
# **Predict first:** with the values above, is the answer nearer 10, 100 or 1000 seeds?

# %%
from statistics import NormalDist

z_alpha = NormalDist().inv_cdf(1 - 0.05 / 2)
z_power = NormalDist().inv_cdf(0.80)
n80 = math.ceil(((z_alpha + z_power) * SIGMA / abs(DELTA)) ** 2)
print("z for 5% two-sided :", round(z_alpha, 4))
print("z for 80% power    :", round(z_power, 4))
print(f"n for 80% power with delta={DELTA}, sigma={SIGMA}: {n80} paired seeds")

ns = sorted({2, 3, 5, 10, 20, 40, 80, 160, max(2, n80)})
print("\n   n   power (simulated)   power (formula)")
powers = []
for n_ in ns:
    row = simulate(n=n_, configs=1, delta=DELTA, sigma=SIGMA, trials=20000, seed=0)[0]
    powers.append(row["power"])
    print(f"{n_:4d}   {row['power']:.4f}              {row['analytic_power']:.4f}")

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(ns, powers, "o-")
ax.axhline(0.8, color="gray", ls="--", lw=1, label="80% power")
ax.axvline(n80, color="red", ls=":", lw=1, label=f"n from the formula = {n80}")
ax.set(xscale="log", xlabel="number of paired seeds n (log scale)", ylabel="power", ylim=(0, 1.02),
       title=f"Power to detect delta = {DELTA} when sigma = {SIGMA}")
ax.legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Power climbs slowly and crosses 80% at the `n` the formula printed, far more seeds than the two the screen used. The simulated and formula columns agree to within Monte Carlo error, which is a check on both. This is the calculation behind the chapter's closing question, "how many seeds would resolve a 0.05 effect at the spread you now see?": the answer depends entirely on the `sigma` you assume, so say which one you used.

# %% [markdown]
# ## Step 10: the same question with the miniature's own spread
#
# Now use the SD you measured across your seeds in Step 6 instead of the chapter's two-seed SD, and ask what effect your seed list **could** have detected.
#
# **Say it aloud:** `(z_alpha + z_power) * sd_d / math.sqrt(n_seeds)` is "the smallest true effect a study of this size detects 80% of the time".
#
# **Predict first:** is that smallest detectable effect bigger or smaller than the size of the mean difference you measured?

# %%
detectable = (z_alpha + z_power) * sd_d / math.sqrt(n_seeds)
row = simulate(n=n_seeds, configs=1, delta=abs(mean_d), sigma=sd_d, trials=20000, seed=0)[0]
print("miniature: n =", n_seeds, " SD of d =", round(sd_d, 4), " mean d =", round(mean_d, 4))
print("smallest effect detectable with 80% power:", round(detectable, 4))
print("is the measured mean at least that large?        :", abs(mean_d) >= detectable)
print("power if the true effect equals |measured mean|  :", round(row["power"], 4))
print("seeds needed for 80% power at that effect:", math.ceil(((z_alpha + z_power) * sd_d / abs(mean_d)) ** 2))

# %% [markdown]
# **What to notice.** These lines turn "I ran some seeds" into a design statement: this many seeds, at this spread, can see effects of at least this size. Plugging a **measured** mean back in as the true effect, as the third line does, is only a planning aid: it flatters the study when the measured mean was lucky. Fix `n` from a calculation like this **before** running, as the chapter's pre-registration does.

# %% [markdown]
# ## Step 11: many comparisons at once
#
# Suppose you try `k` configurations and report the best. Even if **none** has any real effect, each one has a 5% chance of a false alarm, so the chance that **at least one** does grows with `k`. `simulate` reports this as `null_any`. The **Bonferroni** correction divides the 5% by `k` for each test, which restores the overall rate at the cost of power.
#
# **Say it aloud:** `1 - (1 - 0.05) ** k` is "one minus the chance that all k independent tests stay quiet".
#
# **Predict first:** with 8 unrelated configurations and no real effects, how often does at least one look significant: 5%, 20% or 34%?

# %%
K = 8                                                  # <- edit me: configurations compared at once

none_row, bonf_row = simulate(n=10, configs=K, delta=DELTA, sigma=SIGMA, trials=20000, seed=0)
print("configurations k                         :", K)
print("formula 1 - 0.95**k                      :", round(1 - 0.95 ** K, 4))
print("simulated, no correction  (null_any)     :", round(none_row["null_any"], 4))
print("simulated, Bonferroni     (null_any)     :", round(bonf_row["null_any"], 4))
print("power for one real effect, no correction :", round(none_row["power"], 4))
print("power for one real effect, Bonferroni    :", round(bonf_row["power"], 4))

# %% [markdown]
# **What to notice.** Without a correction, "at least one configuration looked significant" happens about as often as the formula says, many times the nominal 5%. Bonferroni pulls it back near 5% and the power drops. The correction does not create information; it stops you from spending the same 5% several times. Chapter 63 (and Notebook 63) compares Bonferroni with gentler corrections.

# %% [markdown]
# ## Step 12: write the prediction first, then score it
#
# The chapter asks you to write, **before** running seeds 7 and 8: (a) your probability that 0.003 beats 0.001 by at least 0.05 in **both** seeds, and (b) your predicted mean paired improvement. Then it scores you: **hit** if your both-seeds call was right **and** your mean was within 0.03 of the measured mean; **near** if exactly one of those held; **miss** if neither.
#
# Put your own prediction and your own measured improvements below. The defaults for the measured values are the chapter's recorded follow-up seeds 2 and 3, read from `runs/47/replication/summary.json`; replace them with your seeds 7 and 8 from `work/chapters/ch47/`.
#
# **Say it aloud:** `(probability - outcome) ** 2` is "the squared gap between the probability I stated and what happened (1 for yes, 0 for no)": the Brier score, where 0 is perfect and 0.25 is what saying 50% always earns.
#
# **Predict first:** if you say 90% and the event does not happen, is your Brier score better or worse than if you had said 50%?

# %%
my_probability_both_clear = 0.30                       # <- edit me: your probability, between 0 and 1, written BEFORE running
my_predicted_mean = 0.02                               # <- edit me: your predicted mean paired improvement

rep = json.loads((RUNS47 / "replication" / "summary.json").read_text())
rep_seeds = sorted({r["seed"] for r in rep})
measured = [next(r["final_val"] for r in rep if r["seed"] == sd_ and r["lr"] == 0.001)
            - next(r["final_val"] for r in rep if r["seed"] == sd_ and r["lr"] == 0.003) for sd_ in rep_seeds]
# measured = [0.0, 0.0]                                # <- edit me: uncomment and type your own two improvements


def score_prediction(probability, predicted_mean, improvements, threshold=THRESHOLD, tolerance=0.03):
    """The chapter's rule: hit / near / miss, plus the Brier score of the stated probability."""
    both_clear = all(d >= threshold for d in improvements)
    my_call = probability >= 0.5                       # "I expect both to clear" if I said 50% or more
    call_right = my_call == both_clear
    measured_mean = statistics.mean(improvements)
    mean_right = abs(predicted_mean - measured_mean) <= tolerance
    verdict = {2: "hit", 1: "near", 0: "miss"}[call_right + mean_right]
    return dict(both_clear=both_clear, call_right=call_right, measured_mean=measured_mean,
                mean_right=mean_right, verdict=verdict, brier=(probability - both_clear) ** 2)


sc = score_prediction(my_probability_both_clear, my_predicted_mean, measured)
print("seeds scored                       :", rep_seeds)
print("measured improvements              :", [round(d, 6) for d in measured])
print("did both clear the threshold?      :", sc["both_clear"])
print("my probability that both clear     :", my_probability_both_clear, "-> my call was right?", sc["call_right"])
print("measured mean improvement          :", round(sc["measured_mean"], 6))
print("my predicted mean                  :", my_predicted_mean, "-> within 0.03?", sc["mean_right"])
print("Prediction score                   :", sc["verdict"])
print("Brier score of my probability      :", round(sc["brier"], 4), "(0 is perfect; always saying 50% earns 0.25)")

# %% [markdown]
# **What to notice.** The two measured improvements match the chapter's "seed=2 improvement" and "seed=3 improvement" lines: both are positive and both are **below** the threshold, so "both clear" did not happen. A prediction is scored on what you wrote before the result, which is why the chapter makes you write it in the log first. The verdict word is coarse; the Brier score keeps the probability, and Chapter 48 collects such pairs into a calibration record.

# %% [markdown]
# ---
# ## Try it
#
# Five exercises. For each: change the value, **write your prediction**, rerun, then read the worked answer cell below it (each answer cell runs).

# %% [markdown]
# ### Try it 1: three observations by hand
#
# Three losses: 2.70, 2.72 and 2.80. Compute the mean and the sample SD on paper with the five-line recipe of Step 1. Then check.

# %%
# Worked answer 1
ys = [2.70, 2.72, 2.80]
m = sum(ys) / len(ys)
dev = [y - m for y in ys]
print("mean:", round(m, 6))
print("deviations:", [round(d, 6) for d in dev])
print("sum of squares:", round(sum(d * d for d in dev), 6), " divided by n - 1 =", len(ys) - 1)
print("sample SD:", round(math.sqrt(sum(d * d for d in dev) / (len(ys) - 1)), 6), " statistics.stdev:", round(statistics.stdev(ys), 6))
print("standard error SD/sqrt(3):", round(statistics.stdev(ys) / math.sqrt(3), 6))

# %% [markdown]
# **Answer in words.** The one high loss pulls the mean above the middle value and supplies most of the sum of squares. The standard error is the SD divided by the square root of three.

# %% [markdown]
# ### Try it 2: the chapter's pair of rates, and cherry-picked seeds
#
# (a) Run the miniature with the chapter's rates, 0.001 against 0.003, on the first five seeds. Predict: will the seeds disagree about the sign, as they did for the close pair?
# (b) Back to your Step 5 differences: pick the **two** seeds that make the candidate look best and the two that make it look worst. Predict how far apart those two "two-seed means" are, measured in standard errors of the full set.

# %%
# Worked answer 2
d_chapter_rates = [tiny_run(0.001, sd_)[1] - tiny_run(0.003, sd_)[1] for sd_ in SEEDS[:5]]
print("(a) d for 0.001 vs 0.003, seeds", SEEDS[:5], ":", [round(d, 4) for d in d_chapter_rates])
print("    mean:", round(statistics.mean(d_chapter_rates), 4), " SD:", round(statistics.stdev(d_chapter_rates), 4),
      " all the same sign?", len({d > 0 for d in d_chapter_rates}) == 1)

ordered = sorted(zip(diffs, SEEDS))
worst_two, best_two = ordered[:2], ordered[-2:]
print("(b) worst two seeds:", [sd_ for _, sd_ in worst_two], "mean d =", round(statistics.mean(d for d, _ in worst_two), 4))
print("    best two seeds :", [sd_ for _, sd_ in best_two], "mean d =", round(statistics.mean(d for d, _ in best_two), 4))
print("    mean of all    :", round(mean_d, 4), " standard error of all:", round(se_d, 4))
print("    gap between best-two and worst-two means, in standard errors of the full set:",
      round((statistics.mean(d for d, _ in best_two) - statistics.mean(d for d, _ in worst_two)) / se_d, 1))

# %% [markdown]
# **Answer in words.** (a) Whether seeds matter depends on the size of the effect **relative to** the seed spread. In this miniature, so early in training, the larger of the chapter's two rates is far ahead and the mean is many SDs from zero; that says nothing about the chapter's six-layer, 120-update experiment, where the same pair was a close call and the seeds disagreed. (b) Choosing seeds after seeing results can move the reported mean by several standard errors. That is why the seeds are fixed before running and every seed is reported.

# %% [markdown]
# ### Try it 3: halve the effect
#
# In Step 9 the effect was the chapter's threshold. Predict the seeds needed for 80% power if the effect you care about is **half** that, and if it is **double** that. Then check.

# %%
# Worked answer 3
for factor in (0.5, 1, 2):
    d_ = DELTA * factor
    n_needed = math.ceil(((z_alpha + z_power) * SIGMA / d_) ** 2)
    check = simulate(n=max(2, n_needed), configs=1, delta=d_, sigma=SIGMA, trials=20000, seed=0)[0]["power"]
    print(f"delta = {d_:.4f}: n for 80% power = {n_needed:5d}   simulated power at that n = {check:.3f}")

# %% [markdown]
# **Answer in words.** Seeds needed scale with one over the effect **squared**: half the effect costs about four times the seeds, double the effect about a quarter. Small effects are expensive to confirm.

# %% [markdown]
# ### Try it 4: a quieter experiment
#
# Suppose a better design (a longer run, a larger validation set) cut the seed-to-seed SD to a quarter of `SIGMA`. Predict the power of a **three-seed** study for the same effect, before and after.

# %%
# Worked answer 4
for sig in (SIGMA, SIGMA / 4):
    r_ = simulate(n=3, configs=1, delta=DELTA, sigma=sig, trials=20000, seed=0)[0]
    print(f"sigma = {sig:.4f}: effect in standard errors = {DELTA * math.sqrt(3) / sig:.2f}   power with 3 seeds = {r_['power']:.3f}")

# %% [markdown]
# **Answer in words.** Reducing the noise by four does the same work as sixteen times the seeds, because only the ratio `delta * sqrt(n) / sigma` enters. Reducing variance is often cheaper than buying runs.

# %% [markdown]
# ### Try it 5: score three forecasters
#
# Three people forecast "both fresh seeds clear the threshold" with probabilities 0.1, 0.5 and 0.9, all predicting the same mean. Score each against the recorded follow-up seeds used in Step 12. Predict who gets the best Brier score.

# %%
# Worked answer 5
for p in (0.1, 0.5, 0.9):
    r_ = score_prediction(p, my_predicted_mean, measured)
    print(f"probability {p}: call right? {r_['call_right']!s:5}  verdict = {r_['verdict']:4}  Brier = {r_['brier']:.2f}")

# %% [markdown]
# **Answer in words.** The event did not happen, so the lowest stated probability earns the best (smallest) Brier score and the most confident wrong forecast earns the worst. A 50% forecast is never badly wrong and never informative. One outcome cannot tell you who is **calibrated**; that takes many scored forecasts, which is the record Chapter 48 starts.
