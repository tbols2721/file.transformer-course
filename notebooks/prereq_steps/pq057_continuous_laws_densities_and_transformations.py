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
# # Prereq 057 workbench: continuous laws, densities and transformations
#
# Companion to [lesson 057](../../prereq/lessons/06_probability/057_continuous_laws_densities_and_transformations.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the support of the flat density, the number of rectangles, the CDF threshold, the rate of the exponential law, the constants of the affine map, the standard deviations of the normal curves, the mean and spread of the reparameterisation, the weight of the atom, the number of seeds, and the scales of the sigmoid experiment. Change one value, predict the new output, run again.
#
# **Run time:** well under a minute. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `Fraction` is exact arithmetic. `numpy` is the array library. The lesson's figures are drawn by `code/prereq_steps/figures/f057.py`; the cell loads that file by its path so the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "import numpy as np" makes the library available under the short name `np`.
#
# **Predict first:** the cell prints the names of the figure functions it found. How many figures does the lesson show?

# %%
import importlib.util
import math
import random
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f057.py"
spec = importlib.util.spec_from_file_location("f057", script)
f057 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f057)

TMP = Path(tempfile.mkdtemp(prefix="pq057_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


def normal_cdf(x, mean=0.0, std=1.0):
    """The normal CDF, from the error function in Python's math module."""
    return 0.5 * (1 + math.erf((x - mean) / (std * math.sqrt(2))))


print([name for name, _ in f057.FIGURES])

# %% [markdown]
# **What to notice.** Twelve figure files. `show(f057._density_above_one, upper=0.25)` draws one of them with the numbers you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: a density height is not a probability
#
# The cell builds the flat density on `(0, upper)`, computes the probability of one interval as height times width, and draws the picture.
#
# **Say it aloud:** "the probability that X lies between a and b is the area under the density between a and b."
#
# **Predict first:** with `upper = 1/4`, what is the height? What is the probability of the interval from `1/16` to `3/16`? Can the height be above one? Can the probability?

# %%
upper = Fraction(1, 4)    # <- edit me: the right end of the support (0, upper)
a = Fraction(1, 16)       # <- edit me: left end of the interval, inside the support
b = Fraction(3, 16)       # <- edit me: right end of the interval, inside the support

height = 1 / upper
probability = height * (b - a)
print("height of the density:", height, "  above one?", height > 1)
print("width of the interval:", b - a)
print("probability = height * width =", probability)
print("total area:", height * upper)
show(f057._density_above_one, upper=float(upper), a=float(a), b=float(b))

# %% [markdown]
# **What to notice.** The height is `4` and the probability is `1/2`. The height is a rate, probability per unit of `x`. Try `upper = Fraction(1, 100)`: the height becomes 100 and the total area is still 1.

# %% [markdown]
# ## Step 2: probability as area, built from rectangles
#
# The density is `p(x) = x/2` on `(0, 2)`. The cell adds lower rectangles (left heights) and upper rectangles (right heights) between 1 and 2, exactly, for several numbers of pieces.
#
# **Say it aloud:** "the integral from one to two of x over two, d x": add height times width over thin strips.
#
# **Predict first:** with 2 rectangles, what are the lower sum and the upper sum? By what factor does the gap shrink when the number of rectangles doubles?

# %%
pieces_list = [1, 2, 4, 8, 16, 1000]   # <- edit me
lo, hi = Fraction(1), Fraction(2)
for pieces in pieces_list:
    width = (hi - lo) / pieces
    lower_sum = sum((lo + k * width) / 2 * width for k in range(pieces))
    upper_sum = sum((lo + (k + 1) * width) / 2 * width for k in range(pieces))
    print(f"{pieces:>5} rectangles: lower {float(lower_sum):.6f}  upper {float(upper_sum):.6f}  gap {upper_sum - lower_sum}")
print("exact:", hi * hi / 4 - lo * lo / 4)
show(f057._rectangles, pieces=(4, 16, 64))   # <- edit me: three numbers of rectangles to draw

# %% [markdown]
# **What to notice.** Lower `5/8`, upper `7/8` with two rectangles; the gap halves at each doubling and the sums close in on `3/4`. The exact value comes from the antiderivative `x²/4`.

# %% [markdown]
# ## Step 3: what a density height measures, seen in data
#
# The cell draws 200,000 values from the flat density on `(0, 1/4)` and estimates the density at one point from intervals of shrinking width.
#
# **Say it aloud:** "the density at x is the share of draws in a short interval around x, divided by the interval's width."
#
# **Predict first:** how many of the 200,000 draws will be exactly equal to `0.125`? What will `share / width` be near?

# %%
random.seed(57)
draws = [random.random() / 4 for _ in range(200_000)]
centre = 0.125                                  # <- edit me: a point inside (0, 0.25)
print("draws exactly equal to the centre:", sum(1 for x in draws if x == centre))
for width in [0.1, 0.05, 0.01, 0.002]:          # <- edit me
    count = sum(1 for x in draws if centre - width / 2 < x <= centre + width / 2)
    share = count / len(draws)
    print(f"width {width:<6} count {count:>6}  share {share:.5f}  share / width {share / width:.3f}")

# %% [markdown]
# **What to notice.** No draw equals the centre. The share shrinks with the width; the ratio stays near 4. Narrow intervals give noisier estimates because fewer draws land in them.

# %% [markdown]
# ## Step 4: the CDF is the area to the left; its slope is the density
#
# The cell evaluates the CDF `F(t) = t²/4` of the density `x/2`, computes an interval probability by subtraction, and compares the slope of the CDF with the density.
#
# **Say it aloud:** "F of t is the probability that X is at most t." "F prime of t equals p of t."
#
# **Predict first:** what is `F(1)`? What is `P(1/2 < X ≤ 3/2)`? What number does `(F(1 + h) − F(1))/h` approach as `h` shrinks?

# %%
def cdf(t):
    if t <= 0:
        return Fraction(0)
    if t >= 2:
        return Fraction(1)
    return Fraction(t) ** 2 / 4


t = Fraction(1)                                  # <- edit me: a threshold between 0 and 2
print("F(t) =", cdf(t))
print("P(1/2 < X <= 3/2) =", cdf(Fraction(3, 2)) - cdf(Fraction(1, 2)))
for h in [Fraction(1, 10), Fraction(1, 100), Fraction(1, 1000)]:
    print("h =", h, " slope of the CDF:", float((cdf(t + h) - cdf(t)) / h), "  density at t:", float(t / 2))
print("median:", math.sqrt(2), "  F(median) =", round(math.sqrt(2) ** 2 / 4, 12))
show(f057._density_and_cdf, t=float(t))

# %% [markdown]
# **What to notice.** The CDF's height at `t` is the hatched area; its slope at `t` is the density's height. Probabilities of intervals are differences of CDF values, never differences of density heights.

# %% [markdown]
# ## Step 5: the uniform law and its moments
#
# The cell computes the mean and variance of `Uniform(a, b)` from the closed formulas and from a weighted sum over thin strips, then compares with a sample.
#
# **Say it aloud:** "the expectation of g of X is the integral of g of x times p of x, d x."
#
# **Predict first:** for `Uniform(−1, 2)`, the mean, the second moment and the variance.

# %%
ua, ub = Fraction(-1), Fraction(2)               # <- edit me: the ends of the interval, ua < ub
print("formulas: mean", (ua + ub) / 2, " second moment", (ua * ua + ua * ub + ub * ub) / 3, " variance", (ub - ua) ** 2 / 12)
strips = 300
w = (ub - ua) / strips
h = 1 / (ub - ua)
m1 = sum((ua + (k + Fraction(1, 2)) * w) * h * w for k in range(strips))
m2 = sum((ua + (k + Fraction(1, 2)) * w) ** 2 * h * w for k in range(strips))
print("strips:   mean", m1, " second moment", float(m2))
rng = np.random.default_rng(57)
sample = rng.uniform(float(ua), float(ub), 100_000)
print("sample:   mean", round(float(sample.mean()), 4), " variance", round(float(sample.var()), 4))
print("share of U*U at or below 0.25, U uniform on (0, 1):", round(float(np.mean(rng.random(100_000) ** 2 <= 0.25)), 4))

# %% [markdown]
# **What to notice.** The variance depends only on the length `b − a`. The last line shows that the square of a uniform variable is not uniform: half of the squares are in the first quarter of `(0, 1)`.

# %% [markdown]
# ## Step 6: the exponential law has no memory
#
# The cell checks the normalisation as a limit, computes the first moments by the recurrence `I_m = (m/rate) I_(m−1)`, and tests the memoryless property on simulated waits. Then it draws the uniform, exponential and normal densities side by side.
#
# **Say it aloud:** "the probability that X exceeds s plus t, given that X exceeds s, equals e to the minus lambda t."
#
# **Predict first:** with rate 2, what are the mean and the variance? Is `P(X > 0.8 | X > 0.5)` larger than, smaller than, or equal to `P(X > 0.3)`?

# %%
rate = 2.0                                       # <- edit me: a positive rate
for R in [0.5, 1, 2, 5, 10]:
    print(f"area from 0 to {R:<4}: {1 - math.exp(-rate * R):.10f}")
moment = 1.0
for m in range(1, 3):
    moment = (m / rate) * moment
    print(f"E[X^{m}] = {moment}")
rng = np.random.default_rng(57)
waits = rng.exponential(1 / rate, 200_000)       # NumPy takes the scale, which is 1 / rate
later = waits[waits > 0.5]
print("P(X > 0.3):          simulated", round(float(np.mean(waits > 0.3)), 4), " model", round(math.exp(-rate * 0.3), 4))
print("P(X > 0.8 | X > 0.5): simulated", round(float(np.mean(later > 0.8)), 4), " model", round(math.exp(-rate * 0.3), 4))
show(f057._three_laws, rate=rate)

# %% [markdown]
# **What to notice.** The two probabilities agree: having waited 0.5 already does not change the chance of waiting 0.3 more. In the picture the exponential density starts at height `rate`; with rate 2 that is above one.

# %% [markdown]
# ## Step 7: an affine map stretches the support and divides the height
#
# The cell applies `Y = c·X + d` to `X ~ Uniform(−1, 2)`, prints the new support and height, and shows what the formula gives without the absolute value.
#
# **Say it aloud:** "p sub Y of y equals p sub X at the quantity y minus d over c, divided by the absolute value of c."
#
# **Predict first:** for `c = −2`, `d = 3`: the support of `Y`, its density height, its mean and its variance.

# %%
c, d = Fraction(-2), Fraction(3)                 # <- edit me: c must not be zero
ends = sorted([c * -1 + d, c * 2 + d])
print("support of Y:", ends[0], "to", ends[1])
print("height with |c|:", Fraction(1, 3) / abs(c), "   without the absolute value:", Fraction(1, 3) / c)
print("area:", Fraction(1, 3) / abs(c) * (ends[1] - ends[0]))
print("mean:", c * Fraction(1, 2) + d, "  variance:", c ** 2 * Fraction(3, 4))
show(f057._affine, c=float(c), d=float(d))

# %% [markdown]
# **What to notice.** Width times height is 1 before and after. A negative `c` flips the order of the endpoints; it cannot make a density negative, which is why the absolute value is there.

# %% [markdown]
# ## Step 8: the normal law
#
# The cell defines the normal density, checks by rectangles that its area is one, and computes the probability of lying within one, two and three standard deviations of the mean. Then it draws three normal curves with different standard deviations.
#
# **Say it aloud:** "phi of z equals e to the minus z squared over two, divided by the square root of two pi." "X equals mu plus sigma times Z."
#
# **Predict first:** for which standard deviations is the peak of the curve above height 1? Does the probability of lying within one standard deviation of the mean depend on the standard deviation?

# %%
def normal_density(x, mean=0.0, std=1.0):
    z = (x - mean) / std
    return math.exp(-z * z / 2) / (std * math.sqrt(2 * math.pi))


def area(lo, hi, mean=0.0, std=1.0, pieces=20_000):
    width = (hi - lo) / pieces
    return sum(normal_density(lo + (k + 0.5) * width, mean, std) * width for k in range(pieces))


stds = (1.0, 0.5, 0.2)                           # <- edit me: three standard deviations
for std in stds:
    print(f"std {std:<4} peak {normal_density(0, 0, std):.4f}  area {area(-10 * std, 10 * std, 0, std):.6f}  within one std {area(-std, std, 0, std):.4f}")
for k in [1, 2, 3]:
    print(f"P(-{k} < Z <= {k}) = {math.erf(k / math.sqrt(2)):.4f}")
show(f057._normal_scale, stds=stds)

# %% [markdown]
# **What to notice.** The peak is `0.3989 / std`: above one when `std < 0.3989`. The areas `0.6827`, `0.9545`, `0.9973` are the same for every normal law, because every normal law is the standard one shifted and stretched.

# %% [markdown]
# ## Step 9: Gaussian initialisation and `mean + std * noise`
#
# The cell draws standard normal noise once, turns it into initial weights with standard deviation `d_model ** -0.5`, and into a sample with a chosen mean and spread.
#
# **Say it aloud:** "z gets mu plus sigma times epsilon": standard noise, stretched by the standard deviation, shifted by the mean.
#
# **Predict first:** for `d_model = 512`, what standard deviation do the weights have? What are the sample mean and standard deviation of `1 + 2 * noise`?

# %%
d_model = 512                                    # <- edit me
mean, spread = 1.0, 2.0                          # <- edit me
rng = np.random.default_rng(57)
noise = rng.standard_normal(100_000)
std = d_model ** -0.5
weights = 0.0 + std * noise
print("std chosen:", round(std, 6), "  measured:", round(float(weights.std()), 6))
print("share within one std:", round(float(np.mean(np.abs(weights) < std)), 4), " model 0.6827")
print("peak density:", round(1 / (std * math.sqrt(2 * math.pi)), 3))
z = mean + spread * noise
print("mean + spread * noise: mean", round(float(z.mean()), 3), " std", round(float(z.std()), 3))
print("hand example:", (np.array([1.0, 0.0]) + np.array([2.0, 1.0]) * np.array([0.5, -1.0])).tolist())
show(f057._init_and_reparam, d_model=d_model, mean=mean, spread=spread)

# %% [markdown]
# **What to notice.** One generator of standard noise gives every normal law. The peak density of the weights is about 9: a height, not a probability. The hand example matches the main tutorial's `[2.0, -1.0]`. In the figure, the model probability within one standard deviation and the observed share are labelled separately; they need not equal each other.

# %% [markdown]
# ## Step 10: change of variables, checked by histogram
#
# The cell turns uniform draws into exponential draws with `y = −ln(1 − u)/rate` and compares the histogram of `y` with the predicted density, bin by bin.
#
# **Say it aloud:** "p sub Y of y equals p sub X at h of y, times the absolute value of h prime of y."
#
# **Predict first:** two strips of `u` have the same width 0.1, one near 0.15 and one near 0.85. Which one lands on the wider interval of `y`? Where will the histogram of `y` be taller?

# %%
rate = 2.0                                       # <- edit me
rng = np.random.default_rng(57)
u = rng.random(200_000)
y = -np.log(1 - u) / rate
edges = np.linspace(0.0, 4 / rate, 9)
counts, _ = np.histogram(y, bins=edges)
for k in range(8):
    left, right = float(edges[k]), float(edges[k + 1])
    height = counts[k] / len(y) / (right - left)
    model = (math.exp(-rate * left) - math.exp(-rate * right)) / (right - left)
    bracket = "]" if k == len(edges) - 2 else ")"   # np.histogram bins are [left, right), the last one [left, right]
    print(f"[{left:.2f}, {right:.2f}{bracket}  histogram height {height:.4f}  model average height {model:.4f}")
show(f057._change_of_variables, rate=rate)

# %% [markdown]
# **What to notice.** The two columns agree in every bin. In the middle panel the steep part of the map spreads a strip of probability 0.1 over a wide interval of `y`, so the histogram is low there.

# %% [markdown]
# ## Step 11: a many-to-one map needs every branch
#
# The cell squares draws from `Uniform(−1, 1)` and compares the histogram with the two-branch density `1/(2√y)` and with the one-branch result.
#
# **Say it aloud:** "F sub Y of y equals the probability that X lies between minus root y and root y."
#
# **Predict first:** what is `P(Y ≤ 1/4)`? If only the positive root is used, what total area does the resulting function have?

# %%
rng = np.random.default_rng(57)
x = rng.uniform(-1.0, 1.0, 200_000)
y = x ** 2
print("P(Y <= 1/4): simulated", round(float(np.mean(y <= 0.25)), 4), " model", math.sqrt(0.25))
edges = np.array([0.0, 0.01, 0.04, 0.09, 0.16, 0.25, 0.49, 1.0])
counts, _ = np.histogram(y, bins=edges)
for k in range(len(edges) - 1):
    left, right = float(edges[k]), float(edges[k + 1])
    both = (math.sqrt(right) - math.sqrt(left)) / (right - left)
    bracket = "]" if k == len(edges) - 2 else ")"   # np.histogram bins are [left, right), the last one [left, right]
    print(f"[{left:.2f}, {right:.2f}{bracket}  histogram {counts[k] / len(y) / (right - left):7.4f}  two branches {both:7.4f}  one branch {both / 2:7.4f}")
show(f057._two_branches, level=0.36)             # <- edit me: the lower edge of the strip of y, between 0 and 0.85

# %% [markdown]
# **What to notice.** The histogram follows the two-branch column. The one-branch column is half as high everywhere, so its area is `1/2`: the normalisation check exposes the lost branch.

# %% [markdown]
# ## Step 12: an atom plus a density
#
# The cell simulates the mixture "zero with probability `w`, otherwise uniform on `(0, 1)`", counts exact zeros, and compares two versions of an expectation. Then it applies `relu` to normal noise.
#
# **Say it aloud:** "the probability that Z equals zero is the jump of the CDF at zero."
#
# **Predict first:** with `w = 1/3`, what share of draws is exactly 0? Exactly 0.5? After `relu`, what share of standard normal inputs becomes exactly 0?

# %%
w = Fraction(1, 3)                               # <- edit me: the mass of the atom, between 0 and 1
random.seed(57)
mix = [0.0 if random.random() < float(w) else random.random() for _ in range(300_000)]
print("share exactly 0:", round(sum(1 for v in mix if v == 0.0) / len(mix), 4), "  share exactly 0.5:", sum(1 for v in mix if v == 0.5) / len(mix))
print("E[Z^2 + 1]: with the atom", w + (1 - w) * Fraction(4, 3), "  density part only", (1 - w) * Fraction(4, 3),
      "  simulated", round(sum(v * v + 1 for v in mix) / len(mix), 4))
relu = np.maximum(np.random.default_rng(57).standard_normal(400_000), 0.0)
print("relu of normal noise: share exactly 0:", round(float(np.mean(relu == 0.0)), 4), "  mean:", round(float(relu.mean()), 4))
show(f057._atom_cdf, w=float(w))

# %% [markdown]
# **What to notice.** Exact zeros occur with probability `w`; exact halves never occur. The density part has area `1 − w`, so an expectation computed from it alone is short by the atom's contribution. `relu` creates an atom of mass one half from an input that had none.

# %% [markdown]
# ## Step 13: area one, mean infinite
#
# The cell draws from the density `1/(1 + x)²` by the inverse-CDF formula `u/(1 − u)` and prints sample means for several seeds, beside means of exponential draws.
#
# **Say it aloud:** "the mean integral diverges to plus infinity."
#
# **Predict first:** will the five sample means of 10,000 heavy-tailed draws agree to within ten percent? Will the five exponential means?

# %%
seeds = 5                                        # <- edit me
n = 10_000                                       # <- edit me
for seed in range(seeds):
    uu = np.random.default_rng(seed).random(n)
    heavy = uu / (1 - uu)
    light = np.random.default_rng(seed).exponential(1.0, n)
    print(f"seed {seed}: heavy mean {heavy.mean():9.3f}  heavy median {np.median(heavy):.3f}  exponential mean {light.mean():.3f}")
show(f057._heavy_tail, seeds=8, n=100_000)

# %% [markdown]
# **What to notice.** The heavy-tailed means differ by large factors between seeds; the medians are all near 1. The exponential means agree. A finite sample average does not establish whether the model mean is finite. Running means over several seeds reveal instability at the observed sample sizes; the lesson's divergent tail integral establishes the infinite population mean. Capping the model above every observed value would preserve all these observations while giving a finite mean.

# %% [markdown]
# ## Step 14: sigmoid of Gaussian noise
#
# The cell passes normal noise of scale `s` through `sigmoid(x) = 1/(1 + exp(−x))` and reports the share of outputs within 0.05 of 0 or 1, then draws histograms against the density predicted by the change-of-variables rule.
#
# **Say it aloud:** "p sub Y of y equals phi of the log-odds of y over s, divided by s times y times one minus y."
#
# **Predict first:** for which scales does the histogram have a peak at 1/2, and for which a dip? The lesson's derivation says the change happens at `s = √2`.

# %%
scales = (0.5, 1.0, 2.0, 4.0)                    # <- edit me: four positive scales
noise = np.random.default_rng(57).standard_normal(400_000)
for s in scales:
    out = 1 / (1 + np.exp(-s * noise))
    print(f"s = {s:<4} density at 1/2 (formula) {4 / (s * math.sqrt(2 * math.pi)):.3f}  share beyond 0.05 or 0.95: {float(np.mean((out < 0.05) | (out > 0.95))):.3f}")
show(f057._sigmoid_of_gaussian, scales=scales)

# %% [markdown]
# **What to notice.** Below `√2 ≈ 1.414` there is one peak at 1/2; above it the outputs pile up near 0 and 1, where the sigmoid's slope is almost zero. Try `scales = (1.2, 1.4, 1.5, 1.7)` to watch the change happen.

# %% [markdown]
# ## Step 15: your own transformation
#
# The cell applies `y = u ** k` to uniform draws and plots the histogram of `y` against the density the monotone rule predicts. The inverse is `u = y ** (1/k)`, its derivative is `(1/k) y ** (1/k − 1)`, and the uniform density is 1, so the prediction is `p_Y(y) = (1/k) y ** (1/k − 1)` on `(0, 1)`.
#
# **Say it aloud:** "y equals u to the power k; the density of Y is one over k, times y to the power one over k minus one."
#
# **Predict first:** for `k = 3`, is the density of `Y` larger near 0 or near 1? For `k = 1/2`?

# %%
k = 3.0                                          # <- edit me: a positive power; try 0.5, 2, 3
rng = np.random.default_rng(57)
y = rng.random(200_000) ** k
grid = np.linspace(0.01, 1.0, 300)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.hist(y, bins=40, range=(0, 1), density=True, color="#0072B2", alpha=0.55, edgecolor="black", label="histogram of u ** k")
ax.plot(grid, (1 / k) * grid ** (1 / k - 1), color="#D55E00", linestyle="--", linewidth=2.5, label="predicted density")
ax.set_ylim(0, 6)
ax.set_xlabel("y")
ax.set_ylabel("density (histogram height)")
ax.set_title(f"Y = U ** {k:g}: histogram against the change-of-variables prediction")
ax.legend()
plt.show()
print("P(Y <= 1/8): simulated", round(float(np.mean(y <= 0.125)), 4), " model", round(0.125 ** (1 / k), 4))

# %% [markdown]
# **What to notice.** For `k > 1` the map squeezes values toward 0, so the density is high there; for `k < 1` it pushes them toward 1. The model probability `P(Y ≤ t) = t ** (1/k)` comes from the event `U ≤ t ** (1/k)`.

# %% [markdown]
# ## Try it 1
#
# `X` has density `p(x) = 3x²` on `(0, 1)`. Find `P(1/2 < X ≤ 1)`, the median, and the density at `0.9`. Work it on paper, then run the answer cell.

# %%
F = lambda t: Fraction(t) ** 3
print("P(1/2 < X <= 1) =", F(1) - F(Fraction(1, 2)))
print("median:", round(0.5 ** (1 / 3), 4))
print("density at 0.9:", round(3 * 0.9 ** 2, 2))
assert F(1) - F(Fraction(1, 2)) == Fraction(7, 8)

# %% [markdown]
# **Worked answer.** The CDF is `t³`. `1 − 1/8 = 7/8`. The median solves `m³ = 1/2`, so `m ≈ 0.7937`. The density at 0.9 is `2.43`: above one, and valid, because it is a height.

# %% [markdown]
# ## Try it 2
#
# A wait is exponential with rate 3 per minute. Find the mean, `P(X > 1/3)`, the median, and `P(X > 1 | X > 2/3)`.

# %%
lam = 3.0
print("mean:", round(1 / lam, 4), "minute")
print("P(X > 1/3):", round(math.exp(-lam / 3), 4))
print("median:", round(math.log(2) / lam, 4))
print("P(X > 1 | X > 2/3):", round(math.exp(-lam * 1) / math.exp(-lam * 2 / 3), 4))
assert abs(math.exp(-lam * 1) / math.exp(-lam * 2 / 3) - math.exp(-1)) < 1e-12

# %% [markdown]
# **Worked answer.** Mean `1/3` minute. `exp(−1) ≈ 0.3679`. Median `(ln 2)/3 ≈ 0.2310`. By the memoryless property the conditional probability equals `P(X > 1/3)`, again `0.3679`.

# %% [markdown]
# ## Try it 3
#
# `X` is uniform on `(0, 1)` and `Y = 2X`. A student writes `p_Y(y) = p_X(y/2) = 1` on `(0, 2)`. Find the area under the student's function, then the correct density.

# %%
student_area = 1 * (2 - 0)
correct_height = Fraction(1) / abs(Fraction(2))
print("area under the student's function:", student_area)
print("correct height:", correct_height, "  area:", correct_height * 2)
assert correct_height * 2 == 1

# %% [markdown]
# **Worked answer.** The student's function has area 2, so it is not a density. The factor `|h′(y)| = 1/2` is missing. The correct density is `1/2` on `(0, 2)`.

# %% [markdown]
# ## Try it 4
#
# Write a sampler for the density `2x` on `(0, 1)` from uniform draws, and check the share of draws in `(0.6, 0.8]`.

# %%
rng = np.random.default_rng(57)
xs = np.sqrt(rng.random(200_000))
share = float(np.mean((xs > 0.6) & (xs <= 0.8)))
print("share in (0.6, 0.8]:", round(share, 4), "  model 0.8^2 - 0.6^2 =", round(0.8 ** 2 - 0.6 ** 2, 4))
print("sample mean:", round(float(xs.mean()), 4), "  model 2/3")
assert abs(share - 0.28) < 0.01

# %% [markdown]
# **Worked answer.** The CDF is `x²`, so `X = √U`. The interval's probability is `0.64 − 0.36 = 0.28`.

# %% [markdown]
# ## Try it 5
#
# For a dense layer `y = Wx`, `fan_in` counts inputs and `fan_out` counts outputs. The matrix shape is `(fan_out, fan_in)`. A `512 × 512` weight matrix therefore has `fan_in + fan_out = 512 + 512 = 1024`. It is filled from `Uniform(−a, a)` with `a = √(6/1024)`. Find the standard deviation of a weight. A normal initialisation has the same standard deviation: what share of its weights lies outside `(−a, a)`?

# %%
bound = math.sqrt(6 / 1024)
sd = bound / math.sqrt(3)
outside = 1 - math.erf(math.sqrt(3) / math.sqrt(2))
print("a =", round(bound, 6), "  std =", round(sd, 6), "  1/sqrt(512) =", round(512 ** -0.5, 6))
print("normal share outside (-a, a):", round(outside, 4))
assert abs(sd - 512 ** -0.5) < 1e-12

# %% [markdown]
# **Worked answer.** The variance of `Uniform(−a, a)` is `a²/3 = 2/1024`, so the standard deviation is `1/√512 ≈ 0.0442`. The bound is `√3` standard deviations out, and a normal law puts about `8.3` percent of its probability beyond that.

# %% [markdown]
# ## Clean up
#
# The cell removes the temporary folder that held the pictures.
#
# **Say it aloud:** "remove the tree at TMP."
#
# **Predict first:** after this cell, does the folder still exist?

# %%
shutil.rmtree(TMP)
print("temporary folder removed:", not TMP.exists())

# %% [markdown]
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/06_probability/057_continuous_laws_densities_and_transformations.md) and work its "More practice, fully worked" section on paper.
