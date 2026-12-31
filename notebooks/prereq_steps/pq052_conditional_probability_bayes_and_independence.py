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
# # Prereq 052 workbench: conditional probability, Bayes and independence
#
# Companion to [lesson 052](../../prereq/lessons/06_probability/052_conditional_probability_bayes_and_independence.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the condition on a die, the numbers of red and blue tokens, the toy corpus and the sentence to score, the counts of the inspection table, the rates of the rule, the cells of a 2 by 2 table, the pass rates of the two lines, and the seed and size of each simulation. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `Fraction` is exact arithmetic; `permutations` and `product` list ordered draws; `random` is the pseudo-random generator. The lesson's figures are drawn by `code/prereq_steps/figures/f052.py`; the cell loads that file by its path so the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "from fractions import Fraction" makes the name `Fraction` available.
#
# **Predict first:** the cell prints the names of the figure functions it found. How many figures does the lesson show?

# %%
import importlib.util
import math
import random
import shutil
import tempfile
from fractions import Fraction
from itertools import combinations, permutations, product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f052.py"
spec = importlib.util.spec_from_file_location("f052", script)
f052 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f052)

TMP = Path(tempfile.mkdtemp(prefix="pq052_"))
HELPERS = {"_label", "_blank", "_mosaic"}


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


print(sorted(name.strip("_") for name in dir(f052) if name.startswith("_") and not name.startswith("__") and name not in HELPERS))

# %% [markdown]
# **What to notice.** Eight figure functions. `show(f052._restrict_renormalise, kept=(4, 5, 6))` draws one of them with the numbers you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: conditioning is "restrict, then renormalise"
#
# The cell keeps the die faces in the condition B, divides their weights by the kept total, and adds the new weights on the even faces.
#
# **Say it aloud:** "P of A given B is the weight of A and B together, divided by the weight of B."
#
# **Predict first:** with B = {4, 5, 6}, what are the three new weights, and what is P(even | B)? Then predict the answer for B = {1, 2, 3, 4, 5}.

# %%
kept = (4, 5, 6)   # <- edit me: the faces in the condition B (at least one face)

weight = {face: Fraction(1, 6) for face in range(1, 7)}
p_b = sum(weight[face] for face in kept)
new_weight = {face: (weight[face] / p_b if face in kept else Fraction(0)) for face in weight}
print("P(B) =", p_b)
print("new weights:", {face: str(w) for face, w in new_weight.items()}, " total:", sum(new_weight.values()))
print("P(even | B) =", sum(w for face, w in new_weight.items() if face % 2 == 0), "  P(even) =", Fraction(1, 2))
show(f052._restrict_renormalise, kept=kept)

# %% [markdown]
# **What to notice.** For B = {4, 5, 6}: the kept total is `1/2`, each kept face goes from `1/6` to `1/3`, and `P(even | B) = 2/3`. The kept faces keep equal weights; conditioning only removes faces and rescales the rest by one factor.

# %% [markdown]
# ## Step 2: the direction of the bar
#
# The cell defines `conditional(A, B)` on the 36 dice pairs, with a refusal when the condition is empty, and evaluates both directions for two events.
#
# **Say it aloud:** "among the pairs with a six, the share with a high sum" and "among the pairs with a high sum, the share with a six".
#
# **Predict first:** with a threshold of 10, which is larger: P(high sum | a six) or P(a six | high sum)?

# %%
threshold = 10   # <- edit me: 2 to 12

dice = [(i, j) for i in range(1, 7) for j in range(1, 7)]


def conditional(A, B):
    """P(A | B) on equally weighted outcomes: count inside B."""
    if len(B) == 0:
        raise ValueError("the condition has probability 0, so the conditional probability is undefined")
    return Fraction(len([w for w in B if w in A]), len(B))


six = [w for w in dice if 6 in w]
high = [w for w in dice if sum(w) >= threshold]
print("P(high sum | a six) =", conditional(high, six))
print("P(a six | high sum) =", conditional(six, high))
try:
    conditional(six, [w for w in dice if sum(w) >= 13])
except ValueError as error:
    print("sum at least 13 ->", type(error).__name__ + ":", error)
show(f052._two_conditions, threshold=threshold)

# %% [markdown]
# **What to notice.** `5/11` against `5/6`: the same five cells in the numerator, different retained groups in the denominator. Conditioning on an impossible event raises an error; it does not return 0.

# %% [markdown]
# ## Step 3: the product rule and the chain rule, by listing draws
#
# The cell lists every ordered draw of three different tokens, restricts step by step, and multiplies the ratios of neighbouring counts.
#
# **Say it aloud:** "P of red, red, red equals P of red first, times P of red second given red first, times P of red third given the first two red."
#
# **Predict first:** with 3 red and 2 blue, write the three factors and their product.

# %%
red, blue = 3, 2   # <- edit me: at least 3 red and 1 blue for this cell

tokens = [f"r{k}" for k in range(1, red + 1)] + [f"b{k}" for k in range(1, blue + 1)]
triples = list(permutations(tokens, 3))
red1 = [d for d in triples if d[0][0] == "r"]
red12 = [d for d in red1 if d[1][0] == "r"]
red123 = [d for d in red12 if d[2][0] == "r"]
print("counts kept:", len(triples), "->", len(red1), "->", len(red12), "->", len(red123))
factors = [Fraction(len(red1), len(triples)), Fraction(len(red12), len(red1)), Fraction(len(red123), len(red12))]
print("factors:", [str(f) for f in factors], " product:", factors[0] * factors[1] * factors[2])
print("direct count:", Fraction(len(red123), len(triples)))
show(f052._token_tree, red=red, blue=blue)

# %% [markdown]
# **What to notice.** `60 -> 36 -> 18 -> 6` gives the factors `3/5, 1/2, 1/3` and the product `1/10`, equal to the direct count `6/60`. Each factor's denominator is the previous factor's numerator, so the middle counts cancel. The tree shows the first two draws.

# %% [markdown]
# ## Step 4: the chain rule on the toy language
#
# The cell builds every row of the three conditional tables of the three-token language from the corpus counts (one row per context) and multiplies along one sentence.
#
# **Say it aloud:** "the probability of a sentence is the product, over its positions, of the probability of that token given all the tokens before it."
#
# **Predict first:** for `la di da`, write the three factors as counts over counts.

# %%
corpus = {   # <- edit me: change a count, or add a three-token sentence
    ("la", "di", "da"): 8,
    ("la", "la", "la"): 4,
    ("la", "di", "di"): 2,
    ("di", "da", "da"): 3,
    ("di", "di", "da"): 3,
    ("da", "la", "di"): 4,
}
sentence = ("la", "di", "da")   # <- edit me
vocabulary = ["la", "di", "da"]
total = sum(corpus.values())


def count(prefix):
    return sum(n for s, n in corpus.items() if s[:len(prefix)] == prefix)


def table(prefix):
    seen = count(prefix)
    return None if seen == 0 else {token: Fraction(count(prefix + (token,)), seen) for token in vocabulary}


for prefix in [()] + [(a,) for a in vocabulary] + [(a, b) for a in vocabulary for b in vocabulary]:
    row = table(prefix)
    name = " ".join(prefix) or "(start)"
    print(f"after {name:<7}:", "undefined (prefix has probability 0)" if row is None else {t: str(p) for t, p in row.items()})

probability = Fraction(1)
for position in range(3):
    row = table(sentence[:position])
    if row is None:
        probability = Fraction(0)
        print("the prefix", sentence[:position], "has probability 0: stop, the sentence has probability 0")
        break
    probability = probability * row[sentence[position]]
    print(f"factor {position + 1}: {row[sentence[position]]}  running product {probability}")
print("chain rule:", probability, "  direct count:", Fraction(corpus.get(sentence, 0), total))
show(f052._toy_language_tree)

# %% [markdown]
# **What to notice.** Thirteen rows, one per context: one for the start (table 1), three for one-token contexts (table 2), nine for two-token contexts (table 3), four of those nine undefined. The factors `7/12, 5/7, 4/5` multiply to `1/3`, the same as `8/24`. The picture is drawn for the lesson's corpus; if you edit the corpus the printed tables change and the picture does not. Try `sentence = ("da", "da", "da")`.

# %% [markdown]
# ## Step 5: generate sentences one token at a time
#
# The cell draws the first token from table 1, the second from the row for that token, the third from the row for those two, and counts the sentences produced.
#
# **Say it aloud:** "draw each token from the conditional table for the context so far."
#
# **Predict first:** how many different sentences can appear? About what share will be `la di da`?

# %%
seed = 4         # <- edit me
samples = 12000  # <- edit me

rng = random.Random(seed)
seen = {}
for sample in range(samples):
    context = ()
    for position in range(3):
        row = table(context)
        token = rng.choices(vocabulary, weights=[float(row[t]) for t in vocabulary])[0]
        context = context + (token,)
    seen[context] = seen.get(context, 0) + 1
for s in sorted(seen, key=lambda s: -seen[s]):
    p = float(Fraction(corpus[s], total))
    yardstick = math.sqrt(p * (1 - p) / samples)
    print(" ".join(s), f" frequency {seen[s] / samples:.4f}  model {p:.4f}  error in yardsticks {(seen[s] / samples - p) / yardstick:+.2f}")

# %% [markdown]
# **What to notice.** Only the corpus sentences appear, each with a frequency within about one yardstick of its chain-rule probability. A context of probability 0 is never reached, so its undefined table is never needed. This loop, with a network in place of `table`, is how a language model writes text.

# %% [markdown]
# ## Step 6: total probability
#
# The cell computes the probability that the second token drawn is red as a weighted sum over the colour of the first, and compares it with the unweighted average.
#
# **Say it aloud:** "P of A is the sum over the cases of P of A given the case times P of the case."
#
# **Predict first:** with 3 red and 2 blue, what is P(second red)? Is it the same as P(first red)?

# %%
n = red + blue
cells = {"first red": Fraction(red, n), "first blue": Fraction(blue, n)}
given = {"first red": Fraction(red - 1, n - 1), "first blue": Fraction(red, n - 1)}
pieces = {cell: given[cell] * cells[cell] for cell in cells}
print("pieces:", {cell: str(piece) for cell, piece in pieces.items()})
print("P(second red) =", sum(pieces.values()), "  P(first red) =", cells["first red"])
print("unweighted average of the two conditionals:", sum(given.values()) / 2)

# %% [markdown]
# **What to notice.** `3/10 + 3/10 = 3/5`, equal to the probability for the first draw, although the draws are dependent. Here the unweighted average `5/8` differs from the correct value `3/5`. Unequal case probabilities mean that equal weighting is not generally valid, although it gives the same answer when the conditional probabilities are equal.

# %% [markdown]
# ## Step 7: Bayes' rule from a count table
#
# The cell reads the inspection table across (condition on the item's state) and down (condition on the flag), then repeats the calculation with the formula.
#
# **Say it aloud:** "P of defective given flagged is the flagged defective count over the flagged count."
#
# **Predict first:** with 18, 2, 99 and 1881, what share of flagged items are defective? What happens if the sound items were 198 instead of 1980 (cells 10 and 188)?

# %%
defective_flagged, defective_missed = 18, 2   # <- edit me
sound_flagged, sound_passed = 99, 1881        # <- edit me

population = defective_flagged + defective_missed + sound_flagged + sound_passed
defective = defective_flagged + defective_missed
flagged = defective_flagged + sound_flagged
prior = Fraction(defective, population)
hit = Fraction(defective_flagged, defective)
false_alarm = Fraction(sound_flagged, population - defective)
print("base rate P(D) =", prior, "  P(F | D) =", hit, "  P(F | not D) =", false_alarm)
print("P(D | F) by counting:", Fraction(defective_flagged, flagged))
print("P(D | F) by the formula:", hit * prior / (hit * prior + false_alarm * (1 - prior)))
print("P(D | not F) =", Fraction(defective_missed, population - flagged))
show(f052._base_rate_grid, defective_flagged=defective_flagged, defective_missed=defective_missed,
     sound_flagged=sound_flagged, sound_passed=sound_passed)

# %% [markdown]
# **What to notice.** `18/117 = 2/13` both ways: the formula is the table with every count divided by the population. Most flags are false alarms because sound items are so numerous. With the smaller sound population (10 and 188) the posterior becomes `18/28 = 9/14`.

# %% [markdown]
# ## Step 8: check the inspection model by simulation
#
# The cell simulates items one at a time: first the state, then the flag given the state. It compares the share of flagged items that are defective with the model's posterior.
#
# **Say it aloud:** "a conditional frequency is a frequency inside the retained group, so its N is the number of flagged items."
#
# **Predict first:** with 200,000 items, about how many are flagged? How large is one yardstick for the conditional frequency?

# %%
sim_seed = 2052     # <- edit me
sim_items = 200000  # <- edit me

sim = random.Random(sim_seed)
n_flagged = n_both = 0
for item in range(sim_items):
    is_defective = sim.random() < float(prior)
    is_flagged = sim.random() < float(hit if is_defective else false_alarm)
    n_flagged += is_flagged
    n_both += is_defective and is_flagged
posterior = float(hit * prior / (hit * prior + false_alarm * (1 - prior)))
yardstick = math.sqrt(posterior * (1 - posterior) / n_flagged)
print("flagged:", n_flagged, " flagged and defective:", n_both)
print(f"frequency {n_both / n_flagged:.5f}  model {posterior:.5f}  error in yardsticks {(n_both / n_flagged - posterior) / yardstick:+.2f}")

# %% [markdown]
# **What to notice.** With the lesson's seed this is the lesson's record: 11,796 items flagged, 1,738 of them defective, a conditional frequency `1.96` yardsticks below `2/13`. Such a miss can occur under the model. Change the seed several times and record the errors, including any outside -2 to 2. A chosen cutoff is a reason to check the implementation and run more independent trials; one large miss does not prove that the simulator uses a different model.

# %% [markdown]
# ## Step 9: a plot you can change — the posterior against the base rate
#
# The cell plots `P(D | F)` against the base rate for one detection rate and several false-alarm rates.
#
# **Say it aloud:** "the posterior is one half where the two joint weights are equal: hit rate times b equals false-alarm rate times one minus b."
#
# **Predict first:** for a hit rate of 9/10 and a false-alarm rate of 1/20, at which base rate is the posterior one half? What about a false-alarm rate of 1/100?

# %%
plot_hit = 0.9                           # <- edit me
plot_false_alarms = [0.2, 0.05, 0.01]    # <- edit me

base = np.logspace(-4, 0, 300)
fig, ax = plt.subplots(figsize=(8, 4.6))
for rate, style in zip(plot_false_alarms, ["-", "--", "-.", ":"]):
    ax.plot(base, plot_hit * base / (plot_hit * base + rate * (1 - base)), linestyle=style,
            label=f"false-alarm rate {rate}")
    print(f"false-alarm rate {rate}: posterior is 1/2 at base rate {rate / (plot_hit + rate):.4f}")
ax.axhline(0.5, color="grey", linewidth=0.8)
ax.set_xscale("log")
ax.set_xlabel("base rate P(D) (log scale)")
ax.set_ylabel("posterior P(D | F)")
ax.set_title(f"Posterior against base rate, detection rate {plot_hit}")
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** With a false-alarm rate of `0.05` the curve crosses one half at `0.05/0.95 = 1/19 ≈ 0.0526`. A lower false-alarm rate moves the whole curve to the left: the rarer the false alarms, the rarer the condition can be before most flags are wrong.

# %% [markdown]
# ## Step 10: test independence on a table, then break it
#
# The cell computes `P(A)`, `P(B)` and `P(A and B)` from four counts and compares the product with the intersection.
#
# **Say it aloud:** "A and B are independent when P of A and B equals P of A times P of B."
#
# **Predict first:** counts 1, 3, 2, 6 are independent. Move one item from the last cell to the first (2, 3, 2, 5): still independent?

# %%
a_b, a_notb, nota_b, nota_notb = 1, 3, 2, 6   # <- edit me: try 2, 3, 2, 5

n_items = a_b + a_notb + nota_b + nota_notb
p_a = Fraction(a_b + a_notb, n_items)
p_bb = Fraction(a_b + nota_b, n_items)
p_ab = Fraction(a_b, n_items)
print("P(A) =", p_a, " P(B) =", p_bb, " P(A)P(B) =", p_a * p_bb, " P(A and B) =", p_ab, " independent:", p_ab == p_a * p_bb)
print("P(A | B) =", Fraction(a_b, a_b + nota_b), "  P(A | not B) =", Fraction(a_notb, a_notb + nota_notb))
show(f052._independence_tables)

# %% [markdown]
# **What to notice.** As built, `P(A | B) = P(A | not B) = 1/3`: the hatched height is level, and the product equals the intersection. After moving one item the heights are `1/2` and `3/8` and the test fails. The picture shows both tables.

# %% [markdown]
# ## Step 11: pairwise independent, not mutually independent
#
# The cell checks every subcollection of the three two-bit events.
#
# **Say it aloud:** "mutual independence needs the product rule for every subcollection of two or more events."
#
# **Predict first:** how many subcollections must be checked for three events? Which one fails?

# %%
bits = ["00", "01", "10", "11"]
events = {"A": {w for w in bits if w[0] == "1"}, "B": {w for w in bits if w[1] == "1"}, "C": {w for w in bits if w[0] != w[1]}}
for size in (2, 3):
    for names in combinations(sorted(events), size):
        both = set(bits)
        prod = Fraction(1)
        for name in names:
            both &= events[name]
            prod *= Fraction(len(events[name]), 4)
        print(names, " P(intersection) =", Fraction(len(both), 4), " product =", prod, " factorizes:", Fraction(len(both), 4) == prod)

# %% [markdown]
# **What to notice.** Four checks (`2^3 - 3 - 1`). The three pairs pass; the triple fails, `0` against `1/8`. Any two of the events determine the third.

# %% [markdown]
# ## Step 12: conditional independence and mixing
#
# The cell builds the two-line model from its pass rates and tests independence of the two checks inside each line and in the mixture.
#
# **Say it aloud:** "A and B are independent given the line, and dependent when the lines are mixed."
#
# **Predict first:** with pass rates 1/5 and 4/5, what is P(both pass) in the mixture? What if both lines have the rate 1/2?

# %%
rate_1, rate_2 = Fraction(1, 5), Fraction(4, 5)   # <- edit me

half = Fraction(1, 2)
p_pass = half * rate_1 + half * rate_2
p_both = half * rate_1 ** 2 + half * rate_2 ** 2
print("inside line 1: P(A and B) =", rate_1 ** 2, "= P(A)P(B):", rate_1 * rate_1)
print("inside line 2: P(A and B) =", rate_2 ** 2, "= P(A)P(B):", rate_2 * rate_2)
print("mixed: P(A) = P(B) =", p_pass, " product =", p_pass ** 2, " P(A and B) =", p_both, " independent:", p_both == p_pass ** 2)
print("P(B | A) =", p_both / p_pass, "  P(line 2 | A) =", half * rate_2 / p_pass)
show(f052._mixture, rate_1=rate_1, rate_2=rate_2)

# %% [markdown]
# **What to notice.** `17/50` against `1/4`: dependent in the mixture. A pass on the first check is evidence for line 2 (`4/5`), and line 2 makes the second check likely, so `P(B | A) = 17/25`. If the two rates are equal, the lines are indistinguishable and the mixture is independent too.

# %% [markdown]
# ## Try it 1
#
# Two dice. A is "the sum is at least 9", B is "the first die shows 5". Find `P(A | B)`, `P(B | A)` and decide whether A and B are independent.

# %%
A = [w for w in dice if sum(w) >= 9]
B = [w for w in dice if w[0] == 5]
both = [w for w in A if w in B]
print("P(A | B) =", conditional(A, B), "  P(B | A) =", conditional(B, A))
print("P(A)P(B) =", Fraction(len(A), 36) * Fraction(len(B), 36), "  P(A and B) =", Fraction(len(both), 36))
assert conditional(A, B) == Fraction(1, 2) and conditional(B, A) == Fraction(3, 10)

# %% [markdown]
# **Worked answer.** B has 6 pairs, 3 of them with a sum of at least 9: `1/2`. A has `4 + 3 + 2 + 1 = 10` pairs, 3 with a first die of 5: `3/10`. The product `5/108` differs from the intersection `1/12 = 9/108`: not independent.

# %% [markdown]
# ## Try it 2
#
# A filter flags 9/10 of unwanted messages and 1/20 of wanted ones. Of 1,000 messages, 200 are unwanted. Among flagged messages, what share are unwanted?

# %%
unwanted, wanted = 200, 800
u_flag = unwanted * 9 // 10
w_flag = wanted // 20
print("flagged:", u_flag, "+", w_flag, "=", u_flag + w_flag, "  P(unwanted | flagged) =", Fraction(u_flag, u_flag + w_flag))
assert Fraction(u_flag, u_flag + w_flag) == Fraction(9, 11)

# %% [markdown]
# **Worked answer.** 180 unwanted and 40 wanted messages are flagged, 220 in all, so the share is `180/220 = 9/11`. The same rule gave `2/13` when the base rate was `1/100`.

# %% [markdown]
# ## Try it 3
#
# A deck has 52 cards, 4 of them aces. Two cards are drawn without replacement. Find the probability of two aces, and find what "4/52 times 4/52" computes instead.

# %%
without = Fraction(4, 52) * Fraction(3, 51)
with_replacement = Fraction(4, 52) * Fraction(4, 52)
print("without replacement:", without, "  with replacement:", with_replacement)
assert without == Fraction(1, 221) and with_replacement == Fraction(1, 169)

# %% [markdown]
# **Worked answer.** The second factor must be conditioned on the first: `4/52 × 3/51 = 1/221`. The product `4/52 × 4/52 = 1/169` is right only when the first card is put back, which makes the draws independent.

# %% [markdown]
# ## Try it 4
#
# Three machines make 1/2, 3/10 and 1/5 of the output, with defect rates 1/100, 1/50 and 1/20. A defective item is found. Find the posterior probability of each machine.

# %%
priors = [Fraction(1, 2), Fraction(3, 10), Fraction(1, 5)]
rates = [Fraction(1, 100), Fraction(1, 50), Fraction(1, 20)]
joint = [r * p for r, p in zip(rates, priors)]
evidence = sum(joint)
print("joint:", [str(j) for j in joint], " evidence:", evidence, " posteriors:", [str(j / evidence) for j in joint])
assert [j / evidence for j in joint] == [Fraction(5, 21), Fraction(2, 7), Fraction(10, 21)]

# %% [markdown]
# **Worked answer.** Joint weights `1/200, 3/500, 1/100`, which are `5, 6, 10` thousandths; evidence `21/1000`; posteriors `5/21, 2/7, 10/21`. The smallest machine is the most probable source because its defect rate is the highest.

# %% [markdown]
# ## Try it 5
#
# Build the bigram table of a text and find the probability, given the first character, of the remaining characters of a prefix of the specified length. No stopping event is included. Predict the factors before running.

# %%
text = "hello hell"   # <- edit me
word = "hello"        # <- edit me: its characters must occur in the text

chars = sorted(set(text))
pair_counts = {a: {b: 0 for b in chars} for a in chars}
for i in range(len(text) - 1):
    pair_counts[text[i]][text[i + 1]] += 1
p_word = Fraction(1)
for previous, current in zip(word, word[1:]):
    row_total = sum(pair_counts[previous].values())
    if row_total == 0:
        print(f"no observations after {previous!r}: the factor is undefined")
        p_word = None
        break
    factor = Fraction(pair_counts[previous][current], row_total)
    p_word = p_word * factor
    print(f"P({current!r} | {previous!r}) = {factor}  running product {p_word}")
print("P(rest of the word | first character) =", p_word)

# %% [markdown]
# **Worked answer.** For `hello`: `1 × 1 × 2/3 × 1/3 = 2/9`. Each factor is conditioned on the previous character only; that is the bigram model's conditional independence assumption. The result is conditional on the first character `h` and scores a prefix of five characters, with no stopping event. Prefixes can overlap: `hello` extends `hell`, so their scores are not probabilities of disjoint completed words and need not sum to one.
#
# Try `word = "hole"`. The transition `h` to `o` has probability zero, so the whole prefix has probability zero. The later bigram rows for `o` and `l` still exist because each has positive outgoing counts in this corpus. Multiplying their entries keeps the product zero; it does not define conditional probabilities given the impossible full prefix `ho`. A row with no outgoing observations is a different issue, which the code detects with `row_total == 0`.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/06_probability/052_conditional_probability_bayes_and_independence.md) and work its "More practice, fully worked" section on paper.
