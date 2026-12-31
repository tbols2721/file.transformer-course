# ML03 Features, train-owned preprocessing and column meaning

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. After each section there is a "Step by step" part that slows the section down: how to say each formula aloud, which questions to ask about it, the arithmetic by hand with one operation per step, the same calculation in Python explained line by line (plain Python first, then NumPy), and a picture. Run every snippet yourself and predict its output before you run it. The layer builds five things slowly: a feature as a number computed from a raw record; standardisation by hand and why gradient descent cares about scale; one-hot encoding and its redundant column; polynomial features; and the main discipline of the lesson, that preprocessing is part of the model and learns its numbers from the training split only. You will produce a leak on purpose, measure it, and then write a small object that owns its statistics, saves them and refuses to transform before it has been fitted.

Derive the training-only transformations before exploring the browser mechanisms. The separately published [feature-pipeline learner guide](../projects/02_feature_pipeline/README.md)
connects the actual complete pipeline, tutorial, code and retained evidence; it is not
a predictor or principal performance study. The historical feature-pipeline proposal (not included in public edition)
remains a separate specification artifact.

## Prerequisites

Read [ML01 risk and splits](ml01_supervised_tasks_risk_and_splits.md)
and [ML02 regression](ml02_linear_regression_with_qr.md).
Review [033 mutation and copying](../../../lessons/04_python/033_collections_mutation_and_copying.md),
[034 function contracts](../../../lessons/04_python/034_functions_scope_and_contracts.md),
[036 validation](../../../lessons/04_python/036_files_and_data_validation.md),
[061 array shape/storage](../../../lessons/07_scientific_python/061_array_storage_shapes_strides_and_indexing.md),
[063 floating arithmetic](../../../lessons/07_scientific_python/063_floating_point_rounding_and_error.md)
and [064 dtype/ownership contracts](../../../lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md).
ML02 supplies the intercept and column-rank vocabulary used below.

## Learning goals

Separate a feature map from a fitted predictor. Derive train-only centering and
scaling, define missing/categorical behavior, and name every output column.
Track ownership of the fitted state and reject malformed or numerically unsupported
inputs. Explain how feature units interact with distances, coefficients and
regularization without claiming that a transformation improves prediction.

## A feature map is part of the prediction rule

A **raw field** is recorded input available at the prediction moment. A
**feature** is a numerical coordinate supplied to a model. A **feature map**
φ takes raw input r to an ordered numerical vector φ(r). A predictor may be
`g(r)=a+wᵀφ(r)`. Changing the order or meaning of φ's coordinates changes what
the same stored coefficient vector does. Column names are therefore model state.

A **preprocessor** constructs features. Some maps have no fitted state, such
as squaring a known numerical coordinate. Others learn means, scales or category
vocabularies from training rows. Such a **fitted transform** has two operations:
`fit(training rows)` returns a snapshot; `transform(snapshot, new rows)` applies
that snapshot without updating it. Fit is a learning operation, even without targets.

Why forbid fitting on test inputs when targets are absent? Their distribution
would influence the computation chosen for those same test rows. ML01's fixed
predictor reasoning conditions on all fitting and selection, including learned
feature state. A separately declared transductive task could have different rules;
it would require a different protocol and estimand. This chapter uses ordinary
train-only fitting, validation selection and delayed held-out testing.

### Step by step: a feature map is part of the prediction rule

**Transductive** means that the unlabelled inputs to be predicted may be available during fitting under a separately declared task. For example, a method may learn a representation from training inputs plus a fixed batch of unlabelled queries. That task needs its own evaluation protocol; it is not the train-only task here. An **estimand** is the quantity the evaluation aims to estimate.

This part slows down four ideas of the section: a raw field, a feature, the feature map φ with the prediction `g(r)=a+wᵀφ(r)`, and the difference between a map with no fitted state and a fitted transform. All the examples use one table of four houses, small enough to print.

**Say it aloud.** Read `g(r)=a+wᵀφ(r)` in two ways.

- Symbol by symbol: "g of r equals a plus w transpose phi of r."
- By meaning: "to predict for a raw record r, first compute its ordered list of feature numbers phi of r, then multiply each feature by its weight, add the products, and add the intercept a."
- `φ` is the Greek letter phi (say "fee" or "fy"). `wᵀφ(r)` is the dot product of the weight vector w with the feature vector φ(r), from lesson 022: `w₁φ₁(r)+w₂φ₂(r)+…+w_dφ_d(r)`. The small `ᵀ` ("transpose") turns the column w into a row so that the matrix product of a row with a column is one number.
- Do not say "g of r equals a plus w times r". The weights never touch the raw record. They touch the numbers that φ computed from it. A raw record can hold text ("north"), dates and missing entries; only φ(r) is a list of numbers.
- Read "fit(training rows) returns a snapshot" as "the fit operation reads the training rows once and returns the numbers it learned, frozen". Read "transform(snapshot, new rows)" as "apply those frozen numbers to new rows without changing them".

**How to think about it.**

1. What kind of object is a raw record? A small table row with named fields of different types: a number of square metres, a count of rooms, a year, a word for the district. What kind of object is φ(r)? An ordered list (a vector) of d real numbers. What kind of object is φ? A function from records to vectors.
2. What is fixed and what varies? For one model, φ, its column order, a and w are fixed. The record r varies from row to row.
3. Why does order matter? `wᵀφ(r)` pairs the first weight with the first feature, the second with the second, and so on. Swap two features and each weight multiplies the wrong number. The function changes although every stored number is still correct. So the list of column names is part of the model, exactly as the text says.
4. Which numbers inside φ are learned? In the house example below, none: the reference year 2026, "divide area by rooms" and "1 if north" are fixed by the person who wrote φ. A fitted transform (a mean, a scale, a vocabulary) learns numbers from training rows. Learning from rows is learning, even when no target y is read.
5. What is the smallest example? One raw field x and φ(x)=[x]: the feature map is the identity and `g=a+wx` is ML02's line.
6. What is the section NOT saying? It does not say that a feature map improves predictions. It says the map is part of the definition of the predictor, so it must be stored, versioned and applied identically to every row.

**By hand, every step.** The raw records are four houses. The feature map is φ(r) = [area in m², age in years at the reference year 2026, area per room, 1 if the district is north else 0]. The model is a=20 and w=[2, −1, 1, 10] (think of the output as a price in thousands; the numbers are made up for the arithmetic).

Task A: the features of the first house, `area_m2=50, rooms=2, built=1990, district=north`.

1. Feature 1, area: copy the field. φ₁=50.
2. Feature 2, age: `2026−1990=36`. (Subtraction of the build year from the fixed reference year.) φ₂=36.
3. Feature 3, area per room: `50/2=25`. (Division; rooms is a positive count, so the division is defined.) φ₃=25.
4. Feature 4, north indicator: the district is "north", so φ₄=1.
5. φ(r₁)=[50, 36, 25, 1].

Task B: the prediction for the first house.

1. Products of weight and feature, position by position: `2·50=100`, `(−1)·36=−36`, `1·25=25`, `10·1=10`.
2. Add the products: `100+(−36)=64`, `64+25=89`, `89+10=99`. This is `wᵀφ(r₁)`.
3. Add the intercept: `20+99=119`.
4. g(r₁)=119.
5. Check by a different route: group the terms differently, `(20+100+25+10)−36=155−36=119`. The same.

Task C: the same weights with the first two features built in the other order, φ′(r₁)=[36, 50, 25, 1].

1. Products: `2·36=72`, `(−1)·50=−50`, `1·25=25`, `10·1=10`.
2. Sum: `72−50+25+10=57`.
3. Add the intercept: `20+57=77`.
4. The same record, the same stored numbers, a different prediction: 77 instead of 119.

**In Python, line by line.** Plain Python first: a dictionary per record, a function `phi`, and a loop that accumulates the prediction.

<!-- run:ML03-01 -->
```python
# Plain Python: raw records -> feature vectors -> predictions.
records = [
    {"area_m2": 50, "rooms": 2, "built": 1990, "district": "north"},
    {"area_m2": 80, "rooms": 4, "built": 2005, "district": "south"},
    {"area_m2": 120, "rooms": 4, "built": 1975, "district": "north"},
    {"area_m2": 60, "rooms": 2, "built": 2015, "district": "east"},
]
REFERENCE_YEAR = 2026                      # fixed inside the map, not learned
FEATURE_NAMES = ("area_m2", "age_years", "area_per_room", "is_north")


def phi(r):
    """Feature map: one raw record -> an ordered list of four numbers."""
    return [
        r["area_m2"],
        REFERENCE_YEAR - r["built"],
        r["area_m2"] / r["rooms"],
        1 if r["district"] == "north" else 0,
    ]


a = 20                                     # intercept
w = [2, -1, 1, 10]                         # one weight per feature, same order
print("features:", FEATURE_NAMES)
for r in records:
    f = phi(r)
    g = a
    for wj, fj in zip(w, f, strict=True):
        g = g + wj * fj
    print(f, "-> prediction", g)
```

<!-- out:ML03-01 -->
```text
features: ('area_m2', 'age_years', 'area_per_room', 'is_north')
[50, 36, 25.0, 1] -> prediction 119.0
[80, 21, 20.0, 0] -> prediction 179.0
[120, 51, 30.0, 1] -> prediction 249.0
[60, 11, 30.0, 0] -> prediction 159.0
```

- Lines 2 to 7: `records` is a list of four dictionaries. Each dictionary is one raw record; its keys are field names. Say: "records is a list of four dicts".
- Line 8: `REFERENCE_YEAR = 2026` is a constant of the feature map. The capital letters are a Python convention for "do not change this".
- Line 9: `FEATURE_NAMES` is a tuple, the stored column order. A tuple cannot be changed after it is made (lesson 033), which suits a schema.
- Lines 12 to 19: `phi` returns a new list of four numbers in exactly the order of `FEATURE_NAMES`. The expression `1 if r["district"] == "north" else 0` is a conditional expression: it gives 1 when the comparison is true and 0 otherwise.
- Lines 22 and 23: the intercept and the weights, in the same order as the features.
- Lines 25 to 30: for each record, compute `f = phi(r)`, start `g` at the intercept, and add `wj * fj` for each pair. `zip(w, f, strict=True)` pairs the lists position by position and raises `ValueError` if their lengths differ, so a weight can never be silently dropped.
- The printed `25.0` is a float because `/` always returns a float in Python; that is why the predictions print as `119.0` and not `119`.

Now NumPy. The four feature vectors become the rows of a table F of shape (4, 4), and all four predictions come from one matrix product.

<!-- run:ML03-02 -->
```python
import numpy as np

# The same four feature vectors as a table F of shape (rows, features).
F = np.array([[50, 36, 25.0, 1],
              [80, 21, 20.0, 0],
              [120, 51, 30.0, 1],
              [60, 11, 30.0, 0]])
a = 20.0
w = np.array([2.0, -1.0, 1.0, 10.0])
print("F shape", F.shape, " w shape", w.shape)
print("predictions a + F @ w:", a + F @ w)

# Mistake: the same stored weights, but the first two columns built in the other order.
F_swapped = F[:, [1, 0, 2, 3]]             # age first, area second
print("swapped columns, same w:", a + F_swapped @ w)
print("first row, correct order:", F[0], " swapped:", F_swapped[0])
```

<!-- out:ML03-02 -->
```text
F shape (4, 4)  w shape (4,)
predictions a + F @ w: [119. 179. 249. 159.]
swapped columns, same w: [77.  2. 42. 12.]
first row, correct order: [50. 36. 25.  1.]  swapped: [36. 50. 25.  1.]
```

- Lines 4 to 7: `F` is the feature table, one row per record and one column per feature. Row i, column j is feature j of record i.
- Line 10: the shapes. F is (4, 4): four rows, four features. w is (4,).
- Line 11: `F @ w` is the matrix–vector product: entry i is the dot product of row i with w. Adding the number `a` adds 20 to every entry (NumPy broadcasting, lesson 062). The result matches the loop: 119, 179, 249, 159.
- Line 14: `F[:, [1, 0, 2, 3]]` takes all rows (`:`) and the columns in the order 1, 0, 2, 3. It builds the table a careless second program would build if it put age before area.
- Line 15: the same w now gives 77, 2, 42 and 12. The second house drops from 179 to 2.

**Picture.**

![Left: a table of four raw house records with the fields area in square metres, rooms, year built and district. A wide arrow labelled phi points to a middle table of four numerical feature columns named area_m2, age_years, area_per_room and is_north, filled with the numbers 50 36 25 1, 80 21 20 0, 120 51 30 1 and 60 11 30 0. A second arrow labelled a + w transpose phi points to a column of predictions 119, 179, 249, 159.](../../../figures/ML03_feature_map.png)

Read the picture from left to right. The left table holds what was recorded; one of its columns is a word. The arrow φ is the feature map: each row on the left becomes the row at the same height in the middle table, and every cell there is a number. The column names above the middle table are part of the model. The right column applies the intercept and the weights, printed under the arrow, to each middle row. Follow the first row: 50, 36, 25 and 1 become 119. Conclude: a predictor is the pair (feature map, weights), and the column names are the glue between them.

**Common mistake.** Treating the column order as a detail of the data loader, not as part of the model. Snippet ML03-02 shows the result: the same weights applied to columns built in a different order predict 77, 2, 42 and 12 instead of 119, 179, 249 and 159. There is no error message: the shapes still match. How to notice: store the tuple of feature names with the weights, and compare it with the names of the table before every prediction. The repair is to refuse to predict when the names differ, not to reorder silently.

The second part of the section is the difference between a map with no fitted state and a fitted transform. Squaring a number needs nothing but the number. Centering a number needs a mean, and that mean was learned from some rows.

<!-- run:ML03-03 -->
```python
# A map with no fitted state versus a map whose state is learned from training rows.
def square(x):                             # stateless: needs no training rows
    return x * x


def fit_center(train):                     # fitted: learns a number from the rows
    return sum(train) / len(train)         # the snapshot is this one number


def transform_center(mean, x):             # applies the snapshot; does not update it
    return x - mean


query = 10
for train in ([0, 2, 4], [6, 8, 10]):
    mean = fit_center(train)
    print("train", train, "-> stored mean", mean,
          "| square(query) =", square(query),
          "| centered query =", transform_center(mean, query))
```

<!-- out:ML03-03 -->
```text
train [0, 2, 4] -> stored mean 2.0 | square(query) = 100 | centered query = 8.0
train [6, 8, 10] -> stored mean 8.0 | square(query) = 100 | centered query = 2.0
```

- Lines 2 and 3: `square` uses only its input. Any two programs that square 10 agree.
- Lines 6 and 7: `fit_center` reads the training rows and returns one number, their mean. That number is the whole snapshot of this tiny fitted transform.
- Lines 10 and 11: `transform_center` uses the stored mean and the new value. It does not read any training rows and does not change `mean`.
- Lines 15 to 19: the same query 10 is centered to 8.0 after fitting on [0, 2, 4] and to 2.0 after fitting on [6, 8, 10]. The output for a fixed input depends on which rows the fit saw. That is what "fit is a learning operation, even without targets" means.

**Why a researcher cares.** A Transformer begins with exactly such a fitted feature map. In `code/03_train_tiny_gpt.py`, line 99, `chars = sorted(set(text))` learns a vocabulary (the list of distinct characters), line 100 builds the map `stoi` from character to integer, and line 59, `nn.Embedding(vocab, d_model)`, turns each integer into a learned vector. The order of `chars` decides which embedding row belongs to which character; changing it after training scrambles the model in the same way as the column swap above scrambled the houses. The same file shows the lesson's main warning in practice: the vocabulary on line 99 is learned from the whole text before the split into training and validation on lines 104 and 105. Run here on 2026-12-08 on `paper/attention_is_all_you_need.txt`, the whole text has 104 distinct characters and its first 90 percent (the training part) has 101; the three characters `>`, `‘` and `’` occur only in the validation part. For a character model the effect is small, but it is the pattern this lesson forbids: a fitted state that saw validation rows. The main tutorial treats train-owned pipelines in [Classical ML foundations, section 25](../../../../tutorial/00_classical_ml_foundations.md).

## Glossary and spoken notation

| Symbol/term | Read aloud | Meaning |
| --- | --- | --- |
| X∈R^(m×d) | “X has m rows and d columns” | Ordered numerical training features |
| μ_j | “mu sub j” | Training mean of raw numerical column j |
| v_j, s_j | “variance sub j”, “scale sub j” | Training squared spread and positive divisor |
| z_ij=(x_ij−μ_j)/s_j | “center, then divide by the training scale” | Transformed coordinate |
| Missingness indicator | “one if missing, zero if observed” | Preserves the missing/observed distinction |
| Vocabulary | “ordered training category list” | Known labels and output-column mapping |
| Unknown category | “label absent from the fitted vocabulary” | Uses a declared separate output state |
| Interaction | “product of two features” | Allows one coordinate's effect to depend on another |
| Snapshot / alias | “owned frozen state” / “shared reference” | Independent stored values / caller-shared storage |

Indices i label rows and j label columns. The row order can change summation
roundoff, but it does not change the exact mathematical mean. The column order
determines the function and must be preserved.

### Step by step: the glossary, read aloud and checked in code

This part turns the glossary into speech and into code: the shape of X, the two indices, the column statistics, and the remark that row order can change a floating-point sum but not an exact mean.

**Say it aloud.**

- `X∈R^(m×d)`: symbol by symbol, "X is an element of R to the m by d". By meaning, "X is a table of real numbers with m rows and d columns". `∈` is read "is in" or "is an element of"; `R^(m×d)` is the set of all real m-by-d tables.
- `x_ij`: "x sub i j", meaning "the entry in row i and column j". Say the row first, always.
- `μ_j`: "mu sub j", meaning "the training mean of column j". `v_j`: "v sub j", the training variance of column j. `s_j`: "s sub j", the positive number we divide column j by.
- `z_ij=(x_ij−μ_j)/s_j`: "z sub i j equals the quantity x sub i j minus mu sub j, divided by s sub j". By meaning: "how many training scales the entry lies above (positive) or below (negative) the training mean of its column". Say "the quantity … divided by" so that a listener knows the subtraction happens first.
- Do not say "z is the normalised x" without saying with which μ and s. The same x has a different z under a different fit.

**How to think about it.**

1. What kind of object is each symbol? X is a table; `x_ij`, `μ_j`, `v_j`, `s_j`, `z_ij` are single numbers; a vocabulary is an ordered list of words; a missingness indicator is a column of zeros and ones.
2. Which index is which? i runs over rows (observations, 1 to m); j runs over columns (features, 1 to d). A statistic with subscript j only, like μ_j, is computed down one column, over all rows.
3. What is learned? μ_j, v_j, s_j, the imputation value and the vocabulary are learned from training rows. The order of the columns is chosen and stored.
4. What would break it? Mixing the two indices (computing a mean across a row of different features); counting from 1 in mathematics and from 0 in Python without translating; using a different column order at prediction time.
5. What is the glossary NOT saying? That a row order is irrelevant on a computer. In exact arithmetic the mean does not depend on the order of the rows. In floating point each addition rounds, so the order can change the computed sum.

**By hand, every step.** Take `X = [[0, 10], [2, 30], [4, 20]]`.

1. Count: three rows, so m=3; two columns, so d=2.
2. `x_21` is row 2, column 1: the first number of the second row, 2.
3. `μ_1`: add column 1, `0+2+4=6`; divide by m, `6/3=2`.
4. `μ_2`: add column 2, `10+30+20=60`; divide by m, `60/3=20`.
5. Check by a different route: reorder the rows to [4, 20], [0, 10], [2, 30]. Column 1 adds to `4+0+2=6` and column 2 to `20+10+30=60`. The means are the same: exact addition is commutative and associative.
6. Now floats. Each float addition rounds its result to the nearest representable number (lesson 063). Near 10¹⁶ the gap between neighbouring floats is 2, so `10¹⁶+1` rounds back to `10¹⁶`. Then `10¹⁶ + 1 − 10¹⁶` computed left to right is `(10¹⁶+1)−10¹⁶ = 10¹⁶−10¹⁶ = 0`. In the order `10¹⁶ − 10¹⁶ + 1` it is `0+1=1`. The exact answer is 1.

**In Python, line by line.**

<!-- run:ML03-04 -->
```python
import math
from fractions import Fraction

import numpy as np

# X has m = 3 rows (observations) and d = 2 columns (features).
X = np.array([[0.0, 10.0],
              [2.0, 30.0],
              [4.0, 20.0]])
m, d = X.shape
print("m =", m, " d =", d)
print("x_21 (row 2, column 1 in maths) is X[1, 0] in Python:", X[1, 0])
print("column means mu_j = X.mean(axis=0):", X.mean(axis=0))


def left_fold_sum(xs):
    """Add one value at a time, left to right, rounding after every addition."""
    total = 0.0
    for x in xs:
        total = total + x
    return total


values = [1e16, 1.0, -1e16]
reordered = [1e16, -1e16, 1.0]
print("left-to-right float sum, order 1:", left_fold_sum(values))
print("left-to-right float sum, order 2:", left_fold_sum(reordered))
print("exact sum with Fraction:", sum(Fraction(v) for v in values))
print("math.fsum (correctly rounded):", math.fsum(values))
print("wrong axis, X.mean(axis=1):", X.mean(axis=1), " shape", X.mean(axis=1).shape)
```

<!-- out:ML03-04 -->
```text
m = 3  d = 2
x_21 (row 2, column 1 in maths) is X[1, 0] in Python: 2.0
column means mu_j = X.mean(axis=0): [ 2. 20.]
left-to-right float sum, order 1: 0.0
left-to-right float sum, order 2: 1.0
exact sum with Fraction: 1
math.fsum (correctly rounded): 1.0
wrong axis, X.mean(axis=1): [ 5. 16. 12.]  shape (3,)
```

- Lines 7 to 9: X as a NumPy array of shape (3, 2).
- Line 10: `m, d = X.shape` unpacks the shape tuple into two names.
- Line 12: mathematics counts from 1, Python from 0, so `x_21` is `X[1, 0]`. Say: "X at row index one, column index zero".
- Line 13: `X.mean(axis=0)` averages down axis 0, the row axis, giving one mean per column: `[2, 20]`. `axis=1` would average across each row, mixing features, which is meaningless here.
- Lines 16 to 21: `left_fold_sum` adds one value at a time and rounds after each addition, the way a plain loop does.
- Lines 26 and 27: the same three numbers in two orders give 0.0 and 1.0.
- Line 28: `Fraction` adds exactly: 1.
- Line 29: `math.fsum` tracks the lost low-order parts and returns the correctly rounded sum, 1.0. (Python's built-in `sum` also uses a more accurate algorithm for floats since version 3.12, which is why the snippet writes its own loop to show the plain left-to-right behaviour.)

**Common mistake.** Reducing along the wrong axis. `X.mean(axis=1)` runs without error and returns `[ 5. 16. 12.]` (the last line of snippet ML03-04): the average of "0 and 10", of "2 and 30" and of "4 and 20", each mixing two different features with different units. How to notice: the result of a per-feature statistic must have shape `(d,)`, here `(2,)`; `axis=1` gives `(m,)`, here `(3,)`. Print the shape. The repair is `axis=0`.

**Why a researcher cares.** Training code sums millions of numbers in parallel on a GPU, in an order that can change from run to run. That is one reason two runs with the same seed can differ in their last digits, and why papers compare results with tolerances. A fitted mean that will be stored and reused (a scaler, BatchNorm's running mean) inherits this: the stored value is the result of a particular order of additions, not the exact mathematical mean.

## Derive train-only centering and scaling

For a completely observed training column with m≥1 rows, define

`μ=(1/m)Σ_i x_i`, `v=(1/m)Σ_i(x_i−μ)²`.

This is the empirical population-denominator variance of these training rows,
not the unbiased m−1 estimator of an unknown sampling variance. For v>0 set
s=√v. Then z_i=(x_i−μ)/s has exact training mean zero and squared mean one:

`(1/m)Σ_i z_i=(Σ_i x_i−mμ)/(ms)=0`,

`(1/m)Σ_i z_i²=v/s²=1`.

These identities describe the training column after its own fitted transform.
They do not assert that a validation/test column will have mean zero or variance
one. Its transform uses the same stored μ,s regardless of its observed moments.

Our explicit **zero-variance convention** is s=1 when v=0, with a stored flag
`zero_training_variance=true`. Training z values are then all zero. An unseen
input different from the training constant is transformed to x−μ. It is not
discarded, divided by zero, or declared impossible. The divisor 1 is a specified
unit convention, not an estimate of population spread. A drop-feature policy
would be another transform with another output schema and prediction rule.

Finite real inputs do not ensure that every subtraction, square or accumulation
is representable. The numerical implementation must reject overflow, underflow
that invalidates the declared variance/basis, and nonfinite outputs with a range
explanation. It must not relabel an arithmetic failure as proof that all inputs
were mathematically identical. Native panels restrict the illustrated scales.

### Step by step: standardising one column by hand

**A correction to the text above.** “Squared mean one” should read “mean square one”: `(mean(z))²=0`, while `mean(z²)=1` for v>0. Exercise 3 and its original solution below use the same mistaken wording. For the worked z values below, the squared mean is 0 and the mean square is `(9/4+1/4+0+1/4+9/4)/5=1`.

This part slows down the mean μ, the variance v with its divisor m, the scale s, the transformed values z, the two-line proof that z has mean zero and mean square one, the zero-variance convention, and the warning about overflow. The worked column has five values, `x = [7, 9, 10, 11, 13]`, chosen so that every number stays exact.

**Say it aloud.**

- `μ=(1/m)Σ_i x_i`: "mu equals one over m times the sum over i of x sub i". By meaning: "add the m training values and divide by how many there are".
- `v=(1/m)Σ_i(x_i−μ)²`: "v equals one over m times the sum over i of the quantity x sub i minus mu, squared". By meaning: "the average squared distance of a training value from the training mean". Say "the quantity … squared" so the listener knows the subtraction comes before the square.
- `s=√v`: "s is the square root of v": the typical distance from the mean, back in the units of x.
- `z_i=(x_i−μ)/s`: "z sub i equals the quantity x sub i minus mu, over s". By meaning: "how many training scales x sub i lies from the training mean".
- "Population-denominator variance" means the divisor is m, the number of rows. The "unbiased m−1 estimator" divides by m−1 (lesson 055 derives why m−1 makes an unbiased estimate of an unknown variance under sampling assumptions). Say which one you use every time: "variance with divisor m".
- Do not say "the standard deviation of the data" without the divisor: two libraries give two numbers for the same data (snippet ML03-05 shows 2.0 and 2.236068).

**How to think about it.**

1. What kind of objects are μ, v and s? Three numbers learned from the training column. They are the fitted state of this transform. z is a new column, one number per row.
2. What are the units? If x is in metres, μ and s are in metres, v is in square metres, and z has no unit: metres divided by metres.
3. What is fixed and what varies? After the fit, μ and s are fixed. Each new x gives its own z with the same μ and s.
4. What would break it? v=0 (division by zero, handled by the convention below); an empty column (m=0, no mean); numbers so large that squaring overflows to infinity.
5. What is the smallest example? Two values [0, 2]: μ=1, deviations −1 and 1, v=1, s=1, z=[−1, 1].
6. What is the proof NOT saying? That validation or test values will have mean zero and variance one after the transform. The identities are about the training rows only.

**By hand, every step.** The column is `x = [7, 9, 10, 11, 13]`.

Task A: the mean.

1. Count the rows: m=5.
2. Add: `7+9=16`, `16+10=26`, `26+11=37`, `37+13=50`.
3. Divide by m: `μ=50/5=10`.

Task B: the variance with divisor m.

1. Subtract the mean from each value (the deviations): `7−10=−3`, `9−10=−1`, `10−10=0`, `11−10=1`, `13−10=3`.
2. Check: the deviations add to zero, `−3−1+0+1+3=0`. (This is always true; step 2 of the proof below shows why.)
3. Square each deviation: `(−3)²=9`, `(−1)²=1`, `0²=0`, `1²=1`, `3²=9`.
4. Add the squares: `9+1+0+1+9=20`.
5. Divide by m=5: `v=20/5=4`.
6. Take the square root: `s=√4=2`, because `2·2=4` and s must be positive.

Task C: subtract, then divide.

1. `z₁=(7−10)/2=−3/2`.
2. `z₂=(9−10)/2=−1/2`.
3. `z₃=(10−10)/2=0`.
4. `z₄=(11−10)/2=1/2`.
5. `z₅=(13−10)/2=3/2`.

Task D: check the two identities on these numbers.

1. Mean of z: `(−3/2−1/2+0+1/2+3/2)/5=0/5=0`.
2. Squares of z: `9/4, 1/4, 0, 1/4, 9/4`; their sum is `20/4=5`.
3. Mean square: `5/5=1`.

Task E: the other divisor. With m−1=4 the variance is `20/4=5` and the scale is `√5≈2.236068`. The z values would be `−3/√5, …`, and their mean square would be `4/5`, not 1. The identity "mean square one" holds only with the divisor m. This is why the lesson fixes the divisor.

The proof, slowed down.

- What is to be shown: for any training column with m≥1 rows and v>0, `(1/m)Σ z_i = 0` and `(1/m)Σ z_i² = 1`.
- What may be assumed: the definitions of μ, v, s and z; v>0, so s=√v is a positive number and division by s is allowed; the distributive law; a finite sum can be split term by term.

1. `Σ_i z_i = Σ_i (x_i−μ)/s`. (Definition of z_i.)
2. `= (1/s)Σ_i (x_i−μ)`. (Every term has the same factor 1/s; take it out: distributive law. Uses s≠0.)
3. `Σ_i (x_i−μ) = Σ_i x_i − Σ_i μ`. (Split the sum.)
4. `Σ_i μ = mμ`. (μ is the same number in each of the m terms.)
5. `mμ = m·(1/m)Σ_i x_i = Σ_i x_i`. (Definition of μ; `m·(1/m)=1` because m≥1.)
6. So `Σ_i (x_i−μ) = Σ_i x_i − Σ_i x_i = 0`, and `Σ_i z_i = (1/s)·0 = 0`. Dividing by m: the mean of z is 0.
7. `Σ_i z_i² = Σ_i (x_i−μ)²/s²`. (Square of a quotient is the quotient of the squares.)
8. `= (1/s²)Σ_i (x_i−μ)²`. (Take out the common factor.)
9. `(1/m)Σ_i z_i² = (1/s²)·(1/m)Σ_i (x_i−μ)² = v/s²`. (Definition of v.)
10. `s² = (√v)² = v`. (Definition of s; v≥0 so the root exists.)
11. So `(1/m)Σ_i z_i² = v/v = 1`. (Uses v>0: v/v is defined only when v≠0.)

Where each hypothesis is used: m≥1 in step 5 (a mean of zero rows is undefined); v>0 in steps 2 and 11. Drop v>0 and the proof fails at its first division. The counterexample is the constant column [7, 7, 7]: v=0 and z=(x−μ)/0 is undefined. The convention of the text, s=1 when v=0, makes z defined (all zeros on the training rows), and then the mean square of z is 0, not 1. That is why the text calls it a convention with a flag and not a case of the theorem.

**In Python, line by line.** Exact arithmetic with `Fraction` first, so that every printed number is the exact value, then the library functions and their two divisors.

<!-- run:ML03-05 -->
```python
from fractions import Fraction
import math
import statistics

import numpy as np

x = [7, 9, 10, 11, 13]                      # one training column, m = 5
m = len(x)

# Step 1: the mean.
total = sum(Fraction(v) for v in x)
mu = total / m
print("sum =", total, " m =", m, " mu =", mu)

# Step 2: deviations and their squares.
dev = [Fraction(v) - mu for v in x]
sq = [d * d for d in dev]
print("deviations x_i - mu:", [str(d) for d in dev], " they add to", sum(dev))
print("squared deviations:", [str(q) for q in sq], " they add to", sum(sq))

# Step 3: variance with the divisor m, and the scale s.
v = sum(sq) / m
s = math.sqrt(v)                            # v = 4 is a perfect square, so s is exact
print("v = (sum of squares) / m =", v, " s = sqrt(v) =", s)

# Step 4: subtract, then divide.
z = [d / Fraction(int(s)) for d in dev]
print("z:", [str(q) for q in z])
print("mean of z:", sum(z) / m, " mean square of z:", sum(q * q for q in z) / m)

# The other divisor, m - 1, gives a different s.
print("divisor m - 1: variance", sum(sq) / (m - 1), " s =", round(math.sqrt(sum(sq) / (m - 1)), 6))
print("statistics.pstdev (divisor m):  ", statistics.pstdev(x))
print("statistics.stdev  (divisor m-1):", round(statistics.stdev(x), 6))
arr = np.array(x, dtype=float)
print("np.std(arr) (ddof=0):", arr.std(), "  np.std(arr, ddof=1):", round(arr.std(ddof=1), 6))
```

<!-- out:ML03-05 -->
```text
sum = 50  m = 5  mu = 10
deviations x_i - mu: ['-3', '-1', '0', '1', '3']  they add to 0
squared deviations: ['9', '1', '0', '1', '9']  they add to 20
v = (sum of squares) / m = 4  s = sqrt(v) = 2.0
z: ['-3/2', '-1/2', '0', '1/2', '3/2']
mean of z: 0  mean square of z: 1
divisor m - 1: variance 5  s = 2.236068
statistics.pstdev (divisor m):   2.0
statistics.stdev  (divisor m-1): 2.236068
np.std(arr) (ddof=0): 2.0   np.std(arr, ddof=1): 2.236068

```

- Line 7: the column; line 8: `m = 5`.
- Lines 11 and 12: the sum and the mean as exact fractions. `Fraction(v)` turns each integer into an exact rational number; `total / m` stays exact. Printed: sum 50, mean 10.
- Lines 15 to 18: the deviations and their squares, printed with `str` so that fractions show as `-3` and not `Fraction(-3, 1)`. The deviations add to 0, as step 6 of the proof says they must.
- Lines 22 to 24: v with the divisor m is 4, and `math.sqrt(4)` is `2.0` (a float, as `math.sqrt` always returns).
- Line 27: z as fractions, dividing each deviation by the integer 2: `-3/2, -1/2, 0, 1/2, 3/2`.
- Line 29: the two identities hold exactly: mean 0, mean square 1.
- Line 32: with the divisor m−1 the variance is 5 and s is 2.236068.
- Lines 33 and 34: the standard library names the two choices: `statistics.pstdev` ("population standard deviation", divisor m) gives 2.0 and `statistics.stdev` ("sample standard deviation", divisor m−1) gives 2.236068.
- Lines 35 and 36: NumPy's `std` divides by `m − ddof`, with `ddof=0` by default. `ddof=1` gives the other value.

**Picture.**

![Two horizontal number lines. The upper line is labelled raw x and shows the five training values 7, 9, 10, 11, 13 as dots, the training mean 10 as a vertical bar and the points one scale away, 8 and 12, as small ticks. The lower line is labelled z and shows the same five dots at −1.5, −0.5, 0, 0.5, 1.5. Dashed lines join each raw dot to its z dot.](../../../figures/ML03_standardize.png)

Look at the upper line first: the five raw values, the training mean 10 marked by a vertical bar, and the interval from 8 to 12, one scale s=2 on each side. Then follow the dashed lines down. The transform slides the line so that the mean lands on 0 (subtract μ) and squeezes it so that one scale becomes one unit (divide by s). The order of the dots and the ratios of their gaps do not change; only the origin and the unit change. Conclude: standardising is a change of origin and unit on the number line, chosen from the training column.

**Common mistake.** Dividing by a zero scale, or by an infinite one, without noticing.

<!-- run:ML03-06 -->
```python
import math
import warnings
from fractions import Fraction

import numpy as np

# Case 1: a constant training column. Its variance is zero.
x = np.array([7.0, 7.0, 7.0])
mu, v = x.mean(), x.var()                   # x.var() divides by m (ddof=0)
print("constant column: mu =", mu, " v =", v)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    z_naive = (x - mu) / np.sqrt(v)
print("naive (x - mu) / sqrt(v):", z_naive, " warning:", caught[0].category.__name__, "-", caught[0].message)
try:
    Fraction(7 - 7) / Fraction(0)
except ZeroDivisionError as e:
    print("exact arithmetic:", type(e).__name__, "-", e)

s = 1.0 if v == 0 else math.sqrt(v)          # the lesson's zero-variance convention
zero_training_variance = v == 0
print("convention: s =", s, " flag =", zero_training_variance,
      " training z =", (x - mu) / s, " query 9 ->", (9.0 - mu) / s)

# Case 2: finite inputs whose squares overflow.
x = np.array([1e200, -1e200, 0.0])
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    mu = x.mean()
    v = ((x - mu) ** 2).mean()
    s = np.sqrt(v)
    z = (x - mu) / s
print("huge column: mu =", mu, " v =", v, " s =", s)
print("z =", z, " <- looks harmless")
t = x / 1e200                               # same column in units of 1e200: no overflow
print("correct z (computed in rescaled units):", np.round((t - t.mean()) / t.std(), 6))
print("warning:", caught[0].category.__name__, "-", caught[0].message)
print("finite checks: v finite?", math.isfinite(v), " s finite?", math.isfinite(s))
```

<!-- out:ML03-06 -->
```text
constant column: mu = 7.0  v = 0.0
naive (x - mu) / sqrt(v): [nan nan nan]  warning: RuntimeWarning - invalid value encountered in divide
exact arithmetic: ZeroDivisionError - Fraction(1, 0)
convention: s = 1.0  flag = True  training z = [0. 0. 0.]  query 9 -> 2.0
huge column: mu = 0.0  v = inf  s = inf
z = [ 0. -0.  0.]  <- looks harmless
correct z (computed in rescaled units): [ 1.224745 -1.224745  0.      ]
warning: RuntimeWarning - overflow encountered in square
finite checks: v finite? False  s finite? False
```

- Lines 8 to 14: a constant column has v=0. NumPy computes `0/0` as `nan` (not a number) and issues a `RuntimeWarning`; the snippet catches the warning so that its text appears on standard output. Without the catch, the warning goes to the error stream and the program continues with `nan` values.
- Lines 15 to 18: exact arithmetic refuses: `ZeroDivisionError`.
- Lines 20 to 23: the lesson's convention gives s=1, the flag `True`, training z all zero and query 9 mapped to 2.0, exactly as Exercise 4 says.
- Lines 26 to 32: three finite numbers whose squares (10⁴⁰⁰) are larger than the largest float (about 1.8·10³⁰⁸). The square overflows to `inf`, so v and s are `inf`, and every z becomes a finite number divided by infinity, which is 0. The output `[ 0. -0.  0.]` looks harmless.
- Lines 35 and 36: the correct z values, computed after rescaling the column by 10²⁰⁰ (which standardisation does not care about, as the next section shows), are 1.224745, −1.224745 and 0.
- Line 38: the check that catches it: `math.isfinite(v)` is `False`.

How to notice: test that μ, v and s are finite and that s>0 before storing them, exactly as the original text demands ("reject overflow … and nonfinite outputs"). These checks alone are not enough. First compare the copied column values: if all equal c, store μ=c, v=0 and s=1 with the constant flag, without computing rounded moments. For unequal values, check the mean, centering, squaring and variance reduction for arithmetic failures. Underflow can leave a positive but inaccurate variance, so testing only v=0 misses failures. ML03-21 rejects these failures with the column and operation named.

**Why a researcher cares.** LayerNorm computes a mean and centered variance with divisor m. Other Transformer normalisations use different statistics: `RMSNorm.forward` in `code/lab_gpt/my_gpt.py` divides by `sqrt(mean(x²)+eps)` without subtracting the mean. For [1, 3], the mean is 2, centered variance is 1 and mean square is 5; RMSNorm uses the last quantity. In `code/transformer.py`, line 136 creates `nn.LayerNorm(d_model)`; PyTorch's documentation states that its variance "is calculated via the biased estimator, equivalent to torch.var(input, correction=0)", which is the divisor m. LayerNorm also adds a small ε inside the square root, which plays the role of this lesson's zero-variance convention: it keeps the division defined when a vector is constant. A researcher who reimplements LayerNorm with `torch.var` (whose default divides by m−1) gets slightly different activations and cannot match a checkpoint to the last digits.

## Worked example: training units versus forbidden pooled fitting

Take training x=[0,2,4]. Its μ=2, v=8/3, s=√(8/3). The transformed rows are
`[−√(3/2),0,√(3/2)]`. A validation query x=10 becomes `8/√(8/3)=2√6`.
The large transformed query means far from the training center in these units;
it is not by itself a probability or calibrated outlier claim.

The labeled leaking control fits on [0,2,4,10] instead. Its μ=4; squared
deviations [16,4,0,36] sum to 56, so v=14 and s=√14. The same query becomes
6/√14. It helped determine its own scale. This is a changed learning computation,
not evidence that the validation observation has become less unusual.

Translate and scale every raw input by u=10+3x. Train μ_u=16 and s_u=3s_x,
so `(u−μ_u)/s_u=(x−μ_x)/s_x`: positive affine unit changes preserve standardized
coordinates. A negative scale reverses their sign if s is a positive divisor.
The zero-variance s=1 convention has no such automatic unit invariance.

For g(x)=a+bx and z=(x−μ)/s, substitute x=μ+sz:

`g=(a+bμ)+(bs)z`.

The transformed intercept is a+bμ and slope is bs. Equivalent predictions need
both coefficients and the same stored feature state. Changing units without
transforming a coefficient vector changes the predictor. A future ridge penalty
on bs also changes its strength relative to a penalty on b unless adjusted.

### Step by step: training units, the pooled leak, unit changes, coefficients and gradient descent

This section of the original holds five ideas, and this part takes them one at a time: (1) the train-only fit of [0, 2, 4] and the query 10; (2) the pooled fit, which is a leak; (3) why a positive change of units leaves z unchanged; (4) how the intercept and slope change when a model is rewritten in z coordinates; and, added here because the reader needs it, (5) why gradient descent cares about feature scale. After those comes the leak produced for real in two simulations.

**Say it aloud.**

- `z=8/√(8/3)=2√6`: "z equals eight over the square root of eight thirds, which equals two root six". By meaning: "the query lies about 4.9 training scales above the training mean".
- `(u−μ_u)/s_u=(x−μ_x)/s_x`: "u minus mu u over s u equals x minus mu x over s x". By meaning: "the standardized value of a record is the same whether the column was recorded as x or as u = 10 + 3x".
- `g=(a+bμ)+(bs)z`: "g equals the quantity a plus b mu, plus the quantity b s, times z". By meaning: "the same line, written with z as the input: its intercept is the old prediction at the training mean, and its slope is the old slope times the training scale".
- Do not say "the pooled fit shows the query is less unusual". The query did not change; the ruler changed, and the query helped choose the ruler. The text says it: "a changed learning computation".

**How to think about it.**

1. What is fitted, and on which rows? μ and s, on the training rows only. The query is an application row: it receives a transform, it does not help define one.
2. What does the pooled control change? The fitted numbers (μ from 2 to 4, v from 8/3 to 14) and therefore the function that maps x to z. The validation score of a model is then a score of a different, leaked procedure.
3. What would a unit change do? Any rule that depends on x only through z is unaffected by u=c·x+d with c>0. A rule that uses raw x (an unscaled penalty, a distance, a fixed learning rate) is affected.
4. What happens to coefficients? The function stays the same only if the coefficients are transformed together with the features. Storing standardized-coordinate coefficients without μ and s leaves a model nobody can apply.
5. Why would an optimizer care? Gradient descent takes one step size for all coordinates. If one feature is ten times wider than another, the loss is a hundred times more curved along its weight, and the safe step for that weight is far too small for the other.
6. What is this NOT saying? It does not say standardising improves prediction. For plain least squares with an intercept and full column rank, standardising preserves the fitted function in exact arithmetic (snippet ML03-08 and Part A of ML03-10 check examples). Problem 6 proves the claim. Without full column rank, training predictions remain unique, but a solver’s coefficient tie-break can change predictions on new rows. It changes the coordinates, the size of coefficients, penalties and optimizer behaviour.

**By hand, every step.**

Task A: train-only fit of [0, 2, 4] and the query 10.

1. m=3; sum `0+2+4=6`; μ=`6/3=2`.
2. Deviations: `−2, 0, 2`. Squares: `4, 0, 4`. Sum: 8.
3. v=`8/3` (divisor m=3). s=`√(8/3)`.
4. Training z values: `−2/√(8/3)`, 0, `2/√(8/3)`. Simplify `2/√(8/3)=2·√(3/8)=√(4·3/8)=√(3/2)`. So z=[−√(3/2), 0, √(3/2)], as the text says. (√(3/2)=√6/2, which is how SymPy prints it below.)
5. Query: `10−μ=8`; `z=8/√(8/3)=8·√(3/8)=√(64·3/8)=√24=√(4·6)=2√6`.
6. Check by decimals: √6≈2.449490, so 2√6≈4.898979; and `8/√(8/3)≈4.898979` (six decimal places, with no intermediate rounding). The same.

Task B: the pooled (leaking) fit of [0, 2, 4, 10].

1. m=4; sum `0+2+4+10=16`; μ=`16/4=4`.
2. Deviations: `−4, −2, 0, 6`. Squares: `16, 4, 0, 36`. Sum: 56.
3. v=`56/4=14`. s=`√14`.
4. Query: `10−4=6`; z=`6/√14`. Rationalise: multiply top and bottom by √14: `6√14/14=3√14/7≈1.603567`.
5. Compare: 4.898979 under the train-only rule, 1.603567 under the pooled rule. The query pulled the mean towards itself (2 to 4) and widened the scale (1.633 to 3.742), and so shrank its own z by a factor of about three.

Task C: a positive change of units, u=10+3x.

1. Training u: `10+3·0=10`, `10+3·2=16`, `10+3·4=22`.
2. μ_u=`(10+16+22)/3=48/3=16`. Check: `10+3μ_x=10+6=16`.
3. Deviations of u: `−6, 0, 6`, which are `3×(−2, 0, 2)`. (The 10 cancels in u−μ_u.)
4. v_u=`(36+0+36)/3=24=9·(8/3)=3²·v_x`. So s_u=`√24=3·√(8/3)=3s_x`. (√(c²)=|c|=3.)
5. General step: `(u−μ_u)/s_u = ((10+3x)−(10+3μ_x))/(3s_x)` (substitute) `= 3(x−μ_x)/(3s_x)` (the 10s cancel; factor 3) `= (x−μ_x)/s_x` (divide top and bottom by 3, allowed because 3≠0).
6. With a negative multiplier, u=10−3x: the deviations become `−3(x−μ_x)` but s_u is still `|−3|s_x=3s_x`, because a scale is positive. So `(u−μ_u)/s_u=−(x−μ_x)/s_x`: every sign reverses.
7. With the zero-variance convention s=1, step 5 fails: a constant column stays constant in any units, s=1 in both, and the transformed values `x−μ` and `3(x−μ)` differ by the factor 3 for a new query. That is the text's last sentence of the paragraph.

Task D: rewrite g(x)=1+2x in z coordinates with μ=3, s=4 (Exercise 5).

1. Solve z=(x−μ)/s for x: multiply both sides by s, `sz=x−μ`; add μ, `x=μ+sz`.
2. Substitute into g: `g=a+b(μ+sz)`.
3. Distribute b: `g=a+bμ+bsz`.
4. Group: intercept `a+bμ=1+2·3=7`; slope `bs=2·4=8`. So `g=7+8z`.
5. Check at x=11: raw `1+2·11=23`; z=`(11−3)/4=2`; new form `7+8·2=23`. The same.

Task E: gradient descent on two features with very different scales. The five rows are x₁=[−2, −1, 0, 1, 2] and x₂=[10, −20, 0, 20, −10], targets y=[−3, −8, 0, 6, 5]. Both columns have mean zero, and they are orthogonal (`x₁·x₂=−20+20+0+20−20=0`), so the two weights can be studied one at a time. The loss is the mean squared error `L(w)=(1/5)Σ_i(y_i−w₁x_{i1}−w₂x_{i2})²`.

1. Spread of each column (divisor m=5): `x₁·x₁=4+1+0+1+4=10`, so v₁=2 and s₁=√2≈1.414. `x₂·x₂=100+400+0+400+100=1000`, so v₂=200 and s₂=√200≈14.142. Column 2 is ten times wider.
2. Curvature along each weight: the second derivative of L with respect to w_j is `(2/m)Σ_i x_{ij}²` (differentiate the square twice; lesson 047). For w₁: `(2/5)·10=4`. For w₂: `(2/5)·1000=400`. The ratio 400/4=100 is the **condition number** of the Hessian (lesson 029: largest over smallest). Ten times the scale gives a hundred times the curvature, because the scale enters squared.
3. Step size: lesson 048 shows that a step α below 2/L guarantees descent, where L is the largest curvature. Take α=1/L=1/400.
4. The best weights solve `XᵀXw=Xᵀy`. With the orthogonal columns, `w₁*=(x₁·y)/(x₁·x₁)` and `w₂*=(x₂·y)/(x₂·x₂)`. `x₁·y=6+8+0+6+10=30`, so w₁*=30/10=3. `x₂·y=−30+160+0+120−50=200`, so w₂*=200/1000=0.2.
5. In one orthogonal coordinate, write h for its curvature and w* for its optimum. The gradient is `h(w−w*)`. Substitute it into the update: `w_new=w−αh(w−w*)`. Subtract w* from both sides: `w_new−w*=(w−w*)−αh(w−w*)=(1−αh)(w−w*)`. Thus one gradient step multiplies the signed error by `1−α·(curvature_j)`. For w₂: `1−400/400=0`: the error vanishes in one step. For w₁: `1−4/400=0.99`: each step removes only 1 percent of the error.
6. Starting from w=0, the absolute error in w₁ after k steps is `3·0.99^k`. The excess loss is `2·(error in w₁)²` (half the curvature 4, times the squared error). Ask for an excess below 10⁻¹⁰: `2·9·0.99^{2k}<10⁻¹⁰`.
7. Solve without rounding the threshold: `0.99^{2k}<10⁻¹⁰/18`. Take logarithms (both sides positive; ln is increasing; ln 0.99<0 flips the inequality when dividing): `k>ln(10⁻¹⁰/18)/(2 ln(0.99))`. The right side is approximately 1289.321226 (six decimal places), so the first whole k is 1290.
8. After standardising, z_j=x_j/s_j. Each column now has `Σz²=5`, so each curvature is `(2/5)·5=2`; the condition number is 1; α=1/2; and `1−α·2=0` for both weights: one step.
9. Check by a different route: snippet ML03-09 runs the loop and counts 1290 steps and 1 step.

**In Python, line by line.** First the exact numbers of Tasks A to C with SymPy (exact square roots), then the coefficient transform, then the step count.

<!-- run:ML03-07 -->
```python
import sympy as sp

train = [sp.Integer(0), sp.Integer(2), sp.Integer(4)]
query = sp.Integer(10)


def fit(rows):
    m = len(rows)
    mu = sum(rows) / m
    v = sum((x - mu) ** 2 for x in rows) / m
    return mu, sp.sqrt(v)


mu, s = fit(train)
print("train-only fit: mu =", mu, " v =", s**2, " s =", s)
z = sp.radsimp((query - mu) / s)            # radsimp: remove square roots from denominators
print("query 10 ->", z, "~", sp.N(z, 7))

mu_p, s_p = fit(train + [query])            # the labelled leaking control
z_p = sp.radsimp((query - mu_p) / s_p)
print("pooled fit: mu =", mu_p, " v =", s_p**2, " s =", s_p, " query 10 ->", z_p, "~", sp.N(z_p, 7))

# Change units: u = 10 + 3x. The standardized values do not change.
u_train = [10 + 3 * x for x in train]
mu_u, s_u = fit(u_train)
print("u = 10 + 3x: mu_u =", mu_u, " s_u =", s_u, " s_u / s_x =", sp.simplify(s_u / s))
print("x-coordinates z:", [sp.radsimp((x - mu) / s) for x in train])
print("u-coordinates z:", [sp.radsimp((x - mu_u) / s_u) for x in u_train])
w_train = [10 - 3 * x for x in train]         # a negative multiplier
mu_w, s_w = fit(w_train)
print("w = 10 - 3x:     ", [sp.radsimp((x - mu_w) / s_w) for x in w_train], " <- signs reversed")
```

<!-- out:ML03-07 -->
```text
train-only fit: mu = 2  v = 8/3  s = 2*sqrt(6)/3
query 10 -> 2*sqrt(6) ~ 4.898979
pooled fit: mu = 4  v = 14  s = sqrt(14)  query 10 -> 3*sqrt(14)/7 ~ 1.603567
u = 10 + 3x: mu_u = 16  s_u = 2*sqrt(6)  s_u / s_x = 3
x-coordinates z: [-sqrt(6)/2, 0, sqrt(6)/2]
u-coordinates z: [-sqrt(6)/2, 0, sqrt(6)/2]
w = 10 - 3x:      [sqrt(6)/2, 0, -sqrt(6)/2]  <- signs reversed
```

- Lines 3 and 4: `sp.Integer` makes exact integers, so that divisions stay fractions and square roots stay symbols.
- Lines 7 to 11: `fit` returns μ and s with divisor m. `sp.sqrt(8/3)` is printed by SymPy in its simplified form `2*sqrt(6)/3`, the same number as √(8/3).
- Lines 14 to 17: the train-only fit and the query: `2*sqrt(6)`, about 4.898979. `sp.radsimp` removes square roots from denominators; `sp.N(z, 7)` gives 7 significant digits.
- Lines 19 to 21: the pooled control: μ=4, v=14, z=`3*sqrt(14)/7`, which is 6/√14 written without a root in the denominator, about 1.603567.
- Lines 24 to 28: in u=10+3x units the fit gives μ_u=16 and s_u=2√6, which is 3 times s_x, and the three z values are identical to the x ones: `-sqrt(6)/2, 0, sqrt(6)/2`, that is ∓√(3/2).
- Lines 29 to 31: with u=10−3x the signs reverse.

<!-- run:ML03-08 -->
```python
from fractions import Fraction

import numpy as np

# Part 1: g(x) = a + b x rewritten in z = (x - mu) / s coordinates.
a, b = Fraction(1), Fraction(2)
mu, s = Fraction(3), Fraction(4)
a_z = a + b * mu                            # new intercept
b_z = b * s                                 # new slope
print("a_z =", a_z, " b_z =", b_z)
for x in [Fraction(-1), Fraction(3), Fraction(11)]:
    z = (x - mu) / s
    print(f"x = {x}: z = {z}, a + b x = {a + b * x}, a_z + b_z z = {a_z + b_z * z}")

# Part 2: fit least squares on raw x and on standardized z; compare.
x = np.array([0.0, 1.0, 2.0, 4.0, 8.0])
y = np.array([1.0, 2.0, 2.0, 5.0, 9.0])
mu, s = x.mean(), x.std()                   # divisor m
z = (x - mu) / s
A_raw = np.column_stack([np.ones_like(x), x])
A_std = np.column_stack([np.ones_like(z), z])
theta_raw = np.linalg.lstsq(A_raw, y, rcond=None)[0]
theta_std = np.linalg.lstsq(A_std, y, rcond=None)[0]
print("mu =", mu, " s =", round(s, 6))
print("raw fit  [a, b]    :", np.round(theta_raw, 6))
print("std fit  [a_z, b_z]:", np.round(theta_std, 6))
print("a + b mu, b s      :", np.round([theta_raw[0] + theta_raw[1] * mu, theta_raw[1] * s], 6))
print("predictions agree to 1e-12:", float(np.max(np.abs(A_raw @ theta_raw - A_std @ theta_std))) < 1e-12)
```

<!-- out:ML03-08 -->
```text
a_z = 7  b_z = 8
x = -1: z = -1, a + b x = -1, a_z + b_z z = -1
x = 3: z = 0, a + b x = 7, a_z + b_z z = 7
x = 11: z = 2, a + b x = 23, a_z + b_z z = 23
mu = 3.0  s = 2.828427
raw fit  [a, b]    : [0.725 1.025]
std fit  [a_z, b_z]: [3.8      2.899138]
a + b mu, b s      : [3.8      2.899138]
predictions agree to 1e-12: True
```

- Lines 6 to 9: Task D with exact fractions: a_z=7, b_z=8.
- Lines 11 to 13: three inputs, both forms give the same prediction (−1, 7, 23). x=3 is the training mean, so z=0 and the prediction is the new intercept 7.
- Lines 16 to 23: a least-squares fit (lesson 027, ML02) on five rows, once with the raw column and once with the standardized column. `np.linalg.lstsq(A, y, rcond=None)[0]` returns the coefficient vector that minimizes the squared error.
- Lines 25 and 26: the raw fit is a=0.725, b=1.025; the standardized fit is a_z=3.8, b_z=2.899138.
- Line 27: computing `a+bμ` and `bs` from the raw fit reproduces the standardized fit. Line 28: the predictions agree. Standardising changed the coordinates of the line, not the line.

<!-- run:ML03-09 -->
```python
import numpy as np

# Two centered features on very different scales (x2 is ten times wider).
X = np.array([[-2.0, 10.0],
              [-1.0, -20.0],
              [0.0, 0.0],
              [1.0, 20.0],
              [2.0, -10.0]])
y = np.array([-3.0, -8.0, 0.0, 6.0, 5.0])
m = len(y)


def loss(w, X):
    r = y - X @ w
    return float(r @ r) / m                  # mean squared error


def descend(X, tol=1e-10, max_steps=100000):
    H = 2.0 * X.T @ X / m                    # Hessian of the loss (constant)
    eig = np.linalg.eigvalsh(H)
    alpha = 1.0 / eig.max()                  # step size 1/L, L = largest curvature
    w_best = np.linalg.solve(X.T @ X, X.T @ y)
    best = loss(w_best, X)
    w = np.zeros(2)
    for step in range(1, max_steps + 1):
        grad = -2.0 * X.T @ (y - X @ w) / m
        w = w - alpha * grad
        if loss(w, X) - best < tol:
            return step, eig, alpha, w
    return None, eig, alpha, w


s = X.std(axis=0)                            # divisor m; the columns are already centered
Z = X / s
for name, M in (("raw x", X), ("standardized z", Z)):
    steps, eig, alpha, w = descend(M)
    print(f"{name:15s} column scales {np.round(M.std(axis=0), 4)}  curvatures {np.round(eig, 4)}"
          f"  condition number {eig.max() / eig.min():.0f}  step size {alpha:.6g}")
    print(f"{'':15s} steps to reach the minimum within 1e-10: {steps}   weights {np.round(w, 6)}")
print("column scales s:", np.round(s, 6), "  z-weights / s:", np.round(descend(Z)[3] / s, 6))
```

<!-- out:ML03-09 -->
```text
raw x           column scales [ 1.4142 14.1421]  curvatures [  4. 400.]  condition number 100  step size 0.0025
                steps to reach the minimum within 1e-10: 1290   weights [2.999993 0.2     ]
standardized z  column scales [1. 1.]  curvatures [2. 2.]  condition number 1  step size 0.5
                steps to reach the minimum within 1e-10: 1   weights [4.242641 2.828427]
column scales s: [ 1.414214 14.142136]   z-weights / s: [3.  0.2]
```

- Lines 4 to 8: the five rows of Task E; line 9: the targets.
- Lines 13 to 15: `loss` is the mean squared error. `r @ r` is the dot product of the residual with itself, the sum of squares.
- Lines 18 to 21: the Hessian `2XᵀX/m`, its eigenvalues (the curvatures; `eigvalsh` is for symmetric matrices) and the step size 1/L.
- Lines 22 and 23: the exact minimizer from the normal equations, and its loss, to measure distance from the optimum.
- Lines 24 to 30: plain gradient descent from zero. The gradient of the mean squared error is `−2Xᵀ(y−Xw)/m` (ML02). The loop stops at the first step whose loss is within 10⁻¹⁰ of the best.
- Lines 33 and 34: `s` holds the two column scales (divisor m; the columns already have mean zero, so no centering is needed) and `Z` the standardized columns.
- Output: raw curvatures 4 and 400, condition number 100, step size 0.0025 (=1/400), 1290 steps; standardized curvatures 2 and 2, condition number 1, step size 0.5, 1 step.
- Last line: the z-weights divided by the scales give back the raw weights [3, 0.2], the same model in other coordinates (Task D in reverse: b=b_z/s).

**Picture.**

![Two contour plots of the mean squared error side by side. Left, raw coordinates, axes w1 and w2 drawn to the same scale: the contours are thin ellipses ten times longer along w1 than along w2, and the gradient-descent path jumps straight up to the line w2 = 0.2 in its first step and then creeps right along that line towards the minimum at (3, 0.2), with dots every 100 steps; the title reports 1290 steps. Right, standardized coordinates: the contours are circles around (4.24, 2.83) and the path reaches the minimum in one step.](../../../figures/ML03_gd_scale.png)

Look at the left panel first. Each closed curve joins weights with the same loss. Both axes use the same unit, so the stretched ellipses are honest: the loss changes slowly along w₁ (curvature 4) and fast along w₂ (curvature 400). The path's first step goes almost straight up, because the gradient points mostly along the steep direction; then it crawls along the valley floor, one dot every hundred steps, for 1290 steps. In the right panel the same data in z coordinates give circles, and the gradient points straight at the centre, so one step of size 1/2 lands on the minimum. Conclude: gradient descent pays for the ratio of feature scales squared, and standardising removes that cost when the features are uncorrelated.

Now the leak, produced for real. The text's claim is that a fit on pooled rows is "a changed learning computation". What does that do to a held-out score? Two simulations answer it, and they give different answers on purpose.

The first simulation fits the scaler on training rows only, or on training plus test rows (the leak), and compares, for each pipeline, the reported test error with the error the same fitted model makes on 1000 fresh rows that played no part in anything. The difference "reported − fresh" measures how misleading the report is. A negative difference means the reported error is lower than the truth: the report is **optimistic**. A difference near zero means the report is honest on average.

**The ridge objective used here.** The fit below minimises `J(a,w)=Σ_i(y_i−a−Z_i w)²+λΣ_j w_j²`: the **sum** of squared errors plus a squared-weight penalty, with λ≥0 and no penalty on the intercept a. Say: "sum the squared residuals, then add lambda times the sum of squared feature weights." Here `A=[ones,Z]`, `θ=(a,w)` and the code's square matrix `D=diag(0,1,…,1)` makes `θᵀDθ=Σ_j w_j²`.

1. Differentiate the residual sum as in ML02: its gradient is `−2Aᵀ(y−Aθ)`.
2. Differentiate the penalty: its gradient is `2λDθ`; its intercept entry is zero.
3. Set their sum to zero and divide by 2: `−Aᵀy+AᵀAθ+λDθ=0`.
4. Add `Aᵀy` to both sides and factor θ: `(AᵀA+λD)θ=Aᵀy`. This is the system passed to `solve` below.

The reported errors are means, but this fitting objective is a sum. Dividing the whole objective by m preserves its minimizer: the equivalent mean-loss penalty is `λ_mean=λ/m`. Here λ=5 with m=20 means `λ_mean=1/4`. ML04 derives this convention in full; its rectangular penalty map is `[0,I]`, whose product with its transpose in the order `DᵀD` gives the square diagonal matrix used here.

<!-- run:ML03-10 -->
```python
import numpy as np

rng = np.random.default_rng(0)
SCALES = np.array([1.0, 1.0, 10.0, 100.0, 1000.0])   # five features in very different units


def draw(n):
    X = rng.standard_normal((n, 5)) * SCALES
    y = X[:, 0] + X[:, 2] / 10 + rng.standard_normal(n)   # only features 1 and 3 matter
    return X, y


def fit_scaler(rows):
    return rows.mean(axis=0), rows.std(axis=0)


def fit_linear(Z, y, lam):
    """Least squares with an unpenalized intercept and penalty lam * ||w||^2 (lam = 0: plain OLS)."""
    A = np.column_stack([np.ones(len(Z)), Z])
    D = np.eye(A.shape[1])
    D[0, 0] = 0.0
    return np.linalg.solve(A.T @ A + lam * D, A.T @ y)


def predict(theta, Z):
    return theta[0] + Z @ theta[1:]


# Part A: plain least squares (lam = 0). The leak changes no prediction at all.
Xtr, ytr = draw(20)
Xte, yte = draw(20)
preds = {}
for name, rows in (("train only", Xtr), ("all rows", np.vstack([Xtr, Xte]))):
    mu, s = fit_scaler(rows)
    preds[name] = predict(fit_linear((Xtr - mu) / s, ytr, 0.0), (Xte - mu) / s)
print("OLS: largest test-prediction difference between the two scalers:",
      f"{np.max(np.abs(preds['train only'] - preds['all rows'])):.1e}")

# Part B: ridge (lam = 5). Measure optimism = reported test MSE - MSE on 1000 fresh rows.
reps = 2000
optimism = {"train only": [], "all rows": []}
for _ in range(reps):
    Xtr, ytr = draw(20)
    Xte, yte = draw(20)
    Xnew, ynew = draw(1000)
    for name, rows in (("train only", Xtr), ("all rows", np.vstack([Xtr, Xte]))):
        mu, s = fit_scaler(rows)
        theta = fit_linear((Xtr - mu) / s, ytr, 5.0)
        reported = np.mean((yte - predict(theta, (Xte - mu) / s)) ** 2)
        fresh = np.mean((ynew - predict(theta, (Xnew - mu) / s)) ** 2)
        optimism[name].append(reported - fresh)
for name, vals in optimism.items():
    vals = np.array(vals)
    print(f"ridge, scaler fit on {name:10s}: mean(reported - fresh) = {vals.mean():+.4f}"
          f"  (standard error {vals.std(ddof=1) / np.sqrt(reps):.4f})")
paired = np.array(optimism["all rows"]) - np.array(optimism["train only"])
print(f"paired difference (all rows - train only): {paired.mean():+.4f}"
      f"  (standard error {paired.std(ddof=1) / np.sqrt(reps):.4f})")
```

<!-- out:ML03-10 -->
```text
OLS: largest test-prediction difference between the two scalers: 2.2e-15
ridge, scaler fit on train only: mean(reported - fresh) = -0.0117  (standard error 0.0100)
ridge, scaler fit on all rows  : mean(reported - fresh) = -0.0084  (standard error 0.0101)
paired difference (all rows - train only): +0.0033  (standard error 0.0011)
```

- Lines 4 to 10: five features with scales 1, 1, 10, 100 and 1000; the target depends on features 1 and 3 plus noise.
- Lines 13 and 14: the scaler's fit returns per-column means and scales (divisor m).
- Lines 17 to 22: least squares with an intercept and an optional ridge penalty λ‖w‖² on the feature weights (ML04 derives it; here it is a model whose fit depends on the scale of the columns). With λ=0 it is plain least squares. `D` is the identity with a zero in the intercept corner, so the intercept is not penalised.
- Lines 30 to 37 (Part A): with λ=0 the two scalers give test predictions that differ by 2.2·10⁻¹⁵, rounding noise. Plain least squares with an intercept and full column rank gives the same predictions in exact arithmetic under any per-column change of origin and positive scale (the same algebra as Task D), so for this model the scaler leak does nothing.
- Lines 40 to 51 (Part B): 2000 repetitions with the ridge model. In each repetition both pipelines see the same rows. `reported` is the test error the experimenter would publish; `fresh` is the error on new data.
- Output: the mean of "reported − fresh" is −0.0117 for the honest pipeline and −0.0084 for the leaky one, each with a standard error of about 0.010. Both are within about one standard error of zero.
- Lines 56 to 58: the paired difference uses the fact that both pipelines saw the same rows, which removes most of the noise: +0.0033 with standard error 0.0011. The leaky pipeline's reported error is, if anything, slightly less optimistic here. The effect is tiny and its sign is not the one a rule of thumb predicts.

That is a real finding, and it matches the literature: Moscovich and Rosset (see Sources) prove that the bias caused by unsupervised preprocessing on pooled rows "may be either positive or negative". The lesson's rule does not rest on the sign. It rests on meaning: once the test rows helped fit the transform, their score is no longer an independent evaluation of that fitting procedure. The resulting frozen predictor can still run on future inputs: `fresh` in ML03-10 evaluates it on rows excluded from fitting. The contamination concerns the reported test score. Now test a preprocessing step that reads the targets; this simulation measures a large optimistic effect.

**By hand, every step.** Before the large screening experiment, select one column from `X=[[0,1],[1,−2],[2,1]]` using target `y=[2,3,4]`. A sample correlation here is the dot product of centered columns divided by their two lengths. Both lengths must be nonzero; a constant feature or target has undefined correlation under this formula.

1. Column means: `(0+1+2)/3=1` and `(1−2+1)/3=0`. Target mean: `(2+3+4)/3=3`.
2. Subtract those means. The centered feature columns are `u=[−1,0,1]` and `v=[1,−2,1]`; the centered target is `q=[−1,0,1]`.
3. Compute the first dot product: `u·q=(−1)(−1)+0·0+1·1=2`.
4. Compute the lengths: `‖u‖=√(1+0+1)=√2` and `‖q‖=√2`. Divide: `corr(u,q)=2/(√2·√2)=1`.
5. For the second column, `v·q=−1+0+1=0` and `‖v‖=√(1+4+1)=√6`. Divide: `corr(v,q)=0/(√6·√2)=0`.
6. Take absolute values: `[1,0]`. Negate: `[−1,0]`. Sorting from smallest to largest puts Python column index 0 first. Keeping one column gives `[0]`. Check by another route: u and q are identical nonzero vectors, so their correlation must be 1.

**Say it aloud.** Read `Xc.T @ yc` as "X c transpose times y c": one centered dot product per feature. Read `np.argsort(-np.abs(corr))[:1]` as "sort the negative absolute correlations and keep the first index": select the feature with the strongest correlation magnitude, not its correlation value.

**In Python, line by line.**

<!-- run:ML03-32 -->
```python
import numpy as np

X = np.array([[0.0, 1.0], [1.0, -2.0], [2.0, 1.0]])
y = np.array([2.0, 3.0, 4.0])
Xc, yc = X - X.mean(axis=0), y - y.mean()
print("means:", X.mean(axis=0), "target mean:", y.mean())
print("centered columns:", Xc.T.tolist(), "centered target:", yc.tolist())
dots = Xc.T @ yc
norm_products = np.linalg.norm(Xc, axis=0) * np.linalg.norm(yc)
corr = dots / norm_products
print("dot products:", dots, "norm products:", norm_products.round(6))
print("correlations:", corr.round(6))
selected = np.argsort(-np.abs(corr))[:1]
print("selected column indices:", selected)
```

<!-- out:ML03-32 -->
```text
means: [1. 0.] target mean: 3.0
centered columns: [[-1.0, 0.0, 1.0], [1.0, -2.0, 1.0]] centered target: [-1.0, 0.0, 1.0]
dot products: [2. 0.] norm products: [2.       3.464102]
correlations: [1. 0.]
selected column indices: [0]
```

- `X` and `y` hold the three rows; `Xc` and `yc` subtract the column and target means.
- `dots` holds `[2,0]`. `norm_products` holds the two denominators, 2 and √12; their displayed values are rounded to six decimals.
- `corr` divides each dot product by its denominator. `selected` holds a column index, here `[0]`. The following `screen` function uses the same operations with more columns and keeps five indices.

<!-- run:ML03-11 -->
```python
import numpy as np

rng = np.random.default_rng(1)
n_train, n_test, n_features, keep, reps = 20, 20, 200, 5, 500


def screen(X, y, keep):
    """Supervised preprocessing: keep the columns most correlated with the target."""
    Xc, yc = X - X.mean(axis=0), y - y.mean()
    corr = (Xc.T @ yc) / (np.linalg.norm(Xc, axis=0) * np.linalg.norm(yc))
    return np.argsort(-np.abs(corr))[:keep]


def r2_on_test(cols, Xtr, ytr, Xte, yte):
    A = np.column_stack([np.ones(len(Xtr)), Xtr[:, cols]])
    theta = np.linalg.lstsq(A, ytr, rcond=None)[0]
    pred = theta[0] + Xte[:, cols] @ theta[1:]
    return 1 - np.mean((yte - pred) ** 2) / np.mean((yte - ytr.mean()) ** 2)


scores = {"screen on train only": [], "screen on all rows": []}
for _ in range(reps):
    X = rng.standard_normal((n_train + n_test, n_features))
    y = rng.standard_normal(n_train + n_test)      # pure noise, independent of the features; the score uses a training-mean baseline
    Xtr, ytr, Xte, yte = X[:n_train], y[:n_train], X[n_train:], y[n_train:]
    scores["screen on train only"].append(r2_on_test(screen(Xtr, ytr, keep), Xtr, ytr, Xte, yte))
    scores["screen on all rows"].append(r2_on_test(screen(X, y, keep), Xtr, ytr, Xte, yte))
for name, vals in scores.items():
    vals = np.array(vals)
    print(f"{name:21s}: mean held-out R^2 = {vals.mean():+.3f}, share of runs with R^2 > 0: {np.mean(vals > 0):.2f}")
```

<!-- out:ML03-11 -->
```text
screen on train only : mean held-out R^2 = -0.546, share of runs with R^2 > 0: 0.09
screen on all rows   : mean held-out R^2 = +0.138, share of runs with R^2 > 0: 0.74

```

- Lines 7 to 11: `screen` is a preprocessing step with fitted state: it keeps the `keep` columns whose correlation with the target is largest in absolute value. Lines 9 and 10 compute all 200 correlations at once (centered dot products divided by norms, lesson 022's cosine).
- Lines 14 to 18: fit least squares on the kept columns of the training rows and return the held-out R² = 1 − (test MSE)/(test MSE of predicting the training mean). R²=0 means equal test MSE to the training-sample mean; a negative R² is worse than that baseline. This is the score defined here, not the version whose denominator uses the test mean.
- Lines 22 to 27: 500 repetitions. The target is pure noise, independent of every feature. For a predictor fitted without fresh targets, population squared risk cannot beat the true population mean, which is zero here. But this score compares with the random training-sample mean c: predicting zero has risk 1, while predicting c has risk `1+c²`. Improvement relative to that baseline is `c²/(1+c²)`, positive for c≠0. For c=1 and fresh targets −1, 1, zero predictions score exactly `1−1/2=1/2`. Zero is a baseline reference, not a universal upper bound on this score.
- Output: screening on the training rows only gives mean held-out R² = −0.546 (an independent evaluation: in these repetitions the model is worse on average than the training-mean baseline), positive in 9 percent of runs. Screening on all 40 rows gives +0.138, positive in 74 percent of runs. The held-out score has become optimistic: it reports a relationship that does not exist.

**Picture.**

![Two panels of histograms. Left: the distribution over 2000 repetitions of reported test error minus fresh error for the ridge model, for the scaler fitted on training rows only and for the scaler fitted on all rows; the two outlines lie on top of each other and are centred near zero. Right: the distribution over 500 repetitions of held-out R squared for the noise-screening experiment; the train-only outline sits left of the vertical line at zero, the all-rows outline is shifted to the right of it.](../../../figures/ML03_leak_simulation.png)

Read the left panel first: two outlines (solid for train-only, dashed for all rows) of the ridge model's "reported − fresh" values. They coincide; the scaler leak is invisible at this scale. Then the right panel: the held-out R² of the screening experiment. The vertical line at zero marks equal test MSE to the training-mean baseline; it is not a population truth bound. The solid outline (screening on training rows) sits mostly left of it; the dashed outline (screening on all rows) has most of its mass to the right. Conclude: the size and even the direction of a leak's effect depend on what was fitted; a leak that reads targets turns noise into an apparent result.

**Common mistake.** Standardising the whole table before splitting it. In code it is one innocent line before the split, `X = (X - X.mean(axis=0)) / X.std(axis=0)`, and Task B shows what it does to one query: z changes from 4.898979 to 1.603567. How to notice: search the code for every call that computes a statistic (`mean`, `std`, `min`, `max`, a vocabulary, a selection of columns) and check which rows it reads; each one must read only the training rows. The repair is to split first, fit every transform on the training rows, store its state, and apply that state to the validation and test rows. The scikit-learn documentation states the same rule: "never call fit on the test data".

**Why a researcher cares.** The ill-conditioned bowl of Task E is the toy landscape of [Chapter 18, section 18.2](../../../../tutorial/18_optimization_deep_dive.md), which uses a quadratic whose y-direction is "100× steeper (ill-conditioned, condition number 100)" to compare SGD, momentum and Adam; Adam's per-coordinate step sizes are one answer to the scale problem, and standardising the inputs is another. A second link is BatchNorm, which is a fitted transform inside a network: during training it normalises with the statistics of the current batch and keeps running estimates, and after `model.eval()` it uses the stored estimates. `code/nn/nn2.py`, function `batchnorm` (lines 138 to 149), feeds the same input through one BatchNorm layer before and after `bn.eval()` and plots the two different outputs. Forgetting `eval()` at test time makes test predictions depend on which other test rows share the batch, a leak of exactly this lesson's kind.

## The intercept is a separate design column

An affine numerical model uses A=[ones,F], where F contains transformed features.
The intercept column is ones after transformation. Standardizing that column
would center it to zeros and remove the intercept. Its coefficient is the
prediction when all transformed coordinates equal zero, often the fitted
training center. It is not necessarily the prediction at raw x=0.

Two independent concerns must be kept separate: mean/scale ownership and design
rank. Even well-owned features can be duplicate or algebraically dependent.
ML02's numerical rank policy does not become a proof of independence merely
because features were standardized.

### Step by step: the intercept column comes after the transform

This part slows down three claims: the intercept column is added after the features are transformed; standardising the ones column would destroy the intercept; and the intercept of a standardized model is the prediction at the training centre, not at raw x=0.

**Say it aloud.**

- `A=[ones,F]`: "A is the column of ones followed by the transformed feature columns F". By meaning: "the design matrix: one row per training record, first entry 1, then that record's transformed features".
- The intercept a: "the prediction when every transformed feature is zero". With standardized features, "every z is zero" means "every raw feature equals its training mean".
- Do not say "the intercept is the prediction at x=0". That is true only when the features are raw and x=0 is a sensible input. For a model of house prices with raw area, x=0 square metres is not a house.

**How to think about it.**

1. What kind of object is the ones column? A fixed feature with no fitted state: every row gets 1. It is not a measurement.
2. What happens if a transform with fitted state touches it? Its training mean is 1 and its variance is 0. Centering gives a column of zeros. A column of zeros multiplies its coefficient by zero, so the model loses its intercept.
3. Why is the intercept the mean of y when the features are centered? The least-squares equation for a says that the residuals add to zero. When the features add to zero too, that leaves `Σy_i = m·a`.
4. What is the second concern, rank? A design can be perfectly owned (train-only μ and s) and still have two columns that are copies of each other, or a column that is the sum of others. Standardising does not remove such a dependence; the one-hot section below builds one on purpose.
5. Smallest example: one feature, three rows, below.

**By hand, every step.** Training x=[0, 2, 4], targets y=[1, 4, 4].

1. Fit the scaler: μ=2, v=8/3, s=√(8/3); z=[−√(3/2), 0, √(3/2)] (Task A of the previous part). √(3/2)≈1.224745.
2. Design: `A=[[1, −√(3/2)], [1, 0], [1, √(3/2)]]`.
3. Least-squares equation for a (set the derivative of `Σ(y_i−a−bz_i)²` with respect to a to zero, as in ML02): `Σ_i(y_i−a−bz_i)=0`.
4. Split the sum: `Σy_i − m·a − b·Σz_i = 0`.
5. `Σz_i=0` (the centered column adds to zero; proof in the centering part, step 6). So `Σy_i = m·a`.
6. `Σy_i=1+4+4=9`, m=3, so a=3, the mean of y.
7. The slope: with Σz=0 the equation for b becomes `Σz_i(y_i−a−bz_i)=0`, so `b=Σz_iy_i/Σz_i²`. `Σz_iy_i=−√(3/2)·1+0·4+√(3/2)·4=3√(3/2)`. `Σz_i²=3/2+0+3/2=3`. So `b=√(3/2)≈1.224745`.
8. Predictions: `3−√(3/2)·√(3/2)=3−3/2=1.5`, then 3, then 4.5. Residuals: `1−1.5=−0.5`, `4−3=1`, `4−4.5=−0.5`. SSE: `0.25+1+0.25=1.5`.
9. The wrong design: standardise the ones column too. Its mean is 1 and its variance 0; under the convention s=1 it becomes `[1−1, 1−1, 1−1]=[0, 0, 0]`. The model is now `bz` with no intercept: best b is still `Σz_iy_i/Σz_i²=√(3/2)` (the zero column cannot help). Predictions: −1.5, 0, 1.5. Residuals: 2.5, 4, 2.5. SSE: `6.25+16+6.25=28.5`, nineteen times larger.
10. The intercept versus the prediction at raw x=0: at x=0, z=`(0−2)/√(8/3)=−√(3/2)`, so the prediction is `3+√(3/2)·(−√(3/2))=3−1.5=1.5`. The intercept 3 is the prediction at x=2, the training centre.

**In Python, line by line.**

<!-- run:ML03-12 -->
```python
import numpy as np

x = np.array([0.0, 2.0, 4.0])
y = np.array([1.0, 4.0, 4.0])
mu, s = x.mean(), x.std()
z = (x - mu) / s

# Right: transform the feature, then add the intercept column of ones.
A = np.column_stack([np.ones(3), z])
theta = np.linalg.lstsq(A, y, rcond=None)[0]
sse = float(np.sum((y - A @ theta) ** 2))
print("A = [ones, z]:\n", np.round(A, 4))
print("intercept a =", round(theta[0], 6), " slope =", round(theta[1], 6), " mean of y =", y.mean(), " SSE =", round(sse, 6))

# Wrong: standardize the whole design, ones column included (zero-variance convention s = 1).
B = np.column_stack([np.ones(3), x])
mu_B = B.mean(axis=0)
s_B = B.std(axis=0)
s_B[s_B == 0] = 1.0
B_std = (B - mu_B) / s_B
theta_B = np.linalg.lstsq(B_std, y, rcond=None)[0]
sse_B = float(np.sum((y - B_std @ theta_B) ** 2))
print("standardized ones column:", B_std[:, 0], " coefficients:", np.round(theta_B, 6), " SSE =", round(sse_B, 6))

# The intercept is the prediction at z = 0 (the training mean of x), not at raw x = 0.
print("prediction at z = 0 (x = 2):", round(theta[0], 6),
      "  prediction at raw x = 0:", round(theta[0] + theta[1] * (0 - mu) / s, 6))

# Without the s = 1 convention the ones column becomes 0/0 = nan, and the solver fails.
with np.errstate(invalid="ignore"):
    B_nan = (B - B.mean(axis=0)) / B.std(axis=0)
print("ones column without the convention:", B_nan[:, 0])
try:
    np.linalg.lstsq(B_nan, y, rcond=None)
except np.linalg.LinAlgError as e:
    print(type(e).__name__ + ":", e)
```

<!-- out:ML03-12 -->
```text
A = [ones, z]:
 [[ 1.     -1.2247]
 [ 1.      0.    ]
 [ 1.      1.2247]]
intercept a = 3.0  slope = 1.224745  mean of y = 3.0  SSE = 1.5
standardized ones column: [0. 0. 0.]  coefficients: [0.       1.224745]  SSE = 28.5
prediction at z = 0 (x = 2): 3.0   prediction at raw x = 0: 1.5
ones column without the convention: [nan nan nan]
LinAlgError: SVD did not converge in Linear Least Squares
```

- Lines 3 to 6: the data and the train-only scaler.
- Lines 9 to 11: the right design `[ones, z]`, its least-squares fit and its SSE.
- Line 13: intercept 3.0 equals the mean of y; slope 1.224745; SSE 1.5, as in steps 6 to 8.
- Lines 16 to 20: the wrong pipeline builds `[ones, x]` first and standardises every column; line 19, `s_B[s_B == 0] = 1.0`, applies the zero-variance convention to the ones column (whose scale is 0).
- Lines 21 to 23: the printed ones column has become `[0. 0. 0.]`; `lstsq` gives it a coefficient of 0 and the SSE is 28.5.
- Lines 26 and 27: the intercept is the prediction at the training mean (3.0); the prediction at raw x=0 is 1.5.

**Common mistake.** Building the full design matrix, ones column included, and passing it through a scaler. Snippet ML03-12 shows the symptom: a column of zeros where the ones were, and an SSE of 28.5 instead of 1.5. Without the s=1 convention it is worse: NumPy divides 0 by 0, the column becomes `nan`, and the solver stops with `LinAlgError: SVD did not converge in Linear Least Squares` (lines 29 to 36 of the snippet; `np.errstate(invalid="ignore")` silences the division warning so that only the solver's error is shown). How to notice: print the first column of the transformed design; it must be all ones. The repair: transform the features, then prepend the ones column.

**Why a researcher cares.** The same order appears inside every Transformer layer. PyTorch's LayerNorm computes `(x − E[x]) / sqrt(Var[x] + ε) · γ + β`: first it centres and scales, then it multiplies by a learned gain γ and adds a learned bias β. The bias β is the intercept of this section, added after the normalisation, where the normalisation cannot remove it. `code/transformer.py` line 136 uses `nn.LayerNorm(d_model)`, which has both by default. A researcher who reads a layer as "normalise, then shift" can predict that a LayerNorm with γ=1 and β=0 outputs vectors whose features have mean zero in exact arithmetic. Learned per-coordinate gains or biases can change that mean. For input [−1, 1], write q=√(1+ε). With γ=[1, 2] and β=[0, 0], the output is [−1/q, 2/q], whose mean is `1/(2q)≈0.4999975` for ε=10⁻⁵. The gain alone moved the mean.

## Missing numerical values: an imputer plus an indicator

Use one explicit missing sentinel, such as None in a Python raw record. Infinity,
NaN, strings and booleans are not silently reinterpreted as that sentinel.
For column j, let O_j be its observed training-row indices. If O_j is empty,
reject fitting: this policy has no observed value from which to estimate a mean.
Otherwise store `h_j=(1/|O_j|)Σ_(i∈O_j)x_ij`.

Define imputed u_ij=x_ij when observed and h_j when missing; append
indicator b_ij=1 for missing and 0 for observed. One numerical raw column yields
two ordered features, for example `[imputed_age, age_missing]`. If scaling is
requested, fit its μ,s on the imputed TRAINING column, keeping the indicator
separate with its stated 0/1 coding. This ordering is a declared choice, not
the only possible pipeline.

The observed-training mean imputer minimizes Σ_(i∈O_j)(x_ij−h)² over h by the
same completing-the-square argument as ML01's constant baseline. This is an
algebraic property of observed entries. It does not prove unbiased recovery of
missing values or justify assumptions about why values went missing.

### Step by step: missing values, the imputer, the indicator and what each policy assumes

This part slows down the missing sentinel, the observed set O_j, the imputer h_j, the indicator b_ij, the claim that the observed mean minimises a sum of squares, and then compares four simple policies and the assumption each one makes.

**Say it aloud.**

- `O_j`: "O sub j, the set of training rows where column j is observed". `|O_j|`: "the number of elements of O sub j", the count of observed values.
- `h_j=(1/|O_j|)Σ_(i∈O_j)x_ij`: "h sub j equals one over the size of O sub j times the sum, over i in O sub j, of x sub i j". By meaning: "the mean of the observed training values of column j".
- `u_ij`: "u sub i j, the imputed value": the observed value when there is one, otherwise h_j. `b_ij`: "b sub i j, the missingness indicator": 1 for missing, 0 for observed.
- "Imputation" means filling a missing entry with a value computed by a declared rule. "Indicator" means a 0/1 column that records whether the entry was filled.
- Do not say "we recovered the missing ages". The imputer writes a placeholder; it does not know the true value.

**How to think about it.**

1. What kind of object is "missing"? A state of a field, not a number. Python needs one explicit sentinel for it; the text chooses `None`. A `nan`, the string "NA" or a boolean is a different kind of value and must be rejected or handled by its own declared rule.
2. What is learned? h_j, from the observed training values. It is fitted state, like μ and s.
3. What does the indicator add? Two facts that the imputed number alone cannot hold: "the value was 30" and "the value was missing and we wrote 30" become different rows.
4. Why might missingness carry information? Values often go missing for a reason (a sensor fails at high temperature; a person skips a question about a high income). Then "missing" says something about the true value, and the indicator lets the model use that.
5. What would break it? No observed value at all (|O_j|=0, the mean is undefined, so the fit must refuse); a sentinel mixed up with a number.
6. What is the minimisation claim NOT saying? That h_j is a good guess of each missing value. It says only that among all constants, h_j has the smallest sum of squared distances to the observed values.

**By hand, every step.** Training column raw = [20, None, 40, None, 30].

Task A: the imputer and the indicator.

1. Observed set: rows 1, 3 and 5, so |O|=3 and the observed values are 20, 40, 30.
2. h = `(20+40+30)/3 = 90/3 = 30`.
3. Imputed column: `[20, 30, 40, 30, 30]`.
4. Indicator column: `[0, 1, 0, 1, 0]`.
5. The two features for row 2 are (30, 1); for row 5 they are (30, 0). Same number, different rows.

Task B: why the observed mean minimises `S(h)=Σ_(i∈O)(x_i−h)²` (the completing-the-square argument of ML01, slowed down).

1. Write each term as `(x_i−h)² = ((x_i−x̄)+(x̄−h))²`, where x̄ is the observed mean. (Add and subtract x̄.)
2. Expand the square: `(x_i−x̄)² + 2(x_i−x̄)(x̄−h) + (x̄−h)²`.
3. Sum over the n=|O| observed rows: `Σ(x_i−x̄)² + 2(x̄−h)Σ(x_i−x̄) + n(x̄−h)²`. ((x̄−h) is the same in every term, so it comes out of the sum.)
4. `Σ(x_i−x̄)=0` (deviations from a mean add to zero). The middle term vanishes.
5. `S(h) = Σ(x_i−x̄)² + n(x̄−h)²`. The first part does not depend on h. The second is never negative and is zero only at h=x̄.
6. So S is smallest at h=x̄, the observed mean. Check with numbers: S(30)=`100+100+0=200`; S(31)=`121+81+1=203=200+3·1²`. The formula predicts exactly 3 more.

Task C: what mean imputation does to the spread.

1. Observed variance (divisor 3): deviations −10, 10, 0; squares 100, 100, 0; `200/3≈66.67`.
2. Imputed column variance (divisor 5): mean still 30; deviations −10, 0, 10, 0, 0; squares 100, 0, 100, 0, 0; `200/5=40`.
3. The sum of squares stayed 200 (the imputed entries add zeros) but the divisor grew from 3 to 5. Mean imputation always shrinks the variance this way, by the factor `|O|/m` here (3/5).

Task D: four policies and the assumption behind each.

1. **Drop rows with a missing value.** Keeps 3 of 5 rows. Assumes the dropped rows are like the kept ones. If values go missing for a reason, the kept rows are a biased sample. It also cannot predict for a new row that has a missing value.
2. **Impute the observed mean.** Keeps all rows. Assumes a missing value can be replaced by a typical one without telling the model. It shrinks the variance (Task C) and hides the fact that the value was missing.
3. **Impute the mean and add the indicator** (this lesson's policy). Keeps all rows and the fact of missingness. Assumes a linear model can use "missing" as a separate effect. It still does not recover the true values.
4. **Fill with a constant such as 0.** The mean of [20, 0, 40, 0, 30] is 18, not 30. Zero can be an observed age, such as zero years for a newborn. Without an indicator the model cannot tell an observed zero age from a missing age filled with zero. With columns `[filled_age, age_missing]`, those rows become `[0,0]` and `[0,1]`, respectively. The indicator preserves the distinction; the placeholder still does not recover the missing age.

The statistical names for "why values went missing" (as defined in section 1.2 of van Buuren's book, listed in Sources): **MCAR**, missing completely at random, "if the probability of being missing is the same for all cases"; **MAR**, missing at random, if that probability is the same only within groups defined by the observed data; **MNAR**, missing not at random, if neither holds. Under independent sampling and MCAR, the observed sample mean is unbiased for the population mean, conditional on at least one value being observed. Mean imputation leaves that observed mean unchanged. Under MNAR it can be biased, as in the asymmetric mechanism below; bias is not inevitable. For X taking −1, 0, 1 with probability 1/3 each, let missingness probabilities be 4/5, 1/10, 4/5. The observed probability masses before normalising are 1/15, 3/10, 1/15. Their weighted mean is `((−1)/15+0+1/15)/(1/15+3/10+1/15)=0`, the complete mean, even though missingness depends on X.

**In Python, line by line.** First the four policies with exact fractions.

<!-- run:ML03-13 -->
```python
from fractions import Fraction

raw = [20, None, 40, None, 30]                   # one numerical column; None means missing


def mean(xs):
    return sum(xs) / len(xs)


def pvar(xs):                                    # variance with divisor m
    mu = mean(xs)
    return sum((x - mu) ** 2 for x in xs) / len(xs)


observed = [Fraction(x) for x in raw if x is not None]
print("observed values:", [str(x) for x in observed], " mean", mean(observed), " variance", pvar(observed))

# Policy 1: drop the rows with a missing value.
print("drop rows: keeps", len(observed), "of", len(raw), "rows")

# Policy 2: impute the observed training mean h.
h = mean(observed)
imputed = [h if x is None else Fraction(x) for x in raw]
print("mean imputation: h =", h, " column", [str(x) for x in imputed], " variance", pvar(imputed))

# Policy 3: impute h and append a missingness indicator.
indicator = [int(x is None) for x in raw]
print("imputer + indicator: rows", [(str(u), b) for u, b in zip(imputed, indicator)])

# Policy 4: fill with a constant 0.
zero_filled = [Fraction(0) if x is None else Fraction(x) for x in raw]
print("fill with 0: column", [str(x) for x in zero_filled], " mean", mean(zero_filled))

# A column with no observed training value cannot define h.
try:
    mean([x for x in [None, None] if x is not None])
except ZeroDivisionError as e:
    print("all missing:", type(e).__name__, "-", e, "-> reject the fit")
```

<!-- out:ML03-13 -->
```text
observed values: ['20', '40', '30']  mean 30  variance 200/3
drop rows: keeps 3 of 5 rows
mean imputation: h = 30  column ['20', '30', '40', '30', '30']  variance 40
imputer + indicator: rows [('20', 0), ('30', 1), ('40', 0), ('30', 1), ('30', 0)]
fill with 0: column ['20', '0', '40', '0', '30']  mean 18
all missing: ZeroDivisionError - division by zero -> reject the fit
```

- Line 3: the raw column; `None` is the one missing sentinel.
- Lines 6 to 12: `mean` and `pvar` (variance with divisor m) for lists.
- Line 15: `x is not None` keeps the observed entries. `is` tests identity with the single `None` object, which is the reliable test for `None`.
- Line 16: observed mean 30, observed variance 200/3.
- Line 19: dropping rows keeps 3 of 5.
- Lines 22 to 24: h=30; imputed column `20, 30, 40, 30, 30`; its variance is 40, smaller than 200/3 (Task C).
- Lines 27 and 28: `int(x is None)` turns `True`/`False` into 1/0, the indicator; the rows print as pairs.
- Lines 31 and 32: filling with 0 moves the mean to 18.
- Lines 35 to 38: a column with no observed value: the mean divides by zero and the fit must refuse.

Then a simulation of the two missingness mechanisms on 100,000 values.

<!-- run:ML03-14 -->
```python
import numpy as np

rng = np.random.default_rng(0)
x = rng.normal(50.0, 10.0, size=100000)          # the complete values, never seen in practice
print(f"complete column: mean {x.mean():.2f}, standard deviation {x.std():.2f}")

# MCAR: every value has the same 30 percent chance of being missing.
mcar = rng.random(x.size) < 0.30
# MNAR: values above 60 go missing with probability 0.8, others with probability 0.1.
mnar = rng.random(x.size) < np.where(x > 60, 0.8, 0.1)

for name, missing in (("MCAR", mcar), ("MNAR", mnar)):
    obs = x[~missing]
    h = obs.mean()                               # the observed-mean imputer
    filled = np.where(missing, h, x)
    print(f"{name}: {missing.mean():.1%} missing | observed mean {h:.2f}"
          f" | imputed-column std {filled.std():.2f} (complete {x.std():.2f})"
          f" | mean of x among missing rows {x[missing].mean():.2f}")
```

<!-- out:ML03-14 -->
```text
complete column: mean 49.99, standard deviation 10.00
MCAR: 30.0% missing | observed mean 49.99 | imputed-column std 8.35 (complete 10.00) | mean of x among missing rows 49.98
MNAR: 21.1% missing | observed mean 47.84 | imputed-column std 7.64 (complete 10.00) | mean of x among missing rows 58.07
```

- Line 4: 100,000 complete values with mean 50 and standard deviation 10. In practice nobody sees this column; the simulation can.
- Line 8: MCAR: each value is missing with probability 0.30, whatever its size.
- Line 10: MNAR: values above 60 are missing with probability 0.8, the others with 0.1. `np.where(condition, a, b)` picks a where the condition holds and b elsewhere.
- Lines 12 to 18: the observed mean is the imputer h; `filled` puts h into every missing slot.
- Output, MCAR: 30.0 percent missing; observed mean 49.99, equal to the complete mean; the imputed column's standard deviation is 8.35 instead of 10.00 (shrunk, as Task C predicts: about √0.7·10≈8.37).
- Output, MNAR: 21.1 percent missing; observed mean 47.84, biased low; the missing rows had a true mean of 58.07, far from the 47.84 written into them.

**Picture.**

![Two panels. Left: two overlaid histograms of a column of 100,000 values, the complete values (outlined) and the values that remain observed under the MNAR mechanism (filled), with vertical lines at the complete mean 49.99 (solid) and the observed mean 47.84 (dashed); the observed histogram is missing most of its right tail above 60. Right: a histogram of the column after mean imputation under MCAR, with a tall spike at the imputed value 49.99 standing above an otherwise bell-shaped histogram.](../../../figures/ML03_missing.png)

Look at the left panel first. The outlined histogram is the complete column; the filled one is what remains observed under MNAR. Above 60 most of the mass is gone, so the dashed line (observed mean) sits left of the solid line (true mean). Then the right panel: after mean imputation under MCAR, 30 percent of the rows sit at one value, a spike in the middle of the bell. The spike is why the spread shrinks. Conclude: MCAR guarantees unbiasedness of the observed mean under the sampling conditions above; other mechanisms require analysis, and mean imputation still distorts the spread; the indicator keeps the information that the spike hides.

**Common mistake.** Testing for "missing" with a loose rule. The snippet below shows four traps.

<!-- run:ML03-15 -->
```python
import math

raw = [20, None, float("nan"), "NA", True, 30]

# A careless missing test: keep whatever Python treats as true, drop the rest.
careless = [x for x in raw if x]                       # drops None ... and would drop a real 0
print("careless filter keeps:", careless)
try:
    print("careless mean:", sum(careless) / len(careless))
except TypeError as e:
    print("careless mean:", type(e).__name__, "-", e)

print("nan == nan ?", float("nan") == float("nan"), "  math.isnan(nan) ?", math.isnan(float("nan")))
print("isinstance(True, int) ?", isinstance(True, int), "  True + 1 =", True + 1)


def validate(x):
    """One explicit sentinel (None); everything else must be a finite int or float, not a bool."""
    if x is None:
        return "missing"
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise TypeError(f"unsupported value {x!r} of type {type(x).__name__}")
    if not math.isfinite(x):
        raise ValueError(f"nonfinite value {x!r} is not the missing sentinel")
    return "observed"


for x in raw:
    try:
        print(f"{x!r:>6}: {validate(x)}")
    except (TypeError, ValueError) as e:
        print(f"{x!r:>6}: {type(e).__name__} - {e}")
```

<!-- out:ML03-15 -->
```text
careless filter keeps: [20, nan, 'NA', True, 30]
careless mean: TypeError - unsupported operand type(s) for +: 'float' and 'str'
nan == nan ? False   math.isnan(nan) ? True
isinstance(True, int) ? True   True + 1 = 2
    20: observed
  None: missing
   nan: ValueError - nonfinite value nan is not the missing sentinel
  'NA': TypeError - unsupported value 'NA' of type str
  True: TypeError - unsupported value True of type bool
    30: observed
```

- Line 6: `if x` drops `None`, but keeps `nan` (which is "truthy"), the string "NA" and `True`; it would also drop a real observed 0. The mean then fails with `TypeError` when it meets the string.
- Line 13: `nan == nan` is `False`: a NaN is not equal even to itself, so `x == float("nan")` can never detect it. Use `math.isnan`.
- Line 14: `True` is an `int` in Python and `True + 1` is 2. A boolean slipping into a numerical column is silently counted as 1.
- Lines 17 to 25: `validate` accepts exactly one sentinel, `None`, and rejects booleans (checked first, because they pass the `int` test), strings and nonfinite floats, each with a message that names the value. This is the text's rule: "Infinity, NaN, strings and booleans are not silently reinterpreted as that sentinel".

How to notice: count the values your missing test accepts and print the distinct types in the column before fitting. The repair: one sentinel, an explicit validation function, and a refusal for everything else.

**Why a researcher cares.** Large-scale data pipelines meet missing fields constantly: a web page without a title, a dialogue turn without a speaker label, a token sequence padded to a fixed length. Padding is the Transformer's version of this section. The padded positions hold a placeholder token, and a separate mask (an indicator column) tells attention and the loss to ignore them; `label_smoothed_loss` in `code/transformer.py` (line 336) takes a `pad_idx` argument and its docstring says "Padding positions ignored". Forgetting the mask is the "impute without indicator" mistake: the model treats placeholders as real data.

## Worked example: imputation, an unknown label and exact columns

Training rows (age, color) are [(1,"red"),(None,"blue"),(3,"red")]. Observed age
mean h=2. Imputed ages [1,2,3] have μ=2, v=2/3 and s=√(2/3); indicators are
[0,1,0]. Validation age None reuses h=2 and therefore scaled age zero, while
its indicator remains one. A genuine observed age 2 has the same scaled value
but indicator zero. The model can distinguish them if it uses that column.

Fit the ordered vocabulary ["blue","red"] from training labels only. Use three
columns `[color=blue,color=red,color=UNKNOWN]`; the unknown state is internal,
not a reserved raw string that can collide with an actual category. A validation
label "green" maps to [0,0,1], without expanding the vocabulary or refitting.
The training label "red" maps to [0,1,0]. The complete ordered feature vector is

`[scaled_age, age_missing, color=blue, color=red, color=UNKNOWN]`.

The missing-age/green query is `[0,1,0,0,1]`. The observed-age-2/red query is
`[0,0,0,1,0]`. A coefficient vector is meaningful only in this order. Swapping
the missingness and red columns without changing coefficients changes the function.

Raw categorical labels here are nonempty strings in a declared finite supported
alphabet; None is rejected unless a separate categorical-missing policy is
declared. Store a deterministic vocabulary ordering. Never obtain it from test
labels or depend on an unordered set's iteration order.

Full one-hot category columns always sum to one, including the unknown column.
With an intercept, that creates a dependence. The unknown column can also be
all zero in training. A reference encoding drops one known category to break
the intercept/sum dependence, but an unobserved unknown column can still be a
zero training column. A solver/pipeline must explicitly reject, drop under a
stored policy, or regularize such columns. No automatic unregularized uniqueness
claim follows from our complete encoding.

### Step by step: one-hot encoding by hand, the unknown column and the redundant column

**Column names in code.** The original example uses short names for its blue and red columns. To keep names distinct for every allowed label, the executable examples below use `color=value:<label>` for a known value and `color=unknown` for the internal state. A real label `UNKNOWN` or `UNKNOWN (internal)` therefore cannot duplicate the internal column’s name. The diagrams keep the original short display labels. These examples support nonempty strings of printable ASCII characters (character codes 32 through 126); malformed values are rejected before an unknown lookup.

This part builds the complete worked example of the section by hand (imputer, scaler, vocabulary, five named columns), then shows the dependence that a full one-hot encoding creates with an intercept, why a reference encoding removes one dependence but not the zero unknown column, and why integer codes for categories are a mistake.

**Say it aloud.**

- "One-hot encoding": a category becomes a list of 0/1 columns, one per category in the vocabulary, with exactly one 1 (the "hot" position). `color=red` is read "colour equals red", the name of the column that holds 1 when the colour is red.
- `[0,1,0,0,1]`: "scaled age zero, age missing one, blue zero, red zero, unknown one". By meaning: "an age that was missing (filled with the training mean, so scaled age zero) and a colour the training rows never contained".
- "Vocabulary": the sorted tuple of categories seen in the training rows. "Reference encoding": one-hot with one known category's column left out; that category becomes the baseline the intercept describes.
- "The columns sum to one" means: in every row, adding the category columns gives 1. Do not say "the columns are correlated": the relation is exact, not statistical.

**How to think about it.**

1. What kind of object is a vocabulary? An ordered tuple of strings, learned from training labels. It is fitted state and must be stored.
2. Why sort it? A Python `set` has no guaranteed order between runs for strings, and the column order is part of the model. `sorted(...)` gives the same order every time.
3. What happens to a label not in the vocabulary? Under this lesson's policy it activates a separate internal UNKNOWN column. Other policies exist (all zeros, as scikit-learn's `handle_unknown="ignore"` does; refuse; drop), and each is a different model. Never add the new label to the vocabulary at test time: that is fitting on test rows.
4. Why is there a dependence? Each row has exactly one hot category column, so the category columns add up to the ones column. The intercept column is a combination of other columns.
5. What does the dependence do? Many coefficient vectors give identical predictions on every row; least squares has no unique answer; a solver either refuses or picks one by its own rule.
6. What is it NOT saying? That the model is broken for prediction. Least-squares training predictions are unique, but the individual coefficients need not be. Predictions for an unseen category need a declared rule for its unidentified coefficient: Task D gives two equally fitting vectors that predict 10 and 17 on that category.

**By hand, every step.**

Task A: fit on the training rows `[(1, red), (None, blue), (3, red)]`.

1. Observed ages: 1 and 3. Imputer `h=(1+3)/2=2`.
2. Imputed ages: `[1, 2, 3]`. Mean `μ=6/3=2`.
3. Deviations `−1, 0, 1`; squares `1, 0, 1`; sum 2; `v=2/3`; `s=√(2/3)≈0.816497`.
4. Training labels: red, blue, red. Distinct labels: {blue, red}. Sorted: `("blue", "red")`.
5. Output columns, in order: `scaled_age, age_missing, color=blue, color=red, color=UNKNOWN`.

Task B: transform the query `(None, "green")`.

1. Age missing: indicator 1; filled with h=2.
2. Scaled age: `(2−2)/√(2/3)=0`.
3. "green" is not in the vocabulary: blue 0, red 0, UNKNOWN 1.
4. Vector: `[0, 1, 0, 0, 1]`.

Task C: transform the query `(2, "red")`.

1. Age observed: indicator 0. Scaled age `(2−2)/√(2/3)=0`.
2. "red" is in the vocabulary at position 2: blue 0, red 1, UNKNOWN 0.
3. Vector: `[0, 0, 0, 1, 0]`.
4. Compare Tasks B and C: the scaled ages are equal (0 and 0); the indicator separates them.

Task D: the dependence. Take four training rows with colours red, blue, red, blue and the design columns `[intercept, blue, red, UNKNOWN]`.

1. Row 1 (red): `[1, 0, 1, 0]`. Row 2 (blue): `[1, 1, 0, 0]`. Rows 3 and 4 repeat rows 1 and 2.
2. In every row, `blue + red + UNKNOWN = 1 = intercept`. So `intercept − blue − red − UNKNOWN = 0` in every row: the vector `h=(1, −1, −1, −1)` satisfies `Ah=0`.
3. The UNKNOWN column is 0 in every training row: the vector `(0, 0, 0, 1)` also satisfies `Ah=0`.
4. Four columns and two independent null directions imply rank at most `4−2=2` by rank–nullity. For the lower bound, suppose `a·intercept+b·red=0`: a blue row gives a=0; a red row then gives a+b=0, so b=0. These two columns are independent, so rank is at least 2. Together the bounds give rank exactly 2.
5. Consequence: with `θ₁=(10, 1, 3, 0)`, predictions are red `10+3=13`, blue `10+1=11`. With `θ₂=θ₁+5·(1,−1,−1,−1)=(15, −4, −2, −5)`: red `15−2=13`, blue `15−4=11`. Identical.
6. With `θ₃=θ₁+7·(0,0,0,1)=(10, 1, 3, 7)`: training predictions unchanged, but an unseen colour (`[1, 0, 0, 1]`) gets `10+7=17` instead of 10. The training data say nothing about the UNKNOWN coefficient.
7. Reference encoding: drop the blue column. Now `[intercept, red, UNKNOWN]`. The first relation of step 2 needed the blue column, so it is gone; but UNKNOWN is still a zero column, so the rank is 2 of 3. Dropping UNKNOWN as well leaves `[intercept, red]`, rank 2 of 2: full column rank.

**In Python, line by line.**

<!-- run:ML03-16 -->
```python
import math

train = [(1.0, "red"), (None, "blue"), (3.0, "red")]

# Fit, from the training rows only.
ages = [a for a, _ in train if a is not None]
h = sum(ages) / len(ages)                                  # observed-age imputer
imputed = [h if a is None else a for a, _ in train]
mu = sum(imputed) / len(imputed)
v = sum((a - mu) ** 2 for a in imputed) / len(imputed)
s = math.sqrt(v) if v > 0 else 1.0
vocabulary = tuple(sorted({c for _, c in train}))          # sorted: a deterministic order
columns = ("scaled_age", "age_missing") + tuple(f"color=value:{c}" for c in vocabulary) + ("color=unknown",)
print("h =", h, " mu =", mu, " v =", round(v, 6), " s =", round(s, 6))
print("vocabulary:", vocabulary)
print("columns:", columns)


def transform(row):
    age, color = row
    if not isinstance(color, str) or not color or not all(32 <= ord(ch) <= 126 for ch in color):
        raise ValueError("category must be a nonempty printable ASCII string")
    missing = 1 if age is None else 0
    scaled = ((h if age is None else age) - mu) / s
    one_hot = [1 if color == c else 0 for c in vocabulary]
    unknown = 1 if color not in vocabulary else 0
    return [round(scaled, 6), missing] + one_hot + [unknown]


for row in train + [(None, "green"), (2.0, "red")]:
    print(f"{str(row):16s} -> {transform(row)}")
```

<!-- out:ML03-16 -->
```text
h = 2.0  mu = 2.0  v = 0.666667  s = 0.816497
vocabulary: ('blue', 'red')
columns: ('scaled_age', 'age_missing', 'color=value:blue', 'color=value:red', 'color=unknown')
(1.0, 'red')     -> [-1.224745, 0, 0, 1, 0]
(None, 'blue')   -> [0.0, 1, 1, 0, 0]
(3.0, 'red')     -> [1.224745, 0, 0, 1, 0]
(None, 'green')  -> [0.0, 1, 0, 0, 1]
(2.0, 'red')     -> [0.0, 0, 0, 1, 0]

```

- Lines 6 to 11: the fit, from the training rows only: h, μ, v and s (with the zero-variance convention written in, though here v>0).
- Line 12: `{c for _, c in train}` is a set comprehension (the distinct labels); `sorted(...)` puts them in a fixed order; `tuple(...)` freezes it.
- Line 13: the output column names, built from the vocabulary so that names and positions can never disagree.
- `transform` unpacks the row, validates the categorical label, marks and imputes a missing age, and scales it with stored μ and s. It builds the known and unknown indicators from the stored vocabulary. It never refits. Rounding the scaled value here is for the printed demonstration; ML03-21 returns the unrounded transform.
- Output: the three training rows, then `(None, 'green') -> [0.0, 1, 0, 0, 1]` and `(2.0, 'red') -> [0.0, 0, 0, 1, 0]`, the two vectors of the text.

<!-- run:ML03-17 -->
```python
import numpy as np

# Category columns [blue, red, UNKNOWN] for four training rows: red, blue, red, blue.
C = np.array([[0, 1, 0],
              [1, 0, 0],
              [0, 1, 0],
              [1, 0, 0]], dtype=float)
ones = np.ones((4, 1))
A = np.hstack([ones, C])                                   # [intercept, blue, red, UNKNOWN]
print("row sums of the category columns:", C.sum(axis=1))
print("A has", A.shape[1], "columns; rank", np.linalg.matrix_rank(A))

# Two different coefficient vectors, identical predictions on every possible row.
theta1 = np.array([10.0, 1.0, 3.0, 0.0])
theta2 = theta1 + np.array([5.0, -5.0, -5.0, -5.0])        # add 5 to the intercept, take 5 from each category
print("theta1 predictions:", A @ theta1, "  theta2 predictions:", A @ theta2)
print("on an unseen colour [1, 0, 0, 1]:", np.array([1, 0, 0, 1.0]) @ theta1, np.array([1, 0, 0, 1.0]) @ theta2)
theta3 = theta1 + np.array([0.0, 0.0, 0.0, 7.0])          # change only the UNKNOWN coefficient
print("theta3 predictions:", A @ theta3, "  on the unseen colour:", np.array([1, 0, 0, 1.0]) @ theta3)

# Reference encoding: drop 'blue'. The intercept/sum dependence is gone, but UNKNOWN is a zero column.
A_ref = np.hstack([ones, C[:, 1:]])                        # [intercept, red, UNKNOWN]
print("drop blue: columns", A_ref.shape[1], " rank", np.linalg.matrix_rank(A_ref),
      " UNKNOWN column:", A_ref[:, 2])
A_ok = np.hstack([ones, C[:, 1:2]])                        # [intercept, red]
print("drop blue and UNKNOWN: columns", A_ok.shape[1], " rank", np.linalg.matrix_rank(A_ok))

# What lstsq does with the dependent design: the minimum-norm solution, one choice among many.
y = np.array([13.0, 11.0, 13.0, 11.0])
theta = np.linalg.lstsq(A, y, rcond=None)[0]
print("lstsq on the dependent design:", np.round(theta, 6), " predictions", np.round(A @ theta, 6))
```

<!-- out:ML03-17 -->
```text
row sums of the category columns: [1. 1. 1. 1.]
A has 4 columns; rank 2
theta1 predictions: [13. 11. 13. 11.]   theta2 predictions: [13. 11. 13. 11.]
on an unseen colour [1, 0, 0, 1]: 10.0 10.0
theta3 predictions: [13. 11. 13. 11.]   on the unseen colour: 17.0
drop blue: columns 3  rank 2  UNKNOWN column: [0. 0. 0. 0.]
drop blue and UNKNOWN: columns 2  rank 2
lstsq on the dependent design: [8. 3. 5. 0.]  predictions [13. 11. 13. 11.]
```

- Lines 4 to 9: the category block C for red, blue, red, blue and the design A with the intercept first.
- Line 10: every row of C adds to 1. Line 11: four columns but rank 2. `np.linalg.matrix_rank` counts the singular values above a tolerance (lesson 029).
- Lines 14 to 16: θ₁ and θ₂ of Task D predict the same 13, 11, 13, 11.
- Line 17: both predict 10 for an unseen colour, because the full encoding (UNKNOWN included) still adds to 1 in that row.
- Lines 18 and 19: θ₃ differs only in the UNKNOWN coefficient. Same training predictions; 17 for the unseen colour.
- Lines 22 to 26: reference encoding: rank 2 of 3 columns because UNKNOWN is all zeros; dropping UNKNOWN too gives rank 2 of 2.
- Lines 29 to 31: `lstsq` on the dependent design returns `[8, 3, 5, 0]`. Its documentation says that when "there are multiple minimizing solutions, the one with the smallest 2-norm" is returned. That is a tie-breaking rule of the solver, not something the data chose. Its UNKNOWN coefficient is 0 for the same reason, the same convention ML04 obtains from a ridge penalty.

**Picture.**

![A grid with four rows (red, blue, red, blue) and four columns labelled intercept, color=blue, color=red, color=UNKNOWN. Cells holding 1 are shaded and cells holding 0 are white, each with its number printed. A fifth column to the right, separated by a gap and labelled blue + red + UNKNOWN, shows 1 in every row, matching the intercept column, with an equals sign between them. The UNKNOWN column is all zeros and is outlined with a dashed border.](../../../figures/ML03_one_hot.png)

Read the grid row by row: each row has a 1 in the intercept column and exactly one 1 among the category columns. Then compare the column on the far right, the sum of the three category columns, with the intercept column: they are identical, which is the dependence. The dashed outline marks the UNKNOWN column, which is zero in every training row, the second dependence. Conclude: a full one-hot encoding with an intercept always has a redundant column, and an unseen-category column is unidentified by training data.

**Common mistake.** Encoding categories as integers. Red=1, blue=2, green=3 tells a linear model that green is "two steps" from red and blue lies halfway between them.

<!-- run:ML03-18 -->
```python
import numpy as np

colors = ["red", "blue", "green", "red", "blue", "green"]
y = np.array([10.0, 30.0, 12.0, 10.0, 30.0, 12.0])         # each colour has its own mean

# Mistake: integer codes red=1, blue=2, green=3 used as one numerical feature.
code = {"red": 1.0, "blue": 2.0, "green": 3.0}
A_ord = np.column_stack([np.ones(6), [code[c] for c in colors]])
th = np.linalg.lstsq(A_ord, y, rcond=None)[0]
print("integer codes: fitted line a + b*code =", np.round(th, 6), " predictions", np.round(A_ord @ th, 6))
print("integer codes: SSE =", round(float(np.sum((y - A_ord @ th) ** 2)), 6))

# Repair: one-hot columns (reference encoding: drop 'red', keep the intercept).
A_hot = np.column_stack([np.ones(6), [c == "blue" for c in colors], [c == "green" for c in colors]]).astype(float)
th = np.linalg.lstsq(A_hot, y, rcond=None)[0]
print("one-hot:       coefficients [a, blue, green] =", np.round(th, 6), " SSE =", round(float(np.sum((y - A_hot @ th) ** 2)), 6))

# Distances between encoded categories.
print("integer codes: |red - blue| =", abs(code["red"] - code["blue"]), " |red - green| =", abs(code["red"] - code["green"]))
e = {"red": np.array([1, 0, 0]), "blue": np.array([0, 1, 0]), "green": np.array([0, 0, 1])}
print("one-hot:       ||red - blue|| =", round(float(np.linalg.norm(e["red"] - e["blue"])), 6),
      " ||red - green|| =", round(float(np.linalg.norm(e["red"] - e["green"])), 6))
```

<!-- out:ML03-18 -->
```text
integer codes: fitted line a + b*code = [15.333333  1.      ]  predictions [16.333333 17.333333 18.333333 16.333333 17.333333 18.333333]
integer codes: SSE = 481.333333
one-hot:       coefficients [a, blue, green] = [10. 20.  2.]  SSE = 0.0
integer codes: |red - blue| = 1.0  |red - green| = 2.0
one-hot:       ||red - blue|| = 1.414214  ||red - green|| = 1.414214
```

- Lines 3 and 4: six rows; each colour has its own mean target (red 10, blue 30, green 12).
- Lines 7 to 11: with integer codes the model is a straight line in the code. The best line predicts 16.33, 17.33, 18.33 and its SSE is 481.33: no line through three points at codes 1, 2, 3 can go up to 30 and back down to 12.
- Lines 14 to 16: one-hot columns (reference category red) fit exactly: intercept 10 (red), blue +20, green +2, SSE 0.
- Lines 19 to 22: integer codes put red closer to blue (distance 1) than to green (distance 2). This distance check switches to **full one-hot vectors**, where every distinct pair differs in two indicator coordinates: squared distance `1²+(−1)²=2`, hence distance √2≈1.414214. The fit above uses **reference encoding**, with red dropped. Its feature vectors in columns `[blue,green]` are red `(0,0)`, blue `(1,0)` and green `(0,1)`. Red–blue and red–green then have distance 1; blue–green has distance √2. The shared intercept coordinate adds zero to every squared distance. Both encodings can fit separate category means, but their feature distances differ.

How to notice: ask whether the numbers of a column can be meaningfully subtracted. If "green minus red" means nothing, the column is categorical. The repair is one-hot (or a learned embedding), never integer codes fed in as a number.

**Why a researcher cares.** A token embedding is one-hot encoding followed by a matrix product. Multiplying the one-hot row of token k by an embedding matrix E (shape vocabulary × d_model) selects row k of E; `nn.Embedding(vocab, d_model)` in `code/03_train_tiny_gpt.py` line 59 performs that selection directly, without building the zeros. The same file shows an unknown-category policy in one line: line 101, `encode = lambda s: [stoi[c] for c in s if c in stoi]`, silently drops any character that is not in the vocabulary. That is a declared choice (drop), different from this lesson's UNKNOWN column and from an all-zeros row; a researcher must know which one a tokenizer uses, because dropping changes the length and content of the input without a trace. [Math foundations 4, section 15](../../../../tutorial/00_math_foundations_4_probability_statistics_information.md) covers categorical variables and one-hot targets.

## Interactions and polynomial features before matrix capacity

For two raw numerical fields x,u, a fixed map might output `[x,u,xu]`. In
`g=a+b x+c u+d xu`, the change per unit x at fixed u is b+du. The interaction
therefore permits an effect to vary with another recorded input. It does not
identify a causal interaction from observational data.

For one coordinate t, `[t,t²]` supplies a quadratic family
`g=a+b t+c t²`. Distinct columns are feature functions, not automatically
independent observed vectors. At training t=[−1,0,1], the three design columns
[ones,t,t²] are independent: a+b t+c t² vanishing at zero gives a=0;
vanishing at ±1 gives b+c=0 and −b+c=0, hence b=c=0.
At t=[1,1,1], all three columns are identical despite different formulas.

Construct features in a stored order BEFORE fitting the predictor. A changing
degree is model selection, even if the polynomial map itself has no fitted
moments. If degree is selected on validation, freeze it along with all transform
state before test access. Multiplication and powers can overflow for finite
inputs; reject a nonfinite result instead of silently clipping it into another
feature. Products also carry units: if x is meters and u seconds, xu is
meter-seconds, while x² is square meters. Penalties compare these units unless
a declared preprocessing/penalty convention makes them comparable.

### Step by step: polynomial features and interactions, built by hand

This part slows down the interaction `[x,u,xu]` and the slope `b+du`, the polynomial features `[t,t²]` with the independence proof at t=[−1,0,1] and the dependent design at t=[1,1,1], and then shows a fact the text only mentions: powers have wildly different scales, which is why they are standardised.

**Say it aloud.**

- `g=a+b x+c u+d xu`: "g equals a plus b x plus c u plus d x u". By meaning: "a model with an intercept and three features: x, u, and their product xu".
- "The change per unit x at fixed u is b+du": "the slope in the x direction is b plus d times u". By meaning: "how much the prediction rises when x rises by one depends on the current value of u".
- `[t,t²]` and `g=a+bt+ct²`: "t and t squared; g equals a plus b t plus c t squared". By meaning: "a quadratic curve in t, fitted as a linear model on two features". The model is linear in its coefficients a, b, c even though it is curved in t (ML02's first section).
- "Feature functions are not automatically independent observed vectors": the formulas 1, t, t² are different functions, but on a particular set of training inputs their columns of numbers may still be dependent.

**How to think about it.**

1. What is built? New columns computed from existing ones by a fixed rule: a product, a power. There is no fitted state in the rule itself.
2. What is fitted? The degree, if it is chosen on validation data: that is model selection and must be frozen before the test. The scaler applied after the powers, if any.
3. What do the new columns change? The family of functions the model can express: with xu, the effect of x can depend on u; with t², the curve can bend once.
4. What would break it? Training inputs that make the columns dependent (t=[1,1,1]); powers that overflow; powers of very different sizes that make the design ill-conditioned.
5. What are the units? If t is in metres, t² is in square metres and t⁵ in metres to the fifth. A penalty on coefficients (ML04) compares numbers in these different units unless the columns are put on a common scale.
6. What is it NOT saying? That an interaction found in data is a causal interaction. The product column lets the fitted function have a varying slope; it says nothing about mechanisms.

**By hand, every step.**

Task A: the polynomial design at t=[−1, 0, 1].

1. Row for t=−1: `[(−1)⁰, (−1)¹, (−1)²]=[1, −1, 1]`.
2. Row for t=0: `[1, 0, 0]`. (0⁰ is taken as 1 for the constant column, the usual convention for polynomial features; Python's `0 ** 0` is 1.)
3. Row for t=1: `[1, 1, 1]`.
4. Independence (the text's proof, slowed down). Suppose `a·ones + b·t + c·t² = 0` as columns, which means `a+bt+ct²=0` at each of the three inputs.
5. At t=0: `a+0+0=0`, so a=0.
6. At t=1: `b+c=0`. At t=−1: `−b+c=0`.
7. Add the two equations: `2c=0`, so c=0. Then `b=−c=0`.
8. Only a=b=c=0 works: the three columns are independent, rank 3.
9. Check by a different route: the determinant of `[[1,−1,1],[1,0,0],[1,1,1]]`, expanded along the second row: the only nonzero entry is the 1 in column 1, with sign `(−1)^(2+1)=−1` and minor `det[[−1,1],[1,1]]=−1−1=−2`; so det `=1·(−1)·(−2)=2≠0`. A nonzero determinant means independent columns (lesson 026).
10. At t=[1, 1, 1] every row is `[1, 1, 1]`: three identical columns, rank 1. The formulas differ; the numbers do not.

Task B: the interaction `g=1+2x+3u+4xu` at u=3 (Exercise 11).

1. Slope in x at fixed u: `b+du=2+4·3=14`.
2. Direct: `g(1,3)=1+2+9+12=24`; `g(2,3)=1+4+9+24=38`; change `38−24=14`. The same.
3. At u=0 the slope is `2+4·0=2`: the same step in x changes g by 2 only.

Task C: the scale of powers. For t from 0 to 10, the column t⁵ reaches `10⁵=100000` while the constant column is 1. The column norms grow by roughly a factor of ten per degree. Lesson 029's condition number measures how much a least-squares solution can be amplified by small changes; columns of wildly different sizes make it large. Two repairs: standardise each power column after building it, or standardise t first and then take powers of z (values between about −1.6 and 1.6, so their powers stay moderate).


Task D: why these two scaling repairs preserve the quadratic family in exact arithmetic.

1. Start with a frozen mean μ and scale s>0. Solve `z=(t−μ)/s` for t: multiply by s, then add μ, giving `t=μ+sz`.
2. Multiply the two factors of t²: `(μ+sz)(μ+sz)=μ²+μsz+μsz+s²z²`.
3. Combine the middle terms: `t²=μ²+2μsz+s²z²`.
4. Substitute into `a+bt+ct²` and group the constant, z and z² terms: `(a+bμ+cμ²)+(bs+2cμs)z+(cs²)z²`. Say: "the same quadratic in a different basis; its intercept and both weights change together."
5. Conversely, `z=(t−μ)/s` and `z²=(t²−2μt+μ²)/s²` express the new columns using `1,t,t²`. Division is allowed because s>0. Thus both sets of columns span the same functions. With μ=2, s=2, `1+2t+3t²` becomes `17+28z+12z²`; at t=4 and z=1 both give 57.
6. For the other repair, standardise each power separately: `q₁=(t−μ₁)/s₁`, `q₂=(t²−μ₂)/s₂`, with frozen positive scales. Substituting `t=μ₁+s₁q₁` and `t²=μ₂+s₂q₂` gives `(a+bμ₁+cμ₂)+(bs₁)q₁+(cs₂)q₂`. The inverse formulas recover q₁ and q₂, so this also preserves the family when the intercept is kept. A zero scale requires a separate convention, not division by zero.

The designs can have different condition numbers while representing the same quadratic functions. This argument does not claim that equal coefficient penalties or a solver's tie-break are preserved. For higher powers, expanding `(μ+sz)^k` gives lower powers of z plus the nonzero leading term `s^k z^k`; one can recover the coefficients successively from highest degree down.

**In Python, line by line.** This exact symbolic check expands the square and verifies the numerical example for every t.

<!-- run:ML03-33 -->
```python
import sympy as sp

t, z, mu, s = sp.symbols("t z mu s", nonzero=True)
print("t squared in z coordinates:", sp.expand((mu + s*z)**2))
g_raw = 1 + 2*t + 3*t**2
g_z = sp.expand(g_raw.subs(t, 2 + 2*z))
print("raw model:", g_raw, "rewritten:", g_z)
print("at t=4, z=1:", g_raw.subs(t, 4), g_z.subs(z, 1))
print("identity difference:", sp.simplify(g_raw - g_z.subs(z, (t-2)/2)))
```

<!-- out:ML03-33 -->
```text
t squared in z coordinates: mu**2 + 2*mu*s*z + s**2*z**2
raw model: 3*t**2 + 2*t + 1 rewritten: 12*z**2 + 28*z + 17
at t=4, z=1: 57 57
identity difference: 0
```

- `sp.symbols` creates symbols; `sp.expand` multiplies out the square without decimal rounding.
- `g_raw.subs(t, 2 + 2*z)` replaces t by the new coordinate formula. Expanding gives the new coefficients.
- The two substitutions check the input t=4, z=1. The final `simplify` substitutes back and gives zero, checking the whole polynomial identity by a second route.

**In Python, line by line.**

<!-- run:ML03-19 -->
```python
import numpy as np

# Polynomial features by hand: each value t becomes the row [1, t, t^2].
t_train = [-1, 0, 1]
rows = []
for t in t_train:
    row = [t ** 0, t ** 1, t ** 2]
    rows.append(row)
    print("t =", t, "-> [1, t, t^2] =", row)
A = np.array(rows, dtype=float)
print("design shape", A.shape, " rank", np.linalg.matrix_rank(A), " determinant", round(np.linalg.det(A), 6))
print("np.vander(t, 3, increasing=True) gives the same rows:", np.array_equal(np.vander(t_train, 3, increasing=True), A))

# The same formulas on t = [1, 1, 1]: three identical columns.
A_same = np.vander([1, 1, 1], 3, increasing=True)
print("t = [1, 1, 1] design:", A_same.tolist(), " rank", np.linalg.matrix_rank(A_same))

# An interaction feature: g = 1 + 2x + 3u + 4xu.
def g(x, u):
    return 1 + 2 * x + 3 * u + 4 * x * u


u = 3
print("g(1, 3) =", g(1, u), " g(2, 3) =", g(2, u), " change =", g(2, u) - g(1, u), " slope b + d*u =", 2 + 4 * u)
print("at u = 0 the same step in x changes g by", g(2, 0) - g(1, 0))
```

<!-- out:ML03-19 -->
```text
t = -1 -> [1, t, t^2] = [1, -1, 1]
t = 0 -> [1, t, t^2] = [1, 0, 0]
t = 1 -> [1, t, t^2] = [1, 1, 1]
design shape (3, 3)  rank 3  determinant 2.0
np.vander(t, 3, increasing=True) gives the same rows: True
t = [1, 1, 1] design: [[1, 1, 1], [1, 1, 1], [1, 1, 1]]  rank 1
g(1, 3) = 24  g(2, 3) = 38  change = 14  slope b + d*u = 14
at u = 0 the same step in x changes g by 2
```

- Lines 4 to 9: the loop builds one row `[t**0, t**1, t**2]` per input and prints it. `**` is Python's power operator.
- Lines 10 and 11: the design has shape (3, 3), rank 3 and determinant 2.0.
- Line 12: `np.vander(t, 3, increasing=True)` builds the same matrix in one call ("Vandermonde matrix": the matrix of successive powers).
- Lines 15 and 16: at t=[1, 1, 1] the rank is 1.
- Lines 18 to 25: the interaction model; at u=3 the change is 14, equal to `b+du`; at u=0 it is 2.

<!-- run:ML03-20 -->
```python
import numpy as np

t = np.arange(0.0, 11.0)                                  # 11 inputs, 0 to 10 (say, metres)
print(" degree | largest column norm | cond(raw powers) | cond(powers, then standardize columns)"
      " | cond(standardize t, then powers)")
for degree in range(1, 6):
    P = np.vander(t, degree + 1, increasing=True)          # columns 1, t, t^2, ..., t^degree
    norms = np.linalg.norm(P, axis=0)
    after = P.copy()
    after[:, 1:] = (P[:, 1:] - P[:, 1:].mean(axis=0)) / P[:, 1:].std(axis=0)
    z = (t - t.mean()) / t.std()
    first = np.vander(z, degree + 1, increasing=True)
    print(f"{degree:7d} | {norms.max():19.1f} | {np.linalg.cond(P):16.3g} | {np.linalg.cond(after):38.3g}"
          f" | {np.linalg.cond(first):32.3g}")
```

<!-- out:ML03-20 -->
```text
 degree | largest column norm | cond(raw powers) | cond(powers, then standardize columns) | cond(standardize t, then powers)
      1 |                19.6 |             11.3 |                                      1 |                                1
      2 |               159.2 |              131 |                                    7.3 |                             2.79
      3 |              1406.6 |         1.62e+03 |                                   44.9 |                             6.15
      4 |             12951.1 |         2.28e+04 |                                    269 |                             15.4
      5 |            122124.3 |         3.66e+05 |                               1.66e+03 |                             41.2
```

- Line 3: eleven inputs 0, 1, …, 10.
- Line 7: `np.vander(t, degree + 1, increasing=True)` gives the columns 1, t, …, t^degree.
- Line 8: the norm of each column; the table shows the largest.
- Lines 9 and 10: standardise every power column (not the ones column) after building it.
- Lines 11 and 12: standardise t first, then take powers.
- Lines 13 and 14: `np.linalg.cond` is the 2-norm condition number (largest singular value over smallest).
- Output: at degree 5 the raw design has condition number 3.66·10⁵; standardising the columns afterwards brings it to 1.66·10³; standardising t first brings it to 41.2.

**Picture.**

![Two panels. Left: the three feature functions 1 (a flat line), t (a straight line) and t squared (a parabola) drawn for t from −1.5 to 1.5, with distinct line styles; at the training inputs t = −1, 0, 1 vertical dotted lines and markers show the values that become the rows of the design matrix, printed along the top of the panel as [1, −1, 1], [1, 0, 0], [1, 1, 1]. Right: condition number of the polynomial design against degree 1 to 5 on a logarithmic vertical axis, three lines with different markers: raw powers of t from 0 to 10 rising to about 3.7e5, powers then standardised columns rising to about 1.7e3, and standardise-first rising to about 41.](../../../figures/ML03_poly.png)

Left panel first: each curve is one feature function. A training input picks one value from each curve, and those values form one row of the design matrix; the three dotted verticals give the three rows of Task A. Right panel: the vertical axis is logarithmic, so adjacent labelled major grid lines differ by a factor of ten; the minor lines mark intermediate values. The raw powers climb by about a factor of ten per degree; the two standardised versions climb far more slowly, and standardising before taking powers is best. Conclude: polynomial features are easy to build and easy to make numerically fragile; scale before you raise to powers.

**Common mistake.** Building polynomial features on raw inputs with large values and passing them to an optimizer or a solver. Snippet ML03-20 shows the symptom: a condition number of 3.66·10⁵ at degree 5 on inputs only as large as 10; with inputs in the thousands, `t**5` can exceed 10¹⁵ and worsen the design’s conditioning. That magnitude is not a float64 failure threshold: at t=2000, the entries [1, 2000, 4000000, 8000000000, 16000000000000, 32000000000000000] are distinct and each is exactly representable in float64. How to notice: print the column norms, singular values and `np.linalg.cond` of the design, and inspect the solver’s numerical-rank threshold. The repair: standardise t on the training rows, then build powers of z, and store μ, s and the degree with the model.

**Why a researcher cares.** Fixed feature maps are everywhere in Transformers. The sinusoidal positional encoding in `code/transformer.py`, lines 226 to 238, is a feature map with no fitted state: position pos becomes the vector of `sin(pos/10000^(2i/D))` and `cos(…)` values, chosen so that the features of different positions stay on a common scale between −1 and 1, unlike raw powers of pos. Interactions appear too: the SwiGLU feed-forward block in `code/lab_gpt/my_gpt.py`, line 94, computes `F.silu(self.w1(x)) * self.w3(x)`, an elementwise product of two learned features, which lets one feature switch another on or off, the role xu plays in this section. ML04 uses polynomial degree as its example of capacity.

## Ownership, shape and pipeline state

A training array is a value with a shape and storage owner, not just a variable
name. A fitted state stores owned numeric means/scales, vocabulary tuples,
input/output column schemas, missing/unknown/zero-variance policies, operation
order and a training fingerprint. It must not retain a mutable alias to caller
rows or derive a mean later from a stored caller-owned view.

Transform requires the exact raw schema and order, then returns a new numerical
matrix and its ordered column names. Reject ragged rows, wrong width, unsupported
types/sentinels, nonfinite numeric fields and arithmetic failures. It must leave
caller rows and fitted state unchanged. An empty application batch can be
supported only with an explicit `(0,d_out)` shape; fitting still requires a
nonempty training batch. A project proposal must choose that contract rather
than infer a width from a missing first row.

Example ownership invariant: fit on [0,2,4], obtaining μ=2,s=√(8/3). Change the
caller list afterward to [100,2,4]. A correct fitted snapshot still transforms
query 10 to 2√6. An alias-based negative control that recomputes moments now has
μ=106/3 and a different result, so it is another learned rule. The source mutation
does not legitimately update the already fitted model.

### Step by step: a fit/transform object that owns its statistics

This part writes the object the section describes: it learns its numbers from training rows only, copies them so later edits to the caller’s rows cannot change them, stores the schema and a fingerprint, saves and loads its state exactly, rejects malformed rows, and refuses to transform before it has been fitted. Then it runs the text's ownership example (fit on [0, 2, 4], change the caller's list to [100, 2, 4]) against a deliberately wrong object that keeps an alias.

**Say it aloud.**

- "Snapshot": "a copy of the learned numbers, taken at fit time and reused unchanged". This example isolates those numbers from the caller’s rows; its public `state` dictionary and attributes remain mutable. Treat them as read-only. It does not enforce an immutable interface. "Alias": "a second name for the same object in memory" (lesson 033). An alias of the caller's list sees every change the caller makes.
- "Training fingerprint": "a short code computed from the copied float values, used as a record of the fit, with possible collisions". In the snippet it is the first 16 hexadecimal digits of a SHA-256 hash.
- "Refuses to transform before fit": "raises an error with a message, instead of returning numbers computed from nothing".
- `(0,d_out)`: "zero by d out", an empty table that still says how many columns it would have.
- Do not say "the scaler remembers the training data". A correct scaler remembers numbers derived from the training data (μ, s, m, a fingerprint), not the rows.

**How to think about it.**

1. What is the state? The schema (column names and order), m, the means, the scales, the zero-variance flags and the fingerprint. Everything else in the object is behaviour.
2. Who owns it? The object, through values that are copies (floats inside tuples). No list or array that the caller holds may be part of the state.
3. When is the state created? Once, in `fit`. `transform` reads it and never writes it.
4. What can go wrong between fit and use? The caller edits its rows; someone calls `transform` first; a row arrives with the wrong width, a `nan` or a boolean; the state is saved with rounded decimals and loaded back slightly different.
5. What is the test of correctness? The text's invariant: after fitting on [0, 2, 4], query 10 maps to 2√6≈4.898979 no matter what happens to the caller's list.
6. What is this NOT saying? That ownership makes the transform statistically good. It makes it reproducible and auditable, which is a precondition for any later claim.

**By hand, every step.** The text's ownership example.

1. Fit on [0, 2, 4]: μ=2, s=√(8/3)≈1.632993 (Task A of the units part).
2. Query 10: `z=(10−2)/√(8/3)=2√6≈4.898979` (six decimal places; the stored scale is not rounded).
3. The caller changes its first row to 100: the caller's list is now [100, 2, 4].
4. Correct object: its stored μ and s did not change, so query 10 still gives 4.898979.
5. Aliasing object: it recomputes from the list it points to, which is now [100, 2, 4]. Mean: `(100+2+4)/3=106/3≈35.333333`. Deviations: `100−106/3=194/3`, `2−106/3=−100/3`, `4−106/3=−94/3`. Squares: `37636/9`, `10000/9`, `8836/9`; sum `56472/9`; divided by 3: `56472/27≈2091.56`; s≈45.733528. Query: `(10−106/3)/√(56472/27)≈−0.553934` (six decimal places, with no intermediate rounding).
6. The two objects agreed before the edit and disagree after it. The text calls the second one "another learned rule".

**In Python, line by line.** The object first. It is long; read it in blocks. A class bundles state and methods (functions attached to an object). Calling `OwnedStandardizer(["age"])` creates an instance and calls `__init__` to initialise it. In `scaler.fit(rows)`, Python supplies `scaler` as the first argument, conventionally named `self`; `self.state` is that instance’s state. The `@classmethod` decorator makes Python pass the class itself as the first argument, named `cls`, to `from_json`. Thus `cls(s["columns"])` constructs a new scaler while loading. Review [lesson 060 on classes](../../../lessons/07_scientific_python/060_classes_methods_and_object_contracts.md) for the full syntax. The loader here reads trusted text produced by `to_json`; it is not a validator for arbitrary external checkpoints.

<!-- run:ML03-21 -->
```python
import hashlib
import json
import math

import numpy as np


class NotFittedError(RuntimeError):
    """Raised when transform is called before fit."""


class OwnedStandardizer:
    """Train-only standardizer that owns its statistics (divisor m; s = 1 when v = 0)."""

    def __init__(self, columns):
        self.columns = tuple(columns)            # the input schema, frozen
        self.state = None                        # nothing learned yet

    def _check(self, rows):
        out = []
        for i, row in enumerate(rows):
            if len(row) != len(self.columns):
                raise ValueError(f"row {i} has {len(row)} values; schema {self.columns} needs {len(self.columns)}")
            for x in row:
                if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
                    raise ValueError(f"row {i}: unsupported value {x!r}")
            out.append([float(x) for x in row])  # a copy: later caller changes cannot reach it
        return out

    def fit(self, rows):
        if self.state is not None:
            raise RuntimeError("already fitted; make a new object to fit again")
        data = self._check(rows)
        if not data:
            raise ValueError("fit needs at least one training row")
        m = len(data)
        mus, scales, flags = [], [], []
        for j in range(len(self.columns)):
            col = [row[j] for row in data]
            constant = all(x == col[0] for x in col)
            if constant:
                mu, v = col[0], 0.0              # exact moments of identical copied values
            else:
                values = np.array(col, dtype=float)
                operation = "mean"
                try:
                    with np.errstate(over="raise", under="raise", invalid="raise", divide="raise"):
                        mu = float(values.mean())
                        operation = "centering"
                        deviations = values - mu
                        operation = "squared deviations"
                        squares = np.square(deviations)
                        operation = "variance mean"
                        v = float(squares.mean())
                except FloatingPointError as e:
                    raise ValueError(f"column {self.columns[j]}: {operation} arithmetic failure ({e})") from e
                if v <= 0:
                    raise ValueError(f"column {self.columns[j]}: nonpositive variance for unequal values")
            if not (math.isfinite(mu) and math.isfinite(v)):
                raise ValueError(f"column {self.columns[j]}: nonfinite statistics")
            mus.append(mu)
            scales.append(math.sqrt(v) if v > 0 else 1.0)
            flags.append(constant)
        fingerprint = hashlib.sha256(repr(data).encode()).hexdigest()[:16]
        self.state = {"columns": self.columns, "m": m, "mean": tuple(mus), "scale": tuple(scales),
                      "zero_training_variance": tuple(flags), "fingerprint": fingerprint}
        return self

    def transform(self, rows):
        if self.state is None:
            raise NotFittedError("call fit on training rows before transform")
        data = np.array(self._check(rows), dtype=float).reshape(-1, len(self.columns))
        out = np.empty_like(data)                # a new array, never caller storage
        for j, name in enumerate(self.columns):
            operation = "centering"
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise", under="raise"):
                    centered = data[:, j] - self.state["mean"][j]
                    operation = "scaling"
                    out[:, j] = centered / self.state["scale"][j]
            except FloatingPointError as e:
                raise ValueError(f"column {name}: {operation} arithmetic failure") from e
            if not np.isfinite(out[:, j]).all():
                raise ValueError(f"column {name}: nonfinite transformed values")
        return out

    def to_json(self):
        s = dict(self.state)
        s["mean"] = [x.hex() for x in s["mean"]]     # float.hex: exact, round-trips bit for bit
        s["scale"] = [x.hex() for x in s["scale"]]
        return json.dumps(s, sort_keys=True)

    @classmethod
    def from_json(cls, text):
        s = json.loads(text)
        obj = cls(s["columns"])
        obj.state = {"columns": tuple(s["columns"]), "m": s["m"],
                     "mean": tuple(float.fromhex(x) for x in s["mean"]),
                     "scale": tuple(float.fromhex(x) for x in s["scale"]),
                     "zero_training_variance": tuple(s["zero_training_variance"]),
                     "fingerprint": s["fingerprint"]}
        return obj


scaler = OwnedStandardizer(["age"])
try:
    scaler.transform([[10]])
except NotFittedError as e:
    print("before fit:", type(e).__name__, "-", e)

caller_rows = [[0], [2], [4]]
scaler.fit(caller_rows)
print("state:", scaler.state)
print("query 10 ->", scaler.transform([[10]]).ravel(), " 2*sqrt(6) =", 2 * math.sqrt(6))

caller_rows[0][0] = 100                          # the caller edits its own list after the fit
print("after the caller changes its rows to", caller_rows, "-> query 10 ->", scaler.transform([[10]]).ravel())

saved = scaler.to_json()
print("saved:", saved)
loaded = OwnedStandardizer.from_json(saved)
same = np.array_equal(loaded.transform([[10], [-3.5]]), scaler.transform([[10], [-3.5]]))
print("loaded object gives bit-identical outputs:", same)

for bad in ([[1, 2]], [[float("nan")]], [[True]]):
    try:
        scaler.transform(bad)
    except ValueError as e:
        print("rejected:", e)

for rows in ([[-1e-200], [1e-200]], [[1e200], [-1e200]],
             [[0.0], [1e-161], [2e-161]], [[-2.0**-537], [0.0], [2.0**-537]]):
    try:
        OwnedStandardizer(["age"]).fit(rows)
    except ValueError as e:
        print("rejected fit:", e)
try:
    OwnedStandardizer(["age"]).fit([[0.0], [1.0]]).transform([[1e308]])
except ValueError as e:
    print("rejected transform:", e)
print("constant column:", OwnedStandardizer(["age"]).fit([[7], [7]]).transform([[7], [9]]).ravel())
decimal_constant = OwnedStandardizer(["age"]).fit([[0.1], [0.1], [0.1]])
print("constant 0.1: mean", decimal_constant.state["mean"], "scale", decimal_constant.state["scale"],
      "flag", decimal_constant.state["zero_training_variance"],
      "training z", decimal_constant.transform([[0.1], [0.1], [0.1]]).ravel())
```

<!-- out:ML03-21 -->
```text
before fit: NotFittedError - call fit on training rows before transform
state: {'columns': ('age',), 'm': 3, 'mean': (2.0,), 'scale': (1.632993161855452,), 'zero_training_variance': (False,), 'fingerprint': '1be3958673d05e58'}
query 10 -> [4.89897949]  2*sqrt(6) = 4.898979485566356
after the caller changes its rows to [[100], [2], [4]] -> query 10 -> [4.89897949]
saved: {"columns": ["age"], "fingerprint": "1be3958673d05e58", "m": 3, "mean": ["0x1.0000000000000p+1"], "scale": ["0x1.a20bd700c2c3ep+0"], "zero_training_variance": [false]}
loaded object gives bit-identical outputs: True
rejected: row 0 has 2 values; schema ('age',) needs 1
rejected: row 0: unsupported value nan
rejected: row 0: unsupported value True
rejected fit: column age: squared deviations arithmetic failure (underflow encountered in square)
rejected fit: column age: squared deviations arithmetic failure (overflow encountered in square)
rejected fit: column age: squared deviations arithmetic failure (underflow encountered in square)
rejected fit: column age: variance mean arithmetic failure (underflow encountered in scalar divide)
rejected transform: column age: scaling arithmetic failure
constant column: [0. 2.]
constant 0.1: mean (0.1,) scale (1.0,) flag (True,) training z [0. 0. 0.]

```

- `NotFittedError` names the before-fit error; it subclasses `RuntimeError` so callers can catch it separately.
- `__init__` stores the positional schema as a tuple and marks the state as absent. `_check` checks width, types and finiteness, then copies each value to a float.
- `fit` rejects a second fit and empty training data. For each column it first compares the copied floats. If they all equal c, the exact mean is `(mc)/m=c`, each deviation is `c−c=0`, and the variance is zero. It stores μ=c, s=1 and a true flag directly. This matters even for `[0.1,0.1,0.1]`: computing `sum(col)/m` first gives `0.10000000000000002` here. The mean error is exactly 2⁻⁵⁶, which would produce a false positive variance and training z values all −1. The direct constant branch gives zeros, as the final probe shows.
- For unequal values, `fit` computes the mean, deviations, squares and variance mean with NumPy under `np.errstate`. The name `operation` changes before each stage so a failure identifies its source. The policy rejects every signalled underflow, conservatively refusing that arithmetic range instead of accepting a distorted basis. It also rejects overflow, nonfinite statistics and nonpositive computed variance. This is a range check, not a guarantee of exact moments for arbitrary floats.
- A positive computed variance is not enough: for `[0,r,2r]` with r the copied float `1e-161`, the exact variance is `2r²/3`, so exact z values are `−√(3/2),0,√(3/2)`. Unchecked squares give a positive variance but z≈`[−1.247774,0,1.247774]`, whose mean square is approximately 1.037960. Checked squaring rejects this case. The probe with r=2⁻⁵³⁷ has representable squared deviations, but their mean underflows; it checks the reduction separately.
- The fingerprint hashes the copied float representation. Equal representations give equal fingerprints; distinct ones can collide because only 16 hexadecimal digits (64 bits) are retained. Even before hashing, `2**53` and `2**53+1` both convert to `9007199254740992.0`. This is a diagnostic record, not proof of raw-data identity.
- The state holds floats inside tuples, but the dictionary and attributes are public and mutable. For example, replacing the learned mean by `(0.0,)` after fitting [0, 2, 4] changes query 10 from approximately 4.898979 to 6.123724. Copying the caller’s rows prevents aliasing; it does not forbid deliberate state edits.
- `transform` rejects calls before fit and checks each row. `reshape` preserves the declared column count for an empty batch. Each column is centered and scaled under `np.errstate`; arithmetic failures name the column and operation. A final finiteness check precedes returning the new array. The finite query 10³⁰⁸ with scale 0.5 would overflow, so it is rejected.
- `to_json` uses `float.hex` to preserve the stored binary values. The scale is a float approximation to √(8/3), not that irrational number exactly. `from_json` creates a new instance and uses `float.fromhex` to recover those same floats.
- The demonstration fits [0, 2, 4], changes the caller’s rows, and shows unchanged query output. Save/load gives bit-identical outputs. The last probes reject malformed rows, underflow during squaring or variance reduction, fit overflow and transform overflow. Constant columns use s=1 because their copied values are equal, including the repeated decimal 0.1 case.

**Picture.**

![A flow diagram. On the left, a box of training rows feeds an arrow labelled fit, read once, into a central box labelled frozen state listing columns, m, mean, scale, zero-variance flags and fingerprint. From the state box, arrows labelled transform go to three output boxes for training, validation and test rows. A dashed orange arrow curving from the test rows back to the training rows is marked with a large X and labelled leak: never fit on these rows. A small box under the state shows save and load as float.hex text.](../../../figures/ML03_fit_transform.png)

Start at the left: training rows enter `fit` once. Everything the transform will ever use sits in the centre box. Follow the solid arrows to the right: the same frozen state is applied to training, validation and test rows. The dashed arrow with the cross is the leak of the units part: validation or test rows flowing back into `fit`. The small box under the state is the saved form; loading it rebuilds the same state bit for bit. Conclude: the state is the model's preprocessing; it is created once from training rows and only read afterwards.

**Common mistake.** Storing a reference instead of a copy.

<!-- run:ML03-22 -->
```python
import math

import numpy as np


class AliasingStandardizer:
    """Negative control: keeps a reference to the caller's list and recomputes at transform time."""

    def fit(self, column):
        self.column = column                     # no copy: an alias of the caller's list
        return self

    def transform(self, x):
        m = len(self.column)
        mu = sum(self.column) / m
        s = math.sqrt(sum((c - mu) ** 2 for c in self.column) / m)
        return mu, (x - mu) / s


caller = [0, 2, 4]
bad = AliasingStandardizer().fit(caller)
print("before the caller's edit: (mu, z) =", bad.transform(10))
caller[0] = 100
mu, z = bad.transform(10)
print("after the caller's edit:  mu =", mu, "=", "106/3 ~", round(106 / 3, 6), " z =", round(z, 6))
print("same object?", bad.column is caller)

# The NumPy version of the same trap: a slice is a view that shares memory with its parent.
X = np.array([[0.0, 1.0], [2.0, 1.0], [4.0, 1.0]])
col_view = X[:, 0]                               # a view, not a copy
col_copy = X[:, 0].copy()                        # owned storage
X[0, 0] = 100.0                                  # in-place edit of the parent
print("view:", col_view, " shares memory:", np.shares_memory(col_view, X))
print("copy:", col_copy, " shares memory:", np.shares_memory(col_copy, X))
```

<!-- out:ML03-22 -->
```text
before the caller's edit: (mu, z) = (2.0, 4.898979485566356)
after the caller's edit:  mu = 35.123456789005336 = 106/3 ~ 35.333333  z = -0.553934
same object? True
view: [100.   2.   4.]  shares memory: True
copy: [0. 2. 4.]  shares memory: False
```

- Lines 9 to 11: `fit` stores the caller's list itself (`self.column = column`), an alias.
- Lines 13 to 17: `transform` computes μ and s now, from whatever the list holds now.
- Lines 20 to 22: before the edit the answer is correct: μ=2.0, z≈4.898979.
- Lines 23 to 25: after `caller[0] = 100`, μ=106/3≈35.333333 and z≈−0.553934, the numbers of step 5 above.
- Line 26: `bad.column is caller` is `True`: one list, two names.
- Lines 29 to 34: the NumPy version: `X[:, 0]` is a view that shares memory with X, so an in-place edit of X shows through it (`[100. 2. 4.]`); `.copy()` makes owned storage that keeps `[0. 2. 4.]`. `np.shares_memory` answers the question directly.

How to notice: change the training data after fitting, as this snippet does, and check that the transform's output does not move; or test `np.shares_memory(state_array, caller_array)`. The repair: copy into new floats or tuples at fit time (line 27 of ML03-21), or `.copy()` for arrays.

**Why a researcher cares.** Saving and loading fitted state is how every trained model is shipped. A checkpoint holds weights, and it must also hold the preprocessing state (a tokenizer's vocabulary, normalisation statistics, BatchNorm's running estimates) in exact form; a model loaded with a vocabulary rebuilt from slightly different text maps characters to the wrong embedding rows. PyTorch's BatchNorm keeps its running mean and variance as buffers that are saved with the weights, and its documentation states that "during training this layer keeps running estimates of its computed mean and variance, which are then used for normalization during evaluation": a fit/transform split, built into a layer. The interface of this snippet (`fit`, `transform`, an error before fitting) is the one scikit-learn's preprocessing classes use.

## Python translation and proposal handoff

This hand-only block constructs the missingness features above. It is not a
complete fitted pipeline API and does not create any random/study records.

```python
from fractions import Fraction
raw = [1, None, 3]
observed = [Fraction(x) for x in raw if x is not None]
imputer = sum(observed) / len(observed)
imputed = [imputer if x is None else Fraction(x) for x in raw]
missing = [int(x is None) for x in raw]
mean = sum(imputed) / len(imputed)
variance = sum((x-mean)**2 for x in imputed) / len(imputed)
print(imputer, imputed, missing, mean, variance)
```

Expected imputer/mean 2, imputed [1,2,3], indicator [0,1,0], variance 2/3.
The published [learner guide](../projects/02_feature_pipeline/README.md) supplies
the actual complete pipeline tutorial, code and retained ownership evidence. The
historical proposal (not included in public edition)
retains its intended schemas and review controls as a separate artifact. Numerical agreement of a
browser table with these hand values is a check, not a proof or prediction result.

### Step by step: the hand-only block, run and read line by line

This part runs the original block exactly as printed above, explains every line, compares its printed output with the sentence "Expected imputer/mean 2, imputed [1,2,3], indicator [0,1,0], variance 2/3", and then rewrites it with NumPy so that the two kinds of code can be compared.

**Say it aloud.**

- `observed = [Fraction(x) for x in raw if x is not None]`: "observed is the list of Fraction of x, for x in raw, if x is not None". By meaning: "keep the observed entries, as exact fractions".
- `imputed = [imputer if x is None else Fraction(x) for x in raw]`: "for each x in raw: the imputer if x is None, otherwise Fraction of x". By meaning: "fill each missing slot with the training imputer".
- `missing = [int(x is None) for x in raw]`: "int of x is None, for x in raw": the indicator column.
- Do not read `x is not None` as "x is not zero". `None` and `0` are different values; `is not None` tests only for the sentinel.

**How to think about it.**

1. What does each name hold after its line? Follow the table in the by-hand part.
2. Which lines are "fit" and which are "transform"? Lines 3, 4, 7 and 8 compute fitted numbers (imputer, mean, variance) from the training column; lines 5 and 6 apply them to the same rows. On new rows only lines 5 and 6 (and the scaling) would run, with the stored numbers.
3. Why `Fraction`? So that the printed variance is exactly `2/3`, not a rounded decimal; exact arithmetic is the check against which the float version is compared.
4. What is the block NOT? A pipeline: it has no stored state, no schema, no validation and no unknown-category handling. ML03-21 supplies stored numerical scaling state, a positional input schema and numerical validation. It does not implement an imputer or an unknown-category encoder. The linked [complete pipeline guide](../projects/02_feature_pipeline/README.md) explains their composition.

**By hand, every step.** Trace the names.

1. `raw = [1, None, 3]`.
2. `observed = [Fraction(1), Fraction(3)]` (the `None` is skipped).
3. `imputer = (1+3)/2 = 2`.
4. `imputed = [1, 2, 3]` (the `None` slot gets 2).
5. `missing = [0, 1, 0]`.
6. `mean = (1+2+3)/3 = 2`.
7. `variance = ((1−2)²+(2−2)²+(3−2)²)/3 = (1+0+1)/3 = 2/3`.
8. Check by a different route: the observed mean of {1, 3} is 2, and filling with the mean cannot move the mean, so `mean = imputer = 2` (as the text says, "imputer/mean 2").

**In Python, line by line.** The original block, unchanged:

<!-- run:ML03-23 -->
```python
from fractions import Fraction
raw = [1, None, 3]
observed = [Fraction(x) for x in raw if x is not None]
imputer = sum(observed) / len(observed)
imputed = [imputer if x is None else Fraction(x) for x in raw]
missing = [int(x is None) for x in raw]
mean = sum(imputed) / len(imputed)
variance = sum((x-mean)**2 for x in imputed) / len(imputed)
print(imputer, imputed, missing, mean, variance)
```

<!-- out:ML03-23 -->
```text
2 [Fraction(1, 1), Fraction(2, 1), Fraction(3, 1)] [0, 1, 0] 2 2/3
```

- Line 1: imports the exact rational type.
- Line 2: the raw training column with one missing entry.
- Line 3: the observed entries as fractions.
- Line 4: the imputer, `sum(...)/len(...)`, prints as `2`.
- Line 5: the imputed column. It prints as `[Fraction(1, 1), Fraction(2, 1), Fraction(3, 1)]`: when Python prints a list it shows each element's `repr` (the form that could recreate it), and `Fraction(1, 1)` is the repr of the fraction 1. The values are the expected `[1, 2, 3]`.
- Line 6: the indicator `[0, 1, 0]`; `int(True)` is 1.
- Lines 7 and 8: mean `2` and variance `2/3` with divisor `len(imputed)=3`. A single Fraction prints with `str`, hence `2` and `2/3`.
- Line 9: one `print` with five values separated by spaces. The output agrees with the sentence under the block.

Now the NumPy version, which also builds the scaled column of the worked example:

<!-- run:ML03-24 -->
```python
import math
from fractions import Fraction

import numpy as np

raw = [1, None, 3]

# The same features with NumPy floats; None becomes an explicit boolean mask first.
mask = np.array([x is None for x in raw])                  # True where missing
values = np.array([0.0 if x is None else float(x) for x in raw])
imputer = values[~mask].mean()                             # mean of the observed entries only
imputed = np.where(mask, imputer, values)
indicator = mask.astype(int)
mean, scale = imputed.mean(), imputed.std()                # divisor m (ddof=0)
scaled = (imputed - mean) / scale
print("imputed", imputed, " indicator", indicator, " mean", mean, " variance", round(imputed.var(), 12))
print("feature matrix [scaled_age, age_missing]:")
print(np.column_stack([scaled, indicator]).round(6))

# Check the float variance against the exact value 2/3.
print("exact 2/3 =", Fraction(2, 3), " float variance - 2/3 =", imputed.var() - 2 / 3,
      " sqrt(3/2) =", round(math.sqrt(1.5), 6))
print("with np.nan as the sentinel, mean of [1, nan, 3]:", np.array([1.0, np.nan, 3.0]).mean())
```

<!-- out:ML03-24 -->
```text
imputed [1. 2. 3.]  indicator [0 1 0]  mean 2.0  variance 0.666666666667
feature matrix [scaled_age, age_missing]:
[[-1.224745  0.      ]
 [ 0.        1.      ]
 [ 1.224745  0.      ]]
exact 2/3 = 2/3  float variance - 2/3 = 0.0  sqrt(3/2) = 1.224745
with np.nan as the sentinel, mean of [1, nan, 3]: nan
```

- Line 9: NumPy has no `None` in a float array, so the missing positions become an explicit boolean mask first. This is the indicator, kept separate from the values.
- Line 10: a float array with a placeholder 0.0 in the missing slot. The placeholder is never used, because line 11 reads only `values[~mask]` (`~` negates a boolean array: "not missing").
- Lines 12 and 13: `np.where(mask, imputer, values)` puts the imputer where the mask is `True`; `mask.astype(int)` turns the mask into the 0/1 indicator.
- Lines 14 and 15: mean and scale with divisor m; the scaled column is −1.224745, 0, 1.224745, which is −√(3/2), 0, √(3/2).
- Lines 17 and 18: the two-column feature matrix `[scaled_age, age_missing]`.
- Lines 21 and 22: the float variance minus the float nearest to 2/3 is exactly 0.0 here: NumPy produced the correctly rounded value.

**Common mistake.** Replacing `None` with `np.nan` and then calling `.mean()` on the column: the last line of ML03-24 shows that `np.array([1.0, np.nan, 3.0]).mean()` is `nan`, with no error and no warning, and every statistic built from it becomes `nan`. (`np.nanmean` skips NaN, but then NaN has silently become the missing sentinel, which the text forbids: a NaN produced by an arithmetic failure would be imputed as if it were a missing field.) How to notice: check `np.isfinite(column).all()` before fitting. The repair: an explicit mask built from the one sentinel, as in line 9 of ML03-24.

**Why a researcher cares.** Exact arithmetic is the reference against which numerical code is tested. This repository's feature-pipeline project, described in its [code guide](../projects/02_feature_pipeline/CODE_GUIDE.md), checks its outputs against hand values derived with `Fraction` and high-precision `Decimal`, not against its own floating-point results. The same habit, a small exact oracle next to the float implementation, is how a researcher tests a new attention kernel or loss function before trusting it.

## Mental model and checkpoints

The raw row has fields; a fitted transform turns them into named numerical
coordinates; the predictor uses coefficients in that exact order. Read the
stored imputer, mean, scale and vocabulary aloud before making a query.
Translate “standardize test data” into “apply the frozen training transform to
test data,” never “learn new test moments.” Translate “unknown” into a specific
feature pattern and declared solver policy, not an undocumented all-zero guess.
Explain why an intercept is added after feature transformation and why one-hot
coding can create dependence before trying a matrix solve.

### Step by step: speaking the checkpoints

This part turns the checkpoints into things to say and run: reading a fitted state aloud, translating "standardize test data" into code, and explaining the intercept order and the one-hot dependence in your own words.

**Say it aloud.** Read the fitted state of the worked example before making any query. A model answer:

- "The imputer is 2. The training mean of the imputed ages is 2 and the training scale is the square root of two thirds, about 0.816, with divisor m."
- "The vocabulary, in order, is blue, red. Anything else activates the internal UNKNOWN column."
- "The output columns, in order, are scaled age, age missing, colour blue, colour red, colour unknown."
- Translation drill: "standardize test data" is said correctly as "apply the frozen training transform to the test data"; it is never "compute the test mean and scale and use them".

**How to think about it.** Before any query, ask in this order: (1) Which rows fitted this state? (2) What are its numbers, and with which divisor? (3) What is the column order? (4) What happens to a missing value, an unknown category, a constant column? (5) Where is the intercept added, and is the design dependent? If any answer is "I don't know", the prediction cannot be explained.

**In Python, line by line.** The snippet prints the read-aloud sentences from a stored state and then shows what goes wrong when the test rows get their own moments.

<!-- run:ML03-25 -->
```python
# Read a fitted state aloud before using it: generate the sentences from the stored values.
state = {"imputer": 2.0, "mean": 2.0, "scale": (2.0 / 3.0) ** 0.5, "vocabulary": ("blue", "red"),
         "columns": ("scaled_age", "age_missing", "color=value:blue", "color=value:red", "color=unknown")}

print(f"The imputer is {state['imputer']}: a missing age is written as {state['imputer']} and flagged.")
print(f"The training mean is {state['mean']} and the training scale is {state['scale']} (divisor m).")
print(f"The vocabulary, in order, is {', '.join(state['vocabulary'])}; anything else is UNKNOWN.")
print("The output columns, in order, are:", "; ".join(f"{i + 1}: {c}" for i, c in enumerate(state["columns"])))

# Translation: "standardize the test data" means "apply the frozen training transform to the test data".
test_ages = [5.0, 2.0]
print("test z, frozen transform:", [round((a - state["mean"]) / state["scale"], 6) for a in test_ages])
test_mean = sum(test_ages) / len(test_ages)
test_scale = (sum((a - test_mean) ** 2 for a in test_ages) / len(test_ages)) ** 0.5
print("test z, new test moments (wrong):", [round((a - test_mean) / test_scale, 6) for a in test_ages])
```

<!-- out:ML03-25 -->
```text
The imputer is 2.0: a missing age is written as 2.0 and flagged.
The training mean is 2.0 and the training scale is 0.816496580927726 (divisor m).
The vocabulary, in order, is blue, red; anything else is UNKNOWN.
The output columns, in order, are: 1: scaled_age; 2: age_missing; 3: color=value:blue; 4: color=value:red; 5: color=unknown
test z, frozen transform: [3.674235, 0.0]
test z, new test moments (wrong): [1.0, -1.0]

```

- Lines 2 and 3: the worked example’s state, reconstructed with the full float scale √(2/3)≈0.816496580927726. Only displayed query results are rounded to six decimals; storing 0.816497 would change the transform.
- Lines 5 to 8: f-strings fill the sentences from the state, so that what you say is what is stored.
- Lines 11 and 12: the frozen transform maps test ages 5 and 2 to 3.674235 and 0.0. The 5 is far above the training range; the 2 sits exactly at the training mean.
- Lines 13 to 15: refitting on the two test rows maps them to 1.0 and −1.0. In exact arithmetic, two distinct values become ±1 under their own moments: the smaller gets −1 and the larger gets 1. Equal values have zero scale and need the s=1 convention, which maps both to zero. Here the refit has erased how unusual the 5 is.

**Common mistake.** Saying "the model saw an age of 5" when the model saw `3.674235` in the column `scaled_age`. A model never sees raw values; it sees the output of the fitted transform. Explaining a prediction in raw units requires reading the stored μ and s aloud, as above.

**Why a researcher cares.** Explaining a result to a colleague starts with the state behind it: which tokenizer, which normalisation, which split. A reviewer's first question about a surprising number is often "what was fitted on what?". Being able to read the state aloud is how that question is answered in one sentence.

## Exercises

1. Fit μ,v,s for training [0,2,4] and transform query 10.
2. Derive the pooled [0,2,4,10] moments and explain the role violation.
3. Prove standardized training mean zero and squared mean one for v>0.
4. Transform a constant training column [7,7,7] and unseen query 9 under s=1.
5. Given g(x)=1+2x and train μ=3,s=4, derive its coefficients in z coordinates.
6. Impute training [1,None,3]; distinguish missing query from observed query 2.
7. Encode known "red" and unknown "green" with vocabulary ["blue","red"].
8. Show the complete one-hot/intercept dependence; explain why dropping a
   reference category may still leave a zero unknown column.
9. Fit on [0,2,4], mutate its caller to [100,2,4], and state the unchanged snapshot.
10. For t=[−1,0,1], prove [ones,t,t²] independent; give a dependent design.
11. For g=1+2x+3u+4xu, compute the change from x=1 to x=2 at fixed u=3.
12. A test category is appended to the vocabulary and an overflowing square is
   clipped to a maximum value. Identify both contract violations and repairs.

## Complete solutions

1. μ=2. Squared deviations 4,0,4 give v=8/3 and s=√(8/3). Query z=8/s=2√6.
2. μ=4; squared deviations 16,4,0,36 give v=14. Query z=6/√14. Validation
   helped fit a learning state used on itself; use the training μ,s instead.
3. Sum x_i−μ is zero by definition. Divide by ms to get mean zero. The squared
   mean is `(1/m)Σ(x_i−μ)²/s²=v/v=1`. This proof requires s>0 and does not
   assert new-row moments equal the training moments.
4. μ=7,v=0,s=1 with its zero-variance flag. Training becomes [0,0,0]. Query 9
   becomes 2. The scale is conventional; zero training spread is not proof
   that the population can never vary.
5. Substitute x=3+4z: g=1+2(3+4z)=7+8z. Intercept 7 and slope 8 must travel
   with the same fitted μ,s; an intercept standardized as an input would disappear.
6. Observed mean h=2; imputed [1,2,3], indicator [0,1,0]. After training centering
   and scaling, both queries have numeric value zero. Missing has indicator 1;
   observed 2 has indicator 0. No unbiased missing-value recovery is claimed.
7. Ordered columns blue,red,unknown yield red=[0,1,0], green=[0,0,1]. Training
   vocabulary remains unchanged. The internal unknown state is not a raw label.
8. Sum of those three category columns equals ones, so the intercept is their
   sum. Dropping blue breaks that specific relation, but unknown is zero in
   these training rows and its coefficient is still unidentified without a
   separate drop/rejection/regularization policy.
9. Stored μ=2,s=√(8/3), training fingerprint and schemas remain fixed. Query 10
   stays 2√6. Recomputing from the changed alias gives μ=106/3 and another rule,
   which must not be represented as the original frozen transform.
10. Zero input gives a=0 in a+b t+c t²=0. At ±1, b+c=0 and −b+c=0, so b=c=0.
    At [1,1,1], every column equals ones and the design is dependent.
11. At u=3 the coefficient of x is 2+4·3=14, so the increase is 14. Direct values
    are g(1,3)=24 and g(2,3)=38. This is a feature-function relationship, not
    a causal identification argument.
12. Expanding vocabulary fits a new state using test information. Keep the
    training vocabulary and declared unknown representation. Clipping a failed
    feature computation changes φ and hides a range failure. Reject with the
    failed operation/schema context; a new clipped feature map needs its own
    declared semantics and fitting/selection protocol.

### Step by step: checking the twelve solutions by exact arithmetic

Each solution above was slowed down in one of the step-by-step parts: Exercises 1, 2 and 5 in the units part (Tasks A, B and D); 3 and 4 in the centering part (the proof and the convention); 6 in the missing-values part; 7 and 8 in the one-hot part (Tasks A to D); 9 in the ownership part; 10 and 11 in the polynomial part; 12 in the polynomial part's Common mistake (overflow and clipping) and the one-hot part's "never add a label at test time". This part checks every numerical answer at once, with exact arithmetic from SymPy, so that no number in the solutions rests on hand arithmetic alone.

**Say it aloud.** For each line of the output, say the exercise number, the claim, and the check: "Exercise 2: the pooled mean is 4, the pooled variance is 14, and the query maps to three root fourteen over seven, which equals six over root fourteen."

**How to think about it.** An exact check is a different route from the hand derivation: it uses the definitions directly and lets the computer do the algebra. Agreement increases confidence; it does not replace understanding why each step holds (the earlier parts give that). Exercise 12 has no number to check; its answer is a pair of rules (keep the training vocabulary; reject a nonfinite feature instead of clipping it).

**In Python, line by line.**

<!-- run:ML03-26 -->
```python
import sympy as sp


def fit(xs):
    m = len(xs)
    mu = sum(xs) / sp.Integer(m)
    v = sum((x - mu) ** 2 for x in xs) / m
    return mu, v, (sp.sqrt(v) if v != 0 else sp.Integer(1))


mu, v, s = fit([0, 2, 4])
print("1.", mu, v, sp.radsimp((10 - mu) / s))
mu, v, s = fit([0, 2, 4, 10])
print("2.", mu, v, sp.radsimp((10 - mu) / s), "= 6/sqrt(14):", sp.simplify(sp.radsimp((10 - mu) / s) - 6 / sp.sqrt(14)) == 0)
x = sp.symbols("x1:6")                                   # 3. a symbolic check with m = 5
mu = sum(x) / 5
print("3. sum of (x_i - mu) is", sp.simplify(sum(xi - mu for xi in x)))
mu, v, s = fit([7, 7, 7])
print("4.", mu, v, s, [7 - mu] * 3, 9 - mu)
z = sp.symbols("z")
print("5.", sp.expand(1 + 2 * (3 + 4 * z)))
mu, v, s = fit([1, 2, 3])                                # 6. imputed [1, 2, 3] after h = 2
print("6. h = 2, imputed variance", v, " both queries scale to", (2 - mu) / s, "; indicators 1 and 0")
vocab = ("blue", "red")
enc = lambda c: [int(c == k) for k in vocab] + [int(c not in vocab)]
print("7. red", enc("red"), " green", enc("green"))
rows = [enc(c) for c in ("red", "blue", "red")]
print("8. category row sums", [sum(r) for r in rows], " UNKNOWN column", [r[2] for r in rows])
caller = [0, 2, 4]
mu, v, s = fit(list(caller))
caller[0] = 100
print("9. frozen", sp.radsimp((10 - mu) / s), " alias mean", fit(caller)[0])
a, b, c = sp.symbols("a b c")
print("10.", sp.solve([a - b + c, a, a + b + c], [a, b, c]), " rank at [1,1,1]:", sp.Matrix([[1, 1, 1]] * 3).rank())
g = lambda x, u: 1 + 2 * x + 3 * u + 4 * x * u
print("11.", g(1, 3), g(2, 3), g(2, 3) - g(1, 3))
```

<!-- out:ML03-26 -->
```text
1. 2 8/3 2*sqrt(6)
2. 4 14 3*sqrt(14)/7 = 6/sqrt(14): True
3. sum of (x_i - mu) is 0
4. 7 0 1 [0, 0, 0] 2
5. 8*z + 7
6. h = 2, imputed variance 2/3  both queries scale to 0 ; indicators 1 and 0
7. red [0, 1, 0]  green [0, 0, 1]
8. category row sums [1, 1, 1]  UNKNOWN column [0, 0, 0]
9. frozen 2*sqrt(6)  alias mean 106/3
10. {a: 0, b: 0, c: 0}  rank at [1,1,1]: 1
11. 24 38 14
```

- Lines 4 to 8: `fit` returns μ, v (divisor m) and the scale, with s=1 when v=0, using exact SymPy numbers.
- Line 12 onwards: one printed line per exercise. Exercise 2 also checks that `3*sqrt(14)/7` minus `6/sqrt(14)` simplifies to zero. Exercise 3 uses five symbols x1 to x5 and shows that the deviations from their mean add to 0 for any values. Exercise 10 solves the three equations of the independence proof (only the zero solution) and computes the rank of the t=[1,1,1] design (1).
- Every printed value agrees with the solutions above.

**Common mistake.** Checking only the final decimal. `6/√14` and `3√14/7` look different and are equal; `2√6` and `4.898979` are equal only to six decimals. Compare exact forms by simplifying their difference to zero, as line 14 does.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a model's input passes through preprocessing, in your own code or in a paper.

1. **Raw versus feature.** What exactly was recorded, and what numbers does the model see? Write φ down, column by column, with names.
2. **Fitted state.** Which parts of φ learned numbers from data (means, scales, imputers, vocabularies, selected columns, a tokenizer)? List them.
3. **Which rows.** For each piece of fitted state, which rows did it read? Only training rows? Did any of them read targets?
4. **Divisor and conventions.** Which variance divisor (m or m−1)? What happens with a constant column, a missing value, an unseen category?
5. **Order and schema.** Is the column order stored with the weights and checked before each prediction?
6. **Ownership.** Is the state a copy, saved exactly (for example with `float.hex`), and protected from caller aliases? Is immutability enforced, or is read-only use a convention as in ML03-21?
7. **Intercept and rank.** Is the intercept added after the transform? Do one-hot blocks or polynomial columns create a dependence, and what does the solver do about it?
8. **Scale.** Do the features have comparable scales where the method cares (gradient descent, penalties, distances)? What is the condition number of the design?
9. **Claim.** Were the evaluation rows excluded from fitting the evaluated predictor? A pooled predictor can run on fresh rows, but rows used in its fit cannot provide an independent held-out evaluation.

### Where this lives in real systems

Every pointer below was opened and checked on 2026-12-08.

- A vocabulary as fitted state, and a leak of it: `code/03_train_tiny_gpt.py` lines 99 to 105 build `chars = sorted(set(text))` from the whole text and split into training and validation afterwards; the three characters `>`, `‘` and `’` occur only in the validation part (run here, as described in the first section's Why a researcher cares). The same pattern is in `code/01_first_taste.py`, lines 204 and 205: `CharTokenizer(sorted(set(text)))` before `split_data`.
- An unknown-category policy: `code/03_train_tiny_gpt.py` line 101 drops characters that are not in the vocabulary.
- An embedding as a one-hot lookup: `nn.Embedding(vocab, d_model)` in `code/03_train_tiny_gpt.py` line 59.
- Normalisation with divisor m, a gain and a bias after it: `nn.LayerNorm(d_model)` in `code/transformer.py` line 136; PyTorch documents its biased variance and its use of input statistics in both training and evaluation.
- A fitted transform inside a network: BatchNorm's batch statistics versus stored statistics, `code/nn/nn2.py` function `batchnorm`, lines 138 to 149.
- A fixed feature map: the sinusoidal positional encoding, `code/transformer.py` lines 226 to 238.
- A product of features: SwiGLU, `code/lab_gpt/my_gpt.py` line 94.
- Ill-conditioning and optimizers: [Chapter 18, section 18.2](../../../../tutorial/18_optimization_deep_dive.md).
- Train-owned pipelines and leakage in the main tutorial: [Classical ML foundations, sections 2 and 25](../../../../tutorial/00_classical_ml_foundations.md).

### A small investigation

Task E of the units part found 1290 steps for a scale ratio of 10 and 1 step for a ratio of 1. How does the number of gradient-descent steps grow with the ratio of the two feature scales?

- **Prediction, written before running.** The curvature along a weight is proportional to the square of its feature's scale, so the condition number is the ratio squared, and the number of steps with step size 1/L is roughly proportional to the condition number (each step removes a fraction 1/κ of the slow error). So the steps should grow like the square of the ratio: about four times more steps each time the ratio doubles.
- **Method.** The five-row design of Task E with an orthogonal second column multiplied by r = 2, 4, 8, 16, 32 (so the scale ratio is exactly r), targets with an unfittable orthogonal part, gradient descent from zero with step size 1/L, stopping when the loss is within 10⁻¹⁰ of its minimum. Fit a straight line to log(steps) against log(r).
- **Criterion, decided before running.** The prediction passes if the fitted slope is between 1.8 and 2.2.

The final control divides both centered base columns by √2. Each has sum of squares 10 over five rows, hence variance `10/5=2`; division by √2 gives variance `2/(√2)²=1`. Leaving them unchanged would give equal scales, but would not standardise them.

<!-- run:ML03-27 -->
```python
import numpy as np

x1 = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])                 # standard deviation sqrt(2)
base = np.array([1.0, -2.0, 0.0, 2.0, -1.0])                # also sqrt(2), orthogonal to x1
e = np.array([1.0, -1.0, 0.0, -1.0, 1.0])                   # orthogonal to both: the unfittable part
y = 3 * x1 + 2 * base + e


def steps_to_converge(X, tol=1e-10):
    m = len(y)
    H = 2 * X.T @ X / m
    alpha = 1 / np.linalg.eigvalsh(H).max()
    best_w = np.linalg.solve(X.T @ X, X.T @ y)
    best = np.mean((y - X @ best_w) ** 2)
    w = np.zeros(X.shape[1])
    for k in range(1, 10**6):
        w = w + alpha * 2 * X.T @ (y - X @ w) / m
        if np.mean((y - X @ w) ** 2) - best < tol:
            return k


ratios = [2, 4, 8, 16, 32]
steps = []
print("scale ratio | condition number | steps")
for r in ratios:
    X = np.column_stack([x1, r * base])
    H = X.T @ X
    eig = np.linalg.eigvalsh(H)
    k = steps_to_converge(X)
    steps.append(k)
    print(f"{r:11d} | {eig.max() / eig.min():16.0f} | {k:6d}")
slope = np.polyfit(np.log(ratios), np.log(steps), 1)[0]
print(f"slope of log(steps) against log(ratio): {slope:.3f}")
print("standardized columns (ratio 1):", steps_to_converge(np.column_stack([x1, base]) / np.sqrt(2.0)), "step")
```

<!-- out:ML03-27 -->
```text
scale ratio | condition number | steps
          2 |                4 |     46
          4 |               16 |    201
          8 |               64 |    823
         16 |              256 |   3311
         32 |             1024 |  13263
slope of log(steps) against log(ratio): 2.039
standardized columns (ratio 1): 1 step

```

- **Result.** The condition numbers are exactly 4, 16, 64, 256 and 1024 (the ratio squared). The steps are 46, 201, 823, 3311 and 13263, roughly four times more per doubling. The fitted slope is 2.039, inside the range 1.8 to 2.2, so the prediction passes. After standardising, the ratio is 1 and one step suffices.
- **What would have changed my mind.** A slope near 1 would have meant that steps grow with the scale ratio itself, not its square, and that the curvature argument is wrong. A slope that kept rising with r would have pointed to a second effect, such as floating-point error near the stopping tolerance.
- **What this shows and does not show.** It shows the cost of unequal scales for plain gradient descent on uncorrelated features. It does not show that standardising always gives one step: with correlated features the condition number after standardising is set by the correlation (lesson 029), and standardising cannot remove it. It also says nothing about adaptive optimizers such as Adam, which rescale each coordinate themselves.

![A log-log plot of the number of gradient-descent steps against the ratio of the two feature scales, for ratios 2, 4, 8, 16 and 32. The five measured points lie close to a straight line of slope about 2; a dashed reference line with slope exactly 2 is drawn through the first point. Each point is labelled with its step count: 46, 201, 823, 3311, 13263.](../../../figures/ML03_investigation.png)

**Picture.** Both axes are logarithmic, so equal distances mean equal factors. The markers are the measured step counts; the dashed line has slope exactly 2. The markers follow the dashed line, rising a factor of about four for each doubling of the ratio. Conclude: the price of unequal scales grows with the square of their ratio.

### Say it in one minute

"A model never sees a raw record; it sees the feature vector a feature map computes from it, and the weights only make sense with that map and its column order. Some parts of the map learn numbers from data: a mean and a scale for standardising, an imputer for missing values, a vocabulary for categories. Those numbers are part of the model, so they are fitted on the training rows only, stored as an owned snapshot, and applied unchanged to validation and test rows. Standardising subtracts the training mean and divides by the training scale with divisor m; a nonconstant training column then has mean zero and mean square one in exact arithmetic, and a constant column needs a declared convention. With an intercept and full column rank, standardising preserves plain least-squares predictions in exact arithmetic, but it changes coefficients, penalties and how fast gradient descent converges: unequal scales cost steps in proportion to their ratio squared. A missing value becomes the imputed mean plus an indicator, because the policy's assumptions about why values are missing matter. One-hot columns sum to one, so with an intercept they are redundant, and an unseen-category column is not identified by training data. If a transform is fitted on test rows, the test score stops meaning what it claims; target-reading screening can make the score optimistic, so noise can look like a result."

## More practice, fully worked

Work each problem on paper before you read its solution. The problems go from routine to hard.

**Problem 1 (by hand: standardise and compare divisors).** Training column `[3, 5, 7, 9, 11]`, query 15. Compute μ, v, s with divisor m, the training z values, and the query's z. Repeat the query with divisor m−1.

*Solution.*

1. m=5; sum `3+5+7+9+11=35`; μ=`35/5=7`.
2. Deviations: `−4, −2, 0, 2, 4`; they add to 0.
3. Squares: `16, 4, 0, 4, 16`; sum 40.
4. Divisor m: v=`40/5=8`; s=`√8=2√2≈2.828427`.
5. Training z: `−4/(2√2)=−√2`, `−1/√2`, 0, `1/√2`, `√2`, that is about −1.414214, −0.707107, 0, 0.707107, 1.414214.
6. Query: `(15−7)/(2√2)=8/(2√2)=4/√2=2√2≈2.828427`.
7. Divisor m−1: v=`40/4=10`; s=`√10≈3.162278`; query z=`8/√10≈2.529822`.
8. Check: mean square of the step-5 values is `(2+1/2+0+1/2+2)/5=5/5=1`. With divisor m−1 the same check would give `4/5`.

**Problem 2 (find and repair the error).** A colleague's pipeline is below. Find the two errors, predict what they do to the first test value, and repair the pipeline.

<!-- run:ML03-28 -->
```python
import numpy as np

x_all = np.array([0.0, 2.0, 4.0, 10.0, 12.0])
n_train = 3


def buggy_pipeline(x_all):
    z_all = (x_all - x_all.mean()) / x_all.std()          # bug 1: statistics from every row
    z_train, z_test = z_all[:n_train], z_all[n_train:]
    raw_test = x_all[n_train:]
    z_test_again = (raw_test - raw_test.mean()) / raw_test.std()   # bug 2: test gets its own moments
    return z_train, z_test, z_test_again


def repaired_pipeline(x_all):
    x_train, x_test = x_all[:n_train], x_all[n_train:]    # split first
    mu, s = x_train.mean(), x_train.std()                 # fit on training rows only
    return (x_train - mu) / s, (x_test - mu) / s          # apply the same frozen state to both


z_train, z_test, z_test_again = buggy_pipeline(x_all)
print("buggy, statistics from all rows: train", z_train.round(6), " test", z_test.round(6))
print("buggy, test with its own moments:", z_test_again.round(6))
z_train, z_test = repaired_pipeline(x_all)
print("repaired: train", z_train.round(6), " test", z_test.round(6))
```

<!-- out:ML03-28 -->
```text
buggy, statistics from all rows: train [-1.209416 -0.777482 -0.345547]  test [0.950255 1.382189]
buggy, test with its own moments: [-1.  1.]
repaired: train [-1.224745  0.        1.224745]  test [4.898979 6.123724]
```

*Solution.*

1. Error 1, line 8: the mean and scale are computed from all five rows, test rows included. This is the pooled leak of the units part. The training z values are no longer centered (they are all negative: −1.209416, −0.777482, −0.345547), and the test value 10 maps to 0.950255.
2. Error 2, line 11: the test rows are standardised with their own mean and scale. For these distinct values, 10 and 12, the mean is `(10+12)/2=11`; squared deviations are 1 and 1, so the variance and scale are both 1. They become −1 and 1, respectively. Reversing them gives `[1,−1]`. Equal values `[10,10]` have scale zero: the printed pipeline divides 0 by 0 and returns NaNs; applying the declared s=1 convention would give `[0,0]`. Here the refit erases the information that both test values lie far above the training range.
3. The repair (lines 15 to 18): split first, fit μ=2 and s=√(8/3) on the training rows, and apply the same numbers to both splits. The test value 10 maps to approximately 4.898979 (exactly 2√6) and 12 to approximately 6.123724 (exactly 10/√(8/3)=√37.5).
4. How it would show in research: the pooled fit used the evaluation inputs to choose its statistics, so their score is not independent evaluation. A frozen pooled predictor can still be applied to fresh inputs. Recomputing moments per test batch is yet another rule; it also makes a row’s prediction depend on its batch companions.

**Problem 3 (explain aloud).** Explain, in four or five spoken sentences, why the pipeline appends a missingness indicator instead of only imputing the mean.

*Model answer.* "Imputing the mean writes the same number into every missing slot, so a missing age and an observed age equal to the mean become identical inputs. If missingness is related to the target, for example because high values tend to be missing, the model needs to know which rows were filled. The indicator is a separate 0/1 column that records that fact, so a linear model can give missing rows their own offset. The indicator does not recover the missing value, and it does not make a biased observed mean unbiased; it only keeps the information that imputation would erase. The imputer value itself is learned from the observed training rows and stored with the model."

**Problem 4 (coding: a one-hot encoder with an internal unknown column).** Write a class with `fit(labels)` and `transform(labels)` that learns a sorted vocabulary from training labels, adds one internal UNKNOWN column, refuses to transform before fitting, and never changes its vocabulary at transform time. Test it with a real category called "UNKNOWN".

<!-- run:ML03-29 -->
```python
class NotFittedError(RuntimeError):
    pass


class OneHotWithUnknown:
    """Vocabulary learned from training labels; one extra internal UNKNOWN column."""

    def __init__(self):
        self.vocabulary = None

    def fit(self, labels):
        if self.vocabulary is not None:
            raise RuntimeError("already fitted")
        if not labels or not all(isinstance(c, str) and c and all(32 <= ord(ch) <= 126 for ch in c) for c in labels):
            raise ValueError("fit needs nonempty labels in printable ASCII")
        self.vocabulary = tuple(sorted(set(labels)))
        return self

    def columns(self):
        return [f"color=value:{c}" for c in self.vocabulary] + ["color=unknown"]

    def transform(self, labels):
        if self.vocabulary is None:
            raise NotFittedError("fit before transform")
        index = {c: i for i, c in enumerate(self.vocabulary)}
        out = []
        for c in labels:
            if not isinstance(c, str) or not c or not all(32 <= ord(ch) <= 126 for ch in c):
                raise ValueError("category must be a nonempty printable ASCII string")
            row = [0] * (len(self.vocabulary) + 1)
            row[index.get(c, len(self.vocabulary))] = 1    # unknown labels go to the last column
            out.append(row)
        return out


enc = OneHotWithUnknown()
try:
    enc.transform(["red"])
except NotFittedError as e:
    print(type(e).__name__, "-", e)
enc.fit(["red", "blue", "red", "UNKNOWN"])                 # a real category that happens to be called UNKNOWN
print(enc.columns())
for c, row in zip(["blue", "UNKNOWN", "green"], enc.transform(["blue", "UNKNOWN", "green"])):
    print(f"{c:8s} -> {row}")
print("vocabulary after transforming 'green':", enc.vocabulary)
collision = OneHotWithUnknown().fit(["UNKNOWN (internal)", "blue"])
print("distinct names:", collision.columns())
print("known / unseen:", collision.transform(["UNKNOWN (internal)", "green"]))
for bad in (None, True, 2, "", float("nan"), "\n"):
    try:
        enc.transform([bad])
    except ValueError as e:
        print("rejected", repr(bad), ":", e)
```

<!-- out:ML03-29 -->
```text
NotFittedError - fit before transform
['color=value:UNKNOWN', 'color=value:blue', 'color=value:red', 'color=unknown']
blue     -> [0, 1, 0, 0]
UNKNOWN  -> [1, 0, 0, 0]
green    -> [0, 0, 0, 1]
vocabulary after transforming 'green': ('UNKNOWN', 'blue', 'red')
distinct names: ['color=value:UNKNOWN (internal)', 'color=value:blue', 'color=unknown']
known / unseen: [[1, 0, 0], [0, 0, 1]]
rejected None : category must be a nonempty printable ASCII string
rejected True : category must be a nonempty printable ASCII string
rejected 2 : category must be a nonempty printable ASCII string
rejected '' : category must be a nonempty printable ASCII string
rejected nan : category must be a nonempty printable ASCII string
rejected '\n' : category must be a nonempty printable ASCII string

```

*Solution walk-through.*

1. `__init__` marks the vocabulary as absent. `fit` refuses repeated fitting and labels outside the declared nonempty printable-ASCII-string domain, then stores a sorted tuple.
2. `columns` gives known values the prefix `color=value:` and uses the separate name `color=unknown` for the internal state. Even a real label `UNKNOWN (internal)` cannot collide with that name.
3. `transform` refuses before fit and validates each label before dictionary lookup. A valid unseen string activates the last column; malformed values such as None, True, 2, an empty string, NaN or a newline are rejected. The vocabulary is only read.
4. The demonstration keeps the real label UNKNOWN distinct from the internal state and checks the former name-collision case. The vocabulary stays unchanged after the query green.

**Problem 5 (machine learning: BatchNorm is a fitted transform).** `code/nn/nn2.py`, function `batchnorm`, feeds `x=[1, 3, 5, 7]` through `nn.BatchNorm2d(1, momentum=1., affine=False)` once in training mode and once after `bn.eval()`. Using PyTorch's documented rules (training mode normalises with the batch mean and the batch variance with divisor m; it updates a running mean and a running variance, the latter computed with divisor m−1; with momentum 1 the running values become the batch values; `eps=1e-5` by default), compute both outputs by hand and explain why they differ.

*Solution.*

1. Batch mean: `(1+3+5+7)/4=4`.
2. Deviations `−3, −1, 1, 3`; squares `9, 1, 1, 9`; sum 20. Batch variance with divisor m: `20/4=5`.
3. Training-mode output: `(x−4)/√(5+0.00001)`: about −1.341639, −0.447213, 0.447213, 1.341639.
4. Stored variance with divisor m−1: `20/3≈6.666667`; stored mean 4.
5. Evaluation-mode output: `(x−4)/√(20/3+0.00001)`: about −1.161894, −0.387298, 0.387298, 1.161894.
6. They differ because the two modes use different fitted numbers: the batch statistics (divisor m) and the stored running statistics (divisor m−1). The same input gives different features depending on the mode, which is why `model.eval()` before evaluation is part of the protocol.

<!-- run:ML03-30 -->
```python
import numpy as np

# The documented BatchNorm rules, written out with NumPy (no learned gain or bias: affine=False).
eps, momentum = 1e-5, 1.0                       # momentum 1.0: the running estimate becomes the batch value
x = np.array([1.0, 3.0, 5.0, 7.0])              # the input used by code/nn/nn2.py, function batchnorm
running_mean, running_var = 0.0, 1.0            # initial running estimates

# Training mode: normalise with the batch statistics (variance with divisor m) ...
batch_mean, batch_var = x.mean(), x.var(ddof=0)
train_out = (x - batch_mean) / np.sqrt(batch_var + eps)
# ... and update the running estimates (the stored variance uses divisor m - 1).
running_mean = (1 - momentum) * running_mean + momentum * batch_mean
running_var = (1 - momentum) * running_var + momentum * x.var(ddof=1)

# Evaluation mode: normalise with the stored estimates; the current batch is not consulted.
eval_out = (x - running_mean) / np.sqrt(running_var + eps)
print("batch mean", batch_mean, " batch variance (divisor m)", batch_var)
print("stored mean", running_mean, " stored variance (divisor m-1)", round(running_var, 6))
print("training-mode output:  ", train_out.round(6))
print("evaluation-mode output:", eval_out.round(6))
```

<!-- out:ML03-30 -->
```text
batch mean 4.0  batch variance (divisor m) 5.0
stored mean 4.0  stored variance (divisor m-1) 6.666667
training-mode output:   [-1.341639 -0.447213  0.447213  1.341639]
evaluation-mode output: [-1.161894 -0.387298  0.387298  1.161894]
```

The NumPy lines reproduce the documented rules; the same numbers come out of PyTorch's own layer (checked while writing this lesson; the notes file records it).

**Problem 6 (hard: why the scaler leak cannot affect plain least squares).** Prove that for least squares with an intercept, replacing each feature column x_j by `z_j=(x_j−c_j)/d_j` with any shift c_j and any nonzero multiplier d_j (for example a scaler fitted on any rows at all) leaves every prediction unchanged, provided the design has full column rank. This explains Part A of snippet ML03-10.

*Solution.*

1. What is to be shown: the fitted function of x is the same in both coordinate systems.
2. Any z-model `g=a_z+Σ_j b_zj z_j` is an x-model: substitute `z_j=(x_j−c_j)/d_j` and collect terms: `g=(a_z−Σ_j b_zj c_j/d_j)+Σ_j (b_zj/d_j)x_j`. So `b_xj=b_zj/d_j` and `a_x=a_z−Σ_j b_xj c_j`. (Distributive law; d_j≠0 for the division.)
3. Conversely any x-model is a z-model: `x_j=c_j+d_j z_j`, so `b_zj=b_xj d_j` and `a_z=a_x+Σ_j b_xj c_j`.
4. Steps 2 and 3 give a one-to-one correspondence between the coefficient vectors of the two families that keeps every prediction, at every input, equal. In particular the training SSE of corresponding models is equal.
5. So the minimum training SSE is the same in both families, and the minimizer of one corresponds to a minimizer of the other.
6. With full column rank the minimizer in each family is unique (ML02), so the two fitted models are corresponding models, and by step 4 they predict the same at every input, test rows included.
7. Where the hypotheses are used: the intercept in steps 2 and 3 (it absorbs the shifts; without it, centering changes the family of functions); d_j≠0 in step 2; full column rank in step 6 (without it, the solver's tie-break, such as the minimum-norm rule, is not preserved by the change of coordinates, and predictions away from the training rows can differ).
8. A numerical check with random data and arbitrary shifts and multipliers, some negative:

<!-- run:ML03-31 -->
```python
import numpy as np

rng = np.random.default_rng(3)
Xtr, Xte = rng.normal(size=(8, 3)), rng.normal(size=(4, 3))
y = rng.normal(size=8)
c = np.array([5.0, -2.0, 0.5])                   # any shifts
d = np.array([2.0, -0.1, 30.0])                  # any nonzero multipliers, signs allowed


def ols_predict(Ztr, y, Zte):
    A = np.column_stack([np.ones(len(Ztr)), Ztr])
    theta = np.linalg.lstsq(A, y, rcond=None)[0]
    return theta, np.column_stack([np.ones(len(Zte)), Zte]) @ theta


theta_x, p_x = ols_predict(Xtr, y, Xte)
theta_z, p_z = ols_predict((Xtr - c) / d, y, (Xte - c) / d)
print("largest test-prediction difference:", f"{np.max(np.abs(p_x - p_z)):.1e}")
print("slopes in z coordinates / d:", np.round(theta_z[1:] / d, 6))
print("slopes in x coordinates    :", np.round(theta_x[1:], 6))
print("intercept check a_x = a_z - sum(b_x * c):", np.isclose(theta_x[0], theta_z[0] - np.sum(theta_x[1:] * c)))
```

<!-- out:ML03-31 -->
```text
largest test-prediction difference: 8.0e-15
slopes in z coordinates / d: [-0.480805  0.657353  0.455818]
slopes in x coordinates    : [-0.480805  0.657353  0.455818]
intercept check a_x = a_z - sum(b_x * c): True
```

The test predictions differ by 8.0·10⁻¹⁵ (rounding), the z-slopes divided by d equal the x-slopes, and the intercept relation of step 2 holds. An unadjusted ridge penalty can break the minimizer correspondence in step 5; the prediction-preserving correspondence in step 4 still holds. Since `b_zj=d_j b_xj`, the raw-coordinate objective is `SSE+λΣ_j b_xj²`, while the standardized-coordinate objective expressed in those same raw coefficients is `SSE+λΣ_j d_j² b_xj²`. For one feature with d=2 and b_x=1, corresponding models still predict identically, but their penalties are λ and 4λ. They can therefore have different minimizers. This is why the scaler matters for ridge and why ML04 studies units and penalties together.

## Notebook

The companion notebook is [pqML03_features_and_owned_preprocessing.ipynb](../../../../notebooks/prereq_steps/pqML03_features_and_owned_preprocessing.ipynb) (source of truth: `pqML03_features_and_owned_preprocessing.py` in the same folder, in Jupytext percent format). It follows this lesson's order: the house feature map and the column swap, standardisation by hand with both divisors, the zero-variance and overflow cases, the pooled leak, the coefficient transform, gradient descent on two scales with a plot you can change, the two leak simulations, missing-value policies, one-hot encoding and its rank, polynomial features and their condition numbers, and the owned fit/transform object with save and load. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and followed by "What to notice". Values you can change are marked `# <- edit me`: the five-value column, the scale ratio of the two features, the ridge penalty and the number of repetitions of the leak simulation, the missingness probabilities, and the polynomial degree. It draws this lesson's figures live from `code/prereq_steps/figures/fML03.py` and ends with five "Try it" exercises, each with a worked answer cell that runs. Open it with `.venv/bin/jupyter lab notebooks/prereq_steps/pqML03_features_and_owned_preprocessing.ipynb` from the repository root.

## Sources

The source list records the layer’s references. The first repair re-opened sources 3, 5, 6, 7 and 14 and added sources 16–17. The second repair re-opened source 16 and opened sources 18–19 on 2026-12-08; all other entries retain their earlier access records.

**Primary sources**

1. NumPy Developers, *NumPy v2.5 Manual*, `numpy.std`. <https://numpy.org/doc/2.5/reference/generated/numpy.std.html>. Accessed 2026-12-08. "The divisor used in calculations is N - ddof, where N represents the number of elements. By default ddof is zero"; "For this quantity, use ddof=1" (the divisor N−1). Used in: the centering part (snippet ML03-05) and throughout wherever `.std()` appears.
2. Python Software Foundation, *The Python Standard Library*, version 3.13, `statistics`. <https://docs.python.org/3.13/library/statistics.html>. Accessed 2026-12-08. `pstdev`: "Return the population standard deviation"; `pvariance` "gives the population variance σ²" when called on the entire population, "also known as variance with N degrees of freedom"; `variance` is "the sample variance s² with Bessel's correction, also known as variance with N-1 degrees of freedom". Used in: the centering part (snippet ML03-05).
3. scikit-learn developers, *scikit-learn 1.9.1 documentation*, "Common pitfalls and recommended practices", section "Data leakage". <https://scikit-learn.org/stable/common_pitfalls.html>. Accessed 2026-12-08. "The general rule is to never call fit on the test data"; "it is important that these transformations are only learnt from the training data"; "Using all the data, e.g., fit(X), can result in overly optimistic scores"; on feature selection: "Including the test data in feature selection will optimistically bias your model". Used in: the units part (the leak, its Common mistake, snippet ML03-11).
4. scikit-learn developers, *scikit-learn 1.9.1 documentation*, `sklearn.preprocessing.StandardScaler`. <https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html>. Accessed 2026-12-08. "z = (x - u) / s, where u is the mean of the training samples … and s is the standard deviation of the training samples"; "We use a biased estimator for the standard deviation, equivalent to numpy.std(x, ddof=0)"; for a zero variance "the data is left as-is, giving a scaling factor of 1". Used in: the centering part (the zero-variance convention agrees with this library's) and the ownership part (the fit/transform interface).
5. A. Moscovich and S. Rosset, "On the cross-validation bias due to unsupervised pre-processing", arXiv:1901.08974 (published in the *Journal of the Royal Statistical Society, Series B*, 84(4), 2022). <https://arxiv.org/abs/1901.08974>. Accessed 2026-12-08. The abstract states that unsupervised preprocessing can introduce substantial bias into cross-validation estimates and that this bias "may be either positive or negative". Used in: the units part, interpreting snippet ML03-10.
6. S. van Buuren, *Flexible Imputation of Missing Data*, second edition, online, section 1.2 "Concepts of MCAR, MAR and MNAR". <https://stefvanbuuren.name/fimd/sec-MCAR.html>. Accessed 2026-12-08. "If the probability of being missing is the same for all cases, then the data are said to be missing completely at random (MCAR)"; MAR when that probability "is the same only within groups defined by the observed data"; "If neither MCAR nor MAR holds, then we speak of missing not at random (MNAR)". (The page text does not show the author's name; the book's site is the author's.) Used in: the missing-values part.
7. PyTorch Contributors, *PyTorch documentation*, version 2.15 (this repository's laptop environment has torch 2.15.0), `torch.nn.LayerNorm`. <https://docs.pytorch.org/docs/2.15/generated/torch.nn.LayerNorm.html>. Accessed 2026-12-08. The formula `y = (x − E[x]) / sqrt(Var[x] + ε) · γ + β`; "The variance is calculated via the biased estimator, equivalent to torch.var(input, correction=0)"; "This layer uses statistics computed from input data in both training and evaluation modes." Used in: the centering and intercept parts, Where this lives.
8. PyTorch Contributors, *PyTorch documentation*, version 2.15, `torch.nn.BatchNorm1d`. <https://docs.pytorch.org/docs/2.15/generated/torch.nn.BatchNorm1d.html>. Accessed 2026-12-08. Signature with `eps=1e-05, momentum=0.1`; "during training this layer keeps running estimates of its computed mean and variance, which are then used for normalization during evaluation"; the update rule `x̂_new = (1 − momentum) × x̂ + momentum × x_t`; the batch variance uses the biased estimator, "However, the value stored in the moving average of the variance is calculated via the unbiased estimator". Used in: the units and ownership parts, Problem 5. (The page is for BatchNorm1d; `code/nn/nn2.py` uses BatchNorm2d, which the same documentation family describes with the same rules; the numbers were checked by running the layer.)
9. PyTorch Contributors, *PyTorch documentation*, version 2.15, `torch.var`. <https://docs.pytorch.org/docs/2.15/generated/torch.var.html>. Accessed 2026-12-08. `correction=1` by default ("Defaults to Bessel's correction"); the divisor is `max(0, N − δN)`. Used in: the centering part's Why a researcher cares.
10. NumPy Developers, *NumPy v2.5 Manual*, `numpy.linalg.lstsq`. <https://numpy.org/doc/2.5/reference/generated/numpy.linalg.lstsq.html>. Accessed 2026-12-08. "If there are multiple minimizing solutions, the one with the smallest 2-norm ||x|| is returned." Used in: the one-hot part (snippet ML03-17) and Problem 6.
11. NumPy Developers, *NumPy v2.5 Manual*, `numpy.linalg.matrix_rank`. <https://numpy.org/doc/2.5/reference/generated/numpy.linalg.matrix_rank.html>. Accessed 2026-12-08. "Rank of the array is the number of singular values of the array that are greater than tol", with the default `tol = S.max() * max(M, N) * eps`. Used in: the one-hot and polynomial parts.
12. Python Software Foundation, *The Python Standard Library*, version 3.13, `json`. <https://docs.python.org/3.13/library/json.html>. Accessed 2026-12-08. With the default `allow_nan=True`, NaN and infinities are written as `NaN`, `Infinity`, `-Infinity`, which "is not JSON specification compliant"; `sort_keys=True` outputs dictionaries "sorted by key". Used in: the ownership part (snippet ML03-21; the object rejects nonfinite values before they can reach `json.dumps`).
13. Python Software Foundation, *The Python Standard Library*, version 3.13, "Built-in Types", section "Additional Methods on Float". <https://docs.python.org/3.13/library/stdtypes.html>. Accessed 2026-12-08. "converting a float to or from a decimal string usually involves a small rounding error. In contrast, hexadecimal strings allow exact representation and specification of floating-point numbers." Used in: the ownership part (`float.hex` and `float.fromhex` in snippet ML03-21).
14. Python Software Foundation, *The Python Standard Library*, version 3.13, "Built-in Functions": `sum`, `zip`. <https://docs.python.org/3.13/library/functions.html>. Accessed 2026-12-08. `sum`: "Changed in version 3.12: Summation of floats switched to an algorithm that gives higher accuracy and better commutativity on most builds"; for `zip`, "it's recommended to use the strict=True option" when the iterables are assumed to be of equal length. Used in: the glossary part (snippet ML03-04 writes its own loop for that reason) and the feature-map part (snippet ML03-01).
15. Python Software Foundation, *The Python Language Reference*, version 3.13, "Data model", `object.__hash__`. <https://docs.python.org/3.13/reference/datamodel.html>. Accessed 2026-12-08. The hash values of `str` objects "are 'salted' with an unpredictable random value"; "Changing hash values affects the iteration order of sets. Python has never made guarantees about this ordering". Used in: the one-hot part (why the vocabulary is sorted).

16. NumPy Developers, *NumPy v2.5 Manual*, `numpy.errstate`. <https://numpy.org/doc/2.5/reference/generated/numpy.errstate.html>. Accessed 2026-12-08. “Context manager for floating-point error handling”; its `invalid="raise"` example raises `FloatingPointError`. Used in ML03-21 to turn arithmetic failures into contextual rejection.
17. Python Software Foundation, *Python 3.13 Tutorial*, “Classes”. <https://docs.python.org/3.13/tutorial/classes.html>. Accessed 2026-12-08. “class instantiation automatically invokes `__init__()` for the newly created class instance”. The `classmethod` entry in source 14 says: “A class method receives the class as an implicit first argument”. Used in the introduction to ML03-21.


18. NumPy Developers, *NumPy v2.5 Manual*, `numpy.seterr`. <https://numpy.org/doc/2.5/reference/generated/numpy.seterr.html>. Accessed 2026-12-08. “Underflow: result so close to zero that some precision was lost”; “raise: Raise a FloatingPointError.” Used in ML03-21: underflow checks must cover positive inaccurate results as well as zeros.
19. scikit-learn developers, *Ridge*. <https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html>. Accessed 2026-12-08. “Minimizes the objective function: ||y - Xw||^2_2 + alpha * ||w||^2_2”. Used in the sum-loss convention before ML03-10 and the penalty comparison after ML03-31.

**Secondary sources to expand with**

- T. Hastie, R. Tibshirani and J. Friedman, *The Elements of Statistical Learning*, second edition (2009, corrected 12th printing 2017), free PDF from <https://hastie.su.domains/ElemStatLearn/>. Accessed 2026-12-08. Its chapter on model assessment and selection discusses the wrong and the right way to do cross-validation when variables are screened using the labels, the large version of snippet ML03-11.
- M. Kuhn and K. Johnson, *Feature Engineering and Selection: A Practical Approach for Predictive Models*, free online at <https://feat.engineering/>. Accessed 2026-12-08. Whole chapters on encoding categorical predictors, engineering numeric predictors, detecting interaction effects and handling missing data: the practical continuation of this lesson.
- This repository's main tutorial, [Classical ML foundations](../../../../tutorial/00_classical_ml_foundations.md), sections 2 (splits and leakage), 5 (least squares through gradient descent, with the convergence condition in eigen-directions) and 25 (feature engineering and train-owned pipelines, including target encoding and cross-fitting, which this lesson does not cover).

**Unverified**

- The general statement that summation order on GPUs can change from run to run (the glossary part's Why a researcher cares) is given from experience; no source was opened for it in this lesson.
- That the feature-pipeline project's original implementation checks against `Fraction`/`Decimal` oracles is taken from its code guide; the implementation file it names (`staging/ml/feature_pipeline_development/feature_pipeline.py`) is not present in this repository, so the code itself was not read.

## Continue

Read [ML04 ridge and capacity](ml04_regularized_regression_and_capacity.md) to see
why feature units and coefficient penalties must be designed together. The
chapter connects hand calculations to browser teaching mechanisms. The published pipeline
has its separate bounded source, execution and desktop acceptance.

<!-- steps: none needed --> This section only points to the next lesson; there is no idea in it to slow down.
