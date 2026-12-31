# 021 Vectors coordinates and shapes

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. After each section there is a "Step by step" part that slows the section down: how to say each formula aloud, which questions to ask about it, the arithmetic by hand with one operation per step, the same calculation in Python explained line by line, and a picture. Run every snippet yourself and predict its output before you run it. The snippets start with plain Python (tuples and loops). NumPy, the array library that later lessons and all Transformer code use, is introduced in the section on shapes, after the plain-Python version is in place.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

## Prerequisites

Complete lessons 009–020. You need real numbers, ordered coordinates, functions, finite sums, and the difference between mathematical equality and Python assignment. Lesson 016 introduced displacement and distance; this lesson develops the arithmetic of displacement and other ordered data. No matrix methods are assumed.

## Learning goals

Describe a vector's components, dimension, and shape. Add vectors and multiply them by scalars, stating when operations are defined. Distinguish a point, a displacement, a feature vector, and a collection of examples. Translate component formulas into short Python calculations and explain why equal shapes alone do not establish compatible meanings.

## A vector has ordered components

A **real coordinate vector** with d components is an ordered tuple of real numbers. We write `v=(v₁,...,v_d) ∈ ℝ^d`. The superscript d describes the number of coordinates; it is not an instruction to raise each entry to a power. Here d is a positive integer. Later mathematics allows a zero-dimensional space too, but every worked vector in this lesson has at least one component.

For `v=(2,−1,3)`, the first component is two, the second is negative one, and the third is three. The vector belongs to ℝ³. It differs from `(−1,2,3)` because order matters, and from the set `{2,−1,3}` because a set does not preserve positions. Repeated components are allowed: `(2,2,2)` still has three components.

Two vectors in ℝ^d are equal exactly when all corresponding components are equal. Thus `(a,3)=(2,b)` requires a=2 and b=3. Comparing only component sums is insufficient: `(1,3)` and `(2,2)` have the same sum but are different vectors. Equal numerical values in different positions do not become interchangeable merely because they have the same type.

The word **dimension** here counts coordinates. A three-component record does not have to describe three-dimensional physical space. It could hold three sensor measurements, three polynomial coefficients, or three model parameters. The mathematical operations require a stated interpretation when used in an application.

### Step by step: a vector has ordered components

This part slows down four ideas from the section above: the notation `v=(v₁,...,v_d) ∈ ℝ^d`, reading one component, why order matters, and when two vectors are equal.

**Say it aloud.** Read `v=(v₁,...,v_d) ∈ ℝ^d` in two ways.

- Symbol by symbol: "v equals the tuple v sub one, and so on, up to v sub d; v is an element of R d."
- By meaning: "v is an ordered list of d real numbers."
- Read `ℝ^d` as "R d" or "R to the d". Read `ℝ³` as "R three". Do not say "R cubed" in a way that suggests a number was raised to a power: no number is multiplied by itself here. The superscript counts the components.
- Read `v₂` as "v sub two" (the symbols) and as "the second component of v" (the meaning). Do not say "v two" without "sub": a listener can hear that as the product of v and two.
- Read `∈` as "is an element of" or "belongs to". Lesson 009 introduced this symbol for membership in a set.

**How to think about it.** Ask these questions in this order whenever a vector appears.

1. What kind of object is it? A vector is one object made of several numbers in a fixed order. It is not a single number, and it is not a set.
2. How many components does it have? For `v=(2,−1,3)` the answer is three, so `d=3` and `v ∈ ℝ³`.
3. What does each position mean? The mathematics does not say. The person who built the vector must say ("position 1 is height in meters"). Without that statement the numbers have no interpretation.
4. What is fixed and what varies? The number of components d is fixed for a given space. The values in the positions vary from vector to vector.
5. What would break it? Reordering components changes the vector only if at least one position receives a different value. Swapping the first two positions of `(2,2,3)` leaves it unchanged. A missing component gives an object in a different space.
6. What is the smallest example? A vector in `ℝ¹` has one component, such as `(5)`. It carries the same information as the number 5, but it is still a tuple with one position. Here `(5)` is mathematical notation. In Python, write `(5,)` for a one-entry tuple: the comma makes it a tuple. Python `(5)` is the integer 5 with parentheses around it (primary source 1).
7. What is it not saying? "Dimension three" does not mean physical space. Three exam marks form a vector in `ℝ³`.

**By hand, every step.** Three small tasks. Write each on paper.

Task A: read the components of `v=(2,−1,3)`.

1. Count the entries between the parentheses: 2, then −1, then 3. That is three entries, so d = 3. (Rule: the definition of d as the number of components.)
2. The first entry is 2, so `v₁=2`. (Rule: mathematical positions start at 1.)
3. The second entry is −1, so `v₂=−1`.
4. The third entry is 3, so `v₃=3`.
5. Check by a different route: rebuild the tuple from the three answers, `(v₁,v₂,v₃)=(2,−1,3)`. It matches the original.

Task B: solve `(a,3)=(2,b)`.

1. Both sides have two components, so the comparison is allowed. (Rule: equality is defined between vectors of the same d.)
2. Compare first components: `a=2`. (Rule: equal vectors have equal first components.)
3. Compare second components: `3=b`, so `b=3`. (Rule: equal vectors have equal second components.)
4. Check: put the values back. The left side is `(2,3)`. The right side is `(2,3)`. They agree in both positions.

Task C: are `(1,3)` and `(2,2)` equal?

1. Compare first components: 1 and 2. They differ.
2. One differing position is enough. The vectors are not equal. (Rule: equality needs agreement in every position, so one disagreement settles it.)
3. Note what the sum test would have said: `1+3=4` and `2+2=4`. The sums agree although the vectors differ. A test that only compares sums gives the wrong answer here.

**In Python, line by line.** This snippet uses only plain Python. A **tuple** is Python's built-in ordered, unchangeable sequence; you write it with parentheses and commas. Predict each printed line before you run it.

<!-- run:021-01 -->
```python
v = (2, -1, 3)
w = (-1, 2, 3)

print("number of components:", len(v))
for k in range(len(v)):
    print("Python index", k, "is math position", k + 1, "and holds", v[k])

print("v == w            :", v == w)
print("set(v) == set(w)  :", set(v) == set(w))
print("sum(v) == sum(w)  :", sum(v) == sum(w))
print("(1, 3) == (2, 2)  :", (1, 3) == (2, 2))
print("sum test          :", sum((1, 3)) == sum((2, 2)))
print("(2, 2, 2) has", len((2, 2, 2)), "components; the set {2, 2, 2} has", len({2, 2, 2}), "member")
```

<!-- out:021-01 -->
```text
number of components: 3
Python index 0 is math position 1 and holds 2
Python index 1 is math position 2 and holds -1
Python index 2 is math position 3 and holds 3
v == w            : False
set(v) == set(w)  : True
sum(v) == sum(w)  : True
(1, 3) == (2, 2)  : False
sum test          : True
(2, 2, 2) has 3 components; the set {2, 2, 2} has 1 member
```

- Line 1, `v = (2, -1, 3)`: builds a tuple with three entries and binds the name `v` to it. Say: "v is assigned the tuple two, negative one, three."
- Line 2: `w` holds the same three numbers in a different order.
- Line 4, `len(v)`: `len` returns the number of entries. It prints 3. Say: "the length of v." In this lesson "length of a tuple" means its number of components. It does not mean geometric length; lesson 022 defines that.
- Line 5, `for k in range(len(v))`: `len(v)` is 3, so this is `range(3)`, which produces the integers 0, 1, 2 in order. The name `k` holds each of them in turn. Say: "for k in range of the length of v." (Once you know that the length is 3, you may think "range three", but read aloud what is written.)
- Line 6, `v[k]`: square brackets read one entry. `v[0]` is the first entry. The print shows both numbering systems side by side: Python index k is mathematical position k+1.
- Line 8, `v == w`: `==` on tuples compares position by position. Position 0 holds 2 in `v` and −1 in `w`, so the result is `False`.
- Line 9: a Python `set` forgets order and repeats. Both sets contain the members −1, 2 and 3, so the result is `True`. This is the reason a vector is not a set.
- Line 10: both sums are 4, so the sum test says `True` although the vectors differ.
- Lines 11 and 12: the counterexample from the text, `(1,3)` and `(2,2)`: unequal vectors, equal sums.
- Line 13: a tuple keeps repeated entries (three components); a set keeps one copy (one member).

**Picture.**

![Left: two arrows from the origin, a solid one to the point (3, 2) and a dashed one to the point (2, 3). Right: three boxes holding 2, −1 and 3, labelled with mathematical positions 1 to 3 above and Python indices 0 to 2 below.](../../figures/021_components.png)

Look at the left panel first. The solid arrow ends at `(3,2)`: three units along the horizontal axis, then two units up (the dotted leg). The dashed arrow ends at `(2,3)`. The two arrows use the same two numbers and point in different directions, so order matters. Then look at the right panel. Each box is one slot. The label above a box is its mathematical position (1, 2, 3). The label below is the Python index (0, 1, 2). Conclude: a vector is its values together with their positions, and the two numbering systems differ by one.

**Common mistake.** Using the mathematical position as the Python index. The third component `v₃` is `v[2]`, not `v[3]`. Run this to see the real error message.

<!-- run:021-02 -->
```python
v = (2, -1, 3)
print("v[2] =", v[2])
try:
    print(v[3])
except IndexError as e:
    print(type(e).__name__ + ":", e)
print("v[-1] =", v[-1])
```

<!-- out:021-02 -->
```text
v[2] = 3
IndexError: tuple index out of range
v[-1] = 3
```

The words `try:` and `except IndexError as e:` are new. Python runs the indented lines under `try`. If one of them raises an error of the named kind, Python stops that block, binds the error object to the name `e`, and runs the lines under `except` instead of stopping the program. The snippets in this lesson use this form to show an error message and continue. The print line `print(type(e).__name__ + ":", e)` has three new pieces. `type(e)` returns the kind (the class) of the error object, here `IndexError`. The dot reads an attribute of that class, and the attribute `__name__` (two underscores on each side) holds the class's name as text, `"IndexError"`. `+` between two pieces of text joins them, so `type(e).__name__ + ":"` is the text `"IndexError:"`. Printing `e` itself prints the error's message, `tuple index out of range`. Say: "print the name of the type of e, joined with a colon, then e."

`v[3]` asks for a fourth entry, and there is none, so Python raises `IndexError`. That error is the helpful case. The silent case is the last line: `v[-1]` is legal Python and means "the last entry", so an index that went one too low at the other end (`v[0-1]`) returns a value and no error. How to notice: when you translate `v_k` into code, write the offset once (`v[k-1]`) and test it on the first and the last component. The repair is the rule from the text: mathematical `v₁` is Python `v[0]`.

**Why a researcher cares.** In a Transformer every token is turned into a vector of `d_model` numbers, called its embedding. [Chapter 2, section 2.2](../../../tutorial/02_math_from_zero.md) introduces this with 4-component word vectors, and `code/transformer.py` builds the lookup table at line 217 (`nn.Embedding(vocab, d_model, ...)`) and reads it at line 222. With `d_model=512` each token is a vector in `ℝ⁵¹²`. That is 512 ordered slots, not a 512-dimensional physical space. Position matters there as it does here: swapping two unequal components after training can feed different values into slots that later layers interpret in a fixed order. The model's outputs can change without a shape error. Papers state `d_model` because it fixes the number of components in each embedding. Later matrix shapes also depend on other sizes. For example, the feed-forward layer's intermediate width `d_ff` is independent: line 118 builds `nn.Linear(d_model, d_ff)`, whose weight has shape `(d_ff, d_model)`. Keeping `d_model=4` while changing `d_ff` from 8 to 16 changes that shape from `(8,4)` to `(16,4)`.

## Coordinates require a convention

A geometric point represents a location relative to an origin and axes. A displacement represents a change from one point to another. If `P=(1,4)` and `Q=(5,2)`, the displacement from P to Q is `Q−P=(4,−2)`. Applying the same displacement to `R=(−3,7)` gives `(1,5)`. The displacement is unchanged even though its starting location differs.

Changing the origin changes point coordinates but leaves coordinate differences unchanged when the axes and units stay the same. Rotating or rescaling the axes can change the components of a displacement too. Components describe a vector relative to a chosen coordinate system; the numbers alone do not explain that system.

A **feature vector** records measurements in an agreed order. Suppose `x=(height, duration)` uses meters and seconds. The tuple `(1.8,12)` is meaningful only with that order and those units. Reversing the features without also changing the model's interpretation changes the input. Adding another record component by component has an arithmetic meaning, but whether its result describes a useful physical object is a separate question.

For coefficients, declare the order just as carefully. Under the convention `(constant, linear, quadratic)`, vector `(3,−2,5)` describes `3−2t+5t²`. Under a descending-power convention it describes another polynomial. A program can execute correctly while implementing the wrong convention.

### Step by step: coordinates require a convention

This part slows down the displacement `Q−P`, the effect of moving the origin, and the two examples of a convention that the numbers cannot state by themselves (feature order and coefficient order).

**Say it aloud.** Read `Q−P=(4,−2)` in two ways.

- Symbol by symbol: "Q minus P equals the tuple four, negative two."
- By meaning: "to go from the point P to the point Q, move four units in the first coordinate and two units backwards in the second coordinate."
- Say "the displacement from P to Q" for `Q−P`. The order of the words is the reverse of the order of the symbols: *from P to Q* is written *Q minus P* (end minus start). Do not say "the displacement between P and Q": that phrase loses the direction, and `P−Q` is the opposite displacement.
- Read `x=(height, duration)` as "x is the feature vector whose first component is height and whose second component is duration."

**How to think about it.** The same pair of numbers can play different roles. Ask:

1. Is this a point or a displacement? A **point** answers "where?" and needs an origin and axes. A **displacement** answers "how far and in which direction did something change?" and needs no starting place.
2. What would change if the origin moved? Every point's coordinates would change. A displacement between two points would not, provided the axes keep their directions and units.
3. Which operations make sense? Point minus point gives a displacement. Point plus displacement gives a point. Displacement plus displacement gives a displacement. "Point plus point" has no geometric meaning of its own, although the arithmetic can be carried out. (The section on weighted averages returns to this.)
4. For a feature vector: what is the order, and what are the units? `(1.8, 12)` under the convention (height in meters, duration in seconds) is a different input from `(12, 1.8)`.
5. What is the smallest example? On a number line, the points 3 and 7 have displacement `7−3=4`. Move the origin so that the points are called 13 and 17: the displacement is still 4.
6. What is it not saying? The components do not tell you which convention produced them. A program cannot detect a wrong convention from the numbers alone.

**By hand, every step.** Use `P=(1,4)`, `Q=(5,2)`, `R=(−3,7)`.

Task A: the displacement from P to Q.

1. Write end minus start: `Q−P=(5,2)−(1,4)`. (Rule: definition of displacement.)
2. Subtract first components: `5−1=4`.
3. Subtract second components: `2−4=−2`.
4. Assemble: `Q−P=(4,−2)`.

Task B: apply that displacement at R.

1. Write start plus displacement: `R+(Q−P)=(−3,7)+(4,−2)`.
2. Add first components: `−3+4=1`.
3. Add second components: `7+(−2)=5`.
4. Assemble: the new point is `(1,5)`.
5. Check by a different route: the displacement from R to the new point must be the one we applied. `(1,5)−(−3,7)=(1−(−3),5−7)=(4,−2)`. It matches.

Task C: move the origin to the old point `(1,1)` and recompute. In the new system every point's coordinates are its old coordinates minus `(1,1)`.

1. New coordinates of P: `(1−1,4−1)=(0,3)`.
2. New coordinates of Q: `(5−1,2−1)=(4,1)`.
3. New displacement: `(4−0,1−3)=(4,−2)`.
4. Compare with Task A: the same `(4,−2)`. The point coordinates changed; the displacement did not.
5. The general reason, in symbols, one component at a time (the rules for adding and subtracting whole vectors come in the next section, so this step uses only real numbers). Let c be any shift and k any position. Component k of the new displacement is `(Q_k−c_k)−(P_k−c_k)`. Subtracting a difference of real numbers changes the sign of each of its terms: `(Q_k−c_k)−(P_k−c_k)=Q_k−c_k−P_k+c_k`. Reorder the terms (commutative law of real addition): `=Q_k−P_k+(c_k−c_k)=Q_k−P_k+0=Q_k−P_k`. The two copies of `c_k` cancel. This holds in every position k, so the new displacement equals `Q−P`. (In vector notation, after the next section: `(Q−c)−(P−c)=Q−P`.)

Task D: one coefficient vector under two conventions. Take `(3,−2,5)` and evaluate the polynomial at `t=2`.

1. Convention (constant, linear, quadratic): the polynomial is `3−2t+5t²`.
2. Compute `t²=2·2=4`.
3. Compute `5t²=5·4=20`.
4. Compute `−2t=−2·2=−4`.
5. Add: `3+(−4)+20=19`.
6. Convention (quadratic, linear, constant): the polynomial is `3t²−2t+5`.
7. Compute `3t²=3·4=12`.
8. Add: `12+(−4)+5=13`.
9. The same three stored numbers give 19 under one convention and 13 under the other. Neither calculation contains an arithmetic error.

**In Python, line by line.** Plain Python. The snippet repeats Tasks A to D.

<!-- run:021-03 -->
```python
P = (1, 4)
Q = (5, 2)
R = (-3, 7)

d = (Q[0] - P[0], Q[1] - P[1])
print("displacement from P to Q:", d)

moved = (R[0] + d[0], R[1] + d[1])
print("R moved by d:", moved)

c = (1, 1)
P_new = (P[0] - c[0], P[1] - c[1])
Q_new = (Q[0] - c[0], Q[1] - c[1])
d_new = (Q_new[0] - P_new[0], Q_new[1] - P_new[1])
print("after moving the origin: P is", P_new, "Q is", Q_new, "displacement is", d_new)
print("displacement unchanged:", d_new == d)

coeffs = (3, -2, 5)
t = 2
ascending = coeffs[0] + coeffs[1] * t + coeffs[2] * t**2
descending = coeffs[0] * t**2 + coeffs[1] * t + coeffs[2]
print("constant-first convention:", ascending)
print("quadratic-first convention:", descending)
```

<!-- out:021-03 -->
```text
displacement from P to Q: (4, -2)
R moved by d: (1, 5)
after moving the origin: P is (0, 3) Q is (4, 1) displacement is (4, -2)
displacement unchanged: True
constant-first convention: 19
quadratic-first convention: 13
```

- Lines 1 to 3: three tuples. The names are capital letters because the text uses capitals for points. Python attaches no meaning to the case of a name.
- Line 5: `Q[0] - P[0]` is the first component of the end minus the first component of the start, `5−1`. `Q[1] - P[1]` is `2−4`. The outer parentheses and the comma build a new tuple. After this line `d` holds `(4, -2)`. Say: "d is the tuple of Q zero minus P zero, and Q one minus P one."
- Line 8: point plus displacement, component by component. `moved` holds `(1, 5)`.
- Line 11: `c` is the old point that becomes the new origin.
- Lines 12 and 13: every point loses c. `P_new` holds `(0, 3)` and `Q_new` holds `(4, 1)`.
- Line 14: the displacement in the new coordinates, `(4, -2)` again.
- Line 16: `==` compares the two displacement tuples position by position and prints `True`.
- Lines 18 to 21: `t**2` is Python's power operator, "t to the power two". `ascending` reads `coeffs[0]` as the constant. `descending` reads `coeffs[0]` as the quadratic coefficient. Both lines run without error. They print 19 and 13.

**Picture.**

![A coordinate plane with a solid arrow from P = (1, 4) to Q = (5, 2) and a dashed arrow with the same components from R = (−3, 7) to (1, 5). Dotted legs mark plus 4 in x and minus 2 in y for each arrow.](../../figures/021_displacement.png)

Look first at the solid arrow from P to Q and its two dotted legs: 4 to the right, then 2 down. Those legs are the components `(4,−2)`. Then find the dashed arrow that starts at R. Its legs are the same: 4 to the right, 2 down. The horizontal axis is the first component and the vertical axis is the second. Conclude: the two arrows are the same displacement drawn at two different starting points. A displacement has components but no home position.

**Common mistake.** Subtracting in the wrong order. "From P to Q" is `Q−P`. Writing `P−Q` gives `(1−5,4−2)=(−4,2)`, the displacement from Q to P, which points the opposite way. Applying it at R gives `(−3−4,7+2)=(−7,9)` in place of `(1,5)`. There is no error message, because the arithmetic is legal. How to notice: apply your displacement to the start point and check that you arrive at the end point. `P+(Q−P)=(1+4,4−2)=(5,2)=Q` passes. `P+(P−Q)=(1−4,4+2)=(−3,6)` is not Q, so that order fails. The repair: say "end minus start" aloud each time you write a displacement.

**Why a researcher cares.** Every table of numbers that a model reads carries conventions that the numbers cannot state. The embedding table in `code/transformer.py` (line 217) has one row per token id: row 7 belongs to token id 7 only because the tokenizer and the model agree on the numbering. If another tokenizer gives different meanings to ids that stay within the table's range, lookup at line 222 can silently return rows for the wrong tokens. An id outside that range raises an error: a table with 3 rows accepts ids 0, 1 and 2, but id 3 raises `IndexError: index out of range in self`. An id whose token meaning agrees does not cause this mismatch. [Chapter 2, section 2.2](../../../tutorial/02_math_from_zero.md) gives each slot of its small word vectors a meaning for teaching; in a trained model no one assigns those meanings, so the only protection is to keep the same order everywhere. The same failure appears with feature columns: a model trained on (height, duration) and evaluated on (duration, height) returns numbers that look normal. In research this shows up as a result that cannot be reproduced after a data-loading change, and shape checks pass the whole time.

## Vector addition combines corresponding components

For u and v in the same ℝ^d, define addition by:

```text
u+v = (u₁+v₁,...,u_d+v_d).
```

For `u=(2,−1,3)` and `v=(−4,2,1)`, their sum is `(−2,1,4)`. We add first to first, second to second, and third to third. This is **componentwise** addition. Ordinary addition between `(1,2)` and `(3,4,5)` is not defined in this convention: there is no corresponding third component in the first vector.

For displacements, vector addition represents successive moves. Moving `(2,−1)` and then `(−4,2)` gives total displacement `(−2,1)`. Moving them in the opposite order reaches the same final location. This does not say every operation performed during a journey is order-independent; it describes the addition of these displacements.

The **zero vector** in ℝ^d has d zero components. It is the additive identity: `v+0=v`. The additive inverse `−v` negates each component, so `v+(−v)=0`. Subtraction means addition of that inverse: `u−v=u+(−v)`. The zero vectors in ℝ² and ℝ³ have different shapes even though we often use the same symbol 0 for both.

The familiar laws follow component by component from real arithmetic:

```text
u+v = v+u
(u+v)+w = u+(v+w).
```

For example, component k of either side of the second identity is the sum of the three real numbers u_k, v_k, and w_k. Associativity of real addition establishes the equality for every component, hence for the vectors. Checking one numerical triple would illustrate this proof rather than replace it.

### Step by step: vector addition combines corresponding components

This part slows down the definition of addition, the case where addition is not defined, the zero vector, the additive inverse, subtraction, and the proof of the two laws.

**Say it aloud.** Read `u+v=(u₁+v₁,...,u_d+v_d)` in two ways.

- Symbol by symbol: "u plus v equals the tuple u sub one plus v sub one, and so on, up to u sub d plus v sub d."
- By meaning: "to add two vectors with the same number of components, add the numbers in matching positions; the result has the same number of components."
- For one component, read `(u+v)_k=u_k+v_k` as "component k of u plus v equals component k of u plus component k of v." The plus sign on the left adds vectors. The plus sign on the right adds real numbers. They are different operations that share a symbol.
- Read `v+0=v` as "v plus the zero vector equals v." Say "the zero vector", not "zero", when a listener could take 0 for the number.
- Read `−v` as "negative v" or "the additive inverse of v": the vector that adds with v to give the zero vector.

**How to think about it.**

1. What kind of object is `u+v`? A vector with the same d as u and v. Two vectors go in, one vector comes out.
2. When is it defined? Only when u and v have the same number of components. `(1,2)+(3,4,5)` is not defined: position 3 of the second vector has no partner.
3. What is fixed and what varies? The position k is fixed inside each small addition. Nothing from position 1 ever mixes with position 2.
4. What is the smallest example? In `ℝ¹`, `(2)+(5)=(7)`: ordinary addition of numbers.
5. What is it not saying? It does not say that the sum is meaningful in an application. Adding a height in meters to another height in meters gives a height. Adding the feature vector of one person to that of another gives a legal tuple that may describe nothing useful.
6. What does it look like? For displacements, do the first move, then start the second move where the first one ended. The sum is the single move from the first start to the final end.

**By hand, every step.** Use `u=(2,−1,3)` and `v=(−4,2,1)`.

Task A: `u+v`.

1. Check the shapes: u has 3 components, v has 3 components. The sum is defined.
2. Position 1: `2+(−4)=−2`.
3. Position 2: `−1+2=1`.
4. Position 3: `3+1=4`.
5. Assemble: `u+v=(−2,1,4)`.

Task B: `v+u`, to see commutativity on this example.

1. Position 1: `−4+2=−2`.
2. Position 2: `2+(−1)=1`.
3. Position 3: `1+3=4`.
4. Assemble: `v+u=(−2,1,4)`, the same vector as Task A. This is one example. The proof below covers every case.

Task C: the zero vector and the inverse.

1. The zero vector in `ℝ³` is `0=(0,0,0)`.
2. `u+0=(2+0,−1+0,3+0)=(2,−1,3)=u`. (Rule: adding the number 0 changes no number.)
3. Negate each component of u: `−u=(−2,1,−3)`.
4. `u+(−u)=(2+(−2),−1+1,3+(−3))=(0,0,0)`. (Rule: a number plus its negative is 0.)

Task D: subtraction `u−v`, by the definition `u−v=u+(−v)`.

1. Negate v: `−v=(4,−2,−1)`.
2. Position 1: `2+4=6`.
3. Position 2: `−1+(−2)=−3`.
4. Position 3: `3+(−1)=2`.
5. Assemble: `u−v=(6,−3,2)`.
6. Check by a different route: add v back. `(6,−3,2)+(−4,2,1)=(2,−1,3)=u`. Correct.

Now the proof of `(u+v)+w=u+(v+w)`, slowed down.

- What is to be shown: two vectors are equal. By the definition of vector equality, this means their components agree in every position k from 1 to d.
- What may be assumed: u, v and w are in the same `ℝ^d`; the definition of vector addition; and the associative law for real numbers, `(a+b)+c=a+(b+c)`, from lesson 002.

1. Fix one position k. It can be any of 1, ..., d; nothing below depends on which.
2. Component k of `u+v` is `u_k+v_k`. (Definition of vector addition.)
3. Component k of `(u+v)+w` is `(u_k+v_k)+w_k`. (Definition of vector addition again, applied to the vectors `u+v` and `w`.)
4. Component k of `v+w` is `v_k+w_k`. (Definition.)
5. Component k of `u+(v+w)` is `u_k+(v_k+w_k)`. (Definition.)
6. `(u_k+v_k)+w_k=u_k+(v_k+w_k)`. (Associative law for the three real numbers `u_k`, `v_k`, `w_k`. This is the only place the real-number law is used.)
7. Step 6 holds for the arbitrary k of step 1, so it holds for every position. Therefore the two vectors are equal. (Definition of vector equality.)

Where each hypothesis is used: "same d" is used in steps 2 to 5, where each addition must be defined. The real-number law is used in step 6. The proof of `u+v=v+u` has the same shape, with the commutative law `a+b=b+a` in step 6.

A numerical triple illustrates the law: with `w=(1,1,1)`, `(u+v)+w=(−2,1,4)+(1,1,1)=(−1,2,5)` and `u+(v+w)=(2,−1,3)+(−3,3,2)=(−1,2,5)`. That is a check of one case. The seven steps above cover all cases at once, because they never used the particular numbers.

**In Python, line by line.** Plain Python, written three ways: a loop that builds the result one position at a time, then the compact form the lesson's own code uses, then a reusable function that refuses unequal lengths.

<!-- run:021-04 -->
```python
u = (2, -1, 3)
v = (-4, 2, 1)

result = []
for k in range(len(u)):
    s = u[k] + v[k]
    print("k =", k, ":", u[k], "+", v[k], "=", s)
    result.append(s)
total = tuple(result)
print("loop result   :", total)

compact = tuple(u[k] + v[k] for k in range(len(u)))
print("compact result:", compact)


def add(a, b):
    if len(a) != len(b):
        raise ValueError(f"cannot add: {len(a)} components and {len(b)} components")
    return tuple(a[k] + b[k] for k in range(len(a)))


print("add(u, v)     :", add(u, v))
print("add(v, u)     :", add(v, u))
zero = (0, 0, 0)
minus_u = tuple(-x for x in u)
print("u + zero      :", add(u, zero))
print("u + (-u)      :", add(u, minus_u))
w = (1, 1, 1)
print("(u + v) + w   :", add(add(u, v), w))
print("u + (v + w)   :", add(u, add(v, w)))
try:
    add((1, 2), (3, 4, 5))
except ValueError as e:
    print(type(e).__name__ + ":", e)
```

<!-- out:021-04 -->
```text
k = 0 : 2 + -4 = -2
k = 1 : -1 + 2 = 1
k = 2 : 3 + 1 = 4
loop result   : (-2, 1, 4)
compact result: (-2, 1, 4)
add(u, v)     : (-2, 1, 4)
add(v, u)     : (-2, 1, 4)
u + zero      : (2, -1, 3)
u + (-u)      : (0, 0, 0)
(u + v) + w   : (-1, 2, 5)
u + (v + w)   : (-1, 2, 5)
ValueError: cannot add: 2 components and 3 components
```

- Line 4, `result = []`: an empty list. A **list** is Python's changeable sequence; the loop will add one number to it per position.
- Line 5: `k` takes the values 0, 1, 2.
- Line 6: `s` holds the sum for the current position. On the first pass `s` is `2 + (-4)`, which is −2.
- Line 7: prints the small addition, so you can compare each pass with steps 2 to 4 of Task A.
- Line 8, `result.append(s)`: puts `s` at the end of the list. After three passes `result` is `[-2, 1, 4]`.
- Line 9: `tuple(result)` converts the list to a tuple, `(-2, 1, 4)`.
- Line 12: the same calculation in one line. Read it from the right: "for k in range of the length of u, produce u at k plus v at k; collect the produced values into a tuple." The part inside `tuple(...)` is a **generator expression**: a loop written inside an expression.
- Lines 16 to 19: `def add(a, b):` defines a function named `add` with two inputs. The indented lines are its body. Line 17 compares the lengths. Line 18, `raise ValueError(...)`, stops the function with an error that carries a message; the `f"..."` form inserts the values of the expressions in braces into the text. Line 19 returns the componentwise sum.
- Lines 22 and 23: both orders give `(-2, 1, 4)`.
- Lines 24 to 27: `tuple(-x for x in u)` negates each entry; here the loop runs over the values directly and no index is needed. The two prints show the identity and the inverse.
- Lines 28 to 30: both groupings give `(-1, 2, 5)`.
- Lines 31 to 34: adding a 2-component and a 3-component tuple reaches the `raise` line. The `except` block prints the error's type and message.

**Picture.**

![Left: arrows u = (3, 1) and v = (1, 2) drawn tip to tail in both orders, forming a parallelogram whose far corner is (4, 3), with the sum drawn as the diagonal. Right: the moves (2, −1) and (−4, 2) drawn tip to tail on one line, ending at (−2, 1).](../../figures/021_addition.png)

**Moving picture.** [Add, scale, and average vectors](../../viz/pages/021_vectors_add_scale_and_average.html) Watch (3, 1) + (1, 2) reach (4, 3), then scale the arrow (2, 1) through zero and into reverse. Follow (1 − t)P + tQ with P = (1, 4) and Q = (5, 2) along and beyond their segment. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, an operation selector, sliders for the scalar and the weight, draggable arrow tips, 2 questions to answer before you look, and a Python program that prints the same numbers. First add the components of (3, 1) and (1, 2), then compute R(1/4) by hand.

Start with the left panel. Follow the thick solid arrow u from the origin to `(3,1)`, then the thick dashed arrow v from there to `(4,3)`. That path is "u, then v". Now follow the thin dashed arrow v from the origin to `(1,2)`, then the thin solid arrow u to `(4,3)`. That path is "v, then u". Both paths end at the black dot. The dash-dot diagonal is the sum `u+v=(4,3)`. The four arrows form a parallelogram, and the picture shows `u+v=v+u` as "both routes reach the same corner". The right panel draws the lesson's own example. The first move `(2,−1)` goes 2 right and 1 down. The second move `(−4,2)` goes 4 left and 2 up: twice as far in exactly the opposite direction. So it points backwards along the same line, and the total `(−2,1)` lies on that line too. (The next section names this relation: `(−4,2)` is the scalar `−2` times `(2,−1)`.) The arrows are drawn slightly apart so that you can see all three.

**Common mistake.** Adding with `zip` and not checking the lengths. `zip(a, b)` pairs the first entries, then the second entries, and so on. When one input is longer, `zip` stops at the end of the shorter one and reports nothing.

<!-- run:021-05 -->
```python
a = (1, 2)
b = (3, 4, 5)

silent = tuple(x + y for x, y in zip(a, b))
print("zip, no check :", silent)

try:
    strict = tuple(x + y for x, y in zip(a, b, strict=True))
except ValueError as e:
    print(type(e).__name__ + ":", e)

print("tuple +       :", a + b)
```

<!-- out:021-05 -->
```text
zip, no check : (4, 6)
ValueError: zip() argument 2 is longer than argument 1
tuple +       : (1, 2, 3, 4, 5)
```

The first print shows a 2-component answer for an addition that is not defined. The 5 was dropped and nothing warned you. How to notice: print `len` of both inputs and of the result. The repair is `zip(a, b, strict=True)`, which raises `ValueError` when the lengths differ, or an explicit length check as in `add` above. The last line shows the other trap, which the original text also names: `+` between two tuples joins them end to end and gives five entries.

**Why a researcher cares.** Vector addition is the operation that connects the parts of a Transformer. In `code/transformer.py`, line 243 adds a position vector to each token's embedding (`x + self.pe[:, : x.size(1)]`), and lines 142 and 143 add each sublayer's output to its input (`x + self.dropout(sublayer(...))`), the "residual connection" of [Chapter 7, sections 7.4 and 7.5](../../../tutorial/07_transformer_architecture.md). Both additions are defined only because every vector involved has `d_model` components; the paper says the position vectors "have the same dimension d_model as the embeddings, so that the two can be summed". A common research bug is an addition whose shapes are not equal but are still compatible under an automatic stretching rule (the section on shapes below shows it): the code runs and the result is a different object from the one intended.

## A scalar multiplies every component

A **scalar** here is a real number. For scalar a and vector v, define:

```text
av = (av₁,...,av_d).
```

With `v=(2,−1,3)`, `3v=(6,−3,9)` and `−v=(−2,1,−3)`. Multiplication by zero gives the zero vector. For a geometric displacement, a positive scalar changes its length by that factor, a negative scalar also reverses direction, and zero removes the displacement. This geometric interpretation assumes the coordinates describe compatible lengths.

Scalar multiplication and addition obey distributive laws:

```text
a(u+v)=au+av
(a+b)v=av+bv
a(bv)=(ab)v
1v=v.
```

These are identities for all allowed scalars and equal-dimension vectors. In the first identity, component k on each side equals `a(u_k+v_k)=au_k+av_k`. The proof uses scalar distributivity; no new numerical assumption is hidden in the vector notation.

An expression such as `2u−3v` combines scaled vectors. Such a finite sum is called a **linear combination**. That term names the construction here; lesson 025 will examine all outputs obtainable from a collection of vectors. For `u=(1,2)` and `v=(3,−1)`, `2u−3v=(2,4)−(9,−3)=(−7,7)`.

Do not assume that juxtaposition of two vectors defines a product. Scalar-vector multiplication is defined above. The next lesson defines a dot product, which produces a scalar. Other products have other rules. Likewise, `1/v` has no general meaning established by these vector operations.

### Step by step: a scalar multiplies every component

This part slows down the definition `av`, the three special scalars (zero, one, negative one), the proof of one distributive law, and the linear combination `2u−3v`.

**Say it aloud.** Read `av=(av₁,...,av_d)` in two ways.

- Symbol by symbol: "a v equals the tuple a times v sub one, and so on, up to a times v sub d."
- By meaning: "to multiply a vector by a number, multiply every component by that number."
- Say "a times v" or "the scalar a times the vector v". Say **scalar** for the single real number and **vector** for the tuple. The word scalar comes from "scale": the number scales the vector.
- Read `2u−3v` as "two u minus three v" and, by meaning, "scale u by two, scale v by three, and subtract the second result from the first."
- Do not read `uv` (two vectors side by side) as a product. This lesson defines no product of two vectors. Lesson 022 defines one, the dot product, and it is written with a dot.

**How to think about it.**

1. What kind of object is `av`? A vector with the same d as v. A scalar and a vector go in; a vector comes out.
2. When is it defined? Always. Any real number can scale any vector. There is no shape condition, unlike addition.
3. What is fixed and what varies? The scalar a is the same in every position. The component `v_k` changes from position to position.
4. What happens for special scalars? `1v=v` (nothing changes). `0v` is the zero vector. `(−1)v=−v` (every sign flips). For a nonzero displacement, a scalar a multiplies its length by `|a|`, the absolute value of a: the length grows when `|a|>1`, stays the same when `|a|=1`, and shrinks when `0<|a|<1`; and when `a<0` the direction is also reversed. So `−1` reverses without changing the length, `−1/2` halves the length and reverses, and `−3` triples the length and reverses. The original sentence "a positive scalar changes its length by that factor, a negative scalar also reverses direction" means this: for a negative scalar the length factor is `|a|`, not the negative number a. The zero displacement is the exception: every scalar gives the zero displacement again, which has length 0 and no direction to reverse. (Lesson 022 defines length; this item uses the picture of an arrow.)
5. What is the smallest example? `3(2)=(6)` in `ℝ¹`: ordinary multiplication.
6. What is it not saying? It does not define dividing by a vector. `v/2` means `(1/2)v` and is defined. `2/v` is not defined by anything in this lesson.
7. What is a linear combination? Scale some vectors, then add the results: `au+bv`. Every vector operation in this lesson is a special case. Addition is `1u+1v`. Scaling is `au+0v`. Subtraction is `1u+(−1)v`.

**By hand, every step.** Use `v=(2,−1,3)`.

Task A: `3v`, `−v` and `0v`.

1. `3v`: position 1 is `3·2=6`; position 2 is `3·(−1)=−3`; position 3 is `3·3=9`. Assemble: `(6,−3,9)`.
2. `−v=(−1)v`: `(−1)·2=−2`; `(−1)·(−1)=1`; `(−1)·3=−3`. Assemble: `(−2,1,−3)`.
3. `0v`: `0·2=0`; `0·(−1)=0`; `0·3=0`. Assemble: `(0,0,0)`, the zero vector.
4. Check `3v` by a different route: `3v=v+v+v`. Position 1: `2+2+2=6`. Position 2: `−1−1−1=−3`. Position 3: `3+3+3=9`. The same `(6,−3,9)`.

Task B: the linear combination `2u−3v` with `u=(1,2)` and `v=(3,−1)`.

1. Scale u: `2u=(2·1,2·2)=(2,4)`.
2. Scale v: `3v=(3·3,3·(−1))=(9,−3)`.
3. Subtract position 1: `2−9=−7`.
4. Subtract position 2: `4−(−3)=4+3=7`. (Rule: subtracting a negative number adds its absolute value.)
5. Assemble: `2u−3v=(−7,7)`.
6. Check by a different route, one component at a time and without the intermediate vectors: position 1 is `2·1−3·3=2−9=−7`; position 2 is `2·2−3·(−1)=4+3=7`. The same result.

Task C: check `a(u+v)=au+av` with `a=2`, `u=(1,2)`, `v=(3,−1)`.

1. Left side, inside first: `u+v=(1+3,2+(−1))=(4,1)`.
2. Left side, scale: `2(4,1)=(8,2)`.
3. Right side: `2u=(2,4)`.
4. Right side: `2v=(6,−2)`.
5. Right side, add: `(2+6,4+(−2))=(8,2)`.
6. Both sides are `(8,2)`.

Now the proof of `a(u+v)=au+av` for all cases, slowed down.

- What is to be shown: the vectors `a(u+v)` and `au+av` agree in every position k.
- What may be assumed: u and v are in the same `ℝ^d`; a is a real number; the definitions of vector addition and scalar multiplication; and the distributive law for real numbers, `a(b+c)=ab+ac`, from lesson 002.

1. Fix any position k.
2. Component k of `u+v` is `u_k+v_k`. (Definition of vector addition; uses "same d".)
3. Component k of `a(u+v)` is `a(u_k+v_k)`. (Definition of scalar multiplication.)
4. Component k of `au` is `au_k`, and component k of `av` is `av_k`. (Definition of scalar multiplication, twice.)
5. Component k of `au+av` is `au_k+av_k`. (Definition of vector addition.)
6. `a(u_k+v_k)=au_k+av_k`. (Distributive law for the real numbers a, `u_k`, `v_k`. This is the only fact about real numbers that the proof uses.)
7. k was arbitrary, so the two vectors agree in every position and are equal. (Definition of vector equality.)

The other three laws in the displayed block are proved the same way. Each one reduces, in step 6, to one law of real arithmetic: `(a+b)v_k=av_k+bv_k` (distributive law), `a(bv_k)=(ab)v_k` (associative law of multiplication), `1·v_k=v_k` (one is the multiplicative identity).

**In Python, line by line.** Plain Python. The functions `add` and `scale` together are enough for every calculation in this lesson.

<!-- run:021-06 -->
```python
def add(a, b):
    if len(a) != len(b):
        raise ValueError("lengths differ")
    return tuple(a[k] + b[k] for k in range(len(a)))


def scale(c, a):
    return tuple(c * x for x in a)


v = (2, -1, 3)
for c in (3, 1, 0, -1):
    print(c, "times v =", scale(c, v))

u2 = (1, 2)
v2 = (3, -1)
first = scale(2, u2)
second = scale(-3, v2)
print("2u       =", first)
print("-3v      =", second)
print("2u - 3v  =", add(first, second))

print("2(u + v) =", scale(2, add(u2, v2)))
print("2u + 2v  =", add(scale(2, u2), scale(2, v2)))
print("(2 + 5)v =", scale(2 + 5, v2), "and 2v + 5v =", add(scale(2, v2), scale(5, v2)))
print("2(5v)    =", scale(2, scale(5, v2)), "and (2*5)v =", scale(2 * 5, v2))
```

<!-- out:021-06 -->
```text
3 times v = (6, -3, 9)
1 times v = (2, -1, 3)
0 times v = (0, 0, 0)
-1 times v = (-2, 1, -3)
2u       = (2, 4)
-3v      = (-9, 3)
2u - 3v  = (-7, 7)
2(u + v) = (8, 2)
2u + 2v  = (8, 2)
(2 + 5)v = (21, -7) and 2v + 5v = (21, -7)
2(5v)    = (30, -10) and (2*5)v = (30, -10)
```

- Lines 1 to 4: the `add` function from the previous part.
- Lines 7 and 8: `scale(c, a)` multiplies every entry `x` of the tuple `a` by the number `c` and collects the products in a new tuple. The input `a` is not changed. Say: "scale returns the tuple of c times x, for x in a."
- Lines 11 to 13: the loop runs with `c` equal to 3, then 1, then 0, then −1. The four printed tuples are `3v`, `v`, the zero vector and `−v`.
- Lines 17 and 18: `first` holds `(2, 4)`. `second` holds `(-9, 3)`: the code scales by −3 and will then add, which is how subtraction is defined (`2u−3v=2u+(−3)v`).
- Line 21: `add(first, second)` gives `(-7, 7)`, matching Task B.
- Lines 23 and 24: the two sides of `a(u+v)=au+av` for these inputs. Both print `(8, 2)`.
- Lines 25 and 26: one numerical instance each of `(a+b)v=av+bv` and `a(bv)=(ab)v`. These are checks of single cases, not proofs.

**Picture.**

![Five rows, each with its own baseline. From top to bottom: the arrow 2v = (4, 2), the arrow v = (2, 1), the arrow 0.5v = (1, 0.5), a single dot for 0v, and the arrow −1v = (−2, −1) pointing the opposite way.](../../figures/021_scaling.png)

Find the second row first: the black arrow is `v=(2,1)`. Compare the row above it: `2v` has the same slope and twice the length. The third row, `0.5v`, has the same slope and half the length. The fourth row has only a dot: `0v` is the zero vector and has no direction. The bottom row, `−1v`, has the same length as v and points the opposite way (it is also dashed, so the reversal does not depend on colour). The horizontal axis is the first component; each row has its own baseline so that the arrows do not lie on top of each other. Conclude: a scalar never turns an arrow to a new line. It only stretches, shrinks or reverses it along the line it is already on, or, for the scalar 0, collapses it to a single point.

**Common mistake.** Using Python's `*` on a tuple and expecting scaling. For a tuple, `3 * v` means "repeat v three times", and a decimal multiplier is an error.

<!-- run:021-07 -->
```python
v = (2, -1, 3)
print("3 * v            :", 3 * v)
print("components now   :", len(3 * v))
print("0 * v            :", 0 * v)
try:
    print(0.5 * v)
except TypeError as e:
    print(type(e).__name__ + ":", e)
print("intended 3v      :", tuple(3 * x for x in v))
print("intended 0.5v    :", tuple(0.5 * x for x in v))
```

<!-- out:021-07 -->
```text
3 * v            : (2, -1, 3, 2, -1, 3, 2, -1, 3)
components now   : 9
0 * v            : ()
TypeError: can't multiply sequence by non-int of type 'float'
intended 3v      : (6, -3, 9)
intended 0.5v    : (1.0, -0.5, 1.5)
```

`3 * v` has nine entries, not three. `0 * v` is the empty tuple `()`, not the zero vector `(0, 0, 0)`. `0.5 * v` raises `TypeError` because a sequence cannot be repeated half a time. How to notice: check `len` of the result; scaling never changes the number of components. The repair is the explicit loop over components (the last two lines), or NumPy arrays, which the section on shapes introduces and for which `*` does mean componentwise scaling.

**Why a researcher cares.** Scaling and linear combinations appear at three places you can open now. (1) `code/transformer.py` line 222 multiplies every embedding by the scalar `math.sqrt(self.d_model)`; [Chapter 7, section 7.3](../../../tutorial/07_transformer_architecture.md) quotes the paper's sentence for it. (2) [Chapter 2, section 2.11](../../../tutorial/02_math_from_zero.md) writes the gradient-descent update `w_new = w_old − η·(slope)`. When w is a vector of parameters, that update is the linear combination `1·w+(−η)·g` of the parameter vector and the gradient vector g. (3) The same chapter's section 2.2 computes `king − man + woman`, a linear combination with scalars 1, −1 and 1. A frequent error in experiments is a scalar applied to the wrong term, for example a learning rate applied twice or a missing minus sign; because scaling is defined for every shape, no shape check can catch it. Compare a small update with its hand calculation. A decrease in loss alone does not establish that the update is correct. For example, take loss `L(w)=w²`, `w=1`, the slope `g=2`, and learning rate `η=0.1`. The intended update gives `1−0.1·2=0.8`, with loss `0.8²=0.64`. Applying the learning rate twice gives `1−0.1·0.1·2=0.98`, with loss `0.98²=0.9604`. Both losses are below the initial loss 1, although the second update is wrong.

## Weighted averages and segment points

The midpoint of coordinate points P and Q is `(P+Q)/2`, meaning multiply their componentwise sum by scalar 1/2. More generally,

```text
R(t)=(1−t)P+tQ=P+t(Q−P).
```

For `0≤t≤1`, this describes the straight segment from P to Q. At t=0 it gives P; at t=1 it gives Q. With P=(1,4), Q=(5,2), and t=1/4, it gives `(2,7/2)`. The coefficients sum to one, so this construction behaves as a point when the origin is moved.

The same formula is defined for real t outside that interval, but then it follows the line beyond an endpoint. At t=2 it gives `(9,0)`, beyond Q. Distinguish an algebraically permitted parameter from the restricted domain of a segment. A weighted sum with negative weights need not lie between its inputs.

### Step by step: weighted averages and segment points

**A correction to the text above.** The statement that a parameter outside the interval follows the line beyond an endpoint assumes `P≠Q`. The worked endpoints above are distinct. If `P=Q`, then `Q−P=0`, so `R(t)=P+t·0=P` for every real t. The segment is one point. For example, with `P=Q=(1,4)` and `t=2`, `(1−2)P+2Q=(−1,−4)+(2,8)=(1,4)`, still on that segment.

This part slows down the formula `R(t)=(1−t)P+tQ`, its second form `P+t(Q−P)`, the difference between the segment and the whole line, and the remark that the coefficients sum to one.

**Say it aloud.** Read `R(t)=(1−t)P+tQ=P+t(Q−P)` in two ways.

- Symbol by symbol: "R of t equals the quantity one minus t, times P, plus t times Q; this equals P plus t times the quantity Q minus P."
- By meaning, first form: "a weighted average of P and Q, with weight one minus t on P and weight t on Q."
- By meaning, second form: "start at P and travel the fraction t of the displacement from P to Q."
- Read `0≤t≤1` as "t is between zero and one, endpoints included."
- Say "R of t", not "R times t". R is a function: its input is the number t and its output is a point.

**How to think about it.**

1. What kind of object is `R(t)`? For each real number t, a point with the same number of coordinates as P and Q. So R is a function from numbers to points.
2. What is fixed and what varies? P and Q are fixed. The parameter t varies.
3. What do the weights do? The two weights `1−t` and `t` always add to 1, because `(1−t)+t=1`. As t increases, weight moves from P to Q.
4. Which inputs are allowed? If `P≠Q`, any real t gives a point on their line, and the point is on their segment exactly when `0≤t≤1`. The formula does not enforce that restriction. If `P=Q`, every real t gives the single point P, so every t gives a point on that one-point segment.
5. What are the smallest examples? `t=0` gives P. `t=1` gives Q. `t=1/2` gives the midpoint.
6. What is it not saying? It does not say that a weighted sum is "between" its inputs in general. Nonnegative weights that sum to one guarantee this. For two distinct endpoints, the point is on the segment exactly when both weights are nonnegative, which here means `0≤t≤1`. Coincident endpoints give the same point even with a negative weight.

**By hand, every step.** Use `P=(1,4)` and `Q=(5,2)`.

Task A: `t=1/4` with the first form.

1. Weight on P: `1−t=1−1/4=3/4`.
2. Weight on Q: `t=1/4`.
3. Scale P: `(3/4)(1,4)=(3/4,12/4)=(3/4,3)`.
4. Scale Q: `(1/4)(5,2)=(5/4,2/4)=(5/4,1/2)`.
5. Add position 1: `3/4+5/4=8/4=2`.
6. Add position 2: `3+1/2=6/2+1/2=7/2`.
7. Assemble: `R(1/4)=(2,7/2)`.

Task B: the same t with the second form, as a check by a different route.

1. Displacement: `Q−P=(5−1,2−4)=(4,−2)`.
2. Scale it: `(1/4)(4,−2)=(1,−1/2)`.
3. Add to P, position 1: `1+1=2`.
4. Add to P, position 2: `4+(−1/2)=8/2−1/2=7/2`.
5. Assemble: `(2,7/2)`. The two forms agree.

Task C: why the two forms always agree.

Two small facts are used below. Both come from the laws of the previous section.

- Fact 1: `(−t)P=−(tP)`. Proof: `(−t)P=((−1)t)P` because `−t=(−1)t` for real numbers; `((−1)t)P=(−1)(tP)` by the law `a(bv)=(ab)v` read from right to left; and `(−1)w=−w` for any vector w (each component `(−1)w_k` is `−w_k`), applied with `w=tP`.
- Fact 2: `−(tP)=t(−P)`. Proof: `−(tP)=(−1)(tP)=((−1)t)P=(t(−1))P=t((−1)P)=t(−P)`. The steps use `(−1)w=−w`, the law `a(bv)=(ab)v`, the commutative law of real multiplication `(−1)t=t(−1)`, the law `a(bv)=(ab)v` again, and `(−1)P=−P`.

1. Start from `(1−t)P+tQ`. Here `1−t` means `1+(−t)`.
2. `(1+(−t))P=1P+(−t)P`. (Law `(a+b)v=av+bv` with `a=1`, `b=−t`.)
3. `1P=P`. (Law `1v=v`.) And `(−t)P=−(tP)`. (Fact 1.)
4. So the expression is `(P+(−(tP)))+tQ`.
5. Regroup: `(P+(−(tP)))+tQ=P+((−(tP))+tQ)`. (Associative law of vector addition.)
6. Swap the two terms inside the parentheses: `P+(tQ+(−(tP)))`. (Commutative law of vector addition.)
7. Rewrite the inner minus: `−(tP)=t(−P)`. (Fact 2.) The expression is `P+(tQ+t(−P))`.
8. `tQ+t(−P)=t(Q+(−P))`. (Law `a(u+v)=au+av` read from right to left, with `u=Q`, `v=−P`.)
9. `Q+(−P)=Q−P`. (Definition of subtraction.)
10. Result: `P+t(Q−P)`.

Task D: `t=2`, outside the segment.

1. Weight on P: `1−2=−1`. Weight on Q: `2`.
2. Scale P: `(−1)(1,4)=(−1,−4)`.
3. Scale Q: `2(5,2)=(10,4)`.
4. Add: `(−1+10,−4+4)=(9,0)`.
5. Interpretation: one weight is negative. The point `(9,0)` is on the line and past Q. It is not between P and Q.

Task E: what "behaves as a point when the origin is moved" means. Add the same vector `c=(10,10)` to both inputs and take `t=1/4` again. Earlier, moving the origin to the old point c subtracted c from every coordinate. Adding c instead corresponds to moving the origin to the old point `−c=(−10,−10)`: new coordinates are `P−(−c)=P+c`, and likewise for Q. Keep the axes and units fixed.

1. Shifted inputs: `P+c=(11,14)`, `Q+c=(15,12)`.
2. `(3/4)(11,14)=(33/4,42/4)` and `(1/4)(15,12)=(15/4,12/4)`.
3. Add: `(48/4,54/4)=(12,27/2)`.
4. Compare with the old answer shifted: `(2,7/2)+(10,10)=(12,27/2)`. They agree.
5. General reason: `(1−t)(P+c)+t(Q+c)=(1−t)P+tQ+[(1−t)+t]c=R(t)+1c`. The shift comes through exactly once because the weights sum to 1. With weights that sum to another number s, the shift would come through s times, and the result would depend on where the origin is.

**In Python, line by line.** Plain Python with `fractions.Fraction`, which lesson 004 used for exact fractions. A float such as `0.25` would also work for these inputs; fractions keep `7/2` exact and visible.

<!-- run:021-08 -->
```python
from fractions import Fraction

P = (1, 4)
Q = (5, 2)


def segment_point(t, P, Q):
    return tuple((1 - t) * P[k] + t * Q[k] for k in range(len(P)))


def segment_point_2(t, P, Q):
    return tuple(P[k] + t * (Q[k] - P[k]) for k in range(len(P)))


for t in (Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(1), Fraction(2), Fraction(-1)):
    r = segment_point(t, P, Q)
    r2 = segment_point_2(t, P, Q)
    on_segment = 0 <= t <= 1
    print("t =", t, " weights", 1 - t, "and", t, " point (" + ", ".join(str(x) for x in r) + ")",
          " forms agree:", r == r2, " on segment:", on_segment)

c = (10, 10)
t = Fraction(1, 4)
shifted = segment_point(t, (P[0] + c[0], P[1] + c[1]), (Q[0] + c[0], Q[1] + c[1]))
print("shifted inputs give (" + ", ".join(str(x) for x in shifted) + ")")
```

<!-- out:021-08 -->
```text
t = 0  weights 1 and 0  point (1, 4)  forms agree: True  on segment: True
t = 1/4  weights 3/4 and 1/4  point (2, 7/2)  forms agree: True  on segment: True
t = 1/2  weights 1/2 and 1/2  point (3, 3)  forms agree: True  on segment: True
t = 1  weights 0 and 1  point (5, 2)  forms agree: True  on segment: True
t = 2  weights -1 and 2  point (9, 0)  forms agree: True  on segment: False
t = -1  weights 2 and -1  point (-3, 6)  forms agree: True  on segment: False
shifted inputs give (12, 27/2)
```

- Line 1: imports the `Fraction` type. `Fraction(1, 4)` is exactly one quarter.
- Lines 7 and 8: the first form. For each index k the function computes `(1 - t) * P[k] + t * Q[k]`. Say: "one minus t, times P at k, plus t times Q at k."
- Lines 11 and 12: the second form, "P at k plus t times the quantity Q at k minus P at k."
- Line 15: the loop tries six values of t, including two outside the interval from 0 to 1.
- Lines 16 and 17: `r` and `r2` hold the point computed by each form.
- Line 18: `0 <= t <= 1` is a chained comparison; it is `True` when both comparisons hold. `on_segment` holds `True` or `False`. This test describes the segment because these fixed endpoints are distinct; for coincident endpoints every t is on the segment.
- Lines 19 and 20: `", ".join(str(x) for x in r)` turns each coordinate into text and joins the pieces with a comma and a space, so that a Fraction prints as `7/2` and not as `Fraction(7, 2)`.
- Lines 22 to 25: Task E. The inputs are shifted by `c` and the same function is called.

Read the output row by row. For `t = 1/4` the weights are `3/4` and `1/4` and the point is `(2, 7/2)`. For `t = 2` the weights are `-1` and `2`, the point is `(9, 0)`, and `on segment` is `False`. The column `forms agree` is `True` in every row.

**Picture.**

![The line through P = (1, 4) and Q = (5, 2). The part between P and Q is a thick solid segment. Marked points: t = −1 at (−3, 6) and t = 2 at (9, 0) as squares outside the segment, t = 0 at P, t = 1/4 at (2, 7/2) as a diamond, t = 1/2 at (3, 3), and t = 1 at Q.](../../figures/021_segment.png)

Find P and Q first; the thick solid line between them is the segment. The diamond at `(2,7/2)` is the point for `t=1/4`: one quarter of the way from P to Q. The round marker at `(3,3)` is the midpoint. The dotted line continues past both ends, and the two square markers are the points for `t=−1` and `t=2`. Axes: horizontal is the first coordinate, vertical is the second. Conclude: for these distinct endpoints, the formula traces the whole line as t runs over all real numbers, and the segment is the part with t from 0 to 1.

**Common mistake.** Using weights that do not sum to one and calling the result an average. Take weights `1/2` and `1/4` (their sum is `3/4`).

<!-- run:021-09 -->
```python
from fractions import Fraction

P = (1, 4)
Q = (5, 2)
a = Fraction(1, 2)
b = Fraction(1, 4)


def combo(a, b, P, Q):
    return tuple(a * P[k] + b * Q[k] for k in range(len(P)))


plain = combo(a, b, P, Q)
shifted = combo(a, b, (P[0] + 10, P[1] + 10), (Q[0] + 10, Q[1] + 10))
print("weights sum to", a + b)
print("result           :", [str(x) for x in plain])
print("after shifting inputs by (10, 10):", [str(x) for x in shifted])
print("the result moved by:", [str(shifted[k] - plain[k]) for k in range(2)])
```

<!-- out:021-09 -->
```text
weights sum to 3/4
result           : ['7/4', '5/2']
after shifting inputs by (10, 10): ['37/4', '10']
the result moved by: ['15/2', '15/2']
```

The inputs moved by `(10, 10)` and the result moved by only `(15/2, 15/2)`, which is `3/4` of the shift. So the "average" lands at a different place relative to P and Q when the origin changes: it is not a point defined by P and Q alone. How to notice: add the weights; an average needs the sum 1. The repair: divide each weight by the sum of the weights (here `(1/2)/(3/4)=2/3` and `(1/4)/(3/4)=1/3`).

**Why a researcher cares.** Inside an attention layer, one step is a weighted average of vectors (the "value" vectors), with weights that are nonnegative and sum to one. [Chapter 6, section 6.3, Step 5](../../../tutorial/06_attention_intuition.md) computes one by hand: `0.045·[1,0]+0.768·[0,2]+0.187·[1,1]=[0.232,1.723]`, and `code/transformer.py` line 69 (`attn @ v`) is the same operation for all tokens at once. The weights come from a softmax (Chapter 2, section 2.9). For a nonempty row of finite scores, softmax gives nonnegative weights whose sum is one, up to floating-point rounding. This implementation replaces blocked scores with the smallest finite number (lines 58 to 63). That does not guarantee zero weight at every blocked position: if every key in a row is blocked, all scores become equal and the weights are uniform. With two blocked keys, each weight is `1/2`; value components 2 and 6 then give `(1/2)·2+(1/2)·6=4`. This is still an average, but it includes blocked values. An unblocked weight can also round to zero if it is very small. With dropout off, the exact weighted-average rule puts each output of `attn @ v` "between" the value vectors in the sense of this section: it cannot have a coordinate larger than the largest, or smaller than the smallest, of the corresponding coordinates of its value vectors (Problem 8 at the end of this lesson proves the two-vector case). This bound uses real arithmetic; computed weights and sums can round. If you forget this, you may expect that step to amplify a vector. Two conditions limit the claim. First, during training, line 68 applies dropout to the weights: PyTorch's `Dropout` sets some of them to zero and multiplies the rest by `1/(1−p)`, so in training they need not sum to one. Second, the whole attention layer does more than this step: `MultiHeadAttention` ends with the learned map `self.w_o` (line 107), which can move coordinates outside that range. The same formula with two inputs is linear interpolation between two embeddings or two sets of model weights, a standard tool for probing models.

## Shape makes operations checkable

We will usually treat mathematical vectors as **columns**: d entries stacked vertically, a d-by-one shape. Writing `(v₁,...,v_d)` inline is compact notation for the same components when orientation is clear. A **row vector** has one row and d columns. These shapes will matter when matrix multiplication is introduced in lesson 023.

One three-component vector differs from three one-component examples. A table of four examples with three features each has four rows and three columns. Its **shape** is `(4,3)` under the stated examples-by-features convention. Exchanging the axes gives a `(3,4)` table with different indexing. A shape is structural information; feature names and units supply additional meaning.

In mathematics we commonly label the components from one through d. Python tuples and lists use indices from zero through d−1. Thus mathematical v₁ corresponds to Python `v[0]`. Never silently shift between these conventions inside one equation or loop.

### Step by step: shape makes operations checkable

This part slows down four ideas: column and row, the shape of a table, the two index conventions, and the first use of NumPy arrays, where a shape is a value that the program can print and check.

**Say it aloud.**

- Read the shape `(4,3)` as "four by three": four rows and three columns. The row count comes first. Say "shape four three" when reading code.
- Read "a d-by-one shape" as "d rows and one column": a column vector.
- For a table X, read `X_{ij}` as "X sub i j" and, by meaning, "the entry in row i and column j". With rows as examples and columns as features: "feature j of example i".
- Read Python `X[1][2]` as "X at one, at two": first take row index 1, then take index 2 inside that row. In mathematical counting that is row 2, column 3.
- Read the shape `(3,)` as "shape three" or "one axis of length three". The comma shows that it is a tuple with one entry. Do not read it as "three by one" or "one by three": it has no second axis.

**How to think about it.**

1. What kind of object is a shape? A tuple of nonnegative whole numbers, one per axis. It is information about the container, not about the values. An axis may have length 0 (a table with zero rows and three columns has shape `(0,3)` and holds `0·3=0` numbers), and a single number stored as a NumPy array (introduced below) has no axes and the empty shape `()`. Every array worked in this lesson has at least one axis and positive axis lengths.
2. What does each axis mean? The shape does not say. "Axis 0 is examples, axis 1 is features" is a convention you must state, as with feature order.
3. How many numbers does the object hold? The product of the entries of the shape. A `(4,3)` table holds `4·3=12` numbers.
4. What must match for an operation? For addition as defined in this lesson: the shapes must be equal. Later operations have their own rules (lesson 023 gives the rule for matrix multiplication).
5. What is the smallest example that shows the difference between "one example with three features" and "three examples with one feature each"? Under the examples-by-features convention of a table (one row per example), the shapes are `(1,3)` and `(3,1)`: the same three numbers, laid out as one row or as one column. Note the clash with the first paragraph of this section: there a single mathematical vector with three components is a column, shape `(3,1)`. The shape `(3,1)` therefore means "one column vector" under one convention and "three examples with one feature each" under the other. The shape cannot tell you which; the convention must be stated.
6. What is it not saying? Equal shapes do not make an operation meaningful. A `(4,3)` table of examples-by-features and a `(4,3)` table whose columns are in another order can be added without error.

**By hand, every step.** A table of four examples with three features each, in examples-by-features order:

```text
           feature 1  feature 2  feature 3
example 1     1.8        12          0
example 2     1.6         9          1
example 3     1.7        15          0
example 4     1.9        11          1
```

1. Count the rows: 4.
2. Count the columns: 3.
3. Shape: `(4,3)`. (Rule: rows first, then columns.)
4. Count the entries: `4·3=12`.
5. Find "feature 2 of example 3" in mathematical counting: row 3, column 2. The entry is 15.
6. Translate to Python indices: subtract one from each. Row index `3−1=2`, column index `2−1=1`. So it is `X[2][1]`.
7. Check by a different route: Python row index 2 is the third row, `(1.7, 15, 0)`; its index 1 is the second entry, 15. The same entry.
8. Exchange the axes (features-by-examples): the new table has 3 rows and 4 columns, shape `(3,4)`, and the same entry is now in row 2, column 3.

**In Python, line by line.** First plain Python: a table as a list of rows. Then the same table as a NumPy array.

<!-- run:021-10 -->
```python
X = [
    [1.8, 12, 0],
    [1.6, 9, 1],
    [1.7, 15, 0],
    [1.9, 11, 1],
]
n_rows = len(X)
n_cols = len(X[0])
print("rows:", n_rows, " columns:", n_cols, " shape:", (n_rows, n_cols))
print("entries:", n_rows * n_cols)
print("example 3 (math) is X[2]:", X[2])
print("feature 2 of example 3 (math) is X[2][1]:", X[2][1])

swapped = [[X[i][j] for i in range(n_rows)] for j in range(n_cols)]
print("axes exchanged, shape:", (len(swapped), len(swapped[0])))
print("first row of the exchanged table:", swapped[0])
print("the same entry is now swapped[1][2]:", swapped[1][2])
```

<!-- out:021-10 -->
```text
rows: 4  columns: 3  shape: (4, 3)
entries: 12
example 3 (math) is X[2]: [1.7, 15, 0]
feature 2 of example 3 (math) is X[2][1]: 15
axes exchanged, shape: (3, 4)
first row of the exchanged table: [1.8, 1.6, 1.7, 1.9]
the same entry is now swapped[1][2]: 15
```

- Lines 1 to 6: a list that contains four lists. Each inner list is one example (one row).
- Line 7: `len(X)` counts the inner lists: 4 rows.
- Line 8: `X[0]` is the first row; its length is the number of columns, 3. This assumes every row has the same length. Plain lists do not enforce that.
- Line 11: `X[2]` is the whole third row.
- Line 12: `X[2][1]` reads index 1 of that row. Say: "X at two, at one."
- Line 14: builds the table with axes exchanged. It uses a **list comprehension**: an expression of the form `[expression for name in sequence]` in square brackets, which runs the loop and collects each value of the expression into a new list. It is the generator expression of the section on addition, collected into a list where `tuple(...)` collected into a tuple. (Snippet 021-09 used single ones, such as `[str(x) for x in plain]`: "the list of str of x, for x in plain".) Line 14 has one comprehension inside another. Read it from the outside in: the outer loop runs over the column index j; for each j, the inner comprehension `[X[i][j] for i in range(n_rows)]` runs over every row index i and builds one list. Trace the first pass: j is 0, the inner loop reads `X[0][0]`, `X[1][0]`, `X[2][0]`, `X[3][0]`, which are 1.8, 1.6, 1.7, 1.9, and that list becomes the first new row. So the first new row is the old first column. Say: "swapped is the list, for j in range n cols, of the list of X at i at j, for i in range n rows."
- Lines 15 to 17: the new shape is `(3, 4)`, and the entry 15 moved from index `[2][1]` to index `[1][2]`.

Now NumPy. **NumPy** is a Python library for arrays of numbers. An **array** (type `numpy.ndarray`) stores numbers in a grid with a fixed shape, and arithmetic between arrays is done entry by entry. The course has not used NumPy before this point, so each call is explained. By convention the library is imported under the short name `np`.

<!-- run:021-11 -->
```python
import numpy as np

v = np.array([2, -1, 3])
w = np.array([-4, 2, 1])
print("v =", v, " shape", v.shape, " ndim", v.ndim, " size", v.size)

print("v + w =", v + w)
print("3 * v =", 3 * v)
print("2*v - 3*w =", 2 * v - 3 * w)

column = v.reshape(3, 1)
row = v.reshape(1, 3)
print("column shape", column.shape)
print(column)
print("row shape", row.shape)
print(row)

X = np.array([[1.8, 12, 0], [1.6, 9, 1], [1.7, 15, 0], [1.9, 11, 1]])
print("X shape", X.shape, " entries", X.size)
print("X[2, 1] =", X[2, 1])
print("X.T shape", X.T.shape, " X.T[1, 2] =", X.T[1, 2])
```

<!-- out:021-11 -->
```text
v = [ 2 -1  3]  shape (3,)  ndim 1  size 3
v + w = [-2  1  4]
3 * v = [ 6 -3  9]
2*v - 3*w = [16 -8  3]
column shape (3, 1)
[[ 2]
 [-1]
 [ 3]]
row shape (1, 3)
[[ 2 -1  3]]
X shape (4, 3)  entries 12
X[2, 1] = 15.0
X.T shape (3, 4)  X.T[1, 2] = 15.0
```

- Line 1: `import numpy as np` loads the library and gives it the name `np`. Say: "import numpy as n p."
- Line 3: `np.array([2, -1, 3])` builds an array from a list. `v` holds a one-axis array with three entries.
- Line 5: three attributes. `v.shape` is the tuple of axis lengths, `(3,)`. `v.ndim` is the number of axes, 1. `v.size` is the total number of entries, 3. NumPy prints an array with spaces and no commas: `[ 2 -1  3]`.
- Line 7: `v + w` is componentwise addition, the operation this lesson defines. Compare with tuples, where `+` joins.
- Line 8: `3 * v` is componentwise scaling. Compare with tuples, where `*` repeats.
- Line 9: a linear combination in one expression.
- Lines 11 and 12: `reshape` returns the same three numbers arranged with a new shape. `(3, 1)` is a column: three rows, one column. `(1, 3)` is a row.
- Lines 13 to 16: the column prints as three short rows in double brackets; the row prints as one row in double brackets. The double brackets tell you there are two axes.
- Line 18: a nested list gives a two-axis array.
- Line 19: `X.shape` is `(4, 3)` and `X.size` is 12.
- Line 20: NumPy accepts both indices in one pair of brackets: `X[2, 1]` is row index 2, column index 1. Say: "X at two comma one." It prints `15.0`, not `15`: one array stores all its entries in one number type, and the decimals in the first column made every entry a float.
- Line 21: `X.T` is the **transpose**: the same table with its two axes exchanged. Its shape is `(3, 4)`, and the entry 15 is at `[1, 2]`.

**Picture.**

![Four grids. A horizontal strip of three boxes labelled shape (3,). A vertical stack of three boxes labelled shape (3, 1), column. A horizontal strip labelled shape (1, 3), row. A grid of four rows and three columns labelled shape (4, 3), with rows named example 0 to example 3 and columns named f0 to f2.](../../figures/021_shapes.png)

Look at the three small grids on the left first. They hold the same numbers 2, −1, 3. The first has one axis: shape `(3,)`. The second is a column with shape `(3,1)`. The third is a row with shape `(1,3)`. NumPy treats these as three different shapes. Then look at the large grid: 4 rows by 3 columns, shape `(4,3)`, with rows labelled as examples and columns as features, using Python's counting from 0. Conclude: the shape tells you how many axes there are and how long each is; the labels on the axes come from the convention, not from the array.

**Common mistake.** Adding a one-axis array to a column and expecting three numbers. NumPy has a rule called **broadcasting** for arrays whose shapes differ. Step 1: if one array has fewer axes, NumPy treats the missing axes as axes of length 1 added on the left, so that both shapes have the same number of entries (the NumPy manual: "missing dimensions are assumed to have size one"). Step 2: it compares the shapes from the last axis backwards; two axis lengths are compatible when they are equal or when one of them is 1. Step 3: an axis of length 1 is stretched (its values are repeated) to match the other. Worked for the snippet below, `(3,)` and `(3,1)`: step 1 turns `(3,)` into `(1,3)`; step 2 compares the last axes, 3 and 1 (compatible), then the first axes, 1 and 3 (compatible); step 3 stretches each length-1 axis to 3, so the result has shape `(3,3)`. The rule is useful, and it also turns some shape errors into silent wrong answers.

<!-- run:021-12 -->
```python
import numpy as np

v = np.array([2, -1, 3])
column = np.array([[10], [20], [30]])
print("shapes:", v.shape, "and", column.shape)
result = v + column
print("result shape:", result.shape)
print(result)

X = np.zeros((4, 3))
b = np.array([1.0, 2.0, 3.0, 4.0])
try:
    X + b
except ValueError as e:
    print(type(e).__name__ + ":", e)

print("intended sum:", v + column.reshape(3))
```

<!-- out:021-12 -->
```text
shapes: (3,) and (3, 1)
result shape: (3, 3)
[[12  9 13]
 [22 19 23]
 [32 29 33]]
ValueError: operands could not be broadcast together with shapes (4,3) (4,) 
intended sum: [12 19 33]
```

The first addition has shapes `(3,)` and `(3, 1)`. They are not equal, so in this lesson's mathematics the sum is not defined. NumPy first treats `(3,)` as `(1, 3)`, then stretches both arrays and returns a `(3, 3)` table: nine numbers in place of three, and no error. Line 9 of the snippet, `X = np.zeros((4, 3))`, builds an array of shape `(4, 3)` filled with zeros. Its one input is the shape as a tuple, which is why there are two pairs of parentheses: the outer pair belongs to the call, the inner pair builds the tuple `(4, 3)`. (`reshape` in snippet 021-11 accepted the axis lengths as separate inputs, `v.reshape(3, 1)`; `np.zeros(4, 3)` would not mean the same thing, because `np.zeros` reads its second input as the data type, the kind of number to store, not as an axis length; it raises `TypeError: Cannot interpret '3' as a data type`.) The second addition, `(4, 3)` plus `(4,)`, fails the rule (the last axes are 3 and 4, and neither is 1), so NumPy raises `ValueError` and names both shapes. How to notice the silent case: print `result.shape` after every operation while you are learning, and compare it with the shape you predicted. The repair is to make the shapes equal on purpose before adding, as in the last line, where `column.reshape(3)` turns the column into a one-axis array and the sum is `[12 19 33]`.

**Why a researcher cares.** Transformer code is written as a sequence of shape statements. In `code/transformer.py` the docstring of the attention function gives, at lines 52 and 53, the shape of each input (`q: (B, H, Tq, Dk)` and so on) and, at line 54, the shapes of the two results: the output `(B, H, Tq, Dk)` and the attention weights `(B, H, Tq, Tk)`. The comment on line 57 gives the shape of an intermediate array, the scores `scores`, `(B, H, Tq, Tk)`. Line 98 splits a vector of `d_model` numbers into `h` shorter vectors with `view` and then exchanges two axes with `transpose`; [Chapter 6, section 6.6](../../../tutorial/06_attention_intuition.md) shows with a 12-number example that a direct reshape to the final shape gives the right shape and the wrong contents. That is this section's last sentence in practice: shape is structural information, and a correct shape does not prove that each number is in the slot whose meaning you intend. Researchers who cannot say what each axis means cannot find such an error, because nothing fails.

## Python calculator experiment

Predict each output before running. Python `+` on tuples concatenates them, while `3 * v` repeats a tuple three times. Neither performs our vector arithmetic. The code below explicitly computes each component. `range(len(v))` supplies the valid indices; the expression inside `tuple(...)` generates one result per index. `len` counts components.

```python
v = (2, -1, 3)
w = (-4, 2, 1)
assert len(v) == len(w)
added = tuple(v[k] + w[k] for k in range(len(v)))
scaled = tuple(3 * value for value in v)
print(added)
print(scaled)
print(len(added))
print(v + w)
```

Expect `(-2, 1, 4)`, `(6, -3, 9)`, `3`, and `(2, -1, 3, -4, 2, 1)`, each on its own line. The assertion checks the shapes in this calculator example; assertions are not a substitute for a production program's input validation. Explain aloud why the final output has six components. Then replace w with `(0,0,0)` and predict the additive-identity result before executing.

### Step by step: the Python calculator experiment

The program above is nine lines. This part reads each line aloud, traces the names by hand before running anything, and then runs a version that prints every intermediate value.

**Say it aloud.** One line at a time.

- `v = (2, -1, 3)`: "v is assigned the tuple two, negative one, three."
- `assert len(v) == len(w)`: "assert that the length of v equals the length of w." In normal execution an `assert` statement checks a condition. If the condition is `True`, nothing happens. If it is `False`, the program raises `AssertionError`. Running Python with `-O` removes assertions, so their conditions are not checked (primary source 3). An explicit `if` followed by `raise ValueError`, as in `add`, still runs with `-O`; use that form to reject invalid outside input.
- `added = tuple(v[k] + w[k] for k in range(len(v)))`: "added is assigned the tuple of v at k plus w at k, for k in range of the length of v."
- `scaled = tuple(3 * value for value in v)`: "scaled is assigned the tuple of three times value, for each value in v."
- `print(v + w)`: "print v plus w." Here "plus" is Python's tuple operation, which joins. It is not the vector addition of this lesson. Say "v joined with w" to keep the two apart.

**How to think about it.** Before you run a program, ask of every name: what type is it (tuple, integer, list), and what value does it hold after this line? Ask of every operator: which operation does this symbol mean for these types? The symbol `+` means addition for two integers and joining for two tuples. Python chooses by the types of the two operands, not by what you intended.

**By hand, every step.** Trace the program on paper.

1. After line 1: `v` is `(2, -1, 3)`, a tuple with 3 entries.
2. After line 2: `w` is `(-4, 2, 1)`, a tuple with 3 entries.
3. Line 3: `len(v)` is 3 and `len(w)` is 3. `3 == 3` is `True`, so the assertion passes silently.
4. Line 4: `range(len(v))` is `range(3)`, which gives k = 0, 1, 2.
   - k = 0: `v[0] + w[0]` is `2 + (-4)`, which is −2.
   - k = 1: `v[1] + w[1]` is `-1 + 2`, which is 1.
   - k = 2: `v[2] + w[2]` is `3 + 1`, which is 4.
   - `added` is `(-2, 1, 4)`.
5. Line 5: `value` takes the entries 2, −1, 3 in turn. The products are 6, −3, 9. `scaled` is `(6, -3, 9)`.
6. Line 6 prints `(-2, 1, 4)`.
7. Line 7 prints `(6, -3, 9)`.
8. Line 8: `len(added)` is 3. It prints `3`.
9. Line 9: `v + w` joins the tuples: the three entries of `v` followed by the three entries of `w`. It prints `(2, -1, 3, -4, 2, 1)`, which has `3+3=6` entries.
10. Check by a different route: the hand results of the earlier parts were `u+v=(−2,1,4)` and `3v=(6,−3,9)` for the same numbers. Lines 6 and 7 agree with them.

**In Python, line by line.** The original program, unchanged, followed by the same two calculations written as loops that print each pass, and by the experiment the text asks for (replace w with the zero vector).

<!-- run:021-13 -->
```python
v = (2, -1, 3)
w = (-4, 2, 1)
assert len(v) == len(w)
added = tuple(v[k] + w[k] for k in range(len(v)))
scaled = tuple(3 * value for value in v)
print(added)
print(scaled)
print(len(added))
print(v + w)

print("--- the same work, one pass at a time ---")
for k in range(len(v)):
    print("k =", k, " v[k] =", v[k], " w[k] =", w[k], " v[k] + w[k] =", v[k] + w[k])
for value in v:
    print("value =", value, " 3 * value =", 3 * value)

print("--- w replaced by the zero vector ---")
w = (0, 0, 0)
added = tuple(v[k] + w[k] for k in range(len(v)))
print(added, added == v)
```

<!-- out:021-13 -->
```text
(-2, 1, 4)
(6, -3, 9)
3
(2, -1, 3, -4, 2, 1)
--- the same work, one pass at a time ---
k = 0  v[k] = 2  w[k] = -4  v[k] + w[k] = -2
k = 1  v[k] = -1  w[k] = 2  v[k] + w[k] = 1
k = 2  v[k] = 3  w[k] = 1  v[k] + w[k] = 4
value = 2  3 * value = 6
value = -1  3 * value = -3
value = 3  3 * value = 9
--- w replaced by the zero vector ---
(2, -1, 3) True
```

- Lines 1 to 9 are the original program. Its four printed lines match the trace above.
- Line 12: the generator expression of line 4, opened up as an ordinary `for` loop. Each pass prints the index and the three numbers involved.
- Line 14: the generator expression of line 5 as a loop. No index is needed, because scaling uses one vector only.
- Line 18: the name `w` is bound to a new tuple, the zero vector of `ℝ³`. The old tuple is not changed; the name now refers to a different object.
- Line 19: `added` is recomputed. A name holds the value computed when its assignment ran; changing `w` did not update `added` until this line.
- Line 20: prints `(2, -1, 3) True`: adding the zero vector returned v, as `v+0=v` requires.

**Common mistake.** Trusting the assertion to protect a calculation, then changing the code so that the assertion is gone or the inputs differ. Here is the program's check doing its job, and the same inputs without it.

<!-- run:021-14 -->
```python
v = (2, -1, 3)
w = (-4, 2)
try:
    assert len(v) == len(w)
except AssertionError as e:
    print("AssertionError raised; message:", repr(str(e)))

try:
    added = tuple(v[k] + w[k] for k in range(len(v)))
except IndexError as e:
    print(type(e).__name__ + ":", e)

added_short = tuple(v[k] + w[k] for k in range(len(w)))
print("looping over the shorter length:", added_short)
```

<!-- out:021-14 -->
```text
AssertionError raised; message: ''
IndexError: tuple index out of range
looping over the shorter length: (-2, 1)
```

With a 2-component `w` the assertion fails. Its message is empty because the statement gave none; write `assert len(v) == len(w), "lengths differ"` to supply one. Without the assertion, the loop over `range(len(v))` reaches `w[2]` and raises `IndexError`: an error, but one that names an index, not the real cause. Looping over `len(w)` runs and returns `(-2, 1)`, silently dropping the third component of v. How to notice: decide which of the three behaviours you want before you write the loop. The repair for a calculator is the assertion with a message. A program that receives outside data needs an explicit check that raises a clear error even with `-O`, as the `add` function did earlier; the original text makes the same point when it says assertions are not input validation.

**Why a researcher cares.** Reading code aloud with the correct operation names is how shape and type errors are found in review. In `code/transformer.py` line 57 the symbol `@` means matrix multiplication and `/` divides every entry by one number; on line 143 the symbol `+` adds tensors entry by entry. The same `+` between two Python lists of layer outputs would join the lists. [Chapter 4](../../../tutorial/04_coding_from_zero.md) of the main tutorial introduces arrays and their `shape` attribute for this reason. When a result looks wrong, the first two questions are the ones practised here: what type and shape does each name hold at this line, and which operation does this symbol mean for those types?

## Mental model

Think of a vector as a labeled row of numerical slots with an agreed meaning and order. Addition combines matching slots, while scalar multiplication scales every slot. A displacement picture explains the arithmetic, but it does not turn arbitrary features with unrelated units into physical directions. Shapes make an operation possible; interpretation determines whether it is useful.

## Speaking the language

Read `v∈ℝ³` as “v belongs to real three-dimensional coordinate space: it has three real components.” Read `2u−3v` as “two times vector u minus three times vector v.” Read `v_k` as “component k of v,” identifying whether indexing starts at one or zero. Distinguish scalar, component, vector, point, displacement, feature order, and shape.

## Translation practice

“Add corresponding components of equally long vectors” becomes `(u+v)_k=u_k+v_k`, and Python `tuple(u[k] + v[k] for k in range(len(u)))` after checking lengths. Repair “the tuples have equal sums, so they are equal”: equality requires every corresponding component to agree. Repair “multiplying a Python tuple scales a vector”: built-in tuple repetition has a different operation meaning.

## Exercises

1. For u=(1,−3,2) and v=(4,1,−2), calculate u+v, u−v, and 2u.
2. Solve `(a−1,2b)=(3,−6)`. Explain which definition justifies the two equations.
3. Find the displacement from P=(−2,5) to Q=(4,1), then apply it starting at R=(3,−1).
4. For u=(1,2), v=(3,−1), calculate `−u+2v`. Verify one component by scalar arithmetic.
5. Find the point one quarter of the way from (0,2) to (8,6). Does t=3/2 in the same formula remain on the segment?
6. A table has six examples and four features per example. State its shape and the Python index for the fourth feature of a supplied row.
7. Give two different vectors with the same component sum. Explain why this is a counterexample to an equality test based only on sums.
8. Predict `(1,2)+(3,4)` and `2*(1,2)` in Python. Write the intended componentwise addition and scaling results separately.

## Worked solutions

1. Sum `(5,−2,0)`; difference `(−3,−4,4)`; twice u `(2,−6,4)`. All outputs have three components.
2. Component equality gives a−1=3 and 2b=−6, hence a=4 and b=−3. Equality of a single aggregate would not be sufficient.
3. Displacement `(6,−4)`. Starting at R gives `(9,−5)`. Its components describe the move, independently of that starting location.
4. `−u+2v=(−1,−2)+(6,−2)=(5,−4)`. The second component is `−2+2(−1)=−4`.
5. `(1/4)(8,6)+(3/4)(0,2)=(2,3)`. At t=3/2 the result is `(12,8)`, beyond the second endpoint, so it lies outside the segment.
6. Shape `(6,4)` in examples-by-features order. The fourth feature of row `x` is `x[3]`; this does not mean mathematical component number three.
7. `(1,3)` and `(2,2)` both sum to four, but their first components differ. A necessary consequence of equality is not sufficient to establish equality.
8. Python produces `(1,2,3,4)` and `(1,2,1,2)`. Vector addition would give `(4,6)`; scaling would give `(2,4)`. Naming the language operation prevents the mismatch.

## Checkpoint

Describe a three-component vector with named features and units. Explain which of its arithmetic operations have useful application meanings. Then calculate `2(1,−2,0)−(3,1,−4)=(−1,−5,4)`, identify its shape, and translate the calculation into Python without using tuple repetition as scaling. Finally explain why a matching shape cannot detect a swapped feature order.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a vector, an array or a tensor appears in a paper or in code.

1. **Object.** Is this a scalar, a vector, or a table of vectors? How many axes does it have?
2. **Shape.** How long is each axis? Write the shape as a tuple and say it aloud.
3. **Convention.** What does each axis mean (examples, tokens, features)? What does each position along the feature axis mean? What are the units? Which index convention is in use: positions from 1 (mathematics) or from 0 (Python)?
4. **Role.** Is it a point (a location that depends on an origin), a displacement (a change), a feature record, or a list of coefficients?
5. **Operation.** Which operation is being applied: componentwise addition, scaling by one number, a weighted average, or something not yet defined in this course? For code: which operation does this symbol mean for these types?
6. **Definedness.** Do the shapes satisfy the operation's rule? For addition in this lesson: equal shapes. If a library accepted unequal shapes, which stretching rule did it apply, and is the result's shape the one you predicted?
7. **Meaning.** The operation is defined; is the result meaningful? Do the units and conventions of the two inputs agree?
8. **Check.** Which small case can you compute by hand to test the code? Which different route gives the same answer?

### Where this lives in real systems

Every pointer below was opened and checked on 2026-12-08.

- A token becomes a vector: `code/transformer.py` line 217 creates the embedding table with `d_model` columns; line 222 looks up one row per token id and scales it by `math.sqrt(self.d_model)`. Explained in [Chapter 2, section 2.2](../../../tutorial/02_math_from_zero.md) and [Chapter 7, section 7.3](../../../tutorial/07_transformer_architecture.md).
- Vector addition: line 243 adds a position vector to each embedding ([Chapter 7, section 7.4](../../../tutorial/07_transformer_architecture.md)); lines 142 and 143 add a sublayer's output to its input ([Chapter 7, section 7.5](../../../tutorial/07_transformer_architecture.md)).
- A weighted average with weights that sum to one (when the model is evaluated, with dropout off): line 69, `attn @ v`, computed by hand in [Chapter 6, section 6.3, Step 5](../../../tutorial/06_attention_intuition.md).
- Shapes written beside the code: the docstring at lines 52 to 54 (input shapes on lines 52 and 53, result shapes on line 54) and the comment on line 57, which gives the shape of the intermediate scores, `(B, H, Tq, Tk)`. Line 98 reshapes and then exchanges two axes; [Chapter 6, section 6.6](../../../tutorial/06_attention_intuition.md) explains why the order of those two steps matters.
- A linear combination as a learning step: `w_new = w_old − η·(slope)` in [Chapter 2, section 2.11](../../../tutorial/02_math_from_zero.md).

### A small investigation

The section on addition proved `(u+v)+w=u+(v+w)` from the associative law of real numbers. A computer does not store real numbers. Python's `float` type stores a number as a binary fraction with 53 binary digits of precision, so most decimal fractions are stored slightly rounded (the Python tutorial's chapter on floating-point arithmetic states this). The proof's step 6 used a law of real numbers. Question: does the vector law survive in floats?

- **Prediction, written before running.** With whole-number components, both groupings agree for every triple, because Python integers are exact. With float components, some triples will disagree, by a very small amount. I expected this for any way of producing floats.
- **Method.** Draw 10,000 random triples of 3-component vectors with a fixed seed, in three arms: whole numbers from −1000 to 1000; floats from `rng.uniform(-1, 1)`; tenths, built as a random whole number from −10 to 10 divided by 10. For each triple compute both groupings with the lesson's `add` and compare them with `==`. Record the count of disagreeing triples and the largest gap in any component.
- **Criterion, decided before running.** If a float arm shows zero disagreements in 10,000 triples, then on that sample the law held exactly, and my prediction for that arm is wrong. If an arm shows at least one disagreement, the law does not hold for floats in general, because one counterexample is enough to refute a law.

<!-- run:021-15 -->
```python
import random
from fractions import Fraction


def add(a, b):
    return tuple(a[k] + b[k] for k in range(len(a)))


def count_failures(make_number, trials):
    failures = 0
    largest = 0.0
    for _ in range(trials):
        u = tuple(make_number() for _ in range(3))
        v = tuple(make_number() for _ in range(3))
        w = tuple(make_number() for _ in range(3))
        left = add(add(u, v), w)
        right = add(u, add(v, w))
        if left != right:
            failures += 1
            gap = max(abs(left[k] - right[k]) for k in range(3))
            largest = max(largest, gap)
    return failures, largest


trials = 10000
rng = random.Random(0)
arms = [
    ("whole numbers from -1000 to 1000", lambda: rng.randint(-1000, 1000)),
    ("floats from rng.uniform(-1, 1)  ", lambda: rng.uniform(-1.0, 1.0)),
    ("tenths: randint(-10, 10) / 10   ", lambda: rng.randint(-10, 10) / 10),
]
for name, make_number in arms:
    failures, largest = count_failures(make_number, trials)
    print(name, ":", failures, "of", trials, "triples differ; largest gap", largest)

print("one triple of numbers: (0.1 + 0.2) + 0.3 =", (0.1 + 0.2) + 0.3, "and 0.1 + (0.2 + 0.3) =", 0.1 + (0.2 + 0.3))

rng = random.Random(0)
sample = [rng.uniform(-1.0, 1.0) for _ in range(10000)]
on_grid = sum((x * 2**52).is_integer() for x in sample)
print("uniform samples that are whole multiples of 2**-52:", on_grid, "of", len(sample))
print("is 0.1 a whole multiple of 2**-52?", (0.1 * 2**52).is_integer())

rng = random.Random(0)
inner_rounded = 0
final_rounded = 0
for _ in range(30000):
    a, b, c = rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)
    if Fraction(a + b) != Fraction(a) + Fraction(b) or Fraction(b + c) != Fraction(b) + Fraction(c):
        inner_rounded += 1
    if Fraction((a + b) + c) != Fraction(a) + Fraction(b) + Fraction(c):
        final_rounded += 1
print("30000 triples a, b, c of uniform samples:")
print("  a + b or b + c had to be rounded in", inner_rounded, "triples")
print("  the final sum (a + b) + c had to be rounded in", final_rounded, "triples")
```

<!-- out:021-15 -->
```text
whole numbers from -1000 to 1000 : 0 of 10000 triples differ; largest gap 0.0
floats from rng.uniform(-1, 1)   : 0 of 10000 triples differ; largest gap 0.0
tenths: randint(-10, 10) / 10    : 6934 of 10000 triples differ; largest gap 4.440892098500626e-16
one triple of numbers: (0.1 + 0.2) + 0.3 = 0.6000000000000001 and 0.1 + (0.2 + 0.3) = 0.6
uniform samples that are whole multiples of 2**-52: 10000 of 10000
is 0.1 a whole multiple of 2**-52? False
30000 triples a, b, c of uniform samples:
  a + b or b + c had to be rounded in 0 triples
  the final sum (a + b) + c had to be rounded in 609 triples
```

New pieces of Python in this snippet: `random.Random(0)` creates a random-number generator with the fixed seed 0, so every run draws the same numbers. `lambda: ...` builds a small unnamed function with no inputs; calling `make_number()` runs the expression after the colon. `x.is_integer()` is `True` when a float has no fractional part. `for _ in range(trials):` repeats the body `trials` times; the name `_` (an underscore) is an ordinary name that, by custom, says "the loop counter is not used". `failures += 1` is short for `failures = failures + 1`: add one to the count. `abs(x)` is the absolute value of x, and `max(...)` returns the largest of the values it is given, so `max(abs(left[k] - right[k]) for k in range(3))` is the largest gap over the three components. `a, b, c = x, y, z` assigns three names at once, in order. `Fraction(x)` for a float x gives the exact value that the float stores, as a fraction, with no rounding; so `Fraction(a + b) != Fraction(a) + Fraction(b)` is `True` exactly when the float sum `a + b` had to be rounded.

- **Result.** The whole-number arm: 0 of 10,000 triples differ, as predicted. The tenths arm: 6,934 of 10,000 triples differ, and the largest gap is about `4.4e-16` (that is, 4.4 divided by 10 sixteen times). So the law does not hold for floats in general, and the failures are tiny. The `uniform` arm: 0 of 10,000 differ. My prediction for that arm was wrong.
- **Why the `uniform` arm did not fail.** The last five printed lines test an explanation. Every one of the 10,000 numbers from `rng.uniform(-1, 1)` is a whole multiple of `2**-52`: the generator produces floats on one common fine grid, `m·2**-52` for a whole number m between `−2**52` and `2**52`. Here is why 53 binary digits give the boundary 2. For `|m|<2**53`, the whole number m needs at most 53 binary digits; multiplying by `2**-52` changes the scale without adding significant digits. At the boundary, `2**53 · 2**-52 = 2`, which is also exact because a power of two needs only one significant binary digit. Thus every grid point between −2 and 2 is exactly representable. Just above 2, an odd m needs 54 significant binary digits, so its grid point cannot be stored exactly. Between 2 and 4, adjacent floats are therefore two grid steps apart: `2 · 2**-52 = 2**-51`. Negative values have the same spacing at the same magnitude. The sum of two samples lies between −2 and 2, so `a + b` and `b + c` are always exact: the snippet measured 0 rounded two-number sums in 30,000 triples. The sum of three samples can have magnitude greater than 2 (and at most 3), where the floats are spaced `2**-51` apart, so the final addition sometimes has to round: it did in 609 of the 30,000 triples, about 2%. Rounding did happen, then, and the two groupings still agree. The reason: `(a + b) + c` adds c to the exact value of `a + b`, and `a + (b + c)` adds a to the exact value of `b + c`, so both final additions round the same real number `a+b+c` by the same rule and give the same float. The tenths arm is different. The number `0.1` is not on the `2**-52` grid: its stored value has binary digits below `2**-52`, so already a two-number sum such as `0.1 + 0.2` needs more than 53 binary digits and is rounded. Then the two groupings round different intermediate numbers, and the final results can differ. What decides the matter is whether an intermediate sum needs more binary digits than a float holds, not whether the inputs were rounded when they were stored: the exactly stored numbers `1.0` and `2**-53` also break the law, because `(1.0 + 2**-53) + 2**-53` gives `1.0` while `1.0 + (2**-53 + 2**-53)` gives `1.0000000000000002`.
- **What would have changed my mind.** A single differing triple in the whole-number arm would have meant a bug in `add` or in the comparison, since integer arithmetic is exact. Zero failures in the tenths arm would have contradicted my prediction for that sample. They would not have refuted the claim that float addition can fail associativity: the printed `0.1`, `0.2`, `0.3` counterexample would still disprove the general law.
- **What this shows and does not show.** It shows that a test on random inputs can pass 10,000 times because of how the inputs were generated, not because the property holds. It does not show how large the gaps become in long sums; these vectors had three components and each sum had three terms. In research code this is why two runs that add the same numbers in a different order (for example on a different number of processor threads) can differ in the last digits, and why results are compared with a tolerance and not with `==`.

### Say it in one minute

Practise this aloud until you can say it without reading.

"A vector in R d is an ordered list of d real numbers. Order matters, and two vectors are equal only when they agree in every position. The numbers need a convention: which position means what, in which units, and whether I count positions from one, as mathematics does, or from zero, as Python does. A pair of numbers can be a point, which depends on the origin, or a displacement, which is end minus start and does not. I add two vectors only when they have the same number of components, and I add matching positions. I scale a vector by multiplying every component by one number. Scaling and adding together give a linear combination. If the weights are nonnegative and sum to one, the result is a weighted average and lies between the inputs; for two points it runs along the segment between them. The laws, such as u plus v equals v plus u, hold because each position is ordinary real arithmetic. A shape lists the length of each axis. Matching shapes make an operation possible, and they do not prove that it is meaningful. In Python, plus on tuples joins and star repeats, so I write the loop over components or use NumPy arrays, and I print the shape of every result."

## More practice, fully worked

Work each problem on paper before you read its solution. The problems go from routine to hard.

**Problem 1 (by hand).** For `u=(2,0,−1)`, `v=(1,−3,4)` and `z=(4,−2,6)`, compute `3u−2v+(1/2)z`.

*Solution.*

1. All three vectors have 3 components, so the combination is defined.
2. `3u=(3·2,3·0,3·(−1))=(6,0,−3)`.
3. `2v=(2·1,2·(−3),2·4)=(2,−6,8)`.
4. `(1/2)z=(4/2,−2/2,6/2)=(2,−1,3)`.
5. `3u−2v`, position by position: `6−2=4`; `0−(−6)=6`; `−3−8=−11`. So `3u−2v=(4,6,−11)`.
6. Add `(1/2)z`: `4+2=6`; `6+(−1)=5`; `−11+3=−8`.
7. Answer: `(6,5,−8)`.
8. Check by a different route, the first component directly: `3·2−2·1+(1/2)·4=6−2+2=6`. The third: `3·(−1)−2·4+(1/2)·6=−3−8+3=−8`. Both agree with step 7.

**Problem 2 (solve a vector equation).** Find the vector x in `ℝ²` with `2x+(1,−3)=(5,7)`.

*Solution.*

1. Add the inverse of `(1,−3)`, which is `(−1,3)`, to both sides. Left: `2x+(1,−3)+(−1,3)=2x+(0,0)=2x`. (Laws: a vector plus its inverse is the zero vector; adding the zero vector changes nothing.)
2. Right: `(5,7)+(−1,3)=(4,10)`.
3. So `2x=(4,10)`.
4. Multiply both sides by the scalar `1/2`. Left: `(1/2)(2x)=((1/2)·2)x=1x=x`. (Laws: `a(bv)=(ab)v`, then `1v=v`.)
5. Right: `(1/2)(4,10)=(2,5)`.
6. Answer: `x=(2,5)`.
7. Check by substitution: `2(2,5)+(1,−3)=(4,10)+(1,−3)=(5,7)`. Correct.

**Problem 3 (find and repair the error).** A student writes: "The displacement from `P=(−2,5)` to `Q=(4,1)` is `P−Q=(−6,4)`. The midpoint is `P+Q=(2,6)`." Find both errors, explain how a check would have caught each, and give the correct results.

*Solution.*

1. First error: the order of subtraction. "From P to Q" is end minus start, `Q−P`.
2. Correct displacement: `Q−P=(4−(−2),1−5)=(6,−4)`.
3. The check that catches it: start plus displacement must give the end. `P+(−6,4)=(−8,9)`, which is not Q. `P+(6,−4)=(4,1)=Q`. The student's vector is the displacement from Q to P.
4. Second error: the midpoint is `(P+Q)/2`, a weighted average with weights `1/2` and `1/2`. The student left out the factor `1/2`, so the weights were 1 and 1, which sum to 2.
5. Correct midpoint: `(1/2)(−2+4,5+1)=(1/2)(2,6)=(1,3)`.
6. The check that catches it: the midpoint M lies halfway along the segment, so `M=P+(Q−P)/2`. Subtract P to get `M−P=(Q−P)/2`. Also `Q−M=(Q−P)−(Q−P)/2=(Q−P)/2`. These displacements have the same direction as well as the same length; equal distances alone would not establish vector equality. With `(1,3)`: `(1,3)−(−2,5)=(3,−2)` and `(4,1)−(1,3)=(3,−2)`. Equal. With `(2,6)`: `(2,6)−(−2,5)=(4,1)` and `(4,1)−(2,6)=(2,−5)`. Not equal.

**Problem 4 (explain aloud).** A colleague says: "NumPy let me add an array of shape `(3,)` to an array of shape `(3, 1)`, so the two vectors can be added." Explain aloud, in under a minute, what is wrong with this conclusion.

*Model answer.* "Vector addition is defined for two vectors with the same number of components, and it adds matching positions, so the result has that same number of components. Shapes three and three-by-one are not equal. NumPy did not perform that addition. It applied its broadcasting rule: it treated the missing axis of shape three as a leading axis of length one, so shape three became one-by-three; it compared the shapes from the last axis; it stretched each axis of length one; and it returned a three-by-three table, in which every entry of the first array is added to every entry of the second. You can see it from the shape of the result: nine numbers, not three. The fact that code runs tells me what the library's rule allowed. It does not tell me that the operation I had in mind was carried out. To add the two as vectors, I choose the intended shape, reshape one operand to match the other, then check that the result has that shape: three for one-axis arrays, or three-by-one for columns. In snippet 021-12, `v + column.reshape(3)` has shape `(3,)`; `v.reshape(3,1) + column` has shape `(3,1)`. Both give the component sums 12, 19 and 33."

**Problem 5 (coding).** Write a plain-Python function `lin_comb(coeffs, vectors)` that returns the linear combination of a list of vectors with a list of scalars. It must raise `ValueError` when the number of scalars differs from the number of vectors, or when the vectors do not all have the same number of components. Test it on `king − man + woman` from Chapter 2 of the main tutorial, with exact fractions, and compare with NumPy.

*Solution.*

<!-- run:021-16 -->
```python
from fractions import Fraction as F

import numpy as np


def lin_comb(coeffs, vectors):
    if len(coeffs) != len(vectors):
        raise ValueError(f"{len(coeffs)} scalars for {len(vectors)} vectors")
    d = len(vectors[0])
    for vec in vectors:
        if len(vec) != d:
            raise ValueError(f"a vector has {len(vec)} components; expected {d}")
    result = [0] * d
    for c, vec in zip(coeffs, vectors, strict=True):
        for k in range(d):
            result[k] = result[k] + c * vec[k]
    return tuple(result)


king = (F(9, 10), F(8, 10), F(1, 10), F(0))
man = (F(1, 10), F(9, 10), F(0), F(0))
woman = (F(1, 10), F(0), F(9, 10), F(0))
answer = lin_comb([1, -1, 1], [king, man, woman])
print("exact  :", ", ".join(str(x) for x in answer))

k = np.array([0.9, 0.8, 0.1, 0.0])
m = np.array([0.1, 0.9, 0.0, 0.0])
w = np.array([0.1, 0.0, 0.9, 0.0])
print("NumPy  :", k - m + w)
print("raw    :", (k - m + w).tolist())

for bad in (([1, -1], [king, man, woman]), ([1, 1], [king, (F(1), F(2))])):
    try:
        lin_comb(*bad)
    except ValueError as e:
        print(type(e).__name__ + ":", e)
```

<!-- out:021-16 -->
```text
exact  : 9/10, -1/10, 1, 0
NumPy  : [ 0.9 -0.1  1.   0. ]
raw    : [0.9, -0.09999999999999998, 1.0, 0.0]
ValueError: 2 scalars for 3 vectors
ValueError: a vector has 2 components; expected 4
```

How it works, line by line. The first `if` compares the two counts. `d = len(vectors[0])` takes the first vector's number of components as the reference, and the loop under it compares every vector with that reference. `result = [0] * d` builds a list of d zeros: the zero vector, used as the starting total (for a list, `*` repeats, which is what is wanted here). The outer loop takes one scalar `c` and one vector `vec` at a time. The inner loop adds `c * vec[k]` to position k of the running total. After all vectors are used, `result` is the linear combination. The exact answer is `(9/10, −1/10, 1, 0)`, the value Chapter 2 shows. The NumPy line prints the same values rounded for display; the `raw` line shows what the floats hold, including a small rounding error in the second component. In `lin_comb(*bad)` the star unpacks the pair `bad` into the function's two inputs. The two bad calls raise the two errors. One case the function does not handle: with no vectors at all, `lin_comb([], [])` passes the first check (0 scalars for 0 vectors) and then fails at `vectors[0]` with `IndexError: list index out of range`, because there is no first vector to take d from. So the function requires at least one vector. A combination of no vectors has no defined number of components here; a version that must accept it needs d as a separate input, and then returns the zero vector of that length.

**Problem 6 (connects to machine learning).** A toy model has `d_model=4`. A token's embedding row is `e=(1,0,2,−1)`. The model (a) multiplies the embedding by `√d_model`, (b) adds the position vector `p=(0,1,0,1)`, and later (c) adds a sublayer's output `s=(1/2,−1,0,2)` to the result of (b). Compute the vector after each step, and name the line of `code/transformer.py` that performs each operation.

*Solution.*

1. `√d_model=√4=2`, because `2·2=4`.
2. Step (a), scaling: `2e=(2·1,2·0,2·2,2·(−1))=(2,0,4,−2)`. This is line 222, `self.lut(x) * math.sqrt(self.d_model)`.
3. Step (b), addition; both vectors have 4 components: `(2+0,0+1,4+0,−2+1)=(2,1,4,−1)`. This is line 243, `x + self.pe[:, : x.size(1)]`.
4. Step (c), addition: `(2+1/2,1+(−1),4+0,−1+2)=(5/2,0,4,1)`. This is the sum inside line 143, `x + self.dropout(sublayer(x))`. That line then applies a normalization to the sum, which this lesson does not cover; dropout, which the line also applies to s, is switched off when the model is evaluated.
5. Written as one linear combination: the result is `2e+1p+1s`.
6. Check the first component by that formula: `2·1+0+1/2=5/2`. Check the last: `2·(−1)+1+2=1`. Both agree with step 4.
7. What the calculation shows: every step kept 4 components. That is why the paper can add these vectors, and why the vectors joined by these additions share `d_model`. Internal layers can have other widths, such as `d_ff`.

**Problem 7 (shapes with three axes).** A batch holds `B=2` sentences, each with `T=5` tokens, and each token is a vector with `d_model=4` components. The array's axes are (sentence, token, component). (a) State the shape. (b) How many numbers does the array hold? (c) Which Python index reads the third component of the fourth token of the second sentence? (d) Check (c) in NumPy on an array whose entries are 0, 1, 2, ... in storage order. Here **storage order** means the order in which `np.arange(40).reshape(2, 5, 4)` places the numbers 0 to 39: NumPy's default order "C", which its manual for `reshape` describes as "C-like index order, with the last axis index changing fastest, back to the first axis index changing slowest". So the numbers fill `[0, 0, 0]`, `[0, 0, 1]`, `[0, 0, 2]`, `[0, 0, 3]`, then `[0, 1, 0]`, and so on.

*Solution.*

1. (a) One axis length per axis, in the stated order: `(2,5,4)`.
2. (b) Multiply the axis lengths: `2·5·4=40`.
3. (c) Subtract one from each mathematical position: sentence `2−1=1`, token `4−1=3`, component `3−1=2`. The index is `[1, 3, 2]`.
4. (d) In storage order the last axis moves fastest. Each sentence holds `5·4=20` numbers and each token holds 4. The entry at `[1, 3, 2]` is therefore number `1·20+3·4+2=34`.

<!-- run:021-17 -->
```python
import numpy as np

x = np.arange(40).reshape(2, 5, 4)
print("shape:", x.shape, " entries:", x.size)
print("x[1, 3, 2] =", x[1, 3, 2])
print("the fourth token of the second sentence:", x[1, 3], " shape", x[1, 3].shape)
print("wrong axis order x.reshape(5, 2, 4)[1, 3, 2] raises:")
try:
    x.reshape(5, 2, 4)[1, 3, 2]
except IndexError as e:
    print(type(e).__name__ + ":", e)
```

<!-- out:021-17 -->
```text
shape: (2, 5, 4)  entries: 40
x[1, 3, 2] = 34
the fourth token of the second sentence: [32 33 34 35]  shape (4,)
wrong axis order x.reshape(5, 2, 4)[1, 3, 2] raises:
IndexError: index 3 is out of bounds for axis 1 with size 2
```

`np.arange(40)` builds the whole numbers 0 to 39, and `reshape(2, 5, 4)` arranges them with three axes. The entry is 34, as computed by hand. `x[1, 3]` with two indices returns the whole token vector, shape `(4,)`. The last lines show what happens when someone believes the axes are (token, sentence, component): the index 3 is out of range for an axis of length 2, and NumPy says so. If both axis lengths had been at least 4, the wrong convention would have returned a number and no error.

**Problem 8 (hard: a proof).** Let P and Q be points in `ℝ^d` and let `0≤t≤1`. Prove that every coordinate of `R(t)=(1−t)P+tQ` lies between the corresponding coordinates of P and Q. Then show by an example that the claim fails for some t outside the interval.

*Solution.*

- What is to be shown: for each position k, the number `r=(1−t)p+tq` satisfies `min(p,q)≤r≤max(p,q)`, where `p=P_k` and `q=Q_k`.
- What may be assumed: `0≤t≤1`; the laws of real arithmetic; a nonnegative number times a nonnegative number is nonnegative.

1. Fix a position k and write p and q for the two coordinates. Suppose first that `p≤q`.
2. Rewrite r in the second form: `r=p+t(q−p)`. (Task C of the section on weighted averages, applied to numbers.)
3. `q−p≥0`, because `p≤q`. (This is where the supposition of step 1 is used.)
4. `t≥0`. (Hypothesis `0≤t`.)
5. So `t(q−p)≥0`. (Product of two nonnegative numbers.)
6. Therefore `r=p+t(q−p)≥p`. (Adding a nonnegative number does not decrease p.)
7. Rewrite r a third way: `r=q−(1−t)(q−p)`. Check the rewriting by expanding: `q−(q−p)+t(q−p)=p+t(q−p)`, which is step 2.
8. `1−t≥0`. (Hypothesis `t≤1`.)
9. So `(1−t)(q−p)≥0`, and therefore `r≤q`. (Subtracting a nonnegative number does not increase q.)
10. Steps 6 and 9 give `p≤r≤q`.
11. If `p>q`, exchange the roles: `R(t)` is unchanged when P and Q are exchanged and t is replaced by `1−t`, and `1−t` is also between 0 and 1. Steps 2 to 10 then give `q≤r≤p`.
12. k was arbitrary, so the claim holds in every position.

Where each hypothesis was used: `t≥0` in step 4, `t≤1` in step 8. Drop either and the proof stops there. Counterexample outside the interval: `P=(1,4)`, `Q=(5,2)`, `t=2` gives `R=(9,0)`. The first coordinate 9 is not between 1 and 5, and the second coordinate 0 is not between 2 and 4. Numerical check of the proved claim with `t=1/4`: `R=(2,7/2)`; 2 is between 1 and 5, and `7/2` is between 2 and 4.

## Notebook

The companion notebook is [pq021_vectors_and_shapes.ipynb](../../../notebooks/prereq_steps/pq021_vectors_and_shapes.ipynb) (source of truth: `pq021_vectors_and_shapes.py` in the same folder, in Jupytext percent format). It follows this lesson's order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the components of the vectors, the points P, Q and R, the scalars, the parameter t, and the shapes. The notebook draws this lesson's six figures live from `code/prereq_steps/figures/f021.py`, adds a plot of a linear combination `a·u+b·v` that you can redraw with your own scalars and vectors, and ends with five "Try it" exercises, each with a worked answer cell that runs. Open it with `.venv/bin/jupyter lab notebooks/prereq_steps/pq021_vectors_and_shapes.ipynb` from the repository root.

## Sources

Every URL below was opened on 2026-12-08 and the cited statement was found on the page.

**Primary sources**

1. Python Software Foundation, *The Python Standard Library*, version 3.13, "Built-in Types", table "Common Sequence Operations". <https://docs.python.org/3.13/library/stdtypes.html>. Accessed 2026-12-08. States that `s + t` is "the concatenation of s and t", that `s * n` is "equivalent to adding s to itself n times", that `s[i]` is the "ith item of s, origin 0", and that a negative index is relative to the end of the sequence. The Tuples subsection also specifies a trailing comma for a one-entry tuple. Used in: the calculator experiment, the one-component notation note, and the Common mistake parts of the sections on components, addition and scalars.
2. Python Software Foundation, *The Python Standard Library*, version 3.13, "Built-in Functions": `zip`, `len`, `sum`. <https://docs.python.org/3.13/library/functions.html>. Accessed 2026-12-08. States that `zip()` "stops when the shortest iterable is exhausted" and that with `strict=True` it "raises a ValueError if one iterable is exhausted before the others". Used in: the Common mistake of the section on addition; Problem 5.
3. Python Software Foundation, *The Python Language Reference*, version 3.13, "Simple statements", section "The assert statement". <https://docs.python.org/3.13/reference/simple_stmts.html>. Accessed 2026-12-08. Gives the equivalent form `if __debug__: if not expression: raise AssertionError` and states that no code is emitted for `assert` when optimization (`-O`) is requested. Used in: the calculator experiment (why an assertion is not input validation).
4. Python Software Foundation, *The Python Tutorial*, version 3.13, "Floating-Point Arithmetic: Issues and Limitations". <https://docs.python.org/3.13/tutorial/floatingpoint.html>. Accessed 2026-12-08. States that floats "are represented in computer hardware as base 2 (binary) fractions", that "most decimal fractions cannot be represented exactly as binary fractions", and that binary64 values "contain 53 bits of precision". Used in: A small investigation.
5. Python Software Foundation, *The Python Standard Library*, version 3.13, "random". <https://docs.python.org/3.13/library/random.html>. Accessed 2026-12-08. Gives the expression `a + (b-a) * random()` for `uniform(a, b)`, states that the core generator "produces 53-bit precision floats", and describes `randint` and the `Random` class. Used in: A small investigation.
6. NumPy Developers, *NumPy v2.5 Manual*, "NumPy: the absolute basics for beginners". <https://numpy.org/doc/2.5/user/absolute_beginners.html>. Accessed 2026-12-08. Defines `shape` ("a tuple of non-negative integers that specify the number of elements along each dimension"), `ndim` and `size`; shows `np.array` from a list, addition of arrays with `+`, an array times a single number, `reshape`, the `T` property, `np.zeros`, `np.arange` and two-index access such as `data[0, 1]`. Used in: the section on shapes; Problems 5 and 7.
7. NumPy Developers, *NumPy v2.5 Manual*, "Broadcasting". <https://numpy.org/doc/2.5/user/basics.broadcasting.html>. Accessed 2026-12-08. States the rule: shapes are compared starting "with the trailing (i.e. rightmost) dimension"; two dimensions are compatible when "they are equal, or one of them is 1"; otherwise "a `ValueError: operands could not be broadcast together` exception is thrown"; and "Input arrays do not need to have the same number of dimensions. [...] Note that missing dimensions are assumed to have size one." Used in: the Common mistake of the section on shapes; Problem 4.
8. A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, I. Polosukhin, "Attention Is All You Need", arXiv:1706.03762 (first version 12 June 2017; version 7, 2 August 2023). <https://arxiv.org/abs/1706.03762v7>, text read at <https://arxiv.org/html/1706.03762v7>. Accessed 2026-12-08. Section 3.4: "In the embedding layers, we multiply those weights by √d_model." Section 3.5: "The positional encodings have the same dimension d_model as the embeddings, so that the two can be summed." Used in: the Why a researcher cares parts of the sections on addition and scalars; Problem 6.
9. D. Margalit and J. Rabinoff, *Interactive Linear Algebra*, section "Vectors". <https://textbooks.math.gatech.edu/ila/vectors.html>. Accessed 2026-12-08. Defines vector addition and scalar multiplication componentwise, describes addition geometrically ("place the tail of w at the head of v"), defines a linear combination, and discusses points and vectors as two ways of drawing a list of numbers. Used in: the sections on addition, scalars and conventions, as the standard-text statement of the definitions.
10. S. Boyd and L. Vandenberghe, *Introduction to Applied Linear Algebra: Vectors, Matrices, and Least Squares*, Cambridge University Press; free PDF from the authors' page <https://web.stanford.edu/~boyd/vmls/> (file `vmls.pdf`). Accessed 2026-12-08. Chapter 1: "Such a vector is sometimes called a feature vector, and its entries are called the features or attributes" (section 1.1); vector addition (section 1.2), with the remark that some programming languages use the plus symbol for concatenation of arrays; scalar-vector multiplication (section 1.3). Used in: the sections on conventions, addition and scalars.
11. NumPy Developers, *NumPy v2.5 Manual*, "numpy.reshape". <https://numpy.org/doc/2.5/reference/generated/numpy.reshape.html>. Accessed 2026-12-08. Gives the signature `numpy.reshape(a, /, shape, order='C', *, copy=None)` and states that "'C' means to read / write the elements using C-like index order, with the last axis index changing fastest, back to the first axis index changing slowest". Used in: Problem 7 (storage order).
12. NumPy Developers, *NumPy v2.5 Manual*, "numpy.zeros". <https://numpy.org/doc/2.5/reference/generated/numpy.zeros.html>. Accessed 2026-12-08. Gives the signature `numpy.zeros(shape, dtype=None, ...)`, "Return a new array of given shape and type, filled with zeros", with `shape` an "int or tuple of ints" and `dtype` "The desired data-type for the array". Used in: the Common mistake of the section on shapes.
13. PyTorch Contributors, *PyTorch 2.15 documentation*, "Dropout". <https://docs.pytorch.org/docs/2.15/generated/torch.nn.Dropout.html>. Accessed 2026-12-08. "During training, randomly zeroes some of the elements of the input tensor with probability p", "the outputs are scaled by a factor of 1/(1−p) during training", and "during evaluation the module simply computes an identity function". Used in: the Why a researcher cares part of the section on weighted averages.

**Secondary sources to expand with**

- G. Sanderson (3Blue1Brown), "Vectors", chapter 1 of the Linear Algebra series, 6 August 2016. <https://www.3blue1brown.com/lessons/vectors>. Accessed 2026-12-08. Animations of the three views of a vector (arrow, list of numbers, object that can be added and scaled) and of tip-to-tail addition and scaling.
- G. Strang, *18.06 Linear Algebra*, MIT OpenCourseWare, Spring 2010. <https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/>. Accessed 2026-12-08. A full lecture course with video lectures, problem sets and exams with solutions, for more practice with linear combinations.
- S. Axler, *Linear Algebra Done Right*, fourth edition, open access. <https://linear.axler.net/>. Accessed 2026-12-08. A proof-based text. Its listed topics start with vector spaces: the general definition behind this lesson, for which `ℝ^d` with componentwise addition and scaling is the standard example. Read it after lesson 025.
- The Boyd and Vandenberghe book above (primary source 10) is also the best next reading for this lesson: its chapter 1 has many more examples of what a vector can represent (word counts, time series, portfolios).

**Unverified**

- The sources above support the library facts. The grid argument in the investigation explains why these `uniform` inputs preserve associativity. The last lines of snippet 021-15 check examples of that argument: no two-number sum rounded in the 30,000 sampled triples; the final sum rounded in 609. The measurements support the explanation for those samples; they do not prove a universal claim.

[Previous lesson](../02_algebra/020_graphs_and_growth_of_algorithms.md) · [Next lesson](022_dot_products_norms_and_projections.md) · [Course map](../../COURSE_MAP.md)
