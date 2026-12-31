# 010 Proofs, counterexamples, and induction

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is now followed by a "Step by step" part. Proof is a skill that you perform, not a text that you read, so every proof below is slowed down in the same way: what is to be shown, what may be assumed, which method is chosen and why, each step with the rule that allows it, the place where each hypothesis is used, and a test of the finished proof for gaps. Python is used to search for counterexamples and to test statements on many cases, and each run is followed by a plain statement of what the run does and does not establish. Run every snippet yourself and predict its output first.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

## Prerequisites

Complete lesson 009, including implications, quantifiers, and their negations. You need distributivity, fractions, exponent laws for integers, and substitution into formulas. This lesson develops mathematical justification; you do not need to know any proof methods in advance.

## Learning goals

Distinguish a definition, assumption, conjecture, theorem, example, and proof. Construct direct proofs, contrapositives, contradictions, and counterexamples. Use induction with a base case and a valid step. Explain why executable tests and universal proofs supply different kinds of evidence.

## Know what kind of sentence you are using

A **definition** specifies a meaning. An integer n is **even** if `n = 2k` for some integer k; it is **odd** if `n = 2k + 1` for some integer k. These definitions include negative integers. Every integer is exactly one of even or odd: division by two gives remainder zero or one.

An **assumption** is a condition taken as given for an argument. A **conjecture** is a proposed statement whose truth has not yet been established. A **theorem** is a statement with a proof from stated assumptions and accepted earlier results. A **lemma** is a theorem used as a step toward another result. Those names do not change the standard of justification.

A **proof** is a chain of valid reasoning showing that the conclusion follows under the specified assumptions. A numerical **example** illustrates a claim. A **counterexample** satisfies a claim's hypotheses but violates its conclusion, refuting that claim. You can disprove a universal statement with one counterexample; a single successful example usually cannot prove it.

Before writing a proof, identify the domain, hypothesis, conclusion, and available definitions. For “the sum of two even integers is even,” the domain is pairs of integers; the hypotheses say both integers are even; the conclusion says their sum is even. A proof needs to cover any such pair, not just two and four.

### Step by step: sorting sentences, and reading a claim before proving it

**Say it aloud.**

- "n is even": symbol by symbol, `n = 2k for some integer k`, read "n equals two k for some integer k". By meaning: "n can be split into two equal whole parts." With quantifiers: `∃k ∈ ℤ, n = 2k`, "there exists an integer k such that n equals two k." The integer k is called the **witness**: the number you must show to prove that n is even.
- "n is odd": `n = 2k + 1 for some integer k`, "n equals two k plus one for some integer k." By meaning: "n is one more than an even number."
- "Definition", "assumption", "conjecture", "theorem", "lemma", "proof", "example", "counterexample": say each word with its job. A definition *fixes a meaning*. An assumption *is taken as given*. A conjecture *is proposed and not yet settled*. A theorem *has a proof*. A lemma *is a theorem used as a step*. A proof *is the chain of reasons*. An example *shows one case*. A counterexample *breaks a "for every" claim*.
- How NOT to say it: do not say "the theorem is true because it works for 2 and 4". Say "the claim holds for 2 and 4" and keep the word "theorem" for a statement with a proof. Do not say "n is even means n = 2k" without "for some integer k"; without those words every number would be even, because `3 = 2 × 1.5`.

The even-or-odd classification of an integer is called its **parity**. This is the meaning of "parity" in Worked solution 9.

**How to think about it.** Before any proof, read the claim with these questions, in this order. The lesson's own example is used: "the sum of two even integers is even."

1. *What kind of sentence is it?* A claim to be proved (a conjecture until the proof is written, a theorem after).
2. *What is the domain?* Which objects is it about? Here: pairs of integers a and b.
3. *Where is the hidden "for every"?* A sentence such as "the sum of two even integers is even" means "for every pair of even integers". Write it out: `∀a, b ∈ ℤ, (a even ∧ b even) ⇒ (a + b even)`.
4. *What is the hypothesis?* What you may assume: a is even and b is even.
5. *What is the conclusion?* What you must show: a + b is even.
6. *Which definitions are involved?* "Even". Write the definition once for each use: a = 2r for some integer r; b = 2s for some integer s; and the goal is a + b = 2m for some integer m.
7. *What would a counterexample look like?* Two even integers whose sum is not even. If you can imagine one, look for it before trying to prove the claim.
8. *What is the smallest example?* 0 + 0, then 2 + 4, then one with a negative number, -6 + 2.

**By hand, every step.** Two tasks.

Task 1: classify the integers 7, -7, 0 and -4 as even or odd, by producing the witness k.

1. 7. Try to write `7 = 2k + 1`. Subtract 1 from both sides: `6 = 2k`. Divide both sides by 2: `k = 3`. 3 is an integer. So 7 is odd, with witness k = 3. (Definition of odd.)
2. -7. Try `-7 = 2k + 1`. Subtract 1: `-8 = 2k`. Divide by 2: `k = -4`. -4 is an integer. So -7 is odd, with witness k = -4. Check: `2 × (-4) + 1 = -8 + 1 = -7`.
3. 0. Try `0 = 2k`. Divide by 2: `k = 0`. 0 is an integer. So 0 is even, with witness k = 0.
4. -4. Try `-4 = 2k`. Divide by 2: `k = -2`. So -4 is even, with witness k = -2.
5. Check by a different route, the remainder: dividing by 2 and rounding the quotient down, `7 = 2 × 3 + 1` (remainder 1, odd), `-7 = 2 × (-4) + 1` (remainder 1, odd), `0 = 2 × 0 + 0` (remainder 0, even), `-4 = 2 × (-2) + 0` (remainder 0, even). The remainders agree with steps 1 to 4.
6. Try the wrong kind for one number, to see the definition refuse: is 7 even? `7 = 2k` gives `k = 7/2`, which is not an integer. The definition asks for an integer witness, and there is none. So 7 is not even.

Task 2: sort these six sentences by kind.

1. "An integer n is even if n = 2k for some integer k." It fixes the meaning of a word. Definition.
2. "Let a and b be even integers." It is taken as given for the argument that follows. Assumption.
3. "Every even integer greater than 2 is a sum of two primes." It is proposed, and this lesson gives no proof of it. For us it is a conjecture. (A **prime** is an integer greater than 1 whose only positive divisors are 1 and itself.)
4. "The sum of two even integers is even." The next section proves it. Theorem.
5. "6 + 4 = 10, and 10 is even." One case of sentence 4. Example.
6. "1/2 squared is 1/4, which is less than 1/2." It satisfies the hypothesis "x is real" and violates the conclusion of "for every real x, x² ≥ x". Counterexample.

**In Python, line by line.** Plain Python. The snippet computes the witness and the remainder for the integers from -5 to 5, and then tests the sentence "every integer is exactly one of even or odd" on 2,001 integers.

<!-- run:010-01 -->
```python
print(" n   n // 2   n % 2   check: 2*(n // 2) + n % 2   kind")
for n in range(-5, 6):
    q = n // 2
    r = n % 2
    kind = "even" if r == 0 else "odd"
    print(f"{n:2}   {q:5}   {r:5}   {2 * q + r:26}   {kind}")

def is_even(n):
    return n % 2 == 0

def is_odd(n):
    return n % 2 == 1

tested = range(-1000, 1001)
exactly_one = all(is_even(n) != is_odd(n) for n in tested)
print("integers tested:", len(tested))
print("each is exactly one of even or odd:", exactly_one)
```
<!-- out:010-01 -->
```text
 n   n // 2   n % 2   check: 2*(n // 2) + n % 2   kind
-5      -3       1                           -5   odd
-4      -2       0                           -4   even
-3      -2       1                           -3   odd
-2      -1       0                           -2   even
-1      -1       1                           -1   odd
 0       0       0                            0   even
 1       0       1                            1   odd
 2       1       0                            2   even
 3       1       1                            3   odd
 4       2       0                            4   even
 5       2       1                            5   odd
integers tested: 2001
each is exactly one of even or odd: True
```

- The first `print` writes the header of a table.
- `for n in range(-5, 6):` runs the indented lines for n = -5, -4, …, 5.
- `q = n // 2` is the **floor division** of n by 2: the quotient rounded down to an integer. For n = -5 it is -3, because -5/2 = -2.5 and rounding down gives -3. Say: "q is n floor-divided by two."
- `r = n % 2` is the **remainder** that goes with that quotient. Say: "r is n modulo two", or "the remainder of n on division by two". For a positive divisor Python's remainder is never negative: for n = -5 it is 1.
- `kind = "even" if r == 0 else "odd"` chooses the word.
- The `print` with the f-string writes one row. `{n:2}` shows n padded to 2 characters. The fourth column recomputes `2 * q + r`, and it equals n in every row: `n = 2q + r` with r equal to 0 or 1. When r is 0, q is the witness for "even". When r is 1, q is the witness for "odd". Read the row for -5: `-5 = 2 × (-3) + 1`, odd, witness -3.
- `def is_even(n): return n % 2 == 0` and `def is_odd(n): return n % 2 == 1` define the two predicates.
- `tested = range(-1000, 1001)` is the 2,001 integers from -1000 to 1000.
- `is_even(n) != is_odd(n)` is `True` when exactly one of the two is `True`. `all(...)` reports whether that held for every tested n.

What this run does and does not establish. It establishes that each of 2,001 particular integers is exactly one of even or odd. It does not prove the sentence for every integer. The reason for every integer is the one in the section above: dividing by two leaves remainder zero or one, never both and never neither. The program relies on that same fact (it is how `%` works); it does not prove it.

**Common mistake.** Reading "for some integer k" as "for the integer k that I am already using". Each use of the definition produces its own witness. If a is even and b is even, then `a = 2r` and `b = 2s` with two letters, because the two witnesses may differ. Writing `a = 2k` and `b = 2k` assumes `a = b`. The next section runs this mistake in Python and shows the false "theorem" it produces.

**Why a researcher cares.** A paper is built from the same kinds of sentence, and reading it well means sorting them. "We define the attention weights as…" is a definition. "Assume the inputs are independent with mean zero" is an assumption. "We suspect that…" is a conjecture. "Table 2 shows…" is an observation from a finite test. A derivation holds only under its assumptions. The line-by-line Transformer section shows this for the scaling factor of attention: [lesson 2, section L2.4.5](../../../tutorial/00_transformer_line_by_line_2_attention_and_masks.md) states "The assumption" in bold (the numbers are independent, each with mean 0 and variance 1) before deriving that a dot product has variance d_k, and it names the step that uses independence. The same section quotes the original paper's wording for its own reason for the scaling: "We suspect that…", which is a conjecture, not a theorem. A researcher who cannot tell which sentences are assumptions will apply a result where its assumptions fail, for example to numbers that are not independent.

## Direct proof unpacks the definitions

Let a and b be even integers. Then there exist integers r and s with `a = 2r` and `b = 2s`. Therefore:

```text
a + b = 2r + 2s = 2(r + s).
```

The sum `r + s` is an integer, so the definition of even applies. That final sentence is part of the proof: factoring out two only helps because the remaining factor has the required type.

To prove the product of two odd integers is odd, write `a = 2r + 1`, `b = 2s + 1`. Distribute:

```text
ab = (2r + 1)(2s + 1)
   = 4rs + 2r + 2s + 1
   = 2(2rs + r + s) + 1.
```

Since `2rs + r + s` is an integer, the product is odd. We used a symbolic arbitrary pair. Trying 3 times 5 would establish only that particular product.

For integers a and b, `a` **divides** `b`, written `a | b`, if `b = ak` for an integer k. This vertical bar denotes divisibility, not absolute value. For positive nonzero a, it means b has no remainder on division by a. To show “if a divides b and a divides c, then a divides b+c,” write `b = ar`, `c = as` and conclude `b+c = a(r+s)`. The definitions provide the witnesses.

### Step by step: three direct proofs, one move at a time

A **direct proof** of "if P then Q" starts by assuming P, and reaches Q through steps that are each allowed by a definition, by a law of arithmetic, or by a result proved earlier. The section above gives three direct proofs in a few lines each. Here each is written out in full.

**Say it aloud.**

- `a = 2r` and `b = 2s`: "a equals two r and b equals two s, where r and s are integers." By meaning: "a and b are each twice some whole number, and the two whole numbers need not be the same."
- `a + b = 2r + 2s = 2(r + s)`: "a plus b equals two r plus two s, which equals two times the quantity r plus s." By meaning: "the sum is twice a whole number."
- `ab = (2r + 1)(2s + 1) = 4rs + 2r + 2s + 1 = 2(2rs + r + s) + 1`: "a b equals the quantity two r plus one times the quantity two s plus one, which equals four r s plus two r plus two s plus one, which equals two times the quantity two r s plus r plus s, plus one." By meaning: "the product is one more than twice a whole number."
- `a | b`: "a divides b." By meaning: "b is a whole-number multiple of a: `b = ak` for some integer k." How NOT to say it: do not read `a | b` as "a over b", "a divided by b" or "a or b". "a divides b" is a statement, true or false. "a divided by b" is a number, and it has the two letters in the other roles: `3 | 12` is true, while 3 divided by 12 is one quarter. In Python the symbol `|` means something else again (union of sets, lesson 009), so in code write a function such as `divides(a, b)`.
- "Let a and b be arbitrary even integers": by meaning, "take any two even integers; I will use nothing about them except that they are even."

**How to think about it.** These are the questions for any direct proof, with the answers for the first claim, "the sum of two even integers is even".

1. *What is to be shown?* That a + b is even. Unpack the definition at once: I must produce an integer m with `a + b = 2m`. A proof of "is even" always ends by naming the witness.
2. *What may be assumed?* a and b are integers; a is even; b is even. Unpack: `a = 2r` and `b = 2s` for some integers r and s.
3. *Which method, and why?* Direct proof. The hypotheses give me equations for a and b, and the goal is an equation for a + b. I can substitute the first into the second. When the hypothesis hands you something to substitute, try a direct proof first.
4. *What is fixed and what is arbitrary?* a and b are arbitrary: I do not choose them. r and s are handed to me by the definition: I do not choose them either. m is mine to choose: I must build it from r and s.
5. *What would break it?* Forgetting the type. `2(r + s)` shows evenness only because r + s is an integer.
6. *What is it NOT saying?* It does not say the sum of two odd integers is odd (false: 1 + 3 = 4). It does not say an even sum needs even parts (false: 1 + 3 again).

**By hand, every step.**

**Proof 1. Claim: for all integers a and b, if a is even and b is even, then a + b is even.**

*To show:* there is an integer m with a + b = 2m. *May assume:* a and b are even integers. *Method:* direct proof.

1. Let a and b be arbitrary even integers. (Start of a direct proof: assume the hypothesis for arbitrary objects.)
2. There is an integer r with `a = 2r`. (Definition of even, applied to a. The hypothesis "a is even" is used here.)
3. There is an integer s with `b = 2s`. (Definition of even, applied to b. The hypothesis "b is even" is used here. A new letter is used, because the witness of b need not equal the witness of a.)
4. `a + b = 2r + 2s`. (Substitute step 2 for a and step 3 for b.)
5. `2r + 2s = 2(r + s)`. (Distributive law, read from right to left: a common factor is taken out.)
6. `r + s` is an integer. (The sum of two integers is an integer. The words "r and s are integers" from steps 2 and 3 are used here.)
7. Let `m = r + s`. Then `a + b = 2m` and m is an integer. (Steps 4, 5 and 6 together.)
8. So a + b is even. (Definition of even, with witness m.)

Check with small numbers, a different route: a = 6, b = 4 gives r = 3, s = 2, m = 5, and `2 × 5 = 10 = 6 + 4`. With a negative number: a = -8, b = 2 gives r = -4, s = 1, m = -3, and `2 × (-3) = -6 = -8 + 2`.

Test the proof for a gap: remove one hypothesis and see whether the proof still seems to work. Drop "b is even" and take b = 1. Step 3 fails: there is no integer s with `1 = 2s`. Good: the proof needs the hypothesis, and the claim without it is false (`2 + 1 = 3`). Now drop the word "integer" from step 6. Then step 8 would "prove" that 3 is even, because `3 = 2 × 1.5`. So step 6 is not decoration. It is the step that makes the definition apply.

**Proof 2. Claim: for all integers a and b, if a is odd and b is odd, then ab is odd.**

*To show:* there is an integer m with ab = 2m + 1. *May assume:* a and b are odd integers. *Method:* direct proof; the hypotheses give `a = 2r + 1` and `b = 2s + 1` to substitute.

1. Let a and b be arbitrary odd integers.
2. There is an integer r with `a = 2r + 1`. (Definition of odd; hypothesis "a is odd" used.)
3. There is an integer s with `b = 2s + 1`. (Definition of odd; hypothesis "b is odd" used; new letter.)
4. `ab = (2r + 1)(2s + 1)`. (Substitute steps 2 and 3.)
5. `(2r + 1)(2s + 1) = (2r + 1) × 2s + (2r + 1) × 1`. (Distributive law: the first bracket multiplies each term of the second bracket.)
6. `(2r + 1) × 2s = 2r × 2s + 1 × 2s`. (Distributive law again, on the first product.)
7. `(2r + 1) × 1 = 2r + 1`. (Multiplying by 1 changes nothing.)
8. `2r × 2s = 4rs` and `1 × 2s = 2s`. (Multiply the numbers; the order of factors in a product can be changed.)
9. `ab = 4rs + 2s + 2r + 1`. (Put steps 5 to 8 together.)
10. `ab = 4rs + 2r + 2s + 1`. (The order of terms in a sum can be changed.)
11. `4rs = 2 × (2rs)`, `2r = 2 × r`, `2s = 2 × s`. (Each of the first three terms has the factor 2.)
12. `ab = 2(2rs + r + s) + 1`. (Distributive law, right to left, on the first three terms.)
13. `2rs + r + s` is an integer. (Products and sums of integers are integers; r and s are integers by steps 2 and 3.)
14. Let `m = 2rs + r + s`. Then `ab = 2m + 1` with m an integer, so ab is odd. (Definition of odd, with witness m.)

Check with small numbers: a = 3, b = 5 gives r = 1, s = 2, `m = 2 × 1 × 2 + 1 + 2 = 7`, and `2 × 7 + 1 = 15 = 3 × 5`. With a negative number: a = -3, b = 5 gives r = -2, s = 2, `m = 2 × (-2) × 2 + (-2) + 2 = -8`, and `2 × (-8) + 1 = -15 = (-3) × 5`.

Why "trying 3 times 5" is not a proof: the check uses r = 1 and s = 2. The proof uses the letters r and s, which stand for any integers. Every line of the proof stays true whichever integers they are. That is what "arbitrary" buys.

**Proof 3. Claim: for all integers a, b and c, if a | b and a | c, then a | (b + c).**

*To show:* there is an integer m with b + c = am. *May assume:* a | b and a | c. *Method:* direct proof.

1. Let a, b and c be integers with a | b and a | c.
2. There is an integer r with `b = ar`. (Definition of "divides"; hypothesis a | b used.)
3. There is an integer s with `c = as`. (Definition of "divides"; hypothesis a | c used; new letter.)
4. `b + c = ar + as`. (Substitute steps 2 and 3.)
5. `ar + as = a(r + s)`. (Distributive law, right to left.)
6. `r + s` is an integer. (Sum of two integers.)
7. Let `m = r + s`. Then `b + c = am` with m an integer, so a | (b + c). (Definition of "divides", with witness m.)

Check with small numbers: a = 3, b = 12, c = 21 gives r = 4, s = 7, m = 11, and `3 × 11 = 33 = 12 + 21`.

Look at the three proofs side by side. Each has the same five parts: (1) "let … be arbitrary" with the hypothesis; (2) unpack each hypothesis with its own letter; (3) substitute and do algebra; (4) say that the new witness has the right type; (5) quote the definition to conclude. Proof 1 is Proof 3 with a = 2.

**Picture.**

![Three blocks of square tiles. The first block has two rows of three lined tiles and is labelled a equals six. The second has two rows of two dotted tiles and is labelled b equals four. The third joins them into two rows of five tiles, labelled a plus b equals ten.](../../figures/010_even_plus_even_tiles.png)

Look first at the rows. Each block has exactly two rows of equal length: that is what `n = 2k` looks like, with k the number of columns. The left block (blue, lined) is a = 6 with r = 3 columns. The middle block (orange, dotted) is b = 4 with s = 2 columns. The right block is the two blocks pushed together. It still has two equal rows, and its number of columns is r + s = 5. That is the line `2r + 2s = 2(r + s)` of Proof 1 as a picture: joining the blocks is step 4, and seeing that the rows are still equal is step 5. Conclude: the picture shows why the algebra works for these two numbers. The proof is what shows it for every pair, because the letters r and s can be any integers, including negative ones, which tiles cannot show.

**In Python, line by line.** The first snippet tests Proof 1 on every pair of even integers from -20 to 20 with plain Python, and then checks the algebra step with SymPy, a library for exact calculation with symbols.

<!-- run:010-02 -->
```python
evens = [n for n in range(-20, 21) if n % 2 == 0]
print("even integers tested:", evens[0], "to", evens[-1], "->", len(evens), "of them")

a, b = 6, 4
r, s = a // 2, b // 2
print("a =", a, "= 2 *", r, "   b =", b, "= 2 *", s)
print("a + b =", a + b, "   2 * (r + s) = 2 *", r + s, "=", 2 * (r + s))

pairs = 0
failures = 0
for a in evens:
    for b in evens:
        r = a // 2
        s = b // 2
        pairs += 1
        if a + b != 2 * (r + s):
            failures += 1
print("pairs checked:", pairs, "  failures:", failures)

import sympy
r, s = sympy.symbols("r s", integer=True)
left = 2 * r + 2 * s
right = 2 * (r + s)
print("expand(left - right) =", sympy.expand(left - right))
print("factor(2*r + 2*s) =", sympy.factor(left))
```
<!-- out:010-02 -->
```text
even integers tested: -20 to 20 -> 21 of them
a = 6 = 2 * 3    b = 4 = 2 * 2
a + b = 10    2 * (r + s) = 2 * 5 = 10
pairs checked: 441   failures: 0
expand(left - right) = 0
factor(2*r + 2*s) = 2*(r + s)
```

- `evens = [n for n in range(-20, 21) if n % 2 == 0]` is the list of the 21 even integers from -20 to 20.
- `a, b = 6, 4` binds two names in one line. `r, s = a // 2, b // 2` computes the two witnesses, 3 and 2.
- The next two `print` lines show the proof's steps on these numbers: `a = 2 * 3`, `b = 2 * 2`, and `a + b = 10 = 2 * 5`.
- `pairs = 0` and `failures = 0` start two counters.
- `for a in evens:` with `for b in evens:` inside it visits every pair. For each pair the body computes the witnesses `r` and `s`, adds 1 to `pairs`, and compares `a + b` with `2 * (r + s)`. `!=` means "not equal". A pair where they differ would add 1 to `failures`.
- The printed line reports 441 pairs (`21 × 21`) and 0 failures.
- `import sympy` loads SymPy. `sympy.symbols("r s", integer=True)` creates two symbols named r and s and tells SymPy that they stand for integers. From here on `r` and `s` are symbols, not numbers.
- `left = 2 * r + 2 * s` and `right = 2 * (r + s)` are symbolic expressions. `sympy.expand(left - right)` multiplies out and collects terms. The result is `0`: the two expressions are equal as formulas, for every value of the symbols.
- `sympy.factor(left)` takes out the common factor and prints `2*(r + s)`: step 5 of Proof 1.

What this run does and does not establish. The loop establishes the claim for 441 particular pairs. The SymPy line establishes the algebra of step 5 for all values of r and s, because SymPy compares the formulas and not sample numbers. Neither of them is the whole proof. The proof also needs step 6 (the type: r + s is an integer) and the logic that links the steps (unpack the hypothesis, conclude by the definition). SymPy checked one line of algebra. It did not check that the line was the right one to write.

The second snippet does the same for Proof 2.

<!-- run:010-03 -->
```python
import sympy

r, s = sympy.symbols("r s", integer=True)
product = (2 * r + 1) * (2 * s + 1)
expanded = sympy.expand(product)
print("expanded:", expanded)
target = 2 * (2 * r * s + r + s) + 1
print("expand(target):", sympy.expand(target))
print("difference:", sympy.expand(product - target))

odds = [n for n in range(-15, 16) if n % 2 == 1]
checked = 0
bad = []
for a in odds:
    for b in odds:
        r_value = (a - 1) // 2
        s_value = (b - 1) // 2
        witness = 2 * r_value * s_value + r_value + s_value
        checked += 1
        if a * b != 2 * witness + 1:
            bad.append((a, b))
print("odd integers tested:", len(odds), "  pairs checked:", checked, "  failures:", bad)
a, b = 3, 5
r_value, s_value = (a - 1) // 2, (b - 1) // 2
print("3 * 5 = 15: r =", r_value, " s =", s_value, " witness 2rs + r + s =", 2 * r_value * s_value + r_value + s_value,
      " 2 * 7 + 1 =", 2 * 7 + 1)
```
<!-- out:010-03 -->
```text
expanded: 4*r*s + 2*r + 2*s + 1
expand(target): 4*r*s + 2*r + 2*s + 1
difference: 0
odd integers tested: 16   pairs checked: 256   failures: []
3 * 5 = 15: r = 1  s = 2  witness 2rs + r + s = 7  2 * 7 + 1 = 15
```

- `product = (2 * r + 1) * (2 * s + 1)` is the symbolic product. `sympy.expand(product)` multiplies it out: `4*r*s + 2*r + 2*s + 1`, which is step 10 of Proof 2.
- `target = 2 * (2 * r * s + r + s) + 1` is the form that the proof needs, and its expansion is the same formula. `sympy.expand(product - target)` is `0`: steps 4 to 12 are correct algebra.
- `odds` is the list of the 16 odd integers from -15 to 15. For each pair the loop computes the witnesses `r_value = (a - 1) // 2` and `s_value = (b - 1) // 2`, then the proof's witness `2rs + r + s`, and checks `a * b == 2 * witness + 1`.
- The printed line reports 256 pairs and an empty list of failures.
- The last line repeats the by-hand check for 3 × 5: r = 1, s = 2, witness 7, and `2 * 7 + 1 = 15`.

The third snippet tests Proof 3 and then searches for a counterexample to a claim that sounds similar and is false.

<!-- run:010-04 -->
```python
def divides(a, b):
    return b % a == 0

print("3 | 12:", divides(3, 12), "   3 | 14:", divides(3, 14), "   -4 | 12:", divides(-4, 12), "   5 | 0:", divides(5, 0))

a, b, c = 3, 12, 21
r, s = b // a, c // a
print("b = a*r:", b, "=", a, "*", r, "   c = a*s:", c, "=", a, "*", s, "   b + c =", b + c, "= a*(r + s) =", a, "*", r + s)

numbers = [n for n in range(-12, 13)]
divisors = [a for a in numbers if a != 0]
cases = 0
hypothesis_true = 0
violations = 0
for a in divisors:
    for b in numbers:
        for c in numbers:
            cases += 1
            if divides(a, b) and divides(a, c):
                hypothesis_true += 1
                if not divides(a, b + c):
                    violations += 1
print("triples (a, b, c):", cases, "  hypothesis true in:", hypothesis_true, "  violations:", violations)

first = None
for a in range(1, 13):
    for b in range(1, 13):
        for c in range(1, 13):
            if first is None and divides(a, b + c) and not (divides(a, b) and divides(a, c)):
                first = (a, b, c)
print("converse 'a | (b + c) implies a | b and a | c': first counterexample (a, b, c) =", first)
```
<!-- out:010-04 -->
```text
3 | 12: True    3 | 14: False    -4 | 12: True    5 | 0: True
b = a*r: 12 = 3 * 4    c = a*s: 21 = 3 * 7    b + c = 33 = a*(r + s) = 3 * 11
triples (a, b, c): 15000   hypothesis true in: 2056   violations: 0
converse 'a | (b + c) implies a | b and a | c': first counterexample (a, b, c) = (2, 1, 1)
```

- `def divides(a, b): return b % a == 0` is the predicate "a divides b" for a nonzero a: the remainder of b on division by a is zero.
- The first `print` shows four cases. `-4 | 12` is true (`12 = (-4) × (-3)`). `5 | 0` is true (`0 = 5 × 0`).
- The second `print` walks through the proof for a = 3, b = 12, c = 21: witnesses 4 and 7, and `33 = 3 × 11`.
- The three nested loops visit every triple with a from -12 to 12 without 0, and b and c from -12 to 12: `24 × 25 × 25 = 15000` triples. `if divides(a, b) and divides(a, c):` selects the triples where the hypothesis is true: 2,056 of them. Among those, the conclusion never fails: 0 violations. Triples where the hypothesis is false are skipped, because an implication makes no demand there.
- The last loop searches for a counterexample to the converse, "if a | (b + c), then a | b and a | c". It keeps the first triple where the hypothesis `a | (b + c)` is true and the conclusion is false. It finds `(2, 1, 1)`: 2 divides `1 + 1 = 2`, but 2 does not divide 1.

What this run does and does not establish. "0 violations in 2,056 cases" supports the theorem and does not prove it; Proof 3 proves it. The single triple `(2, 1, 1)` does settle the converse: it is false. Finding a counterexample is a disproof. Finding none proves the claim on the tested domain if the enumeration and computations faithfully represent it. Here that domain is only part of the integers in the theorem, so the search cannot prove the whole theorem.

**Common mistake.** Using the same letter for two different witnesses. A student writes: "Let a and b be even. Then a = 2k and b = 2k. So a + b = 4k, which is even." The conclusion is true, but the argument also "proves" something false: that the sum of two even integers is always divisible by 4.

<!-- run:010-05 -->
```python
evens = [n for n in range(-10, 11) if n % 2 == 0]

counterexamples = [(a, b) for a in evens for b in evens if (a + b) % 4 != 0]
print("claim from the flawed proof: the sum of two even integers is divisible by 4")
print("pairs tested:", len(evens) ** 2, "  counterexamples:", len(counterexamples))
print("first three counterexamples:", counterexamples[:3])

same = [(a, a) for a in evens]
print("pairs with a == b:", len(same), "  of these, sum divisible by 4:", sum((a + a) % 4 == 0 for a, _ in same))
```
<!-- out:010-05 -->
```text
claim from the flawed proof: the sum of two even integers is divisible by 4
pairs tested: 121   counterexamples: 60
first three counterexamples: [(-10, -8), (-10, -4), (-10, 0)]
pairs with a == b: 11   of these, sum divisible by 4: 11
```

- `counterexamples` lists the pairs of even integers whose sum is not divisible by 4. There are 60 of them among 121 pairs. The first is `(-10, -8)`, with sum -18.
- The last line looks only at the pairs with a equal to b. There are 11, and in all 11 the sum is divisible by 4.

So the flawed argument is a correct proof of a different claim: "if a is even, then a + a is divisible by 4". Writing `a = 2k` and `b = 2k` silently added the hypothesis a = b. How to notice: each time you write "for some integer", ask whether this letter already has a meaning. If it does, use a new letter. A second check: ask what else your argument would prove. If it proves something false, it has a gap.

**Why a researcher cares.** The witness habit carries over to every existence claim in research: "there is a learning rate for which training converges" is settled by showing one, and the claim must come with the witness. The "arbitrary" habit carries over to every general claim: a result shown for one seed, one dataset or one model size is an example, and a general claim needs an argument that uses nothing special about that seed. The computer-science part of this program uses these direct proofs with the same structure: [Computer science foundations 2](../../../tutorial/00_cs_foundations_2_algorithms.md) states each algorithm's correctness as a "Theorem" with a proof, and its table of prerequisites lists this lesson for "Induction, counterexample discipline, keeping hypotheses with a claim".

## Counterexamples need to hit the actual claim

Consider the conjecture “for every real x, x² ≥ x.” It is true at zero, one, two, and negative one. It fails at `x = 1/2`: its square is `1/4`, less than `1/2`. That rational input is allowed in the real domain, so it is a valid counterexample.

If the claim instead restricts x to integers, the same input is not allowed and refutes nothing. In fact the integer claim is true. For integers `x ≤ 0`, the square is nonnegative and at least x. For integers `x ≥ 1`, multiplying `x ≥ 1` by positive x gives `x² ≥ x`. These two cases cover all integers. A **proof by cases** divides the domain into exhaustive possibilities and proves the claim in each.

A poor counterexample can be as misleading as a poor proof. To refute “all positive inputs have positive squares,” zero fails the hypothesis. To refute “all squares are strictly positive,” zero is exactly the boundary you need. Read the hypothesis before searching for a failure.

### Step by step: finding, checking and reporting a counterexample; proof by cases

**Say it aloud.**

- "For every real x, x² ≥ x": `∀x ∈ ℝ, x² ≥ x`, "for all real x, x squared is greater than or equal to x." By meaning: "squaring a real number never makes it smaller."
- "x = 1/2 is a counterexample": by meaning, "one half is a real number, so it is allowed; and one half squared is one quarter, which is less than one half; so the conclusion fails at an allowed input."
- "Proof by cases": "split the domain into cases that together cover everything, and prove the claim in each case."
- How NOT to say it: do not say "the claim is mostly true" or "true except for a few numbers". A "for every" claim with one counterexample is false. You may then state a new, different claim with a smaller domain ("for every integer x…") and prove that. Do not say "x = 1/2 disproves the integer claim"; 1/2 is not an integer, so it is not an allowed input for that claim.

**How to think about it.**

1. *What kind of claim is it?* A "for every" claim. One allowed input where it fails refutes it. Passing checks on only part of the domain do not prove it for the whole domain. An exhaustive check can prove a claim on a finite domain if its computations faithfully represent the claim; a later section shows how an argument can also reduce an infinite domain to finitely many cases.
2. *What is the domain?* Read it before anything else. The same formula `x² ≥ x` gives a false claim over ℝ and a true claim over ℤ.
3. *What must a counterexample do?* Two things: satisfy the hypothesis (be an allowed input) and violate the conclusion. Check both, in that order.
4. *Where should I look?* At the boundaries and between the "nice" values. Integers are nice values. Look at 0 and 1, then between them, then at negative numbers, then at large numbers.
5. *How do I report it?* Give the input, show that it is allowed, compute both sides, and state the comparison that fails. "Consider x = 1/2" alone is not a disproof.
6. *If I find none, what then?* Then try to prove the claim, and use what the search showed. Here the search over integers finds nothing between 0 and 1, because no integer is there. That observation becomes the split into cases.

**By hand, every step.**

Task 1: refute "for every real x, x² ≥ x".

1. The claim is `∀x ∈ ℝ, x² ≥ x`. Its negation is `∃x ∈ ℝ, x² < x`. (Lesson 009: negation turns "for every" into "there exists" and `≥` into `<`.) To refute the claim, find one such x.
2. Try x = 0: `0² = 0`, and `0 ≥ 0` is true. No failure.
3. Try x = 1: `1² = 1`, and `1 ≥ 1` is true. No failure.
4. Try x = 2: `2² = 4`, and `4 ≥ 2` is true. Try x = -1: `(-1)² = 1`, and `1 ≥ -1` is true. No failure.
5. Try between 0 and 1: x = 1/2. Is it allowed? 1/2 is a real number. Yes.
6. Compute the left side: `(1/2)² = (1/2) × (1/2) = 1/4`. (Multiply numerators and multiply denominators, lesson 004.)
7. Compare: is `1/4 ≥ 1/2`? Write both with denominator 4: `1/4` and `2/4`. `1 ≥ 2` is false. So `1/4 < 1/2`.
8. Report: "x = 1/2 is real, and x² = 1/4 < 1/2 = x. So the claim fails at x = 1/2, and the claim is false."
9. Check by a different route: `x² - x = x(x - 1)`. (Distributive law: `x × x - x × 1`.) At x = 1/2 this is `(1/2) × (-1/2) = -1/4`, which is negative. A negative difference `x² - x` means `x² < x`. The same conclusion.

Task 2: prove "for every integer x, x² ≥ x" by cases.

*To show:* x² ≥ x. *May assume:* x is an integer. *Method:* proof by cases. *Why this method:* Task 1 showed that the claim fails strictly between 0 and 1 and nowhere that we tried outside. No integer lies strictly between 0 and 1. So split the integers into those at most 0 and those at least 1, and use a different reason on each side.

1. Let x be an arbitrary integer.
2. Either `x ≤ 0` or `x ≥ 1`. (There is no integer strictly between 0 and 1. The hypothesis "x is an integer" is used here, and only here.)
3. Case 1: `x ≤ 0`.
   1. `x² ≥ 0`. (The square of any real number is not negative.)
   2. `0 ≥ x`. (This is the case condition, written from the other side.)
   3. `x² ≥ 0` and `0 ≥ x` give `x² ≥ x`. (If a ≥ b and b ≥ c, then a ≥ c.)
4. Case 2: `x ≥ 1`.
   1. x is positive. (`x ≥ 1` and `1 > 0`.)
   2. Multiply both sides of `x ≥ 1` by x: `x × x ≥ 1 × x`. (Multiplying an inequality by a positive number keeps its direction, lesson 007. The fact from step 4.1 is what allows this.)
   3. `x² ≥ x`. (`x × x = x²` and `1 × x = x`.)
5. The two cases cover every integer (step 2), and the claim holds in each. So `x² ≥ x` for every integer x.

Check by a different route: `x² - x = x(x - 1)`. For an integer x the numbers x and x - 1 are neighbours. If `x ≥ 1`, both are at least 0, so the product is at least 0. If `x ≤ 0`, both are at most 0, and a product of two numbers that are at most 0 is at least 0. Either way `x² - x ≥ 0`. A second, independent argument reaches the same result.

Test the proof for a gap: where would it break for real numbers? At step 2. A real number can be strictly between 0 and 1, so the two cases would not cover the domain. This is the most common gap in a proof by cases: cases that do not cover everything. Always state why the cases are exhaustive.

Task 3: decide whether x = 0 is a counterexample to each of two claims.

1. Claim A: "every positive real number has a positive square." Hypothesis: x > 0. Conclusion: x² > 0.
2. Is the hypothesis true at x = 0? `0 > 0` is false. So 0 is not an allowed input. It cannot be a counterexample to claim A, whatever its square is.
3. Claim B: "every real number has a strictly positive square." Hypothesis: x is real. Conclusion: x² > 0.
4. Is the hypothesis true at x = 0? Yes, 0 is real. Is the conclusion false? `0² = 0`, and `0 > 0` is false. Yes.
5. So x = 0 is a valid counterexample to claim B, and claim B is false. Claim A is true: for x > 0, multiplying `x > 0` by the positive number x gives `x² > 0`.

**Picture.**

![A graph of the curve y equals x squared (solid) and the line y equals x (dashed), for x from negative one and a half to about two. Between x equals zero and x equals one the curve lies below the line and the gap is shaded and hatched. Square markers sit on the curve at the integers negative one, zero, one and two. A cross marks the point at x equals one half on the curve.](../../figures/010_square_versus_x.png)

Look first at the shaded, hatched region between x = 0 and x = 1. The horizontal axis is the input x. The vertical axis is a value: the solid blue curve is x², the dashed orange line is x. The claim `x² ≥ x` says "the solid curve is on or above the dashed line". That is true to the left of 0 and to the right of 1. In the shaded region the curve dips below the line: every x strictly between 0 and 1 is a counterexample. The black cross is the lesson's counterexample, x = 1/2, where the curve is at 1/4 and the line is at 1/2. The blue squares are the integer inputs -1, 0, 1, 2: each is on or above the line. No square is inside the shaded region, because no integer is strictly between 0 and 1. Conclude: the picture shows both results at once. The real claim is false (the shaded region exists) and the integer claim is true (the integers miss the shaded region). The picture also shows where to cut the proof into cases: at 0 and 1.

**In Python, line by line.** Plain Python with exact fractions. The snippet searches two domains for counterexamples.

<!-- run:010-06 -->
```python
from fractions import Fraction

def claim(x):
    return x**2 >= x

integers = range(-1000, 1001)
print("integers tested:", len(integers), "  counterexamples:", [x for x in integers if not claim(x)])

quarters = [Fraction(k, 4) for k in range(-8, 9)]
bad = [x for x in quarters if not claim(x)]
print("quarters tested from", quarters[0], "to", quarters[-1], ":", len(quarters))
print("counterexamples:", [str(x) for x in bad])
for x in bad:
    print("  x =", x, "  x**2 =", x**2, "  x**2 >= x:", claim(x))

x = Fraction(1, 2)
print("the lesson's counterexample: x =", x, " x**2 =", x**2, " is", x**2, ">=", x, "?", claim(x))
print("x**2 - x factored as x*(x - 1):", x * (x - 1), "(negative, so x**2 < x)")
```
<!-- out:010-06 -->
```text
integers tested: 2001   counterexamples: []
quarters tested from -2 to 2 : 17
counterexamples: ['1/4', '1/2', '3/4']
  x = 1/4   x**2 = 1/16   x**2 >= x: False
  x = 1/2   x**2 = 1/4   x**2 >= x: False
  x = 3/4   x**2 = 9/16   x**2 >= x: False
the lesson's counterexample: x = 1/2  x**2 = 1/4  is 1/4 >= 1/2 ? False
x**2 - x factored as x*(x - 1): -1/4 (negative, so x**2 < x)
```

- `from fractions import Fraction` gives exact fractions, so that 1/4 is exactly one quarter.
- `def claim(x): return x**2 >= x` is the predicate of the claim.
- `integers = range(-1000, 1001)` is 2,001 integers. `[x for x in integers if not claim(x)]` lists the ones where the claim fails. The list is empty.
- `quarters = [Fraction(k, 4) for k in range(-8, 9)]` is the 17 numbers from -2 to 2 in steps of one quarter.
- `bad = [x for x in quarters if not claim(x)]` lists the failures among them: 1/4, 1/2 and 3/4. The loop prints each with its square.
- The next lines print the lesson's counterexample in full: x = 1/2, x² = 1/4, and the comparison `1/4 >= 1/2` is `False`.
- The last line computes `x * (x - 1)` at x = 1/2: `-1/4`. This is the "different route" of Task 1, step 9.

What this run does and does not establish. The second search establishes that the real claim is false: it found three allowed inputs where the claim fails, and one would have been enough. The first search establishes that the claim holds for 2,001 particular integers. It does not prove the integer claim; Task 2 does. Notice also what the first search would have done to someone who believed that the claim was about real numbers and tested "a lot of inputs": 2,001 passes, no failure, and a false belief. The search looked only where the claim happens to be true. **A search can only find counterexamples in the place where it looks.**

The second snippet turns Task 3 into a function that checks a proposed counterexample.

<!-- run:010-07 -->
```python
def check_counterexample(x, hypothesis, conclusion):
    if not hypothesis(x):
        return "not a counterexample: the hypothesis is false at this input"
    if conclusion(x):
        return "not a counterexample: the conclusion is true at this input"
    return "valid counterexample: hypothesis true, conclusion false"

print("claim A: every positive real has a positive square")
for x in [0, -3, 2]:
    print("  x =", x, "->", check_counterexample(x, lambda t: t > 0, lambda t: t**2 > 0))

print("claim B: every real has a strictly positive square")
for x in [0, -3]:
    print("  x =", x, "->", check_counterexample(x, lambda t: True, lambda t: t**2 > 0))
```
<!-- out:010-07 -->
```text
claim A: every positive real has a positive square
  x = 0 -> not a counterexample: the hypothesis is false at this input
  x = -3 -> not a counterexample: the hypothesis is false at this input
  x = 2 -> not a counterexample: the conclusion is true at this input
claim B: every real has a strictly positive square
  x = 0 -> valid counterexample: hypothesis true, conclusion false
  x = -3 -> not a counterexample: the conclusion is true at this input
```

- `def check_counterexample(x, hypothesis, conclusion):` takes a candidate and two predicates. It tests the hypothesis first. If the hypothesis is false, the candidate is not an allowed input. If the hypothesis is true and the conclusion is also true, the candidate is one more example, not a counterexample. Only "hypothesis true, conclusion false" is a counterexample.
- `lambda t: t > 0` is a short way to write a function with no name: "the function that takes t and returns t > 0". `lambda t: True` is the hypothesis that is always satisfied.
- For claim A the candidates 0 and -3 are rejected because the hypothesis is false, and 2 is rejected because the conclusion is true.
- For claim B the candidate 0 is a valid counterexample, and -3 is not, because `(-3)**2 > 0` is true.

**Common mistake.** Offering a counterexample that does not satisfy the hypothesis. The run above shows the case: 0 is offered against "every positive real has a positive square", and the check answers "not a counterexample: the hypothesis is false at this input". How to notice: for every proposed counterexample, write two lines, "allowed because …" and "fails because …". If you cannot write the first line, you have refuted nothing. The repair: either find an input that is allowed, or notice that the claim you wanted to refute was a different claim (here claim B).

**Why a researcher cares.** A bug report and a failed replication are counterexamples, and they are judged by the same two questions. Does the failing case satisfy the conditions that the claim was made under? Does the output violate what was claimed? [Chapter 44, section 44.6](../../../tutorial/44_debugging_training_runs.md) describes debugging as shrinking a failing computation "until the smallest failing boundary remains": the smallest failing case is the most useful counterexample, because it has the fewest places where the cause can hide. The domain question matters as much in evaluation: a model that is right on every item of one benchmark has passed a search over that benchmark's inputs, and a claim about other inputs has not been tested by it.

## Contrapositive proof changes the route

An implication `P ⇒ Q` is equivalent to `¬Q ⇒ ¬P`. To prove “if an integer's square is even, the integer is even,” prove the contrapositive: if the integer is not even, its square is not even.

Every non-even integer is odd, so write `n = 2k + 1`. Then:

```text
n² = (2k + 1)² = 4k² + 4k + 1 = 2(2k² + 2k) + 1.
```

The square is odd, establishing the contrapositive and hence the original implication. We did not simply assume the original conclusion. We used the exhaustive even/odd classification and ordinary algebra.

The converse, “if n is even, n² is even,” is also true but needs its own argument: `n = 2k` gives `n² = 4k² = 2(2k²)`. Having proved both directions, we may say “n² is even if and only if n is even.”

### Step by step: proving "if not Q then not P" in place of "if P then Q"

**Say it aloud.**

- `P ⇒ Q` is equivalent to `¬Q ⇒ ¬P`: "P implies Q is equivalent to not Q implies not P." By meaning: "if Q always comes with P, then where Q is missing, P must be missing too."
- The claim: "for every integer n, if n² is even, then n is even." Its contrapositive: "for every integer n, if n is not even, then n² is not even", which is "if n is odd, then n² is odd".
- `n² = (2k + 1)² = 4k² + 4k + 1 = 2(2k² + 2k) + 1`: "n squared equals the quantity two k plus one, squared, which equals four k squared plus four k plus one, which equals two times the quantity two k squared plus two k, plus one."
- "n² is even if and only if n is even": both directions hold.
- How NOT to say it: do not call the contrapositive "the converse" or "the opposite". The converse of "if n² is even then n is even" is "if n is even then n² is even". It is a different claim that needs its own proof. Do not say "assume n is even" when proving "if n² is even then n is even" directly: that assumes the conclusion.

**How to think about it.**

1. *What is to be shown, in the original form?* n is even. *What may be assumed?* n is an integer and n² is even: `n² = 2m` for some integer m.
2. *Try a direct proof first. Where does this attempt stop?* From `n² = 2m` I want an integer witness for n. Taking a square root gives `n = √(2m)` or its negative, but neither expression immediately shows that n is twice an integer. A direct proof would need another idea. This attempt does not show that a direct proof is impossible.
3. *What does the contrapositive give me to start from?* "n is not even", which is "n is odd", which is `n = 2k + 1`. This is information about n itself. Squaring that expression gives a convenient route to an odd-integer witness for n², using the definitions and distributivity.
4. *The rule of thumb:* when the hypothesis is about a complicated thing (n²) and the conclusion about a simple thing (n), or when the conclusion contains a "not", write down the contrapositive and see whether it starts from something that you can unpack.
5. *What makes the method valid?* Lesson 009 showed with a truth table that `P ⇒ Q` and `¬Q ⇒ ¬P` have the same truth value in all four rows. So proving one proves the other.
6. *What is it NOT?* It is not a proof of the converse, and it does not assume the conclusion.

**By hand, every step.**

**Claim: for every integer n, if n² is even, then n is even.**

*Method:* proof by contrapositive. *New thing to show:* for every integer n, if n is not even, then n² is not even. *May assume (in the contrapositive):* n is an integer that is not even.

1. Write P: "n² is even" and Q: "n is even". The claim is `P ⇒ Q`. Its contrapositive is `¬Q ⇒ ¬P`: "if n is not even, then n² is not even." (Definition of the contrapositive.)
2. Let n be an arbitrary integer that is not even. (Start of a direct proof of the contrapositive.)
3. n is odd. (Every integer is exactly one of even or odd, from the first section. The words "at least one of" are used here: not even, so odd.)
4. There is an integer k with `n = 2k + 1`. (Definition of odd.)
5. `n² = (2k + 1)(2k + 1)`. (Definition of a square; substitute step 4.)
6. `(2k + 1)(2k + 1) = (2k + 1) × 2k + (2k + 1) × 1`. (Distributive law.)
7. `(2k + 1) × 2k = 4k² + 2k`. (Distributive law: `2k × 2k = 4k²` and `1 × 2k = 2k`.)
8. `(2k + 1) × 1 = 2k + 1`. (Multiplying by 1.)
9. `n² = 4k² + 2k + 2k + 1 = 4k² + 4k + 1`. (Put steps 6 to 8 together; `2k + 2k = 4k`.)
10. `4k² + 4k = 2(2k² + 2k)`. (Distributive law, right to left: `4k² = 2 × 2k²` and `4k = 2 × 2k`.)
11. `n² = 2(2k² + 2k) + 1`. (Substitute step 10 into step 9.)
12. `2k² + 2k` is an integer. (Products and sums of integers are integers.)
13. n² is odd. (Definition of odd, with witness `2k² + 2k`.)
14. n² is not even. (Every integer is exactly one of even or odd. The words "at most one of" are used here: odd, so not even.)
15. Steps 2 to 14 prove the contrapositive for an arbitrary n. An implication and its contrapositive are equivalent (lesson 009). So the original claim holds: if n² is even, then n is even.

Check with small numbers: n = 3 is odd, with k = 1; the witness is `2 × 1 + 2 × 1 = 4`, and `2 × 4 + 1 = 9 = 3²`, odd. n = -3 is odd, with k = -2; the witness is `2 × 4 + 2 × (-2) = 4`, and `2 × 4 + 1 = 9 = (-3)²`. In the other direction: n² = 36 is even, and n = 6 or n = -6, both even, as the claim says.

Where each fact is used: "n is an integer" in step 3 (the even-or-odd fact is about integers); "every integer is at least one of even or odd" in step 3; "at most one" in step 14. Test for a gap: drop "integer". Take `n = √2`. Then `n² = 2` is even, and n is not an even integer. So the claim is false for real numbers, and the proof breaks at step 3, as it should.

**The converse: for every integer n, if n is even, then n² is even.** This is a separate claim, and a direct proof works, because the hypothesis is about n itself.

1. Let n be an arbitrary even integer.
2. There is an integer k with `n = 2k`. (Definition of even.)
3. `n² = (2k)(2k) = 4k²`. (Substitute; multiply.)
4. `4k² = 2(2k²)`. (`4 = 2 × 2`.)
5. `2k²` is an integer. (Product of integers.)
6. So n² is even. (Definition of even, with witness `2k²`.)

**Both directions together.** The first proof gives "n² even ⇒ n even". The second gives "n even ⇒ n² even". Having both, we may write "n² is even if and only if n is even". An "if and only if" claim is two claims, and it needs two proofs.

**Picture.**

![Three rows of three boxes joined by arrows. Row one, direct proof: assume P; unpack definitions, use algebra and known results; conclude Q. Row two, contrapositive: assume not Q; the same middle box; conclude not P. Row three, contradiction: assume P and not Q; the same middle box; reach an impossible pair of statements.](../../figures/010_three_proof_methods.png)

Look first at the left column: it shows what you are allowed to assume at the start of each method. Then look at the right column: it shows where the chain of steps must end. The middle box is the same in every row: definitions, algebra and results proved earlier. The first row (blue, lined) is the direct proof of the previous section: start from P, end at Q. The second row (green, dotted) is this section: start from "not Q", end at "not P". For our claim that means start from "n is odd" and end at "n² is odd". The third row (orange, crossed) is the next section: assume P together with "not Q" and reach two statements that cannot both be true. Conclude: the three methods prove the same kind of claim. Choose the row whose starting box gives you something that you can unpack.

**In Python, line by line.** Plain Python for the test, SymPy for the algebra of steps 5 to 11.

<!-- run:010-08 -->
```python
import sympy

print(" n   n*n   n even?   n*n even?")
for n in range(-4, 5):
    print(f"{n:2}   {n * n:3}   {str(n % 2 == 0):7}   {n * n % 2 == 0}")

domain = range(-500, 501)
original = all((not ((n * n) % 2 == 0)) or n % 2 == 0 for n in domain)
contrapositive = all((not (n % 2 == 1)) or (n * n) % 2 == 1 for n in domain)
print("tested", len(domain), "integers")
print("original       (n*n even => n even):", original)
print("contrapositive (n odd => n*n odd):  ", contrapositive)

k = sympy.symbols("k", integer=True)
print("expand((2*k + 1)**2) =", sympy.expand((2 * k + 1) ** 2))
print("expand(2*(2*k**2 + 2*k) + 1) =", sympy.expand(2 * (2 * k**2 + 2 * k) + 1))
for n in [-3, 7]:
    kk = (n - 1) // 2
    print("n =", n, " k =", kk, " witness 2k^2 + 2k =", 2 * kk * kk + 2 * kk, " 2*witness + 1 =", 2 * (2 * kk * kk + 2 * kk) + 1, " n*n =", n * n)
```
<!-- out:010-08 -->
```text
 n   n*n   n even?   n*n even?
-4    16   True      True
-3     9   False     False
-2     4   True      True
-1     1   False     False
 0     0   True      True
 1     1   False     False
 2     4   True      True
 3     9   False     False
 4    16   True      True
tested 1001 integers
original       (n*n even => n even): True
contrapositive (n odd => n*n odd):   True
expand((2*k + 1)**2) = 4*k**2 + 4*k + 1
expand(2*(2*k**2 + 2*k) + 1) = 4*k**2 + 4*k + 1
n = -3  k = -2  witness 2k^2 + 2k = 4  2*witness + 1 = 9  n*n = 9
n = 7  k = 3  witness 2k^2 + 2k = 24  2*witness + 1 = 49  n*n = 49
```

- The first loop prints, for n from -4 to 4, the square and two truth values: "n even?" and "n*n even?". In every row the two are equal: this is the "if and only if" on nine numbers.
- `domain = range(-500, 501)` is 1,001 integers.
- `original = all((not ((n * n) % 2 == 0)) or n % 2 == 0 for n in domain)` tests the implication "n² even ⇒ n even" for each n. It uses the form `(not P) or Q`, which lesson 009 showed is the implication.
- `contrapositive = all((not (n % 2 == 1)) or (n * n) % 2 == 1 for n in domain)` tests "n odd ⇒ n² odd" in the same way.
- `%` is evaluated before `==`, and the comparison before `not`. The added parentheses make that order visible: first ask whether the square has remainder zero, then negate that answer. Say "not: the square is even", not "square the negation of n".
- Both print `True`.
- `k = sympy.symbols("k", integer=True)` creates the symbol k. `sympy.expand((2 * k + 1) ** 2)` multiplies out the square: `4*k**2 + 4*k + 1`, which is step 9. The next line expands the target form of step 11 and gets the same formula.
- The last loop shows the witness `2k² + 2k` for n = -3 and n = 7: it is 4 and 24, and `2 × 4 + 1 = 9`, `2 × 24 + 1 = 49`.

What this run does and does not establish. The two `True` lines cover 1,001 integers. The SymPy lines establish the algebra of steps 5 to 11 for every k. The logic of the method (that proving the contrapositive proves the claim) is not something that this run tests; it rests on the truth table of lesson 009, which was checked in all four rows.

**Common mistake.** Proving the converse and believing that the original claim is proved. A student asked to prove "if n² is even then n is even" writes: "Let n = 2k. Then n² = 4k² = 2(2k²), which is even. Done." Every line is correct, and it proves "if n is even then n² is even", the converse. Lesson 009 ran the truth table: an implication and its converse differ in two of the four rows. How to notice: look at the first line of the proof. A direct proof of `P ⇒ Q` must begin by assuming P. A contrapositive proof must begin by assuming "not Q". A proof that begins by assuming Q proves something else. For this pair of claims both directions happen to be true, so no test on numbers would show the mistake. Only reading the structure of the proof finds it.

**Why a researcher cares.** Contrapositive thinking is how a negative result is used, but the hypothesis must include every condition the check needs. A gradient describes how an output changes as its inputs change; a backward pass computes it. A numerical gradient check compares that computation with an approximation made from nearby inputs. The relevant implication is: "If the backward pass and checking code are correct, the function has a derivative (a local rate of change) at the tested input, and the approximation and rounding errors are within the check's tolerance, then the check passes." A tolerance is the allowed difference between the two results. The contrapositive says that a failure means at least one of those conditions fails. It does not identify an incorrect backward pass by itself. A pass does not establish the converse either. [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md) explains these conditions and shows why an entry whose true gradient is zero can look wrong for a reason that is not a bug. The check itself is `gradient_check_all` at [code/09_transformer_numpy_backprop.py line 499](../../../code/09_transformer_numpy_backprop.py); it compares the two gradients at the entries it visits, for one seed and one small shape. A pass is evidence about those cases. It is not a proof of correctness for every input.

## Contradiction makes an impossible consequence explicit

In a **proof by contradiction**, assume the claim's negation together with the original assumptions, derive an impossibility, and conclude the negation cannot hold. Clearly name the contradiction; “that looks wrong” is not a proof.

Here is the promised proof that `√2` is irrational. Assume it is rational. Write `√2 = a/b` for positive integers a and b, with the fraction reduced to lowest terms. Squaring gives `a² = 2b²`, so a² is even. The preceding theorem implies a is even: `a = 2k` for some integer k. Substitute:

```text
4k² = 2b², so b² = 2k².
```

Thus b², and therefore b, is even too. Both numerator and denominator share factor two, contradicting the choice of a reduced fraction. The assumption of rationality is false.

The reduced-fraction assumption is justified: any rational number can have common integer factors removed. The argument does not say “a long decimal must be irrational.” Rational fractions such as one third also have infinitely many decimal digits. Approximation cannot replace this contradiction.

### Step by step: the proof that √2 is irrational, with every hypothesis marked

**Say it aloud.**

- "√2 is irrational": by meaning, "no fraction of integers, when squared, gives exactly two." With quantifiers: there do not exist integers a and b, with b not zero, such that `(a/b)² = 2`.
- "Assume, for contradiction, that √2 is rational": by meaning, "I take the opposite of what I want to prove as a temporary assumption. I will show that it leads to something impossible. Then I will discard it."
- `√2 = a/b`: "root two equals a over b." `a² = 2b²`: "a squared equals two b squared." `4k² = 2b²`: "four k squared equals two b squared." `b² = 2k²`: "b squared equals two k squared."
- "In lowest terms" or "reduced": "a and b have no common factor greater than one."
- "A contradiction": two statements that cannot both be true, here "a and b have no common factor greater than one" and "2 divides both a and b".
- How NOT to say it: do not say "√2 is irrational because its decimal goes on for ever". One third has a decimal that goes on for ever (0.333…) and is rational. Do not say "that looks impossible, so it is a contradiction". A contradiction is a named pair of statements, each of which has been derived.

**How to think about it.**

1. *What is to be shown?* A "there does not exist" statement: no pair of integers works. A direct proof would have to say something about every pair (a, b) with nothing to unpack: "not rational" gives no equation.
2. *Which method, and why?* Contradiction. The opposite of the claim, "√2 is rational", gives an equation `√2 = a/b` that I can work with. When the claim is a negative ("is not", "there is no"), assuming the positive gives you an object to compute with. That is the main reason to choose contradiction.
3. *What may be assumed?* During the proof: that √2 = a/b with a and b positive integers and the fraction in lowest terms. The first part is the temporary assumption. The second part is a free choice that I am allowed to make, and I must say why it is allowed.
4. *Where must the chain end?* At two derived statements that cannot both hold. I should be able to point at both.
5. *What earlier result do I need?* The theorem of the previous section: if n² is even, then n is even. It is used twice.
6. *What would break it?* Forgetting "lowest terms". Without it the final statement "a and b are both even" contradicts nothing.
7. *What is it NOT?* It is not a decimal approximation of √2. No finite list of approximate digits replaces the argument; symbolic software can help carry out an argument.

**By hand, every step.**

**Claim: √2 is irrational.** Here √2 is the positive real number whose square is 2 (lesson 006).

*Method:* proof by contradiction. *Temporary assumption:* √2 is rational. *Goal:* derive two statements that cannot both be true.

1. Assume, for contradiction, that √2 is rational. (The negation of the claim.)
2. Then `√2 = a/b` for some integers a and b with b ≠ 0. (Definition of rational, lesson 009.)
3. We may take a and b positive. (If a were zero, a/b would be zero because b ≠ 0, contradicting √2 > 0. Thus a and b are both nonzero. Their quotient is positive, so a and b have the same sign. If both are negative, replace them by -a and -b; the fraction does not change.)
4. We may take the fraction in lowest terms: a and b have no common factor greater than 1. (Any fraction can be reduced by dividing numerator and denominator by their common factors, lesson 004, and the value does not change. So among all the ways to write √2 as a fraction, we choose a reduced one. Call this statement **(L)**.)
5. Square both sides of step 2: `2 = (a/b)²`. (√2 squared is 2, by the definition of √2. Equal numbers have equal squares.)
6. `(a/b)² = a²/b²`. (To square a fraction, square the numerator and the denominator.)
7. `2 = a²/b²`, and multiplying both sides by b² gives `2b² = a²`. (Multiplying both sides by the same number preserves equality, even if that number is zero. Here b ≠ 0 gives b² ≠ 0: this makes a²/b² defined and allows `(a²/b²) × b² = a²`.)
8. a² is even. (Definition of even, with witness b², which is an integer because b is.)
9. a is even. (The theorem of the previous section: if n² is even, then n is even. First use.)
10. There is an integer k with `a = 2k`. (Definition of even.)
11. Substitute into step 7: `2b² = (2k)² = 4k²`. (`(2k)(2k) = 4k²`.)
12. Divide both sides by 2: `b² = 2k²`. (2 is a nonzero number, so dividing both sides by it keeps the equation true.)
13. b² is even. (Definition of even, with witness k², an integer.)
14. b is even. (The same theorem. Second use.)
15. 2 divides a (step 9) and 2 divides b (step 14). So a and b have the common factor 2, which is greater than 1. Call this statement **(E)**.
16. (L) says that a and b have no common factor greater than 1. (E) says that they have one. Both were derived from the assumption in step 1. They cannot both be true. This is the contradiction.
17. So the assumption in step 1 is false: √2 is not rational. That is the claim.

Where each ingredient is used: the temporary assumption in step 2; "b ≠ 0" in steps 2, 3, 6 and 7 (the quotient is defined, its sign can be read, and its denominator can be canceled); "integers" in step 4 (reducing integer fractions), steps 8 and 13 (integer witnesses), and steps 9 and 14 (the even-square theorem applies only to integers a and b). Step 10 also uses the integer witness supplied by evenness. The earlier theorem is used in steps 9 and 14. "Lowest terms" supplies statement (L) in step 4 and is used for the contradiction in step 16.

Test the proof for a gap, first way: remove an ingredient. Remove step 4 (lowest terms). Then step 15 still follows, but there is no (L) for it to contradict: a fraction such as 2/4 has an even numerator and an even denominator with no contradiction. The proof stops at step 15 with nothing impossible. So step 4 is necessary, and step 4 needs its justification: reducing a fraction is always possible.

Test the proof for a gap, second way: run the same proof on a claim that is false, and check that it breaks. This is one of the best tests of any proof. Try to "prove" that √4 is irrational. Assume `√4 = a/b` in lowest terms. Step 7 becomes `4b² = a²`. Write `a² = 4b² = 2(2b²)`. Since b is an integer, 2b² is an integer witness, so a² is even. The integer-only theorem gives a even, hence a = 2k for an integer k. Step 11 becomes `4b² = 4k²`. Divide both sides by 4, not by the 2 used in the √2 proof, to obtain `b² = k²`. Now step 13 fails: `b² = k²` does not say that b² is even. The chain stops, and no contradiction appears. That is correct, because √4 = 2/1 is rational. The proof for √2 works because a factor 2 is left over in step 12, and the test shows where that factor matters. A proof that would go through unchanged for a false claim has a gap.

**In Python, line by line.** Plain Python: `math.isqrt` (the integer square root), `math.gcd` (the greatest common divisor) and exact fractions. The snippet searches for a fraction whose square is exactly 2.

<!-- run:010-09 -->
```python
from fractions import Fraction
from math import gcd, isqrt

limit = 2000
exact = []
for b in range(1, limit + 1):
    a = isqrt(2 * b * b)
    for candidate in (a, a + 1):
        gap = candidate * candidate - 2 * b * b
        if gap == 0:
            exact.append((candidate, b))
print("denominators tested: 1 to", limit)
print("fractions a/b with a*a == 2*b*b:", exact)

near = []
for b in range(1, 100):
    a = isqrt(2 * b * b)
    for candidate in (a, a + 1):
        if abs(candidate * candidate - 2 * b * b) == 1:
            near.append(f"{candidate}/{b}")
print("near misses with a*a - 2*b*b equal to 1 or -1, b < 100:", near)
print("17/12 squared:", Fraction(17, 12) ** 2, "  99/70 squared:", Fraction(99, 70) ** 2)

both_even = 0
reduced = 0
for a in range(1, 61):
    for b in range(1, 61):
        if gcd(a, b) == 1:
            reduced += 1
            if a % 2 == 0 and b % 2 == 0:
                both_even += 1
print("reduced fractions a/b with a, b <= 60:", reduced, "  with a and b both even:", both_even)
print("Fraction(6, 4) is stored as", Fraction(6, 4))
```
<!-- out:010-09 -->
```text
denominators tested: 1 to 2000
fractions a/b with a*a == 2*b*b: []
near misses with a*a - 2*b*b equal to 1 or -1, b < 100: ['1/1', '3/2', '7/5', '17/12', '41/29', '99/70']
17/12 squared: 289/144   99/70 squared: 9801/4900
reduced fractions a/b with a, b <= 60: 2203   with a and b both even: 0
Fraction(6, 4) is stored as 3/2
```

- `from math import gcd, isqrt` loads two functions. `isqrt(n)` is the largest integer whose square is at most n. `gcd(a, b)` is the largest positive integer that divides both a and b.
- `limit = 2000` sets the largest denominator to try.
- `for b in range(1, limit + 1):` tries each denominator. If `a² = 2b²` for a positive integer a, then a is the integer square root of `2b²`. So only `a = isqrt(2 * b * b)` can work; the loop also tries `a + 1` to be safe.
- `gap = candidate * candidate - 2 * b * b` is `a² - 2b²`, an integer. If it were 0, the pair would be stored in `exact`.
- The printed list `exact` is empty: no denominator from 1 to 2000 gives a fraction whose square is 2.
- The second loop collects the "near misses" with denominator below 100, where `a² - 2b²` is 1 or -1. They are 1/1, 3/2, 7/5, 17/12, 41/29 and 99/70.
- `Fraction(17, 12) ** 2` is `289/144`. Two would be `288/144`. The numerator is off by one. `Fraction(99, 70) ** 2` is `9801/4900`; two would be `9800/4900`. These fractions come very close and are never exact.
- The last loop counts the reduced fractions a/b with a and b up to 60 (those with `gcd(a, b) == 1`): 2,203 of them. It counts how many have a and b both even: 0. This is statement (L) against statement (E), tested: a reduced fraction never has two even parts.
- `Fraction(6, 4)` is stored as `3/2`: Python reduces every fraction, which is step 4 of the proof done by the machine.

What this run does and does not establish. It establishes that no fraction with a denominator from 1 to 2000 has square exactly 2. For those denominators the search is complete, because for each b only one numerator could work. It says nothing about the denominator 2001, or about any larger one. The near misses show why a search could never settle the question: the fractions get closer and closer, and a person watching them might expect the next one to hit. The proof covers every denominator at once, in 17 steps. **This is the difference between evidence and proof: the search grows with the number of cases, and the proof does not depend on it.**

**Common mistake.** Deciding irrationality from a decimal expansion or from a floating-point calculation.

<!-- run:010-10 -->
```python
from fractions import Fraction

root = 2 ** 0.5
print("the float:", root)
print("the float squared:", root * root)
print("float squared == 2:", root * root == 2)
as_fraction = Fraction(root)
print("the float is exactly the fraction", as_fraction)
print("that fraction squared equals 2:", as_fraction ** 2 == 2)
print("1/3 as a float:", 1 / 3)
print("digits shown for 1/3:", len(str(1 / 3)) - 2, "  digits shown for the root:", len(str(root)) - 2)
```
<!-- out:010-10 -->
```text
the float: 1.4142135623730951
the float squared: 2.0000000000000004
float squared == 2: False
the float is exactly the fraction 6369051672525773/4503599627370496
that fraction squared equals 2: False
1/3 as a float: 0.1234567890053333
digits shown for 1/3: 16   digits shown for the root: 16
```

- `root = 2 ** 0.5` computes the square root of 2 as a **float**. A float is Python's built-in type for numbers with a fractional part; it stores a fixed, finite number of binary digits.
- The float prints as `1.4142135623730951`. Its square is `2.0000000000000004`, and `root * root == 2` is `False`. The machine's value is not the square root of 2. It is a nearby number.
- `Fraction(root)` converts the float to the exact fraction that it stores: `6369051672525773/4503599627370496`. So the float is a rational number. Every finite float is. Its square is not 2, which agrees with the theorem: no fraction has square 2.
- `1 / 3` prints as `0.1234567890053333`: sixteen digits after the point. The root also shows sixteen digits after the point. Nothing in the printed digits tells the rational number one third from an irrational number.

So a finite decimal display or a finite floating-point approximation alone cannot establish irrationality: every finite float is a fraction, whether it approximates a rational or an irrational number. Symbolic calculation is different. SymPy can represent √2 exactly and apply mathematical rules to it; it is not restricted to storing rational numbers. How to notice the mistake: ask "what would this evidence look like for 1/3?" If it would look the same, the evidence does not separate the two cases. The repair: irrationality is a "there is no fraction" claim, and such a claim needs a proof that covers all fractions.

**Why a researcher cares.** The method "assume the opposite and derive an impossibility" is the standard way to prove that something cannot be done, and research needs such results as much as it needs constructions. The main course states this proof in the same form: [Math Foundations 1, unit 12 "Contradiction and induction"](../../../tutorial/00_math_foundations_1_numbers_algebra_functions.md) gives the √2 argument as its worked example. The second gap test above, "run your argument on a case where the conclusion is known to be false", is a research habit with a direct counterpart in experiments: a detector for contaminated test data must be run on data that is known to be contaminated, or a result of "nothing found" cannot be told from a detector that does not work. [Chapter 42, section 42.4](../../../tutorial/42_evaluation.md) asks for exactly that: "Include a known-overlap positive control so zero matches is not confused with broken code."

## Induction covers an unbounded sequence of cases

Mathematical **induction** proves a statement `P(n)` for every integer `n ≥ n₀`, where n₀ is the starting integer. It has two required parts:

1. A **base case** establishes `P(n₀)`.
2. An **inductive step** proves that for an arbitrary integer `k ≥ n₀`, assuming `P(k)` implies `P(k+1)`.

The assumption `P(k)` within that step is the **induction hypothesis**. It is conditional reasoning about arbitrary k, not permission to assume the theorem for all n. The base and step together propagate truth through every finite number of increments from the start. Without the base, you have a chain with no established first link. Without the step for arbitrary k, you have only a list of cases.

Define `S_n = 1 + 2 + ... + n` for positive integers n. A **sequence** is an indexed family of values; the subscript n names its position. The compact notation `Σ_{i=1}^n i` means add i for every integer i from one through n. Claim:

```text
S_n = n(n+1)/2 for every positive integer n.
```

Base `n = 1`: both sides equal one. For the step, suppose `S_k = k(k+1)/2`. By the definition of the sum,

```text
S_(k+1) = S_k + (k+1)
        = k(k+1)/2 + 2(k+1)/2
        = (k+1)(k+2)/2.
```

This is the claimed formula with n replaced by k+1. The proof covers all positive integers. We divided by two, a known nonzero constant, not by an expression that might vanish.

The formula also has a useful pairing interpretation. Write the same sum forward and backward, then add corresponding entries: each pair totals n+1 and there are n pairs. Thus `2S_n = n(n+1)`. This is a second proof for any positive integer n; induction is one method, not a requirement for every sequence identity.

### Step by step: the two parts of an induction proof, and the same sum proved a second way

**Say it aloud.**

- `P(n)`: "P of n." By meaning: "the statement about the integer n." For each n it is one statement, true or false.
- `S_n = 1 + 2 + ... + n`: "S sub n equals one plus two plus dot dot dot plus n." By meaning: "the sum of the first n positive integers."
- `Σ_{i=1}^n i`: "the sum from i equals one to n of i." By meaning: "let i run through 1, 2, …, n and add up the values of i." The letter i is a placeholder; after the sum is formed it has no value.
- `S_n = n(n+1)/2`: "S sub n equals n times the quantity n plus one, all over two."
- "Base case": the first statement, `P(n₀)`, proved by itself. "Inductive step": the proof that, for an arbitrary integer k ≥ n₀, `P(k)` implies `P(k+1)`. "Induction hypothesis": the assumption `P(k)` inside the step.
- `S_(k+1) = S_k + (k+1)`: "S sub the quantity k plus one equals S sub k, plus the quantity k plus one." By meaning: "the sum of the first k + 1 numbers is the sum of the first k numbers plus the next number." The whole quantity k + 1 is the subscript on the left. It is not `S_k + 1`: at k = 3, `S_4 = 10`, while `S_3 + 1 = 7`.
- How NOT to say it: do not say "assume the formula is true" in the inductive step. Say "assume the formula holds for this one k". Assuming it for all n would assume the theorem. Do not say "and so on" in place of the step: "it works for 1, 2 and 3, and so on" is a list of three cases and a hope.

**How to think about it.**

1. *What kind of claim is this?* A "for every integer n ≥ n₀" claim: infinitely many statements P(n₀), P(n₀ + 1), P(n₀ + 2), …. No finite check covers them.
2. *Why induction?* The statements are in a row, and each has a next one. If I can show the first, and show that each one forces the next, then every one is reached. Choose induction when P(k+1) can be built from P(k) by one small change. For a sum that is always so: the next sum is the previous sum plus one term.
3. *What exactly do I prove in the step?* An implication: "if P(k), then P(k+1)", for an arbitrary integer k ≥ n₀. I may assume P(k); I need to establish P(k+1) under that assumption. Proving P(k+1) outright also establishes the implication.
4. *What may be assumed in the step?* That k is an integer with k ≥ n₀, and that P(k) holds for that one k.
5. *How do I check the step?* It must establish `P(k) ⇒ P(k+1)` for every allowed k. Any use of P(k) must be justified, but using it is not required. For example, let P(n) be `n² ≥ 0` for integers n ≥ 0. The base is `0² = 0 ≥ 0`. For any integer k ≥ 0, `(k + 1)² ≥ 0` because a real square is nonnegative. This proves the next case without using P(k), so the induction is valid. A direct proof that every real square is nonnegative makes induction unnecessary here.
6. *What would break it?* A missing base case (a chain of implications with no true starting statement). A step that fails for some k (a broken link). A step that proves the wrong target (not exactly P(k+1)).
7. *What is the smallest example?* Unrolling: P(1) is the base. The step with k = 1 gives P(2). The step with k = 2 gives P(3). The step with k = 3 gives P(4). To reach P(100) the step is used 99 times, and it is the same proved implication each time.

**By hand, every step.**

**Claim: for every positive integer n, `S_n = n(n+1)/2`, where `S_n = 1 + 2 + … + n`.**

Let P(n) be the statement `S_n = n(n+1)/2`. *Method:* induction on n, starting at n₀ = 1.

*Base case: P(1).*

1. Left side: `S_1 = 1`. (The sum of the first one positive integer.)
2. Right side: `1 × (1 + 1)/2 = 1 × 2/2 = 2/2 = 1`. (Arithmetic.)
3. Both sides equal 1. So P(1) holds.

*Inductive step: for an arbitrary integer k ≥ 1, P(k) implies P(k+1).*

*To show:* `S_(k+1) = (k+1)(k+2)/2`. (This is P(k+1): the formula `n(n+1)/2` with n replaced by k + 1, and `(k + 1) + 1 = k + 2`. Write the target down before starting, so that you know where to stop.) *May assume:* k is an integer, k ≥ 1, and `S_k = k(k+1)/2` (the induction hypothesis).

4. Let k be an arbitrary integer with k ≥ 1, and assume `S_k = k(k+1)/2`. (Induction hypothesis.)
5. `S_(k+1) = S_k + (k+1)`. (Definition of the sum: the first k + 1 terms are the first k terms and then the term k + 1.)
6. `S_(k+1) = k(k+1)/2 + (k+1)`. (Replace `S_k` using the induction hypothesis. This is the one place where it is used.)
7. `k + 1 = 2(k+1)/2`. (Multiply and divide by 2. The number 2 is a nonzero constant, so this is allowed.)
8. `S_(k+1) = k(k+1)/2 + 2(k+1)/2`. (Substitute step 7.)
9. `S_(k+1) = [k(k+1) + 2(k+1)]/2`. (Add two fractions with the same denominator.)
10. `k(k+1) + 2(k+1) = (k+1)(k+2)`. (Distributive law, right to left: the common factor `k + 1` is taken out, and what remains is `k + 2`.)
11. `S_(k+1) = (k+1)(k+2)/2`. (Substitute step 10 into step 9.)
12. This is the target, P(k+1). So P(k) implies P(k+1).

*Conclusion.*

13. P(1) holds (steps 1 to 3), and for every k ≥ 1, P(k) implies P(k+1) (steps 4 to 12). By induction, P(n) holds for every positive integer n.

Check with small numbers, a different route: take k = 3. `S_3 = 1 + 2 + 3 = 6`, and the formula gives `3 × 4/2 = 6`. Then `S_4 = 6 + 4 = 10` (step 5), and the target formula gives `4 × 5/2 = 10`. The step, run on k = 3, turns a true P(3) into a true P(4).

Test the proof for a gap. (a) Is the substitution in step 6 justified? Yes, it uses the assumed formula for this k. (b) Does the step work for every k ≥ 1, including the smallest, k = 1? Run it: `S_2 = S_1 + 2 = 1 + 2 = 3`, and `2 × 3/2 = 3`. Yes. No step divided by anything that could be zero or used anything that fails for small k. (c) Is the target exactly P(k+1)? Yes: n(n+1)/2 at n = k + 1. (d) Is the base case the same n₀ at which the step starts? Yes, both are 1.

**The same claim, proved without induction: pairing.**

1. Write the sum forward: `S_n = 1 + 2 + 3 + … + n`.
2. Write the same sum backward: `S_n = n + (n-1) + (n-2) + … + 1`. (The order of terms in a sum can be changed.)
3. Add the two lines, term under term. The first pair is `1 + n`. The second is `2 + (n - 1) = n + 1`. The third is `3 + (n - 2) = n + 1`. In the backward list, position 1 holds n. Each move to the next position subtracts 1. Reaching position i takes i - 1 moves, so its entry is `n - (i - 1) = n - i + 1 = n + 1 - i`. For i = 1, 2 and 3 this gives n, n - 1 and n - 2, as above. The forward entry is i, so the pair is `i + (n + 1 - i) = n + 1`. (The i cancels.)
4. There are n positions, so there are n pairs, each equal to n + 1. Their total is `n(n + 1)`.
5. The left sides add to `S_n + S_n = 2S_n`. So `2S_n = n(n + 1)`.
6. Divide both sides by 2: `S_n = n(n + 1)/2`.
7. With n = 6: the pairs are `1 + 6`, `2 + 5`, `3 + 4`, `4 + 3`, `5 + 2`, `6 + 1`, each equal to 7. Six pairs of 7 give 42, and `42/2 = 21 = 1 + 2 + 3 + 4 + 5 + 6`.

Two proofs of one theorem are worth having. Induction shows that the formula is right, once you have the formula. Pairing shows where the formula comes from.

**Picture.**

![Three rows of six boxes labelled P(1) to P(5) and a box with dots. In the top row every box is shaded and marked proved, with arrows between neighbours. In the middle row the arrows are present but every box is dotted and marked unknown. In the bottom row only P(1) is shaded and question marks replace the arrows.](../../figures/010_induction_chain.png)

Look first at the top row. Each box is one statement P(n). A shaded box marked "proved" is established; a dotted box marked "unknown" is not. Each arrow is the inductive step, one implication `P(k) ⇒ P(k+1)` that was proved once for an arbitrary integer k ≥ 1 in this picture. In the top row the base case P(1) is established and every arrow is present, so every box is reached. In the middle row every arrow is present but P(1) was never established: an arrow passes truth along only when it starts at a true statement, so nothing is established. In the bottom row P(1) is established but there are question marks where the arrows should be: nothing carries the truth to P(2). Conclude: both parts are required, and neither part alone establishes even P(2).

![A rectangle of square tiles, six rows by seven columns. In row i the first i tiles are lined and the remaining tiles are dotted. Row labels on the left count one to six, labels on the right count six down to one, and each row is annotated with a sum equal to seven.](../../figures/010_sum_pairing_rectangle.png)

Look first at the lined (blue) tiles: row 1 has one, row 2 has two, down to row 6 with six. Together they are the sum 1 + 2 + … + 6, a staircase. The dotted (orange) tiles are a second copy of the same staircase, turned upside down: 6 in the first row, down to 1 in the last. Each row holds one piece of each staircase, and every row has 7 tiles, which is n + 1. There are 6 rows, which is n. So the two staircases together are a 6 by 7 rectangle with 42 tiles, and one staircase is half of it, 21. This is the pairing proof as a picture.

**In Python, line by line.** Plain Python for the sums, SymPy for the algebra of the inductive step.

<!-- run:010-11 -->
```python
import sympy

total = 0
print(" n   S_n by adding   n(n+1)/2   equal")
for n in range(1, 9):
    total = total + n
    formula = n * (n + 1) // 2
    print(f"{n:2}   {total:13}   {formula:8}   {total == formula}")

k = sympy.symbols("k", positive=True, integer=True)
assumed = k * (k + 1) / 2
next_sum = assumed + (k + 1)
claimed = (k + 1) * (k + 2) / 2
print("S_k + (k + 1), expanded:  ", sympy.expand(next_sum))
print("(k + 1)(k + 2)/2, expanded:", sympy.expand(claimed))
print("difference:", sympy.simplify(next_sum - claimed))
print("factor(S_k + (k + 1)) =", sympy.factor(next_sum))

n = 6
forward = list(range(1, n + 1))
backward = forward[::-1]
pair_sums = [f + b for f, b in zip(forward, backward)]
print("forward: ", forward)
print("backward:", backward)
print("pair sums:", pair_sums, "->", n, "pairs of", n + 1, "=", n * (n + 1), "= 2 * S_n, so S_n =", n * (n + 1) // 2)
```
<!-- out:010-11 -->
```text
 n   S_n by adding   n(n+1)/2   equal
 1               1          1   True
 2               3          3   True
 3               6          6   True
 4              10         10   True
 5              15         15   True
 6              21         21   True
 7              28         28   True
 8              36         36   True
S_k + (k + 1), expanded:   k**2/2 + 3*k/2 + 1
(k + 1)(k + 2)/2, expanded: k**2/2 + 3*k/2 + 1
difference: 0
factor(S_k + (k + 1)) = (k + 1)*(k + 2)/2
forward:  [1, 2, 3, 4, 5, 6]
backward: [6, 5, 4, 3, 2, 1]
pair sums: [7, 7, 7, 7, 7, 7] -> 6 pairs of 7 = 42 = 2 * S_n, so S_n = 21
```

- `total = 0` starts a running sum. Inside the loop, `total = total + n` adds the next term. This line is step 5 of the proof, `S_(k+1) = S_k + (k+1)`, as code: the new sum is the old sum plus the next number.
- `formula = n * (n + 1) // 2` is the claimed formula. `//` is floor division; it is exact here because `n * (n + 1)` is even.
- The table shows `S_n` computed by adding and by the formula, for n = 1 to 8, and they are equal in every row.
- `k = sympy.symbols("k", positive=True, integer=True)` creates the symbol k for a positive integer.
- `assumed = k * (k + 1) / 2` is the induction hypothesis as a formula. `next_sum = assumed + (k + 1)` is step 6. `claimed = (k + 1) * (k + 2) / 2` is the target.
- `sympy.expand` multiplies both out, and both print `k**2/2 + 3*k/2 + 1`. `sympy.simplify(next_sum - claimed)` is `0`: steps 6 to 11 are correct algebra for every k.
- `sympy.factor(next_sum)` prints `(k + 1)*(k + 2)/2`: SymPy finds the factored form of step 11 by itself.
- `forward = list(range(1, n + 1))` is the list 1 to 6. `backward = forward[::-1]` is the same list reversed; `[::-1]` reads a list from the end to the start.
- `zip(forward, backward)` pairs the entries position by position, and `[f + b for f, b in zip(forward, backward)]` adds each pair. Every pair sum is 7.

What this run does and does not establish. The table establishes the formula for n = 1 to 8. The SymPy lines establish the algebra of the inductive step for every k. Together with the base case (the first row of the table) they contain every part of the induction proof. What makes them a proof is the principle of induction that connects them, and that principle is reasoning, not computation. The table alone, however long, would be a list of cases.

**Common mistake.** Giving only one of the two parts. The first half of the next snippet has a valid step and no base case. The second half has many true cases and no step.

<!-- run:010-12 -->
```python
import sympy

k = sympy.symbols("k", positive=True, integer=True)

def wrong_formula(n):
    return n * (n + 1) / 2 + 1

step = sympy.simplify(wrong_formula(k) + (k + 1) - wrong_formula(k + 1))
print("wrong claim S_n = n(n+1)/2 + 1")
print("  inductive step: (claimed S_k) + (k + 1) - (claimed S_(k+1)) =", step, "-> the step is valid")
print("  base case n = 1: true sum", 1, " claimed", 1 * 2 // 2 + 1, "-> the base case fails")
print("  true sums for n = 1..6:   ", [sum(range(1, n + 1)) for n in range(1, 7)])
print("  claimed values for n = 1..6:", [n * (n + 1) // 2 + 1 for n in range(1, 7)])

def is_prime(m):
    if m < 2:
        return False
    d = 2
    while d * d <= m:
        if m % d == 0:
            return False
        d += 1
    return True

print("claim: n*n + n + 41 is prime for every natural number n")
results = [is_prime(n * n + n + 41) for n in range(0, 45)]
first_failure = results.index(False)
print("  n = 0..44 tested; number of successes before the first failure:", first_failure)
m = first_failure ** 2 + first_failure + 41
print("  first failure at n =", first_failure, ": value", m, "=", 41, "*", m // 41)
print("  failures for n < 45:", [n for n in range(45) if not results[n]])
small = [n * n - n + 11 for n in range(-3, 12)]
print("claim: n*n - n + 11 is prime; values for n = -3..11:", small)
print("  first failure for n >= 0:", next(n for n in range(0, 50) if not is_prime(n * n - n + 11)), "(121 = 11 * 11)")
```
<!-- out:010-12 -->
```text
wrong claim S_n = n(n+1)/2 + 1
  inductive step: (claimed S_k) + (k + 1) - (claimed S_(k+1)) = 0 -> the step is valid
  base case n = 1: true sum 1  claimed 2 -> the base case fails
  true sums for n = 1..6:    [1, 3, 6, 10, 15, 21]
  claimed values for n = 1..6: [2, 4, 7, 11, 16, 22]
claim: n*n + n + 41 is prime for every natural number n
  n = 0..44 tested; number of successes before the first failure: 40
  first failure at n = 40 : value 1681 = 41 * 41
  failures for n < 45: [40, 41, 44]
claim: n*n - n + 11 is prime; values for n = -3..11: [23, 17, 13, 11, 11, 13, 17, 23, 31, 41, 53, 67, 83, 101, 121]
  first failure for n >= 0: 11 (121 = 11 * 11)
```

- `wrong_formula(n)` is the false claim `S_n = n(n+1)/2 + 1`.
- `step` computes, with symbols, "(claimed S_k) + (k + 1) minus (claimed S_(k+1))". It is `0`. So if the wrong formula held for k, it would hold for k + 1: the inductive step is valid for a false claim.
- The base case fails: the true sum for n = 1 is 1 and the claim gives 2. The two printed lists show the result: the claim is wrong for every n, by exactly 1. A valid step carries truth forward from a true hypothesis. When its hypothesis is false, the implication gives no conclusion about the next case. In this example every claimed formula is false because it exceeds the true sum by 1. Without a true base case it establishes nothing.
- `def is_prime(m):` takes an integer m. It returns `False` for m < 2, because a prime must be greater than 1. Otherwise it starts at d = 2 and tries every integer candidate divisor d with `d * d <= m`. `while d * d <= m:` repeats its indented lines while that condition is true. If d divides m, the function returns `False`. `d += 1` is short for `d = d + 1`: try the next candidate. Reaching `return True` is justified by this argument:
  1. If an integer m ≥ 2 is not prime, it has a factorization `m = ab` with integers a and b both at least 2. Put the smaller factor first, so `2 ≤ a ≤ b`.
  2. Multiply `a ≤ b` by the positive number a: `a² ≤ ab`.
  3. Substitute `ab = m`: `a² ≤ m`. So at least one divisor that disproves primality satisfies the loop's bound.
  4. The loop tries every integer from 2 through that bound. If none divides m, the factor pair in step 1 cannot exist, so m is prime.
  5. The bound must include equality. For `49 = 7 × 7`, `7² = 49` and `49 % 7 = 0`; the loop includes 7 and rejects 49.
- `results` holds the truth values of "n² + n + 41 is prime" for n = 0 to 44. `results.index(False)` is the position of the first `False`: 40. So the claim holds for n = 0, 1, …, 39, forty cases in a row, and fails at n = 40, where the value is `1681 = 41 × 41`. It fails again at 41 and 44.
- The last lines show a smaller claim of the same kind, "n² - n + 11 is prime": the values for n = -3 to 10 are all prime, and n = 11 gives `121 = 11 × 11`.
- In `next(n for n in range(0, 50) if not is_prime(n * n - n + 11))`, the expression inside `next` produces failing candidates in increasing order. `next` takes the first one, so it returns 11 here. Without a default argument it would raise `StopIteration` if there were no matching candidate; this range contains one.

![A row of 45 markers for n from zero to forty-four. The first forty are circles, marking that n squared plus n plus forty-one is prime. Crosses mark the failures at n equals 40, 41 and 44, and a label gives 1681 equals 41 times 41.](../../figures/010_forty_tests_then_failure.png)

Look first at the long run of circles: forty passing tests, n = 0 to 39. The horizontal axis is n. A circle means "the value is prime"; a cross means "it is not". The first cross is at n = 40. Conclude: forty true cases in a row are a base case and thirty-nine more examples. They contain no step, and the claim "for every n" was false all along.

How to notice the mistake in your own work: label the two parts of every induction proof with the words "Base case" and "Inductive step". Check that the step establishes the required implication for an arbitrary allowed k, and justify any use of the induction hypothesis. The repair for a missing base: compute P(n₀) by hand. The repair for a missing step: prove the implication for an arbitrary integer k ≥ n₀, or stop calling the claim proved.

**Why a researcher cares.** Every loop and every recursive function is an induction in disguise: "the property holds before the first pass, and each pass keeps it" is a base case and an inductive step. The computer-science part of this program proves its data structures correct in this way. [Computer science foundations 1, unit 18](../../../tutorial/00_cs_foundations_1_complexity_and_data_structures.md) proves that an inorder traversal of a search tree visits the keys in sorted order with the words "Induct on subtree size … the empty tree starts the induction": a step and a base. In machine learning the same shape appears whenever a quantity is passed through many identical layers or many training steps: a claim about "every layer" or "every step" is proved by showing it for the first one and showing that one more layer or step keeps it. The forty-tests example is the warning that goes with it: a formula that fits the first forty sizes of a model, or a rule that holds in the first forty runs, has not been shown for the forty-first.

## Check a finite instance in Python

`range(1, n + 1)` supplies integers starting at one and stopping before n+1. `sum` adds them. `// 2` is exact here because the product of consecutive integers is even: one of them has remainder zero on division by two. `==` compares the two results.

Predict each output before running. Explain one result aloud afterward, then change an input to a boundary case and predict again.

```python
n = 6
observed_sum = sum(range(1, n + 1))
formula_sum = n * (n + 1) // 2
print(observed_sum)
print(formula_sum)
print(observed_sum == formula_sum)
x = 0.5
print(x**2 >= x)
```

Expect `21`, `21`, `True`, and `False`. The first comparison checks one case of the proven sum identity. The last line exhibits a counterexample to the real inequality conjecture. A program that checks a finite domain exhaustively can establish a claim over that finite domain, provided its enumeration and computations faithfully represent the claim. It does not thereby cover an infinite domain.

### Step by step: what the program checks, and when a finite check is a proof

**Say it aloud.**

- `range(1, n + 1)`: "the range from one up to but not including n plus one", which is the integers 1, 2, …, n.
- `sum(range(1, n + 1))`: "the sum of the integers from one to n." Mathematics: `Σ_{i=1}^n i`.
- `n * (n + 1) // 2`: "n times the quantity n plus one, floor-divided by two." Mathematics: `n(n+1)/2`.
- `observed_sum == formula_sum`: "observed sum equals formula sum", a comparison that produces `True` or `False`. It is not an assignment.
- `x**2 >= x`: "x squared is greater than or equal to x."
- How NOT to say it: do not say "the program proves the formula". Say "the program checks the formula for n equal to six". Do not say "the loop proves it for all n" about a loop that runs over a finite range.

**How to think about it.** For any computational check of a mathematical claim, ask these questions in this order.

1. *What is the claim, with its domain?* Here: "for every positive integer n, the sum 1 + … + n equals n(n+1)/2." The domain is infinite.
2. *Which cases did the program run?* Exactly the ones in its loop or its inputs. Here: one case, n = 6.
3. *Does the code compute what the claim says?* Check the translation. `range(1, n + 1)` must end at n, not at n - 1. `//` must be exact. A check of a wrong translation checks a different claim.
4. *What does a pass mean?* The claim holds in the cases that were run, if the translation is faithful.
5. *What does a failure mean?* If the failing input is allowed, the claim is false. One failure is enough.
6. *Is the domain finite, or can it be reduced to a finite one by an argument?* If so, a complete check is a proof. This is the one situation where "I ran it" settles a "for every" claim, and the reducing argument must be written down.

**By hand, every step.** Two tasks.

Task 1: predict the four outputs of the section's program for n = 6 and x = 0.5.

1. `range(1, n + 1)` with n = 6 is `range(1, 7)`: the integers 1, 2, 3, 4, 5, 6. (A range stops before its second argument.)
2. Their sum: `1 + 2 = 3`, `3 + 3 = 6`, `6 + 4 = 10`, `10 + 5 = 15`, `15 + 6 = 21`. So `observed_sum` is 21.
3. `n * (n + 1)` is `6 × 7 = 42`. `42 // 2` is 21. So `formula_sum` is 21.
4. `21 == 21` is `True`.
5. `x**2` with x = 0.5 is `0.5 × 0.5 = 0.25`. `0.25 >= 0.5` is `False`.
6. Predicted output: `21`, `21`, `True`, `False`. Check by a different route: the pairing proof with n = 6 gave six pairs of 7, which is 42, and half of 42 is 21.

Why `// 2` is exact: `n(n + 1)` is a product of two neighbouring integers. One of them is even (every integer is even or odd, and if n is odd then n + 1 is even). An even number times any integer is even. So the product is divisible by 2 and the floor division loses nothing.

Task 2: prove a "for every integer" claim by a finite check plus one reducing argument. **Claim: the square of an integer never ends in the digit 2, 3, 7 or 8.**

1. Let n be an arbitrary integer. Write `n = 10q + d`, where d is the remainder of n on division by 10, so d is one of 0, 1, …, 9. (Division with remainder. For a nonnegative n, d is the last digit of n.)
2. `n² = (10q + d)(10q + d)`. (Substitute.)
3. `(10q + d)(10q + d) = 100q² + 10qd + 10qd + d²`. (Distributive law, used twice.)
4. `n² = 100q² + 20qd + d² = 10(10q² + 2qd) + d²`. (Collect; take out the factor 10.)
5. So n² and d² differ by a multiple of 10. Adding a multiple of 10 does not change the remainder on division by 10. So n² and d² have the same remainder on division by 10. Both squares are nonnegative, even when n is negative, so their remainders are their last digits.
6. Therefore the last digit of n² is the last digit of d², and d has only ten possible values. The infinite domain has been reduced to ten cases. (This is the reducing argument.)
7. Check the ten cases: `0² = 0`, `1² = 1`, `2² = 4`, `3² = 9`, `4² = 16`, `5² = 25`, `6² = 36`, `7² = 49`, `8² = 64`, `9² = 81`. The last digits are 0, 1, 4, 9, 6, 5, 6, 9, 4, 1.
8. The digits that occur are 0, 1, 4, 5, 6 and 9. The digits 2, 3, 7 and 8 do not occur. So no square ends in 2, 3, 7 or 8.

Step 7 is a finite check, and it is a complete proof of the claim, because step 6 showed that those ten cases are all the cases there are. Without steps 1 to 6, the same ten calculations would be ten examples.

**In Python, line by line.** The section's program, run again in the checked format with extra lines that show its intermediate values.

<!-- run:010-13 -->
```python
n = 6
observed_sum = sum(range(1, n + 1))
formula_sum = n * (n + 1) // 2
print(observed_sum)
print(formula_sum)
print(observed_sum == formula_sum)
x = 0.5
print(x**2 >= x)
print("--- extra lines, added by the step-by-step layer ---")
print(list(range(1, n + 1)))
print(n * (n + 1), n * (n + 1) % 2, n * (n + 1) / 2, n * (n + 1) // 2)
print(x**2, x)
mismatches = [m for m in range(1, 2001) if sum(range(1, m + 1)) != m * (m + 1) // 2]
print("n = 1..2000 checked; mismatches:", mismatches)
print(sum(range(1, 1)), 0 * (0 + 1) // 2)
```
<!-- out:010-13 -->
```text
21
21
True
False
--- extra lines, added by the step-by-step layer ---
[1, 2, 3, 4, 5, 6]
42 0 21.0 21
0.25 0.5
n = 1..2000 checked; mismatches: []
0 0
```

- `n = 6` binds the input.
- `observed_sum = sum(range(1, n + 1))` adds the integers 1 to 6. After this line `observed_sum` holds 21.
- `formula_sum = n * (n + 1) // 2` computes `42 // 2`. After this line `formula_sum` holds 21.
- The three `print` lines show `21`, `21` and `True`.
- `x = 0.5` and `print(x**2 >= x)` show `False`: the counterexample to the real claim.
- After the marker line, `list(range(1, n + 1))` shows the integers that were added: `[1, 2, 3, 4, 5, 6]`.
- The next line shows `n * (n + 1)` (42), its remainder on division by 2 (0, so the product is even), the ordinary division `42 / 2` (which gives the float `21.0`) and the floor division `42 // 2` (which gives the integer `21`). Use `//` when the result must stay an integer.
- `print(x**2, x)` shows `0.25 0.5`, the two sides of the failed comparison.
- `mismatches = [m for m in range(1, 2001) if sum(range(1, m + 1)) != m * (m + 1) // 2]` runs the same check for every n from 1 to 2000 and keeps the n where the two sides differ. The list is empty.
- The last line tries the boundary n = 0: `sum(range(1, 1))` is the sum of no numbers, which is 0, and the formula gives 0. The formula also holds at n = 0, with the convention that an empty sum is 0.

What this run does and does not establish. The original program establishes the formula for n = 6. The extra loop establishes it for n = 1 to 2000. Neither proves it for every positive integer; the induction proof and the pairing proof do. The single line `False` for x = 0.5 does establish that "for every real x, x² ≥ x" is false.

The second snippet is Task 2: a finite check that, together with its reducing argument, is a proof.

<!-- run:010-14 -->
```python
last_digits = sorted({(d * d) % 10 for d in range(10)})
print("last digits of d*d for d = 0..9:", last_digits)

tested = range(-3000, 3001)
agree = all((n * n) % 10 == ((n % 10) ** 2) % 10 for n in tested)
print("for", len(tested), "integers: last digit of n*n equals last digit of (n % 10) squared:", agree)
print("squares ending in 2, 3, 7 or 8 among them:", [n for n in tested if (n * n) % 10 in (2, 3, 7, 8)])

n, q, d = 1234, 123, 4
print("n = 10q + d:", 10 * q + d, "  n*n =", n * n, "  10*(10*q*q + 2*q*d) + d*d =", 10 * (10 * q * q + 2 * q * d) + d * d)
```
<!-- out:010-14 -->
```text
last digits of d*d for d = 0..9: [0, 1, 4, 5, 6, 9]
for 6001 integers: last digit of n*n equals last digit of (n % 10) squared: True
squares ending in 2, 3, 7 or 8 among them: []
n = 10q + d: 1234   n*n = 1522756   10*(10*q*q + 2*q*d) + d*d = 1522756
```

- `{(d * d) % 10 for d in range(10)}` is the set of last digits of d² for d = 0 to 9. Sorted, it is `[0, 1, 4, 5, 6, 9]`. This is step 7 of Task 2: the complete check of the ten cases.
- `tested = range(-3000, 3001)` is 6,001 integers. The `all(...)` line tests the reducing argument on them: the last digit of n² equals the last digit of the square of n's remainder. In Python, `n % 10` is between 0 and 9 for negative n too, so `n = 10q + d` holds with `q = n // 10`.
- The next line searches those 6,001 integers for a square ending in 2, 3, 7 or 8 and finds none.
- The last line checks the algebra of step 4 on one number: n = 1234, q = 123, d = 4, and both sides are 1522756.

What this run does and does not establish. The first line is a proof step: it checks all ten cases of a domain that the argument reduced to ten. The lines over 6,001 integers are tests of the reducing argument on examples; they support it, and steps 1 to 5 prove it. The division of labour is the point: **the argument makes the domain finite, and the machine checks the finite domain completely.**

**Common mistake.** Reporting a finite check as a general result. The sentence "my loop ran to 2000 and found no mismatch, so the formula is true for all n" changes the claim from "for n = 1 to 2000" to "for every n" without an argument. The previous section showed the cost with a real run: "n² + n + 41 is prime" passes forty tests in a row and is false. How to notice: after every check, finish the sentence "this run covers exactly these inputs: …". The repair: report the range that was tested, and either give a proof for the rest, or give an argument that reduces the rest to the tested cases, or say that the rest is open.

**Why a researcher cares.** This section is the working rule for every unit test and every experiment. A test suite is a finite check. A benchmark is a finite check. A gradient check visits a finite number of entries: [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md) says that its whole-model check "visits 1,240 parameters one by one", at one small shape. [Line-by-line lesson 2, section L2.14](../../../tutorial/00_transformer_line_by_line_2_attention_and_masks.md), "Proof by experiment: the mask hides the future", gives a conditional masking argument. Attention forms a weighted sum of values from token positions. In **self-attention**, each position reads values from positions in the same sequence. One **row** holds one position's scores (the numbers used to form weights) over those positions. A mask marks which positions may be read. An **allowed key** is a position the mask permits that row to read.

Here is the weighting step, as a preview of [lesson 014](014_exponentials_and_logarithms.md). The **exponential** `exp(t) = e^t`, read "e to the t", raises the fixed number e (about 2.718) to the input t. For real t its mathematical value is positive; at t = 0 it is 1, and it approaches zero as t becomes more negative. To form weights, the code first replaces blocked scores with a fixed negative value. It subtracts the row's largest score from every score, applies the exponential to each result, then divides each result by their sum. A **shifted exponential** is the exponential after that subtraction.

The masking argument needs finite inputs, computed scores and values. Every self-attention row needed for the output must have at least one allowed key. Every blocked position's shifted exponential must **underflow to zero**: it must be too small for the computation to store as a positive number, so the stored result is zero. The comparison must use the same model and source input (for example, the sentence being translated), with dropout inactive; dropout is a training operation that randomly removes contributions.

Under these conditions a blocked weight is exactly zero, so multiplying a finite blocked value by it adds nothing. Those conditions are part of the claim. Section L2.5 shows a case where the finite score used to mark a blocked position instead gives it a nonzero weight. Section L2.14's experiments check the stated finite set of input changes on the tested implementation. They do not establish the claim for every input or every implementation. State the argument's assumptions and the experiment's tested cases separately.

## Finding a proof and writing a proof

Exploration can involve examples, drawings, failed guesses, and computation. The final proof should instead expose the actual logical dependence. Start with the given assumptions; unpack definitions; justify each transformation; end by connecting the result to the desired conclusion.

For an equality, you may work backward privately to discover a useful identity. When writing the proof, give valid steps from known facts, or explicitly state that your transformations are reversible. Assuming the desired conclusion and deriving another true sentence does not by itself prove the conclusion.

Check the scope of every word. “For some integer” requires a witness. “For every integer” requires an arbitrary input or another argument covering them all. Dividing by a variable requires a nonzero condition. If a proof produces only a necessary condition, it has not yet established an equivalence.

### Step by step: from scratch work to a written proof, and how to check a proof for a gap

**Say it aloud.**

- "Working backward": starting from the statement you want and transforming it into something you know. It is a way to *find* a proof. It is not a proof until it is turned around.
- "The steps are reversible": "each step can also be read from bottom to top; each line is equivalent to the line before it, not only a consequence of it."
- "Necessary condition": "it follows from the claim." "Sufficient condition": "the claim follows from it."
- "Let x be arbitrary": "I will use nothing about x except what the hypothesis says." "Choose x = …": "I am supplying a witness."
- How NOT to say it: do not say "I started from what I wanted and got 0 = 0, so it is proved". Say "I started from what I wanted and reached a true statement; now I must check that every step can be reversed".

**How to think about it.** Two different activities share one page, and they have different rules.

1. *Finding (scratch work).* Anything is allowed: examples, pictures, guesses, working backward from the goal, Python searches. Nobody else needs to read it. Its product is an idea: which method, which witness, which identity.
2. *Writing (the proof).* Only justified steps are allowed, in the forward direction: from assumptions and definitions to the conclusion. Its product is a chain that a reader can check line by line without trusting you.
3. *The question that separates them:* "Does this line follow from the lines above it, or did I get it from the line I am trying to reach?"
4. *Why backward work is not a proof:* a false statement can lead to a true one. From the false `1 = -1`, squaring both sides gives the true `1 = 1`. So reaching a true line from your goal says nothing about the goal.
5. *When backward work can be kept:* when every step is an equivalence (reversible). Adding the same number to both sides is reversible. Multiplying both sides by a nonzero number is reversible. Squaring both sides is not reversible. Multiplying both sides by zero is not reversible.

**By hand, every step.** Three tasks.

Task 1: find and then write a proof. **Claim: for every real number x, `x² + 1 ≥ 2x`.**

Scratch work, backward from the goal (not the proof):

1. I want `x² + 1 ≥ 2x`.
2. Subtract 2x from both sides: `x² - 2x + 1 ≥ 0`. (Reversible: I can add 2x back.)
3. I recognise the left side: `(x - 1)(x - 1) = x² - x - x + 1 = x² - 2x + 1`. So step 2 says `(x - 1)² ≥ 0`.
4. That is true: a square is never negative. And both steps were reversible. So I have my idea: start from `(x - 1)² ≥ 0`.

The written proof, forward:

1. Let x be an arbitrary real number.
2. `(x - 1)² ≥ 0`. (The square of a real number is not negative.)
3. `(x - 1)² = (x - 1)(x - 1) = x² - x - x + 1 = x² - 2x + 1`. (Distributive law, used twice; `-x - x = -2x`.)
4. `x² - 2x + 1 ≥ 0`. (Substitute step 3 into step 2.)
5. `x² + 1 ≥ 2x`. (Add 2x to both sides; adding the same number to both sides keeps the direction of an inequality.)
6. x was arbitrary, so the claim holds for every real x.

Check with numbers: x = 3 gives `10 ≥ 6`. x = 1 gives `2 ≥ 2`, equality, at the place where `(x - 1)² = 0`. x = -2 gives `5 ≥ -4`. x = 1/2 gives `5/4 ≥ 1`. The written proof reads in the opposite order to the scratch work. The scratch work found the starting point. The proof begins there.

Task 2: find the gap in a claimed proof. **"Proof" that 2 = 1.**

1. Let a = b. (Assumption; take a = b = 1.)
2. Multiply both sides by a: `a² = ab`.
3. Subtract b² from both sides: `a² - b² = ab - b²`.
4. Factor both sides: `(a - b)(a + b) = b(a - b)`.
5. Divide both sides by `a - b`: `a + b = b`.
6. Substitute a = b: `b + b = b`, so `2b = b`.
7. Divide both sides by b: `2 = 1`.

Check each line with the numbers a = b = 1, one line at a time.

1. Line 1: `1 = 1`. True.
2. Line 2: `1 = 1`. True. (Multiplying both sides by the same number is allowed.)
3. Line 3: `1 - 1 = 1 - 1`, which is `0 = 0`. True.
4. Line 4: `(1 - 1)(1 + 1) = 1 × (1 - 1)`, which is `0 × 2 = 1 × 0`, so `0 = 0`. True.
5. Line 5: `1 + 1 = 1`, which is `2 = 1`. False.
6. The first false line is line 5, so the gap is in the step from line 4 to line 5. That step divides by `a - b`. With a = b, `a - b = 0`. Division by zero is not defined, and "divide both sides by the same number" is allowed only for a nonzero number.
7. The repair: the step needs the condition `a - b ≠ 0`, which contradicts line 1. From `0 × 2 = 0 × 1` nothing follows about 2 and 1. The argument stops at line 4.

Testing allowed inputs can expose a faulty step: if a true equation is followed by a false one, that transition needs correction. If every tested equation is true, still check each stated justification; numerical substitution cannot detect every proof gap. For example, start with `0(x + 1) = 0(x + 1)` and claim to divide by zero to obtain `x + 1 = x + 1`. Both equations are true for every real x. The claimed division is still forbidden. No choice of x makes either equation false, so only checking the justification exposes this error.

Task 3: the checklist. Use these ten questions on any proof, your own first.

1. **Claim.** Are the domain, the hypothesis and the conclusion written down? Does the last line of the proof state exactly that conclusion?
2. **Direction.** Does the proof start from the assumptions and end at the conclusion? Or does it start from the conclusion?
3. **Each line.** Is each line a hypothesis, a definition, an earlier result, or a consequence of earlier lines by a rule that you can name?
4. **Each letter.** Was each letter introduced with "let … be arbitrary" or with "there is …"? Is one letter used for two different witnesses?
5. **Types.** Where the definition asks for an integer, is the witness shown to be an integer?
6. **Risky operations.** Division: is the divisor shown to be nonzero? Multiplying an inequality: is the sign of the multiplier known? Squaring or taking roots: is the step used only in the direction that is valid?
7. **Hypotheses.** Is every hypothesis used at least once? Mark the line. If one is never used, either the proof has a gap or the theorem is true without that hypothesis. Try to find a counterexample with that hypothesis removed.
8. **Cases.** If the proof splits into cases, is there a line that says why the cases cover everything?
9. **Too much.** Run the same argument on a neighbouring claim that you know is false. Does it break? Where? If it does not break, the proof has a gap.
10. **Small numbers.** Put small numbers, including 0, 1, a negative number and a boundary value, through every line.

**In Python, line by line.** Plain Python. The snippet runs the two warnings of this section: a true line reached from a false start, and the division hidden in the "proof" that 2 = 1.

<!-- run:010-15 -->
```python
print("step 0, the thing to be shown:  1 == -1 is", 1 == -1)
print("step 1, square both sides:      1**2 == (-1)**2 is", 1**2 == (-1) ** 2)
print("a true line was reached from a false start, so reaching a true line proves nothing")

a = 1
b = 1
print("a == b:", a == b)
print("a*a == a*b:", a * a == a * b)
print("a*a - b*b == a*b - b*b:", a * a - b * b == a * b - b * b)
print("(a - b)*(a + b) == b*(a - b):", (a - b) * (a + b) == b * (a - b))
print("the factor that the next step divides by: a - b =", a - b)
try:
    print((a - b) * (a + b) / (a - b))
except ZeroDivisionError as e:
    print(type(e).__name__ + ":", e)
print("the false conclusion a + b == b:", a + b == b)
```
<!-- out:010-15 -->
```text
step 0, the thing to be shown:  1 == -1 is False
step 1, square both sides:      1**2 == (-1)**2 is True
a true line was reached from a false start, so reaching a true line proves nothing
a == b: True
a*a == a*b: True
a*a - b*b == a*b - b*b: True
(a - b)*(a + b) == b*(a - b): True
the factor that the next step divides by: a - b = 0
ZeroDivisionError: division by zero
the false conclusion a + b == b: False
```

- The first `print` evaluates the statement to be "shown", `1 == -1`: `False`.
- The second evaluates what you get by squaring both sides, `1**2 == (-1)**2`: `True`. A false statement led to a true one by a step that is not reversible.
- `a = 1` and `b = 1` set up Task 2. The next four `print` lines evaluate lines 1 to 4 of the claimed proof. All are `True`.
- The next line prints the number that line 5 divides by: `a - b = 0`.
- The `try` block attempts that division. Python raises `ZeroDivisionError`, and the `except` line prints the error's type and message: `ZeroDivisionError: division by zero`. The machine refuses the step that the paper argument slipped past.
- The last line evaluates the conclusion of line 5, `a + b == b`: `False`.

What this run does and does not establish. It shows, for a = b = 1, which line of the claimed proof is the first false one. That is enough to reject the claimed proof: a proof must work for every allowed case, and here the only allowed cases have a = b. The run does not "prove that 2 ≠ 1"; nobody needed that. What it gives is the location of the gap.

**Common mistake.** Handing in the scratch work as the proof. For the claim of Task 1 a student writes: "`x² + 1 ≥ 2x`, so `x² - 2x + 1 ≥ 0`, so `(x - 1)² ≥ 0`, which is true. Done." The lines are the right ones and the order is wrong: the argument starts from the claim. Here the steps happen to be reversible, so the idea is sound, but the reader has not been told that, and the same layout "proves" `1 = -1` by squaring (the run above). How to notice: look at the first line. If it is the statement to be proved, the argument is backward. The repair: rewrite it from the bottom up, as in Task 1, or keep the order and state at each step "this step is reversible because …".

**Why a researcher cares.** A derivation in a paper is a written proof, and reviewing it means running this checklist. Question 6 covers two errors that occur in derivations: a division by a quantity that can be zero (a variance, a norm, a count in an empty group) and an inequality multiplied by a quantity whose sign is not known. Question 7 is how a reader finds the true scope of a result: the derivation in [line-by-line lesson 2, section L2.4.5](../../../tutorial/00_transformer_line_by_line_2_attention_and_masks.md) uses its independence assumption at named steps (its fact F2 is stated as "if X and Y are independent"), so a reader knows exactly which part of the conclusion is lost when the inputs are not independent. The difference between finding and writing is also the difference between a notebook and a paper: exploration may go in any direction, and the claim that is finally reported must be supported in the forward direction, from what was assumed and measured to what is concluded.

## Mental model

Think of a proof as a dependency chain: assumptions and definitions support steps, which support a precisely scoped conclusion. Counterexamples break a universal claim at one allowed input. Induction combines a starting fact with a general propagation rule. The domino picture helps, but its mathematical content is an arbitrary-k implication; a drawing of several fallen dominoes is only an illustration.

## Speaking the language

Say “let n be an arbitrary integer” when the argument must cover every integer. Say “there exists an integer k such that n equals two k” when unpacking evenness. Say “assume for contradiction” before adopting a negation temporarily. Say “base case,” “induction hypothesis,” and “inductive step” for their distinct roles. A **necessary condition** follows from a hypothesis; a **sufficient condition** guarantees a conclusion. Neither means causation.

## Translation practice

“Every even integer has an even square” becomes `∀n ∈ ℤ, (∃k ∈ ℤ, n = 2k) ⇒ (∃m ∈ ℤ, n² = 2m)`. In a direct proof choose `m = 2k²`. A Python check such as `(8**2) % 2 == 0` checks only eight's square; `%` gives a remainder. Repair “my loop proves it for all integers” by naming the finite tested domain and supplying a general proof for the unbounded claim.

## Exercises

1. Prove directly that an even integer plus an odd integer is odd.
2. Prove that the square of an odd integer is odd, including negative odd inputs in the scope.
3. Refute “for every real x, x² > x.” Give both a boundary counterexample and one strictly between zero and one.
4. Prove by cases that `|x| ≥ x` for every real x.
5. Explain what is missing from “P(k) implies P(k+1), so P(n) is true for every n ≥ 1.”
6. Prove by induction that `1 + 3 + ... + (2n-1) = n²` for every positive integer n. Define the left side as a sum of the first n positive odd integers.
7. Why is an unreduced fraction insufficient for the final contradiction in the `√2` proof? Identify the actual contradictory pair of claims.
8. Classify these sentences: “even means twice an integer”; “assume n is positive”; “the formula matched our ten tests”; “therefore the identity holds by induction.” Which one describes numerical evidence?
9. Speak the claim “if n² is odd, then n is odd” over integers, state its contrapositive, and prove it. Repair “one odd example establishes this implication.”

## Worked solutions

1. Write the inputs as `2r` and `2s+1`, where r and s are integers. Their sum is `2(r+s)+1`, an odd integer by definition.
2. If `n = 2k+1` with integer k, `n² = 2(2k²+2k)+1`. The remaining coefficient is an integer for negative k as well, so the domain is fully covered.
3. Zero gives `0 > 0`, false. One half gives `1/4 > 1/2`, also false. Both are real inputs. One is another boundary counterexample.
4. For `x ≥ 0`, `|x| = x`. For `x < 0`, `|x| = -x > x`, since `-2x > 0`. These cases exhaust the real line.
5. The base case `P(1)` is missing. Also the step must be established for arbitrary k at least one. A false statement can imply another false statement without giving a true starting case.
6. Base n=1: `1 = 1²`. Suppose the first k positive odd integers sum to k². Adding the next, `2k+1`, gives `k²+2k+1 = (k+1)²`, the desired next case. Base and general step establish the formula.
7. An unreduced fraction may have both numerator and denominator even without contradiction, as in `2/4`. Here the two claims are that a/b has no common factor greater than one, and that a and b share factor two. They cannot both hold.
8. Definition; assumption; observation from numerical tests; a proof conclusion that must be backed by its base and step. The third supplies finite numerical evidence.
9. “For every integer n, if n squared is odd, then n is odd.” Contrapositive: if n is even, n² is even. Write `n = 2k`; then `n² = 2(2k²)`, even. The parity classification identifies “not odd” with even. A particular successful odd input illustrates the statement; the arbitrary-k reasoning proves it.

### Step by step: the compressed worked solutions

**A correction to the text above.** Worked solutions 1, 4 and 6 give correct conclusions but omit steps needed to check them. Read their short lines with this working:

1. **Solution 1, even plus odd.** The sum is `2r + (2s + 1)`. Regroup addition: `(2r + 2s) + 1`. Factor the first two terms by distributivity: `2(r + s) + 1`. Since r and s are integers, r + s is an integer. It is the witness required by the definition of odd.
2. **Solution 4, the negative case.** From `x < 0`, multiply by -2; the negative multiplier reverses the inequality, so `-2x > 0`. Write `-2x = -x - x`. Add x to both sides of `-x - x > 0` to get `-x > x`. The definition `|x| = -x` in this case gives `|x| > x`, hence `|x| ≥ x`. The other case, x ≥ 0, gives equality. The cases cover every real x.
3. **Solution 6, the next odd number.** The term at position n is `2n - 1`. At position k + 1, substitute to get `2(k + 1) - 1`. Distribute: `2k + 2 - 1`. Combine constants: `2k + 1`. For an arbitrary integer k ≥ 1, assume the first k odd numbers sum to k². Adding that next term gives `k² + 2k + 1`. Expanding `(k + 1)(k + 1)` gives `k² + k + k + 1`, the same expression. This proves the next case, with the base case stated above.

## Checkpoint

Prove that the difference of two odd integers is even. Then explain why checking one hundred pairs does not replace your proof. Write `a = 2r+1`, `b = 2s+1`; subtract to obtain `a-b = 2(r-s)`. Since r-s is an integer, the difference is even. The calculation uses arbitrary witnesses for arbitrary odd integers; a finite check covers only its enumerated pairs.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, for every claim that you want to prove, test or refute.

1. **What is the claim, exactly?** Write the domain, the hidden "for every", the hypothesis and the conclusion.
2. **What do the words mean?** Write the definition behind each word ("even", "divides", "rational") in the form that names its witness.
3. **Could it be false?** Write the negation. Try the smallest cases, the boundaries (0, 1, negative numbers, the ends of intervals) and the values between the "nice" values. A Python search is good for this step.
4. **If a search finds a counterexample:** check that it satisfies the hypothesis, then report it with both sides computed. The claim is settled: false.
5. **If a search finds none:** state exactly which inputs were covered. If they exhaust the claim's domain and the computations faithfully express the claim, the universal claim is established. Otherwise only the tested cases are settled; go on to step 6.
6. **Which method?** Direct, if the hypothesis gives something to substitute. Contrapositive, if "not the conclusion" is easier to unpack than the hypothesis. Contradiction, if the claim is a "there is no" or "is not" statement. Cases, if different parts of the domain need different reasons. Induction, if the claim is about every integer from some start and each case can be built from the one before.
7. **Write it forward.** From the assumptions to the conclusion, one justified step per line.
8. **Mark where each hypothesis is used.**
9. **Test the proof for gaps** with the ten questions of the last section: types, zero divisors, exhaustive cases, a base case, a step valid for every allowed k, and "would this argument also prove something false?" Justify any use of the induction hypothesis.
10. **Say what kind of support you have:** a proof (covers every case), an exhaustive check of a finite domain (covers every case, if the domain really is finite), a counterexample (settles a "for every" claim as false), a witness (settles a "there exists" claim as true), or tests (support for the tested cases and nothing more).

What a search can and cannot settle, in one table:

| Kind of claim | A search finds a case | A search finds no case |
| --- | --- | --- |
| "For every x in D, P(x)" | a counterexample: the claim is **false**, settled | not settled, unless the search covered all of a finite D |
| "There exists x in D with P(x)" | a witness: the claim is **true**, settled | not settled, unless the search covered all of a finite D |

### Where this lives in real systems

Each pointer below was opened and read on 2026-12-08.

- **Assumptions kept with a derivation.** [Line-by-line lesson 2, section L2.4.5](../../../tutorial/00_transformer_line_by_line_2_attention_and_masks.md): the variance of a dot product is derived under a stated assumption of independence, mean 0 and variance 1, and the steps that use it are named.
- **An argument and a finite check, side by side.** The same lesson, section L2.14, "Proof by experiment: the mask hides the future": a masking argument under the finite-value, allowed-key, underflow and comparison conditions explained above, followed by experiments on a finite set of input changes. This pointer was checked again on 2026-12-09.
- **A finite check that is not a proof.** [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md) and `gradient_check_all` at [code/09_transformer_numpy_backprop.py line 499](../../../code/09_transformer_numpy_backprop.py): the numerical gradient check compares two gradients at the entries it visits.
- **Contradiction and induction in the main course.** [Math Foundations 1, unit 12](../../../tutorial/00_math_foundations_1_numbers_algebra_functions.md).
- **Induction as the correctness argument for programs.** [Computer science foundations 1, unit 18](../../../tutorial/00_cs_foundations_1_complexity_and_data_structures.md) ("Induct on subtree size"), and the prerequisite table of [Computer science foundations 2](../../../tutorial/00_cs_foundations_2_algorithms.md), which lists this lesson.
- **The smallest failing case.** [Chapter 44, section 44.6](../../../tutorial/44_debugging_training_runs.md): debugging by shrinking a failing computation.
- **A positive control.** [Chapter 42, section 42.4](../../../tutorial/42_evaluation.md): a detector is run on a case that is known to be positive, so that "nothing found" has a meaning.

### A small investigation

**Question.** For which natural numbers n is `2ⁿ > n²`? Find the exact answer and prove it.

**Prediction (write yours before reading on).** My prediction before running: powers of two grow much faster than squares, so the inequality will hold for all n from some point on; it may fail for a few small n. I guess that it holds for every n ≥ 3.

**Method.** Step 1: compute both sides for n = 0 to 8 and look. Step 2: search n = 0 to 300 for failures. Step 3: state the claim that the data suggests. Step 4: prove it by induction, and note which facts the proof needs.

**Criterion, decided before running.** If any n at or above my guessed starting point fails, the guess is refuted and must be changed. If no n up to 300 fails beyond some point, I have a conjecture, and it becomes a theorem only with the proof of Step 4.

<!-- run:010-16 -->
```python
print(" n   2**n   n*n   2**n > n*n")
for n in range(0, 9):
    print(f"{n:2}   {2**n:4}   {n * n:3}   {2**n > n * n}")

limit = 300
failures = [n for n in range(0, limit + 1) if not 2**n > n * n]
print("n = 0 ..", limit, ": failures of 2**n > n*n:", failures)
print("failures for n >= 5:", [n for n in failures if n >= 5])
print("step fact k*k >= 2*k + 1 fails for k in:", [k for k in range(0, 50) if not k * k >= 2 * k + 1])
print("2**300 has", len(str(2**300)), "digits; 300*300 =", 300 * 300)
```
<!-- out:010-16 -->
```text
 n   2**n   n*n   2**n > n*n
 0      1     0   True
 1      2     1   True
 2      4     4   False
 3      8     9   False
 4     16    16   False
 5     32    25   True
 6     64    36   True
 7    128    49   True
 8    256    64   True
n = 0 .. 300 : failures of 2**n > n*n: [2, 3, 4]
failures for n >= 5: []
step fact k*k >= 2*k + 1 fails for k in: [0, 1, 2]
2**300 has 91 digits; 300*300 = 90000
```

How the program works: the first loop prints n, `2**n`, `n*n` and the comparison for n = 0 to 8. `failures` lists every n from 0 to 300 where `2**n > n*n` is false. The next line keeps the failures that are at least 5. The line after it tests a fact that the proof will need, `k*k >= 2*k + 1`, for k below 50. The last line shows the size of the numbers at n = 300; Python integers have no size limit, so the comparison is exact.

**Result.** The inequality holds at n = 0 and n = 1, fails at n = 2 (`4 > 4` is false), n = 3 (`8 > 9` is false) and n = 4 (`16 > 16` is false), and holds from n = 5 to n = 300 with no failure. My guess "for every n ≥ 3" is refuted by n = 3 and n = 4. The data suggests a new claim: **for every integer n ≥ 5, `2ⁿ > n²`.**

**The proof.** Let P(n) be `2ⁿ > n²`. Induction on n, starting at n₀ = 5.

*A small fact first (a lemma): for every integer k ≥ 3, `k² ≥ 2k + 1`.*

1. Let k be an integer with k ≥ 3.
2. Multiply both sides of `k ≥ 3` by k, which is positive: `k² ≥ 3k`. (Multiplying by a positive number keeps the direction.)
3. `3k = 2k + k`. (Split the product.)
4. `k ≥ 3 ≥ 1`, so `2k + k ≥ 2k + 1`. (Add 2k to both sides of `k ≥ 1`.)
5. `k² ≥ 3k = 2k + k ≥ 2k + 1`. So `k² ≥ 2k + 1`. (Chain steps 2, 3 and 4.)

*Base case, P(5):* `2⁵ = 32` and `5² = 25`, and `32 > 25`. P(5) holds.

*Inductive step.* *To show:* `2^(k+1) > (k+1)²`. *May assume:* k is an integer, k ≥ 5, and `2^k > k²` (induction hypothesis).

6. `2^(k+1) = 2 × 2^k`. (Exponent law of lesson 006: `a^m × a^n = a^(m+n)` with a = 2, m = 1, n = k.)
7. `2 × 2^k > 2 × k²`. (Multiply both sides of the induction hypothesis by the positive number 2. This is where the induction hypothesis is used.)
8. `2k² = k² + k²`. (Twice a number is the number plus itself.)
9. `k² + k² ≥ k² + 2k + 1`. (Add k² to both sides of the lemma `k² ≥ 2k + 1`. The lemma needs k ≥ 3, and k ≥ 5 gives that. This is where the condition on k is used.)
10. `k² + 2k + 1 = (k + 1)²`. (Distributive law: `(k + 1)(k + 1) = k² + k + k + 1`.)
11. `2^(k+1) > 2k² ≥ (k + 1)²`. (Chain steps 6, 7, 8, 9 and 10.) So `2^(k+1) > (k + 1)²`, which is P(k+1).

*Conclusion.* P(5) holds, and for every k ≥ 5, P(k) implies P(k+1). By induction, `2ⁿ > n²` for every integer n ≥ 5. Together with the table for n = 0 to 4, the complete answer is: the inequality holds for n = 0, n = 1 and every n ≥ 5, and fails for n = 2, 3 and 4.

**What this does and does not show.** The search (301 values) could not have proved the claim: it stops at 300. It did two things that the proof needed: it refuted my first guess, and it told me where to start the induction. The proof needed something that the search did not show: the lemma. Notice one more thing. The inductive step only needs k ≥ 3 (the program's line "fails for k in: [0, 1, 2]" agrees with the lemma). So the implication "P(k) implies P(k+1)" is valid at k = 3 and k = 4 as well. Yet P(3) and P(4) are false. There is no conflict: an implication with a false hypothesis is true and establishes nothing. The base case decides where the chain of true statements begins, and that had to be found by computing.

**What would have changed my mind.** A failure at some n between 5 and 300 would have refuted the new claim before any proof was tried. A step of the proof that I could not justify for some k ≥ 5 would have meant that the claim was still only a conjecture, however many values the search had passed.

### Say it in one minute

Speak this from memory, to a colleague or to a recording. Then say it again with your own examples.

"A proof is a chain of justified steps from the assumptions to the conclusion, and it covers every case in the domain at once. Before proving anything I write the domain, the hypothesis and the conclusion, and I unpack each definition into the form 'there is an integer k such that'. A direct proof assumes the hypothesis, substitutes, does algebra, checks that the new witness has the right type, and quotes the definition. A contrapositive proof assumes that the conclusion fails and shows that the hypothesis fails; I use it when the conclusion is easier to unpack than the hypothesis, as in 'if n squared is even then n is even'. A proof by contradiction assumes the opposite of the claim and derives two statements that cannot both hold; root two is irrational because a reduced fraction a over b with a squared equal to two b squared would have a and b both even. Induction proves a statement for every integer from a start: a base case, and a step that shows P of k implies P of the quantity k plus one for an arbitrary integer k at or above the starting integer. The step may use the induction hypothesis; if it proves the next case without it, the implication still holds. Both parts are required. One counterexample that satisfies the hypothesis refutes a 'for every' claim. One witness proves a 'there exists' claim. Tests that pass support only the cases that were tested: n squared plus n plus forty-one is prime for the first forty values of n and not for the forty-first. To check a proof I ask whether each hypothesis is used, whether any step divides by something that could be zero, whether the cases cover everything, and whether the same argument would prove something false."

## More practice, fully worked

Work each problem on paper before reading its solution. The problems go from routine to hard.

### Practice 1 (by-hand direct proof)

Prove: for all integers a, b and c, if a | b and b | c, then a | c.

**Worked solution.** *To show:* there is an integer m with c = am. *May assume:* a | b and b | c. *Method:* direct proof; each hypothesis gives an equation to substitute.

1. Let a, b and c be integers with a | b and b | c.
2. There is an integer r with `b = ar`. (Definition of "divides"; hypothesis a | b used.)
3. There is an integer s with `c = bs`. (Definition of "divides"; hypothesis b | c used; new letter.)
4. `c = (ar)s`. (Substitute step 2 into step 3.)
5. `(ar)s = a(rs)`. (The grouping of a product can be changed.)
6. `rs` is an integer. (The product of two integers is an integer.)
7. Let `m = rs`. Then `c = am` with m an integer, so a | c. (Definition of "divides".)

Check with numbers: a = 3, b = 12, c = 60. Then r = 4, s = 5, m = 20, and `3 × 20 = 60`. Gap test: both hypotheses are used (steps 2 and 3), and the witness is shown to be an integer (step 6).

### Practice 2 (by-hand proof by cases)

Prove: for every integer n, `n² + n` is even.

**Worked solution.** *To show:* there is an integer m with n² + n = 2m. *May assume:* n is an integer. *Method:* cases, because the only thing known about n is that it is even or odd, and each case gives a different equation to substitute.

1. Let n be an arbitrary integer. n is even or n is odd. (Every integer is one or the other; this makes the cases exhaustive.)
2. Case 1: n is even. Then `n = 2k` for some integer k. (Definition.)
3. `n² + n = (2k)(2k) + 2k = 4k² + 2k`. (Substitute; multiply.)
4. `4k² + 2k = 2(2k² + k)`. (Take out the factor 2.) `2k² + k` is an integer. So `n² + n` is even in case 1.
5. Case 2: n is odd. Then `n = 2k + 1` for some integer k. (Definition.)
6. `n² = (2k + 1)(2k + 1) = 4k² + 4k + 1`. (Shown in the section on the contrapositive.)
7. `n² + n = (4k² + 4k + 1) + (2k + 1) = 4k² + 6k + 2`. (Add; `4k + 2k = 6k` and `1 + 1 = 2`.)
8. `4k² + 6k + 2 = 2(2k² + 3k + 1)`. (Take out the factor 2.) `2k² + 3k + 1` is an integer. So `n² + n` is even in case 2.
9. Both cases give an even result, and the cases cover every integer. So `n² + n` is even for every integer n.

Check by a different route: `n² + n = n(n + 1)`, a product of two neighbouring integers. One of them is even, and an even number times an integer is even. Check with numbers: n = 3 gives 12; n = -4 gives `16 - 4 = 12`; n = 0 gives 0. This fact is the reason why `n * (n + 1) // 2` in the lesson's program is exact.

### Practice 3 (find and repair the error)

A student claims: "for all integers a and b, if a² = b², then a = b", with this proof: "Take the square root of both sides of a² = b². This gives a = b." Find the error, show that the claim is false, and state and prove a correct claim.

**Worked solution.**

1. Search for a counterexample before reading the proof. Try a = 1, b = -1. Hypothesis: `1² = 1` and `(-1)² = 1`, so `a² = b²` is true. Conclusion: `1 = -1` is false. Hypothesis true and conclusion false: a valid counterexample. The claim is false, so the proof must have a gap.
2. Find the gap. Put a = 1, b = -1 into the proof. "Take the square root of both sides": `√(1) = 1` and `√((-1)²) = √1 = 1`. Both sides give 1. The proof then writes "a = b", which would be `1 = -1`. The faulty step is the belief that `√(b²) = b`. The square root symbol gives the nonnegative root, so `√(b²)` is the distance of b from zero, `|b|`. For b = -1 that is 1, not -1.
3. What the square-root step does give: `|a| = |b|`.
4. A correct claim: for all integers a and b, if a² = b², then a = b or a = -b.
5. Proof. Let a and b be integers with `a² = b²`. Subtract b² from both sides: `a² - b² = 0`.
6. `(a - b)(a + b) = a² + ab - ab - b² = a² - b²`. (Distributive law, used twice; `ab - ab = 0`.) So `(a - b)(a + b) = 0`.
7. If a product of two numbers is 0, at least one of the two is 0. (The zero-product property of lesson 007. Reason: if the first is not 0, divide both sides by it, and the second equals 0.)
8. So `a - b = 0` or `a + b = 0`, which is `a = b` or `a = -b`.
9. Check with the counterexample of step 1: a = 1, b = -1 satisfies `a = -b`. The corrected claim covers it.

The lesson for checking proofs: the student's step was an operation that is not reversible in the way it was used. Squaring loses the sign, so undoing a square does not bring the sign back.

### Practice 4 (explain aloud)

Explain aloud, to a colleague who is not a mathematician, why a million passing tests do not prove a claim about all integers, while one failing test disproves it.

**Model answer.** "The claim says: every integer has this property. That is a promise about infinitely many numbers. A test checks the promise for one number. A million tests check it for a million numbers, and infinitely many numbers remain that nobody looked at. The promise could be broken at any of them. Here is a real case: the formula n squared plus n plus forty-one gives a prime number for n equal to zero, one, two, and so on up to thirty-nine. Forty tests pass. At n equal to forty it gives forty-one times forty-one, which is not prime. In the other direction the situation is different. A promise about every integer is broken as soon as one integer breaks it. So one failing test, on an input that the claim really covers, is enough to say that the claim is false. Passing tests are evidence. A failing test is a verdict. To get a verdict of 'true' for infinitely many cases, you need an argument that talks about an arbitrary case, and that is a proof. There is one exception: if an argument shows that only finitely many cases are really different, then checking all of those is a proof."

A good spoken answer has these parts: what the claim promises, what a test covers, one concrete case where many tests passed and the claim was false, why one failure is enough, and what replaces testing.

### Practice 5 (coding)

Write a function `find_counterexample(hypothesis, conclusion, domain)` that returns the first x in the domain with the hypothesis true and the conclusion false, or `None` if there is none. Use it on five claims, and say what each answer establishes.

**Worked solution.**

<!-- run:010-18 -->
```python
def find_counterexample(hypothesis, conclusion, domain):
    for x in domain:
        if hypothesis(x) and not conclusion(x):
            return x
    return None

def is_prime(m):
    if m < 2:
        return False
    d = 2
    while d * d <= m:
        if m % d == 0:
            return False
        d += 1
    return True

always = lambda n: True

print("n*n + n + 41 is prime, n in 0..99:           ", find_counterexample(always, lambda n: is_prime(n * n + n + 41), range(100)))
print("n odd implies n*n odd, n in -999..999:       ", find_counterexample(lambda n: n % 2 == 1, lambda n: (n * n) % 2 == 1, range(-999, 1000)))
print("2**n >= n*n, n in 0..99:                     ", find_counterexample(always, lambda n: 2**n >= n * n, range(100)))
print("n prime implies n odd, n in 0..99:           ", find_counterexample(is_prime, lambda n: n % 2 == 1, range(100)))
print("n prime implies n odd, n in 3..99:           ", find_counterexample(is_prime, lambda n: n % 2 == 1, range(3, 100)))
print("empty domain:                                ", find_counterexample(always, lambda n: False, []))
```
<!-- out:010-18 -->
```text
n*n + n + 41 is prime, n in 0..99:            40
n odd implies n*n odd, n in -999..999:        None
2**n >= n*n, n in 0..99:                      3
n prime implies n odd, n in 0..99:            2
n prime implies n odd, n in 3..99:            None
empty domain:                                 None
```

1. `def find_counterexample(hypothesis, conclusion, domain):` takes two predicates and a collection of candidates. The loop visits each x in order. `if hypothesis(x) and not conclusion(x):` is the definition of a counterexample: hypothesis true, conclusion false. `return x` hands back the first one and ends the function. If the loop finishes without finding one, `return None` hands back Python's value for "nothing".
2. `is_prime` is the function from the induction section. `always = lambda n: True` is a hypothesis that every input satisfies; it is used for claims with no "if" part.
3. Claim 1, "n² + n + 41 is prime" on 0 to 99: the answer is 40. Settled: the claim "for every natural number n" is false.
4. Claim 2, "if n is odd then n² is odd" on -999 to 999: the answer is `None`. The run establishes the claim for those 1,999 integers. It does not establish it for every integer; the proof in the section on the contrapositive does.
5. Claim 3, "2ⁿ ≥ n²" on 0 to 99: the answer is 3 (`8 ≥ 9` is false). Settled: false for "every natural number". The investigation above shows what is true in its place.
6. Claim 4, "if n is prime then n is odd" on 0 to 99: the answer is 2. Settled: false. The number 2 is prime and even.
7. Claim 5, the prime claim tested on 3 to 99: the answer is `None`. The run establishes that every prime in this finite range is odd. It does not repair the false claim about all primes: the search no longer includes 2, where that claim fails. The different claim "every prime greater than 2 is odd" is true, but this finite range alone does not prove it.
8. The empty domain returns `None` even for a conclusion that is always false. A universal claim whose entire domain is empty is true: there is no element that can violate it (lesson 009). This establishes no claim about inputs outside that empty domain. `None` from this function means "no counterexample among the candidates that were tried". It establishes the universal claim if those candidates exhaust its domain and the predicates faithfully express it. Otherwise it establishes only the tested cases.

### Practice 6 (machine learning)

The function ReLU, used in neural networks, is `relu(x) = max(0, x)`: it keeps a positive input and replaces a negative input by zero. (a) Decide whether `relu(a + b) = relu(a) + relu(b)` for all real numbers a and b. (b) Prove that `relu(a + b) ≤ relu(a) + relu(b)` for all real numbers a and b.

**Worked solution.**

**In Python, line by line.** The first part uses individual numbers. The NumPy part stores many numbers in **arrays**, ordered collections of entries. Corresponding entries of `x` and `y` form one pair. A comparison such as `x > 0` produces one Boolean (`True` or `False`) per entry. On these Boolean arrays, `&` means "and for each pair of entries" and `|` means "or for each pair of entries". Keep each comparison in parentheses. Python's `and` and `or` ask for a single truth value of an operand; they do not combine these arrays entry by entry.

`((x > 0) & (y < 0))` marks pairs with positive x and negative y. `((x < 0) & (y > 0))` marks the reverse. The `|` joins those two possibilities into `opposite_signs`; a zero input satisfies neither. `np.sum` adds all entries, counting each `True` as 1 and each `False` as 0. Thus `np.sum(left == right)` counts equal pairs. `np.array_equal(left != right, opposite_signs)` returns one Boolean: do the two arrays have the same shape and agree at every entry? Here it checks whether the equality failures are exactly the opposite-sign pairs. `int` and `bool` convert the NumPy results to ordinary Python values for printing (source 11).

<!-- run:010-19 -->
```python
import numpy as np

def relu(x):
    return max(0, x)

values = range(-6, 7)
pairs = [(a, b) for a in values for b in values]

additive_fail = [(a, b) for a, b in pairs if relu(a + b) != relu(a) + relu(b)]
bound_fail = [(a, b) for a, b in pairs if not relu(a + b) <= relu(a) + relu(b)]
print("pairs tested:", len(pairs))
print("relu(a + b) == relu(a) + relu(b) fails on", len(additive_fail), "pairs; first:", additive_fail[0])
a, b = additive_fail[0]
print("  a =", a, " b =", b, " relu(a + b) =", relu(a + b), " relu(a) + relu(b) =", relu(a) + relu(b))
print("relu(a + b) <= relu(a) + relu(b) fails on", len(bound_fail), "pairs")

rng = np.random.default_rng(1)
x = rng.integers(-1000, 1001, size=100000)
y = rng.integers(-1000, 1001, size=100000)
left = np.maximum(0, x + y)
right = np.maximum(0, x) + np.maximum(0, y)
print("random integer pairs:", x.size)
print("  equality holds on", int(np.sum(left == right)), "of them")
print("  inequality holds on", int(np.sum(left <= right)), "of them")
opposite_signs = ((x > 0) & (y < 0)) | ((x < 0) & (y > 0))
print("  pairs with opposite signs:", int(np.sum(opposite_signs)))
print("  equality fails exactly on the pairs with opposite signs:", bool(np.array_equal(left != right, opposite_signs)))
```
<!-- out:010-19 -->
```text
pairs tested: 169
relu(a + b) == relu(a) + relu(b) fails on 72 pairs; first: (-6, 1)
  a = -6  b = 1  relu(a + b) = 0  relu(a) + relu(b) = 1
relu(a + b) <= relu(a) + relu(b) fails on 0 pairs
random integer pairs: 100000
  equality holds on 50151 of them
  inequality holds on 100000 of them
  pairs with opposite signs: 49849
  equality fails exactly on the pairs with opposite signs: True
```

(a) The claim "for all real a and b, relu(a + b) = relu(a) + relu(b)" is false.

1. The first part of the program tries every pair of integers from -6 to 6: 169 pairs. `additive_fail` lists the pairs where the two sides differ: 72 of them. The first is a = -6, b = 1.
2. Check it by hand. Hypothesis: -6 and 1 are real numbers. Left side: `relu(-6 + 1) = relu(-5) = max(0, -5) = 0`. Right side: `relu(-6) + relu(1) = 0 + 1 = 1`. `0 = 1` is false. A valid counterexample, so the claim is false. One counterexample settles it.

(b) *To show:* `relu(a + b) ≤ relu(a) + relu(b)`. *May assume:* a and b are real numbers. *Method:* first two small facts about relu, each by cases; then cases on which value the left side takes.

3. Fact 1: for every real x, `relu(x) ≥ x`. Case x ≥ 0: `relu(x) = x`, and `x ≥ x`. Case x < 0: `relu(x) = 0`, and `0 > x`. The two cases cover every real x.
4. Fact 2: for every real x, `relu(x) ≥ 0`. Case x ≥ 0: `relu(x) = x ≥ 0`. Case x < 0: `relu(x) = 0 ≥ 0`.
5. Let a and b be arbitrary real numbers. Let `R = relu(a) + relu(b)`.
6. `R ≥ a + b`. (Add Fact 1 for a and Fact 1 for b: `relu(a) ≥ a` and `relu(b) ≥ b`.)
7. `R ≥ 0`. (Add Fact 2 for a and Fact 2 for b: `relu(a) ≥ 0` and `relu(b) ≥ 0`, and `0 + 0 = 0`.)
8. `relu(a + b)` is the larger of 0 and a + b, so it equals one of them. If it equals a + b, step 6 gives `relu(a + b) ≤ R`. If it equals 0, step 7 gives `relu(a + b) ≤ R`. (Two cases that cover both possibilities.)
9. So `relu(a + b) ≤ relu(a) + relu(b)` for all real a and b.

10. What the program adds. Its line "fails on 0 pairs" tests the inequality on 169 integer pairs. The NumPy part draws 100,000 random pairs of integers between -1000 and 1000 with a fixed seed. `np.maximum(0, t)` applies `max(0, ·)` to every entry of an array at once. The inequality holds on all 100,000. The equality holds on 50,151 of them, and the last line reports that the equality fails exactly on the 49,849 pairs whose two numbers have opposite signs.
11. What the program establishes: (a) is settled by one failing pair. (b) is supported by 100,169 trials (169 grid pairs plus 100,000 random draws, which can repeat pairs) and proved by steps 3 to 9. The proof covers every pair of real numbers, including the non-integers that the program never tried.
12. Why it matters. Call a function f additive when `f(a + b) = f(a) + f(b)` for all inputs. If f and g are both additive, then applying one after the other is additive again: `g(f(a + b)) = g(f(a) + f(b)) = g(f(a)) + g(f(b))`, using first the property of f and then the property of g. So a chain made only of additive functions computes an additive function, however long the chain is. Part (a) shows that ReLU is not additive, so placing it between layers lets a network compute functions that no chain of additive functions can. [Chapter 3](../../../tutorial/03_neural_networks_from_zero.md) introduces ReLU as `max(0, z)` for its first neuron.

### Practice 7 (harder: induction with a longer step)

Prove by induction: for every positive integer n, `1² + 2² + … + n² = n(n+1)(2n+1)/6`.

**Worked solution.** Let `T_n = 1² + 2² + … + n²` and let P(n) be `T_n = n(n+1)(2n+1)/6`.

*Base case, P(1).* Left side: `T_1 = 1² = 1`. Right side: `1 × 2 × 3/6 = 6/6 = 1`. Equal. P(1) holds.

*Inductive step.* *To show:* `T_(k+1) = (k+1)(k+2)(2k+3)/6`. (This is the formula with n replaced by k + 1: `(k + 1) + 1 = k + 2` and `2(k + 1) + 1 = 2k + 3`.) *May assume:* k is an integer, k ≥ 1, and `T_k = k(k+1)(2k+1)/6`.

1. `T_(k+1) = T_k + (k+1)²`. (Definition of the sum: one more term.)
2. `T_(k+1) = k(k+1)(2k+1)/6 + (k+1)²`. (Induction hypothesis; the one place where it is used.)
3. `(k+1)² = 6(k+1)²/6`. (Multiply and divide by the nonzero constant 6.)
4. `T_(k+1) = [k(k+1)(2k+1) + 6(k+1)²]/6`. (Add fractions with the same denominator.)
5. `k(k+1)(2k+1) + 6(k+1)² = (k+1)[k(2k+1) + 6(k+1)]`. (Take out the common factor k + 1.)
6. `k(2k+1) = 2k² + k` and `6(k+1) = 6k + 6`. (Distributive law.) Their sum is `2k² + 7k + 6`.
7. `(k+2)(2k+3) = 2k² + 3k + 4k + 6 = 2k² + 7k + 6`. (Distributive law.) So `2k² + 7k + 6 = (k+2)(2k+3)`.
8. `T_(k+1) = (k+1)(k+2)(2k+3)/6`. (Substitute steps 5, 6 and 7 into step 4.) This is the target, P(k+1).

*Conclusion.* P(1) holds, and P(k) implies P(k+1) for every k ≥ 1. By induction the formula holds for every positive integer n.

<!-- run:010-20 -->
```python
from fractions import Fraction

print(" n   sum of squares   n(n+1)(2n+1)/6   equal")
total = 0
for n in range(1, 8):
    total += n * n
    formula = Fraction(n * (n + 1) * (2 * n + 1), 6)
    print(f"{n:2}   {total:14}   {str(formula):14}   {total == formula}")

import sympy
k = sympy.symbols("k", positive=True, integer=True)
assumed = k * (k + 1) * (2 * k + 1) / 6
next_value = assumed + (k + 1) ** 2
claimed = (k + 1) * (k + 2) * (2 * k + 3) / 6
print("6 * (T_k + (k+1)^2) expanded:", sympy.expand(6 * next_value))
print("(k+1)(k+2)(2k+3) expanded:   ", sympy.expand(6 * claimed))
print("factor(2*k**2 + 7*k + 6) =", sympy.factor(2 * k**2 + 7 * k + 6))
print("difference:", sympy.simplify(next_value - claimed))
```
<!-- out:010-20 -->
```text
 n   sum of squares   n(n+1)(2n+1)/6   equal
 1                1   1                True
 2                5   5                True
 3               14   14               True
 4               30   30               True
 5               55   55               True
 6               91   91               True
 7              140   140              True
6 * (T_k + (k+1)^2) expanded: 2*k**3 + 9*k**2 + 13*k + 6
(k+1)(k+2)(2k+3) expanded:    2*k**3 + 9*k**2 + 13*k + 6
factor(2*k**2 + 7*k + 6) = (k + 2)*(2*k + 3)
difference: 0
```

9. The table checks the formula for n = 1 to 7 with exact fractions. `total += n * n` is short for `total = total + n * n`: add the next square to the running sum. The first row is the base case.
10. The SymPy lines check the algebra of the step: `6 × (T_k + (k+1)²)` and `(k+1)(k+2)(2k+3)` expand to the same formula, `2*k**3 + 9*k**2 + 13*k + 6`. `factor(2*k**2 + 7*k + 6)` returns `(k + 2)*(2*k + 3)`, which is step 7. The difference of the two sides is `0`.
11. Check with numbers: k = 2. `T_2 = 1 + 4 = 5`, and the formula gives `2 × 3 × 5/6 = 5`. Then `T_3 = 5 + 9 = 14`, and the target formula gives `3 × 4 × 7/6 = 14`.
12. Gap test: the induction hypothesis is used (step 2); the only division is by the constant 6; the target was written before the step began; the base case and the step both start at 1.

### Practice 8 (harder: what a search can prove)

Consider the claim: "there exist positive integers a, b, c, d and e with `a⁵ + b⁵ + c⁵ + d⁵ = e⁵`." Is it true? What would settle it?

**Worked solution.**

1. The claim is a "there exists" claim. One witness settles it as true. No proof by argument is needed if a witness can be shown and checked.
2. A search is the right tool. Trying every choice of four numbers up to 150 one after another would take far too many steps, so the program below first stores every sum of two fifth powers, and then, for each e and each stored sum, asks whether the rest `e⁵ - (a⁵ + b⁵)` is also a stored sum.

<!-- run:010-17 -->
```python
limit = 150
fifth = [n**5 for n in range(limit + 1)]

pair_sums = {}
for a in range(1, limit + 1):
    for b in range(a, limit + 1):
        pair_sums[fifth[a] + fifth[b]] = (a, b)
print("pairs (a, b) with 1 <= a <= b <= 150 stored:", len(pair_sums))

found = []
for e in range(1, limit + 1):
    for total, (a, b) in pair_sums.items():
        rest = fifth[e] - total
        if rest in pair_sums:
            c, d = pair_sums[rest]
            if b <= c:
                found.append((a, b, c, d, e))
print("solutions of a^5 + b^5 + c^5 + d^5 = e^5 with a <= b <= c <= d and e <= 150:", found)
a, b, c, d, e = found[0]
print(a**5, "+", b**5, "+", c**5, "+", d**5, "=", a**5 + b**5 + c**5 + d**5)
print("e^5 =", e**5, "  equal:", a**5 + b**5 + c**5 + d**5 == e**5)
```
<!-- out:010-17 -->
```text
pairs (a, b) with 1 <= a <= b <= 150 stored: 11325
solutions of a^5 + b^5 + c^5 + d^5 = e^5 with a <= b <= c <= d and e <= 150: [(27, 84, 110, 133, 144)]
14348907 + 4182119424 + 16105100000 + 41615795893 = 61917364224
e^5 = 61917364224   equal: True
```

3. `fifth = [n**5 for n in range(limit + 1)]` is the list of fifth powers from 0⁵ to 150⁵, so that `fifth[n]` is n⁵.
4. `pair_sums = {}` creates an empty **dictionary**: a container that stores a value under a key and finds it again quickly. The two loops store, under the key `a⁵ + b⁵`, the pair `(a, b)`, for all `1 ≤ a ≤ b ≤ 150`. For a = 1 there are 150 choices of b; for a = 2 there are 149; this continues down to one choice for a = 150. Thus there are `150 + 149 + … + 1 = 150 × 151 / 2 = 11,325` candidate pairs. The program reports 11,325 stored sums too. A repeated dictionary key would replace an earlier pair instead of adding a key. The equal counts therefore show that no two candidate pairs have the same sum of fifth powers at this bound.
5. The second pair of loops takes each e from 1 to 150 and each stored sum (`pair_sums.items()` gives every key together with its stored pair), computes `rest = fifth[e] - total`, and tests `rest in pair_sums`. If the rest is also a stored sum, its stored pair is read as `(c, d)`. Every stored pair was made with its first entry no greater than its second: `range(a, limit + 1)` starts b at a. Thus the first pair has `a <= b`, and the retrieved pair has `c <= d`. The test `b <= c` supplies the middle link, giving `a <= b <= c <= d`. The five numbers are then added to `found`. This nondecreasing order avoids listing rearrangements of the same four bases.
6. The program prints one solution: `(27, 84, 110, 133, 144)`.
7. The last lines verify it with exact integer arithmetic: `14348907 + 4182119424 + 16105100000 + 41615795893 = 61917364224`, and `144⁵ = 61917364224`. Python integers are exact at any size, so this equality is not an approximation.
8. What this establishes. The claim is true: the witness is `27⁵ + 84⁵ + 110⁵ + 133⁵ = 144⁵`, and the check in step 7 is a complete proof of the "there exists" claim. Anyone can repeat it by multiplying. It also refutes the "for every" claim "a sum of four positive fifth powers is never a fifth power": one counterexample.
9. What establishes completeness at this bound? Step 4 shows that every candidate pair survives in the dictionary. In a positive solution, a⁵ is less than e⁵ because the other three fifth powers are positive; thus a < e. The same holds for b, c and d. So e ≤ 150 bounds all four bases by 150 too. Sort those bases as a ≤ b ≤ c ≤ d; the loops visit this e and the pair (a, b), find (c, d) under the complementary sum, and pass the test b ≤ c. Thus the search misses no sorted solution with e ≤ 150. With this argument, the single printed solution is the only sorted solution in that range. It does not establish uniqueness for larger e.
10. Compare with the previous practice items. A search over only part of a domain can refute a "for every" claim, but cannot prove it. An exhaustive finite search with a coverage argument can prove a claim on its whole finite domain. For a "there exists" claim, one checked witness proves it. Know which kind of claim you have before you decide what a result means.

## Notebook

The companion notebook follows this lesson in order and lets you change the marked inputs within each cell's stated conditions: [notebooks/prereq_steps/pq010_proofs_and_counterexamples.ipynb](../../../notebooks/prereq_steps/pq010_proofs_and_counterexamples.ipynb). Each code cell is preceded by what it does, a line to say aloud and a prediction prompt, and is followed by what to notice. Values that you can change are marked `# <- edit me`. The notebook draws the six figures of this lesson, adds a counterexample-search plot and a "tests before the first failure" plot that you can change, and ends with five exercises with worked answers that run. The paired file `pq010_proofs_and_counterexamples.py` beside it holds the same cells as plain Python text.

The temporary figure files stay available after the last exercise, so you can return to an earlier cell and rerun it. Keep the setup cell's `tmp` object alive: do not assign another value to `tmp`, run `del tmp`, or call `tmp.cleanup()` while you still need the figures. Removing the last reference to that object can delete its folder; `tmp.cleanup()` deletes it explicitly. If the files have been removed, or after restarting the kernel, run Step 0 again before any figure cell; it recreates the files and the `show` function. Python cleans up the temporary folder during normal kernel shutdown (source 10).

## Sources

Sources 1–9 and the secondary pages below were opened on 2026-12-08, and the sentence that supports each use was found on them. Source 10 was reopened and sources 11–12 were opened on 2026-12-09.

**Primary sources**

1. Richard Hammack, *Book of Proof*, third edition (2018; edition 3.4 issued 2025), Chapters 4 "Direct Proof", 5 "Contrapositive Proof", 6 "Proof by Contradiction", 7 "Proving Non-Conditional Statements", 9 "Disproof" and 10 "Mathematical Induction". https://richardhammack.github.io/BookOfProof/ (accessed 2026-12-08; the full text is the file `Main.pdf` linked from that page). The standard text for the mathematics of this lesson: the definitions of even, odd and "a divides b" (Definitions 4.1, 4.2 and 4.4), the outline of a direct proof and the use of cases (sections 4.3 and 4.4), the outline of a contrapositive proof and the reminder that the converse is not equivalent (section 5.1), the outline of a proof by contradiction and the proof that √2 is irrational (section 6.1), if-and-only-if proofs (section 7.1), counterexamples and the example "n² − n + 11 is prime", which fails at n = 11 (section 9.1), and proof by induction (section 10.1). Used in every step-by-step part.
2. Python Software Foundation, *The Python Language Reference*, version 3.13, "Expressions", section "Binary arithmetic operations". https://docs.python.org/3.13/reference/expressions.html (accessed 2026-12-08). States that "The modulo operator always yields a result with the same sign as its second operand (or zero)", that floor division of integers "results in an integer", and the identity `x == (x//y)*y + (x%y)`. Used wherever `%` and `//` test evenness, divisibility and last digits, including for negative integers.
3. Python Software Foundation, *The Python Standard Library*, version 3.13, "math — Mathematical functions": `math.isqrt` and `math.gcd`. https://docs.python.org/3.13/library/math.html (accessed 2026-12-08). Describes `isqrt(n)` as "the greatest integer a such that a² ≤ n" and `gcd` as the largest positive integer that divides all arguments. Used in the part on contradiction.
4. Python Software Foundation, *The Python Standard Library*, version 3.13, "fractions — Rational numbers", and "Built-in Types", `float.as_integer_ratio`. https://docs.python.org/3.13/library/fractions.html and https://docs.python.org/3.13/library/stdtypes.html (accessed 2026-12-08). State that a `Fraction` is kept in lowest terms, that `Fraction(1.1)` "is not exactly equal to 11/10", and that a float has "a pair of integers whose ratio is exactly equal to the original float". Used for "every finite float is a fraction" in the part on contradiction.
5. Python Software Foundation, *The Python Standard Library*, version 3.13, "Built-in Functions": `sum`, `range`, `all`, `any`, `next`. https://docs.python.org/3.13/library/functions.html (accessed 2026-12-08). Used in the part on the finite check and in the searches. Reopened 2026-12-08: `next` says "Retrieve the next item" and documents `StopIteration` when no default is supplied and the iterator is exhausted.
6. SymPy Development Team, *SymPy 1.14.0 documentation*, tutorial page "Simplification": `expand`, `factor`, `simplify`. https://docs.sympy.org/latest/tutorials/intro-tutorial/simplification.html (accessed 2026-12-08; the page header reads "SymPy 1.14.0 documentation", the version installed here). States that `expand()` expands polynomial expressions, that `factor()` "takes a polynomial and factors it into irreducible factors over the rational numbers", and that `simplify()` "attempts to apply all of these functions in an intelligent way". The guide "Assumptions" of the same documentation, https://docs.sympy.org/latest/guides/assumptions.html (accessed 2026-12-08), shows symbols declared with `positive=True` and `integer=True`. Used to check the algebra steps of the proofs.
7. NumPy Developers, *NumPy v2.5 Manual*: `numpy.maximum`, `numpy.random.default_rng` and `numpy.random.Generator.integers`. https://numpy.org/doc/2.5/reference/generated/numpy.maximum.html , https://numpy.org/doc/2.5/reference/random/generator.html and https://numpy.org/doc/2.5/reference/random/generated/numpy.random.Generator.integers.html (accessed 2026-12-08). Describe `maximum` as the "Element-wise maximum of array elements" and `integers` as returning "random integers from low (inclusive) to high (exclusive)". Used in Practice 6.

8. SymPy Development Team, *Introduction*, https://docs.sympy.org/latest/tutorials/intro-tutorial/intro.html (opened 2026-12-08): "manipulate irrational numbers exactly using SymPy". Supports the distinction between symbolic calculation and floating-point approximation.
9. Python Software Foundation, *Built-in Types*, https://docs.python.org/3.13/library/stdtypes.html (reopened 2026-12-08): "`not` has a lower priority than non-Boolean operators" and "updating a key does not affect the order". The operator table in https://docs.python.org/3.13/reference/expressions.html#operator-precedence (reopened 2026-12-08) places `%` before comparisons and comparisons before `not`. Used in the contrapositive snippet and the dictionary coverage argument.
10. Python Software Foundation, *Python 3.13: tempfile — Generate temporary files and directories*, https://docs.python.org/3.13/library/tempfile.html#tempfile.TemporaryDirectory (opened 2026-12-09): "The directory can be explicitly cleaned up by calling the `cleanup()` method"; implicit cleanup also occurs "during interpreter shutdown". Supports the notebook's figure-file lifetime and rerun instructions.

11. NumPy Developers, *NumPy v2.5 Manual*, [logical_and](https://numpy.org/doc/2.5/reference/generated/numpy.logical_and.html), [logical_or](https://numpy.org/doc/2.5/reference/generated/numpy.logical_or.html), [sum](https://numpy.org/doc/2.5/reference/generated/numpy.sum.html) and [array_equal](https://numpy.org/doc/2.5/reference/generated/numpy.array_equal.html) (opened 2026-12-09). The first two pages describe `&` and `|` as a "shorthand" on "boolean ndarrays". `sum` gives "Sum of array elements over a given axis"; `array_equal` gives "True if two arrays have the same shape and elements, False otherwise." Used in Practice 6.
12. NumPy Developers, *NumPy v2.5 Manual*, [exp](https://numpy.org/doc/2.5/reference/generated/numpy.exp.html) (opened 2026-12-09): "For real input, exp(x) is always positive." Supports the mathematical exponential in the attention preview; the linked line-by-line lesson's L2.5–L2.6 explain the weighting steps and machine underflow.

**Secondary sources to expand with**

- Richard Hammack, *Book of Proof*, the exercises of Chapters 4 to 10; by the book's own statement, odd-numbered problems have complete proofs in its Solutions section. The best next step after this lesson: write the proof, then compare. https://richardhammack.github.io/BookOfProof/
- Albert R. Meyer and Adam Chlipala, *Mathematics for Computer Science* (MIT OpenCourseWare 6.042J, Spring 2015): a full course with an open textbook whose first third covers "definitions, proofs, sets, functions, relations"; it adds induction as used for programs. https://ocw.mit.edu/courses/6-042j-mathematics-for-computer-science-spring-2015/
- This program's own next steps: [Math Foundations 1, unit 12](../../../tutorial/00_math_foundations_1_numbers_algebra_functions.md) for contradiction and induction in the main course's notation, and [Computer science foundations 1](../../../tutorial/00_cs_foundations_1_complexity_and_data_structures.md) for induction and invariants as correctness proofs of data structures.

**Unverified**

- The identity `27⁵ + 84⁵ + 110⁵ + 133⁵ = 144⁵` of Practice 8 is verified here by exact integer arithmetic. Its history is not verified: it is usually credited to L. J. Lander and T. R. Parkin (1966) as a counterexample to a conjecture of Euler, but the journal page (American Mathematical Society) refused the request (HTTP 403) on 2026-12-08, so the lesson states no attribution.
- The sentence "every even integer greater than 2 is a sum of two primes" is used in the first step-by-step part only as an example of a statement for which this lesson has no proof. Its status in current mathematics was not looked up.
- That the polynomial `n² + n + 41` is prime for n = 0 to 39 and not prime at n = 40 is computed in the lesson (snippet 010-12). Any attribution of this polynomial to a person was not looked up and is not stated.

[Previous lesson](009_sets_intervals_and_logic.md) · [Next lesson](011_polynomials_factoring_and_domains.md) · [Course map](../../COURSE_MAP.md)
