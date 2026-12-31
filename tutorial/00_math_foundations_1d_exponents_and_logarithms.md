# Math 1D: Exponents, roots and logarithms, one idea at a time

> **Level:** 101. Assumes [Arithmetic 1A](00_math_foundations_1a_arithmetic.md): multiplication (unit 6), division (unit 7), fractions (units 12–17), decimals (unit 18), and stored floats (unit 31). Units 25–29 of 1A met powers, roots and scientific notation briefly; this lesson starts them again from the beginning and goes much further. No algebra beyond 1A is assumed.
> **Goal:** Compute powers, roots and logarithms by hand and in Python, say every piece of notation aloud, derive each rule from a written-out example, and read the exponents and logarithms that appear in machine-learning numbers: scientific notation, bits, softmax, cross-entropy, perplexity and log-scaled axes.
> **Code:** [exp_log_steps.py](../code/math/exp_log_steps.py) and [tests](../code/math/test_math_exp_log_steps.py). Author evidence: runs/math_exp_log_20261208/ (local/historical artifact omitted). · notebook: [notebooks/nb00m_1d_exponents_and_logarithms.ipynb](../notebooks/nb00m_1d_exponents_and_logarithms.ipynb)
> **Time:** One section per sitting, about 30–45 minutes each. A section is finished when you can redo its worked example on paper and rebuild its Python from a blank file.

This lesson is the slow bridge into [Math 1, Chapter D](00_math_foundations_1_numbers_algebra_functions.md#exponentials). Math 1 states the definitions of exponentials and logarithms in a few lines each, then proves their laws. That is the right speed for a review. It is too fast for a first meeting. Here every idea gets its own section, and each section uses only ideas from the sections before it.

Why spend this long on exponents and logarithms? Because they are everywhere in the rest of the program. A Transformer turns scores into probabilities with the exponential function. Its training loss is a logarithm. Its parameter count, its training cost and its learning rate are all written in scientific notation. A learning-rate sweep is spaced on a logarithmic scale. If these ideas are shaky, every later chapter costs twice the effort.

**How each concept is taught.** Every section has the same seven parts, in the same order:

1. **In plain words.** The idea in ordinary sentences, before any symbol.
2. **Say it aloud.** The exact words to speak when you read the notation and the Python. If you cannot say a line aloud, you cannot yet read it.
3. **How to think.** The questions to ask yourself, in order, when you meet the idea in a new problem.
4. **Worked by hand.** A small example with every step written out.
5. **Python, line by line.** The idea rebuilt in code, starting with plain loops before any library call. Each line is explained. You predict the output first. The real output follows, labelled **[run here]**.
6. **Common mistake.** A tempting error and a concrete way to catch it.
7. **✅ Check yourself.** A question with a worked solution hidden under a fold. Attempt it on paper first.

**How to run the Python.** Create your lesson folder once, from the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/start.py day0/math_foundations_1d_exponents_and_logarithms
```

That command creates `work/day0/math_foundations_1d_exponents_and_logarithms/` with a `log.md`, a `notes.md` and a `code/` folder. For each Python block, type it (typing, not pasting, is how the syntax becomes yours) into a file such as `work/day0/math_foundations_1d_exponents_and_logarithms/code/snippet.py`. Then run it:

```bash
OMP_NUM_THREADS=4 .venv/bin/python work/day0/math_foundations_1d_exponents_and_logarithms/code/snippet.py
```

Every Python block stands alone. It needs nothing from an earlier block. Write your expected output on paper first, then run the file and compare line by line. A mismatch is the most useful thing that can happen: it shows exactly where your picture and Python disagree.

Longer tables come from the lesson's script, `code/math/exp_log_steps.py`. Each subcommand prints one transcript quoted below. It reads no files and writes no files, except the `figures` subcommand, which writes one picture into the folder you name. Every output in this lesson was produced on the laptop CPU with Python 3.13.5. Saved copies live in the author evidence folder linked above. The tests in `code/math/test_math_exp_log_steps.py` rerun every Python block and every script command in this lesson and fail if any pasted output changes.

## Reading route

- [L.1 Repeated multiplication: base, exponent, power](#power)
- [L.2 Python's `**` and `pow`, and the `^` trap](#python-power)
- [L.3 Exponent 1 and exponent 0](#zero-one)
- [L.4 The product rule: same base, add the exponents](#product-rule)
- [L.5 The quotient rule: same base, subtract the exponents](#quotient-rule)
- [L.6 A power of a power, and a power of a product](#power-rule)
- [L.7 Negative exponents are repeated division](#negative)
- [L.8 Powers of ten and scientific notation](#scientific)
- [L.9 Powers of two and bits](#bits)
- [L.10 Roots undo powers; fractional exponents](#roots)
- [L.11 Exponential growth and decay](#growth)
- [L.12 The number e from compound growth](#e)
- [L.13 The logarithm asks “which exponent?”](#log)
- [L.14 The log rules come from the exponent rules](#log-rules)
- [L.15 Change of base](#change-base)
- [L.16 Multiplying many probabilities: underflow and the log fix](#underflow)
- [L.17 Logs below one, at zero and of negative numbers](#log-domain)
- [L.18 Nats and bits](#nats-bits)
- [L.19 Where this shows up later](#later)

## 🔬 Do: how many probabilities can a float product survive?

Question: a language model gives each observed next word a probability, a number between 0 and 1, **given all the words before it**. Multiplying these conditional probabilities gives the probability of that word sequence. If every word gets probability 0.1, how many words can the sentence have before Python's float product prints exactly `0.0`? Can a logarithm predict that number before you run any loop?

**Prediction: ____** Write it in your log before continuing. Write a number of factors for p = 0.1, and one sentence of reasoning. You do not need to know logarithms yet. A rough argument with powers of ten (L.8) is enough: 0.1 multiplied by itself k times is 10 to the power minus k.

Hypothesis to test (from L.16): a loop that multiplies k copies of p reaches 0.0 at the same k as an exact product rounded only once. That baseline rounds to zero when p to the power k is at most half of the smallest positive float, 2 to the power −1074. Logarithms turn that condition into a formula for k. The loop rounds after every multiplication; the experiment tests whether those earlier roundings change the result.

Design. The variable you change is the probability p. The script tries p = 0.5, 0.3, 0.1, 0.01, 0.001, 0.6 and 0.9. The control is the method: the same loop multiplies 1.0 by p until the product is 0.0, and stops after 20,000 factors. The baseline is the log formula's prediction. The metric is the number of factors k at which the product first prints `0.0`, compared with the predicted k. There are no seeds and no sampling. Each count is deterministic, so a rerun gives identical numbers and there is no error bar from randomness. The variance source is rounding: every multiplication rounds to the nearest float, and that rounding can move the observed count away from the exact formula. The spread between predicted and observed counts, across the values of p, is the error measure to report.

Run this command only after your prediction is in the log. Section L.16 reads the table with you.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/exp_log_steps.py experiment
```

Copy the output into `work/day0/math_foundations_1d_exponents_and_logarithms/notes.md`. Then try your own values with `--p 0.2 0.05 0.51` and record whether the pattern holds.

What would change your mind? If the observed count differed from the predicted count by more than one factor for any p at or below 0.5, the hypothesis that rounding barely matters is wrong. If any p produced a product that never reaches 0.0, the hypothesis is wrong for that p, and you must explain why. What this experiment does not show: it says nothing about real language models, which use log probabilities precisely to avoid this problem (L.16). It also tests seven values of p, which proves nothing about every p.

<a id="power"></a>
## L.1 Repeated multiplication: base, exponent, power

**Prerequisites.** Multiplication from [Arithmetic 1A unit 6](00_math_foundations_1a_arithmetic.md#multiplication). For the Python: `print`, names such as `result = 1`, and a `for` loop over `range(...)`. If `range` is new, read [Math 1B P.1](00_math_foundations_1b_prime_numbers.md#python-loops) first.

**In plain words.** We often multiply the same number by itself several times. Two times two times two times two times two is one example. Writing all the copies is slow and easy to miscount. So mathematics has a short form: write the repeated number once, and write the number of copies small and raised, to its upper right. The repeated number is the **base**. The number of copies is the **exponent**. The result of the multiplication is the **power**. In $2^5 = 32$, the base is 2, the exponent is 5, and 32 is the fifth power of 2.

> **Mental model:** An exponent is a counter. It counts how many copies of the base sit in a row of multiplications. It is not a number you multiply by.

**Say it aloud.**

- $2^5$ is read “two to the fifth” or “two to the power five”.
- $3^2$ is read “three squared”. The name comes from area: a square with side 3 has area $3^2 = 9$.
- $3^3$ is read “three cubed”. A cube with side 3 has volume $3^3 = 27$.
- $a^n$ is read “a to the n” or “a to the power n”. The letters stand for any base a and any count n.
- `2 ** 5` in Python is read “two to the power five”. The double star `**` is Python's power operator.

**How to think.** When you meet a power, ask in order:

1. Which number repeats? That is the base, the large number.
2. How many copies? That is the exponent, the small raised number.
3. Write out the copies with multiplication signs between them.
4. Multiply from left to right, keeping a running total.
5. Count your copies again. Does the count equal the exponent?

**Worked by hand.** Compute $3^4$. The base is 3 and the exponent is 4, so write four copies: $3 \times 3 \times 3 \times 3$. Multiply left to right. The first two copies give $3 \times 3 = 9$. The third copy gives $9 \times 3 = 27$. The fourth copy gives $27 \times 3 = 81$. So $3^4 = 81$. Count the copies used: four. Now $10^3 = 10 \times 10 \times 10 = 1000$. For base 10 the exponent counts the zeros after the 1: three copies, three zeros.

**Python, line by line.**

```python
base = 3
exponent = 4
result = 1
for step in range(exponent):
    result = result * base
    print("after", step + 1, "copies:", result)
print(result, 3 * 3 * 3 * 3, 3 ** 4)
```

**What each line does.**

1. `base = 3` stores the repeated number under the name `base`.
2. `exponent = 4` stores the number of copies.
3. `result = 1` starts the running total at 1. Multiplying by 1 changes nothing, so 1 is the neutral starting value for a product. (Starting at 0 would be wrong: every product would stay 0.)
4. `for step in range(exponent):` repeats the indented lines once per copy. `range(4)` gives `step` the values 0, 1, 2, 3: four repetitions.
5. `result = result * base` multiplies one more copy of the base into the total.
6. `print(...)` shows the total after each copy. `step + 1` counts copies from 1 instead of 0.
7. The last line compares three routes to the same number: the loop, the written-out product, and Python's `**` operator.

**Predict, then run.** Write the five output lines on paper before running.

**[run here]**

```text
after 1 copies: 3
after 2 copies: 9
after 3 copies: 27
after 4 copies: 81
81 81 81
```

**Common mistake: reading the exponent as a multiplier.** It is tempting to read $3^4$ as $3 \times 4 = 12$. Catch it two ways. First, write out the copies: four threes multiplied together. Second, estimate: $3 \times 3 \times 3$ alone is already 27, which is bigger than 12, so 12 cannot be right. In Python, `3 * 4` and `3 ** 4` differ by one star and give 12 and 81.

### ✅ Check yourself

1. Compute $5^3$ and $2^6$ by writing out the copies. Then say how many zeros $10^6$ has, and why.

<details><summary>Worked solution</summary>

$5^3 = 5 \times 5 \times 5$. First $5 \times 5 = 25$, then $25 \times 5 = 125$. $2^6 = 2 \times 2 \times 2 \times 2 \times 2 \times 2$: the running totals are 2, 4, 8, 16, 32, 64, so $2^6 = 64$. $10^6$ is six copies of 10 multiplied together. Each multiplication by 10 shifts the digits one place left and adds one zero, so $10^6 = 1{,}000{,}000$ has six zeros.

</details>

Next: [L.2 Python's `**` and `pow`, and the `^` trap](#python-power).

<a id="python-power"></a>
## L.2 Python's `**` and `pow`, and the `^` trap

**Prerequisites.** L.1.

**In plain words.** Python has two ways to write a power: the operator `**` and the function `pow`. Both give the same answer. Many other places write powers with a caret, `^`: calculators, spreadsheets, and math typed in plain text, such as `2^5`. Python does **not**. In Python `^` is a different operation, called **bitwise exclusive or** (XOR). It works on the binary digits of whole numbers. With integer operands it can silently give an unintended result. With a float operand, such as `2.0 ^ 3`, it raises `TypeError`. Two more facts about `**` matter. It binds more tightly than a minus sign written in front, so `-3 ** 2` means “minus (three squared)”. And a chain `2 ** 3 ** 2` is worked from the right: `2 ** (3 ** 2)`. ([The power operator](https://docs.python.org/3/reference/expressions.html#the-power-operator), [Binary bitwise operations](https://docs.python.org/3/reference/expressions.html#binary-bitwise-operations) and [Operator precedence](https://docs.python.org/3/reference/expressions.html#operator-precedence) [from docs])

> **Mental model:** In Python, power is `**`, always. A `^` in Python code is a bit operation, and a sign that someone copied math notation without translating it.

**Say it aloud.**

- `2 ** 3` is read “two to the power three”.
- `pow(2, 3)` is read “pow of two and three”, meaning two to the power three.
- `2 ^ 3` is read “two XOR three”, short for “two exclusive-or three”. It is not a power.
- `-3 ** 2` is read “minus, three squared”. `(-3) ** 2` is read “minus three, squared”.

**How to think.** When you translate a power from paper into Python, ask:

1. Did I write `**`? A `^` is wrong in Python even though it is right in plain-text math.
2. Is there a minus sign in front of the base? If the base itself is negative, put it in parentheses.
3. Are there two `**` in a row? Python works them from the right. Add parentheses to say what you mean.
4. Is the answer a whole number (`int`) or a decimal (`float`)? A whole-number base with a positive whole-number exponent gives an `int`. A float base gives a `float`.

**Worked by hand.** What does `2 ^ 3` compute? XOR compares two numbers written in **binary**, the number system with only the digits 0 and 1 (L.9 teaches it fully). In binary the places are worth 1, 2, 4, 8 from the right, just as decimal places are worth 1, 10, 100. Two is `10` in binary (one 2, no 1). Three is `11` (one 2, one 1). XOR writes 1 in each place where the two numbers differ and 0 where they agree. The 2s place agrees (both 1), so it gets 0. The 1s place differs (0 and 1), so it gets 1. The result is binary `01`, which is 1. So `2 ^ 3` is 1, not 8. Similarly ten is `1010` and two is `0010`. They differ only in the 8s place, so `2 ^ 10` is binary `1000`, which is 8, not 1024. Now precedence: `-3 ** 2` squares first, $3^2 = 9$, then applies the minus: $-9$. And `2 ** 3 ** 2` works from the right: $3^2 = 9$, then $2^9 = 512$. Grouping the other way gives $(2^3)^2 = 8^2 = 64$.

**Python, line by line.**

```python
print(2 ** 3, pow(2, 3))
print(2 ^ 3, 2 ^ 10)
print(-3 ** 2, (-3) ** 2)
print(2 ** 3 ** 2, (2 ** 3) ** 2)
print(type(2 ** 3), type(2.0 ** 3))
```

**What each line does.**

1. Two ways to compute two to the power three.
2. The `^` trap: two XOR three, and two XOR ten.
3. A minus sign in front of the base, without and with parentheses.
4. A chain of two powers, as Python groups it and grouped the other way.
5. `type(...)` reports what kind of value Python made: `int` for a whole number, `float` for a decimal number.

**Predict, then run.** Write the five lines. The second and third lines are the ones people get wrong.

**[run here]**

```text
8 8
1 8
-9 9
512 64
<class 'int'> <class 'float'>
```

**Common mistake: typing `^` for a power.** `2 ^ 10` prints 8 with no error or warning. Catch it with a size check: two to the power ten must be larger than two times ten, which is 20, so any answer below 20 is impossible. Better still, search your code for `^` before trusting a numeric result.

### ✅ Check yourself

1. Predict each output, then explain it: `print(3 ^ 1, 3 ** 1, -2 ** 4, (-2) ** 4)`.

<details><summary>Worked solution</summary>

`3 ^ 1`: three is binary `11` and one is `01`. They differ only in the 2s place, so the XOR is binary `10`, which is 2. `3 ** 1` is one copy of three: 3. `-2 ** 4` computes $2^4 = 16$ first, then the minus: $-16$. `(-2) ** 4` multiplies four copies of $-2$. Each pair of negatives gives a positive, so the result is $16$. The line prints `2 3 -16 16`.

</details>

Next: [L.3 Exponent 1 and exponent 0](#zero-one).

<a id="zero-one"></a>
## L.3 Exponent 1 and exponent 0

**Prerequisites.** L.1–L.2. Division from [Arithmetic 1A unit 7](00_math_foundations_1a_arithmetic.md#division).

**In plain words.** An exponent of 1 means one copy of the base, so $a^1 = a$. An exponent of 0 means zero copies. What is a product with no factors at all? The counting picture of L.1 cannot answer that. A pattern can. List the powers of 5 from high to low: 125, 25, 5. Each step down in the exponent divides by 5. If the pattern continues one more step, the next value is $5 \div 5 = 1$. So $5^0 = 1$. The same argument works for any base that is not zero, because it divides by the base. The loop of L.1 agrees: it starts at 1, and with zero copies it multiplies nothing in, so it returns the starting 1.

> **Mental model:** Walking down the exponents divides by the base at every step. Exponent 0 is simply where the walk lands after it leaves exponent 1: base divided by base, which is 1.

**Say it aloud.**

- $7^1 = 7$ is read “seven to the first equals seven”.
- $7^0 = 1$ is read “seven to the zero equals one”, or “seven to the zeroth power is one”.
- $a^0 = 1$ for $a \ne 0$ is read “a to the zero equals one, for a not equal to zero”.

**How to think.** Facing an exponent of 0 or 1, ask:

1. Write the powers of the base from a comfortable exponent, such as 3, downward.
2. What operation takes each value to the next one down? Dividing by the base.
3. Continue the pattern to exponent 1, then to exponent 0.
4. Is the base zero? Then the pattern divides by zero and cannot be used. The value of $0^0$ is a convention, not a result of this pattern.

**Worked by hand.** Start at $5^3 = 125$. Divide by 5: $125 \div 5 = 25 = 5^2$. Divide by 5: $25 \div 5 = 5 = 5^1$. Divide by 5 once more: $5 \div 5 = 1$. That step lowers the exponent from 1 to 0, so $5^0 = 1$. For base 10: $10^1 = 10$ is a 1 followed by one zero, and $10^0 = 1$ is a 1 followed by no zeros. Both descriptions agree. For base 1, every power is 1, because multiplying 1 by itself never changes it.

**Python, line by line.**

```python
value = 5 ** 3
exponent = 3
while exponent > 0:
    print("5 **", exponent, "=", value)
    value = value // 5
    exponent = exponent - 1
print("5 **", exponent, "=", value)
print(5 ** 1, 5 ** 0, 1 ** 0, 0 ** 0)
result = 1
for step in range(0):
    result = result * 5
print(result)
```

**What each line does.**

1. Start at five cubed, 125.
2. Keep the current exponent in a name.
3. `while exponent > 0:` repeats the indented block as long as the exponent is above zero.
4. Print the current power.
5. `value // 5` divides by 5. The `//` keeps a whole number, and it is exact here because every value is a multiple of 5.
6. Lower the exponent by one to match the division.
7. After the loop the exponent is 0. Print the value the pattern produced.
8. Python's own answers for exponent 1 and exponent 0, including base 1 and the convention for $0^0$.
9. to 12. The loop of L.1 with zero copies: `range(0)` is empty, so the body never runs and `result` stays 1.

**Predict, then run.** Write all six output lines.

**[run here]**

```text
5 ** 3 = 125
5 ** 2 = 25
5 ** 1 = 5
5 ** 0 = 1
5 1 1 1
1
```

**Common mistake: “zero copies means zero”.** It is tempting to say $5^0 = 0$. Catch it with the pattern: 125, 25, 5, and the next value is $5 \div 5$, not 0. A second check comes in L.4: the rule $5^0 \times 5^2 = 5^{0+2} = 5^2$ only works if $5^0 = 1$. If $5^0$ were 0, the left side would be 0. About $0^0$: Python prints 1 ([Numeric types](https://docs.python.org/3/library/stdtypes.html#numeric-types-int-float-complex) [from docs]: “Python defines `pow(0, 0)` and `0 ** 0` to be `1`”), and many formulas use that convention, but the division pattern cannot justify it, because it would divide by zero. [Arithmetic 1A unit 26](00_math_foundations_1a_arithmetic.md#zero-negative-power) says the same.

### ✅ Check yourself

1. Use the dividing pattern, starting from $9^2 = 81$, to show that $9^0 = 1$. Then give $1^{100}$ and $123^1$.

<details><summary>Worked solution</summary>

$9^2 = 81$. Divide by 9: $81 \div 9 = 9 = 9^1$. Divide by 9 again: $9 \div 9 = 1$, and the exponent has dropped to 0, so $9^0 = 1$. $1^{100}$ is one hundred copies of 1 multiplied together, which is 1. $123^1$ is one copy of 123, which is 123.

</details>

Next: [L.4 The product rule](#product-rule).

<a id="product-rule"></a>
## L.4 The product rule: same base, add the exponents

**Prerequisites.** L.1–L.3.

**In plain words.** When you multiply two powers of the **same** base, you join two rows of copies into one longer row. The number of copies in the long row is the sum of the two counts. So the exponents add. Let us find this from an example before stating it.

> **Mental model:** Two strings of beads, all the same colour. Tie them end to end. The new string has as many beads as the two strings together.

**Say it aloud.**

- $2^3 \times 2^4 = 2^7$ is read “two cubed times two to the fourth equals two to the seventh”.
- $a^m \times a^n = a^{m+n}$ is read “a to the m times a to the n equals a to the m plus n”. The plus sign sits inside the exponent.
- `2 ** 3 * 2 ** 4 == 2 ** 7` is read “two to the three, times two to the four, equals two to the seven?” Python answers `True` or `False`.

**How to think.** Facing a product of powers, ask:

1. Are the bases the same? The rule needs one shared base. $2^3 \times 3^4$ has different bases and does not combine this way.
2. Write out both rows of copies.
3. Count all copies in the joined row.
4. That count is the new exponent. Check: is it the sum of the two old exponents?

**Worked by hand.** Discover the rule. Write $2^3 \times 2^4$ in full:

$$2^3 \times 2^4 = (2 \times 2 \times 2) \times (2 \times 2 \times 2 \times 2).$$

Multiplication can drop the parentheses: the grouping does not change a product. So this is a single row of $3 + 4 = 7$ copies of 2, which is $2^7 = 128$. Check the values: $2^3 = 8$, $2^4 = 16$, and $8 \times 16 = 128$. The same counting works for any base a and any counts m and n: m copies joined to n copies make m + n copies. That is the **product rule**: $a^m \times a^n = a^{m+n}$. It also explains L.3 again: $a^0 \times a^n = a^{0+n} = a^n$, which requires $a^0 = 1$.

**Python, line by line.**

```python
for m in range(1, 4):
    for n in range(1, 3):
        left = 2 ** m * 2 ** n
        right = 2 ** (m + n)
        print(m, n, left, right, left == right)
print(2 ** 3 + 2 ** 4, 2 ** 7)
print(2 ** 3 * 3 ** 4, 6 ** 7)
```

**What each line does.**

1. and 2. Two nested loops try every exponent pair with m from 1 to 3 and n from 1 to 2: six pairs.
3. `left` multiplies the two powers. Python computes each `**` before the `*`.
4. `right` computes the base to the summed exponent. The parentheses make Python add first.
5. Print both and whether they agree.
6. A trap: **adding** powers is not the product rule.
7. Another trap: different bases.

**Predict, then run.** Predict the six `True`/`False` values, then the two trap lines.

**[run here]**

```text
1 1 4 4 True
1 2 8 8 True
2 1 8 8 True
2 2 16 16 True
3 1 16 16 True
3 2 32 32 True
24 128
648 279936
```

**Common mistake: applying the rule to a sum or to different bases.** $2^3 + 2^4$ is $8 + 16 = 24$, not $2^7 = 128$. Adding is not joining rows of multiplied copies. $2^3 \times 3^4 = 8 \times 81 = 648$, which is neither $6^7$ nor $5^7$. Catch both errors by computing each side with small numbers before trusting a simplification.

### ✅ Check yourself

1. Simplify $10^2 \times 10^3$ and say how many zeros the result has. Then decide whether $3^2 \times 3^2 \times 3^2 = 3^6$, and check with values.

<details><summary>Worked solution</summary>

Same base 10, so add the exponents: $10^{2+3} = 10^5 = 100{,}000$, five zeros. Check: $100 \times 1000 = 100{,}000$. For the second, three rows of two copies make six copies, so $3^2 \times 3^2 \times 3^2 = 3^{2+2+2} = 3^6$. Values: $9 \times 9 \times 9 = 729$ and $3^6 = 729$. Yes.

</details>

Next: [L.5 The quotient rule](#quotient-rule).

<a id="quotient-rule"></a>
## L.5 The quotient rule: same base, subtract the exponents

**Prerequisites.** L.1–L.4. Fractions and cancelling from [Arithmetic 1A unit 13](00_math_foundations_1a_arithmetic.md#equivalent).

**In plain words.** Dividing one power by another power of the same base cancels copies. Each copy of the base in the bottom cancels one copy in the top. The copies left over are the top count minus the bottom count. So the exponents subtract.

> **Mental model:** Division removes beads. Start with the top string, take away as many beads as the bottom string has, and count what remains.

**Say it aloud.**

- $\dfrac{2^6}{2^2} = 2^4$ is read “two to the sixth over two squared equals two to the fourth”.
- $\dfrac{a^m}{a^n} = a^{m-n}$, for $a \ne 0$, is read “a to the m over a to the n equals a to the m minus n, for a not zero”.

**How to think.** Facing a quotient of powers, ask:

1. Same base? The rule needs it.
2. Is the base nonzero? Division by zero is not allowed.
3. Write out top and bottom copies. Cancel them in pairs.
4. Count the copies left on top. Is that the top exponent minus the bottom exponent?

**Worked by hand.** Discover the rule with $2^6 \div 2^2$:

$$\frac{2^6}{2^2} = \frac{2 \times 2 \times 2 \times 2 \times 2 \times 2}{2 \times 2}.$$

Each $\frac{2}{2}$ pair equals 1. Cancel two pairs. Four copies of 2 remain on top: $2^4 = 16$. The count is $6 - 2 = 4$. Check with values: $64 \div 4 = 16$. So the **quotient rule** is $a^m / a^n = a^{m-n}$. Two special cases connect to other sections. If the exponents are equal, every copy cancels: $3^5 / 3^5 = 1$, and the rule gives $3^{5-5} = 3^0$, which matches L.3. If the bottom has more copies than the top, the leftover copies are on the bottom: $2^2 / 2^5 = 1/2^3 = 1/8$. The rule then gives $2^{2-5} = 2^{-3}$, a negative exponent. L.7 explains what that means.

**Python, line by line.**

```python
from fractions import Fraction
print(2 ** 6 / 2 ** 2, 2 ** (6 - 2))
print(Fraction(2 ** 6, 2 ** 2))
print(Fraction(3 ** 5, 3 ** 5), 3 ** 0)
print(Fraction(2 ** 2, 2 ** 5))
print(2 ** 6 / 2 ** 2 == 2 ** (6 // 2))
```

**What each line does.**

1. `from fractions import Fraction` loads Python's exact fractions. `Fraction(a, b)` stores a over b exactly, in lowest terms ([Arithmetic 1A unit 12](00_math_foundations_1a_arithmetic.md#fraction-meaning)).
2. Dividing two built-in integers with `/` produces a float, even when the answer is whole, so the first value prints as `16.0` ([Binary arithmetic operations](https://docs.python.org/3/reference/expressions.html#binary-arithmetic-operations) [from docs]). The second uses the rule and stays an `int`. A `Fraction` divided by an integer stays an exact fraction, as L.7 shows.
3. The same quotient as an exact fraction.
4. Equal exponents cancel to 1, matching three to the zero.
5. More copies on the bottom leave a fraction.
6. A wrong rule, dividing the exponents ($6 \div 2 = 3$), tested against the true quotient.

**Predict, then run.** Write five lines. Note where Python prints `16.0` and where it prints `16`.

**[run here]**

```text
16.0 16
16
1 1
1/8
False
```

**Common mistake: dividing the exponents.** It is tempting to write $2^6 / 2^2 = 2^3$, because $6 \div 2 = 3$. The last line above shows that this is false: $64 \div 4 = 16 = 2^4$, while $2^3 = 8$. Catch it by computing the values. The rule subtracts because division removes copies one for one.

### ✅ Check yourself

1. Simplify $10^7 / 10^4$ and $5^3 / 5^3$. Then write $10^2 / 10^5$ as a fraction.

<details><summary>Worked solution</summary>

$10^7 / 10^4 = 10^{7-4} = 10^3 = 1000$. Check: $10{,}000{,}000 \div 10{,}000 = 1000$. $5^3 / 5^3 = 5^0 = 1$: everything cancels. $10^2 / 10^5$: two copies on top cancel two of the five on the bottom, leaving $1/10^3 = 1/1000$.

</details>

Next: [L.6 A power of a power](#power-rule).

<a id="power-rule"></a>
## L.6 A power of a power, and a power of a product

**Prerequisites.** L.1–L.5.

**In plain words.** Raising a power to another power repeats a whole row of copies several times. If one row has m copies and you repeat it n times, you have m times n copies. So the exponents multiply. A related rule: raising a product to a power gives each factor that power. Three copies of $(2 \times 5)$ contain three 2s and three 5s.

> **Mental model:** A power of a power is a rectangle of beads: n rows of m beads each. Count the rectangle by multiplying.

**Say it aloud.**

- $(2^3)^2 = 2^6$ is read “two cubed, all squared, equals two to the sixth”.
- $(a^m)^n = a^{mn}$ is read “a to the m, all to the n, equals a to the m times n”.
- $(ab)^n = a^n b^n$ is read “a times b, all to the n, equals a to the n times b to the n”.

**How to think.** Facing nested powers, ask:

1. Where are the parentheses? $(2^3)^2$ and $2^{(3^2)}$ are different.
2. For $(a^m)^n$: write the inner row once, then repeat it n times. Count copies: m times n.
3. For $(ab)^n$: write n copies of the pair, then sort the factors into a's and b's.
4. Is there a plus sign inside the parentheses? Then neither rule applies.

**Worked by hand.** $(2^3)^2$ means two copies of $2^3$: $(2 \times 2 \times 2) \times (2 \times 2 \times 2)$. That is $2 \times 3 = 6$ copies, so $(2^3)^2 = 2^6 = 64$. Check: $8^2 = 64$. Now $(2 \times 5)^3 = (2 \times 5)(2 \times 5)(2 \times 5)$. Sort the factors: three 2s and three 5s, so it equals $2^3 \times 5^3 = 8 \times 125 = 1000$. Check: $10^3 = 1000$. Finally the trap: $(2 + 3)^2 = 5^2 = 25$, while $2^2 + 3^2 = 4 + 9 = 13$. A power does not spread over addition.

**Python, line by line.**

```python
print((2 ** 3) ** 2, 2 ** (3 * 2), 2 ** (3 ** 2))
print((2 * 5) ** 3, 2 ** 3 * 5 ** 3)
print((2 + 3) ** 2, 2 ** 2 + 3 ** 2)
print((10 ** 2) ** 3 == 10 ** 6)
```

**What each line does.**

1. A power of a power, the rule's prediction, and the different expression two to the power (three squared).
2. A power of a product, computed directly and factor by factor.
3. The trap: a power of a sum against the sum of powers.
4. The rule for base 10.

**Predict, then run.** Write four lines.

**[run here]**

```text
64 64 512
1000 1000
25 13
True
```

**Common mistake: $(a+b)^2 = a^2 + b^2$.** This is false, as $25 \ne 13$ shows. Write $(a+b)^2 = (a+b)(a+b)$ and multiply out: $a^2 + ab + ba + b^2 = a^2 + 2ab + b^2$. The middle term $2ab$ is what the shortcut forgets. Catch the error by substituting small numbers such as 2 and 3.

### ✅ Check yourself

1. Compute $(10^2)^3$ with the rule and say how many zeros it has. Compute $(3 \times 4)^2$ two ways. Is $(1 + 1)^3$ equal to $1^3 + 1^3$?

<details><summary>Worked solution</summary>

$(10^2)^3 = 10^{2 \times 3} = 10^6 = 1{,}000{,}000$, six zeros. $(3 \times 4)^2 = 12^2 = 144$, and $3^2 \times 4^2 = 9 \times 16 = 144$. They agree. $(1+1)^3 = 2^3 = 8$, but $1^3 + 1^3 = 2$. Not equal: a power does not spread over a sum.

</details>

Next: [L.7 Negative exponents](#negative).

<a id="negative"></a>
## L.7 Negative exponents are repeated division

**Prerequisites.** L.3 and L.5. Reciprocals from [Arithmetic 1A unit 17](00_math_foundations_1a_arithmetic.md#fraction-divide).

**In plain words.** Keep walking the pattern of L.3 below zero. Each step down still divides by the base. From $2^0 = 1$, the next step is $1 \div 2 = 1/2$, then $1/4$, then $1/8$. So a negative exponent means **repeated division**: start at 1 and divide by the base that many times. In symbols, $a^{-n} = 1/a^n$ for $a \ne 0$. The number $1/a^n$ is the **reciprocal** of $a^n$: the number that multiplies $a^n$ to give 1. A negative exponent does not make the result negative. For a base above 1, it makes the result a fraction between 0 and 1.

> **Mental model:** A positive exponent counts multiplications by the base. A negative exponent counts divisions by the base. Zero counts neither.

**Say it aloud.**

- $2^{-3} = \frac{1}{8}$ is read “two to the minus three equals one eighth”.
- $a^{-n} = \frac{1}{a^n}$ is read “a to the minus n equals one over a to the n”.
- $10^{-3} = 0.001$ is read “ten to the minus three equals one thousandth”.
- `2 ** -3` in Python is read “two to the power minus three”.

**How to think.** Facing a negative exponent, ask:

1. Is the base nonzero? Dividing by zero is not allowed, so $0^{-1}$ has no value.
2. Drop the minus sign and compute the positive power.
3. Take its reciprocal: one over that power.
4. Sanity check: for a base above 1, the answer must lie between 0 and 1.

**Worked by hand.** Continue the powers of 2 downward: $2^2 = 4$, $2^1 = 2$, $2^0 = 1$, $2^{-1} = 1 \div 2 = \frac{1}{2}$, $2^{-2} = \frac{1}{2} \div 2 = \frac{1}{4}$, $2^{-3} = \frac{1}{4} \div 2 = \frac{1}{8}$. The rule gives the same: $2^{-3} = 1/2^3 = 1/8$. For base 10: $10^{-1} = 0.1$, $10^{-2} = 0.01$, $10^{-3} = 0.001$. The quotient rule agrees: $2^2 / 2^5 = 2^{2-5} = 2^{-3}$, and L.5 found that this quotient is $1/8$. The product rule still works with negative exponents: $2^{-1} \times 2^3 = 2^{-1+3} = 2^2 = 4$. Check: $\frac{1}{2} \times 8 = 4$.

**Python, line by line.** First a loop that divides, with exact fractions, then Python's own `**`.

```python
from fractions import Fraction
base = 2
value = Fraction(1)
for count in range(1, 4):
    value = value / base
    print("divided by", base, count, "times:", value)
print(2 ** -3, Fraction(1, 2 ** 3))
print(10 ** -3, 2 ** -1 * 2 ** 3)
try:
    print(0 ** -1)
except ZeroDivisionError as err:
    print("ZeroDivisionError:", err)
```

**What each line does.**

1. Load exact fractions.
2. and 3. Start from the base 2 and the value 1 as an exact `Fraction`.
4. Repeat three times.
5. Divide once more by the base. Fractions stay exact.
6. Show the value after each division.
7. Python's `**` with a negative exponent returns a float, 0.125. The exact fraction is one eighth.
8. Ten to the minus three as a float, and the product rule with a negative exponent.
9. to 12. `try:` runs a line that might fail. `except ZeroDivisionError as err:` catches that specific failure and stores its message in `err`, so the program prints the message instead of stopping.

**Predict, then run.** Write six lines, including the error message (guess its wording).

**[run here]**

```text
divided by 2 1 times: 1/2
divided by 2 2 times: 1/4
divided by 2 3 times: 1/8
0.125 1/8
0.001 4.0
ZeroDivisionError: 0.0 cannot be raised to a negative power
```

The error message says `0.0` although we wrote the whole number 0: Python computes a negative power in floats, which is also why `2 ** -3` printed `0.125`. The script prints the whole pattern for bases 2 and 10, from positive exponents down through zero to negative ones:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/exp_log_steps.py pattern
```

```text
base 2: each step down divides by 2
  2**4   = 16
  2**3   = 8
  2**2   = 4
  2**1   = 2
  2**0   = 1
  2**-1  = 1/2
  2**-2  = 1/4
  2**-3  = 1/8
base 10: each step down divides by 10
  10**3   = 1000
  10**2   = 100
  10**1   = 10
  10**0   = 1
  10**-1  = 1/10
  10**-2  = 1/100
  10**-3  = 1/1000
```

**Common mistake: a negative exponent makes a negative number.** It is tempting to write $2^{-3} = -8$. Catch it with the sanity check: the base is above 1 and the exponent is negative, so the answer must be between 0 and 1. The minus sign in an exponent means “divide”, not “negate”.

### ✅ Check yourself

1. Write $5^{-2}$ and $10^{-1}$ as fractions. Then use the product rule to simplify $10^{-2} \times 10^{5}$ and check with values.

<details><summary>Worked solution</summary>

$5^{-2} = 1/5^2 = 1/25$. $10^{-1} = 1/10 = 0.1$. $10^{-2} \times 10^5 = 10^{-2+5} = 10^3 = 1000$. Check: $\frac{1}{100} \times 100{,}000 = 1000$.

</details>

Next: [L.8 Powers of ten and scientific notation](#scientific).

<a id="scientific"></a>
## L.8 Powers of ten and scientific notation

**Prerequisites.** L.1–L.7. Decimal places from [Arithmetic 1A unit 18](00_math_foundations_1a_arithmetic.md#decimal-place) and stored floats from [unit 31](00_math_foundations_1a_arithmetic.md#represented).

**In plain words.** Machine-learning numbers are often huge or tiny. The Transformer paper reports that training its base model cost about 3,300,000,000,000,000,000 floating-point operations (Table 2 of the paper). Counting those zeros is slow and error-prone. **Scientific notation** writes a number as a **coefficient** between 1 and 10, times a power of ten: $3.3 \times 10^{18}$. The coefficient carries the digits. The exponent carries the size. Python writes the same number as `3.3e18`. Here the letter `e` means “times ten to the power”. It has nothing to do with the number e of L.12.

> **Mental model:** The exponent of ten says how many places to slide the decimal point. Positive: slide right, the number grows. Negative: slide left, the number shrinks.

**Say it aloud.**

- $3.3 \times 10^{18}$ is read “three point three times ten to the eighteenth”. In words, about 3.3 quintillion.
- `3.3e18` is read “three point three e eighteen”, meaning the same number.
- `6.31e+07` is read “six point three one times ten to the seventh”, about 63 million.
- `2.5e-4` is read “two point five times ten to the minus four”, which is 0.00025.
- `f"{x:.2e}"` is read “format x in e notation with two digits after the point”.

**How to think.** To write a number in scientific notation, ask:

1. Where is the first nonzero digit? Put the decimal point just after it. That gives the coefficient, between 1 and 10.
2. How many places did the point move? That count is the size of the exponent.
3. Did the point move left (the original was big)? The exponent is positive. Right (the original was small)? Negative.
4. Check: multiply the coefficient by the power of ten. Do you get the original back?

To multiply or divide numbers in scientific notation, use L.4 and L.5: multiply or divide the coefficients, and add or subtract the exponents.

**Worked by hand.** Write 63,082,496 in scientific notation. That is the parameter count of this program's base Transformer ([Chapter 8 §8.12](08_math_deep_dive.md)). The first digit is 6. Moving the point from the end to just after the 6 moves it 7 places left, so the exponent is +7: $6.3082496 \times 10^7$. Rounded to three significant digits: $6.31 \times 10^7$. Now a small number: 0.00025. The first nonzero digit is 2. The point moves 4 places right to give 2.5, so $0.00025 = 2.5 \times 10^{-4}$. Now divide. How many seconds would $3.3 \times 10^{18}$ operations take at $9.8 \times 10^{13}$ operations per second, the measured matrix-multiply speed of the DGX Spark? Divide the coefficients: $3.3 \div 9.8 \approx 0.3367$. Subtract the exponents: $10^{18-13} = 10^5$. So about $0.3367 \times 10^5 = 3.367 \times 10^4$ seconds, which is about 9.4 hours. This is arithmetic on two quoted numbers. It is not a prediction of how long training would take: the paper counted operations its own way, and real training never runs at full matrix-multiply speed.

**Python, line by line.**

```python
print(3.3e18, f"{3.3e18:,.0f}")
print(f"{63082496:.2e}", f"{63082496:,}")
print(1e3, 10 ** 3, type(1e3), type(10 ** 3))
print(1e23 == 10 ** 23, int(1e23))
seconds = 3.3e18 / 9.8e13
print(f"{seconds:.3e}", f"{seconds / 3600:.1f}")
print(0.1 + 0.2, 0.1 + 0.2 == 0.3)
import math
print(math.isclose(0.1 + 0.2, 0.3))
```

**What each line does.**

1. Python prints a large float in e notation. The format `:,.0f` prints it in full with commas and no decimal places.
2. `:.2e` formats in e notation with 2 digits after the point. `:,` prints a whole number with thousands separators.
3. `1e3` is a float; `10 ** 3` is an int. They print differently.
4. A surprise: `1e23` is a float, and the float nearest to $10^{23}$ is not exactly $10^{23}$. `int(...)` shows the whole number the float really stores. Python's int `10 ** 23` is exact.
5. and 6. The division from the worked example, then the same time in hours (3600 seconds per hour).
7. The classic float surprise: 0.1 and 0.2 are stored as nearby binary values, so their sum is not exactly the stored 0.3 ([Arithmetic 1A unit 31](00_math_foundations_1a_arithmetic.md#represented)).
8. and 9. `math.isclose(a, b)` asks whether two floats agree to about 9 significant digits (its default relative tolerance is $10^{-9}$; [math.isclose](https://docs.python.org/3/library/math.html#math.isclose) [from docs]). Use it instead of `==` for floats.

**Predict, then run.** Write seven lines. Line 4 is hard; guess.

**[run here]**

```text
3.3e+18 3,300,000,000,000,000,000
6.31e+07 63,082,496
1000.0 1000 <class 'float'> <class 'int'>
False 99999999999999991611392
3.367e+04 9.4
0.30000000000000004 False
True
```

**Common mistake: misreading e notation.** People read `3.3e18` as “3.3 followed by 18 zeros”, or as 3.3 times the number e to the 18th. Both are wrong. It is $3.3 \times 10^{18}$: 33 followed by 17 zeros, a 19-digit number. Catch it by counting digits: $10^{18}$ is a 1 followed by 18 zeros, which has 19 digits, and multiplying by 3.3 keeps 19 digits. A second mistake is comparing floats with `==`. Catch it by asking whether either side came from float arithmetic. If so, use `math.isclose`.

### ✅ Check yourself

1. Write 0.00042 and 213,000,000 in scientific notation and in Python e notation. (The paper's big model has 213 million parameters, Table 3.) Then compute $\dfrac{2.3 \times 10^{19}}{3.3 \times 10^{18}}$ by hand: the paper's training cost for the big model divided by that for the base model (Table 2).

<details><summary>Worked solution</summary>

0.00042: the first nonzero digit is 4. Moving the point 4 places right gives 4.2, so $4.2 \times 10^{-4}$, written `4.2e-4`. 213,000,000: moving the point 8 places left gives 2.13, so $2.13 \times 10^8$, written `2.13e8`. The division: coefficients $2.3 \div 3.3 \approx 0.697$, exponents $10^{19-18} = 10^1$. The result is about $0.697 \times 10 = 6.97$. The big model cost about 7 times as many operations as the base model.

</details>

Next: [L.9 Powers of two and bits](#bits).

<a id="bits"></a>
## L.9 Powers of two and bits

**Prerequisites.** L.1–L.8.

**In plain words.** A **bit** is a single binary digit: 0 or 1. With one bit you can make 2 different patterns. Each extra bit doubles the number of patterns, because every old pattern can be followed by a 0 or by a 1. So n bits make $2^n$ patterns. Eight bits form a **byte**, which has $2^8 = 256$ patterns. That is why a byte stores a whole number from 0 to 255. A lucky fact links base 2 to base 10: $2^{10} = 1024$, which is close to $10^3 = 1000$. So $2^{20} \approx 10^6$ and $2^{30} \approx 10^9$. Storage sizes use both bases, with different names. A **kilobyte** (kB) is 1000 bytes, using the metric prefix kilo $= 10^3$. A **kibibyte** (KiB) is 1024 bytes $= 2^{10}$. Likewise a megabyte (MB) is $10^6$ bytes, a mebibyte (MiB) $2^{20}$ bytes, a gigabyte (GB) $10^9$ bytes and a gibibyte (GiB) $2^{30}$ bytes. ([Prefixes for binary multiples](https://physics.nist.gov/cuu/Units/binary.html), NIST [from docs])

> **Mental model:** Each bit is a fork in a road. One fork gives 2 routes, two forks give 4, ten forks give 1024. The number of routes doubles at every fork.

**Say it aloud.**

- $2^{10} = 1024 \approx 10^3$ is read “two to the tenth is one thousand twenty-four, approximately ten cubed”. The symbol $\approx$ is read “is approximately”.
- `0b1010` is read “binary one zero one zero”, which is ten.
- KiB is read “kibibyte”; GiB is read “gibibyte”.

**How to think.** Facing a question about bits or binary sizes, ask:

1. Am I counting patterns? n bits give $2^n$.
2. Which prefix: metric (powers of 10, kB, MB, GB) or binary (powers of 2, KiB, MiB, GiB)?
3. How big is the gap? $2^{10}/10^3 = 1.024$, a 2.4 % gap. At $2^{30}$ the gap has grown to about 7.4 %.
4. To read binary: the places are worth 1, 2, 4, 8, 16, … from the right. Add the place values where a 1 sits.

**Worked by hand.** List the patterns of 1, 2 and 3 bits. One bit: `0`, `1`, two patterns. Two bits: take each one-bit pattern and add a `0` or a `1`: `00`, `10`, `01`, `11`, four patterns. Three bits: eight patterns. The counts 2, 4, 8 are $2^1, 2^2, 2^3$. Now read binary `1010`: from the right the places are worth 1, 2, 4, 8. There are 1s in the 8s place and the 2s place, so `1010` is $8 + 2 = 10$. Finally, why does a “16 GB” memory show as about 14.9 in a tool that counts in GiB? Because $16 \times 10^9 \div 2^{30} = 16 \times 10^9 \div 1{,}073{,}741{,}824 \approx 14.9$.

**Python, line by line.**

```python
patterns = [""]
for bit in range(1, 4):
    patterns = [p + "0" for p in patterns] + [p + "1" for p in patterns]
    print(bit, "bits:", len(patterns), "patterns", patterns if bit <= 2 else "")
print(2 ** 8, 2 ** 10, 10 ** 3, 2 ** 10 / 10 ** 3)
print(2 ** 30, 2 ** 30 / 10 ** 9)
print(bin(10), int("1010", 2))
print(round(16e9 / 2 ** 30, 2))
```

**What each line does.**

1. Start with one empty pattern: zero bits make one pattern, matching $2^0 = 1$.
2. Add one bit at a time, three times.
3. Make two copies of every old pattern, one ending in `0` and one in `1`. The bracket form `[p + "0" for p in patterns]` builds a new list by applying `p + "0"` to every `p`; `+` between two lists joins them.
4. Print the count, and the patterns themselves for up to two bits.
5. A byte's pattern count, and the 1024-versus-1000 comparison.
6. The gap between $2^{30}$ and $10^9$.
7. `bin(10)` writes ten in binary, with the prefix `0b`. `int("1010", 2)` reads the text `1010` as a base-2 numeral.
8. 16 GB expressed in GiB, rounded to two decimal places.

**Predict, then run.** Write seven lines.

**[run here]**

```text
1 bits: 2 patterns ['0', '1']
2 bits: 4 patterns ['00', '10', '01', '11']
3 bits: 8 patterns 
256 1024 1000 1.024
1073741824 1.073741824
0b1010 10
14.9
```

**Common mistake: treating GB and GiB as the same.** A file of $2^{30}$ bytes is 1 GiB but about 1.074 GB. The 7.4 % difference is large enough to matter when you plan whether a model fits in memory. Catch it by reading the unit's prefix and converting with the right power.

### ✅ Check yourself

1. GPT-2 has a vocabulary of 50,257 tokens ([Chapter 14 §14.5](14_tokenization_from_scratch.md)). What is the smallest number of bits that gives every token its own pattern? Answer with a doubling table, not a calculator function.

<details><summary>Worked solution</summary>

Double from 1 until you pass 50,257: $2^{10} = 1024$, $2^{11} = 2048$, $2^{12} = 4096$, $2^{13} = 8192$, $2^{14} = 16{,}384$, $2^{15} = 32{,}768$, $2^{16} = 65{,}536$. Fifteen bits give only 32,768 patterns, too few. Sixteen bits give 65,536, enough. So 16 bits. You have just answered a logarithm question, “which power of 2 reaches 50,257?”, by a table. L.13 names it.

</details>

Next: [L.10 Roots undo powers](#roots).

<a id="roots"></a>
## L.10 Roots undo powers; fractional exponents

**Prerequisites.** L.1–L.9. The principal square root from [Arithmetic 1A unit 27](00_math_foundations_1a_arithmetic.md#roots).

**In plain words.** A power takes a base and produces a result. A **root** goes backwards: it takes the result and finds the base. The **square root** of 9 is 3, because $3^2 = 9$. The **cube root** of 8 is 2, because $2^3 = 8$. In general the **nth root** of y is the number that gives y when raised to the power n. For a square root of a positive number there are two candidates, 3 and −3; the root symbol means the nonnegative one, the **principal** root (1A unit 27). Roots can also be written as **fractional exponents**: $y^{1/2} = \sqrt{y}$ and $y^{1/3} = \sqrt[3]{y}$. The power rule of L.6 forces this: $(y^{1/2})^2 = y^{1/2 \times 2} = y^1 = y$, so $y^{1/2}$ must be the number whose square is y. Then $y^{m/n}$ means the nth root, raised to the power m. In this lesson fractional exponents are used only with a positive base. A negative base needs care, as the Python below shows.

> **Mental model:** A root is the power function run in reverse. The exponent $1/n$ means “undo a power of n”.

What if the exponent cannot be written as a fraction? Such a number is **irrational**; $\sqrt{2}$ is an example. For a positive base b, approach that exponent with fractions that get closer and closer, and define $b^x$ as the value their powers approach. For example, use the finite decimals 1, 1.4, 1.41, 1.414, … to approach $\sqrt{2}$; each decimal is a fraction, so each power already has a meaning. This extends powers to every **real** exponent, every point on the ordinary number line. The exponent rules continue to hold under this extension. [Math 1 §21](00_math_foundations_1_numbers_algebra_functions.md#exponentials) develops it further. L.12–L.15 use this extension when an exponent is not a fraction.

**Say it aloud.**

- $\sqrt{9} = 3$ is read “the square root of nine equals three”.
- $\sqrt[3]{8} = 2$ is read “the cube root of eight equals two”.
- $27^{2/3}$ is read “twenty-seven to the two thirds”.
- `math.sqrt(16)` is read “math dot square root of sixteen”. `16 ** 0.5` is read “sixteen to the power one half”. `math.isqrt(17)` is read “math dot integer square root of seventeen”.

**How to think.** Facing a root or a fractional exponent, ask:

1. Which power am I undoing? The root's index n, or the bottom of the fraction.
2. Guess a candidate and raise it to that power. Does it give the number back?
3. For $y^{m/n}$: take the nth root first, then the mth power. Roots first keeps the numbers small.
4. Is the base negative? Then a real answer may not exist, and Python may return something surprising.
5. Do I need an exact whole number? Then use `math.isqrt` for whole numbers, not a float root.

**Worked by hand.** $27^{2/3}$: the bottom of the fraction is 3, so take the cube root first. Which number cubed gives 27? $3 \times 3 \times 3 = 27$, so $\sqrt[3]{27} = 3$. Then square it: $3^2 = 9$. So $27^{2/3} = 9$. Next, $16^{-1/2}$ combines L.7 and this section: the minus means reciprocal, the one half means square root. $\sqrt{16} = 4$, so $16^{-1/2} = 1/4$. Finally, the integer square root of 17: $4^2 = 16 \le 17$ and $5^2 = 25 > 17$, so the largest whole number whose square fits under 17 is 4.

**Python, line by line.** First the integer square root by a plain loop, then Python's three tools.

```python
import math
n = 17
k = 0
while (k + 1) ** 2 <= n:
    k = k + 1
print("largest k with k*k <= 17:", k, math.isqrt(17))
print(math.sqrt(16), 16 ** 0.5, math.isqrt(16))
print(27 ** (2 / 3), 64 ** (1 / 3), math.cbrt(64))
print(math.sqrt(2) ** 2, math.sqrt(2) ** 2 == 2, math.isclose(math.sqrt(2) ** 2, 2))
big = (10 ** 20 + 1) ** 2
print(math.isqrt(big), int(math.sqrt(big)))
print((-8) ** (1 / 3), math.cbrt(-8))
```

**What each line does.**

1. Load the `math` module, Python's library of mathematical functions.
2. to 5. Climb k from 0 while the next whole number's square still fits under n. When the loop stops, k is the integer square root.
6. Compare with `math.isqrt`, which computes the same thing exactly for any size of whole number.
7. Three ways to take the square root of 16. The first two return floats; `math.isqrt` returns an int.
8. Fractional exponents as floats, and `math.cbrt`, the cube-root function (added in Python 3.11; [math](https://docs.python.org/3/library/math.html#math.cbrt) [from docs]).
9. Float rounding: the stored square root of 2 is not exact, so squaring it misses 2 slightly. `math.isclose` is the right comparison.
10. and 11. A 41-digit perfect square. `math.isqrt` finds its root exactly. `math.sqrt` works in floats, which keep only about 16 significant digits (53 binary digits; [Floating-Point Arithmetic: Issues and Limitations](https://docs.python.org/3/tutorial/floatingpoint.html) [from docs]), so its answer loses the final `1`.
12. A negative base with a fractional exponent.

**Predict, then run.** Write six lines. Lines 3 to 6 each contain a surprise.

**[run here]**

```text
largest k with k*k <= 17: 4 4
4.0 4.0 4
8.999999999999998 3.9999999999999996 4.0
2.0000000000000004 False True
100000000000000000001 100000000000000000000
(1.0000000000000002+1.7320508075688772j) -2.0
```

Read the surprises. `27 ** (2 / 3)` prints 8.999999999999998, not 9, and `64 ** (1 / 3)` is not exactly 4. The cause is the same: `2 / 3` and `1 / 3` are stored as floats slightly different from two thirds and one third, and the power inherits that error. `math.cbrt` computes a cube root directly and gives 4.0. The worked example's exact answer, 9, came from taking the cube root of 27 exactly by hand. The big square shows why prime-testing code uses `math.isqrt` ([Math 1B P.9](00_math_foundations_1b_prime_numbers.md#isqrt)). The last line is the strangest. Python's `**` with a negative float base and a non-whole exponent returns a **complex number**, a kind of number outside the ordinary number line, which Math 1 introduces in its [complex numbers section](00_math_foundations_1_numbers_algebra_functions.md#complex). The `j` marks its imaginary part. The real cube root of −8 is −2, and `math.cbrt(-8)` returns it.

**Common mistake: `64 ** 1/3`.** Without parentheses Python computes `64 ** 1` first (power binds tighter than division) and then divides by 3, giving 21.333…. Catch it by always writing fractional exponents in parentheses: `64 ** (1 / 3)`. Better, for a cube root, use `math.cbrt`.

### ✅ Check yourself

1. By hand, compute $8^{2/3}$ and $100^{-1/2}$. Then predict what Python prints for `16 ** 1/2` and explain.

<details><summary>Worked solution</summary>

$8^{2/3}$: cube root first, $\sqrt[3]{8} = 2$ because $2^3 = 8$; then square, $2^2 = 4$. $100^{-1/2}$: $\sqrt{100} = 10$, and the minus sign takes the reciprocal, so $1/10 = 0.1$. `16 ** 1/2` computes `16 ** 1 = 16` first, then `16 / 2`, and prints `8.0`, not 4. The intended square root needs `16 ** (1/2)` or `math.sqrt(16)`.

</details>

Next: [L.11 Exponential growth and decay](#growth).

<a id="growth"></a>
## L.11 Exponential growth and decay

**Prerequisites.** L.1–L.10.

**In plain words.** A quantity grows **linearly** when it adds the same amount at every step: 10, 20, 30, 40. It grows **exponentially** when it multiplies by the same factor at every step: 1, 2, 4, 8. The factor is the **growth factor**. With a factor above 1 the quantity grows; with a factor between 0 and 1 it shrinks, which is called **exponential decay**. After t steps, a start value a with factor b becomes $a \times b^t$. The step count t sits in the exponent. That is the defining feature. In $n^2$, by contrast, the changing number sits in the base; $n^2$ is **quadratic** growth, not exponential.

> **Mental model:** Linear growth climbs stairs of equal height. Exponential growth climbs stairs that double in height every step. Sooner or later the doubling stairs pass any fixed staircase, however tall its steps.

**Say it aloud.**

- $a \times b^t$ is read “a times b to the t”.
- $1024 \times (1/2)^t$ is read “one thousand twenty-four times one half to the t”.
- “Ratio of consecutive terms” means each value divided by the value before it.

**How to think.** To tell what kind of growth a table shows, ask:

1. Subtract each value from the next. Are the differences constant? Then the growth is linear.
2. Divide each value by the one before. Are the ratios constant? Then the growth is exponential, and the ratio is the factor.
3. If neither is constant, try $n^2$: do the differences grow by a constant amount each step?
4. Where will the exponential overtake? Check the table; do not trust the first few rows.

**Worked by hand.** Doubling from 1: 1, 2, 4, 8, 16. Each value is twice the last, so the ratio is always 2. Halving from 1024: 512, 256, 128, … After 10 halvings the value is $1024 \times (1/2)^{10} = 1024 / 1024 = 1$. Now compare $10n$, $n^2$ and $2^n$ at small n. At n = 3: 30, 9, 8. The exponential is last. At n = 6: 60, 36, 64. The exponential is first. At n = 10: 100, 100, 1024. The exponential leads by a factor of ten. Ratios separate the kinds. For $2^n$ the ratio is always 2. For $n^2$ the ratio from 10 to 11 is $121/100 = 1.21$, and it keeps shrinking towards 1.

**Python, line by line.** A plain doubling loop first, then a check of the ratios, then the big table from the script.

```python
value = 1
for step in range(1, 6):
    value = value * 2
    print("step", step, "value", value)
squares = [n ** 2 for n in range(10, 14)]
ratios = [round(squares[i + 1] / squares[i], 3) for i in range(3)]
print(squares, ratios)
print(len(str(2 ** 1000)))
import math
print(2.0 ** 1000)
for attempt in ["math.exp(1000)", "2.0 ** 1024"]:
    try:
        eval(attempt)
    except OverflowError as err:
        print(attempt, "-> OverflowError:", err)
```

**What each line does.**

1. to 4. Start at 1 and double five times, printing each step.
5. The squares of 10, 11, 12, 13.
6. Each square divided by the one before, rounded to 3 decimal places.
7. Print the squares and their ratios.
8. Python's whole numbers (`int`) have no size limit. $2^{1000}$ is computed exactly; `len(str(...))` counts its digits.
9. Load `math`.
10. The same power as a float. Floats have a largest value, about $1.8 \times 10^{308}$, and $2^{1000}$ is still below it.
11. to 14. Two calculations whose float results would exceed that limit. `eval(text)` runs a short piece of Python written as text; here it lets one loop try both calculations. Each raises an `OverflowError`, which the `except` line catches and prints.

**Predict, then run.** Write ten lines. How many digits does $2^{1000}$ have? (Hint for L.14: about $1000 \times 0.30103$.)

**[run here]**

```text
step 1 value 2
step 2 value 4
step 3 value 8
step 4 value 16
step 5 value 32
[100, 121, 144, 169] [1.21, 1.19, 1.174]
302
1.0715086071862673e+301
math.exp(1000) -> OverflowError: math range error
2.0 ** 1024 -> OverflowError: (34, 'Numerical result out of range')
```

The two error messages differ in wording but mean the same thing: the true result is larger than the largest float. Python's whole numbers would hold $2^{1024}$ exactly; Python's floats cannot. ([Numeric types](https://docs.python.org/3/library/stdtypes.html#numeric-types-int-float-complex): “Integers have unlimited precision”; [sys.float_info](https://docs.python.org/3/library/sys.html#sys.float_info): `max`; [math](https://docs.python.org/3/library/math.html), implementation note: `OverflowError` “for results that overflow” [from docs]) Now the comparison table:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/exp_log_steps.py growth
```

```text
  n   10*n   n**2                    2**n
  1     10      1                       2
  2     20      4                       4
  3     30      9                       8
  4     40     16                      16
  5     50     25                      32
  6     60     36                      64
  7     70     49                     128
  8     80     64                     256
 10    100    100                   1,024
 20    200    400               1,048,576
 30    300    900           1,073,741,824
 40    400   1600       1,099,511,627,776
 50    500   2500   1,125,899,906,842,624
 64    640   4096  18,446,744,073,709,551,616
2**n stays ahead of n**2 from n = 5 (checked up to n = 200)
2**n stays ahead of 10*n from n = 6 (checked up to n = 200)
```

The last two lines come from a loop that checks every n up to 200. A table cannot prove that $2^n$ stays ahead forever. [Math 1's induction section](00_math_foundations_1_numbers_algebra_functions.md#contradiction) proves results of this kind for every n. The doubling and halving loop prints a second table:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/exp_log_steps.py doubling
```

```text
step  doubling from 1  halving from 1024
   0                1               1024
   1                2                512
   2                4                256
   3                8                128
   4               16                 64
   5               32                 32
   6               64                 16
   7              128                  8
   8              256                  4
   9              512                  2
  10             1024                  1
```

The figure below draws the first table for n from 0 to 20. On the left, with an ordinary (linear) y-axis, $2^n$ dwarfs the others; matplotlib even writes `1e6` above the axis, meaning “multiply every tick label by $10^6$” ([ScalarFormatter](https://matplotlib.org/stable/api/ticker_api.html#matplotlib.ticker.ScalarFormatter) [from docs]). On the right the y-axis is **logarithmic**: equal distances mean equal *ratios*, so each tick is ten times the one below ([Axis scales](https://matplotlib.org/stable/users/explain/axes/axes_scales.html) [from docs]). On that axis $2^n$ becomes a straight line, because it multiplies by the same factor at every step. L.13 explains why. To redraw it into your own folder, run `OMP_NUM_THREADS=4 .venv/bin/python code/math/exp_log_steps.py figures --out-dir work/day0/math_foundations_1d_exponents_and_logarithms/figures`.

![10n, n squared and 2 to the n for n from 0 to 20, on a linear y-axis (left) and a log y-axis (right)](figures/math1d_growth.png)

**Common mistake: calling any fast growth exponential.** $n^2$ grows fast too, but it is quadratic: its ratio of consecutive terms falls towards 1. Catch the difference with the ratio test from the How to think list. A second mistake is assuming a float can hold any number Python's ints can. Catch it by remembering the limit near $1.8 \times 10^{308}$: `math.exp(710)` already overflows.

### ✅ Check yourself

1. A value starts at 1000 and halves at every step. After how many steps is it first below 1? Answer with a halving table. Then use the ratio test to decide whether 3, 12, 27, 48 is exponential.

<details><summary>Worked solution</summary>

Halve: 500, 250, 125, 62.5, 31.25, 15.625, 7.8125, 3.90625, 1.953125, 0.9765625. The tenth value is the first below 1, so 10 steps. Check: $1000 / 2^{10} = 1000/1024 \approx 0.977$. For 3, 12, 27, 48 the ratios are $12/3 = 4$, $27/12 = 2.25$, $48/27 \approx 1.78$: not constant, so not exponential. The values are $3n^2$ for n = 1, 2, 3, 4, a quadratic.

</details>

Next: [L.12 The number e](#e).

<a id="e"></a>
## L.12 The number e from compound growth

**Prerequisites.** L.1–L.11.

**In plain words.** Imagine a bank that pays 100 % interest per year. Put in 1 coin. If it pays once at the end of the year, you have $1 + 1 = 2$ coins. If it pays half the rate twice a year, each payment multiplies your balance by $1 + \frac{1}{2}$, so you end with $(1.5)^2 = 2.25$. Paying a quarter of the rate four times gives $(1.25)^4 \approx 2.441$. In general, n payments of $\frac{1}{n}$ each give $(1 + \frac{1}{n})^n$. More frequent payments always help, but less and less. The results level off near 2.71828. That limit is the number **e**. Leonhard Euler gave the constant its letter ([DLMF 4.4.17](https://dlmf.nist.gov/4.4) for the limit; [OpenStax, *College Algebra 2e* §6.1](https://openstax.org/books/college-algebra-2e/pages/6-1-exponential-functions) for the name). It is the growth factor of “continuous” compounding. The function $e^x$, also written $\exp(x)$, is the **exponential function**. Softmax, at the heart of every Transformer, is built on it (L.19).

> **Mental model:** e is what a growth of 100 % becomes when it is split into ever smaller pieces that each compound on the last. Splitting helps, but the benefit runs out at about 2.718.

**Say it aloud.**

- $e \approx 2.71828$ is read “e is approximately two point seven one eight two eight”.
- $\left(1 + \frac{1}{n}\right)^n$ is read “one plus one over n, all to the n”.
- $e^x$ is read “e to the x”; $\exp(x)$ is read “exp of x”, the same thing.
- `math.exp(1)` is read “math dot exp of one”.

**How to think.** Facing a limit computed by a loop, ask:

1. What happens to the values as n grows? Do they settle?
2. How close is each value to the claimed limit? Print the gap.
3. Is the computer computing what the formula says? Very large or very small numbers can be rounded away.
4. If a value suddenly jumps or collapses, look for a rounding cause before believing it.

**Worked by hand.** Compute $(1 + \frac14)^4$ by squaring twice. $1.25^2 = 1.5625$. Then $1.5625^2 = 2.44140625$. With monthly payments, n = 12, the value is about 2.613, and with daily payments, n = 365, about 2.715 (the loop below computes both). Each is below e, and each is closer than the one before.

**Python, line by line.**

```python
import math
for n in [1, 2, 4, 12, 365]:
    balance = 1.0
    for payment in range(n):
        balance = balance * (1 + 1 / n)
    print(n, round(balance, 6))
print(math.e, math.exp(1))
```

**What each line does.**

1. Load `math`.
2. Try yearly, half-yearly, quarterly, monthly and daily payments.
3. Start each experiment with 1 coin.
4. and 5. Make n payments, each multiplying the balance by $1 + \frac{1}{n}$. This is the repeated multiplication of L.1, written as a loop.
6. Print n and the final balance, rounded to 6 decimal places.
7. Python's stored value of e, and `math.exp(1)`, which is e to the first power.

**Predict, then run.** Write six lines. Each balance should be larger than the last and below e.

**[run here]**

```text
1 2.0
2 2.25
4 2.441406
12 2.613035
365 2.714567
2.718281828459045 2.718281828459045
```

Now push n much further. The script uses Python's `**` for speed and prints, for each n, the offset that Python actually stores for $(1 + 1/n) - 1$:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/exp_log_steps.py compound
```

```text
                n        stored (1+1/n)-1            n*offset          (1+1/n)**n
                1                     1.0                 1.0                 2.0
                2                     0.5                 1.0                2.25
               10     0.10000000000000009  1.0000000000000009  2.5937424601000023
              100    0.010000000000000009  1.0000000000000009  2.7048138294215285
             1000   0.0009999999999998899  0.9999999999998899  2.7169239322355936
          1000000   9.999999999177334e-07  0.9999999999177334  2.7182804690957534
       1000000000   1.000000082740371e-09   1.000000082740371  2.7182820520115603
    1000000000000   1.000088900582341e-12   1.000088900582341  2.7185234960372378
 1000000000000000  1.1102230246251565e-15  1.1102230246251565   3.035035206549262
10000000000000000                     0.0                 0.0                 1.0
math.e = 2.718281828459045
```

Up to $n = 10^6$ the values creep up towards e from below, as the mathematics says they must: every exact value of $(1 + 1/n)^n$ is less than e. At $n = 10^9$ the printed value, 2.7182820520…, is already slightly *above* e, 2.7182818284…. That is the first sign of trouble. Then the values go badly wrong: at $n = 10^{15}$ the value is about 3.035, far above e, and at $n = 10^{16}$ it collapses to exactly 1.0. Mathematics did not break. The computer stopped computing the formula. Floats near 1 are spaced $2^{-52} \approx 2.22 \times 10^{-16}$ apart (`sys.float_info.epsilon`; [sys.float_info](https://docs.python.org/3/library/sys.html#sys.float_info) [from docs]). So $1 + 1/n$ must be rounded to one of those spaced values, and the second column shows what survives. At $n = 10^{16}$, $1/n = 10^{-16}$ is less than half the spacing, so $1 + 10^{-16}$ rounds to exactly 1.0, and $1.0^n = 1$. At $n = 10^{15}$ the stored offset is $5 \times 2^{-52} \approx 1.11 \times 10^{-15}$, about 11 % too large. For a small positive offset d, rewrite the power as $(1+d)^n=[(1+d)^{1/d}]^{nd}$: the power-of-a-power rule multiplies the exponents $(1/d)(nd)=n$. Read it as “one plus d to the one-over-d, all to the n-times-d”. As d approaches zero, the inner power approaches e by the compound-growth limit. When nd stays bounded, this makes the whole power close to $e^{nd}$. Keep the stored digits until the final rounding: the third column gives $nd = 1.1102230246251565$, and $e^{nd} \approx 3.035$ to three decimal places. If d is zero, handle it directly: $(1+0)^n=1$. The same cause explains the earlier rows. At $n = 10^9$ the stored offset is 1.0000000827 times $10^{-9}$, a little too large, so $n \times d$ is a little above 1 and the result a little above e. At $n = 10^{12}$ the stored offset, 1.0000889 times $10^{-12}$, is wrong in its fifth decimal place, which is why that row is off in the fourth decimal place. The cure is not a bigger n. It is to call `math.exp`, which computes e to full float accuracy by a different method.

**Common mistake: reading `1e5` as “e to the 5”.** In Python, `1e5` is $10^5 = 100{,}000$. The number e is `math.e`, and e to the 5 is `math.exp(5)`. A second mistake is trusting a loop at extreme n. Catch it by printing what the computer stores, as the compound table does.

### ✅ Check yourself

1. Compute $(1 + \frac12)^2$ and $(1 + \frac13)^3$ by hand as exact fractions. Then explain in two sentences why `(1 + 1/10**16) ** 10**16` prints `1.0`.

<details><summary>Worked solution</summary>

$(1 + \frac12)^2 = (\frac32)^2 = \frac94 = 2.25$. $(1 + \frac13)^3 = (\frac43)^3 = \frac{64}{27} \approx 2.370$. Both are below e and increase with n. For the float question: floats near 1 are about $2.22 \times 10^{-16}$ apart, and $10^{-16}$ is less than half that spacing, so `1 + 1/10**16` rounds to exactly 1.0. Then 1.0 raised to any power is 1.0.

</details>

Next: [L.13 The logarithm](#log).

<a id="log"></a>
## L.13 The logarithm asks “which exponent?”

**Prerequisites.** L.1–L.12.

**In plain words.** So far we chose a base and an exponent and computed the power. A **logarithm** answers the reverse question: given the base and the result, what is the exponent? “Which power of 2 gives 8?” The answer is 3, because $2^3 = 8$. We write $\log_2 8 = 3$. The small 2 is the **base** of the logarithm. A logarithm *is* an exponent: the one that turns the base into the given number. Three bases are common. Base 2 counts doublings and bits. Base 10 counts factors of ten, roughly the number of digits. Base e is the **natural logarithm**, written $\ln$; it is the one machine learning uses most. A logarithm is defined for a base that is positive and not 1, and for a positive input number. L.17 explains why.

> **Mental model:** A logarithm counts how many times you must multiply by the base, starting from 1, to reach the number. The count may be a fraction, or negative.

**Say it aloud.**

- $\log_2 8 = 3$ is read “log base two of eight equals three”.
- $\log_{10} 1000 = 3$ is read “log base ten of one thousand equals three”.
- $\ln 10$ is read “natural log of ten”. Some say “L N of ten”.
- $\log_b y = x$ means exactly $b^x = y$. Read both as “b to the x is y”.
- `math.log2(8)`, `math.log10(1000)` and `math.log(10)` are read “math dot log two of eight”, “math dot log ten of one thousand” and “math dot log of ten”. Plain `math.log` is the **natural** log ([math.log](https://docs.python.org/3/library/math.html#math.log) [from docs]).

**How to think.** The upward table below assumes $b>1$ and $y\ge1$. If $0<b<1$, first use the reciprocal base $1/b$ and negate the resulting logarithm. If the target is below 1, search for $1/y$ and negate that answer. Apply both steps if needed. These sign changes follow from the reciprocal rule $b^{-x}=1/b^x$: $\log_2(1/4)=-\log_2 4=-2$ and $\log_{1/2}2=-\log_2 2=-1$. Now ask:

1. What is the base b? What is the target y?
2. Build a table of powers of b: $b^0 = 1$, $b^1$, $b^2$, … Stop when you pass y.
3. Is y in the table? Then its exponent is the answer.
4. If not, y sits between two table entries. The answer lies between their exponents.
5. Refine with finer steps if you need more digits. Check by raising b to your answer.

**Worked by hand.** $\log_2 32$: build the table 1, 2, 4, 8, 16, 32. The value 32 sits at exponent 5, so $\log_2 32 = 5$. $\log_{10} 0.001$: from L.7, $10^{-3} = 0.001$, so the answer is $-3$. $\log_2 10$: the table gives $2^3 = 8 < 10 < 16 = 2^4$, so $\log_2 10$ is between 3 and 4. To get one decimal, try exponents 3.1, 3.2, 3.3, 3.4: $2^{3.3} \approx 9.85$ is still below 10 and $2^{3.4} \approx 10.56$ is above. So $\log_2 10$ is between 3.3 and 3.4. (You can compute $2^{3.3}$ as $2^3 \times 2^{0.3}$ by the product rule, but a fractional power still needs a machine; the point here is the method.) For base 10 there is a digit rule: a whole number with d digits lies between $10^{d-1}$ and $10^d$, so its $\log_{10}$ lies between $d - 1$ and $d$.

**Python, line by line.** First the table you built by hand, then Python's functions.

```python
table = {}
for k in range(11):
    table[2 ** k] = k
print(table[1024], table[8])
target = 10
k = 0
while 2 ** (k + 1) <= target:
    k = k + 1
print("log2 of", target, "is between", k, "and", k + 1)
import math
print(math.log2(1024), math.log2(10))
print(math.log10(1000), math.log10(2))
print(math.log(math.e), math.log(10))
print(2 ** math.log2(10))
```

**What each line does.**

1. `table = {}` makes an empty **dictionary**, a lookup table that maps each key to a value.
2. and 3. For k from 0 to 10, store the power $2^k$ as the key and the exponent k as its value. Looking up a power now returns its exponent.
4. Look up 1024 and 8. This *is* $\log_2$, for numbers in the table.
5. to 8. For a number not in the table, climb k while the next power still fits under the target.
9. Report the bracket.
10. to 13. Python's three logarithm functions: base 2, base 10 and the natural log (base e).
14. Undo the logarithm by raising 2 to it. The result should be 10, up to float rounding.

**Predict, then run.** Write six lines. The natural log of e must be exactly what?

**[run here]**

```text
10 3
log2 of 10 is between 3 and 4
10.0 3.321928094887362
3.0 0.3010299956639812
1.0 2.302585092994046
9.999999999999998
```

The script refines the bracket one decimal digit at a time, for all three bases, with the same rule: keep adding the current step while the power stays at or below the target. It answers “which exponent of 10 gives 2?” and “which exponent of e gives 10?” the same way:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/exp_log_steps.py logtable
```

```text
Which exponent of 2 gives 10?
  table: 2**0 = 1, 2**1 = 2, 2**2 = 4, 2**3 = 8, 2**4 = 16
  2**3      = 8.000000  (still <= 10)
  2**3.3    = 9.849155  (still <= 10)
  2**3.32   = 9.986644  (still <= 10)
  2**3.321  = 9.993569  (still <= 10)
  so log_2(10) is between 3.321 and 3.322
Which exponent of 10 gives 2?
  table: 10**-1 = 0.1, 10**0 = 1, 10**1 = 10
  10**0      = 1.000000  (still <= 2)
  10**0.3    = 1.995262  (still <= 2)
  10**0.30   = 1.995262  (still <= 2)
  10**0.301  = 1.999862  (still <= 2)
  so log_10(2) is between 0.301 and 0.302
Which exponent of e gives 10?
  table: e**0 = 1, e**1 = 2.718, e**2 = 7.389, e**3 = 20.09, e**4 = 54.6
  e**2      = 7.389056  (still <= 10)
  e**2.3    = 9.974182  (still <= 10)
  e**2.30   = 9.974182  (still <= 10)
  e**2.302  = 9.994151  (still <= 10)
  so log_e(10) is between 2.302 and 2.303
math.log2(10)  = 3.321928094887362
math.log10(2)  = 0.3010299956639812
math.log(10)   = 2.302585092994046
```

The table method and the library functions agree to every digit the table computed. A library function uses faster methods, but it answers the same question. Notice one result: $\log_{10} 2 \approx 0.30103$. That number explains L.9's lucky fact. Ten doublings multiply by $2^{10}$, and $10 \times 0.30103 = 3.0103$, just above 3, so $2^{10}$ is just above $10^3$. The section on log rules makes that step precise.

**Common mistake: expecting `math.log` to be base 10.** `math.log(100)` returns about 4.605, not 2, because plain `math.log` is the natural log. Catch it with a test value: `math.log(10)` should be 1 if the base were 10, and it prints 2.302585…. Use `math.log10` for base 10 and `math.log2` for base 2.

### ✅ Check yourself

1. Using only a table of powers, find $\log_2 64$ and $\log_{10} 100{,}000$, and the two whole numbers that $\log_2 100$ lies between.

<details><summary>Worked solution</summary>

Powers of 2: 1, 2, 4, 8, 16, 32, 64, so $\log_2 64 = 6$. Powers of 10: $10^5 = 100{,}000$, so $\log_{10} 100{,}000 = 5$. For 100: $2^6 = 64 < 100 < 128 = 2^7$, so $\log_2 100$ lies between 6 and 7. (`math.log2(100)` gives about 6.64.)

</details>

Next: [L.14 The log rules](#log-rules).

<a id="log-rules"></a>
## L.14 The log rules come from the exponent rules

**Prerequisites.** L.4–L.7 and L.13.

**In plain words.** A logarithm is an exponent. So every exponent rule has a matching log rule. Multiplying numbers adds their exponents (L.4), so the log of a product is the sum of the logs. Dividing subtracts exponents (L.5), so the log of a quotient is the difference of the logs. Raising to a power multiplies exponents (L.6), so the log of a power is the power times the log. This is the most useful fact in this lesson: **logarithms turn multiplication into addition.**

> **Mental model:** Taking logs moves every number to its exponent. In exponent-land, multiplication becomes addition, division becomes subtraction, and powers become multiplication.

**Say it aloud.**

- $\log(xy) = \log x + \log y$ is read “log of x times y equals log x plus log y”.
- $\log(x/y) = \log x - \log y$ is read “log of x over y equals log x minus log y”.
- $\log(x^k) = k \log x$ is read “log of x to the k equals k times log x”.
- A rule written with plain $\log$ holds in every base, provided you use the same base throughout.

**How to think.** To derive or check a log rule, ask:

1. Write each number as a power of the base: $x = b^m$, $y = b^n$. Then $\log_b x = m$ and $\log_b y = n$.
2. Apply the exponent rule to the combination.
3. Read off the exponent of the result. That exponent is the log of the result.
4. Test with numbers that are exact powers, such as 8 and 32 in base 2.

**Worked by hand.** Side by side, with $x = b^m$ and $y = b^n$:

| Exponent rule | Log rule | Why |
|---|---|---|
| $b^m \times b^n = b^{m+n}$ | $\log_b(xy) = \log_b x + \log_b y$ | $xy = b^{m+n}$, so its exponent is $m + n$ |
| $b^m / b^n = b^{m-n}$ | $\log_b(x/y) = \log_b x - \log_b y$ | $x/y = b^{m-n}$ |
| $(b^m)^k = b^{mk}$ | $\log_b(x^k) = k \log_b x$ | $x^k = b^{mk}$ |
| $b^0 = 1$ | $\log_b 1 = 0$ | the exponent that gives 1 is 0 |
| $b^1 = b$ | $\log_b b = 1$ | the exponent that gives b is 1 |

Check the first rule with $x = 8 = 2^3$ and $y = 32 = 2^5$. Directly, $8 \times 32 = 256 = 2^8$, so $\log_2 256 = 8$. By the rule, $\log_2 8 + \log_2 32 = 3 + 5 = 8$. They agree. Now the third rule explains L.9's lucky fact: $\log_{10}(2^{10}) = 10 \times \log_{10} 2 \approx 10 \times 0.30103 = 3.0103$. So $2^{10} \approx 10^{3.0103}$, slightly more than $10^3$. The same rule counts digits: $\log_{10}(2^{1000}) = 1000 \times \log_{10}2 \approx 301.03$ (rounded to two decimal places), so $2^{1000}$ lies between $10^{301}$ and $10^{302}$ and has 302 digits.

**Python, line by line.**

```python
import math
x, y = 8, 32
print(math.log2(x * y), math.log2(x) + math.log2(y))
print(math.log2(x / y), math.log2(x) - math.log2(y))
print(math.log2(x ** 4), 4 * math.log2(x))
print(10 * math.log10(2), 1000 * math.log10(2), len(str(2 ** 1000)))
print(math.log(2 + 3), math.log(2) + math.log(3), math.log(2 * 3))
print(math.isclose(math.log(6), math.log(2) + math.log(3)))
```

**What each line does.**

1. Load `math`.
2. `x, y = 8, 32` assigns two names at once.
3. to 5. The product, quotient and power rules in base 2, each computed both ways.
6. The lucky fact and the digit count of $2^{1000}$, checked against the exact count of digits.
7. The trap: the log of a **sum** is not the sum of the logs. The log of the product $2 \times 3$ is.
8. Float logs of non-powers carry rounding, so compare them with `math.isclose`.

**Predict, then run.** Write six lines.

**[run here]**

```text
8.0 8.0
-2.0 -2.0
12.0 12.0
3.010299956639812 301.0299956639812 302
1.6094379124341003 1.791759469228055 1.791759469228055
True
```

**Common mistake: $\log(x + y) = \log x + \log y$.** There is no rule for the log of a sum. The line above shows $\ln 5 \approx 1.609$ against $\ln 2 + \ln 3 \approx 1.792$, which is $\ln 6$. Catch the error with $x = y = 1$: the left side is $\ln 2 \approx 0.693$, the right side is $0 + 0 = 0$.

### ✅ Check yourself

1. Given only $\log_{10} 2 \approx 0.30103$, find $\log_{10} 8$, $\log_{10} 5$ and $\log_{10} 0.5$ with the log rules. Say which rule each step uses.

<details><summary>Worked solution</summary>

$\log_{10} 8 = \log_{10}(2^3) \approx 3 \times 0.30103 = 0.90309$ (power rule). $\log_{10} 5 = \log_{10}(10/2) = \log_{10} 10 - \log_{10} 2 \approx 1 - 0.30103 = 0.69897$ (quotient rule, and $\log_{10} 10 = 1$). $\log_{10} 0.5 = \log_{10}(1/2) = \log_{10} 1 - \log_{10} 2 \approx 0 - 0.30103 = -0.30103$ (quotient rule, and $\log_{10} 1 = 0$). Each calculation uses the given log rounded to five decimal places.

</details>

Next: [L.15 Change of base](#change-base).

<a id="change-base"></a>
## L.15 Change of base

**Prerequisites.** L.13–L.14.

**In plain words.** You can compute a logarithm in any base from logarithms in one fixed base. The formula is $\log_b y = \dfrac{\ln y}{\ln b}$. Any fixed base works in place of $\ln$, as long as top and bottom use the same one. This is how Python's `math.log(y, b)` computes a logarithm with a chosen base b: the documentation says it is “calculated as `log(x)/log(base)`” ([math.log](https://docs.python.org/3/library/math.html#math.log) [from docs]). It also means that logs in two different bases differ only by a constant factor.

> **Mental model:** Logarithms in different bases are the same measurement in different units, like metres and feet. To convert, divide by the size of one unit: $\ln b$ is the size of “one step of base b” measured in natural-log units.

**Say it aloud.**

- $\log_b y = \frac{\ln y}{\ln b}$ is read “log base b of y equals natural log of y over natural log of b”.
- `math.log(1000, 10)` is read “math dot log of one thousand, base ten”.

**How to think.** To derive and use change of base, ask:

1. Name the unknown: let $x = \log_b y$, which means $b^x = y$.
2. Take the natural log of both sides: $\ln(b^x) = \ln y$.
3. Use the power rule: $x \ln b = \ln y$.
4. Divide by $\ln b$, which is not zero because $b \ne 1$: $x = \ln y / \ln b$.
5. When the answer should be a whole number, is the float result exactly whole? Often it is not.

**Worked by hand.** $\log_2 10 = \ln 10 / \ln 2$. With $\ln 10 \approx 2.302585$ and $\ln 2 \approx 0.693147$, the quotient is about $3.3219$. That matches the table of L.13. Another: $\log_3 81$. By table, $3^4 = 81$, so the answer is 4. By the formula, $\ln 81 / \ln 3 = \ln(3^4)/\ln 3 = 4 \ln 3 / \ln 3 = 4$.

**Python, line by line.**

```python
import math
print(math.log(10) / math.log(2), math.log2(10))
print(math.log(81) / math.log(3), math.log(81, 3))
print(math.log(1000, 10), math.log10(1000))
print(int(math.log(1000, 10)), int(math.log10(1000)))
print(math.log2(10) * math.log(2))
decimal_n = 999999999999999
binary_n = 2 ** 49 - 1
print(math.log10(decimal_n), int(math.log10(decimal_n)) + 1, len(str(decimal_n)))
print(math.log2(binary_n), int(math.log2(binary_n)) + 1, binary_n.bit_length())
```

**What each line does.**

1. Load `math`.
2. Change of base by hand, against the dedicated base-2 function.
3. The same for base 3, by hand and with the two-argument form `math.log(y, b)`.
4. A float trap: the two-argument form computes $\ln 1000 / \ln 10$, and both logs carry rounding.
5. `int(...)` cuts off the decimal part. Watch what that does to the trap.
6. Converting back: $\log_2 10 \times \ln 2 = \ln 10$.
7. and 8. Integers just below powers of ten and two.
9. and 10. Each rounded log, the digit count inferred from it, and the exact count. `bit_length()` counts the binary digits of a positive integer.

**Predict, then run.** Write seven lines. Test both dedicated log functions against the exact counts.

**[run here]**

```text
3.3219280948873626 3.321928094887362
4.0 4.0
2.9999999999999996 3.0
2 3
2.3025850929940455
15.0 16 15
49.0 50 49
```

**Common mistake: `int(math.log(n, 10))` to count digits.** `math.log(1000, 10)` returns 2.9999999999999996, and `int` cuts that down to 2. A program that counts digits this way says 1000 has 2 + 1 = 3 digits, which is wrong. Dedicated `math.log10` and `math.log2` functions usually improve accuracy, but they still round. Just below a power, that rounding can go upward: `math.log10(999999999999999)` returns `15.0`, so adding 1 after `int` wrongly gives 16 digits instead of 15. For the positive decimal integers here, use `len(str(n))` for an exact digit count. Use `n.bit_length()` for an exact binary digit count. Test powers and their immediate neighbours.

### ✅ Check yourself

1. Compute $\log_5 125$ by a table and by change of base. Then explain why `math.log(8, 2)` is fine to print but risky to pass to `int`.

<details><summary>Worked solution</summary>

Table: $5^1 = 5$, $5^2 = 25$, $5^3 = 125$, so $\log_5 125 = 3$. Change of base: $\ln 125 / \ln 5 = \ln(5^3)/\ln 5 = 3 \ln 5 / \ln 5 = 3$ exactly in mathematics. In floats, each log is rounded, so the computed quotient may land a hair below 3. Printing shows the tiny error harmlessly, but `int` would cut 2.9999… down to 2. For an approximate base-2 logarithm use `math.log2`. Its documentation says it is “usually more accurate than `log(x, 2)`” ([math.log2](https://docs.python.org/3/library/math.html#math.log2) [from docs]). On the laptop it returned the exact whole number for every power of 2 that a float can hold. This does not guarantee exact digit counts for other integers: `math.log2(2**49 - 1)` rounds to `49.0`, but `(2**49 - 1).bit_length()` is 49, not 50.

</details>

Next: [L.16 Multiplying many probabilities](#underflow).

<a id="underflow"></a>
## L.16 Multiplying many probabilities: underflow and the log fix

**Prerequisites.** L.8 and L.13–L.15. A **probability** here is a number between 0 and 1 that measures how likely something is; Math 4 develops it properly.

**In plain words.** A language model gives each observed next word a probability **given the preceding words**. These are conditional probabilities: the preceding words are held fixed. Multiplying them gives the probability of that word sequence. Multiplying isolated word probabilities would not generally do this. A factor below 1 shrinks the product; a factor equal to 1 leaves it unchanged. Floats cannot shrink forever. The smallest positive float is about $4.9 \times 10^{-324}$, which is $2^{-1074}$ (`math.ulp(0.0)`; [math.ulp](https://docs.python.org/3/library/math.html#math.ulp) [from docs]). A result no larger than half of that rounds to exactly 0.0, because each float operation rounds its exact result to the nearest float ([Goldberg 1991](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html)). This is **underflow to zero**. Underflow also includes tiny, inexact results that remain nonzero with reduced precision, called **subnormal** numbers. Once two sequence products have both become 0.0, they look equally impossible, and their probability difference is lost. The fix is to never form the product. Take the log of each probability and add the logs. By L.14 the sum equals the log of the product. The sum is an ordinary negative number, such as −811, which floats store easily.

> **Mental model:** A product of many small numbers falls off the bottom of the float scale. Its logarithm is just a moderate negative number, safely in the middle of the scale.

**Say it aloud.**

- $\log(p_1 p_2 \cdots p_n) = \log p_1 + \log p_2 + \cdots + \log p_n$ is read “log of p one times p two up to p n equals log p one plus log p two up to log p n”.
- “The product underflows to zero” means a positive exact value rounds to `0.0`. Underflow need not reach zero: a subnormal result can remain positive. This experiment counts the first zero.

**How to think.** Before multiplying many probabilities, ask:

1. How many factors, and how small? Estimate the log of the product: the number of factors times a typical log.
2. Would the exact product, rounded only once, be at most half the smallest positive float? Its natural-log cutoff is $-1075\ln2 \approx -745.1332$ (four decimal places). Such a product rounds to zero. A running product rounds after every multiplication, so it can instead stop changing at a positive subnormal value. Below the smallest normal float, about $2.2 \times 10^{-308}$, stored results have reduced precision. Treat the log cutoff as a baseline and check what the loop does.
3. Do I need the product itself, or only to compare candidates? Comparing log sums gives the same order, because the log of a bigger positive number is bigger.
4. Sum the logs instead. Convert back with `exp` only if the result fits.

**Worked by hand.** Use 400 probabilities: the group 0.1, 0.2, 0.05, 0.3 repeated 100 times. One group multiplies to $0.1 \times 0.2 \times 0.05 \times 0.3 = 0.0003 = 3 \times 10^{-4}$. One hundred groups multiply to $(3 \times 10^{-4})^{100} = 3^{100} \times 10^{-400}$. In base-10 logs: $\log_{10} 0.0003 = \log_{10} 3 - 4 \approx 0.47712 - 4 = -3.52288$. Times 100 gives $-352.288$. So the true product is about $10^{-352.288} \approx 5.15 \times 10^{-353}$. That is far below $4.9 \times 10^{-324}$, so rounding the exact product once would give 0.0. The loop below checks whether repeated rounding also reaches zero. The natural-log sum is $100 \times \ln 0.0003 \approx 100 \times (-8.1117) = -811.17$, which a float holds with no trouble.

**Python, line by line.**

```python
import math
probs = [0.1, 0.2, 0.05, 0.3] * 100
product = 1.0
first_zero = None
for i, p in enumerate(probs, start=1):
    product = product * p
    if product == 0.0 and first_zero is None:
        first_zero = i
print(len(probs), product, first_zero)
log_sum = 0.0
for p in probs:
    log_sum = log_sum + math.log(p)
print(round(log_sum, 4), round(log_sum / math.log(10), 4))
other = [0.1, 0.2, 0.05, 0.31] * 100
other_sum = 0.0
for p in other:
    other_sum = other_sum + math.log(p)
print(math.prod(other), round(other_sum, 4), other_sum > log_sum)
```

**What each line does.**

1. Load `math`.
2. `[...] * 100` repeats the four-item list 100 times: 400 probabilities.
3. and 4. Start the running product at 1.0, and record no zero yet. `None` means “no value”.
5. `enumerate(probs, start=1)` hands out each probability together with its position, counting from 1.
6. Multiply one more probability into the product.
7. and 8. The first time the product is exactly 0.0, record the position.
9. Print the count of factors, the final product, and where it first hit zero.
10. to 12. Sum the natural logs in a plain loop.
13. Print the log sum, and the same sum converted to base 10 by change of base (L.15).
14. to 17. A second “sentence” whose last factor in each group is 0.31 instead of 0.3, so it is slightly more likely.
18. `math.prod` multiplies a list. Its product also underflows to 0.0, so products cannot tell the two sentences apart. Their log sums can.

**Predict, then run.** Write three lines. At which factor does the product first become 0.0? (Your estimate: when does $\log_{10}$ of the running product pass about −323.6?)

**[run here]**

```text
400 0.0 368
-811.1728 -352.2879
0.0 -807.8938 True
```

The script shows the running product falling, step by step, into the region below the smallest normal float (about $2.2 \times 10^{-308}$), where floats keep fewer and fewer digits, and then to zero:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/exp_log_steps.py underflow
```

```text
400 probabilities; one group of four multiplies to 0.0003000000000000001
  product of the first   4: 0.0003000000000000001
  product of the first   8: 9.000000000000004e-08
  product of the first 100: 8.472886094430029e-89
  product of the first 200: 7.178979876918574e-177
  product of the first 300: 6.082667877133638e-265
  product of the first 340: 3.5917545547686475e-300
  product of the first 360: 8.727966e-318
  product of the first 364: 2.62e-321
  product of the first 368: 0.0
  product of the first 400: 0.0
first factor count where the product is 0.0: 368
sum of natural logs:  -811.1728083308108
same sum in base 10: -352.2878745280352
so the true product is about 5.1538e-353
```

Look at the products of the first 360 and 364 factors: `8.727966e-318` and `2.62e-321` print with fewer digits than the earlier values. Those are **subnormal** floats, the tiny values below about $2.2 \times 10^{-308}$ that the float format keeps with reduced precision. Each multiplication there loses digits, until the product rounds to 0.0 at factor 368. The base-10 log sum, −352.29, agrees with the hand calculation. (The sum's last digits can differ between a plain loop and Python's `sum`, which adds with extra care against rounding ([sum](https://docs.python.org/3/library/functions.html#sum), changed in Python 3.12 [from docs]). That is a rounding difference in the 14th digit, not a different answer.)

**Reading the 🔬 Do experiment.** The same reasoning predicts how many factors of one probability p a product survives. If the rounding along the way did not matter, the float product would round to 0.0 once the exact $p^k \le 2^{-1075}$, half of the smallest positive float. Take natural logs of both sides: $k \ln p \le -1075 \ln 2$. Now divide by $\ln p$. Because $p < 1$, $\ln p$ is negative (L.17), and dividing an inequality by a negative number flips its direction: $k \ge 1075 \ln 2 / \ln(1/p)$. The smallest whole k that satisfies this is the prediction. The experiment compares it with a loop:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/exp_log_steps.py experiment
```

```text
     p  predicted k  observed k  result
   0.5         1075        1075  match
   0.3          619         619  match
   0.1          324         324  match
  0.01          162         162  match
 0.001          108         108  match
   0.6         1459       never  stuck at 5e-324 after 20000 factors
   0.9         7073       never  stuck at 2.5e-323 after 20000 factors
```

For every tested p from 0.5 down to 0.001 the log prediction matches the loop exactly. For p = 0.6 and p = 0.9 the product never reaches 0.0. Rounding explains it. Once the product reaches the smallest subnormal float, $2^{-1074} \approx 4.9 \times 10^{-324}$, multiplying by 0.6 gives a value nearer to $2^{-1074}$ than to 0, so it rounds back to $2^{-1074}$ and stays there. (With 0.9 the same trap catches the product a few steps earlier, at five times that value.) The log formula assumed exact arithmetic down to the last step. In the subnormal region that assumption fails. This is the falsifier the 🔬 Do block asked for, and it is a second reason to work with log sums. The script prints “never” only after checking `last * p == last`: the next multiplication returns the same stored value, so every later one does too. Reaching the iteration cap alone does not prove this. With `--p 0.99`, the product is still decreasing after 20,000 factors; the script reports that separately.

**Common mistake: multiplying first and taking the log afterwards.** `math.log(math.prod(probs))` fails, because the product is already 0.0 and the log of 0 is an error (L.17). Catch it by never forming a long product of probabilities: sum `math.log(p)` over the list instead. Real training code goes further and works with log probabilities from the start ([Chapter 16 §16.3](16_probability_and_information_theory.md)).

### ✅ Check yourself

1. Each of 500 observed words gets conditional probability 0.01 given the preceding words. Estimate $\log_{10}$ of the sentence probability by hand, say whether the float product underflows, and give the natural-log sum to two decimals using $\ln 0.01 \approx -4.6052$.

<details><summary>Worked solution</summary>

$\log_{10} 0.01 = -2$, so the product is $10^{-2 \times 500} = 10^{-1000}$. That is far below the smallest positive float, about $4.9 \times 10^{-324}$, so the float product underflows to 0.0. (The experiment shows it reaches 0.0 after only 162 factors of 0.01.) Using the supplied log rounded to four decimal places, the natural-log sum is approximately $500 \times (-4.6052) = -2302.60$, an ordinary float.

</details>

Next: [L.17 Logs below one, at zero and of negatives](#log-domain).

<a id="log-domain"></a>
## L.17 Logs below one, at zero and of negative numbers

**Prerequisites.** L.7, L.13 and L.16.

**In plain words.** For a base above 1, a number between 0 and 1 has a **negative** logarithm. The reason is L.7: to get a number below 1 you must divide by the base, and division is a negative exponent. So $\log_2 \frac12 = -1$ and $\log_{10} 0.001 = -3$. The log of exactly 1 is 0. The log of 0 does not exist. No exponent makes a positive base reach 0: each negative step halves the value again, closer and closer to 0, but never 0. The log of a negative number does not exist among ordinary numbers either. A positive base raised to any power stays positive. So the **domain** of the logarithm, the set of inputs it accepts, is the positive numbers. Python refuses the others with an error.

> **Mental model:** The logarithm is a map of the positive numbers only. 1 sits at 0. Numbers above 1 sit to the right. Numbers between 0 and 1 sit to the left, stretching without end as they approach 0. Zero and the negative numbers are not on the map.

**Say it aloud.**

- $\log_2 \frac14 = -2$ is read “log base two of one quarter equals minus two”.
- “The domain of $\ln$ is the positive numbers” is read as written.
- `ValueError: math domain error` is read “value error: math domain error”. Python is saying the input is outside the function's domain.

**How to think.** Before taking a log, ask:

1. Is the input positive? If it is 0 or negative, the log does not exist.
2. Is the input below 1? Then expect a negative log (for a base above 1).
3. Could the input be 0 because of rounding, such as an underflowed product (L.16)? Then fix the computation, not the log.
4. Which tool am I using? Python's `math` raises an error; NumPy returns special values and prints a warning.

**Worked by hand.** $\log_2 \frac14$: $2^{-2} = 1/2^2 = \frac14$, so the answer is $-2$. $\log_{10} 0.5$: 0.5 is between $10^{-1} = 0.1$ and $10^0 = 1$, so the log is between −1 and 0. By L.14 it is exactly $-\log_{10} 2 \approx -0.30103$. $\log_2 0$: try exponents −10, −100, −1000. The powers are $2^{-10} \approx 0.000977$, $2^{-100} \approx 7.9 \times 10^{-31}$, and so on: always positive, never 0. No exponent works, so $\log_2 0$ does not exist.

**Python, line by line.**

```python
import math
print(math.log2(0.5), math.log2(0.25), math.log10(0.001), math.log(1))
for x in [0, -1]:
    try:
        math.log(x)
    except ValueError as err:
        print("math.log(", x, ") raised ValueError:", err)
import warnings
import numpy as np
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    print(np.log(np.array([0.0, -1.0])))
for w in caught:
    print(w.category.__name__, w.message)
```

**What each line does.**

1. Load `math`.
2. Logs of numbers between 0 and 1, and of 1.
3. to 7. Try the natural log of 0 and of −1. Each raises a `ValueError`, which the `except` line catches and prints.
8. and 9. Load the `warnings` module and NumPy, the array library used throughout the program.
10. and 11. Record any warnings raised inside the `with` block instead of printing them to the screen, and record every one.
12. NumPy's log of 0 and of −1. NumPy does not stop. It returns `-inf` (minus infinity) for 0 and `nan` (“not a number”) for −1 ([numpy.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html) [from docs]).
13. and 14. Print each recorded warning's kind and message.

**Predict, then run.** Write six lines.

**[run here]**

```text
-1.0 -2.0 -3.0 0.0
math.log( 0 ) raised ValueError: math domain error
math.log( -1 ) raised ValueError: math domain error
[-inf  nan]
RuntimeWarning divide by zero encountered in log
RuntimeWarning invalid value encountered in log
```

Without the `try`, Python stops the program and prints a **traceback**, a report of where the error happened. This is the real one for `math.log(0)`:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -c "import math; math.log(0)" 2>&1
```

```text
Traceback (most recent call last):
  File "<string>", line 1, in <module>
    import math; math.log(0)
                 ~~~~~~~~^^^
ValueError: math domain error
```

Read a traceback from the bottom up. The last line names the error and its message. The lines above show the code that raised it; the `^` marks point at the failing call. `2>&1` in the command sends Python's error stream to the screen along with normal output, so the transcript captures it.

**Common mistake: feeding a zero probability to a log.** A model that gives the correct answer probability exactly 0.0, perhaps because of underflow, makes the loss $-\log 0$. With `math` that crashes. NumPy returns infinity with only a warning, and PyTorch returns infinity with no warning at all; an infinite loss can then spread `nan` values through training. Catch it before the log with a check such as `min(probs) > 0`. Training code avoids the problem by computing log probabilities directly from scores ([Chapter 16 §16.3](16_probability_and_information_theory.md)). Some code instead adds a tiny constant before the log; that is a choice with its own effects, not a free fix.

### ✅ Check yourself

1. Give the sign of $\log_{10} 0.7$ and explain it. Compute $\log_2 \frac18$. Say what `math.log(-4)` does and why.

<details><summary>Worked solution</summary>

0.7 is between 0 and 1, and the base 10 is above 1, so $\log_{10} 0.7$ is negative: reaching a number below 1 takes a negative exponent. (It is about −0.155.) $\frac18 = 2^{-3}$, so $\log_2 \frac18 = -3$. `math.log(-4)` raises `ValueError: math domain error`, because no real power of e is negative: the log of a negative number does not exist among ordinary numbers.

</details>

Next: [L.18 Nats and bits](#nats-bits).

<a id="nats-bits"></a>
## L.18 Nats and bits

**Prerequisites.** L.9 and L.13–L.17.

**In plain words.** Machine learning measures surprise with negative logs. If an event had probability p, its **surprise** is $-\log p$. A certain event (p = 1) has surprise 0. A rare event has a large surprise. The log's base sets the **unit**. With base 2 the unit is the **bit**: a fair coin's outcome, probability $\frac12$, carries $-\log_2 \frac12 = 1$ bit. This is the same bit as in L.9: one bit picks one of two equally likely options. With base e the unit is the **nat**, short for natural unit. Shannon's 1948 paper names both units: “bits” for base 2 and “natural units” for base e ([A Mathematical Theory of Communication](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf), Introduction). By change of base (L.15) the two units differ by the constant factor $\ln 2$: one bit is $\ln 2 \approx 0.693$ nats, and one nat is $1/\ln 2 \approx 1.443$ bits. PyTorch's cross-entropy loss uses the natural log, so its losses are in nats. The documentation writes the loss with a bare “log” and does not name the base ([CrossEntropyLoss](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html) [from docs]), so the Python below checks that claim.

> **Mental model:** Bits and nats are like miles and kilometres. The same surprise, measured with two rulers. Convert by multiplying by a fixed factor.

**Say it aloud.**

- $-\log_2 p$ is read “minus log base two of p”, the surprise in bits.
- $-\ln p$ is read “minus natural log of p”, the surprise in nats.
- “bits equal nats divided by ln two” is read as written.

**How to think.** Facing a loss or an information quantity, ask:

1. Which log produced it? Natural log gives nats, base 2 gives bits.
2. Do I need the other unit? Bits = nats ÷ ln 2; nats = bits × ln 2.
3. Am I comparing two numbers? Are they in the same unit?

**Worked by hand.** A fair coin: $p = \frac12$. In bits, $-\log_2 \frac12 = 1$. In nats, $-\ln \frac12 = \ln 2 \approx 0.6931$. Check the conversion: $0.6931 \div 0.6931 = 1$ bit. A fair 8-sided die: $p = \frac18 = 2^{-3}$, so the surprise is 3 bits, or $3\ln2 \approx 2.0794$ nats, rounded to four decimal places after multiplying the full log. Using the rounded input instead gives $3 \times 0.6931 = 2.0793$.

**Python, line by line.**

```python
import math
p = 0.5
nats = -math.log(p)
bits = -math.log2(p)
print(nats, bits, nats / math.log(2), bits * math.log(2))
print(1 / math.log(2), 3 * math.log(2))
import torch
import torch.nn.functional as F
scores = torch.tensor([[2.0, 1.0, 0.0]])
correct = torch.tensor([0])
loss = F.cross_entropy(scores, correct)
p0 = math.exp(2) / (math.exp(2) + math.exp(1) + math.exp(0))
print(round(loss.item(), 6), round(-math.log(p0), 6), round(-math.log2(p0), 6))
```

**What each line does.**

1. Load `math`.
2. to 4. A fair coin's surprise in nats and in bits.
5. Both values, then each converted to the other unit.
6. Bits per nat, and the 8-sided die's 3 bits in nats.
7. and 8. Load PyTorch and its function library under the short name `F`.
9. Three scores for three possible answers, in the shape PyTorch expects: one row per example.
10. The correct answer is answer number 0.
11. PyTorch's cross-entropy loss for this example.
12. The probability that softmax gives answer 0, computed by hand from L.19's formula: e to its score, divided by the sum of e to every score.
13. `loss.item()` extracts an ordinary Python number from the one-element tensor `loss`; read it as “loss dot item”. Print that loss, then $-\ln p_0$ and $-\log_2 p_0$, each rounded to 6 decimals. If PyTorch used nats, its loss matches the middle number.

**Predict, then run.** Write three lines.

**[run here]**

```text
0.6931471805599453 1.0 1.0 0.6931471805599453
1.4426950408889634 2.0794415416798357
0.407606 0.407606 0.588051
```

PyTorch's loss equals $-\ln p_0$, not $-\log_2 p_0$. So PyTorch reports nats.

**Common mistake: comparing a loss in bits with one in nats.** A paper may report 1.0 bits per character while your PyTorch run prints 0.75. Is your model better? Convert first: 0.75 nats is $0.75 / 0.6931 \approx 1.08$ bits, so it is slightly worse. Catch the error by writing the unit next to every loss you record.

### ✅ Check yourself

1. Convert 3 bits to nats and 2.0 nats to bits. Then give the surprise, in bits, of an event with probability $\frac{1}{1024}$.

<details><summary>Worked solution</summary>

$3\ln2 \approx 2.0794$ nats, rounded to four decimal places after multiplying the full log. $2.0/\ln2 \approx 2.885$ bits, rounded to three decimal places. For $p = \frac{1}{1024} = 2^{-10}$, the surprise is $-\log_2 2^{-10} = 10$ bits. Ten bits pick one of 1024 equally likely options, just as ten forks in L.9 gave 1024 routes.

</details>

Next: [L.19 Where this shows up later](#later).

<a id="later"></a>
## L.19 Where this shows up later

**Prerequisites.** L.1–L.18.

**In plain words.** Five places in this program use the ideas of this lesson constantly. **Softmax** turns a list of scores into probabilities with the exponential function. **Cross-entropy**, the training loss, is $-\ln p$ of the correct answer's probability. **Perplexity** is $e$ raised to the average loss in nats. It compares the probabilities assigned to observed answers with those from a uniform choice. **Learning rates** are chosen on a logarithmic scale and scheduled with negative fractional exponents. **Parameter counts and compute** are written in scientific notation. This section shows each one with numbers you can check, and points to the chapter that develops it. It does not replace those chapters.

> **Mental model:** exp turns scores into positive weights; log turns probabilities into additive losses; scientific notation and log axes let one page hold numbers from $10^{-5}$ to $10^{18}$.

**Say it aloud.**

- $p_i = \dfrac{e^{z_i}}{\sum_j e^{z_j}}$ is read “p i equals e to the z i, divided by the sum over j of e to the z j”. The symbol $\sum_j$, a capital Greek sigma, is read “the sum over j”: add the expression for every j.
- $\text{loss} = -\ln p_{\text{correct}}$ is read “loss equals minus natural log of the probability of the correct answer”.
- $\text{perplexity} = e^{\text{loss}}$ is read “perplexity equals e to the loss”.
- $d_{\text{model}}^{-0.5}$ is read “d model to the minus one half”: one over the square root of d model.

**How to think.** When an ML formula contains exp or log, ask:

1. Is exp making something positive (softmax) or undoing a log (perplexity)?
2. Is log turning a product into a sum (a sequence loss) or measuring surprise (cross-entropy)?
3. What are the units? Nats, bits, or a count of options?
4. Is a number spread over many powers of ten? Then read it in scientific notation, or plot it on a log axis.

**Worked by hand.**

*Softmax.* Scores 2, 1, 0. Exponentiate: $e^2 \approx 7.389$, $e^1 \approx 2.718$, $e^0 = 1$. The sum is about 11.107. Divide: $7.389/11.107 \approx 0.665$, $2.718/11.107 \approx 0.245$, $1/11.107 \approx 0.090$. These are positive and add to 1. Exp makes every weight positive, even for a negative score, and keeps the order of the scores.

*Cross-entropy.* If the model gives the correct answer probability 0.9, the loss is $-\ln 0.9 \approx 0.105$ nats: confident and right, so a small penalty. At 0.5 the loss is $\ln 2 \approx 0.693$: a coin flip. At 0.1 it is $\ln 10 \approx 2.303$. At 0.01 it is about 4.605: the model put almost no weight on the truth, so a large penalty. Each tenfold drop in p adds the same $\ln 10 \approx 2.303$ nats, because of the log rules.

*Perplexity.* For one prediction, $e^{-\ln p} = 1/p$. If the observed answer has probability 0.1, its loss is $\ln10 \approx 2.303$ nats and its perplexity is exactly 10. That answer receives the same probability and loss as an answer under a uniform distribution over ten options. This does not describe uncertainty across the model's whole distribution: probabilities 0.1 and 0.9 also give the first answer this loss, even though the model strongly favours the other answer. For a whole text the loss is the average over tokens, and perplexity is e to that average. A model that guesses uniformly over GPT-2's 50,257 tokens has loss $\ln 50257 \approx 10.82$ nats and perplexity 50,257.

*Learning rates.* The paper's schedule (§5.3, Equation 3) is $\text{lrate} = d_{\text{model}}^{-0.5} \cdot \min(\text{step}^{-0.5}, \text{step} \cdot \text{warmup}^{-1.5})$, with warmup = 4000. The $\min$ picks the smaller of its two inputs. At step 4000 both inputs equal $4000^{-0.5}$, so with $d_{\text{model}} = 512$ the rate is $512^{-0.5} \times 4000^{-0.5} = 1/\sqrt{512 \times 4000} = 1/\sqrt{2{,}048{,}000} \approx 6.99 \times 10^{-4}$. Learning-rate sweeps try values such as $10^{-4}$, $3 \times 10^{-4}$, $10^{-3}$: roughly equal steps in $\log_{10}$, because the useful range spans several powers of ten.

*Parameter counts.* 63,082,496 parameters is about $6.31 \times 10^7$; $\log_{10}$ of it is about 7.8. The paper reports the base model as 65 million and the big model as 213 million (Table 3), about $6.5 \times 10^7$ and $2.13 \times 10^8$.

**Python, line by line.**

```python
import math
scores = [2.0, 1.0, 0.0]
exps = []
for z in scores:
    exps.append(math.exp(z))
total = sum(exps)
probs = [x / total for x in exps]
print([round(x, 4) for x in exps], round(total, 4))
print([round(p, 4) for p in probs], round(sum(probs), 4))
losses = [-math.log(p) for p in [0.9, 0.5, 0.1, 0.01]]
mean_loss = sum(losses) / len(losses)
print(round(mean_loss, 4), round(math.exp(mean_loss), 4))
print(round(math.log(50257), 4), round(math.exp(math.log(50257))))
d_model, step, warmup = 512, 4000, 4000
lrate = d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)
print(f"{lrate:.3e}")
print([10.0 ** k for k in range(-5, -1)], [round(math.log10(r), 3) for r in [1e-4, 3e-4, 1e-3]])
print(f"{63082496:.2e}", round(math.log10(63082496), 2))
reciprocals = [1 / p for p in [0.9, 0.5, 0.1, 0.01]]
print(round(sum(reciprocals) / len(reciprocals), 4), round(math.prod(reciprocals) ** (1 / len(reciprocals)), 4))
```

**What each line does.**

1. Load `math`.
2. to 5. Softmax by a plain loop: exponentiate each score.
6. Add the exponentials.
7. Divide each by the total.
8. and 9. Print the exponentials and their sum, then the probabilities and their sum, rounded to 4 decimals.
10. The cross-entropy loss for four predictions with correct-answer probabilities 0.9, 0.5, 0.1 and 0.01.
11. Their average, the loss of a four-token “text”.
12. Print the average loss and its perplexity.
13. The uniform-guess loss over 50,257 tokens, and its perplexity, rounded to a whole number.
14. and 15. The paper's learning rate at step 4000.
16. Print it in e notation.
17. A grid of learning rates one power of ten apart, and the base-10 logs of a common sweep.
18. The parameter count in e notation, and its base-10 log.
19. and 20. The four reciprocal probabilities, then their arithmetic mean (add and divide by the count) and geometric mean (multiply and take the fourth root).

**Predict, then run.** Write eight lines. Compare the last number with the perplexity on line 3.

**[run here]**

```text
[7.3891, 2.7183, 1.0] 11.1073
[0.6652, 0.2447, 0.09] 1.0
1.9266 6.8659
10.8249 50257
6.988e-04
[1e-05, 0.0001, 0.001, 0.01] [-4.0, -3.523, -3.0]
6.31e+07 7.8
28.2778 6.8659
```

The script prints the loss table for single predictions, in both units, with perplexity:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/exp_log_steps.py loss
```

```text
    p   -ln p (nats)   -log2 p (bits)   exp(-ln p)
  0.9         0.1054           0.1520       1.1111
  0.5         0.6931           1.0000       2.0000
  0.1         2.3026           3.3219      10.0000
 0.01         4.6052           6.6439     100.0000
```

Read the rows aloud. “Probability 0.9: loss 0.105 nats, 0.152 bits, perplexity 1.11, nearly certain.” “Probability 0.01: loss 4.605 nats, 6.644 bits, perplexity 100; this observed answer receives the same probability as one under a uniform choice among a hundred.” The average loss of the four predictions, 1.9266 nats, gives perplexity 6.866. That is not the average of the four perplexities, which would be about 28.3. The **geometric mean** of n positive numbers is their product raised to the power $1/n$, the nth root. Here the numbers are the reciprocals $1/p_i$. Since $-\ln p_i=\ln(1/p_i)$, the log rules give

$$\exp\left(\frac1n\sum_i\ln(1/p_i)\right)=\left(\prod_i 1/p_i\right)^{1/n}.$$

Read $\prod_i$ as “the product over i”: multiply one factor for every prediction. Thus perplexity is the geometric mean of the reciprocal observed-answer probabilities. The code uses logs so it need not form that product.

**Common mistake: averaging perplexities, or reading `math.log` as base 10 in a loss.** Averaging losses first and exponentiating afterwards gives a different number from averaging perplexities, as the run shows. Catch it by stating the order of operations: perplexity = exp(mean of losses). And a loss computed with `math.log10` is in neither nats nor bits; compute with `math.log` to match PyTorch.

### ✅ Check yourself

1. A model gives the correct next token probability 0.25. Compute its loss in nats and bits, and its perplexity, by hand from the log rules and $\ln 2 \approx 0.6931$. Then compute softmax of the scores 0 and $\ln 3$.

<details><summary>Worked solution</summary>

$0.25 = 2^{-2}$, so the loss in bits is $-\log_2 2^{-2} = 2$ bits. The exact loss in nats is $2\ln2$. With the supplied rounded input, $2 \times 0.6931 = 1.3862$ nats; with the full log, the loss rounds to 1.3863 nats at four decimal places. Perplexity is $e^{2\ln2}=1/0.25=4$. Use the exact loss before rounding; $e^{1.3863} \approx 4$. This observed answer receives the same probability and loss as one under a uniform choice among four options. Softmax of 0 and $\ln 3$: the exponentials are $e^0 = 1$ and $e^{\ln 3} = 3$ (exp undoes ln). The sum is 4, so the probabilities are $\frac14$ and $\frac34$.

</details>

**Where each idea is developed.** Softmax and its stable form: [Math 1 §21](00_math_foundations_1_numbers_algebra_functions.md#exponentials) and [Chapter 2 §2.9](02_math_from_zero.md). Logarithm laws in compact form: [Math 1 §22](00_math_foundations_1_numbers_algebra_functions.md#logs). Log probabilities, bits and loss: [Math 1 §23](00_math_foundations_1_numbers_algebra_functions.md#logloss). Cross-entropy and perplexity in depth: [Chapter 16 §16.4–16.7](16_probability_and_information_theory.md). The learning-rate schedule: [Chapter 10 §10.5](10_training_and_inference.md). Log-scaled loss curves and schedules: [Chapter 18](18_optimization_deep_dive.md).

Next: [📓 Act](#act).

<a id="act"></a>
## 📓 Act: record and defend your prediction

In `work/day0/math_foundations_1d_exponents_and_logarithms/log.md`, write one entry in the [log format](../code/research/research_log_template.md): Date, Question, Prediction (the number you wrote before running the 🔬 Do experiment), Setup (the command and the values of p), Result (the table), Surprise, Prediction score, Next step. **Score your prediction** as hit (your count for p = 0.1 was within one factor of the observed count), near (within ten factors) or miss, and write one sentence explaining the score. Then explain, in three sentences of your own, why p = 0.6 never reaches 0.0, and why the log formula did not see it coming.

Keep your paper attempts at every ✅ Check yourself, including wrong ones. For one mistake, write the first incorrect step and the rule (with its section number) that repairs it. Solve a fresh example with changed numbers before you call the gap closed.

Open questions to carry forward: How does PyTorch compute $-\ln p$ from scores without ever forming a tiny p? ([Chapter 16 §16.3](16_probability_and_information_theory.md).) Why does the paper scale attention scores by $1/\sqrt{d_k}$, a negative fractional power? ([Chapter 8](08_math_deep_dive.md).) How is the limit that defines e made precise? ([Math 3](00_math_foundations_3_calculus_optimization.md).)

Submit for critique: paste your log entry, your experiment table and your three-sentence explanation into Claude or Codex with [critique_prompt.md](../code/research/critique_prompt.md), scored against [rubric.md](../code/research/rubric.md). Ask the reviewer to check claim precision, whether your explanation of the p = 0.6 case names the real cause, and whether your hand calculations show every step. Record the critique and your response (agree, disagree with evidence, next step) in `work/day0/math_foundations_1d_exponents_and_logarithms/critique.md`. Do not copy author evidence into your folder.

## Return to Math 1

You can now read Math 1's Chapter D as a review rather than a first meeting. [§21 Exponentials, e and stable softmax](00_math_foundations_1_numbers_algebra_functions.md#exponentials) defines $b^x$ for real exponents and proves softmax shift-invariance. [§22 Logarithms, bases and scales](00_math_foundations_1_numbers_algebra_functions.md#logs) proves the product rule and change of base in two lines each; you derived both here. [§23 Log-probabilities, bits and loss](00_math_foundations_1_numbers_algebra_functions.md#logloss) connects negative log loss to maximum likelihood. Its exercises are good tests of this lesson: attempt them without opening their solutions.

## Sources

All URLs were opened on 2026-12-08. The `docs.python.org/3/` pages describe Python 3.15; the laptop runs Python 3.13.5. Each cited `math` rule was also read in the [3.13 page](https://docs.python.org/3.13/library/math.html). The NumPy, PyTorch and matplotlib pages describe NumPy 2.5, PyTorch 2.15 and matplotlib 3.11, the versions installed on the laptop. Every identity in L.4–L.7 and L.14–L.15 is derived in the lesson and checked by its Python; the references below give the standard statements.

**Primary sources**

1. *The Python Language Reference, 6. Expressions*, Python Software Foundation, <https://docs.python.org/3/reference/expressions.html>, accessed 2026-12-08. Sections used: [The power operator](https://docs.python.org/3/reference/expressions.html#the-power-operator) (`**` binds more tightly than a unary minus on its left; an int power with a negative exponent gives a float; `0.0` to a negative power raises `ZeroDivisionError`; a negative number to a fractional power gives a complex number: L.2, L.7, L.10); [Binary bitwise operations](https://docs.python.org/3/reference/expressions.html#binary-bitwise-operations) (`^` is XOR: L.2); [Binary arithmetic operations](https://docs.python.org/3/reference/expressions.html#binary-arithmetic-operations) (`/` on integers gives a float: L.5); [Operator precedence](https://docs.python.org/3/reference/expressions.html#operator-precedence) (`**` groups from right to left and binds more tightly than `/`: L.2, L.10).
2. *The Python Standard Library, Built-in Types: Numeric Types*, Python Software Foundation, <https://docs.python.org/3/library/stdtypes.html#numeric-types-int-float-complex>, accessed 2026-12-08 (integers have unlimited precision; `0 ** 0` is 1: L.3, L.11).
3. *The Python Standard Library, `math`*, Python Software Foundation, <https://docs.python.org/3/library/math.html>, accessed 2026-12-08 (`isclose` and its default tolerance: L.8; `sqrt`, `isqrt`, `cbrt`: L.10; `exp`, `e` and the `OverflowError` and `ValueError` rule: L.11, L.12, L.17; `log`, `log2`, `log10` and the two-argument form: L.13, L.15; `prod` and `ulp`: L.16).
4. *The Python Standard Library, `sys.float_info`*, Python Software Foundation, <https://docs.python.org/3/library/sys.html#sys.float_info>, accessed 2026-12-08 (`max`, `min`, `epsilon`, `mant_dig`: L.11, L.12, L.16). The values $1.8 \times 10^{308}$, $2.2 \times 10^{-308}$ and $2^{-52}$ were printed from `sys.float_info` on the laptop.
5. *The Python Tutorial, 15. Floating-Point Arithmetic: Issues and Limitations*, Python Software Foundation, <https://docs.python.org/3/tutorial/floatingpoint.html>, accessed 2026-12-08 (binary fractions, 53 bits of precision, `math.isclose` for comparisons: L.8, L.10, L.12).
6. *The Python Standard Library, Built-in Functions*, Python Software Foundation, <https://docs.python.org/3/library/functions.html>, accessed 2026-12-08 (`pow`: L.2; `bin` and `int(text, 2)`: L.9; `eval`: L.11; `enumerate` and the Python 3.12 change to `sum`: L.16).
7. *The Python Standard Library, `fractions`*, <https://docs.python.org/3/library/fractions.html>, and *Format Specification Mini-Language*, <https://docs.python.org/3/library/string.html#format-specification-mini-language>, Python Software Foundation, accessed 2026-12-08 (`Fraction` in lowest terms: L.5, L.7; the `e`, `f` and `,` formats: L.8).
8. *NumPy reference, `numpy.log`*, NumPy Developers, <https://numpy.org/doc/stable/reference/generated/numpy.log.html>, and *`numpy.seterr`*, <https://numpy.org/doc/stable/reference/generated/numpy.seterr.html>, accessed 2026-12-08 (`-inf` for 0, `nan` with the invalid flag for a negative input, `RuntimeWarning` in the `warn` mode: L.17).
9. *PyTorch documentation, `torch.nn.CrossEntropyLoss`*, <https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html>, and *`torch.log`*, <https://docs.pytorch.org/docs/2.15/generated/torch.log.html>, The PyTorch Foundation, accessed 2026-12-08 (the loss formula; `torch.log` is the natural logarithm: L.17, L.18).
10. *Matplotlib documentation, `matplotlib.ticker`* (ScalarFormatter), <https://matplotlib.org/stable/api/ticker_api.html>, and *Axis scales*, <https://matplotlib.org/stable/users/explain/axes/axes_scales.html>, The Matplotlib development team, accessed 2026-12-08 (the `1e6` factor at the end of an axis; a log axis has ticks at decade intervals: L.11).
11. Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser and Illia Polosukhin, “Attention Is All You Need”, arXiv:1706.03762, 2017, <https://arxiv.org/abs/1706.03762>, accessed 2026-12-08; text read in `paper/attention_is_all_you_need.txt`. Table 2 (training cost $3.3 \times 10^{18}$ and $2.3 \times 10^{19}$ operations: L.8); Table 3 (65 and 213 million parameters: L.8, L.19); §5.3, Equation 3 (learning-rate schedule, warmup 4000: L.19); §3.2.1 (the $1/\sqrt{d_k}$ scale: 📓 Act).
12. C. E. Shannon, “A Mathematical Theory of Communication”, *The Bell System Technical Journal* 27, pp. 379–423 and 623–656, 1948; reprint at <https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf>, accessed 2026-12-08 (Introduction: the base of the logarithm sets the unit; “bits” for base 2, “natural units” for base e: L.18).
13. *NIST Digital Library of Mathematical Functions*, Chapter 4, Elementary Functions, National Institute of Standards and Technology: [§4.2 Definitions](https://dlmf.nist.gov/4.2) (the value of e, $\ln e = 1$, $\log_a z = \ln z / \ln a$: L.12, L.13, L.15); [§4.4 Special Values and Limits](https://dlmf.nist.gov/4.4) (the limit $(1 + z/n)^n \to e^z$: L.12); [§4.5 Inequalities](https://dlmf.nist.gov/4.5) ($\ln(1+x) < x$, which gives $(1 + 1/n)^n < e$: L.12); [§4.8 Identities](https://dlmf.nist.gov/4.8) (the exponent and log rules: L.4–L.6, L.14). Accessed 2026-12-08.
14. *Prefixes for binary multiples*, National Institute of Standards and Technology, <https://physics.nist.gov/cuu/Units/binary.html>, accessed 2026-12-08 (kibi, mebi, gibi against kilo, mega, giga; the examples explicitly state “1 B = 2³ bit = 8 bit”; prefixes approved by the IEC in December 1998: L.9).
15. David Goldberg, “What Every Computer Scientist Should Know About Floating-Point Arithmetic”, *ACM Computing Surveys*, March 1991; reprint at <https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html>, accessed 2026-12-08 (IEEE 754 double precision has 53 significant bits; each basic operation is rounded to the nearest float; denormalized numbers and gradual underflow: 🔬 Do, L.12, L.16). The IEEE 754 standard itself was not opened.
16. *Transformers documentation, GPT-2* (`GPT2Config`), Hugging Face, <https://huggingface.co/docs/transformers/model_doc/gpt2>, accessed 2026-12-08 (`vocab_size` defaults to 50257: L.9, L.19).

**Secondary sources to expand with**

- Jay Abramson and contributing authors, *College Algebra 2e* (OpenStax, 2021), Chapter 6, <https://openstax.org/books/college-algebra-2e/pages/6-1-exponential-functions>: a free textbook chapter on exponential and logarithmic functions at this level, with many exercises; §6.1 introduces e by compound interest.
- Eli Maor, *e: The Story of a Number* (Princeton University Press, 1994; Princeton Science Library edition 2015): the history of logarithms and of e, from interest tables to calculus.
- Ian Goodfellow, Yoshua Bengio and Aaron Courville, *Deep Learning* (MIT Press, 2016), <https://www.deeplearningbook.org/>: Chapter 3 (Probability and Information Theory) and Chapter 4 (Numerical Computation) take the nats, underflow and softmax of L.16–L.19 further.
- Daniel Jurafsky and James H. Martin, *Speech and Language Processing*, 3rd edition draft of 2026-08-19, Chapter 3, “N-gram Language Models”, <https://web.stanford.edu/~jurafsky/slp3/>: perplexity defined and worked on real text.
- Thomas M. Cover and Joy A. Thomas, *Elements of Information Theory*, 2nd edition (Wiley, 2006): the standard textbook for entropy, bits and nats after L.18.
- Goldberg's article (primary source 15), read in full: rounding error, subnormal numbers and why `1 + 1/n` loses digits.

**Unverified claims**

- PyTorch returns infinity for the log of 0 with no warning (L.17). The `torch.log` page does not state this. A run on the laptop with PyTorch 2.15.0 recorded no warning; the output is in `runs/review_20261208/cite-new/1d_exp_log_run_checks.txt`. Other PyTorch versions were not tested.
- `math.log2` gives the exact whole number for every power of 2 (L.15). The documentation promises only “usually more accurate”. The same run file shows the exact result for every exponent from −1074 to 1023 on this laptop.
- The names of the two `OverflowError` messages and the `ZeroDivisionError` message (L.7, L.11) are CPython 3.13.5 output. The documentation states the exception types, not the wording.
- The $9.8 \times 10^{13}$ operations per second for the DGX Spark (L.8) and the 63,082,496 parameters (L.8, L.19) are this program's own measurements ([Chapter 8 §8.12](08_math_deep_dive.md) for the count). They are not from an outside source.

Next: [Math 1: 21. Exponentials, e and stable softmax →](00_math_foundations_1_numbers_algebra_functions.md#exponentials)
