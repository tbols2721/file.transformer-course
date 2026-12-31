# Math Foundations 1B: Prime numbers, step by step

> **Level:** 101. Assumes [Arithmetic 1A](00_math_foundations_1a_arithmetic.md) units 1–7 (counting, place value, the four operations, quotient and remainder), unit 8 (integers), unit 25 (powers), unit 27 (square roots) and unit 31 (stored floats). No algebra, proofs or programming experience beyond running a Python file is assumed.
> **Goal:** Decide whether a number is prime, factor it, find greatest common divisors and least common multiples, and compute with remainders, first by hand and then in Python code you can rebuild from a blank file. Explain why each method is correct, say every piece of notation aloud, and measure how much work each method does.
> **Code:** [primes.py](../code/math/primes.py) and [tests](../code/math/test_math_primes.py). Author evidence: runs/math_primes_20261208/ (local/historical artifact omitted). · notebook: [notebooks/nb00m_1b_prime_numbers.ipynb](../notebooks/nb00m_1b_prime_numbers.ipynb)
> **Time:** One section per sitting. A section is finished when you can redo its worked example on paper and rebuild its Python from memory.

Prime numbers are the building blocks of whole-number multiplication. Every whole number larger than one is a product of primes in exactly one way. That one fact explains how fractions simplify, why some hash tables use a prime number of buckets, why random number generators repeat, and why a public encryption key can be published safely. This lesson builds the ideas in order. Each idea uses only ideas from earlier sections.

**How each concept is taught.** Every section has the same seven parts, in the same order:

1. **In plain words.** The idea in ordinary sentences, with no symbols.
2. **Say it aloud.** The exact words to speak when you read the notation. Mathematics is a spoken language too. If you cannot say a line aloud, you cannot yet read it.
3. **How to think.** The questions a mathematician asks, in order, when meeting the idea in a new problem.
4. **Worked by hand.** A small example with every step written out.
5. **Python, line by line.** The idea rebuilt in code, starting from the simplest loop. Each line is explained. The real output follows, under the label “run here” in square brackets, which marks output captured on the laptop.
6. **Common mistake.** A tempting error and a concrete way to catch it.
7. **✅ Check yourself.** A question with a worked solution hidden under a fold. Attempt it on paper first.

**How to run the Python.** Create your lesson folder once, from the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/start.py day0/math_foundations_1b_prime_numbers
```

That command creates `work/day0/math_foundations_1b_prime_numbers/` with a `log.md`, a `notes.md` and a `code/` folder. For each Python block, type it (do not paste: typing is how the syntax becomes yours) into a file such as `work/day0/math_foundations_1b_prime_numbers/code/snippet.py`. Then run it:

```bash
OMP_NUM_THREADS=4 .venv/bin/python work/day0/math_foundations_1b_prime_numbers/code/snippet.py
```

Every Python block in this lesson stands alone. It needs nothing from an earlier block. Write your expected output on paper first, then run the file and compare line by line. A mismatch is the most useful thing that can happen: it shows exactly where your mental model and Python disagree.

Longer traces come from the lesson's script, `code/math/primes.py`. Each of its subcommands prints one transcript quoted below. It prints only. It reads no files and writes no files. Every output in this lesson was produced on the laptop CPU with Python 3.13, and the saved copies live in the author evidence folder linked above. The tests in `code/math/test_math_primes.py` rerun every Python block and every script command in this lesson and fail if any pasted output changes.

## Reading route

- [P.1 Names, comparisons, `range` and `for`](#python-loops)
- [P.2 Decisions, functions, lists and `while`](#python-functions)
- [P.3 Divisibility: what `a | b` means](#divisibility)
- [P.4 Factors and multiples](#factors)
- [P.5 Remainders: `%`, `//` and `divmod`](#remainders)
- [P.6 Prime and composite numbers](#prime-definition)
- [P.7 Testing primality by trial division](#naive)
- [P.8 Why stopping at the square root is enough](#sqrt-bound)
- [P.9 Integer square roots and the float trap](#isqrt)
- [P.10 Skipping even divisors, and measuring the saving](#odd)
- [P.11 The Sieve of Eratosthenes](#sieve)
- [P.12 Prime factorization by repeated division](#factorization)
- [P.13 The Fundamental Theorem of Arithmetic](#fundamental-theorem)
- [P.14 Greatest common divisor and least common multiple from factorizations](#gcd-lcm)
- [P.15 Euclid's algorithm](#euclid-algorithm)
- [P.16 There are infinitely many primes](#infinitely-many)
- [P.17 How primes thin out](#density)
- [P.18 Modular arithmetic](#modular)
- [P.19 Hash tables and bucket counts](#hashing)
- [P.20 Seeds and congruential generators](#generators)
- [P.21 Integer overflow is arithmetic modulo a power of two](#overflow)
- [P.22 Why factoring large numbers is hard: a toy RSA](#rsa)
- [P.23 Python pitfalls in one place](#pitfalls)

## 🔬 Do: how much work does a smarter stopping point save?

Question: to decide whether a number is prime, a program can try every possible divisor. Sections P.7 to P.10 build three versions of that test. The **naive** version tries every divisor from 2 up to n − 1. The **sqrt** version stops at the integer square root of n. The **odd** version also skips even divisors after 2. How many times fewer divisions does the sqrt version need than the naive version, when you test every number from 2 to 10,000? Does that saving stay the same, or grow, as the range grows from 100 to 1,000 to 10,000?

**Prediction: ____** Write it in your log before continuing. Write two things: a number for the naive-to-sqrt ratio at 10,000, and a direction (shrinks, stays the same, grows) as the range grows. Write one sentence of reasoning.

Hypothesis to test: the saving grows with the size of the numbers, because the naive version's work for one prime n grows like n while the sqrt version's work grows like the square root of n.

Design. The variable you change is the method (naive, sqrt, odd) and the range limit N (100, 1,000 and 10,000). The control is that all three methods test the same numbers with the same counting rule. The baseline is the naive method. The metric is the total number of remainder operations `n % d` the program evaluates. There are no seeds and no sampling: the counts are deterministic, so running twice gives identical numbers and there is no error bar from randomness. The variance source is the choice of input. Single numbers differ enormously in cost: a prime costs the most, and a number with a small factor stops almost at once. The command also prints five single numbers so you can see that spread directly.

Run this command only after your prediction is in the log. Section P.10 reads the table with you.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/primes.py experiment
```

Copy the output into `work/day0/math_foundations_1b_prime_numbers/notes.md`. Then change the range with `--limits 100 1000 10000 20000` and record whether the pattern continues.

What would change your mind? If the naive-to-sqrt ratio stayed roughly constant as N grows by factors of ten, the hypothesis that the saving grows with N is wrong. If the sqrt-to-odd ratio came out above 2, the claim that skipping even divisors at most halves the work is wrong. What this experiment does not show: it counts divisions, not seconds. Real time also depends on the machine, and a division of two huge numbers costs more than a division of two small ones. A table for three values of N also proves nothing about every N. Section P.8 gives the proof that the sqrt method is correct; this experiment only measures its cost.

<a id="python-loops"></a>
## P.1 Names, comparisons, `range` and `for`

**Prerequisites.** You can run a Python file (lesson introduction). You know `print`, `*`, `//` and `%` from [Arithmetic 1A unit 7](00_math_foundations_1a_arithmetic.md#division).

**In plain words.** A program needs four tools for this lesson. A **name** stores a value so you can use it again. A **comparison** asks a yes-or-no question about values. A **range** describes a run of whole numbers, such as 2, 3, 4, 5. A **for loop** repeats the same steps once for each number in a range. With these four tools you can test every possible divisor of a number, which is the heart of the whole lesson.

> **Mental model:** A `for` loop is a person walking along a row of numbered boxes, doing the same job at each box. `range(2, 6)` is the row of boxes 2, 3, 4, 5. The last box is the one *before* 6.

**Say it aloud.**

- `n = 12` is read “n is assigned twelve” or “n gets twelve”. It is an instruction, not a claim. The single `=` stores the value 12 under the name `n`.
- `n == 12` is read “n equals twelve?” It is a question. Python answers `True` or `False`. The doubled `==` asks; the single `=` stores.
- `n != 13` is read “n is not equal to thirteen?”
- `range(2, 6)` is read “the range from two up to, but not including, six”.
- `range(3, 12, 2)` is read “the range from three up to, but not including, twelve, in steps of two”.
- `for d in range(2, 6):` is read “for each d in the range from two up to six”.

**How to think.** When you meet a range, ask these questions in order:

1. What is the first number? It is the first argument, here 2.
2. What is the stopping number? It is the second argument, here 6. The range never includes it.
3. What is the step? It is the third argument if present, otherwise 1.
4. So what is the last number actually produced? Count up by the step and stop before the stopping number.
5. How many numbers is that? With step 1, it is the stopping number minus the first number when the stop is greater than the start: 6 − 2 = 4. Otherwise the range is empty and the count is zero.

**Worked by hand.** Write out `range(1, 13)`. Start at 1. Add 1 each time: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12. The next number would be 13, but 13 is the stopping number, so it is excluded. The range holds 13 − 1 = 12 numbers. Now `range(3, 12, 2)`: start at 3, add 2 each time: 3, 5, 7, 9, 11. The next would be 13, which is not below 12, so stop. That is five numbers. A loop `for d in range(2, 6): print("d is", d)` runs its body four times, with d taking the values 2, 3, 4 and 5 in that order.

**Python, line by line.**

```python
n = 12
print(n)
print(n == 12, n == 13, n != 13)
print(list(range(2, 6)))
print(len(range(2, 6)))
print(list(range(1, 13)))
print(list(range(3, 12, 2)))
for d in range(2, 6):
    print("d is", d)
```

**What each line does.**

- Line 1: `n = 12` stores the integer 12 under the name `n`.
- Line 2: `print(n)` looks up `n` and prints its value.
- Line 3: `print(n == 12, n == 13, n != 13)` asks three questions. `print` separates several values with one space.
- Line 4: `list(range(2, 6))` turns the range into a visible **list**, a sequence written in square brackets. A range by itself prints as `range(2, 6)`, which hides its numbers.
- Line 5: `len(...)` counts the numbers in the range.
- Lines 6 and 7: Two more ranges, the second with a step of 2.
- Line 8: `for d in range(2, 6):` begins a loop. The colon `:` ends the loop's header line.
- Line 9: `print("d is", d)` is the loop's **body**. The four spaces of indentation are what make it the body. Python runs the body once for each value of `d`. Text inside quotation marks is printed as written.

**Predict, then run.** Write every output line on paper; the loop alone prints four. Pay attention to the last number of each range.

**[run here]**

```text
12
True False True
[2, 3, 4, 5]
4
[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
[3, 5, 7, 9, 11]
d is 2
d is 3
d is 4
d is 5
```

**Common mistake: off by one at the end of a range.** To list the numbers 1 to 12 you might type `range(1, 12)`. That range stops at 11. The mistake is called an **off-by-one error**, and it is the most common bug in loops. Catch it in two ways. First, print `list(range(...))` and read the first and last numbers. Second, compute the expected count (12 numbers) and compare with `len(range(...))`. To include an end value `b`, write `range(a, b + 1)`.

### ✅ Check yourself

1. What does `print(list(range(5, 10)))` print, how many numbers does the range contain, and how would you change it to include 10?

<details><summary>Worked solution</summary>

Start at 5 and count up by 1: 5, 6, 7, 8, 9. The next value, 10, is the stopping number, so it is excluded. The printed line is `[5, 6, 7, 8, 9]`. The count is 10 − 5 = 5. To include 10, raise the stopping number by one: `range(5, 11)`, which is `range(5, 10 + 1)`.

</details>

Next: [P.2 Decisions, functions, lists and `while`](#python-functions).

<a id="python-functions"></a>
## P.2 Decisions, functions, lists and `while`

**Prerequisites.** P.1: names, comparisons, `range` and `for`.

**In plain words.** Four more tools complete the Python you need. An **`if` statement** runs some lines only when a comparison is `True`. A **function** packages steps under a name, takes inputs and hands back one result with `return`. A **list** collects values, and `.append` adds one value to its end. A **`while` loop** repeats its body as long as a comparison stays `True`; use it when you do not know in advance how many repetitions you need.

> **Mental model:** A function is a small machine with a label. You feed it an input, it runs its steps, and `return` drops one result out of the bottom. The moment a `return` runs, the machine stops, even in the middle of a loop.

**Say it aloud.**

- `if n % 2 == 0:` is read “if n mod two equals zero”. (P.5 explains the word “mod”; for now `n % 2` is the remainder when n is divided by 2, as in Arithmetic 1A.)
- `else:` is read “otherwise”.
- `def describe(n):` is read “define a function named describe that takes an input named n”.
- `return "even"` is read “return the text even”, meaning: stop the function and hand back that value.
- `evens.append(k)` is read “append k to evens”, meaning: add k at the end of the list named evens.
- `while k * k <= 50:` is read “while k times k is at most fifty”.

**How to think.** When you write a function, ask:

1. What is its input, and what is its output? Here the input is a whole number and the output is a word.
2. Which cases are there? A number is either even or odd: two cases, so one `if` and one `else`.
3. Does every path through the function reach a `return`? If some path does not, Python silently returns the special value `None` [from docs](https://docs.python.org/3/tutorial/controlflow.html#defining-functions).
4. For a `while` loop: what makes the comparison eventually become `False`? Something in the body must change, or the loop never ends.

**Worked by hand.** Trace the `while` loop in the block below with a table. Start with `count = 0` and `k = 1`. Check `1 * 1 = 1 <= 50`: true, so count becomes 1 and k becomes 2. Check `2 * 2 = 4 <= 50`: true, count 2, k 3. Continue: 9, 16, 25, 36 and 49 are all at most 50, so the body runs for k = 1, 2, 3, 4, 5, 6 and 7. After the seventh run, count is 7 and k is 8. Check `8 * 8 = 64 <= 50`: false, so the loop stops. The loop counted the positive whole numbers whose square is at most 50. Section P.9 calls the largest of them, 7, the integer square root of 50.

**Python, line by line.**

```python
def describe(n):
    if n % 2 == 0:
        return "even"
    else:
        return "odd"

print(describe(10), describe(7))

evens = []
for k in range(1, 11):
    if describe(k) == "even":
        evens.append(k)
print(evens)

count = 0
k = 1
while k * k <= 50:
    count = count + 1
    k = k + 1
print(count, k)
```

**What each line does.**

- Line 1: `def describe(n):` defines the function. Nothing runs yet; Python only remembers the steps.
- Line 2: `if n % 2 == 0:` checks whether dividing by 2 leaves remainder 0.
- Line 3: `return "even"` hands back the word and ends the function.
- Lines 4 and 5: `else:` covers every other case and returns `"odd"`.
- Line 6: `print(describe(10), describe(7))` **calls** the function twice. A call runs the steps with `n` set to the value in parentheses.
- Line 7: `evens = []` makes an empty list.
- Lines 8 to 10: The loop visits k = 1 to 10. For each k, the `if` asks the function about k, and even values are appended.
- Line 11: `print(evens)` shows the finished list.
- Lines 12 to 16: The `while` loop traced above. `count = count + 1` means: compute `count + 1` from the old value, then store the result back under the name `count`.
- Line 17: `print(count, k)` shows both final values.

**Predict, then run.** Write the three output lines on paper. Use your hand trace for the last line.

**[run here]**

```text
even odd
[2, 4, 6, 8, 10]
7 8
```

**Common mistake: a path with no `return`.** If you forget a `return`, the function hands back `None`, and later code can fail far from the real cause. The block below forgets the `return` in the `else` branch. Catch the mistake by calling the function on one input for every case (here one even and one odd number) and printing the results.

```python
def describe_broken(n):
    if n % 2 == 0:
        return "even"
    else:
        "odd"

print(describe_broken(4))
print(describe_broken(5))
```

**[run here]**

```text
even
None
```

The line `"odd"` computes a value and throws it away. Only `return` hands a value back.

### ✅ Check yourself

1. Trace this loop by hand and give the final values: `total = 0`, `k = 1`, `while k <= 4: total = total + k` then `k = k + 1`. Which comparison finally stops it?

<details><summary>Worked solution</summary>

| check | body runs? | total after | k after |
|---|---|---|---|
| 1 <= 4 | yes | 0 + 1 = 1 | 2 |
| 2 <= 4 | yes | 1 + 2 = 3 | 3 |
| 3 <= 4 | yes | 3 + 3 = 6 | 4 |
| 4 <= 4 | yes | 6 + 4 = 10 | 5 |
| 5 <= 4 | no: stop | 10 | 5 |

The final values are total 10 and k 5. The comparison `5 <= 4` is false, so the loop stops. The loop added 1 + 2 + 3 + 4.

</details>

Next: [P.3 Divisibility: what `a | b` means](#divisibility).

<a id="divisibility"></a>
## P.3 Divisibility: what `a | b` means

**Prerequisites.** Arithmetic 1A units 6–8: multiplication, quotient and remainder, integers. P.1–P.2 for the Python.

**In plain words.** One whole number **divides** another when the second is the first multiplied by some whole number. Three divides twelve, because twelve is three times four. Five does not divide twelve, because no whole number times five gives twelve: five times two is ten, which is too small, and five times three is fifteen, which is too big. Divisibility is a yes-or-no fact about two numbers. It is not a calculation that produces a third number.

**Definition.** For integers a and b, we say **a divides b** when there is an integer k with b = a × k. We write $a \mid b$. When no such k exists we write $a \nmid b$.

> **Mental model:** “a divides b” means b counters can be packed into complete bags of a with nothing left over. The integer k is the number of bags.

**Say it aloud.**

- $3 \mid 12$ is read “three divides twelve”. It is a sentence that is true.
- $5 \nmid 12$ is read “five does not divide twelve”.
- $a \mid b$ is read “a divides b”. Do not read it as “a over b” or “a divided by b”. Those name a number: $12/3$ is the number 4, while $3 \mid 12$ is the statement “true”.
- $b = a \times k$ is read “b equals a times k”.
- `12 % 3 == 0` is read “twelve mod three equals zero?”, meaning “does twelve leave remainder zero when divided by three?”

**How to think.** Facing “does a divide b?”, ask in order:

1. Which number is the divisor? In $a \mid b$, the left number a is the divisor and the right number b is the number being divided.
2. Can I find a whole number k with b = a × k? Try the quotient: divide and see whether the answer is a whole number.
3. If I think I found k, does multiplying back give exactly b? Always check by multiplying.
4. Is a zero? Zero needs the definition itself, not a division (see below).

**Worked by hand.**

- $3 \mid 12$: take k = 4. Check: 3 × 4 = 12. True.
- $5 \nmid 12$: 5 × 2 = 10 and 5 × 3 = 15. Twelve lies strictly between two consecutive multiples of five, so no whole k works.
- $7 \mid 0$: take k = 0. Check: 7 × 0 = 0. True. Every integer divides zero.
- $0 \nmid 5$: for any k, 0 × k = 0, never 5. Zero divides only zero: $0 \mid 0$ is true, because 0 = 0 × k for any k. Do not confuse this with “zero divided by zero”, which Arithmetic 1A unit 7 showed is undefined. The divisibility sentence $0 \mid 0$ asks for some multiplier k; the division $0/0$ asks for one unique number. These are different questions.
- Negative numbers follow the same definition: $-3 \mid 12$ because 12 = (−3) × (−4).
- Two facts that hold for every integer: $1 \mid b$ (take k = b) and $b \mid b$ (take k = 1).

**Two facts we reuse later.** Both follow straight from the definition.

*Fact 1 (a divisor of a divisor).* If $a \mid b$ and $b \mid c$, then $a \mid c$. Reason: b = a × s and c = b × t for integers s and t. Substitute the first into the second: c = (a × s) × t = a × (s × t). The integer s × t is the needed multiplier. Example: 3 | 6 and 6 | 42, and indeed 42 = 3 × 14.

*Fact 2 (a common divisor survives subtraction).* If $d \mid a$ and $d \mid b$, then $d \mid (a - b \times q)$ for every integer q. Reason: a = d × s and b = d × t, so a − b × q = d × s − d × t × q = d × (s − t × q). Example: 7 | 91 and 7 | 21. Then 91 − 21 × 4 = 7, and 7 = 7 × 1. Taking q = −1 shows that d also divides a + b.

**Python, line by line.** For a positive divisor a, “a divides b” is the same as “b % a is 0”. Section P.5 proves this. Zero needs its own rule, because Python refuses to compute a remainder on division by zero.

```python
print(12 % 3 == 0)
print(12 % 5 == 0)
print(0 % 7 == 0)

def divides(a, b):
    if a == 0:
        return b == 0
    return b % a == 0

print(divides(3, 12), divides(5, 12), divides(7, 0))
print(divides(0, 0), divides(0, 5), divides(-3, 12))
print(3 | 12)
```

**What each line does.**

- Lines 1 to 3: Three remainder questions: 12 by 3, 12 by 5, 0 by 7.
- Line 4: `def divides(a, b):` defines a function that answers “does a divide b?”
- Lines 5 and 6: If the divisor is zero, the definition says the answer is true exactly when b is zero. `return b == 0` hands back the answer to the question `b == 0`.
- Line 7: Otherwise, the remainder test decides.
- Lines 8 and 9: Six calls, including both zero cases and a negative divisor.
- Line 10: `print(3 | 12)` is a trap, explained in the common mistake below.

**Predict, then run.** Write the six lines of output. For the last line, write “I do not know” if you do not.

**[run here]**

```text
True
False
True
True False True
True False True
15
```

**Common mistake: typing `|` in Python for “divides”.** In Python, `|` is not divisibility. It is **bitwise OR**, an operation on the binary digits of two numbers [from docs](https://docs.python.org/3/reference/expressions.html#binary-bitwise-operations). Twelve is 1100 in binary and three is 0011. Bitwise OR puts a 1 wherever either number has a 1, giving 1111, which is fifteen. So `3 | 12` prints `15`, a number, where you expected a true-or-false answer. Catch it by noticing the output type: a divisibility check must print `True` or `False`. Always write divisibility as `b % a == 0`, or call a function such as `divides(a, b)`.

### ✅ Check yourself

1. Decide each and justify with a multiplier or a reason: $6 \mid 42$, $42 \mid 6$, $8 \mid 0$, $0 \mid 8$. Then use Fact 2 to explain why any number that divides both 84 and 60 must also divide 24.

<details><summary>Worked solution</summary>

$6 \mid 42$ is true: 42 = 6 × 7. $42 \nmid 6$: 42 × 0 = 0 and 42 × 1 = 42, and 6 lies strictly between them, so no whole multiplier works. $8 \mid 0$ is true: 0 = 8 × 0. $0 \nmid 8$: zero times anything is zero, never 8. For the last part, apply Fact 2 with a = 84, b = 60 and q = 1: any d dividing both also divides 84 − 60 × 1 = 24. Section P.15 turns exactly this step into Euclid's algorithm.

</details>

Next: [P.4 Factors and multiples](#factors).

<a id="factors"></a>
## P.4 Factors and multiples

**Prerequisites.** P.3: divisibility.

**In plain words.** When one positive whole number divides another, we have two names for the relationship, one from each side. The smaller number is a **factor** (also called a **divisor**) of the larger. The larger number is a **multiple** of the smaller. “Three is a factor of twelve” and “twelve is a multiple of three” state the same fact as “three divides twelve”. This matches Arithmetic 1A unit 6, where a factor is a quantity being multiplied: 12 = 3 × 4 writes twelve as a product in which three is one of the factors.

**Definition.** For positive integers a and b with $a \mid b$: a is a **factor** (divisor) of b, and b is a **multiple** of a. In this lesson “the factors of n” means the positive factors.

> **Mental model:** Factors are the bag sizes that pack n counters with nothing left over. Multiples are the totals you can reach by filling complete bags of one fixed size: 3, 6, 9, 12, and so on.

**Say it aloud.**

- “Three is a factor of twelve.” “Twelve is a multiple of three.” “The factors of twelve are one, two, three, four, six and twelve.”
- $2 \times 6 = 12$ is read “two times six equals twelve”, and the pair is called “a factor pair of twelve”.

**How to think.** To list all factors of a positive number n:

1. Every n has the factors 1 and n. Write them first.
2. Test candidates in order: 2, 3, 4, and so on.
3. Each time a candidate d divides n, its partner n ÷ d is also a factor. Write both.
4. When does the search end? When the candidate passes its partner, every pair has already appeared. Section P.8 proves that this happens at the square root of n.
5. Does any factor appear twice? Only when d and its partner are equal, which happens exactly when n is a square number.

**Worked by hand.** Find the factors of 36. Pair 1 with 36. Try 2: 36 = 2 × 18, so 2 and 18. Try 3: 36 = 3 × 12, so 3 and 12. Try 4: 36 = 4 × 9, so 4 and 9. Try 5: 5 × 7 = 35 and 5 × 8 = 40, so 5 is not a factor. Try 6: 36 = 6 × 6. The partner equals the candidate, so 6 appears once. Try 7: its partner would have to be smaller than 6, and every smaller candidate has already been tried, so stop. The factors are 1, 2, 3, 4, 6, 9, 12, 18 and 36: nine factors. The count is odd because 6 pairs with itself. The positive multiples of 3 up to 15 are 3, 6, 9, 12 and 15, found by adding 3 each time.

The lesson script prints the same search for 12, testing every candidate from 1 to 12:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/primes.py divisors 12
```

```text
testing every d from 1 to 12: is 12 % d equal to 0?
d=1   12 % 1 = 0   -> divisor
d=2   12 % 2 = 0   -> divisor
d=3   12 % 3 = 0   -> divisor
d=4   12 % 4 = 0   -> divisor
d=5   12 % 5 = 2   -> not a divisor
d=6   12 % 6 = 0   -> divisor
d=7   12 % 7 = 5   -> not a divisor
d=8   12 % 8 = 4   -> not a divisor
d=9   12 % 9 = 3   -> not a divisor
d=10  12 % 10 = 2   -> not a divisor
d=11  12 % 11 = 1   -> not a divisor
d=12  12 % 12 = 0   -> divisor
divisors of 12: [1, 2, 3, 4, 6, 12]
factor pairs (smaller first): 1*12, 2*6, 3*4
```

**Python, line by line.** Start with the simplest possible loop: test every candidate from 1 to n.

```python
n = 36
factors = []
for d in range(1, n + 1):
    if n % d == 0:
        factors.append(d)
print(factors)
print(len(factors))

multiples = list(range(3, 16, 3))
print(multiples)
```

**What each line does.**

- Line 1: Store the number to study.
- Line 2: Start an empty list for the factors found.
- Line 3: Visit every candidate d from 1 to n. The `+ 1` makes n itself included (P.1).
- Lines 4 and 5: Keep d when it divides n.
- Lines 6 and 7: Show the factors and count them.
- Line 8: A range with step 3 lists the multiples of 3 from 3 up to 15. The stopping number 16 is excluded, and 15 is the last multiple before it.
- Line 9: Show the list of multiples.

**Predict, then run.** Write the list of factors, their count and the multiples.

**[run here]**

```text
[1, 2, 3, 4, 6, 9, 12, 18, 36]
9
[3, 6, 9, 12, 15]
```

**Common mistake: swapping “factor” and “multiple”.** “Twelve is a factor of three” is false: twelve does not divide three. Catch it by turning the sentence back into a divisibility statement. “x is a factor of y” becomes $x \mid y$, then check with a multiplier. For positive numbers, a factor is never larger than the number itself; a multiple is never smaller.

### ✅ Check yourself

1. List all factors of 30 using factor pairs, and say how many there are. Why is the count even, while 36 had an odd count?

<details><summary>Worked solution</summary>

Pairs: 1 × 30, 2 × 15, 3 × 10, 5 × 6. Candidate 4 fails, because 4 × 7 = 28 and 4 × 8 = 32. After 5 the next candidate, 6, is already the partner of 5, so stop. The factors are 1, 2, 3, 5, 6, 10, 15 and 30: eight. Each factor pairs with a different partner, so the count is twice the number of pairs. The count of 36 was odd because 36 = 6 × 6, and the factor 6 is its own partner. Thirty is not a square number, so no factor is its own partner.

</details>

Next: [P.5 Remainders: `%`, `//` and `divmod`](#remainders).

<a id="remainders"></a>
## P.5 Remainders: `%`, `//` and `divmod`

**Prerequisites.** Arithmetic 1A unit 7 (quotient and remainder for counts), unit 8 (negative integers). P.3: divisibility.

**In plain words.** Dividing a whole number by a positive whole number gives two answers: the number of complete groups (the **quotient**) and what is left over (the **remainder**). The remainder is always at least zero and always smaller than the divisor. If it were as big as the divisor, another complete group would fit. Python computes the quotient with `//`, the remainder with `%`, and both at once with `divmod`.

**The division theorem.** For any integer a and any positive integer b, there is exactly one pair of integers q and r with

$$a = b \times q + r \quad\text{and}\quad 0 \le r < b.$$

Here q is the quotient and r is the remainder. Python's `a // b` is q and `a % b` is r.

> **Mental model:** Walk along the number line from zero in jumps of size b, and stop at the last jump that does not pass a. The number of jumps is q; the distance still to go is r. For negative a you walk to the left, and you must stop at or just past a, so that the leftover distance r points to the right and is not negative.

**Say it aloud.**

- $a = b \times q + r$ is read “a equals b times q plus r”.
- $0 \le r < b$ is read “r is at least zero and less than b”.
- `17 % 5 == 2` is read “seventeen mod five equals two”, or in full, “the remainder when seventeen is divided by five is two”. “Mod” is short for **modulo**.
- `17 // 5` is read “seventeen floor-divided by five” or “seventeen integer-divided by five”.
- `divmod(17, 5)` is read “div-mod of seventeen and five”. It returns the pair `(3, 2)`.

**How to think.**

1. Is the divisor positive? The theorem above needs b > 0. (Python also allows negative divisors; see the end of this section.)
2. What is the largest multiple of b that does not exceed a? That multiple is b × q.
3. The remainder is what is left: r = a − b × q.
4. Check the two conditions: does b × q + r give back a, and is 0 ≤ r < b?

**Why the pair is unique.** Call a second candidate quotient q′, read “q prime”, and its remainder r′, read “r prime”. The marks label a second pair; they do not mean prime numbers or derivatives. Suppose both pairs work: a = b × q + r = b × q′ + r′, with both remainders between 0 and b − 1. Subtract: b × (q − q′) = r′ − r. The right side lies strictly between −b and b. The left side is a multiple of b. The only multiple of b strictly between −b and b is 0. So r′ = r, and then q′ = q.

**Why “b divides a” means “a % b is 0”.** If a % b is 0, then a = b × q, which is the definition of $b \mid a$. Conversely, if a = b × k for an integer k, then the pair q = k, r = 0 satisfies both conditions, and by uniqueness it is *the* pair, so the remainder is 0. This is the promised justification for the test used in P.3.

**Worked by hand.**

- a = 17, b = 5. The multiples of 5 are 0, 5, 10, 15, 20. The largest that does not exceed 17 is 15 = 5 × 3. So q = 3 and r = 17 − 15 = 2. Check: 5 × 3 + 2 = 17, and 0 ≤ 2 < 5.
- a = −17, b = 5. The multiples of 5 near −17 are −20, −15, −10. The largest that does not exceed −17 is −20 = 5 × (−4). (Note that −15 is larger than −17, so it overshoots.) So q = −4 and r = −17 − (−20) = 3. Check: 5 × (−4) + 3 = −20 + 3 = −17, and 0 ≤ 3 < 5. Python agrees: `-17 // 5` is −4 and `-17 % 5` is 3. The quotient −4 is the **floor** of −3.4, the largest integer that is at most −3.4.

**Python, line by line.**

```python
print(17 // 5, 17 % 5)
print(divmod(17, 5))
q, r = divmod(17, 5)
print(5 * q + r == 17, 0 <= r < 5)
print(-17 // 5, -17 % 5)
print(5 * (-17 // 5) + (-17 % 5))
import math
print(math.fmod(-17, 5))
print(17 % -5)
try:
    print(17 % 0)
except ZeroDivisionError as error:
    print("error:", error)
```

**What each line does.**

- Line 1: Quotient and remainder separately.
- Line 2: `divmod` returns both as a **tuple**, a fixed pair written in parentheses.
- Line 3: `q, r = divmod(17, 5)` **unpacks** the pair: the first value goes to `q`, the second to `r`.
- Line 4: The reconstruction check from the theorem. `0 <= r < 5` is a **chained comparison**, read “r is at least zero and less than five”; Python treats it as `0 <= r and r < 5`.
- Lines 5 and 6: The negative case and its reconstruction.
- Line 7: `import math` loads Python's mathematics module.
- Line 8: `math.fmod` follows a different convention, explained below.
- Line 9: A negative divisor.
- Lines 10 to 13: `try:` runs a line that might fail. If it raises the named error, Python jumps to the `except` line instead of stopping the program. `as error` stores the error so it can be printed.

**Predict, then run.** Write every line. For line 8, guess.

**[run here]**

```text
3 2
(3, 2)
True True
-4 3
-17
-2.0
-3
error: integer modulo by zero
```

Python always picks the quotient by rounding down (the floor). The remainder therefore has the same sign as the divisor: with a positive divisor, the remainder is never negative [from docs](https://docs.python.org/3/reference/expressions.html#binary-arithmetic-operations). Some other languages, including C, round the quotient toward zero instead ([C reference: arithmetic operators](https://en.cppreference.com/w/c/language/operator_arithmetic)). With that rule −17 divided by 5 gives quotient −3 and remainder −17 − 5 × (−3) = −2. `math.fmod` follows that rule and prints `-2.0` (as a float) [from docs](https://docs.python.org/3.13/library/math.html#math.fmod). With the negative divisor −5, Python's rule gives 17 = (−5) × (−4) + (−3): the remainder −3 has the sign of the divisor. This lesson uses positive divisors from here on. Division by zero is undefined, as Arithmetic 1A unit 7 showed, and Python refuses with an error rather than inventing an answer.

**Common mistake: expecting `-17 % 5` to be `-2`.** Programmers who learned another language first often expect −2. Catch it with the reconstruction check: compute `b * (a // b) + a % b` and compare with a, then check `0 <= a % b < b`. If you copy a formula from C or JavaScript code into Python, test it on one negative input first.

### ✅ Check yourself

1. Compute by hand `divmod(100, 7)` and `divmod(-100, 7)`, and check both with the reconstruction rule.

<details><summary>Worked solution</summary>

For 100: the multiples of 7 near 100 are 98 = 7 × 14 and 105 = 7 × 15. The largest not exceeding 100 is 98, so q = 14 and r = 2. Check: 7 × 14 + 2 = 100, and 0 ≤ 2 < 7. The answer is `(14, 2)`. For −100: the multiples near −100 are −105 = 7 × (−15) and −98 = 7 × (−14). The value −98 is larger than −100, so it overshoots. The largest not exceeding −100 is −105, so q = −15 and r = −100 − (−105) = 5. Check: 7 × (−15) + 5 = −100, and 0 ≤ 5 < 7. The answer is `(-15, 5)`.

</details>

Next: [P.6 Prime and composite numbers](#prime-definition).

<a id="prime-definition"></a>
## P.6 Prime and composite numbers

**Prerequisites.** P.3–P.4: divisibility and factors.

**In plain words.** Some whole numbers can be split into a product of two smaller whole numbers; others cannot. Twelve splits as 3 × 4. Seven does not split: its only factors are 1 and 7. A number larger than one that cannot be split is **prime**. A number larger than one that can be split is **composite**. The number one is neither, and the reason is a deliberate choice explained below.

**Definitions.**

- A **prime number** is an integer p greater than 1 whose only positive divisors are 1 and p.
- A **composite number** is an integer n greater than 1 that is not prime. Equivalently, n has a divisor d with 1 < d < n. Equivalently again, n = a × b for integers a and b that are both strictly between 1 and n.
- The number 1 is neither prime nor composite. Zero and the negative integers are also neither: in this lesson, as in most of mathematics, “prime number” means a positive integer.

A divisor d with 1 < d < n is called a **witness** that n is composite: it is the evidence. To show 51 is composite, it is enough to show the witness 3, because 51 = 3 × 17.

> **Mental model:** A composite number is a rectangle of counters that you can arrange with at least two rows and at least two columns. A prime number of counters can only make a single row.

**Say it aloud.**

- “p is prime” and “n is composite”.
- “Fifteen is composite, because fifteen equals three times five.”
- “Three is a witness that fifteen is composite.”
- “One is neither prime nor composite.”

**How to think.** Facing “is n prime?”:

1. Is n greater than 1? If not, it is not prime. Stop.
2. Is there a divisor d with 1 < d < n? Look for one.
3. If you find one, n is composite, and d is your witness. Write the product: n = d × (n ÷ d).
4. If you can show that no such d exists, n is prime. Sections P.7 to P.10 make “show that no such d exists” into a finite, checkable procedure.

**Why 1 is not prime.** The number 1 has exactly one positive divisor, itself. The definition demands a number greater than 1, so 1 fails it. Why write the definition that way? Because mathematicians choose definitions so that the important theorems can be stated simply. Section P.13 proves that every number larger than 1 is a product of primes in exactly one way: 12 = 2 × 2 × 3, and no other list of primes multiplies to 12. If 1 counted as a prime, then 12 = 1 × 2 × 2 × 3 = 1 × 1 × 2 × 2 × 3 would be further “different” factorizations, and the theorem would need an exception. Excluding 1 removes the exception.

**Why 2 is the only even prime.** An **even** number is a multiple of 2. The number 2 has divisors 1 and 2 only, so it is prime. Now take any even number n larger than 2. Then n = 2 × (n ÷ 2), and 1 < 2 < n. So 2 is a witness, and n is composite. Every even integer greater than 2 is therefore composite.

**Worked by hand.** Classify 1 to 12.

| n | a witness, or the reason | class |
|---|---|---|
| 1 | only one positive divisor | neither |
| 2 | divisors 1, 2 | prime |
| 3 | divisors 1, 3 | prime |
| 4 | 4 = 2 × 2 | composite |
| 5 | divisors 1, 5 | prime |
| 6 | 6 = 2 × 3 | composite |
| 7 | divisors 1, 7 | prime |
| 8 | 8 = 2 × 4 | composite |
| 9 | 9 = 3 × 3 | composite |
| 10 | 10 = 2 × 5 | composite |
| 11 | divisors 1, 11 | prime |
| 12 | 12 = 2 × 6 | composite |

**Python, line by line.** The definition says a prime has exactly two positive divisors: 1 and itself. The simplest program counts divisors.

```python
def count_divisors(n):
    count = 0
    for d in range(1, n + 1):
        if n % d == 0:
            count = count + 1
    return count

for n in range(1, 13):
    c = count_divisors(n)
    if c == 2:
        label = "prime"
    elif n == 1:
        label = "neither"
    else:
        label = "composite"
    print(n, c, label)
```

**What each line does.**

- Lines 1 to 6: `count_divisors` tests every candidate from 1 to n and counts the ones that divide n.
- Line 7: The loop visits n = 1 to 12.
- Line 8: Count the divisors of the current n once and keep the count under the name `c`.
- Lines 9 and 10: Exactly two divisors means prime.
- Lines 11 and 12: `elif` means “else, if”: it is checked only when the earlier `if` was false. The number 1 has one divisor.
- Lines 13 and 14: Everything else, which here means three or more divisors, is composite.
- Line 15: Print the number, its divisor count and its class.

**Predict, then run.** Write all twelve lines, with each divisor count.

**[run here]**

```text
1 1 neither
2 2 prime
3 2 prime
4 3 composite
5 2 prime
6 4 composite
7 2 prime
8 4 composite
9 3 composite
10 4 composite
11 2 prime
12 6 composite
```

**Common mistake: judging primality by appearance.** Three tempting errors: calling 1 prime, calling 2 composite because it is even, and calling an odd number prime because it is odd. The odd composites 9, 15, 21, 27, 33, 39, 45, 49, 51 and 57 all fool people. Fifty-one is the classic: 51 = 3 × 17. Catch these errors by demanding evidence. A claim “composite” needs a witness; a claim “prime” needs a check of every possible divisor (or the shortcut proved in P.8).

### ✅ Check yourself

1. Classify 1, 2, 21, 29, 51 and 91. Give a witness for every composite.

<details><summary>Worked solution</summary>

1 is neither: it has one positive divisor. 2 is prime: its divisors are 1 and 2. 21 is composite with witness 3: 21 = 3 × 7. 29 is prime: none of 2, 3, 4 or 5 divides it (29 leaves remainders 1, 2, 1 and 4), and P.8 shows that these are the only candidates that need testing, because 6 × 6 = 36 is already bigger than 29. 51 is composite with witness 3: 51 = 3 × 17. 91 is composite with witness 7: 91 = 7 × 13.

</details>

Next: [P.7 Testing primality by trial division](#naive).

<a id="naive"></a>
## P.7 Testing primality by trial division

**Prerequisites.** P.2: functions and `return`. P.6: the definition of prime.

**In plain words.** The definition gives a direct test. To decide whether n is prime, try every possible divisor d from 2 up to n − 1. If one of them divides n, stop: n is composite. If none of them does, n is prime. Trying candidate divisors one at a time is called **trial division**. This first version follows the definition literally. It is slow, and later sections make it fast, but it is the version you can trust without any further argument.

> **Mental model:** A guard checks a list of suspects in order. The first suspect caught ends the search with “composite”. Only after the whole list is cleared can the guard say “prime”.

**Say it aloud.**

- “For each d from two up to n minus one: if n mod d equals zero, n is composite.”
- “If the loop finishes without finding a divisor, n is prime.”
- The function name `is_prime_naive(n)` is read “is n prime, the naive way?” A function whose name starts with `is_` conventionally returns `True` or `False`.

**How to think.**

1. Which inputs need special handling? Numbers below 2 are not prime, and the loop would not catch them: for n = 1 the range from 2 to 0 is empty, so the loop would find nothing and wrongly answer “prime”.
2. What happens on finding a divisor? Return `False` at once. No later candidate can change the answer.
3. When may the function answer `True`? Only after the loop has finished, because only then has every candidate been cleared.
4. How much work is done? For a prime n, the loop tries all n − 2 candidates.

**Worked by hand.** Test 15: try d = 2: 15 = 2 × 7 + 1, remainder 1. Try d = 3: 15 = 3 × 5 + 0, remainder 0. So 3 divides 15, and 15 is composite after two divisions. Test 13: try d = 2, 3, …, 12. The remainders are 1, 1, 1, 3, 1, 6, 5, 4, 3, 2, 1. None is zero, so 13 is prime, after 11 divisions. The script prints both traces:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/primes.py trace 15 --method naive
```

```text
is 15 prime?  method=naive: try d = 2, 3, ..., 14
d=2   15 % 2 = 1
d=3   15 % 3 = 0  -> 3 divides 15: composite (15 = 3 * 5)
divisions used: 2
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/primes.py trace 13 --method naive
```

```text
is 13 prime?  method=naive: try d = 2, 3, ..., 12
d=2   13 % 2 = 1
d=3   13 % 3 = 1
d=4   13 % 4 = 1
d=5   13 % 5 = 3
d=6   13 % 6 = 1
d=7   13 % 7 = 6
d=8   13 % 8 = 5
d=9   13 % 9 = 4
d=10  13 % 10 = 3
d=11  13 % 11 = 2
d=12  13 % 12 = 1
no divisor found: 13 is prime
divisions used: 11
```

**Python, line by line.** First the test itself. Then a second version that also counts its divisions, so that later sections can measure their savings.

```python
def is_prime_naive(n):
    if n < 2:
        return False
    for d in range(2, n):
        if n % d == 0:
            return False
    return True

primes = []
for n in range(0, 30):
    if is_prime_naive(n):
        primes.append(n)
print(primes)

def naive_with_count(n):
    divisions = 0
    if n < 2:
        return False, divisions
    for d in range(2, n):
        divisions = divisions + 1
        if n % d == 0:
            return False, divisions
    return True, divisions

print(naive_with_count(15))
print(naive_with_count(13))
print(naive_with_count(97))
```

**What each line does.**

- Lines 1 to 3: Reject 0 and 1 (and any smaller number) at once.
- Line 4: `range(2, n)` produces 2, 3, …, n − 1. It stops before n, which is exactly what we want: n always divides itself.
- Lines 5 and 6: A divisor proves n composite.
- Line 7: This line is reached only if the loop finished without returning. Its indentation matches the `for`, not the `if`: it belongs to the function, after the loop.
- Lines 8 to 12: Collect the primes below 30.
- Lines 13 to 21: The same test, with a counter that goes up by one before every remainder is computed. `return False, divisions` returns a tuple of two values, like `divmod` in P.5.
- Lines 22 to 24: Three counted tests.

**Predict, then run.** Write the list of primes below 30 and the three tuples. For 97, predict the count from the rule “a prime n costs n − 2 divisions”.

**[run here]**

```text
[2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
(False, 2)
(True, 11)
(True, 95)
```

**Common mistake: answering “prime” inside the loop.** A very common first attempt puts `return True` in an `else` branch inside the loop:

```python
def is_prime_wrong(n):
    for d in range(2, n):
        if n % d == 0:
            return False
        else:
            return True

print(is_prime_wrong(9))
print(is_prime_wrong(15))
print(is_prime_wrong(2))
```

**[run here]**

```text
True
True
None
```

For 9, the first candidate is 2. Since 9 % 2 is 1, the `else` branch returns `True` at once, and the candidate 3 is never tried. For 2, the range from 2 to 2 is empty, the body never runs, and the function falls off its end and returns `None`. Catch both bugs with a fixed test list that includes the edge cases 0, 1 and 2 and odd composites such as 9, 15 and 25. A correct test must answer `False, False, True, False, False, False` for 0, 1, 2, 9, 15, 25.

### ✅ Check yourself

1. Trace the naive test by hand for 21 and for 23. How many divisions does each use, and what does each return?

<details><summary>Worked solution</summary>

21: d = 2 leaves remainder 1; d = 3 leaves remainder 0, because 21 = 3 × 7. The test returns `False` after 2 divisions. 23: it is prime, so every candidate from 2 to 22 is tried and none divides it. That is 22 − 2 + 1 = 21 candidates, so 21 divisions, and the test returns `True`. The count follows the rule “a prime n costs n − 2 divisions”: 23 − 2 = 21.

</details>

Next: [P.8 Why stopping at the square root is enough](#sqrt-bound).

<a id="sqrt-bound"></a>
## P.8 Why stopping at the square root is enough

**Prerequisites.** P.4: factor pairs. P.7: the naive test. Arithmetic 1A unit 27: square roots.

**In plain words.** Take an integer n greater than 1. Its positive factors come in pairs: if d divides n, so does its partner n ÷ d. In every pair, one member is at most the square root of n and the other is at least the square root. So if n has any factor pair other than 1 × n, the smaller member of that pair is at most the square root of n. Therefore it is enough to test candidates from 2 through the integer square root. If none divides n, no larger divisor below n can exist either, because its partner would have been found already.

> **Mental model:** Picture all factor pairs of n as a seesaw balanced at the square root of n. If one end of a pair rises above the balance point, the other end must sit below it. You only need to search below the balance point.

**Say it aloud.**

- $n = a \times b$ with $a \le b$ is read “n equals a times b, with a at most b”.
- $a \le \sqrt{n}$ is read “a is at most the square root of n”.
- $\lfloor \sqrt{n} \rfloor$ is read “the floor of the square root of n”: the largest whole number whose square is at most n. Python computes it exactly with `math.isqrt(n)`, read “math dot i-sqrt of n” or “the integer square root of n”.
- “For an integer n greater than one, if n has no divisor from two through its integer square root, then n is prime.”

**How to think.** The argument has six steps. Ask each as a question.

1. Suppose n is composite. What does that give me? A product n = a × b with 1 < a < n and 1 < b < n.
2. Can I order the two factors? Yes: name them so that a ≤ b. (If not, swap the names.)
3. What do I get by multiplying both sides of a ≤ b by a? Multiplying both sides of an inequality by a positive number keeps it true, so a × a ≤ a × b.
4. What is a × b? It is n. So a × a ≤ n.
5. What does a × a ≤ n say about a? Its square is at most n, so a ≤ √n. Because a is a whole number, a ≤ ⌊√n⌋.
6. Now turn it around. Steps 1 to 5 show: “if n is composite, then n has a divisor a with 2 ≤ a ≤ ⌊√n⌋”. The same claim, said the other way round, is: “if n has no divisor between 2 and ⌊√n⌋, then n is not composite”. A number larger than 1 that is not composite is prime.

Step 6 uses a rule of logic called the **contrapositive**: the sentence “if A, then B” makes exactly the same claim as “if not B, then not A”. Example: “if it is raining, the ground is wet” makes the same claim as “if the ground is not wet, it is not raining”.

**Worked by hand.** Concrete numbers come first.

- n = 36. The factor pairs are 1 × 36, 2 × 18, 3 × 12, 4 × 9 and 6 × 6. The square root of 36 is 6. In every pair, the smaller member (1, 2, 3, 4, 6) is at most 6, and the larger member (36, 18, 12, 9, 6) is at least 6.
- n = 91. The square root of 91 lies between 9 and 10, because 9 × 9 = 81 ≤ 91 < 100 = 10 × 10. So ⌊√91⌋ = 9. The factorization 91 = 7 × 13 has its smaller member 7 ≤ 9. Testing 2 to 9 finds the witness 7.
- n = 97. Again 81 ≤ 97 < 100, so ⌊√97⌋ = 9. Test 2, 3, …, 9: none divides 97. By the argument, 97 is prime, after 8 divisions instead of the naive 95.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/primes.py trace 97 --method sqrt
```

```text
is 97 prime?  method=sqrt: isqrt(97) = 9; try d = 2, 3, ..., 9
d=2   97 % 2 = 1
d=3   97 % 3 = 1
d=4   97 % 4 = 1
d=5   97 % 5 = 2
d=6   97 % 6 = 1
d=7   97 % 7 = 6
d=8   97 % 8 = 1
d=9   97 % 9 = 7
no divisor found: 97 is prime
divisions used: 8
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/primes.py trace 91 --method sqrt
```

```text
is 91 prime?  method=sqrt: isqrt(91) = 9; try d = 2, 3, ..., 9
d=2   91 % 2 = 1
d=3   91 % 3 = 1
d=4   91 % 4 = 3
d=5   91 % 5 = 1
d=6   91 % 6 = 1
d=7   91 % 7 = 0  -> 7 divides 91: composite (91 = 7 * 13)
divisions used: 6
```

**Python, line by line.**

```python
import math

print(math.isqrt(36), math.isqrt(91), math.isqrt(97), math.isqrt(99), math.isqrt(100))

def is_prime_naive(n):
    if n < 2:
        return False
    for d in range(2, n):
        if n % d == 0:
            return False
    return True

def is_prime_sqrt(n):
    if n < 2:
        return False
    for d in range(2, math.isqrt(n) + 1):
        if n % d == 0:
            return False
    return True

mismatches = 0
for n in range(0, 2000):
    if is_prime_sqrt(n) != is_prime_naive(n):
        mismatches = mismatches + 1
print("disagreements below 2000:", mismatches)
```

**What each line does.**

- Line 1: Load the mathematics module, which provides `isqrt`.
- Line 2: Five integer square roots. Predict each by asking “which whole number, squared, is at most n, while the next one squared is above n?”
- Lines 3 to 9: The naive test from P.7, kept as the trusted reference.
- Lines 10 to 16: The new test. The only change is the range: it stops at `math.isqrt(n) + 1`, so the last candidate is ⌊√n⌋ itself.
- Lines 17 to 21: Cross-check: run both tests on every n below 2000 and count disagreements. Agreement on 2000 inputs is evidence, not proof; the six-step argument is the proof.

**Predict, then run.** Write the five square roots and the disagreement count.

**[run here]**

```text
6 9 9 9 10
disagreements below 2000: 0
```

**Common mistake: forgetting the `+ 1`.** The range must *include* ⌊√n⌋. Without the `+ 1`, the range stops one short, and a perfect square of a prime slips through, because its only witness is exactly its square root:

```python
import math

def is_prime_sqrt_wrong(n):
    if n < 2:
        return False
    for d in range(2, math.isqrt(n)):
        if n % d == 0:
            return False
    return True

for n in [25, 49, 91, 97]:
    print(n, is_prime_sqrt_wrong(n))
```

**[run here]**

```text
25 True
49 True
91 False
97 True
```

For 25, `math.isqrt(25)` is 5, so `range(2, 5)` tries 2, 3 and 4 and never 5. The function calls 25 prime. Catch this bug by always including squares of primes (4, 9, 25, 49, 121) in your test list.

### ✅ Check yourself

1. Which candidates must you test to decide whether 221 is prime? Carry out the test.

<details><summary>Worked solution</summary>

First find ⌊√221⌋: 14 × 14 = 196 ≤ 221 and 15 × 15 = 225 > 221, so it is 14. Test d = 2 to 14. The remainders of 221 are: by 2, 1; by 3, 2; by 4, 1; by 5, 1; by 6, 5; by 7, 4; by 8, 5; by 9, 5; by 10, 1; by 11, 1; by 12, 5; by 13, 0. So 13 divides 221 (221 = 13 × 17), and 221 is composite. The search stopped at 13, which is at most 14, as the argument promised.

</details>

Next: [P.9 Integer square roots and the float trap](#isqrt).

<a id="isqrt"></a>
## P.9 Integer square roots and the float trap

**Prerequisites.** P.8: the square-root bound. Arithmetic 1A unit 31: a float stores a nearby value, not always the exact one.

**In plain words.** There are two tempting ways to get the bound ⌊√n⌋ in Python: `int(n ** 0.5)` and `math.isqrt(n)`. They look equivalent. They are not. The expression `n ** 0.5` converts n to a float and computes an approximate root; `int(...)` then chops off the fractional part. For large n the float is slightly wrong, and the chopped result can be off by one in either direction. `math.isqrt(n)` works with exact integers and always returns the true floor of the square root [from docs](https://docs.python.org/3.13/library/math.html#math.isqrt). Use `math.isqrt` for every integer square root.

> **Mental model:** A float is a ruler with a fixed number of marks. Near 1 the marks are close together. Near 10¹⁶ they are about 2 apart, so the ruler cannot even point at every whole number, and a square root read off it can land on the wrong side of a whole number.

**Say it aloud.**

- `int(n ** 0.5)` is read “int of n to the power one half”.
- `math.isqrt(n)` is read “the integer square root of n”.
- $r^2 \le n < (r+1)^2$ is read “r squared is at most n, and n is less than r plus one, squared”. This pair of inequalities is the *definition* of r = ⌊√n⌋, and it can be checked with exact integer arithmetic.

**How to think.**

1. Do I need an exact integer answer? A loop bound does.
2. Could the number be large? Floats represent every whole number only up to 2⁵³ = 9,007,199,254,740,992 (about 9.0 × 10¹⁵), because a Python float carries 53 bits of precision [from docs](https://docs.python.org/3/tutorial/floatingpoint.html). Above that, some whole numbers cannot be stored at all.
3. Can I check the answer exactly? Yes: an integer r is ⌊√n⌋ exactly when r × r ≤ n < (r + 1) × (r + 1).

**Worked by hand.** Take n = 67108865² − 1 = 4,503,599,761,588,224. The true root lies just below 67,108,865, because n is one less than that number's square. So ⌊√n⌋ = 67,108,864. Check: 67,108,864² = 4,503,599,627,370,496 ≤ n, and 67,108,865² = n + 1 > n. The float calculation rounds the root up to exactly 67,108,865.0, and `int` keeps 67,108,865, one too many.

**Python, line by line.**

```python
import math

n = 4503599761588224
print(n == 67108865 ** 2 - 1)
print(n ** 0.5)
print(int(n ** 0.5), math.isqrt(n))
r = math.isqrt(n)
print(r * r <= n < (r + 1) * (r + 1))
f = int(n ** 0.5)
print(f * f <= n)
```

**What each line does.**

- Line 1: Load `math`.
- Line 2: Store the test number.
- Line 3: Confirm the number is one less than a square.
- Line 4: Show the float root. It prints as a whole number with `.0`.
- Line 5: Compare the two bounds.
- Lines 6 and 7: Check `isqrt` against the exact definition.
- Lines 8 and 9: Check the float bound against the first half of the definition: its square must not exceed n.

**Predict, then run.** Write the five lines. The third line compares the two bounds; the last two lines decide which bound is right.

**[run here]**

```text
True
67108865.0
67108865 67108864
True
False
```

An answer one too large, as here, makes a primality test do one extra harmless division. An answer one too small is dangerous: it can skip the only witness. It happens, for example, just above 2⁵³. The number p = 9,007,199,254,740,997 is prime: `is_prime` from P.10 confirmed it with 47,453,133 divisions in 1.3 seconds on this laptop (saved in the evidence folder as `p_2pow53_is_prime.txt`). Its square n = p × p is composite, and its only prime factor is p. The float bound for n is p − 1:

```python
import math

p = 9007199254740997
n = p * p
bound_float = int(n ** 0.5)
bound_exact = math.isqrt(n)
print(bound_float, bound_exact, p - bound_float)
found_float = []
for d in range(bound_float - 5, bound_float + 1):
    if n % d == 0:
        found_float.append(d)
found_exact = []
for d in range(bound_exact - 5, bound_exact + 1):
    if n % d == 0:
        found_exact.append(d)
print("divisors among the last six float-bound candidates:", found_float)
print("divisors among the last six exact-bound candidates:", found_exact)
```

**[run here]**

```text
9007199254740996 9007199254740997 1
divisors among the last six float-bound candidates: []
divisors among the last six exact-bound candidates: [9007199254740997]
```

The block checks only the last six candidates under each bound, because those are where the two loops differ. A full test loop with the float bound would try 2, 3, …, p − 1 and never reach p. No candidate in that range divides n, since p is n's only prime factor, so the test would call n prime. We cannot run that loop to the end: it needs about 4.5 × 10¹⁵ odd divisions, which at the rate measured above (about 3.6 × 10⁷ per second) is roughly four years (my estimate). The script collects these comparisons:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/primes.py float-sqrt
```

```text
                                 n        int(n**0.5)      math.isqrt(n)  agree
                                10                  3                  3  True   (small)
                  4503599761588224           67108865           67108864  False   (67108865**2 - 1)
  81129638414606771767781552554009   9007199254740996   9007199254740997  False   (p**2 with p = 9007199254740997)
for n = p*p the float bound is 9007199254740996, which is p - 1:
a loop over range(2, 9007199254740996 + 1) never tries d = p, the only prime factor of n
```

**Common mistake: trusting a float for an integer question.** `int(math.sqrt(n))` has the same flaw as `int(n ** 0.5)`, because `math.sqrt` also returns a float. The bug is invisible on small test numbers, which is why it survives. Catch it by checking the defining inequalities r × r ≤ n < (r + 1) × (r + 1) in exact integers, or avoid it entirely: write `math.isqrt(n)`, or loop with the condition `d * d <= n`, which never computes a root at all.

### ✅ Check yourself

1. Find ⌊√(10¹⁶ − 1)⌋ by hand using the defining inequalities, without a calculator. Then say what `int((10**16 - 1) ** 0.5)` returns and why.

<details><summary>Worked solution</summary>

Try r = 10⁸ − 1 = 99,999,999. Its square is 10¹⁶ − 2 × 10⁸ + 1, which is at most 10¹⁶ − 1. The next whole number, 10⁸, has square 10¹⁶, which is greater than 10¹⁶ − 1. So ⌊√(10¹⁶ − 1)⌋ = 99,999,999. The float version first stores 10¹⁶ − 1 as a float. That number is above 2⁵³, and the nearest float is exactly 10¹⁶, so the float root is exactly 10⁸ and `int` returns 100,000,000, one too many:

```python
import math
print(math.isqrt(10**16 - 1), int((10**16 - 1) ** 0.5))
```

**[run here]**

```text
99999999 100000000
```

</details>

Next: [P.10 Skipping even divisors, and measuring the saving](#odd).

<a id="odd"></a>
## P.10 Skipping even divisors, and measuring the saving

**Prerequisites.** P.3 Fact 1. P.6: 2 is the only even prime. P.8: the square-root bound.

**In plain words.** After checking the candidate 2 once, an odd number can never be divided by any even candidate. So the test can skip every even candidate and try only 3, 5, 7, 9, and so on, up to the square root. That halves the remaining work. The saving is real, but much smaller than the saving from the square root. This section measures both savings by counting divisions.

> **Mental model:** Once you know a number is odd, every even suspect has an alibi. Checking them is wasted effort.

**Say it aloud.**

- `range(3, math.isqrt(n) + 1, 2)` is read “the range from three up to the integer square root of n, inclusive, in steps of two”.
- “If an even number divided n, then two would divide n.”

**How to think.**

1. Why is skipping safe? Suppose an even d divides n. Then 2 divides d, and d divides n, so 2 divides n by P.3 Fact 1. But we already checked that 2 does not divide n. So no even candidate can succeed.
2. What changes in the code? Check 2 separately, then start at 3 with step 2.
3. Which inputs need care now? The number 2 itself is prime, so it must return `True` before the “divisible by 2” check would reject it.
4. How do I know it helped? Count the divisions and compare.

**Worked by hand.** For 97: check 2 (remainder 1), then the odd candidates up to 9: 3, 5, 7, 9. That is five divisions, against eight for the sqrt method and 95 for the naive method. For 91: check 2, then 3, 5, 7. The last one divides 91, after four divisions.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/primes.py trace 97 --method odd
```

```text
is 97 prime?  method=odd: isqrt(97) = 9; try d = 2, then odd d = 3, 5, ..., up to 9
d=2   97 % 2 = 1
d=3   97 % 3 = 1
d=5   97 % 5 = 2
d=7   97 % 7 = 6
d=9   97 % 9 = 7
no divisor found: 97 is prime
divisions used: 5
```

**Python, line by line.**

```python
import math

def is_prime(n):
    if n < 2:
        return False
    if n == 2:
        return True
    if n % 2 == 0:
        return False
    for d in range(3, math.isqrt(n) + 1, 2):
        if n % d == 0:
            return False
    return True

def odd_with_count(n):
    if n < 2:
        return False, 0
    if n == 2:
        return True, 0
    divisions = 1
    if n % 2 == 0:
        return False, divisions
    for d in range(3, math.isqrt(n) + 1, 2):
        divisions = divisions + 1
        if n % d == 0:
            return False, divisions
    return True, divisions

checks = []
for n in [0, 1, 2, 3, 4, 9, 25, 91, 97]:
    checks.append(is_prime(n))
print(checks)
print(odd_with_count(97), odd_with_count(91), odd_with_count(1000003))
```

**What each line does.**

- Line 1: Load `math` for `isqrt`.
- Lines 2 to 12: The odd-only test. The checks happen in a fixed order: below 2, exactly 2, any other even number, then odd candidates.
- Lines 13 to 25: The same test with a counter. The single check by 2 counts as one division.
- Lines 26 to 29: A test list that includes the edge cases and prime squares from the earlier common mistakes.
- Line 30: Three counted tests. For 1,000,003, `math.isqrt` gives 1000, because 1000² = 1,000,000 ≤ 1,000,003 < 1,002,001 = 1001².

**Predict, then run.** Write the list of nine answers and the three tuples. For 1,000,003, count the odd numbers from 3 to 999 and add one for the check by 2.

**[run here]**

```text
[False, False, True, True, False, False, False, False, True]
(True, 5) (False, 4) (True, 500)
```

**Reading the experiment from the 🔬 Do block.** Run the experiment command if you have not yet; your prediction should already be in your log.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/primes.py experiment
```

```text
Divisions (remainders n % d) used to test single numbers:
        n prime?     naive   sqrt   odd
       97   True        95      8     5
       91  False         6      6     4
     7919   True      7917     87    44
  1000001  False       100    100    51
  1000003   True   1000001    999   500

Total divisions to test every n from 2 to N:
      N       naive      sqrt      odd naive/sqrt sqrt/odd
    100        1133       236      185        4.8     1.28
   1000       78022      5288     3349       14.8     1.58
  10000     5775223    117527    65956       49.1     1.78
```

Read the top table first. For a prime n, the naive method uses n − 2 divisions (95 for 97; 1,000,001 for 1,000,003). The sqrt method uses ⌊√n⌋ − 1 (8 for 97; 999 for 1,000,003). The odd method uses about half of that, plus one (5 and 500). For a composite with a small factor, all three methods stop early: 1,000,001 = 101 × 9901, so even the naive method stops after 100 divisions. Cost depends on the input, which is the spread the Do block asked you to watch.

Now the totals. Each time N grows tenfold, the naive-to-sqrt ratio grew from 4.8 to 14.8 to 49.1: roughly threefold each step. That is the observed pattern; a reasonable explanation is that the primes dominate the naive total, and for a prime the ratio of n to √n grows by √10 ≈ 3.16 when n grows tenfold. The sqrt-to-odd ratio grew from 1.28 to 1.58 to 1.78. It stays below 2, because skipping even candidates can at most halve the candidates tried, and composites with small factors stop early under both methods. Score your prediction against these numbers in your log.

**Common mistake: stepping by 2 from the wrong start.** Writing `range(2, math.isqrt(n) + 1, 2)` tries 2, 4, 6, …: only even candidates, the useless ones. Every odd composite then passes as prime:

```python
import math

def is_prime_bad_start(n):
    if n < 2:
        return False
    for d in range(2, math.isqrt(n) + 1, 2):
        if n % d == 0:
            return False
    return True

print(is_prime_bad_start(9), is_prime_bad_start(15), is_prime_bad_start(10))
```

**[run here]**

```text
True True False
```

Catch it by printing the candidate list, `list(range(...))`, for one small n and reading it, and by keeping odd composites (9, 15, 21, 25) in every test list.

### ✅ Check yourself

1. How many divisions does the odd method use for 101? List them. How many does the naive method use?

<details><summary>Worked solution</summary>

⌊√101⌋ = 10, because 10 × 10 = 100 ≤ 101 < 121. The odd method checks 2, then the odd candidates 3, 5, 7 and 9. The remainders are 1, 2, 1, 3 and 2: none is zero, so 101 is prime, after five divisions. The naive method tries 2 to 100, which is 99 divisions, because 101 is prime and a prime n costs n − 2.

</details>

Next: [P.11 The Sieve of Eratosthenes](#sieve).

<a id="sieve"></a>
## P.11 The Sieve of Eratosthenes

**Prerequisites.** P.1–P.2 (lists and loops). P.8: a composite number n has a divisor between 2 and √n.

**In plain words.** Trial division answers “is this one number prime?” Often you want all the primes up to some limit N instead. The **Sieve of Eratosthenes**, named after a Greek scholar of the third century BCE ([MacTutor biography of Eratosthenes](https://mathshistory.st-andrews.ac.uk/Biographies/Eratosthenes/)), does that without a single division. Write down every number from 2 to N. The first number, 2, is prime; cross out every later multiple of 2. The next number not crossed out, 3, is prime; cross out every later multiple of 3. Repeat. The numbers never crossed out are exactly the primes.

> **Mental model:** Each prime, as soon as it is found, removes all of its own multiples from the board. A composite number is always removed by its smallest prime factor before the sweep reaches it.

**Say it aloud.**

- “For each p from two while p squared is at most N: if p is still a candidate, cross out every multiple of p from p squared up to N.”
- `range(p * p, limit + 1, p)` is read “the range from p squared up to the limit, inclusive, in steps of p”.
- `is_candidate[k]` is read “is-candidate at index k”: the entry of the list in position k.

**How to think.** First strengthen P.8's divisor bound to a *prime* divisor bound. For a composite n, choose its smallest divisor d greater than 1. P.8 gives some divisor at most √n, so this smallest d is also at most √n. If d were composite, it would have a divisor e with 1 < e < d. Then e would divide n by P.3 Fact 1, contradicting the choice of d. Thus d is prime. If n ≤ N, then d ≤ √n ≤ √N. Read the last line as “d is at most the square root of n, which is at most the square root of N”.

Three questions now make the method correct and fast.

1. *Why is the smallest number left a prime?* Suppose the sweep reaches a number m that is not crossed out. If m were composite, its smallest prime factor q would be smaller than m. The sweep reached q earlier and crossed out all multiples of q, including m. So m cannot be composite. It is prime.
2. *Why start crossing at p × p, not at 2 × p?* A smaller multiple k × p with 2 ≤ k < p has a prime factor smaller than p: k itself if k is prime, or the smallest divisor of k greater than 1 by the argument above. That smaller prime already crossed the multiple out. Starting at p × p skips only work that was already done.
3. *Why stop when p × p > N?* The argument above shows that every composite number up to N has a prime factor at most √N. So once p exceeds √N, every composite up to N has already been crossed out.

**Worked by hand.** Run the sieve on 2 to 30. Write the numbers 2 to 30. Take p = 2: it is not crossed out, so it is prime. Cross out 4, 6, 8, …, 30. Take p = 3: not crossed out, so prime. Cross out from 9 in steps of 3: 9, 12, 15, 18, 21, 24, 27, 30. Four of those (12, 18, 24, 30) were already crossed out by 2. Take p = 4: crossed out, skip. Take p = 5: prime; 5 × 5 = 25, so cross out 25 and 30 (30 again). Take p = 6: 6 × 6 = 36 > 30, so stop. The survivors are 2, 3, 5, 7, 11, 13, 17, 19, 23 and 29: ten primes. The primes 7, 11, 13 and beyond never cross anything out, because their squares exceed 30. The script prints the board after each prime, with a dot for each crossed-out number:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/primes.py sieve-trace 30
```

```text
start: every number from 2 to 30 is a candidate
  2  3  4  5  6  7  8  9 10 11
 12 13 14 15 16 17 18 19 20 21
 22 23 24 25 26 27 28 29 30
p=2: 2 is still a candidate, so it is prime; cross out 2*2 = 4 and every later multiple of 2
  newly crossed: [4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]
  already crossed: []
  2  3  .  5  .  7  .  9  . 11
  . 13  . 15  . 17  . 19  . 21
  . 23  . 25  . 27  . 29  .
p=3: 3 is still a candidate, so it is prime; cross out 3*3 = 9 and every later multiple of 3
  newly crossed: [9, 15, 21, 27]
  already crossed: [12, 18, 24, 30]
  2  3  .  5  .  7  .  .  . 11
  . 13  .  .  . 17  . 19  .  .
  . 23  . 25  .  .  . 29  .
p=4: already crossed out, skip it
p=5: 5 is still a candidate, so it is prime; cross out 5*5 = 25 and every later multiple of 5
  newly crossed: [25]
  already crossed: [30]
  2  3  .  5  .  7  .  .  . 11
  . 13  .  .  . 17  . 19  .  .
  . 23  .  .  .  .  . 29  .
p=6: 6*6 = 36 > 30, so stop; every candidate left is prime
primes up to 30: [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
count: 10
```

**Python, line by line.** The limit must be a nonnegative integer. A list of `True`/`False` values plays the role of the board. Position k of the list records whether k is still a candidate. At limit 0 only position 0 exists, so mark position 1 only if the limit is at least 1. Limits 0 and 1 both leave an empty prime list.

```python
import math

limit = 30
is_candidate = [True] * (limit + 1)
is_candidate[0] = False
if limit >= 1:
    is_candidate[1] = False
p = 2
while p * p <= limit:
    if is_candidate[p]:
        for multiple in range(p * p, limit + 1, p):
            is_candidate[multiple] = False
    p = p + 1
primes = []
for k in range(limit + 1):
    if is_candidate[k]:
        primes.append(k)
print(primes)
print(len(primes))

def is_prime(n):
    if n < 2:
        return False
    for d in range(2, math.isqrt(n) + 1):
        if n % d == 0:
            return False
    return True

limit = 1000
is_candidate = [True] * (limit + 1)
is_candidate[0] = False
if limit >= 1:
    is_candidate[1] = False
p = 2
while p * p <= limit:
    if is_candidate[p]:
        for multiple in range(p * p, limit + 1, p):
            is_candidate[multiple] = False
    p = p + 1
sieved = []
checked = []
for k in range(limit + 1):
    if is_candidate[k]:
        sieved.append(k)
    if is_prime(k):
        checked.append(k)
print(len(sieved), sieved == checked)
```

**What each line does.**

- Line 1: Load `math` for the cross-check later.
- Line 2: Choose the limit.
- Line 3: `[True] * (limit + 1)` makes a list of 31 copies of `True`, with positions 0 to 30. The `+ 1` is needed because positions start at 0: a list of length 30 would stop at position 29.
- Lines 4 to 6: Neither 0 nor 1 is prime. Mark 0, then mark 1 only if that position exists.
- Lines 7 to 12: The sweep. `is_candidate[multiple] = False` changes the entry at that position.
- Lines 13 to 16: Collect every position still marked `True`.
- Lines 17 and 18: Show the primes and count them.
- Lines 19 to 25: Trial division from P.8, as an independent check.
- Lines 26 to 44: The same sieve up to 1000, then a comparison with trial division. `sieved == checked` compares two lists entry by entry.

**Predict, then run.** Write the primes up to 30, their count, the count up to 1000 if you know it, and whether the two lists agree.

**[run here]**

```text
[2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
10
168 True
```

**The cost, stated honestly.** The sieve does no division at all, but it does many crossing-off steps, and some numbers are crossed out more than once (30 was crossed out by 2, 3 and 5). The script counts every crossing-off step and compares the total with N × ln(ln N). Here ln is the natural logarithm, Python's `math.log`; Math 1 develops logarithms, and this section only needs the fact that ln(ln N) grows extremely slowly. Number theorists have shown that the crossing count grows in proportion to N × ln(ln N) ([derivation at cp-algorithms](https://cp-algorithms.com/algebra/sieve-of-eratosthenes.html)). That result is stated here, not proved.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/primes.py sieve-cost
```

```text
        N  primes  crossings  N*ln(ln N)  ratio crossings/N
       30      10         24          37  0.654       0.800
      100      25        104         153  0.681       1.040
     1000     168       1411        1933  0.730       1.411
    10000    1229      16981       22203  0.765       1.698
   100000    9592     193078      244347  0.790       1.931
  1000000   78498    2122048     2625792  0.808       2.122
```

The last column shows crossing-off steps per number on the board. It grew only from 0.8 to about 2.1 while N grew from 30 to a million. That is why the sieve is the fastest simple way to list all primes up to a few million. The price is memory: the board needs one entry for every number up to N. In Python, a list stores one 8-byte reference per entry on this machine, so a board of a million entries takes about 8 megabytes, and a board of a billion would take about 8 gigabytes:

```python
import sys

board = [True] * 1000000
print(sys.getsizeof(board))
print(sys.getsizeof(bytearray(1000000)))
```

**[run here]**

```text
8000056
1000057
```

`sys.getsizeof` reports the bytes used by the list object itself, not by the objects it refers to [from docs](https://docs.python.org/3/library/sys.html#sys.getsizeof). A `bytearray` stores one byte per entry instead, and the module `primes.py` uses one for its fast sieve. For testing one large number, the sieve is the wrong tool: to test a number near 10¹⁸ it would need a board of 10¹⁸ entries, while trial division needs no board at all.

**Common mistake: starting the crossing at p instead of p × p.** If the inner range starts at p, its first step crosses out p itself. Every prime then removes itself from the board:

```python
limit = 30
is_candidate = [True] * (limit + 1)
is_candidate[0] = False
if limit >= 1:
    is_candidate[1] = False
p = 2
while p * p <= limit:
    if is_candidate[p]:
        for multiple in range(p, limit + 1, p):
            is_candidate[multiple] = False
    p = p + 1
survivors = []
for k in range(limit + 1):
    if is_candidate[k]:
        survivors.append(k)
print(survivors)
```

**[run here]**

```text
[7, 11, 13, 17, 19, 23, 29]
```

The primes 2, 3 and 5 cross themselves out. The primes 7 and above survive only because the loop stops before reaching them, so the output looks almost plausible, which makes the bug dangerous. Catch it by comparing the sieve with an independent method on a range that includes small primes, as the line-by-line block above does. Starting at 2 × p is also correct; it only repeats work.

### ✅ Check yourself

1. Run the sieve by hand on 2 to 50. Which primes do the crossing-off, at which number do you stop, and how many primes remain? Check your board afterwards with `primes.py sieve-trace 50`.

<details><summary>Worked solution</summary>

The crossing primes are 2, 3, 5 and 7, because 7 × 7 = 49 ≤ 50. After processing p = 7, increment p to 8. Since 8 × 8 = 64 > 50, stop before checking the board entry for 8. The loop never reaches 9, 10 or 11. The survivors are 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43 and 47: fifteen primes. The prime 7 crosses out only one new number, 49, because 7 × 7 is its first multiple not already removed.

</details>

Next: [P.12 Prime factorization by repeated division](#factorization).

<a id="factorization"></a>
## P.12 Prime factorization by repeated division

**Prerequisites.** P.6: primes. P.8: the square-root bound. P.11: why a smallest divisor greater than 1 is prime. Arithmetic 1A unit 25: powers.

**In plain words.** Every composite number can be split into smaller factors, and those can be split again, until only primes remain. The list of primes that multiply to n is its **prime factorization**. To find it, divide n by the smallest number that divides it, record that number, and continue with the quotient. Each number recorded turns out to be prime, even though the method tries composite candidates as well.

**Notation.** A factorization groups repeated primes as powers:

$$n = p_1^{e_1}\, p_2^{e_2} \cdots p_k^{e_k},$$

where $p_1 < p_2 < \dots < p_k$ are distinct primes and each exponent $e_i$ is a whole number at least 1. For example, $360 = 2^3 \times 3^2 \times 5$.

> **Mental model:** Repeated division peels n like an onion, smallest layer first. Each peel removes one copy of the smallest prime still inside.

**Say it aloud.**

- $360 = 2^3 \times 3^2 \times 5$ is read “three hundred sixty equals two cubed times three squared times five”.
- $n = p_1^{e_1} p_2^{e_2} \cdots p_k^{e_k}$ is read “n equals p-one to the e-one, times p-two to the e-two, and so on, up to p-k to the e-k”. The small numbers written low, called **subscripts**, are labels that tell the primes apart. They are not exponents and not multiplications. The dots “⋯” mean “continue the pattern”.
- $e_i$ is read “e-i”: the exponent of the i-th prime.

**How to think.**

1. Start with d = 2.
2. While d divides n, record d and replace n by n ÷ d.
3. When d no longer divides n, move to d + 1.
4. Stop when d × d > n.
5. If the number left over is larger than 1, record it too: it is prime.

Two claims need reasons.

*Why is every recorded d prime?* When the method reaches a candidate d, it has already divided out every smaller factor completely. So the current n has no prime factor smaller than d. If d divides n, then every prime factor of d divides n too (P.3 Fact 1), so d has no prime factor smaller than d. A number larger than 1 with no prime factor smaller than itself is prime. That is why the composite candidate 4 never succeeds: by the time it is tried, every 2 is gone.

*Why is the leftover prime?* The loop stopped because d × d > n, and the current n has no prime factor smaller than d. If n were composite, it would have a prime factor at most √n (P.11), and √n < d. That contradicts the previous sentence. So the leftover, if larger than 1, is prime.

**Worked by hand.** Factor 360. It is even: record 2, and 360 ÷ 2 = 180. Again: record 2, 180 ÷ 2 = 90. Again: record 2, 90 ÷ 2 = 45. Now 45 is odd, so move to d = 3. Record 3: 45 ÷ 3 = 15. Record 3: 15 ÷ 3 = 5. Now 3 does not divide 5, and the next candidate is 4, but 3 × 3 = 9 > 5 already, so stop. The leftover 5 is prime; record it. The factors are 2, 2, 2, 3, 3, 5, so 360 = 2³ × 3² × 5. Check: 8 × 9 × 5 = 72 × 5 = 360.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/primes.py factor 360
```

```text
factor 360 by repeated division, trying d = 2, 3, 4, ... while d*d <= n
n=360   d=2: 360 % 2 = 0 -> record 2; n becomes 360 // 2 = 180
n=180   d=2: 180 % 2 = 0 -> record 2; n becomes 180 // 2 = 90
n=90    d=2: 90 % 2 = 0 -> record 2; n becomes 90 // 2 = 45
n=45    d=2: 45 % 2 = 1 -> 2 does not divide; try d = 3
n=45    d=3: 45 % 3 = 0 -> record 3; n becomes 45 // 3 = 15
n=15    d=3: 15 % 3 = 0 -> record 3; n becomes 15 // 3 = 5
n=5     d=3: 3*3 = 9 > 5, stop
leftover 5 > 1 has no divisor up to its square root, so it is prime; record it
prime factors: [2, 2, 2, 3, 3, 5]
360 = 2^3 * 3^2 * 5
check: product of factors = 360
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/primes.py factor 1001
```

```text
factor 1001 by repeated division, trying d = 2, 3, 4, ... while d*d <= n
n=1001  d=2: 1001 % 2 = 1 -> 2 does not divide; try d = 3
n=1001  d=3: 1001 % 3 = 2 -> 3 does not divide; try d = 4
n=1001  d=4: 1001 % 4 = 1 -> 4 does not divide; try d = 5
n=1001  d=5: 1001 % 5 = 1 -> 5 does not divide; try d = 6
n=1001  d=6: 1001 % 6 = 5 -> 6 does not divide; try d = 7
n=1001  d=7: 1001 % 7 = 0 -> record 7; n becomes 1001 // 7 = 143
n=143   d=7: 143 % 7 = 3 -> 7 does not divide; try d = 8
n=143   d=8: 143 % 8 = 7 -> 8 does not divide; try d = 9
n=143   d=9: 143 % 9 = 8 -> 9 does not divide; try d = 10
n=143   d=10: 143 % 10 = 3 -> 10 does not divide; try d = 11
n=143   d=11: 143 % 11 = 0 -> record 11; n becomes 143 // 11 = 13
n=13    d=11: 11*11 = 121 > 13, stop
leftover 13 > 1 has no divisor up to its square root, so it is prime; record it
prime factors: [7, 11, 13]
1001 = 7 * 11 * 13
check: product of factors = 1001
```

The second trace shows the method trying the composite candidates 4, 6, 8, 9 and 10. None of them divides, as the argument above promised.

**Python, line by line.** First the factor list, then a **dictionary** that maps each prime to its exponent, then the multiplication back to n.

```python
import math

def prime_factors(n):
    factors = []
    d = 2
    while d * d <= n:
        while n % d == 0:
            factors.append(d)
            n = n // d
        d = d + 1
    if n > 1:
        factors.append(n)
    return factors

print(prime_factors(360))
print(prime_factors(1001))
print(prime_factors(97))
print(prime_factors(2 ** 10))
print(prime_factors(1))

exponents = {}
for p in prime_factors(360):
    exponents[p] = exponents.get(p, 0) + 1
print(exponents)

product = 1
for p in exponents:
    product = product * p ** exponents[p]
print(product)

failures = 0
for n in range(2, 10001):
    factors = prime_factors(n)
    if math.prod(factors) != n:
        failures = failures + 1
    for p in factors:
        if type(p) is not int or p < 2 or prime_factors(p) != [p]:
            failures = failures + 1
print("failures from 2 to 10000:", failures)
```

**What each line does.**

- Line 1: Load `math` for `math.prod`, which multiplies all numbers in a list.
- Lines 2 to 12: The method. The inner `while` divides out one prime completely before the outer loop moves on. `n = n // d` uses floor division, so n stays an exact integer.
- Lines 13 to 17: Five tests, including a prime, a power of two and the number 1, whose list of prime factors is empty.
- Line 18: `exponents = {}` makes an empty **dictionary**: a collection of key-value pairs, here prime → exponent.
- Lines 19 and 20: `exponents.get(p, 0)` reads the current exponent of p, or 0 if p is not yet a key. Adding 1 and storing it back counts one more copy of p.
- Line 21: Show the dictionary.
- Lines 22 to 25: Rebuild the number: for each key p, multiply by p raised to its exponent. A `for` loop over a dictionary visits its keys.
- Lines 26 to 34: A round-trip check on every n from 2 to 10,000: the factors must multiply back to n, and each factor must be an integer prime (a prime p factors as just `[p]`). `type(p) is not int` asks whether p's exact type differs from `int`; this rejects a float such as `5.0`, even though `5.0 == 5` is true. For conditions, `or` is true if at least one condition is true. It checks from left to right and stops at the first true condition. Here any wrong type, value below 2, or non-prime factor counts as a failure.

**Predict, then run.** Write the five factor lists, the dictionary, the rebuilt product and the failure count.

**[run here]**

```text
[2, 2, 2, 3, 3, 5]
[7, 11, 13]
[97]
[2, 2, 2, 2, 2, 2, 2, 2, 2, 2]
[]
{2: 3, 3: 2, 5: 1}
360
failures from 2 to 10000: 0
```

`prime_factors(1)` returns the empty list `[]`. A product of no numbers is defined to be 1, the number that changes nothing when you multiply by it, so the empty list is the factorization of 1. Zero has no factorization at all: every prime divides 0, and dividing it out never ends. The module `primes.py` therefore rejects 0 with an error.

**Common mistake: `/` instead of `//`.** Ordinary division `/` always produces a float, even when the division is exact. Inside the loop, n silently turns into a float, and floats lose exactness for large numbers (P.9):

```python
print(360 / 2, 360 // 2)

def prime_factors_float(n):
    factors = []
    d = 2
    while d * d <= n:
        while n % d == 0:
            factors.append(d)
            n = n / d
        d = d + 1
    if n > 1:
        factors.append(n)
    return factors

print(prime_factors_float(360))
n = 2 * (10 ** 17 + 3)
print(n // 2, n / 2, int(n / 2) == 10 ** 17 + 3)
```

**[run here]**

```text
180.0 180
[2, 2, 2, 3, 3, 5.0]
100000000000000003 1e+17 False
```

The small case gives a suspicious `5.0` at the end. The large case loses the final 3 completely. Catch it by checking that every factor is an `int` and that the factors multiply back to n exactly, as the round-trip check above does.

### ✅ Check yourself

1. Factor 84 and 1024 by repeated division, writing each step. Give each factorization in power notation and check it by multiplying.

<details><summary>Worked solution</summary>

84: record 2, 84 ÷ 2 = 42; record 2, 42 ÷ 2 = 21; 2 does not divide 21, so try 3: record 3, 21 ÷ 3 = 7; 3 does not divide 7, and the next candidate is 4, but 4 × 4 = 16 > 7, so stop; the leftover 7 is prime. So 84 = 2² × 3 × 7. Check: 4 × 3 × 7 = 84. 1024: it is even ten times in a row: 512, 256, 128, 64, 32, 16, 8, 4, 2, 1. The leftover is 1, so nothing more is recorded. So 1024 = 2¹⁰. Check: 2¹⁰ = 1024.

</details>

Next: [P.13 The Fundamental Theorem of Arithmetic](#fundamental-theorem).

<a id="fundamental-theorem"></a>
## P.13 The Fundamental Theorem of Arithmetic

**Prerequisites.** P.12: factorization by repeated division.

**In plain words.** Every whole number larger than 1 can be written as a product of primes, and there is only one such product, apart from the order in which you write the factors. The first half, “can be written”, is the easy half: P.12 built a method that always finds one. The second half, “only one”, is the deep half. It says no other method, no matter how clever, can ever find a different list of primes for the same number.

**The theorem.** Every integer n > 1 can be written as a product of primes, $n = p_1 p_2 \cdots p_r$. If also $n = q_1 q_2 \cdots q_s$ with every $q_j$ prime, then r = s, and after reordering, each $p_i$ equals the corresponding $q_i$.

**What “unique” means here.** Two factorizations count as the same if they contain the same primes, each the same number of times. So 2 × 2 × 3 and 3 × 2 × 2 are the same factorization of 12, written in a different order. In power notation, uniqueness says: the primes $p_i$ and their exponents $e_i$ in $n = p_1^{e_1} \cdots p_k^{e_k}$ are completely determined by n.

> **Mental model:** A prime factorization is a number's fingerprint. Every number has one, no two numbers share one, and you cannot alter it without changing the number.

**Say it aloud.**

- “Every integer greater than one factors into primes, uniquely up to order.”
- “Up to order” means “apart from the order in which the factors are written”.

**How to think.**

1. *Existence: why must the splitting stop?* If n is prime, it is its own factorization. If n is composite, n = a × b with both a and b smaller than n and at least 2. Split a and b the same way. Every split produces smaller numbers that are at least 2, and whole numbers cannot keep shrinking below a fixed floor forever. So the splitting ends, and every number left is prime.
2. *Uniqueness: is it obvious?* No. It depends on a special property of primes, and the next paragraph shows a world of numbers where the property, and uniqueness, fail.
3. *What is the special property?* **Euclid's lemma:** if a prime p divides a product a × b, then p divides a or p divides b ([*Elements*, Book VII, Proposition 30](https://mathcs.clarku.edu/~djoyce/elements/bookVII/propVII30.html)). A composite number does not have this property: 6 divides 4 × 9 = 36, but 6 divides neither 4 nor 9.

**A world where uniqueness fails.** Consider only the numbers that leave remainder 1 when divided by 4: 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, …. The literature calls them *Hilbert numbers* ([MathWorld: Hilbert Number](https://mathworld.wolfram.com/HilbertNumber.html)). Multiplying two of them gives another one: (4a + 1)(4b + 1) = 16ab + 4a + 4b + 1 = 4(4ab + a + b) + 1. Call a Hilbert number larger than 1 a *Hilbert prime* if it is not the product of two smaller Hilbert numbers that are both larger than 1. Then 9, 21 and 49 are Hilbert primes: 9 = 3 × 3, but 3 is not a Hilbert number, and similarly for 21 = 3 × 7 and 49 = 7 × 7. Yet

$$441 = 9 \times 49 = 21 \times 21.$$

In this world, 441 has two different factorizations into Hilbert primes. Euclid's lemma fails there too: the Hilbert prime 21 divides 9 × 49 but divides neither 9 nor 49. Ordinary integers are different, and the optional proof below shows exactly where.

**Worked by hand.** The method in P.12 gave 360 = 2 × 2 × 2 × 3 × 3 × 5. Try a different route: 360 = 10 × 36 = (2 × 5) × (6 × 6) = 2 × 5 × 2 × 3 × 2 × 3. Sorting the factors gives 2, 2, 2, 3, 3, 5, the same list. The theorem says every route ends at this list.

**Python, line by line.** Code cannot prove uniqueness, but it can show the Hilbert counterexample and test Euclid's lemma on many small cases.

```python
import math

hilbert = []
for k in range(1, 442):
    if k % 4 == 1:
        hilbert.append(k)

def is_hilbert_prime(m):
    if m == 1:
        return False
    for a in hilbert:
        if 1 < a < m and m % a == 0 and (m // a) % 4 == 1:
            return False
    return True

pairs = []
for a in hilbert:
    if is_hilbert_prime(a) and 441 % a == 0:
        b = 441 // a
        if a <= b and is_hilbert_prime(b):
            pairs.append((a, b))
print(pairs)

def is_prime(n):
    if n < 2:
        return False
    for d in range(2, math.isqrt(n) + 1):
        if n % d == 0:
            return False
    return True

violations = 0
for p in range(2, 30):
    if is_prime(p):
        for a in range(1, 60):
            for b in range(1, 60):
                if (a * b) % p == 0 and a % p != 0 and b % p != 0:
                    violations = violations + 1
print("Euclid's lemma violations for primes below 30:", violations)
print("6 divides 4 * 9:", (4 * 9) % 6 == 0, "| 6 divides 4:", 4 % 6 == 0, "| 6 divides 9:", 9 % 6 == 0)
```

**What each line does.**

- Line 1: Load `math` for `isqrt`.
- Lines 2 to 5: Collect the Hilbert numbers up to 441.
- Lines 6 to 12: A Hilbert number m > 1 is a Hilbert prime unless some Hilbert number a strictly between 1 and m divides it with a Hilbert-number quotient. `and` requires all its conditions to be true. (When a and m both leave remainder 1, the quotient automatically does too; the check makes the rule visible.)
- Lines 13 to 18: Find every way to write 441 as a × b with a ≤ b and both Hilbert primes.
- Line 19: Print those pairs.
- Lines 20 to 26: Ordinary trial division.
- Lines 27 to 34: For every prime p below 30 and every a, b from 1 to 59, count the cases where p divides a × b but divides neither a nor b. Euclid's lemma says the count is zero.
- Line 35: The composite 6 breaks the lemma.

**Predict, then run.** Write the list of pairs, the violation count and the last line.

**[run here]**

```text
[(9, 49), (21, 21)]
Euclid's lemma violations for primes below 30: 0
6 divides 4 * 9: True | 6 divides 4: False | 6 divides 9: False
```

<details><summary>Optional: a complete proof of uniqueness</summary>

This proof uses a “smallest counterexample” argument. If some numbers had two different factorizations, there would be a smallest such number, because any non-empty collection of whole numbers has a smallest member. We show that a smallest counterexample would force an even smaller one, which is impossible. So no counterexample exists.

Suppose n is the smallest integer greater than 1 with two different prime factorizations, $n = p_1 p_2 \cdots p_r = q_1 q_2 \cdots q_s$.

*Step 1: no prime appears on both sides.* If a prime p appeared in both lists, remove one copy of p from each list. Both lists then multiply to n ÷ p, and they are still different. If n ÷ p were 1, both original lists would have been just [p], which are not different. So n ÷ p is an integer greater than 1 and smaller than n with two different factorizations, contradicting the choice of n.

*Step 2: both lists have at least two primes.* If r = 1, then n = p₁ is prime. Then q₁ divides the prime n and q₁ > 1, so q₁ = n = p₁, a prime on both sides, which Step 1 excluded. The same argument applies if s = 1.

*Step 3: build a smaller number.* The primes p₁ and q₁ are different by Step 1. Name the two sides so that p₁ < q₁. Define

$$m = (q_1 - p_1)\, q_2 \cdots q_s.$$

Since 0 < q₁ − p₁ and s ≥ 2, m ≥ 1 × 2 = 2. Since q₁ − p₁ < q₁, m < q₁ q₂ ⋯ q_s = n. Multiplying out,

$$m = q_1 q_2 \cdots q_s - p_1 q_2 \cdots q_s = n - p_1 q_2 \cdots q_s = p_1 (p_2 \cdots p_r - q_2 \cdots q_s).$$

The bracket is a positive integer t, because m and p₁ are positive.

*Step 4: m has two different factorizations.* From m = p₁ × t, factor t (if t = 1, use no primes) and put p₁ in front: this factorization of m contains p₁. From m = (q₁ − p₁) × q₂ ⋯ q_s, factor q₁ − p₁ (if it is 1, use no primes) and append q₂, …, q_s: this factorization of m does not contain p₁. Indeed, none of q₂, …, q_s equals p₁, by Step 1. And if p₁ appeared in the factorization of q₁ − p₁, then p₁ would divide q₁ − p₁, hence divide (q₁ − p₁) + p₁ = q₁ by P.3 Fact 2. A prime q₁ has no divisor between 1 and itself, so p₁ = q₁, contradicting Step 1. So m, with 2 ≤ m < n, has two different factorizations. That contradicts the choice of n as the smallest counterexample. ∎

The proof fails in the Hilbert world exactly at Step 3: the difference of two Hilbert numbers leaves remainder 0 when divided by 4, so q₁ − p₁ is not a Hilbert number and cannot be factored into Hilbert primes.

</details>

**Common mistake: treating uniqueness as obvious.** It is tempting to say “of course there is only one factorization; I can see it”. The Hilbert numbers show that a reasonable-looking number system can lose uniqueness. Catch the error by asking what property your argument uses. If the argument would work equally well for Hilbert numbers, it cannot be a proof, because there the conclusion is false.

### ✅ Check yourself

1. A classmate factors 600 as 6 × 100 = (2 × 3) × (4 × 25) and stops, giving the factors 2, 3, 4 and 25. Another gets 2³ × 3 × 5². Who is right, and how does the theorem settle it?

<details><summary>Worked solution</summary>

The first list contains 4 and 25, which are not prime, so it is a factorization but not a prime factorization. Splitting further, 4 = 2 × 2 and 25 = 5 × 5, gives 2, 3, 2, 2, 5, 5, which sorts to 2, 2, 2, 3, 5, 5 = 2³ × 3 × 5². That matches the second answer. The theorem guarantees that every route, carried down to primes, gives this same list. Check: 8 × 3 × 25 = 600.

</details>

Next: [P.14 Greatest common divisor and least common multiple from factorizations](#gcd-lcm).

<a id="gcd-lcm"></a>
## P.14 Greatest common divisor and least common multiple from factorizations

**Prerequisites.** P.12–P.13: factorizations and their uniqueness. Arithmetic 1A unit 13: simplifying fractions with a common factor.

**In plain words.** A **common divisor** of two numbers divides both. The **greatest common divisor** (gcd) is the largest of them. A **common multiple** is a multiple of both. The **least common multiple** (lcm) is the smallest positive one. Factorizations make both easy to find. For the gcd, take each prime the two numbers share, with the smaller of its two exponents. For the lcm, take every prime that appears in either number, with the larger exponent.

**Definitions.** For integers a and b, not both zero, $\gcd(a, b)$ is the largest positive integer that divides both. By convention, $\gcd(0, 0) = 0$; Python's `math.gcd(0, 0)` also returns 0 [from docs](https://docs.python.org/3.13/library/math.html#math.gcd). For positive integers a and b, $\operatorname{lcm}(a, b)$ is the smallest positive integer that both a and b divide.

> **Mental model:** Lay the two factorizations side by side, one prime per column. The gcd keeps the shorter stack in each column; the lcm keeps the taller stack.

**Say it aloud.**

- $\gcd(360, 84) = 12$ is read “the greatest common divisor of three hundred sixty and eighty-four is twelve”, or “g-c-d of 360 and 84 is 12”.
- $\operatorname{lcm}(360, 84) = 2520$ is read “the least common multiple of 360 and 84 is 2520”.
- $\min(3, 2) = 2$ is read “the minimum of three and two is two”; $\max(3, 2) = 3$, “the maximum of three and two is three”.

**How to think.**

1. Factor both numbers.
2. Why does the min rule give the gcd? Suppose d divides a, so a = d × k. Joining the factorizations of d and k gives a factorization of a. By uniqueness it is *the* factorization of a. So every prime of d appears in a, with at most a's exponent. A common divisor therefore uses only shared primes, each with an exponent no bigger than the smaller of the two. The largest common divisor uses exactly that smaller exponent for every shared prime.
3. Why does the max rule give the lcm? A multiple of a contains a's whole factorization, and a multiple of b contains b's. A common multiple needs each prime with at least the larger exponent; the smallest one uses exactly that.
4. Is there a check? Yes. For each prime, min(e, f) + max(e, f) = e + f. Multiplying over all primes gives $\gcd(a, b) \times \operatorname{lcm}(a, b) = a \times b$ for positive a and b.

**Worked by hand.** 360 = 2³ × 3² × 5 and 84 = 2² × 3 × 7.

| prime | exponent in 360 | exponent in 84 | min (gcd) | max (lcm) |
|---|---|---|---|---|
| 2 | 3 | 2 | 2 | 3 |
| 3 | 2 | 1 | 1 | 2 |
| 5 | 1 | 0 | 0 | 1 |
| 7 | 0 | 1 | 0 | 1 |

So gcd = 2² × 3 = 12 and lcm = 2³ × 3² × 5 × 7 = 8 × 9 × 35 = 2520. Check: 12 × 2520 = 30,240 and 360 × 84 = 30,240. This is how fractions simplify fully in one step: dividing top and bottom of 360/84 by the gcd 12 gives 30/7, and no common factor larger than 1 remains.

**Python, line by line.**

```python
import math
from fractions import Fraction

def factorization(n):
    exponents = {}
    d = 2
    while d * d <= n:
        while n % d == 0:
            exponents[d] = exponents.get(d, 0) + 1
            n = n // d
        d = d + 1
    if n > 1:
        exponents[n] = exponents.get(n, 0) + 1
    return exponents

fa = factorization(360)
fb = factorization(84)
print(fa, fb)

g = 1
for p in fa:
    if p in fb:
        g = g * p ** min(fa[p], fb[p])

l = 1
for p in fa:
    l = l * p ** max(fa[p], fb.get(p, 0))
for p in fb:
    if p not in fa:
        l = l * p ** fb[p]

print(g, l, g * l == 360 * 84)
print(math.gcd(360, 84), math.lcm(360, 84))
print(Fraction(360, 84), 360 // g, 84 // g)
```

**What each line does.**

- Lines 1 and 2: Load `math` (for `gcd` and `lcm`) and `Fraction` from Arithmetic 1A.
- Lines 3 to 13: Factorization into a dictionary, as in P.12, built in one pass.
- Lines 14 to 16: Factor both numbers and show the dictionaries.
- Lines 17 to 20: The gcd: `p in fb` asks whether p is a key of the dictionary `fb`. Only shared primes contribute, each raised to the smaller exponent; `min` returns the smaller of its inputs.
- Lines 21 to 26: The lcm: every prime of a, with the larger exponent (`fb.get(p, 0)` treats a missing prime as exponent 0), then every prime of b that a lacks.
- Line 27: Show both and check the product rule.
- Line 28: Python's built-in versions, as an independent check.
- Line 29: `Fraction` simplifies 360/84 automatically; dividing by the gcd gives the same top and bottom.

**Predict, then run.** Write the two dictionaries, then the gcd, the lcm and the three checks.

**[run here]**

```text
{2: 3, 3: 2, 5: 1} {2: 2, 3: 1, 7: 1}
12 2520 True
12 2520
30/7 30 7
```

**Common mistake: swapping min and max, or dropping one-sided primes.** Using max for the gcd gives a number that does not divide both inputs. Forgetting the primes that appear in only one number makes the lcm too small. Catch both errors with two checks: the gcd must divide both numbers, and gcd × lcm must equal a × b.

### ✅ Check yourself

1. Find gcd(48, 180) and lcm(48, 180) from factorizations, and verify the product rule.

<details><summary>Worked solution</summary>

48 = 2⁴ × 3 and 180 = 2² × 3² × 5. The gcd takes 2 with exponent min(4, 2) = 2 and 3 with exponent min(1, 2) = 1; the prime 5 is not shared. So the gcd is 4 × 3 = 12. The lcm takes 2⁴, 3² and 5¹, giving 16 × 9 × 5 = 720. Check: 12 × 720 = 8640, and 48 × 180 = 8640.

</details>

Next: [P.15 Euclid's algorithm](#euclid-algorithm).

<a id="euclid-algorithm"></a>
## P.15 Euclid's algorithm

**Prerequisites.** P.3 Fact 2. P.5: the division theorem. P.14: the gcd.

**In plain words.** Factoring large numbers is slow, so the factorization route to the gcd is slow too. Euclid's algorithm, written down around 300 BCE ([*Elements*, Book VII, Proposition 2](https://mathcs.clarku.edu/~djoyce/elements/bookVII/propVII2.html)), finds the gcd without factoring anything. Replace the pair (a, b) by the pair (b, remainder of a divided by b). Repeat until the second number is zero. The first number is then the gcd.

> **Mental model:** The two numbers keep the same common divisors while they shrink, like a pair of rods measured against each other, with the shorter one repeatedly cut off from the longer, until one rod measures the other exactly.

**Say it aloud.**

- $\gcd(a, b) = \gcd(b, a \bmod b)$ is read “the gcd of a and b equals the gcd of b and a mod b”.
- $\gcd(g, 0) = g$ is read “the gcd of g and zero is g”.
- `a, b = b, a % b` is read “a and b become b and a mod b, at the same time”.

**How to think.**

1. *Why do the pairs (a, b) and (b, r) have the same common divisors?* Write a = b × q + r. If d divides a and b, then d divides a − b × q = r (P.3 Fact 2). If d divides b and r, then d divides b × q + r = a (Fact 2 again, with addition). So the two pairs have exactly the same common divisors, and therefore the same greatest one.
2. *Why is gcd(g, 0) = g?* Every integer divides 0 (P.3), so the common divisors of g and 0 are just the divisors of g, and the largest is g (for g > 0).
3. *Why must it stop?* Each new remainder is smaller than the previous divisor: 0 ≤ r < b. A sequence of whole numbers that strictly decreases and never goes below 0 must reach 0.
4. *What if a < b?* The first step computes a % b = a, so it simply swaps the pair. No special case is needed.

**Worked by hand.** Find gcd(1071, 462). Divide 1071 by 462: 1071 = 462 × 2 + 147. Replace the pair by (462, 147). Divide: 462 = 147 × 3 + 21. Replace by (147, 21). Divide: 147 = 21 × 7 + 0. Replace by (21, 0). The second number is 0, so the gcd is 21. Check: 1071 = 21 × 51 and 462 = 21 × 22, and 51 and 22 share no common factor (51 = 3 × 17, 22 = 2 × 11).

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/primes.py gcd-trace 1071 462
```

```text
Euclid's algorithm for gcd(1071, 462): replace (a, b) by (b, a % b) until b is 0
1071 = 462 * 2 + 147
462 = 147 * 3 + 21
147 = 21 * 7 + 0
gcd(1071, 462) = 21
math.gcd agrees: True
steps (divisions): 3
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/primes.py gcd-trace 360 84
```

```text
Euclid's algorithm for gcd(360, 84): replace (a, b) by (b, a % b) until b is 0
360 = 84 * 4 + 24
84 = 24 * 3 + 12
24 = 12 * 2 + 0
gcd(360, 84) = 12
math.gcd agrees: True
steps (divisions): 3
```

The second trace reaches 12, the same answer as the factorization method in P.14, without factoring.

**Python, line by line.**

```python
import math

def gcd(a, b):
    while b != 0:
        a, b = b, a % b
    return a

print(gcd(1071, 462), gcd(360, 84), gcd(84, 360), gcd(17, 5), gcd(0, 9), gcd(0, 0))

mismatches = 0
for a in range(0, 200):
    for b in range(0, 200):
        if gcd(a, b) != math.gcd(a, b):
            mismatches = mismatches + 1
print("mismatches with math.gcd:", mismatches)

def gcd_with_steps(a, b):
    steps = 0
    while b != 0:
        a, b = b, a % b
        steps = steps + 1
    return a, steps

x = 314159265358979323846264338327
y = 271828182845904523536028747135
print(gcd_with_steps(x, y), math.gcd(x, y))

fib = [0, 1]
while len(fib) < 145:
    fib.append(fib[-1] + fib[-2])
print(len(str(fib[144])), gcd_with_steps(fib[144], fib[143]))

def lcm(a, b):
    return a // gcd(a, b) * b

print(lcm(360, 84), math.lcm(360, 84))
```

**What each line does.**

- Line 1: Load `math` for the reference `math.gcd` and `math.lcm`.
- Lines 2 to 5: Euclid's algorithm. In `a, b = b, a % b`, Python computes *both* right-hand values first, using the old a and b, and only then stores them [from docs](https://docs.python.org/3/reference/expressions.html#evaluation-order). That simultaneous update is essential.
- Line 6: Six tests, including a reversed pair and zeros.
- Lines 7 to 12: Compare with `math.gcd` on all 40,000 pairs with both numbers below 200.
- Lines 13 to 18: The same algorithm with a step counter.
- Lines 19 to 21: Two 30-digit numbers: the first thirty digits of π and of the number e. Python integers have no size limit [from docs](https://docs.python.org/3/library/stdtypes.html#numeric-types-int-float-complex), so this works exactly.
- Lines 22 to 25: The **Fibonacci numbers** start 0, 1, and each later one is the sum of the two before it: 0, 1, 1, 2, 3, 5, 8, 13, …. `fib[-1]` is the last entry of the list and `fib[-2]` the one before it. The loop builds entries up to position 144. `len(str(...))` counts the digits of a number by turning it into text.
- Lines 26 and 27: The lcm from the gcd. Dividing before multiplying keeps the intermediate number small; the division is exact because gcd(a, b) divides a.
- Line 28: Compare with `math.lcm`.

**Predict, then run.** Write the six gcds and the mismatch count. Then guess how many steps each 30-digit pair needs: ten, a hundred, a million?

**[run here]**

```text
21 12 12 1 9 0
mismatches with math.gcd: 0
(1, 56) 1
30 (1, 142)
2520 2520
```

Two 30-digit numbers needed 56 steps. Consecutive Fibonacci numbers are the slowest inputs for their size, and the 30-digit pair still needed only 142 steps. For positive inputs ordered with a ≥ b, the division count is at most five times the number of decimal *digits* of b. Starting with a < b adds one initial swap division. The bound grows with the digit count, not with the size of the numbers. That is a known result ([Lamé's theorem](https://mathworld.wolfram.com/LamesTheorem.html)), stated here without proof; the two measurements are consistent with it. Trial-division factoring of a 30-digit number, by contrast, can need around 10¹⁵ divisions, because the square root of a 30-digit number has about 15 digits. This gap between “gcd is easy” and “factoring is hard” is the hinge of P.22.

**Common mistake: updating one variable at a time.** Writing the update as two separate lines breaks the algorithm, because the second line uses the *new* a:

```python
def gcd_wrong(a, b):
    while b != 0:
        a = b
        b = a % b
    return a

print(gcd_wrong(1071, 462), gcd_wrong(12, 18))
```

**[run here]**

```text
462 18
```

After `a = b`, the expression `a % b` is `b % b`, which is always 0. The loop stops after one pass and returns the old b. Catch this with the cross-check against `math.gcd` above, which compares tens of thousands of pairs in a fraction of a second.

### ✅ Check yourself

1. Trace Euclid's algorithm for gcd(252, 105), writing each division as a = b × q + r. Then find lcm(252, 105) from the gcd.

<details><summary>Worked solution</summary>

252 = 105 × 2 + 42. Then 105 = 42 × 2 + 21. Then 42 = 21 × 2 + 0. The remainder is 0, so gcd(252, 105) = 21. Then lcm = 252 ÷ 21 × 105 = 12 × 105 = 1260. Check: 1260 = 252 × 5 = 105 × 12, and 21 × 1260 = 26,460 = 252 × 105.

</details>

Next: [P.16 There are infinitely many primes](#infinitely-many).

<a id="infinitely-many"></a>
## P.16 There are infinitely many primes

**Prerequisites.** P.3 Fact 1, P.5 (remainders), P.6 (primes).

**In plain words.** The primes never run out. However many primes you have listed, there is always a prime missing from your list. The argument, from Euclid's *Elements* (around 300 BCE; [Book IX, Proposition 20](https://mathcs.clarku.edu/~djoyce/elements/bookIX/propIX20.html)), is short, but every step matters, and it is often misread. Read it slowly, and say each step aloud.

**The claim.** No finite list contains every prime. Equivalently: there are infinitely many primes.

> **Mental model:** Euclid's argument is a machine. Feed it any finite list of primes, and it outputs a number that none of the listed primes divides. Some prime does divide that number, so that prime was missing from the list.

**Say it aloud.**

- “There are infinitely many primes.” This means: for every finite list of primes, some prime is not on the list. It does *not* mean that there is an “infinite prime”.
- $N = p_1 p_2 \cdots p_k + 1$ is read “N equals p-one times p-two, and so on, times p-k, plus one”: multiply all the listed primes, then add one.
- $p_i \nmid N$ is read “p-i does not divide N”.

**A lemma first.** (A **lemma** is a small fact proved on the way to a bigger one.) *Every integer N > 1 has at least one prime factor.* Reason: N has divisors greater than 1, for example N itself. Let d be the smallest of them. If d were composite, it would have a divisor e with 1 < e < d. Then e divides d and d divides N, so e divides N (P.3 Fact 1). But e is smaller than d, and d was the smallest divisor greater than 1. That is impossible. So d is prime.

**How to think.** The argument, one question at a time:

1. *What am I given?* Any finite list of primes, $p_1, p_2, \dots, p_k$. It may be the first k primes or any other primes; the argument does not care.
2. *What do I build?* $N = p_1 p_2 \cdots p_k + 1$. Since every prime is at least 2, N is at least 3, so N > 1.
3. *What is the remainder of N divided by a listed prime $p_i$?* The product $p_1 \cdots p_k$ is a multiple of $p_i$. Adding 1 gives remainder 1, and 1 is a valid remainder because $0 \le 1 < p_i$. So $p_i \nmid N$, for every i.
4. *What do I know about N anyway?* By the lemma, N has a prime factor q.
5. *Is q on the list?* No. Every listed prime fails to divide N, while q divides N. So q is a prime missing from the list.
6. *What follows?* Steps 1 to 5 work for every finite list. So no finite list contains all primes.

**Worked by hand.** Start with the list 2, 3, 5. N = 2 × 3 × 5 + 1 = 31. Dividing 31 by 2, 3 and 5 leaves remainders 1, 1 and 1. Here N itself is prime, so q = 31, which was not on the list. Now the list 2, 7: N = 14 + 1 = 15 = 3 × 5. The missing primes found are 3 and 5. Neither 15 nor its prime factors were on the list, and 15 itself is not prime. Both outcomes fit the argument.

**The common misreading: “N is always prime”.** The argument does not say N is prime. It says N has a prime factor that is not on the list. Starting from the first six primes shows the difference:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/primes.py euclid-numbers 7
```

```text
 k   product of first k primes, plus 1  prime?  factorization
 1                             2+1 = 3    True  3
 2                           2*3+1 = 7    True  7
 3                        2*3*5+1 = 31    True  31
 4                     2*3*5*7+1 = 211    True  211
 5                 2*3*5*7*11+1 = 2311    True  2311
 6             2*3*5*7*11*13+1 = 30031   False  59 * 509
 7         2*3*5*7*11*13*17+1 = 510511   False  19 * 97 * 277
```

For the first five lists, N happens to be prime. For the first six primes, N = 30031 = 59 × 509: composite. The argument still works, because 59 and 509 are both primes missing from the list 2, 3, 5, 7, 11, 13. Note also that 59 is not the next prime after 13 (that is 17). The argument proves a prime is missing; it does not find the next one.

**Python, line by line.**

```python
import math

primes = [2, 3, 5, 7, 11, 13]
N = math.prod(primes) + 1
print(N)
for p in primes:
    print(p, N % p)

def smallest_divisor_above_one(n):
    d = 2
    while d * d <= n:
        if n % d == 0:
            return d
        d = d + 1
    return n

q = smallest_divisor_above_one(N)
print(q, N // q, q in primes)
print(59 * 509 == N)
```

**What each line does.**

- Line 1: Load `math` for `math.prod`.
- Line 2: The list given to the argument.
- Line 3: Multiply the listed primes and add one.
- Line 4: Show N.
- Lines 5 and 6: Show the remainder of N for each listed prime.
- Lines 7 to 13: The lemma as code: the smallest divisor above 1. If no divisor is found up to the square root, the number itself is the smallest, and it is prime (P.8).
- Line 14: Find a prime factor of N.
- Line 15: Show it, its partner, and whether it was on the list. `q in primes` asks whether q is an entry of the list.
- Line 16: Confirm the factorization.

**Predict, then run.** Write N, the six remainders, and the last two lines.

**[run here]**

```text
30031
2 1
3 1
5 1
7 1
11 1
13 1
59 509 False
True
```

**Common mistake: claiming the argument builds new primes.** “Multiply the first k primes and add one to get the next prime” is false twice over: N need not be prime (30031 is not), and its prime factors need not be the next prime (59, not 17). Catch the error by testing the claim on the first six primes, as above. A single counterexample refutes a general claim.

### ✅ Check yourself

1. Apply Euclid's construction to the list 3, 5. What is N, which primes divide it, and does it confirm the argument even though 2 was “left out” of the list?

<details><summary>Worked solution</summary>

N = 3 × 5 + 1 = 16 = 2⁴. Dividing 16 by 3 and by 5 leaves remainder 1 each time, so neither listed prime divides N. The only prime factor of N is 2, which is missing from the list. The argument works for any finite list, not only for lists that start at 2. N itself is not prime here.

</details>

Next: [P.17 How primes thin out](#density).

<a id="density"></a>
## P.17 How primes thin out

**Prerequisites.** P.11: the sieve. Arithmetic 1A unit 20 (proportions as percentages) and unit 29 (scientific notation).

**In plain words.** Primes never stop, but they become rarer. Among the numbers up to 10, four are prime (40 %). Among the numbers up to 10,000,000, only about 6.6 % are prime. There is a famous description of how fast they thin out: near a number x, roughly one number in every ln x is prime, where ln x is the natural logarithm of x. This section measures the pattern and states the theorem behind it, without proving it.

**Two new symbols.**

- $\pi(x)$, read “pi of x”, is the number of primes at most x. Here π is just a name for a counting function. It has nothing to do with the circle constant 3.14159…. For example, π(10) = 4, because the primes up to 10 are 2, 3, 5 and 7.
- $\ln x$, read “the natural log of x” or “L-N of x”, is the power to which the constant e ≈ 2.71828 must be raised to give x. Python computes it with `math.log(x)`. [Math 1](00_math_foundations_1_numbers_algebra_functions.md) develops logarithms properly. Here you need only two facts: ln x grows as x grows, and it grows very slowly. ln 10 ≈ 2.3, while ln 10,000,000 ≈ 16.1.

> **Mental model:** Walk along the number line. Near 100, about one number in 4.6 is prime. Near a million, about one in 13.8. The primes never stop, but the gaps between them slowly stretch.

**Say it aloud.**

- $\pi(1000) = 168$ is read “pi of one thousand equals one hundred sixty-eight”: there are 168 primes up to 1000.
- $\pi(x) \sim x / \ln x$ is read “pi of x is asymptotic to x over the natural log of x”. **Asymptotic** means that the ratio of the two sides gets as close to 1 as you like once x is large enough. It does not mean the two sides are equal, or even that their difference gets small.

**How to think.**

1. What do I count? Primes up to x, with the sieve.
2. What do I compare with? The estimate x / ln x.
3. How do I compare? With the ratio π(x) ÷ (x / ln x). A ratio near 1 means a good estimate in relative terms.
4. What can a table show? A pattern for the values in the table. It cannot prove what happens for every x.

**The theorem (stated, not proved here).** The **Prime Number Theorem** says $\pi(x) \sim x / \ln x$. Jacques Hadamard and Charles-Jean de la Vallée Poussin proved it independently in 1896 ([MacTutor biography of de la Vallée Poussin](https://mathshistory.st-andrews.ac.uk/Biographies/Vallee_Poussin/)). The original proofs used complex analysis. Erdős and Selberg later developed elementary proofs that avoid complex analysis ([MathWorld: Prime Number Theorem](https://mathworld.wolfram.com/PrimeNumberTheorem.html); [meaning of elementary proof](https://mathworld.wolfram.com/ElementaryProof.html)). Those proofs are also beyond this lesson. Treat the theorem as a reliable fact whose predictions you can check numerically.

**Worked by hand.** Count the primes up to 100 from the sieve: there are 25. The estimate is 100 / ln 100 ≈ 100 / 4.605 ≈ 21.7. The ratio is 25 / 21.7 ≈ 1.15. One in four numbers up to 100 is prime: 25 out of 100 is a share of 0.25.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/primes.py density
```

```text
         x    pi(x)     x/ln(x) pi(x)/(x/ln x) share pi(x)/x
        10        4         4.3          0.921        0.4000
       100       25        21.7          1.151        0.2500
      1000      168       144.8          1.161        0.1680
     10000     1229      1085.7          1.132        0.1229
    100000     9592      8685.9          1.104        0.0959
   1000000    78498     72382.4          1.084        0.0785
  10000000   664579    620420.7          1.071        0.0665
```

Read the table column by column. The share of primes falls steadily: 0.40, 0.25, 0.168, down to 0.0665. The ratio to x / ln x rises to about 1.16 at 1000 and then falls slowly: 1.132, 1.104, 1.084, 1.071. That is consistent with the theorem's claim that the ratio approaches 1, but a table of seven rows cannot prove it, and the approach is slow. The difference does not shrink at all: at ten million, π(x) exceeds x / ln x by 664,579 − 620,420.7 ≈ 44,158.

**Python, line by line.** Rebuild the table with your own sieve, and test the “one in ln x” description on a window of numbers just above a million.

```python
import math

limit = 1010000
is_candidate = [True] * (limit + 1)
is_candidate[0] = False
if limit >= 1:
    is_candidate[1] = False
p = 2
while p * p <= limit:
    if is_candidate[p]:
        for multiple in range(p * p, limit + 1, p):
            is_candidate[multiple] = False
    p = p + 1

print(round(math.log(10), 3), round(math.log(10000000), 3))
for x in [10, 100, 1000, 10000, 100000, 1000000]:
    count = 0
    for k in range(x + 1):
        if is_candidate[k]:
            count = count + 1
    print(x, count, round(x / math.log(x), 1))

window = 0
for k in range(1000000, 1010000):
    if is_candidate[k]:
        window = window + 1
print("primes from 1000000 to 1009999:", window)
print("estimate 10000 / ln(1000000):", round(10000 / math.log(1000000), 1))
```

**What each line does.**

- Line 1: Load `math` for `math.log`.
- Lines 2 to 12: The sieve from P.11, run once up to 1,010,000.
- Line 13: Two natural logarithms. `round(value, 3)` rounds to three digits after the decimal point, for display only.
- Lines 14 to 19: For each x, count the candidates still marked up to x, and print x, π(x) and the estimate.
- Lines 20 to 23: Count the primes among the 10,000 numbers from 1,000,000 to 1,009,999.
- Lines 24 and 25: The “one in ln x” description predicts about 10,000 / ln(1,000,000) primes in that window.

**Predict, then run.** You know π(100) and π(1000) already. Guess the window count.

**[run here]**

```text
2.303 16.118
10 4 4.3
100 25 21.7
1000 168 144.8
10000 1229 1085.7
100000 9592 8685.9
1000000 78498 72382.4
primes from 1000000 to 1009999: 753
estimate 10000 / ln(1000000): 723.8
```

The window holds 753 primes against an estimate of 723.8, about 4 % more. “One in ln x” describes the local density well, but not exactly, and a single window of 10,000 numbers also has its own ups and downs.

**Common mistake: reading “∼” as “=”.** The theorem does not say π(x) equals x / ln x, or that the two get close in absolute terms. The table shows the gap growing past 44,000 while the ratio approaches 1. Catch this by always computing both the ratio and the difference, and by saying “asymptotic” aloud instead of “equals”. A second mistake is reading π(x) as the circle constant; read it as “the prime-counting function at x”.

### ✅ Check yourself

1. Using the density table, how many primes lie between 1,000,000 and 10,000,000? What share of those nine million numbers is that, and how does it compare with 1 / ln(5,000,000) ≈ 0.065?

<details><summary>Worked solution</summary>

π(10,000,000) − π(1,000,000) = 664,579 − 78,498 = 586,081 primes. The range holds 9,000,000 numbers, so the share is 586,081 / 9,000,000 ≈ 0.0651. That is close to 1 / ln(5,000,000) ≈ 0.065, the “one in ln x” density at an interior point of the range. The agreement is an observation for this range, not a proof.

</details>

Next: [P.18 Modular arithmetic](#modular).

<a id="modular"></a>
## P.18 Modular arithmetic

**Prerequisites.** P.5: remainders and `%`. P.3 Fact 2.

**In plain words.** A clock does arithmetic that wraps around. Five hours after 9 o'clock it is 2 o'clock, not 14 o'clock. **Modular arithmetic** is this wrap-around arithmetic for any cycle length n, called the **modulus**. You add or multiply as usual, then keep only the remainder after dividing by n. Two numbers that leave the same remainder are treated as equivalent; we say they are **congruent** modulo n.

**Definition.** For a positive integer n, integers a and b are **congruent modulo n** when n divides a − b. We write $a \equiv b \pmod{n}$. For positive n this holds exactly when `a % n == b % n` in Python.

> **Mental model:** Modular arithmetic is arithmetic on a clock face with n positions, labelled 0 to n − 1. Every integer lands on one position, its remainder. Congruent numbers land on the same position.

**Say it aloud.**

- $14 \equiv 2 \pmod{12}$ is read “fourteen is congruent to two, modulo twelve”, or “fourteen is congruent to two mod twelve”.
- $a \equiv b \pmod{n}$ is read “a is congruent to b modulo n”.
- `(9 + 5) % 12` is read “nine plus five, mod twelve”.
- `pow(3, 200, 7)` is read “three to the two hundredth, mod seven”.
- a′ and b′ are read “a prime” and “b prime”. As in P.5, the marks label other numbers; here they label reduced values.

**How to think.**

1. What is the modulus n? Everything depends on it.
2. Do I need a congruence or a remainder? A congruence is a true-or-false statement relating two numbers; a remainder is one number from 0 to n − 1.
3. Can I reduce early? Yes, for addition and multiplication. If a ≡ a′ and b ≡ b′ (mod n), then a + b ≡ a′ + b′ and a × b ≡ a′ × b′ (mod n). Reason: write a = a′ + n s and b = b′ + n t. Then a + b = a′ + b′ + n(s + t), and a × b = a′ b′ + n(a′ t + b′ s + n s t). Each differs from the reduced version by a multiple of n.
4. Can I reduce an exponent the same way? No. The exponent counts how many times to multiply; it is not a number on the clock. See the common mistake.

**Worked by hand.**

- Clock: 9 + 5 = 14, and 14 = 12 × 1 + 2, so 9 + 5 ≡ 2 (mod 12). A real clock face writes 12 where this arithmetic writes 0.
- Congruence: 38 ≡ 14 (mod 12), because 38 − 14 = 24 = 12 × 2. Also −3 ≡ 2 (mod 5), because −3 − 2 = −5 = 5 × (−1); Python agrees, since `-3 % 5` is 2.
- Reduce early: compute (17 × 23) mod 5. Reduce first: 17 ≡ 2 and 23 ≡ 3 (mod 5). Then 2 × 3 = 6 ≡ 1 (mod 5). The long way: 17 × 23 = 391 = 5 × 78 + 1, remainder 1. Same answer, with smaller numbers.
- A large power: 3³ = 27 ≡ 6 (mod 7), so 3⁶ ≡ 6² = 36 ≡ 1 (mod 7). Split the exponent: 200 = 6 × 33 + 2. Thus 3²⁰⁰ = (3⁶)³³ × 3² ≡ 1³³ × 9 ≡ 2 (mod 7). Read this as “three to the two hundredth is congruent to two, modulo seven”. This uses repeated multiplication and reduction, without assuming a general rule for exponents.

Tables make the whole structure visible. In the addition table modulo 5, every row is the row above shifted by one place:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/primes.py mod-table 5 --op add
```

```text
(+) mod 5: row a, column b, entry (a + b) % 5
  + | 0 1 2 3 4
----+----------
  0 | 0 1 2 3 4
  1 | 1 2 3 4 0
  2 | 2 3 4 0 1
  3 | 3 4 0 1 2
  4 | 4 0 1 2 3
```

Multiplication tables show where primes matter. Modulo the prime 5, every nonzero row contains a 1. So for every nonzero a there is a b with a × b ≡ 1 (mod 5); that b is called the **inverse** of a, and dividing by a means multiplying by b. Modulo 6, rows 2, 3 and 4 contain no 1, and 2 × 3 ≡ 0 even though neither factor is 0:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/primes.py mod-table 5 --op mul
```

```text
(*) mod 5: row a, column b, entry (a * b) % 5
  * | 0 1 2 3 4
----+----------
  0 | 0 0 0 0 0
  1 | 0 1 2 3 4
  2 | 0 2 4 1 3
  3 | 0 3 1 4 2
  4 | 0 4 3 2 1
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/primes.py mod-table 6 --op mul
```

```text
(*) mod 6: row a, column b, entry (a * b) % 6
  * | 0 1 2 3 4 5
----+------------
  0 | 0 0 0 0 0 0
  1 | 0 1 2 3 4 5
  2 | 0 2 4 0 2 4
  3 | 0 3 0 3 0 3
  4 | 0 4 2 0 4 2
  5 | 0 5 4 3 2 1
```

A standard result of number theory, stated here without proof, says: a has an inverse modulo n exactly when gcd(a, n) = 1. Modulo a prime p, that holds for every a that p does not divide. Section P.22 uses an inverse to build a toy encryption key.

**Python, line by line.**

```python
print((9 + 5) % 12)
print((23 + 5) % 24)

def congruent(a, b, n):
    return (a - b) % n == 0

print(congruent(14, 2, 12), congruent(38, 14, 12), congruent(-3, 2, 5), congruent(10, 3, 4))
print(-3 % 5)

a = 123456
b = 789012
print((a + b) % 7, ((a % 7) + (b % 7)) % 7)
print((a * b) % 7, ((a % 7) * (b % 7)) % 7)

print(pow(3, 200, 7), (3 ** 200) % 7)
print("hand-power check:", 3 ** 3 % 7, 3 ** 6 % 7, divmod(200, 6), 3 ** 2 % 7)
print(pow(3, -1, 7), (3 * 5) % 7)
try:
    print(pow(2, -1, 6))
except ValueError as error:
    print("error:", error)
```

**What each line does.**

- Lines 1 and 2: Clock arithmetic on a 12-hour and a 24-hour clock: five hours after 23:00 is 4:00.
- Lines 3 and 4: A congruence test straight from the definition: does n divide a − b?
- Line 5: Four congruence questions.
- Line 6: The remainder of −3 modulo 5 (P.5: Python's remainder is never negative for a positive modulus).
- Lines 7 to 10: Reducing before adding or multiplying gives the same remainder as reducing after.
- Line 11: `pow(base, exponent, modulus)` computes the power and reduces as it goes, so the numbers stay small [from docs](https://docs.python.org/3/library/functions.html#pow). The second expression first computes the full 96-digit number 3²⁰⁰, then reduces.
- Line 12: Check the hand calculation: the remainders of 3³ and 3⁶, the quotient and remainder of 200 divided by 6, and the final remainder of 3².
- Line 13: `pow(3, -1, 7)` asks for the inverse of 3 modulo 7. The second expression checks it. The exponent −1 needs Python 3.8 or later.
- Lines 14 to 17: Modulo 6, the number 2 has no inverse, and Python raises an error.

**Predict, then run.** Write every line. For the `pow` lines, use the mod-7 multiplication you can do by hand.

**[run here]**

```text
2
4
True True True False
2
4 4
0 0
2 2
hand-power check: 6 1 (33, 2) 2
5 1
error: base is not invertible for the given modulus
```

**Common mistake: reducing the exponent.** You may reduce the base, but not the exponent, modulo n:

```python
print(2 ** 5 % 3, 2 ** (5 % 3) % 3)
print((2 % 3) ** 5 % 3)
```

**[run here]**

```text
2 1
2
```

Reducing the exponent 5 to 2 changed the answer from 2 to 1. Reducing the base gave the right answer. Catch the error by testing any shortcut on a small case where you can compute the full power directly. If p is prime and p does not divide the integer base a, [Fermat's little theorem](https://mathworld.wolfram.com/FermatsLittleTheorem.html) permits reducing a nonnegative exponent modulo p − 1. Its proof is beyond this lesson. The condition on the base matters: the rule does not apply to multiples of p.

### ✅ Check yourself

1. Compute (38 × 46) mod 7 by reducing first. Then decide whether 100 ≡ 2 (mod 7).

<details><summary>Worked solution</summary>

38 = 7 × 5 + 3, so 38 ≡ 3; 46 = 7 × 6 + 4, so 46 ≡ 4 (mod 7). Then 3 × 4 = 12 = 7 + 5, so (38 × 46) mod 7 = 5. The long way agrees: 38 × 46 = 1748 = 7 × 249 + 5. For the second part, 100 − 2 = 98 = 7 × 14, so yes, 100 ≡ 2 (mod 7).

</details>

Next: [P.19 Hash tables and bucket counts](#hashing).

<a id="hashing"></a>
## P.19 Hash tables and bucket counts

**Prerequisites.** P.14: gcd. P.18: remainders as positions on a clock.

**In plain words.** A **hash table** is a way to store items so that each can be found again quickly. It keeps m storage slots called **buckets**. To place an item, the table turns the item's key into a whole number, called its **hash**, and puts the item in bucket number hash mod m. Lookup repeats the same calculation and searches only that one bucket. The table is fast when items spread evenly across the buckets. If the hashes follow a pattern that shares a factor with m, the items crowd into a few buckets and the table slows down. This is one reason some hash tables choose a prime number of buckets. [CS Foundations 1 §12](00_cs_foundations_1_complexity_and_data_structures.md#hash) develops hash tables, collisions and load factors in full.

> **Mental model:** Dealing cards into m piles by “card number mod m”. If every card number is a multiple of 4 and you deal into 8 piles, only piles 0 and 4 ever get cards.

**Say it aloud.**

- “The bucket is the hash mod m.”
- “The keys are all multiples of four, and four shares the factor four with eight.”

**How to think.**

1. Do the keys follow a pattern? A common one is “all multiples of some step s”, such as memory addresses that are multiples of 8, or IDs that go up in steps of 4.
2. What is gcd(s, m)? Call it g.
3. How many buckets can be used? At most m ÷ g. Reason: g divides s, so g divides every key s × j; g also divides m; so g divides every remainder key mod m (P.3 Fact 2, because the remainder is key − m × q). The only remainders available are the multiples of g below m, and there are m ÷ g of them.
4. So which m is safest against unknown step patterns? One that shares no factor with likely steps. A prime m shares a factor only with steps that are multiples of m itself.

**Worked by hand.** Take the keys 0, 4, 8, 12, 16, 20, 24 and 28. With m = 8 buckets, the remainders are 0, 4, 0, 4, 0, 4, 0, 4: only two buckets are used, as gcd(4, 8) = 4 predicts (8 ÷ 4 = 2). With m = 7, the remainders are 0, 4, 1, 5, 2, 6, 3, 0: all seven buckets, because gcd(4, 7) = 1.

**Python, line by line.**

```python
keys = []
for j in range(100):
    keys.append(4 * j)

for m in [8, 7]:
    loads = [0] * m
    for key in keys:
        loads[key % m] = loads[key % m] + 1
    used = 0
    for load in loads:
        if load > 0:
            used = used + 1
    print("m =", m, "loads:", loads, "buckets used:", used, "largest load:", max(loads))
```

**What each line does.**

- Lines 1 to 3: One hundred keys: 0, 4, 8, …, 396.
- Line 4: Try two bucket counts.
- Line 5: `[0] * m` makes a list of m zeros: one counter per bucket.
- Lines 6 and 7: For each key, add one to the counter of bucket `key % m`.
- Lines 8 to 11: Count the buckets that received at least one key.
- Line 12: Report the loads, the buckets used and the largest load. `max` returns the largest entry of a list.

**Predict, then run.** For m = 8, predict which buckets are used and their loads. For m = 7, predict the largest load.

**[run here]**

```text
m = 8 loads: [50, 0, 0, 0, 50, 0, 0, 0] buckets used: 2 largest load: 50
m = 7 loads: [15, 14, 14, 14, 15, 14, 14] buckets used: 7 largest load: 15
```

With 8 buckets, two buckets hold 50 keys each, so a sequential lookup in one of those buckets may examine up to 50 items. A successful lookup stops when it finds the key. With 7 buckets, no bucket holds more than 15. Real hash tables first scramble each key with a hash function, which breaks most patterns before the mod is taken, so the bucket count matters less than this toy suggests. Python's own `dict`, for example, uses a power-of-two table size; when two keys collide, its search for a free slot mixes in the higher bits of the hash [from docs](https://github.com/python/cpython/blob/3.13/Objects/dictobject.c).

**Common mistake: believing a prime bucket count fixes every pattern.** A prime m only helps against steps that do not share its factor. Keys that are all multiples of 7 still crowd into one bucket when m = 7:

```python
loads = [0] * 7
for j in range(100):
    loads[(7 * j) % 7] = loads[(7 * j) % 7] + 1
print(loads)
```

**[run here]**

```text
[100, 0, 0, 0, 0, 0, 0]
```

Catch the problem by measuring: print the bucket loads for a sample of real keys, as above, before trusting any rule of thumb.

### ✅ Check yourself

1. Keys are the multiples of 6. How many of 9 buckets can they use, and which ones? How many of 10 buckets? Of 11?

<details><summary>Worked solution</summary>

gcd(6, 9) = 3, so at most 9 ÷ 3 = 3 buckets: the multiples of 3 below 9, which are 0, 3 and 6 (6, 12 and 18 leave remainders 6, 3 and 0). gcd(6, 10) = 2, so at most 10 ÷ 2 = 5 buckets: 0, 2, 4, 6 and 8. gcd(6, 11) = 1, because 11 is prime and does not divide 6, so all 11 buckets can be used.

</details>

Next: [P.20 Seeds and congruential generators](#generators).

<a id="generators"></a>
## P.20 Seeds and congruential generators

**Prerequisites.** P.18: modular arithmetic. P.2: functions.

**In plain words.** The “random” numbers a computer produces usually come from a fixed rule, not from chance. One of the oldest rules is the **linear congruential generator**: multiply the current number by a constant, add another constant, and take the remainder modulo m. The starting number is the **seed**. The same seed always produces the same sequence. That is why this program fixes seeds, for example with `np.random.default_rng(0)` [from docs](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng): anyone can rerun an experiment and get identical numbers. Because only m different values exist, the sequence must eventually repeat itself. The number of steps in the repeating cycle is the **period**.

**The rule.** $x_{k+1} = (a\,x_k + c) \bmod m$, starting from the seed $x_0$.

> **Mental model:** A generator is a walk around a clock with m positions, where each position points to exactly one next position. Wherever you start, you must eventually step onto a position you have visited before, and from then on you go around the same loop forever.

**Say it aloud.**

- $x_{k+1} = (a x_k + c) \bmod m$ is read “x sub k plus one equals a times x sub k plus c, mod m”. The subscript k counts steps: $x_0$ is the seed, $x_1$ the first output.
- “The period is sixteen” means the sequence repeats every sixteen steps.

**How to think.**

1. How many states are there? m, the values 0 to m − 1.
2. Must it repeat? Yes. After m steps you have seen m + 1 values (counting the seed) but only m are possible, so some value appeared twice. From the first repeated value on, the sequence cycles. (This counting argument is called the **pigeonhole principle**.)
3. Does my choice of a, c and m reach all m values? A theorem (Hull and Dobell, 1962, stated here without proof; see [Sources](#sources)) answers it for c ≠ 0: the period is m for every seed exactly when gcd(c, m) = 1, every prime factor of m divides a − 1, and 4 divides a − 1 whenever 4 divides m. The conditions are statements about prime factors.

**Worked by hand.** Take m = 16, a = 5, c = 3, seed 7. Then x₁ = (5 × 7 + 3) mod 16 = 38 mod 16 = 6. Next x₂ = (5 × 6 + 3) mod 16 = 33 mod 16 = 1. Next x₃ = (5 + 3) mod 16 = 8. Next x₄ = (40 + 3) mod 16 = 43 mod 16 = 11. Check the theorem: 16 = 2⁴ has the single prime factor 2, which divides a − 1 = 4; 4 divides 16 and also divides a − 1 = 4; and gcd(3, 16) = 1. So the period should be the full 16. Now change a to 4: x₁ = (28 + 3) mod 16 = 31 mod 16 = 15, and x₂ = (60 + 3) mod 16 = 63 mod 16 = 15. The generator is stuck at 15: here a − 1 = 3 is not divisible by the prime factor 2.

**Python, line by line.**

```python
import numpy as np

def lcg(seed, a, c, m, count):
    values = []
    x = seed
    for step in range(count):
        x = (a * x + c) % m
        values.append(x)
    return values

print(lcg(7, 5, 3, 16, 20))
print(lcg(7, 5, 3, 16, 5) == lcg(7, 5, 3, 16, 5))
print(lcg(8, 5, 3, 16, 5))
print(lcg(7, 4, 3, 16, 6))

def period(seed, a, c, m):
    seen = {}
    x = seed
    step = 0
    while x not in seen:
        seen[x] = step
        x = (a * x + c) % m
        step = step + 1
    return step - seen[x]

print(period(7, 5, 3, 16), period(7, 4, 3, 16), period(7, 5, 2, 16))
print(np.random.default_rng(0).integers(0, 100, 5))
print(np.random.default_rng(0).integers(0, 100, 5))
print(np.random.default_rng(1).integers(0, 100, 5))
```

**What each line does.**

- Line 1: Load NumPy, the array library this program uses for seeded randomness.
- Lines 2 to 8: The generator: apply the rule `count` times and collect the outputs.
- Line 9: Twenty outputs from seed 7. If the period is 16, the outputs repeat after 16 values.
- Line 10: The same seed twice gives identical lists.
- Line 11: A different seed gives a different starting point on the same cycle.
- Line 12: The bad multiplier a = 4.
- Lines 13 to 21: `period` records the step at which each value was first seen, in a dictionary. When a value comes back, the cycle length is the current step minus that first step.
- Line 22: Three periods: the good generator, the bad multiplier, and an even increment c = 2, which breaks the condition gcd(c, m) = 1.
- Lines 23 to 25: NumPy's generator with seed 0, twice, then seed 1. `integers(0, 100, 5)` draws five whole numbers from 0 to 99.

**Predict, then run.** Predict where the 20-value list starts repeating, the three periods, and which NumPy lines match.

**[run here]**

```text
[6, 1, 8, 11, 10, 5, 12, 15, 14, 9, 0, 3, 2, 13, 4, 7, 6, 1, 8, 11]
True
[11, 10, 5, 12, 15]
[15, 15, 15, 15, 15, 15]
16 1 8
[85 63 51 26 30]
[85 63 51 26 30]
[47 51 75 95  3]
```

The first list repeats from its 17th value on: 6, 1, 8, 11 come round again. The three periods are 16, 1 and 8. The first two NumPy lines match exactly because they share seed 0. NumPy's default generator, PCG64, is a much stronger relative of the toy: a 128-bit congruential step updates its hidden state, and a scrambling function produces each output [from docs](https://numpy.org/doc/stable/reference/random/bit_generators/pcg64.html). Python's built-in `random` module uses a different generator, the Mersenne Twister, whose period is 2¹⁹⁹³⁷ − 1 [from docs](https://docs.python.org/3/library/random.html). That number is a Mersenne prime, a prime of the form 2ᵖ − 1. Its primality is a known result, found in 1971 ([PrimePages list of Mersenne primes](https://t5k.org/mersenne/)); the number is far too large to check by trial division here. None of these generators is safe for passwords or keys; the same documentation points to the `secrets` module for security.

**Common mistake: reseeding inside a loop.** Creating a fresh generator with the same seed on every repetition gives the same “random” number every time:

```python
def lcg(seed, a, c, m, count):
    values = []
    x = seed
    for step in range(count):
        x = (a * x + c) % m
        values.append(x)
    return values

draws = []
for trial in range(3):
    draws.append(lcg(7, 5, 3, 16, 1)[0])
print(draws)
print(lcg(7, 5, 3, 16, 3))
```

**[run here]**

```text
[6, 6, 6]
[6, 1, 8]
```

`lcg(...)[0]` takes the first entry of the returned list. Three “trials” all drew 6. Seed once, then draw repeatedly. Catch the bug by printing a few draws: identical values across supposedly independent trials are a red flag. The same rule matters in experiments: runs that share a seed are not independent replicates.

### ✅ Check yourself

1. By hand, run $x_{k+1} = (3x_k + 1) \bmod 7$ from seed 2 until it repeats. What is the period? What happens from seed 3?

<details><summary>Worked solution</summary>

From 2: 3 × 2 + 1 = 7 ≡ 0; then 1; then 4; then 13 ≡ 6; then 19 ≡ 5; then 16 ≡ 2. The value 2 has returned after six steps, so the period is 6: the cycle is 2, 0, 1, 4, 6, 5. From seed 3: 3 × 3 + 1 = 10 ≡ 3, so the generator stays at 3 forever, period 1. One rule can have cycles of different lengths. This rule has c = 1 and m = 7, so the theorem would need 7 to divide a − 1 = 2, which fails, so full period 7 is impossible.

</details>

Next: [P.21 Integer overflow is arithmetic modulo a power of two](#overflow).

<a id="overflow"></a>
## P.21 Integer overflow is arithmetic modulo a power of two

**Prerequisites.** P.18: congruence. Arithmetic 1A unit 25: powers of two.

**In plain words.** A Python `int` grows as large as it needs to; only the computer's memory limits it. NumPy arrays and PyTorch tensors are different: each integer **dtype** (data type) has a fixed number of binary digits, or **bits** (NumPy [from docs](https://numpy.org/doc/stable/user/basics.types.html#overflow-errors); PyTorch [from docs](https://docs.pytorch.org/docs/2.15/tensor_attributes.html)). A 64-bit signed integer, `int64`, holds the whole numbers from −2⁶³ to 2⁶³ − 1. When a result falls outside that range, it does not become an error or grow. It **wraps around**: the stored value is the true value plus or minus a multiple of 2⁶⁴, chosen to land back inside the range. In other words, the stored value is congruent to the true value modulo 2⁶⁴. Overflow is modular arithmetic you did not ask for.

> **Mental model:** A car's odometer with a fixed number of digits. Drive past 999,999 and it shows 000,000. The `int64` odometer has 2⁶⁴ positions, and half of them are labelled with negative numbers.

**Say it aloud.**

- $2^{63} - 1$ is read “two to the sixty-three, minus one”. It equals 9,223,372,036,854,775,807, the largest `int64`.
- `np.int64` is read “NumPy int sixty-four”.
- “The stored value is congruent to the true value modulo two to the sixty-four.”

**How to think.**

1. Which type holds the number: a Python `int` or a fixed-width array element?
2. How large can the biggest intermediate result get? Estimate it before computing.
3. Does it fit? For `int64`, the limit is about 9.2 × 10¹⁸; for `int32`, it is 2³¹ − 1 = 2,147,483,647, about 2.1 × 10⁹.
4. If it can overflow: compute in Python `int`, use a wider dtype, or rescale.

**Worked by hand.** Add 1 to the largest `int64`. The true result is 2⁶³. That is outside the range, so subtract 2⁶⁴: 2⁶³ − 2⁶⁴ = −2⁶³ = −9,223,372,036,854,775,808. Check the congruence: the true value minus the stored value is 2⁶³ − (−2⁶³) = 2⁶⁴, a multiple of 2⁶⁴. For `int32`, two billion plus two billion is 4,000,000,000, outside the range; subtracting 2³² = 4,294,967,296 gives −294,967,296.

**Python, line by line.**

```python
import numpy as np

big = 2 ** 63 - 1
print(big, big + 1)
print(2 ** 100)

x = np.array([big], dtype=np.int64)
y = x + 1
print(y, y.dtype)
stored = int(y[0])
print((big + 1 - stored) % 2 ** 64)

z = np.array([3_000_000_000], dtype=np.int64) * np.array([4_000_000_000], dtype=np.int64)
print(z, 3_000_000_000 * 4_000_000_000)

w = np.array([2_000_000_000], dtype=np.int32) + np.array([2_000_000_000], dtype=np.int32)
print(w, (4_000_000_000 - int(w[0])) % 2 ** 32)
```

**What each line does.**

- Line 1: Load NumPy.
- Lines 2 to 4: Python integers: adding 1 to the `int64` limit, and computing 2¹⁰⁰, both work exactly.
- Line 5: `np.array([big], dtype=np.int64)` makes a one-element array whose element is a fixed-width 64-bit integer.
- Lines 6 and 7: Add 1 inside NumPy and show the result and its dtype.
- Line 8: `y[0]` is the first element; `int(...)` turns it into a Python integer.
- Line 9: Check that the true and stored values differ by a multiple of 2⁶⁴: the remainder should be 0.
- Lines 10 and 11: A product of two numbers that each fit, but whose product, 1.2 × 10¹⁹, does not. Underscores inside a number, as in `3_000_000_000`, only group digits for the reader; Python ignores them.
- Lines 12 and 13: The `int32` case from the hand example, with its congruence check.

**Predict, then run.** Predict the sign of every NumPy result, and the two remainders.

**[run here]**

```text
9223372036854775807 9223372036854775808
1267650600228229401496703205376
[-9223372036854775808] int64
0
[-6446744073709551616] 12000000000000000000
[-294967296] 0
```

NumPy printed no warning for these array overflows: the wrong answers arrived silently. Both remainders are 0, confirming that each stored value is congruent to the true value modulo 2⁶⁴ or 2³². This matters later wherever integers are counted in arrays: token counts, dataset sizes, step counters and index arithmetic. Floating-point overflow, which produces infinities rather than wrapping, is a different problem, treated in [Chapter 40 §40.3](40_numerics_and_mixed_precision.md).

**Common mistake: assuming array integers behave like Python integers.** The code looks the same, and small tests pass. Catch it by estimating the largest intermediate value before computing, by recomputing a few results with Python `int` and comparing, or by watching for impossible signs, such as a negative count or a negative product of two positive numbers.

### ✅ Check yourself

1. An `int8` holds −128 to 127, using 8 bits. What does it store for 100 + 100, and why? Check the congruence.

<details><summary>Worked solution</summary>

The true sum 200 is above 127. The range has 2⁸ = 256 positions, so subtract 256: 200 − 256 = −56. NumPy gives the same result: `np.array([100], dtype=np.int8) + np.array([100], dtype=np.int8)` prints `[-56]`. Check: 200 − (−56) = 256 = 2⁸, a multiple of 2⁸, so 200 ≡ −56 (mod 256).

</details>

Next: [P.22 Why factoring large numbers is hard: a toy RSA](#rsa).

<a id="rsa"></a>
## P.22 Why factoring large numbers is hard: a toy RSA

**Prerequisites.** P.12 (factoring), P.15 (gcd), P.18 (`pow` and inverses modulo n).

**In plain words.** Multiplying two primes is easy. Recovering the two primes from their product is easy for small numbers and, as far as anyone knows, infeasible for well-chosen numbers hundreds of digits long. **RSA** encryption, which Rivest, Shamir and Adleman submitted in 1977 and published in 1978 ([the RSA paper](https://people.csail.mit.edu/rivest/Rsapaper.pdf)), is built on that gap. A person picks two secret primes p and q and publishes their product n together with a number e. Anyone can encrypt a message with n and e. Decrypting needs a private number d, and computing d needs p and q. This section builds a **toy** version with two-digit primes. It is completely insecure, because anyone can factor its n instantly; its only purpose is to show where primes, gcds, inverses and modular powers fit together.

**The toy recipe.**

1. Choose primes p = 61 and q = 53. Compute n = p × q = 3233.
2. Compute φ = (p − 1)(q − 1) = 60 × 52 = 3120. (φ is the Greek letter phi.)
3. Choose e = 17, checking gcd(17, 3120) = 1 so that e has an inverse modulo φ.
4. Compute d, the inverse of e modulo φ: the number with e × d ≡ 1 (mod φ). Here d = 2753, because 17 × 2753 = 46,801 = 15 × 3120 + 1.
5. Publish (n, e) = (3233, 17). Keep d, p and q secret.
6. Encrypt a message number m (with 0 ≤ m < n) as c = mᵉ mod n. Decrypt with m = cᵈ mod n.

Why decryption returns m is a theorem of number theory (its proof uses Fermat's little theorem), stated here without proof. The Python below checks it for every possible message.

> **Mental model:** The public key is a padlock anyone can snap shut. The private key d opens it. Making d from the padlock alone requires splitting n into p and q, and splitting is the hard direction.

**Say it aloud.**

- $c = m^e \bmod n$ is read “c equals m to the e, mod n”.
- $e \times d \equiv 1 \pmod{\varphi}$ is read “e times d is congruent to one, modulo phi”: d is the inverse of e modulo phi.
- “The public key is n and e; the private key is d.”

**How to think.**

1. What is public, and what is secret? n and e are public; p, q, φ and d are secret.
2. Which step needs the secret? Computing φ, and therefore d, needs p and q.
3. How would an attacker get p and q? By factoring n. For n = 3233, trial division finds 53 after a few dozen divisions.
4. How big must n be to resist that? Large enough that every known method takes impractically long. Trial division up to √n is hopeless for a 617-digit n, as the Python shows.

**Worked by hand.** Encrypting m = 65 means computing 65¹⁷ mod 3233. Square repeatedly and reduce after each multiplication, as P.18 permits:

- 65² = 4225 = 3233 × 1 + 992, so 65² ≡ 992 (mod 3233).
- 992² = 984064 = 3233 × 304 + 1232, so 65⁴ ≡ 1232 (mod 3233).
- 1232² = 1517824 = 3233 × 469 + 1547, so 65⁸ ≡ 1547 (mod 3233).
- 1547² = 2393209 = 3233 × 740 + 789, so 65¹⁶ ≡ 789 (mod 3233).
- Since 17 = 16 + 1, multiply once more: 789 × 65 = 51285 = 3233 × 15 + 2790. Thus c = 2790.

Python's `pow` also computes the remainder without building the full power. Decrypting gives 2790²⁷⁵³ mod 3233 = 65. The code checks that return value. A smaller example for both encryption and decryption is in Check yourself below.

**Python, line by line.**

```python
import math

p = 61
q = 53
n = p * q
phi = (p - 1) * (q - 1)
e = 17
print(n, phi, math.gcd(e, phi))
d = pow(e, -1, phi)
print(d, (e * d) % phi)

message = 65
cipher = pow(message, e, n)
print(cipher, pow(cipher, d, n))

residue = message
for exponent in [2, 4, 8, 16]:
    residue = residue * residue % n
    print("power", exponent, "remainder", residue)
print("power 17 remainder", residue * message % n)

failures = 0
for m in range(n):
    if pow(pow(m, e, n), d, n) != m:
        failures = failures + 1
print("messages that fail to round-trip:", failures)

def smallest_factor(number):
    divisor = 2
    while divisor * divisor <= number:
        if number % divisor == 0:
            return divisor
        divisor = divisor + 1
    return number

f = smallest_factor(n)
print("factored the public n:", f, n // f)
print(len(str(2 ** 2048)), len(str(2 ** 1023)))
```

**What each line does.**

- Line 1: Load `math` for `gcd`.
- Lines 2 to 6: The secret primes, the public modulus n, the secret φ and the public exponent e.
- Line 7: Show n and φ, and confirm that gcd(e, φ) is 1.
- Line 8: `pow(e, -1, phi)` computes the inverse of e modulo φ (P.18).
- Line 9: Check that e × d leaves remainder 1.
- Lines 10 to 12: Encrypt the message 65, then decrypt it.
- Lines 13 to 17: Reproduce the repeated-squaring remainders and final multiplication from the hand calculation. Each pass doubles the power represented by `residue`.
- Lines 18 to 22: Encrypt and decrypt every possible message from 0 to n − 1, and count failures.
- Lines 23 to 29: The attacker's view: trial division on the public n.
- Lines 30 and 31: Recover p and q from n alone. With them, the attacker computes φ and d exactly as the key's owner did.
- Line 32: Size check for real keys. A 2048-bit modulus has as many digits as 2²⁰⁴⁸. Trial division up to its square root, skipping even numbers, would need about 2¹⁰²³ divisions; the code counts that number's digits.

**Predict, then run.** Predict n, φ, d, the decrypted message and the failure count. Then predict how many digits 2²⁰⁴⁸ has.

**[run here]**

```text
3233 3120 1
2753 1
2790 65
power 2 remainder 992
power 4 remainder 1232
power 8 remainder 1547
power 16 remainder 789
power 17 remainder 2790
messages that fail to round-trip: 0
factored the public n: 53 61
617 308
```

Every one of the 3233 messages round-trips, and the public n falls to trial division at once. A real 2048-bit n has 617 digits, and trial division would need a count of divisions with 308 digits. The best known factoring methods are enormously faster than trial division, but they are still believed to be impractical for well-chosen 2048-bit moduli on ordinary computers. That belief is a widely held assessment by cryptographers, not a theorem, and nothing in this lesson tests it (unverified here).

**Common mistake: thinking the toy is a usable cipher.** Even with large primes, this “textbook” form is unsafe, and not only because of key size. It is deterministic: the same message always produces the same ciphertext, so an eavesdropper can recognise repeated messages or test guesses:

```python
n = 3233
e = 17
print(pow(65, e, n), pow(65, e, n), pow(66, e, n))
```

**[run here]**

```text
2790 2790 524
```

Real systems add randomised padding ([RFC 8017, PKCS #1 v2.2](https://www.rfc-editor.org/rfc/rfc8017)) and other protections, and they use carefully reviewed libraries. Catch this mistake by treating any cryptography you wrote yourself as a learning exercise only.

### ✅ Check yourself

1. Build a toy key from p = 5 and q = 11 with e = 3. Find n, φ and d. Encrypt m = 2 by hand, and say what decryption must return.

<details><summary>Worked solution</summary>

n = 5 × 11 = 55. φ = 4 × 10 = 40. gcd(3, 40) = 1, so 3 has an inverse modulo 40. Try multiples of 40 plus 1: 41 and 81. 81 = 3 × 27, so d = 27, and 3 × 27 = 81 = 2 × 40 + 1. Encrypt: c = 2³ mod 55 = 8. Decryption computes 8²⁷ mod 55, which must return 2; Python's `pow(8, 27, 55)` gives 2.

</details>

Next: [P.23 Python pitfalls in one place](#pitfalls).

<a id="pitfalls"></a>
## P.23 Python pitfalls in one place

**Prerequisites.** P.1–P.22. This section collects traps met along the way, and adds one more: `is`.

**In plain words.** Several Python symbols look like mathematical notation but mean something else, and a few habits produce code that passes small tests and fails on large or unusual inputs. Knowing the list lets you check new code against it.

| Pitfall | What goes wrong | Write instead | Section |
|---|---|---|---|
| `a is b` for numbers | asks whether two names refer to the *same object in memory*, not whether the values are equal | `a == b` | here |
| `range(1, n)` to include n | stops at n − 1 | `range(1, n + 1)` | P.1 |
| `int(n ** 0.5)` as a loop bound | float rounding, wrong for large n | `math.isqrt(n)` | P.9 |
| `a \| b` for “a divides b” | bitwise OR, a number | `b % a == 0` | P.3 |
| `2 ^ 3` for a power | bitwise XOR, which gives 1 | `2 ** 3` | Arithmetic 1A unit 25 |
| `n / d` inside integer code | float result, lost digits | `n // d` | P.12 |
| expecting `-7 % 3` to be negative | Python's remainder takes the divisor's sign | check with `b * (a // b) + a % b == a` | P.5 |
| `return True` inside the trial loop | answers after one candidate | return `True` only after the loop | P.7 |
| two-line gcd update | uses the new `a` | `a, b = b, a % b` | P.15 |

> **Mental model:** `==` compares what two boxes contain. `is` asks whether two labels are stuck on the same box.

**Say it aloud.**

- `a == b` is read “a equals b”: the values are the same.
- `a is b` is read “a is the same object as b”.
- `2 ^ 3` is read “two XOR three”, and `2 ** 3` is read “two to the third power”.

**How to think.** For each symbol in new code, ask: is this the mathematical operation I mean, or a Python operation that merely looks like it? For each loop, ask: what are the first and last values, and is the last one included? For each number, ask: is it an exact `int`, or a float that may have been rounded?

**Worked by hand.** XOR compares binary digits and puts a 1 where exactly one of the two numbers has a 1. Two is 10 in binary and three is 11. The first digits are both 1, so XOR gives 0 there; the second digits are 0 and 1, so XOR gives 1. The result is binary 01, which is 1. So `2 ^ 3` is 1, not 8.

**Python, line by line.**

```python
a = int("1000")
b = int("1000")
print(a == b, a is b)
c = int("7")
d = int("7")
print(c == d, c is d)
print(2 ^ 3, 2 ** 3)
print(3 | 12, 12 % 3 == 0)
print(10 / 2, 10 // 2)
print(list(range(1, 5)), list(range(1, 5 + 1)))
print(-7 % 3, 7 % 3)
```

**What each line does.**

- Lines 1 and 2: `int("1000")` converts the text `"1000"` into an integer while the program runs, so each call builds a separate object. (Writing the number directly twice in one file may let Python reuse one stored object, which would hide the pitfall.)
- Line 3: Same value, different objects.
- Lines 4 to 6: The same experiment with 7.
- Lines 7 to 11: The look-alike operators and habits from the table.

**Predict, then run.** The most surprising lines are the first two. Commit to an answer for each.

**[run here]**

```text
True False
True True
1 8
15 True
5.0 5
[1, 2, 3, 4] [1, 2, 3, 4, 5]
2 1
```

The values 1000 and 1000 are equal but stored as different objects, so `is` says `False`. The values 7 and 7 give `True` for both tests, because the standard Python 3.13 interpreter keeps one shared object for each integer from −5 to 256 [from docs](https://docs.python.org/3.13/c-api/long.html#c.PyLong_FromLong). That is an implementation detail, not a rule of the language, and it changes between versions: the same page for Python 3.15 gives the range −5 to 1024 [from docs](https://docs.python.org/3/c-api/long.html#c.PyLong_FromLong). Python 3.13 even warns when you write `is` next to a number literal: `x is 1000` prints `SyntaxWarning: "is" with 'int' literal. Did you mean "=="?` (saved in the evidence folder as `is_literal_warning.txt`). Python has given this warning since version 3.8 [from docs](https://docs.python.org/3/whatsnew/3.8.html#changes-in-python-behavior).

**Common mistake: trusting `is` because it worked on small numbers.** Tests with small values pass, because of the shared objects for −5 to 256, and the bug appears only with larger values. Catch it by never using `is` to compare numbers, and by including at least one value above 256 in every test list. Reserve `is` for checks such as `x is None`.

### ✅ Check yourself

1. Predict each output, then explain: `print(9 ^ 2)`, `print(list(range(0, 10, 3)))`, `print(-1 % 10)`, `print(7 / 7)`.

<details><summary>Worked solution</summary>

```python
print(9 ^ 2)
print(list(range(0, 10, 3)))
print(-1 % 10)
print(7 / 7)
```

**[run here]**

```text
11
[0, 3, 6, 9]
9
1.0
```

Nine is 1001 in binary and two is 0010; XOR gives 1011, which is 11, not 81. The range starts at 0 and steps by 3 while staying below 10: 0, 3, 6, 9. The remainder of −1 modulo 10 is 9, because −1 = 10 × (−1) + 9. `7 / 7` is the float `1.0`, not the integer 1, because `/` always produces a float.

</details>

Next: [📓 Act: log the experiment and repair a mistake](#act).

<a id="act"></a>
## 📓 Act: log the experiment and repair a mistake

Open your own `work/day0/math_foundations_1b_prime_numbers/log.md` and complete one entry with these fields: Date, Question, Prediction, Result, Surprise and Next step. The Question is the one from the 🔬 Do block. Copy your Prediction exactly as you wrote it before running anything. For the Result, paste the totals table from `primes.py experiment`, including the extra limit you added.

Score the prediction as hit, near or miss, and write one sentence of explanation. Use this rule: **hit** if you predicted that the saving grows and your ratio at 10,000 was within a factor of two of the measured 49.1; **near** if only the direction was right; **miss** otherwise. A miss is useful data: write which part of your reasoning failed (for example, “I assumed every number costs as much as a prime”).

Then repair one real mistake. Choose an error from your own Check-yourself attempts or from code you typed. Keep the original attempt unchanged in `notes.md`. Mark the first wrong step, name the rule from this lesson that it broke (for example, “P.8: the range must include the integer square root”), and write the repaired version. Finally, solve a fresh example of the same kind, with numbers you choose, before you call the gap closed.

Open questions to carry forward:

- Why does the near-duplicate detector in [Chapter 39 §39.4](39_data_engineering.md) hash with functions taken “modulo a large prime”? Use P.18 and P.19 to propose a reason, then check it against the chapter.
- How does `pow(3, 200, 7)` compute the remainder of a 96-digit power without first constructing that power? [CS Foundations 2, binary exponentiation](00_cs_foundations_2_algorithms.md#item-binexp) answers it.
- Is Euclid's argument in P.16 a proof by contradiction? Compare it with [Math 1: contradiction and induction](00_math_foundations_1_numbers_algebra_functions.md#contradiction).

Submit for critique: paste your log entry, your repaired mistake and your raw experiment output into Claude or Codex together with [critique_prompt.md](../code/research/critique_prompt.md) and [rubric.md](../code/research/rubric.md). Ask the reviewer to judge whether your prediction was stated precisely, whether your result table supports your conclusion, and whether your repair names the correct rule. Record the critique and your response in your own notes. Do not copy author evidence into your work folder.

## ✅ Check yourself

These final problems mix sections and change the inputs. Attempt each on paper before opening its solution.

1. Is 2027 prime? Say which divisors you must test and why that list is enough.

<details><summary>Worked solution</summary>

First ⌊√2027⌋: 45 × 45 = 2025 ≤ 2027 and 46 × 46 = 2116 > 2027, so it is 45 (P.8–P.9). By P.10, test 2 and then the odd numbers 3, 5, …, 45. In fact the primes up to 43 suffice, because a composite divisor would have a smaller prime factor that also divides 2027 (P.3 Fact 1). None of 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41 or 43 divides 2027, so 2027 is prime. `primes.py trace 2027 --method odd` shows the 23 remainders.

</details>

2. Factor 5040 and 1386, find their gcd from the factorizations, and confirm it with Euclid's algorithm.

<details><summary>Worked solution</summary>

5040 = 2⁴ × 3² × 5 × 7 and 1386 = 2 × 3² × 7 × 11. The shared primes with smaller exponents are 2¹, 3² and 7¹, so the gcd is 2 × 9 × 7 = 126. Euclid: 5040 = 1386 × 3 + 882; 1386 = 882 × 1 + 504; 882 = 504 × 1 + 378; 504 = 378 × 1 + 126; 378 = 126 × 3 + 0. The last nonzero remainder is 126, matching.

</details>

3. Explain to a friend, using 143 as the example, why trial division may stop at the square root. Use the words “factor pair”.

<details><summary>Worked solution</summary>

⌊√143⌋ = 11, because 11 × 11 = 121 ≤ 143 < 144 = 12 × 12. Any factor pair a × b = 143 with a ≤ b has a × a ≤ a × b = 143, so the smaller member a is at most 11. So if 143 has any factor pair besides 1 × 143, its smaller member shows up among 2 to 11. Indeed 143 = 11 × 13, and the search finds 11 as its last candidate. If the search up to 11 had found nothing, no factor pair other than 1 × 143 could exist, and 143 would be prime.

</details>

4. Change one input: use your sieve to compute π(50,000). Before running, estimate it with 50,000 / ln 50,000 and the ratio pattern from P.17.

<details><summary>Worked solution</summary>

ln 50,000 ≈ 10.82, so the estimate is about 50,000 / 10.82 ≈ 4621. The table in P.17 shows the true count running roughly 10 % to 13 % above x / ln x in this range, which suggests about 5100 to 5200. Changing the limit in the P.11 sieve to 50,000 and counting gives 5133.

</details>

5. Three proposed Python tests for “a divides b” are `a | b`, `b % a == 0` and `b / a == int(b / a)`. Which is correct for positive integers, and what is wrong with each of the others?

<details><summary>Worked solution</summary>

`b % a == 0` is correct for a positive a (P.5). `a | b` is bitwise OR and returns a number, not a truth value (P.3). `b / a == int(b / a)` goes through a float: for large b the float quotient is rounded, so the test can report a whole-number quotient where the exact quotient is not whole (P.9 and P.12). For example, 10¹⁸ + 1 is odd, yet `(10**18 + 1) / 2 == int((10**18 + 1) / 2)` is `True`, because the float rounds the quotient to a whole number.

</details>

**Ready for the next step?** Without looking, explain in your own words why 1 is not prime, why the square-root bound is enough, and why Euclid's construction does not always produce a prime. Then rebuild `is_prime` and the sieve from a blank file and test them on 0, 1, 2, 25, 97 and 1000. If any explanation needs the text, reread that section before moving on.

<a id="sources"></a>
## Sources

All URLs were opened on 2026-12-08. The lesson's outputs come from Python 3.13 and NumPy 2.5.4 on the laptop. The Python pages under `docs.python.org/3/` describe Python 3.15; each cited rule was also seen in the lesson's own Python 3.13 output. Where the two versions differ (the `math` page layout and the small-integer range), the Python 3.13 page is cited.

**Primary sources**

1. *The Python Language Reference*, Python Software Foundation. [Expressions](https://docs.python.org/3/reference/expressions.html): binary arithmetic operations, the sign rule for `%`, floor division, `/` on integers, division by zero (P.3, P.5, P.12, P.23); binary bitwise operations `|` and `^` (P.3, P.23); chained comparisons and `is` (P.5, P.23); evaluation order (P.15). [Lexical analysis](https://docs.python.org/3/reference/lexical_analysis.html): underscores in number literals (P.21). Accessed 2026-12-08.
2. *The Python Standard Library*, Python Software Foundation. [Built-in Functions](https://docs.python.org/3/library/functions.html): `divmod`, `pow` with a modulus and a negative exponent, `round`, `print`, `len` (P.1, P.5, P.17, P.18, P.22). [Built-in Types](https://docs.python.org/3/library/stdtypes.html): “Integers have unlimited precision”, `//` rounds toward minus infinity, `range` (P.1, P.5, P.15, P.21). [`math`, Python 3.13](https://docs.python.org/3.13/library/math.html): `isqrt`, `fmod`, `gcd`, `lcm`, `prod`, `log` (P.5, P.8, P.9, P.12, P.14 to P.17). [`sys.getsizeof`](https://docs.python.org/3/library/sys.html#sys.getsizeof) (P.11). [`random`](https://docs.python.org/3/library/random.html): Mersenne Twister, period 2¹⁹⁹³⁷ − 1, the pointer to `secrets` (P.20). Accessed 2026-12-08.
3. *The Python Tutorial*, Python Software Foundation. [More Control Flow Tools](https://docs.python.org/3/tutorial/controlflow.html): `range` excludes its end point; a function with no `return` returns `None` (P.1, P.2, P.7). [Floating-Point Arithmetic: Issues and Limitations](https://docs.python.org/3/tutorial/floatingpoint.html): IEEE 754 binary64, 53 bits of precision (P.9, P.12). Accessed 2026-12-08.
4. *Python/C API Reference Manual: Integer Objects*, Python Software Foundation, [Python 3.13](https://docs.python.org/3.13/c-api/long.html#c.PyLong_FromLong) (shared objects for −5 to 256) and [Python 3.15](https://docs.python.org/3/c-api/long.html#c.PyLong_FromLong) (−5 to 1024) (P.23). [What's New In Python 3.8](https://docs.python.org/3/whatsnew/3.8.html): the `SyntaxWarning` for `is` with a literal; `pow` with a negative exponent (P.18, P.23). Accessed 2026-12-08.
5. CPython 3.13 source, Python Software Foundation: [Objects/dictobject.c](https://github.com/python/cpython/blob/3.13/Objects/dictobject.c) (comments on a table of size 2**i and on the high bits of the hash in the probe sequence) and [Include/internal/pycore_dict.h](https://github.com/python/cpython/blob/3.13/Include/internal/pycore_dict.h) (“It must be a power of 2”) (P.19). Accessed 2026-12-08.
6. *NumPy v2.5 Manual*, NumPy Developers. [Data types: Overflow errors](https://numpy.org/doc/stable/user/basics.types.html#overflow-errors) (P.21). [PCG64](https://numpy.org/doc/stable/reference/random/bit_generators/pcg64.html) and [Random Generator](https://numpy.org/doc/stable/reference/random/generator.html): `default_rng`, the seed, `integers` with an exclusive upper end (P.20). Accessed 2026-12-08.
7. *PyTorch 2.15 documentation: Tensor Attributes*, PyTorch Foundation, <https://docs.pytorch.org/docs/2.15/tensor_attributes.html> (the signed 8-, 32- and 64-bit integer dtypes; P.21). Accessed 2026-12-08.
8. cppreference, [C arithmetic operators](https://en.cppreference.com/w/c/language/operator_arithmetic) (integer division truncates toward zero since C99; P.5), and MDN Web Docs, Mozilla, [Remainder (%)](https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Operators/Remainder) (the JavaScript remainder takes the sign of the dividend; P.5). Accessed 2026-12-08.
9. Euclid, *Elements*, online edition by D. E. Joyce, Clark University: [Book VII, Proposition 2](https://mathcs.clarku.edu/~djoyce/elements/bookVII/propVII2.html) (the algorithm for the greatest common measure; P.15), [Book VII, Proposition 30](https://mathcs.clarku.edu/~djoyce/elements/bookVII/propVII30.html) (Euclid's lemma; P.13), [Book IX, Proposition 20](https://mathcs.clarku.edu/~djoyce/elements/bookIX/propIX20.html) (“Prime numbers are more than any assigned multitude of prime numbers”; P.16). Accessed 2026-12-08.
10. *MacTutor History of Mathematics Archive*, University of St Andrews: [Eratosthenes](https://mathshistory.st-andrews.ac.uk/Biographies/Eratosthenes/) (276 BC to 194 BC; P.11), [Euclid](https://mathshistory.st-andrews.ac.uk/Biographies/Euclid/) (about 325 BC to about 265 BC; P.15, P.16), [Prime numbers](https://mathshistory.st-andrews.ac.uk/HistTopics/Prime_numbers/) (the *Elements* in about 300 BC, the Fundamental Theorem of Arithmetic, the Prime Number Theorem; P.13, P.16, P.17), [de la Vallée Poussin](https://mathshistory.st-andrews.ac.uk/Biographies/Vallee_Poussin/) (the independent proofs of 1896; P.17). Accessed 2026-12-08.
11. R. L. Rivest, A. Shamir and L. Adleman, “A Method for Obtaining Digital Signatures and Public-Key Cryptosystems”, *Communications of the ACM* 21(2), 1978, pp. 120–126, <https://people.csail.mit.edu/rivest/Rsapaper.pdf> (received April 4, 1977; the key recipe, the Euler and Fermat identity behind decryption, security resting on factoring; P.22). The volume and pages come from the author's [publication list](https://people.csail.mit.edu/rivest/pubs.html). Accessed 2026-12-08.
12. K. Moriarty (ed.), B. Kaliski, J. Jonsson and A. Rusch, *PKCS #1: RSA Cryptography Specifications Version 2.2*, RFC 8017, November 2016, <https://www.rfc-editor.org/rfc/rfc8017> (random seed in RSAES-OAEP encoding; P.22). Accessed 2026-12-08.
13. T. E. Hull and A. R. Dobell, “Random Number Generators”, *SIAM Review* 4(3), 1962, pp. 230–254. Only the [library record](https://dspace.library.uvic.ca/items/d6e64ce3-16eb-4f26-b544-0cb22ef0647b) was opened; see Unverified claims (P.20). Accessed 2026-12-08.
14. Eric W. Weisstein, *MathWorld*, Wolfram Research: [Hilbert Number](https://mathworld.wolfram.com/HilbertNumber.html) (the definition, and 441 as the first number with two factorizations; P.13); [Lamé's Theorem](https://mathworld.wolfram.com/LamesTheorem.html) (ordered positive inputs, consecutive Fibonacci numbers as the worst case, and the five-steps-per-digit bound; P.15); [Prime Number Theorem](https://mathworld.wolfram.com/PrimeNumberTheorem.html) and [Elementary Proof](https://mathworld.wolfram.com/ElementaryProof.html) (elementary proofs avoid complex analysis; P.17); [Fermat's Little Theorem](https://mathworld.wolfram.com/FermatsLittleTheorem.html) (the prime must not divide the base for exponent reduction; P.18). Accessed 2026-12-08.
15. Chris K. Caldwell, *PrimePages: Mersenne Primes*, <https://t5k.org/mersenne/> (2¹⁹⁹³⁷ − 1 is prime, found by Tuckerman in 1971; P.20). Accessed 2026-12-08.
16. *Algorithms for Competitive Programming: Sieve of Eratosthenes*, cp-algorithms, <https://cp-algorithms.com/algebra/sieve-of-eratosthenes.html> (the N ln ln N operation count, starting at the square, stopping at the root; P.11). Accessed 2026-12-08.

**Secondary sources to expand with**

- G. H. Hardy and E. M. Wright, *An Introduction to the Theory of Numbers*, 6th ed., revised by D. R. Heath-Brown and J. H. Silverman (Oxford University Press, 2008), [publisher page](https://india.oup.com/product/an-introduction-to-the-theory-of-numbers-sixth-edition-9780199219865): the standard proofs for primes, congruences and the Prime Number Theorem.
- William Stein, *Elementary Number Theory: Primes, Congruences, and Secrets* (Springer, 2008), free PDF at <https://wstein.org/ent/>: the same topics at first-course level, with computation and RSA.
- Victor Shoup, *A Computational Introduction to Number Theory and Algebra*, 2nd ed. (Cambridge University Press), free PDF at <https://shoup.net/ntb/>: the cost of Euclid's algorithm, modular powers and primality tests.
- Donald E. Knuth, *The Art of Computer Programming, Volume 2: Seminumerical Algorithms*, 3rd ed. (Addison-Wesley, 1997), [author's page](https://www-cs-faculty.stanford.edu/~knuth/taocp.html): congruential generators and their periods, and the analysis of Euclid's algorithm.
- Richard Crandall and Carl Pomerance, *Prime Numbers: A Computational Perspective*, 2nd ed. (Springer, 2005), [PrimePages reference entry](https://t5k.org/references/refs.cgi?raw=CP2005): sieves, primality proving and the factoring methods that beat trial division.

**Unverified claims**

- The three conditions of the Hull and Dobell theorem (P.20): the 1962 article was not readable today (the publisher page refused the request). The lesson's `period` function agrees with the conditions on the three generators it tests. Check the wording against Knuth, Volume 2, Chapter 3.
- “One of the oldest rules” for the linear congruential generator (P.20): no source was opened for its history.
- Why the Hilbert numbers carry Hilbert's name (P.13): MathWorld gives the name and the definition but not its origin.
- The inverse criterion gcd(a, n) = 1 (P.18) is stated without proof and without a page-level citation. The textbooks above prove it; no page was opened for this criterion. Fermat's little theorem now has a checked page-level citation above, but its proof is still outside this lesson.
- The best known factoring methods are impractical for well-chosen 2048-bit moduli (P.22): an assessment, labelled (unverified here) in the text.
- “The most common bug in loops” for the off-by-one error (P.1): a teaching judgment, not a measured fact.

Next: [Math 1: variables, expressions and equations →](00_math_foundations_1_numbers_algebra_functions.md#equations)
