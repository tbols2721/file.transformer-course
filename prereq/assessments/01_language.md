# Speaking and explaining the foundation

This assessment tests meaning, terminology, and translation. Use it with the first eight lessons and [the mental model guide](../references/LANGUAGE_AND_MENTAL_MODELS.md). Speak your answers aloud, then write a concise explanation. You can practice alone by recording your explanation or writing it from memory. Pronouncing symbols without understanding their scope is not sufficient.

## Prompts

1. Explain the difference between a quantity, a digit, and a number's representation.
2. Use “expression,” “equation,” “evaluate,” and “solve” correctly in one example.
3. Read `(a + b)/c` aloud without confusing it with `a + b/c`. State the division restriction.
4. Explain quotient, divisor, and remainder using 17 records in groups of five.
5. Explain why a negative exponent does not necessarily give a negative number.
6. Explain why adding fraction denominators fails. Use equal parts, not just a memorized rule.
7. Correct this statement: “Accuracy rose from 60 percent to 75 percent, so it improved by fifteen percent.”
8. Explain which denominator you use for pooled accuracy and why group means can differ.
9. Describe the difference between `x = 3`, `x == 3`, and the mathematical equation `x + 2 = 5`.
10. Predict x and y after the guide's assignment example. Explain why y does not update automatically.
11. Explain rebinding versus mutation using the guide's two names referring to one list.
12. Define parameter, argument, return value, and printed output using `f(x) = 2x + 1` and the Python function example.
13. Explain why a function may send two inputs to the same output but must not assign two separate scalar outputs to one input.

**Added 2026-12-09.** In prompt 13, a *scalar* is a single number. The functions in this question return one number for each allowed input. More generally, a pair or a list can be one output object; that is different from allowing two alternative outputs for the same input.

14. Explain interpolation, extrapolation, and what fitting two points establishes.
15. Repair “the code works” into a claim whose tested scope is explicit.

## Worked explanations

1. A quantity is what is counted or measured. A digit is a symbol from the numeral system. `347` is a written representation of a number with three hundreds, four tens, and seven ones. Other representations can denote the same quantity.
2. `3x + 2` is an expression. At x equal to three, evaluating gives eleven. `3x + 2 = 11` is an equation; solving asks which allowed x makes it true. Here the real solution is three.
3. Say “the quantity a plus b, divided by c.” Say “a plus the quotient b divided by c” for the other expression. In both, c must be nonzero.
4. Divisor five gives three complete groups and remainder two. The quotient is three. `17 = 5 × 3 + 2` reconstructs the count, and remainder two is nonnegative and smaller than five.
5. For nonzero a and positive integer n, `a^(-n) = 1/a^n`. With a equal to two and n equal to three, the value is positive one eighth. The exponent specifies a reciprocal; the base and parity determine signs where relevant.

**Added 2026-12-09.** Here *parity* means whether the integer exponent is even or odd. With a negative base, an even number of factors gives a positive product and an odd number gives a negative product. Taking its reciprocal keeps that sign: `(-2)^(-2) = 1/4`, while `(-2)^(-3) = -1/8`.

6. Halves and thirds are different sized parts. Rewrite `1/2 + 1/3` as `3/6 + 2/6 = 5/6`. Adding the denominators would change the part sizes without preserving the quantities.
7. It increased by fifteen percentage points. Relative increase is fifteen divided by sixty, or 25 percent. State which of these measures you intend.
8. Use total correct divided by total questions for record weighting. Equal group averaging gives each group the same weight even when group sizes differ. The desired measurement determines the weighting.
9. The first is a Python assignment, the second a value comparison, and the third a mathematical relationship with an unknown to solve. Assignment does not assert mathematical equality as a timeless constraint.
10. x is ten and y is seven. The assignment to y evaluated when x was three. Rebinding x later does not reexecute that earlier expression.
11. Rebinding changes which object a name refers to. Mutation changes an existing object. If a and b refer to one list, appending through b changes the same list observed through a.
12. x is the parameter in the definition. Three is the argument in `f(3)`. The function returns seven to its caller. `print(result)` separately displays it; a function need not print its returned value.
13. A function chooses one output for each input. Positive two and negative two can both map to four under squaring. An inverse over all real inputs cannot choose which original input produced four without further restriction.
14. Interpolation predicts between supplied input positions; extrapolation predicts beyond them. Two points with different x coordinates determine a straight line, but do not establish that the measured process follows that line elsewhere.
15. For example: “The eleven examples in lessons 001 through 008 and the five in the language guide matched their expected outputs under the checked interpreter; the larger planned models have not been implemented or tested.” A scope statement must match actual current evidence, so update numbers and conditions when the material changes.

**Added 2026-12-09.** The quoted counts and model status describe the author's earlier course copy. They are not a current test report for this repository. For your own answer, name the files you actually ran, the inputs you used, the output you checked, and what you have not tested. A scope statement describes evidence you have, not evidence you assume from an example.

## The gate

For each term, provide an example, explain the meaning, and identify an assumption or confusion to avoid. Revisit a lesson if you cannot translate both directions between words and notation. Repeat the Python trace with different values before claiming to understand it. This language gate complements the [numerical assessment](01_foundations.md).
