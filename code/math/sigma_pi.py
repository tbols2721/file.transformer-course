"""Finite indexed arithmetic: transparent CPU examples, with no tensor dependencies.

Run from the repository root: python code/math/sigma_pi.py --example all
"""
from __future__ import annotations

import argparse
from fractions import Fraction
from math import log2, prod


def inclusive_indices(lower, upper):
    """Integer bounds, both included; lower > upper denotes an empty index set."""
    if type(lower) is not int or type(upper) is not int:
        raise TypeError("bounds must be integers, not booleans")
    return range(lower, upper + 1)


def fold_trace(values, operation):
    """Return the identity and each after-term accumulator, using exact inputs as given."""
    if operation not in ("sum", "product"):
        raise ValueError("operation must be sum or product")
    accumulator = 0 if operation == "sum" else 1
    states = [accumulator]
    for value in values:
        if operation == "sum":
            accumulator = accumulator + value
        else:
            accumulator = accumulator * value
        states.append(accumulator)
    return states


def basic_example():
    x = [2, 3, 4]
    total = 0
    for i in range(1, 4):
        term = x[i - 1]
        total = total + term
        print(i, term, total)
    product = 1
    for i in range(1, 4):
        product = product * x[i - 1]
    print("product:", product)
    print("empty:", sum([]), prod([]))
    print("sum states:", fold_trace(x, "sum"))
    print("product states:", fold_trace(x, "product"))


def indices_example():
    print("2 through 4:", list(inclusive_indices(2, 4)))
    print("one term:", list(inclusive_indices(3, 3)))
    print("no terms:", list(inclusive_indices(4, 3)))
    original = [i * i for i in range(2, 5)]
    shifted = [(j + 2) ** 2 for j in range(3)]
    wrong = [j * j for j in range(3)]
    print("original:", original, sum(original))
    print("shifted:", shifted, sum(shifted))
    print("wrong:", wrong, sum(wrong))
    x = [2, 3, 4]
    for j in range(1, 3):
        terms = [i + j for i in range(1, 4)]
        print("free j:", j, terms, sum(terms))
    print("sum i*x_i:", sum(i * x[i - 1] for i in range(1, 4)))
    print("fixed 3 * sum x_i:", 3 * sum(x))


def nested_example():
    grid = [[2, 5, 1], [4, 3, 6]]
    row_totals = []
    for row in grid:
        subtotal = 0
        for value in row:
            subtotal = subtotal + value
        row_totals.append(subtotal)
    print("row totals:", row_totals)
    print("all entries:", sum(row_totals))
    triangle = [(i, j) for i in range(1, 4) for j in range(1, i + 1)]
    swapped = [(i, j) for j in range(1, 4) for i in range(j, 4)]
    print("triangle:", triangle)
    print("swapped:", swapped)
    print("triangle total:", sum(10 * i + j for i, j in triangle))
    print("swapped total:", sum(10 * i + j for i, j in swapped))


def algebra_example():
    x = [2, 3, 4]
    c = 2
    print("sum scaled:", sum(c * value for value in x), c * sum(x))
    print("product scaled:", prod(c * value for value in x), c ** len(x) * prod(x))
    print("sum of squares:", sum(value ** 2 for value in x))
    print("square of sum:", sum(x) ** 2)
    print("separate products:", prod([2, 3]) + prod([5, 7]))
    print("product of sums:", prod([2 + 5, 3 + 7]))
    print("zero factor:", prod([2, 0, 4]))
    print("signed factors:", prod([-2, 3, -4]))
    print("loop rounding:", fold_trace([1e16, -1e16, 1.0], "sum")[-1],
          fold_trace([1e16, 1.0, -1e16], "sum")[-1])


def likelihood_example():
    probabilities = [Fraction(1, 2), Fraction(1, 4), Fraction(3, 4)]
    likelihood = Fraction(1)
    for probability in probabilities:
        likelihood = likelihood * probability
        print("factor:", str(probability), "running:", str(likelihood))
    losses = [-log2(p) for p in probabilities]
    print("bit losses:", [round(value, 6) for value in losses])
    print(f"sequence bits: {sum(losses):.6f}")
    print(f"negative log product: {-log2(likelihood):.6f}")
    print(f"mean bits: {sum(losses) / len(losses):.6f}")


def practice_example():
    print("guided sum:", sum(k + 1 for k in inclusive_indices(2, 4)))
    print("independent product:", prod(k + 1 for k in inclusive_indices(0, 3)))
    print("transfer sums:", sum(2 * i - 1 for i in inclusive_indices(1, 4)),
          sum(2 * j + 1 for j in range(4)))
    print("triangle transfer:", sum(i - j for i in inclusive_indices(1, 4)
                                     for j in inclusive_indices(1, i)))
    print("changed factors:", prod([Fraction(1, 3), Fraction(1), Fraction(1, 2)]))
    print("changed sum:", sum([-2, 0, 5]))
    print("changed product:", prod([-2, 0, 5]))


EXAMPLES = {"basic": basic_example, "indices": indices_example,
            "nested": nested_example, "algebra": algebra_example,
            "likelihood": likelihood_example, "practice": practice_example}


def figure(path):
    """Generate a static reading aid; rows show exactly the traces used above."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for operation, color in (("sum", "#176791"), ("product", "#a64b10")):
        states = fold_trace([2, 3, 4], operation)
        axes[0].plot(range(4), states, "o-", label=operation, color=color)
        for step, value in enumerate(states):
            axes[0].annotate(str(value), (step, value), xytext=(5, 6), textcoords="offset points")
    axes[0].set(title="Same terms, different accumulator", xlabel="Number of terms consumed",
                ylabel="Accumulator", xticks=range(4), ylim=(-2, 29))
    axes[0].legend()
    axes[0].grid(alpha=.2)
    for i in range(1, 4):
        for j in range(1, 4):
            allowed = j <= i
            axes[1].scatter(j, i, s=1200, marker="s", color="#d0e9d6" if allowed else "#ececec")
            axes[1].text(j, i, f"{10*i+j}" if allowed else "excluded", ha="center", va="center",
                         fontsize=11 if allowed else 8)
    axes[1].set(title="Dependent bound: 1 ≤ j ≤ i ≤ 3", xlabel="Inner index j", ylabel="Outer index i",
                xticks=range(1, 4), yticks=range(1, 4), xlim=(.5, 3.5), ylim=(3.5, .5))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", choices=[*EXAMPLES, "all"], default="all")
    parser.add_argument("--figure", help="optional output PNG path")
    args = parser.parse_args()
    if args.figure:
        figure(args.figure)
    names = EXAMPLES if args.example == "all" else [args.example]
    for name in names:
        print(f"=== {name} ===")
        EXAMPLES[name]()


if __name__ == "__main__":
    main()
