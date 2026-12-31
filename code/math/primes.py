#!/usr/bin/env python3
"""Prime numbers, step by step: the functions and transcripts behind Math 1B.

Lesson: tutorial/00_math_foundations_1b_prime_numbers.md

Every function here is written in the plainest correct way first; where a
faster version exists, both are kept so that tests can cross-check them.
Each subcommand of the command-line interface prints exactly one transcript
that the lesson quotes. Run from the repository root, for example:

    OMP_NUM_THREADS=4 .venv/bin/python code/math/primes.py trace 97 --method sqrt
    OMP_NUM_THREADS=4 .venv/bin/python code/math/primes.py experiment

Importing this module only defines functions and constants. It never reads or
writes files, and it uses no randomness.
"""
from __future__ import annotations

import argparse
import math
from typing import NamedTuple, Sequence

__all__ = [
    "divides", "divisors", "is_prime_naive", "is_prime_sqrt", "is_prime",
    "TrialResult", "trial_division", "float_root_bound", "sieve", "sieve_counted",
    "prime_factors", "factorization", "from_factorization", "format_factorization",
    "gcd", "gcd_steps", "lcm", "gcd_from_factorizations", "lcm_from_factorizations",
    "prime_count", "first_primes", "euclid_numbers", "congruent", "mod_table",
    "METHODS",
]

METHODS = ("naive", "sqrt", "odd")


# --------------------------------------------------------------------------- input checks
def _require_int(value: object, name: str, func: str) -> int:
    """Reject bool, float, str and other non-int values with a clear message."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{func}: {name} must be an int, got {type(value).__name__} {value!r}")
    return value


def _require_at_least(value: object, minimum: int, name: str, func: str) -> int:
    number = _require_int(value, name, func)
    if number < minimum:
        raise ValueError(f"{func}: {name} must be >= {minimum}, got {number}")
    return number


# --------------------------------------------------------------------------- divisibility
def divides(a: int, b: int) -> bool:
    """Return True when a | b, that is, when b = a * k for some integer k.

    Zero is handled by the definition rather than by Python's % operator:
    0 | b holds only for b == 0, because 0 * k is always 0.
    """
    _require_int(a, "a", "divides")
    _require_int(b, "b", "divides")
    if a == 0:
        return b == 0
    return b % a == 0


def divisors(n: int) -> list[int]:
    """All positive divisors of n >= 1, found by testing every d from 1 to n."""
    _require_at_least(n, 1, "n", "divisors")
    found = []
    for d in range(1, n + 1):
        if n % d == 0:
            found.append(d)
    return found


# --------------------------------------------------------------------------- trial division
class TrialResult(NamedTuple):
    """Outcome of one trial-division primality test."""

    prime: bool
    divisions: int          # how many times the expression n % d was evaluated
    divisor: int | None     # the divisor that proved n composite, if one was found


def trial_division(n: int, method: str = "odd") -> TrialResult:
    """Test n for primality and count every remainder computed.

    method="naive": try d = 2, 3, ..., n - 1.
    method="sqrt":  try d = 2, 3, ..., isqrt(n).
    method="odd":   try 2 once, then only odd d = 3, 5, ..., isqrt(n).
    n must be a non-negative int; 0 and 1 are not prime (zero divisions).
    """
    _require_at_least(n, 0, "n", "trial_division")
    if method not in METHODS:
        raise ValueError(f"trial_division: method must be one of {METHODS}, got {method!r}")
    if n < 2:
        return TrialResult(False, 0, None)
    count = 0
    if method == "naive":
        candidates: range = range(2, n)
    elif method == "sqrt":
        candidates = range(2, math.isqrt(n) + 1)
    else:
        if n == 2:
            return TrialResult(True, 0, None)
        count += 1
        if n % 2 == 0:
            return TrialResult(False, count, 2)
        candidates = range(3, math.isqrt(n) + 1, 2)
    for d in candidates:
        count += 1
        if n % d == 0:
            return TrialResult(False, count, d)
    return TrialResult(True, count, None)


def is_prime_naive(n: int) -> bool:
    """Primality by trying every divisor from 2 to n - 1 (the definition, literally)."""
    _require_at_least(n, 0, "n", "is_prime_naive")
    return trial_division(n, "naive").prime


def is_prime_sqrt(n: int) -> bool:
    """Primality by trying divisors from 2 up to the integer square root of n."""
    _require_at_least(n, 0, "n", "is_prime_sqrt")
    return trial_division(n, "sqrt").prime


def is_prime(n: int) -> bool:
    """Primality by trying 2, then odd divisors up to the integer square root of n."""
    _require_at_least(n, 0, "n", "is_prime")
    return trial_division(n, "odd").prime


def float_root_bound(n: int) -> int:
    """The tempting bound int(n ** 0.5). It is wrong for some large n; see float-sqrt."""
    _require_at_least(n, 0, "n", "float_root_bound")
    return int(n ** 0.5)


# --------------------------------------------------------------------------- sieve
def sieve_counted(limit: int) -> tuple[list[int], int]:
    """Sieve of Eratosthenes with plain loops; also count every crossing-off assignment.

    Returns (primes up to and including limit, number of crossing-off steps).
    A number already crossed out is counted again when a later prime reaches it.
    """
    _require_at_least(limit, 0, "limit", "sieve_counted")
    if limit < 2:
        return [], 0
    is_candidate = [True] * (limit + 1)
    is_candidate[0] = is_candidate[1] = False
    crossings = 0
    p = 2
    while p * p <= limit:
        if is_candidate[p]:
            for multiple in range(p * p, limit + 1, p):
                is_candidate[multiple] = False
                crossings += 1
        p += 1
    primes = [k for k in range(limit + 1) if is_candidate[k]]
    return primes, crossings


def sieve(limit: int) -> list[int]:
    """All primes <= limit. Same algorithm as sieve_counted, with slice assignment for speed."""
    _require_at_least(limit, 0, "limit", "sieve")
    if limit < 2:
        return []
    flags = bytearray([1]) * (limit + 1)
    flags[0] = flags[1] = 0
    for p in range(2, math.isqrt(limit) + 1):
        if flags[p]:
            flags[p * p::p] = bytes(len(range(p * p, limit + 1, p)))
    return [k for k, flag in enumerate(flags) if flag]


def prime_count(x: int) -> int:
    """pi(x): how many primes are <= x."""
    _require_at_least(x, 0, "x", "prime_count")
    return len(sieve(x))


def first_primes(k: int) -> list[int]:
    """The first k primes, in increasing order."""
    _require_at_least(k, 0, "k", "first_primes")
    found: list[int] = []
    candidate = 2
    while len(found) < k:
        if is_prime(candidate):
            found.append(candidate)
        candidate += 1
    return found


# --------------------------------------------------------------------------- factorization
def prime_factors(n: int) -> list[int]:
    """Prime factors of n >= 1 by repeated division, smallest first, with repeats.

    prime_factors(1) is [] (the empty product is 1). Zero has no factorization.
    """
    _require_at_least(n, 1, "n", "prime_factors")
    factors = []
    d = 2
    while d * d <= n:
        while n % d == 0:
            factors.append(d)
            n //= d
        d += 1
    if n > 1:
        factors.append(n)
    return factors


def factorization(n: int) -> dict[int, int]:
    """Map each prime factor of n >= 1 to its exponent, e.g. 360 -> {2: 3, 3: 2, 5: 1}."""
    _require_at_least(n, 1, "n", "factorization")
    exponents: dict[int, int] = {}
    for p in prime_factors(n):
        exponents[p] = exponents.get(p, 0) + 1
    return exponents


def from_factorization(exponents: dict[int, int]) -> int:
    """Multiply a factorization back together: {2: 3, 3: 2, 5: 1} -> 360."""
    product = 1
    for p, e in exponents.items():
        _require_at_least(p, 2, "prime", "from_factorization")
        _require_at_least(e, 0, "exponent", "from_factorization")
        product *= p ** e
    return product


def format_factorization(n: int) -> str:
    """Human-readable factorization, e.g. 360 -> '2^3 * 3^2 * 5'."""
    parts = [str(p) if e == 1 else f"{p}^{e}" for p, e in factorization(n).items()]
    return " * ".join(parts) if parts else "1 (empty product)"


# --------------------------------------------------------------------------- gcd and lcm
def gcd_steps(a: int, b: int) -> list[tuple[int, int, int, int]]:
    """Euclid's algorithm as rows (a, b, q, r) with a = b * q + r, until r == 0."""
    _require_at_least(a, 0, "a", "gcd_steps")
    _require_at_least(b, 0, "b", "gcd_steps")
    rows = []
    while b != 0:
        q, r = divmod(a, b)
        rows.append((a, b, q, r))
        a, b = b, r
    return rows


def gcd(a: int, b: int) -> int:
    """Greatest common divisor of two non-negative ints by Euclid's algorithm; gcd(0, 0) = 0."""
    _require_at_least(a, 0, "a", "gcd")
    _require_at_least(b, 0, "b", "gcd")
    while b != 0:
        a, b = b, a % b
    return a


def lcm(a: int, b: int) -> int:
    """Least common multiple of two non-negative ints; lcm(0, b) = 0 as in math.lcm."""
    _require_at_least(a, 0, "a", "lcm")
    _require_at_least(b, 0, "b", "lcm")
    if a == 0 or b == 0:
        return 0
    return a // gcd(a, b) * b


def gcd_from_factorizations(a: int, b: int) -> int:
    """gcd of positive ints from factorizations: each shared prime to its smaller exponent."""
    fa = factorization(_require_at_least(a, 1, "a", "gcd_from_factorizations"))
    fb = factorization(_require_at_least(b, 1, "b", "gcd_from_factorizations"))
    return from_factorization({p: min(fa[p], fb[p]) for p in fa if p in fb})


def lcm_from_factorizations(a: int, b: int) -> int:
    """lcm of positive ints from factorizations: each prime to its larger exponent."""
    fa = factorization(_require_at_least(a, 1, "a", "lcm_from_factorizations"))
    fb = factorization(_require_at_least(b, 1, "b", "lcm_from_factorizations"))
    return from_factorization({p: max(fa.get(p, 0), fb.get(p, 0)) for p in set(fa) | set(fb)})


# --------------------------------------------------------------------------- Euclid's argument
def euclid_numbers(k: int) -> list[tuple[list[int], int, list[int]]]:
    """For j = 1..k: (first j primes, their product + 1, prime factors of that number)."""
    _require_at_least(k, 1, "k", "euclid_numbers")
    rows = []
    primes = first_primes(k)
    for j in range(1, k + 1):
        product = math.prod(primes[:j])
        rows.append((primes[:j], product + 1, prime_factors(product + 1)))
    return rows


# --------------------------------------------------------------------------- modular arithmetic
def congruent(a: int, b: int, n: int) -> bool:
    """a ≡ b (mod n) for a positive modulus n: n divides a - b."""
    _require_int(a, "a", "congruent")
    _require_int(b, "b", "congruent")
    _require_at_least(n, 1, "n", "congruent")
    return (a - b) % n == 0


def mod_table(n: int, op: str) -> list[list[int]]:
    """Addition ('add') or multiplication ('mul') table modulo n >= 1, rows and columns 0..n-1."""
    _require_at_least(n, 1, "n", "mod_table")
    if op not in ("add", "mul"):
        raise ValueError(f"mod_table: op must be 'add' or 'mul', got {op!r}")
    if op == "add":
        return [[(a + b) % n for b in range(n)] for a in range(n)]
    return [[(a * b) % n for b in range(n)] for a in range(n)]


# --------------------------------------------------------------------------- transcripts (CLI)
def show_divisors(n: int) -> None:
    print(f"testing every d from 1 to {n}: is {n} % d equal to 0?")
    for d in range(1, n + 1):
        r = n % d
        verdict = "divisor" if r == 0 else "not a divisor"
        print(f"d={d:<3} {n} % {d} = {r:<3} -> {verdict}")
    found = divisors(n)
    print(f"divisors of {n}: {found}")
    pairs = [f"{d}*{n // d}" for d in found if d * d <= n]
    print(f"factor pairs (smaller first): {', '.join(pairs)}")


def show_trace(n: int, method: str) -> None:
    _require_at_least(n, 0, "n", "trace")
    root = math.isqrt(n)
    plan = {
        "naive": f"try d = 2, 3, ..., {n - 1}",
        "sqrt": f"isqrt({n}) = {root}; try d = 2, 3, ..., {root}",
        "odd": f"isqrt({n}) = {root}; try d = 2, then odd d = 3, 5, ..., up to {root}",
    }[method]
    if n < 2:
        print(f"is {n} prime?  {n} < 2, so it is not prime (no division needed)")
        return
    if method == "odd" and n == 2:
        print("is 2 prime?  method=odd: 2 is the only even prime (no division needed)")
        return
    print(f"is {n} prime?  method={method}: {plan}")
    if method == "odd":
        candidates = [2, *range(3, root + 1, 2)]
    elif method == "sqrt":
        candidates = list(range(2, root + 1))
    else:
        candidates = list(range(2, n))
    for count, d in enumerate(candidates, 1):
        r = n % d
        if r == 0:
            print(f"d={d:<3} {n} % {d} = 0  -> {d} divides {n}: composite ({n} = {d} * {n // d})")
            print(f"divisions used: {count}")
            return
        print(f"d={d:<3} {n} % {d} = {r}")
    print(f"no divisor found: {n} is prime")
    print(f"divisions used: {len(candidates)}")


def show_experiment(limits: Sequence[int], numbers: Sequence[int]) -> None:
    print("Divisions (remainders n % d) used to test single numbers:")
    print(f"{'n':>9} {'prime?':>6} {'naive':>9} {'sqrt':>6} {'odd':>5}")
    for n in numbers:
        results = [trial_division(n, m) for m in METHODS]
        print(f"{n:>9} {str(results[0].prime):>6} {results[0].divisions:>9} "
              f"{results[1].divisions:>6} {results[2].divisions:>5}")
    print()
    print("Total divisions to test every n from 2 to N:")
    print(f"{'N':>7} {'naive':>11} {'sqrt':>9} {'odd':>8} {'naive/sqrt':>10} {'sqrt/odd':>8}")
    for limit in limits:
        totals = [sum(trial_division(n, m).divisions for n in range(2, limit + 1)) for m in METHODS]
        print(f"{limit:>7} {totals[0]:>11} {totals[1]:>9} {totals[2]:>8} "
              f"{totals[0] / totals[1]:>10.1f} {totals[1] / totals[2]:>8.2f}")


def _grid(flags: list[bool], limit: int, width: int = 10) -> list[str]:
    cells = [f"{k:>3}" if flags[k] else "  ." for k in range(2, limit + 1)]
    return ["".join(cells[i:i + width]) for i in range(0, len(cells), width)]


def show_sieve_trace(limit: int) -> None:
    _require_at_least(limit, 2, "limit", "sieve-trace")
    flags = [True] * (limit + 1)
    flags[0] = flags[1] = False
    print(f"start: every number from 2 to {limit} is a candidate")
    print("\n".join(_grid(flags, limit)))
    p = 2
    while True:
        if p * p > limit:
            print(f"p={p}: {p}*{p} = {p * p} > {limit}, so stop; every candidate left is prime")
            break
        if not flags[p]:
            print(f"p={p}: already crossed out, skip it")
            p += 1
            continue
        new = [m for m in range(p * p, limit + 1, p) if flags[m]]
        again = [m for m in range(p * p, limit + 1, p) if not flags[m]]
        for m in range(p * p, limit + 1, p):
            flags[m] = False
        print(f"p={p}: {p} is still a candidate, so it is prime; cross out {p}*{p} = {p * p} "
              f"and every later multiple of {p}")
        print(f"  newly crossed: {new}")
        print(f"  already crossed: {again}")
        print("\n".join(_grid(flags, limit)))
        p += 1
    primes = [k for k in range(limit + 1) if flags[k]]
    print(f"primes up to {limit}: {primes}")
    print(f"count: {len(primes)}")


def show_sieve_cost(limits: Sequence[int]) -> None:
    print(f"{'N':>9} {'primes':>7} {'crossings':>10} {'N*ln(ln N)':>11} {'ratio':>6} {'crossings/N':>11}")
    for limit in limits:
        primes, crossings = sieve_counted(limit)
        model = limit * math.log(math.log(limit))
        print(f"{limit:>9} {len(primes):>7} {crossings:>10} {model:>11.0f} "
              f"{crossings / model:>6.3f} {crossings / limit:>11.3f}")


def show_factor(n: int) -> None:
    _require_at_least(n, 1, "n", "factor")
    original = n
    factors: list[int] = []
    d = 2
    print(f"factor {n} by repeated division, trying d = 2, 3, 4, ... while d*d <= n")
    while d * d <= n:
        if n % d == 0:
            factors.append(d)
            print(f"n={n:<5} d={d}: {n} % {d} = 0 -> record {d}; n becomes {n} // {d} = {n // d}")
            n //= d
        else:
            print(f"n={n:<5} d={d}: {n} % {d} = {n % d} -> {d} does not divide; try d = {d + 1}")
            d += 1
    print(f"n={n:<5} d={d}: {d}*{d} = {d * d} > {n}, stop")
    if n > 1:
        factors.append(n)
        print(f"leftover {n} > 1 has no divisor up to its square root, so it is prime; record it")
    else:
        print("leftover is 1: nothing more to record")
    print(f"prime factors: {factors}")
    print(f"{original} = {format_factorization(original)}")
    print(f"check: product of factors = {math.prod(factors)}")


def show_gcd(a: int, b: int) -> None:
    rows = gcd_steps(a, b)
    print(f"Euclid's algorithm for gcd({a}, {b}): replace (a, b) by (b, a % b) until b is 0")
    for x, y, q, r in rows:
        print(f"{x} = {y} * {q} + {r}")
    result = gcd(a, b)
    print(f"gcd({a}, {b}) = {result}")
    print(f"math.gcd agrees: {math.gcd(a, b) == result}")
    print(f"steps (divisions): {len(rows)}")


def show_euclid_numbers(k: int) -> None:
    print(f"{'k':>2}  {'product of first k primes, plus 1':>34}  {'prime?':>6}  factorization")
    for primes, number, factors in euclid_numbers(k):
        label = "*".join(map(str, primes)) + "+1"
        verdict = len(factors) == 1
        shown = " * ".join(map(str, factors))
        print(f"{len(primes):>2}  {label + ' = ' + str(number):>34}  {str(verdict):>6}  {shown}")


def show_density(top_power: int) -> None:
    print(f"{'x':>10} {'pi(x)':>8} {'x/ln(x)':>11} {'pi(x)/(x/ln x)':>14} {'share pi(x)/x':>13}")
    flags = bytearray([1]) * (10 ** top_power + 1)
    flags[0] = flags[1] = 0
    for p in range(2, math.isqrt(10 ** top_power) + 1):
        if flags[p]:
            flags[p * p::p] = bytes(len(range(p * p, 10 ** top_power + 1, p)))
    for power in range(1, top_power + 1):
        x = 10 ** power
        count = sum(flags[:x + 1])
        approx = x / math.log(x)
        print(f"{x:>10} {count:>8} {approx:>11.1f} {count / approx:>14.3f} {count / x:>13.4f}")


def show_mod_table(n: int, op: str) -> None:
    sign = "+" if op == "add" else "*"
    table = mod_table(n, op)
    print(f"({sign}) mod {n}: row a, column b, entry (a {sign} b) % {n}")
    print("  " + sign + " | " + " ".join(f"{b}" for b in range(n)))
    print("----+" + "-" * (2 * n))
    for a, row in enumerate(table):
        print(f"  {a} | " + " ".join(str(v) for v in row))


def show_float_sqrt() -> None:
    cases = [(10, "small"), (4503599761588224, "67108865**2 - 1"),
             (9007199254740997 ** 2, "p**2 with p = 9007199254740997")]
    print(f"{'n':>34}  {'int(n**0.5)':>17}  {'math.isqrt(n)':>17}  agree")
    for n, note in cases:
        print(f"{n:>34}  {float_root_bound(n):>17}  {math.isqrt(n):>17}  {float_root_bound(n) == math.isqrt(n)}   ({note})")
    p = 9007199254740997
    bound = float_root_bound(p * p)
    print(f"for n = p*p the float bound is {bound}, which is p - {p - bound}:")
    print(f"a loop over range(2, {bound} + 1) never tries d = p, the only prime factor of n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("divisors", help="test every d from 1 to n and list the divisors")
    p.add_argument("n", type=int, nargs="?", default=12)
    p = sub.add_parser("trace", help="trial-division trace for one number")
    p.add_argument("n", type=int)
    p.add_argument("--method", choices=METHODS, default="odd")
    p = sub.add_parser("experiment", help="count divisions for the three trial-division methods")
    p.add_argument("--limits", type=int, nargs="+", default=[100, 1000, 10000])
    p.add_argument("--numbers", type=int, nargs="+", default=[97, 91, 7919, 1000001, 1000003])
    p = sub.add_parser("sieve-trace", help="Sieve of Eratosthenes, one prime at a time")
    p.add_argument("limit", type=int, nargs="?", default=30)
    p = sub.add_parser("sieve-cost", help="crossing-off steps compared with N ln ln N")
    p.add_argument("--limits", type=int, nargs="+", default=[30, 100, 1000, 10000, 100000, 1000000])
    p = sub.add_parser("factor", help="prime factorization by repeated division, traced")
    p.add_argument("n", type=int, nargs="?", default=360)
    p = sub.add_parser("gcd-trace", help="Euclid's algorithm, traced, checked against math.gcd")
    p.add_argument("a", type=int, nargs="?", default=1071)
    p.add_argument("b", type=int, nargs="?", default=462)
    p = sub.add_parser("euclid-numbers", help="product of the first k primes plus one, factored")
    p.add_argument("k", type=int, nargs="?", default=7)
    p = sub.add_parser("density", help="pi(x) against x / ln x for x = 10, 100, ...")
    p.add_argument("--top-power", type=int, default=7)
    p = sub.add_parser("mod-table", help="addition or multiplication table modulo n")
    p.add_argument("n", type=int)
    p.add_argument("--op", choices=("add", "mul"), default="mul")
    sub.add_parser("float-sqrt", help="where int(n ** 0.5) disagrees with math.isqrt(n)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "divisors":
        show_divisors(args.n)
    elif args.command == "trace":
        show_trace(args.n, args.method)
    elif args.command == "experiment":
        show_experiment(args.limits, args.numbers)
    elif args.command == "sieve-trace":
        show_sieve_trace(args.limit)
    elif args.command == "sieve-cost":
        show_sieve_cost(args.limits)
    elif args.command == "factor":
        show_factor(args.n)
    elif args.command == "gcd-trace":
        show_gcd(args.a, args.b)
    elif args.command == "euclid-numbers":
        show_euclid_numbers(args.k)
    elif args.command == "density":
        show_density(args.top_power)
    elif args.command == "mod-table":
        show_mod_table(args.n, args.op)
    elif args.command == "float-sqrt":
        show_float_sqrt()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
