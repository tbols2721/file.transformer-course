# Provenance: OpenAI Astra and Sol-6.1, ~/file.oai on DGX Spark, 2026-10-03..06.
# Source: prereq/labs/foundations/02_fractions.py
# Source SHA-256: 5a986e54db33276fb95cf34f3a085f694bdaf6ad2ee0eea9e8ef4d71d5563d20
# Integration: see code/prereq/README.md; original retained unchanged.
"""Exact calculator lab for lesson 004.

The final text/float representation examples are optional until lesson 005.
No decimal approximation is needed to solve the fraction exercises.
"""

from fractions import Fraction

half = Fraction(1, 2)
third = Fraction(1, 3)
print("One half plus one third:", half + third)
print("Unassigned proportion:", 1 - (half + third))
print("Three quarters minus one sixth:", Fraction(3, 4) - Fraction(1, 6))
print("How many halves fit in three quarters:", Fraction(3, 4) / half)

remaining = 1 - Fraction(2, 5)
print("Remove another quarter of the ORIGINAL total:", remaining - Fraction(1, 4))
print("Remove another quarter of the REMAINING total:", remaining * Fraction(3, 4))
# Optional representation preview after lesson 005:
print("Exact decimal 2.375 converted from TEXT:", Fraction("2.375"))
print("Exact one tenth:", Fraction(1, 10))
print("Fraction of the stored float 0.1:", Fraction(0.1))

assert half + third == Fraction(5, 6)
assert remaining - Fraction(1, 4) == Fraction(7, 20)
assert remaining * Fraction(3, 4) == Fraction(9, 20)
assert Fraction("2.375") == Fraction(19, 8)
assert Fraction(0.1) != Fraction(1, 10)
print("All included fraction checks passed.")
