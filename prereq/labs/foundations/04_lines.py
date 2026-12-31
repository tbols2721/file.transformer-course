"""Calculator lab for lessons 007 and 008. Exactly two points define this line."""

# Added 2026-12-09: The two points here have different x coordinates. The slope
# formula requires x2 != x1; a vertical line is not a function y of x.

from fractions import Fraction

x1, y1 = 2, 7
x2, y2 = 5, 13
slope = Fraction(y2 - y1, x2 - x1)
intercept = y1 - slope * x1
print("Slope:", slope)
print("Intercept:", intercept)
print("Prediction at x=4:", slope * 4 + intercept)
print("Prediction at x=50, an EXTRAPOLATION:", slope * 50 + intercept)
print("Observed value at x=4:", 12)
print("Signed error at x=4:", slope * 4 + intercept - 12)

assert slope * x1 + intercept == y1
assert slope * x2 + intercept == y2
assert slope * 4 + intercept == 11
print("The line fits the two supplied points exactly.")
print("This does not establish that a measured process follows the line elsewhere.")
