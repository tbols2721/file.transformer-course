"""Reference worksheet. Attempt exercises/foundations.py before reading.

Each comment explains the arithmetic. Only names, arithmetic expressions, and
Fraction are needed; implementing functions is not required for this worksheet.
"""

from fractions import Fraction

addition = 59 + 68  # 127; 60 + 68 would be 128, so subtract one.
quotient = 211 // 17  # 12 complete groups use 204.
remainder = 211 % 17  # 7 remain; 0 <= 7 < 17.
signed_expression = -6 * (2 - 5) + (-2) ** 2  # 18 + 4 = 22.
fraction_sum = Fraction(5, 12) + Fraction(1, 8)  # 10/24 + 3/24 = 13/24.
remaining_fraction = 1 - (Fraction(2, 7) + Fraction(1, 3))  # 8/21.
pooled_accuracy = Fraction(7 + 45, 10 + 90)  # 52/100 = 13/25.
relative_increase = (Fraction(45, 100) - Fraction(30, 100)) / Fraction(30, 100)
seconds = Fraction(24, 10) * 60  # Minutes cancel, leaving 144 seconds.
raw_bytes = 2000000 * 4  # 8,000,000 bytes; excludes other arrays and overhead.
equation_solution = (26 - 5) / 3  # 7; reversing the equation's operations.
inequality_boundary = 12 / -4  # -3.
inequality_comparison = "<="  # Dividing by negative four reverses >=.
slope = Fraction(10 - 2, 3 - (-1))  # 8/4 = 2.
intercept = 2 - slope * (-1)  # 2 = m*(-1) + b, so b = 4.
prediction = slope * 5 + intercept  # 14.
