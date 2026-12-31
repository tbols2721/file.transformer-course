"""Calculator lab for lessons 005 and 006. Counts and times are synthetic."""

from fractions import Fraction

group_a = Fraction(9, 10)
group_b = Fraction(30, 100)
pooled = Fraction(9 + 30, 10 + 100)
equal_groups = (group_a + group_b) / 2
print("Pooled record accuracy:", pooled)
print("Equal group accuracy:", equal_groups)
print("Pooled percent, rounded for DISPLAY only:", round(float(pooled * 100), 3))

old_time = 12
new_time = 8
# Added 2026-12-09: Both runs must complete the same positive amount of work
# for the time ratio to give speedup and relative throughput increase below.
print("Time reduction proportion:", Fraction(old_time - new_time, old_time))
print("Speedup:", Fraction(old_time, new_time))
print("Throughput increase proportion:", Fraction(old_time, new_time) - 1)

side = 1000
bytes_per_value = 4
raw_bytes = side ** 2 * bytes_per_value
print("1000 by 1000 matrix raw bytes:", raw_bytes)
print("Raw decimal MB:", Fraction(raw_bytes, 1000000))
print("Raw MiB:", Fraction(raw_bytes, 1024 ** 2))
print("Doubling both dimensions multiplies size by:", Fraction((2 * side) ** 2, side ** 2))

assert pooled == Fraction(39, 110)
assert equal_groups == Fraction(3, 5)
assert raw_bytes == 4000000
assert Fraction(old_time, new_time) - 1 == Fraction(1, 2)
print("All included rate and scale checks passed.")
