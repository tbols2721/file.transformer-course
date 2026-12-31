"""Calculator lab for lessons 001 through 003. Standard library only.

Before running, predict each result on paper. Every expression is deliberately
small enough to check independently. print displays a label and a calculation.
"""

print("Three notebooks plus two notebooks:", 3 + 2)
print("Undo the addition:", 5 - 2)
print("Four pencils at two each plus a three unit notebook:", 4 * 2 + 3)
print("134 records, boxes of 12: complete boxes:", 134 // 12)
print("134 records, boxes of 12: remaining records:", 134 % 12)
print("Check the partition:", 12 * (134 // 12) + 134 % 12)
print("Signed movement, start 3 and move left 5:", 3 + (-5))
print("A negative times a negative:", (-2) * (-3))
print("Without grouping, 2 + 3 * 4:", 2 + 3 * 4)
print("With grouping, (2 + 3) * 4:", (2 + 3) * 4)
print("Signed prediction error, 8 - 11:", 8 - 11)
print("Absolute prediction error:", abs(8 - 11))

# assert checks a claim. If the claim is false it raises AssertionError, which stops this program
# because nothing here catches it. (Python started with -O skips assert statements altogether.)
assert 134 == 12 * (134 // 12) + 134 % 12
assert 0 <= 134 % 12 < 12
assert abs(8 - 11) == 3
print("All included arithmetic checks passed.")
