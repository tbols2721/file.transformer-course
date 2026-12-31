# 016 Geometry distance and similarity

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each content section is followed by a "Step by step" part that slows it down: how to say each formula aloud, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself, and predict its output before you run it.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

## Prerequisites

Complete lessons 001–015. You need coordinates, ratios, squares, principal roots, and equations. A sketch, a ruler, and squared paper will help; exact arguments must still state their assumptions.

## Learning goals

Use length, area, and volume with consistent units. Explain similarity and scale. Derive the Pythagorean relation and coordinate distance. Describe circles and distinguish a geometric point, a displacement, and a squared distance. Recognize when a numerical distance depends on arbitrary measurement units.

## Shapes and measurements describe different objects

A **point** represents a location. A **line segment** joins two points and has a nonnegative length. A **line** extends indefinitely in both directions; a **ray** starts at one endpoint and extends in one direction. An **angle** measures the turn between two rays sharing a starting point. A full turn is 360 degrees; a straight angle is 180 degrees; a right angle is 90 degrees.

In the flat Euclidean geometry used here, parallel distinct lines never meet and perpendicular lines meet at a right angle. A triangle has three sides. A rectangle has four right angles and opposite sides of equal length. A square is a rectangle with all sides equal. These terms name ideal mathematical objects, while a measured drawing approximates them.

**Perimeter** is boundary length; **area** measures two-dimensional extent. A rectangle with side lengths a and b has area ab: a grid counts a rows or columns of b unit squares when lengths are integers, then subdivision extends the rule to rational lengths. Real lengths follow by approximation. A triangle with base b and perpendicular height h has area bh/2 because two congruent copies form a parallelogram, a quadrilateral whose opposite sides are parallel, which can be cut and rearranged into a rectangle. **Congruent** means same shape and size, possibly after moving, rotating, or reflecting.

The height is perpendicular to the base line, not necessarily a side of the triangle. A rectangle measuring 3 cm by 4 cm has perimeter 14 cm and area 12 cm². Confusing the units often reveals a mistaken formula. A rectangular box has volume abc, measured in cubic units.

### Step by step: objects, their measurements and their units

This section has three ideas: the names of the objects, perimeter and area with their units, and the area of a triangle with its perpendicular height. A **quadrilateral**, used above, is a flat four-sided shape. A **vertex** is a corner point; **vertices** is its plural.

#### Idea 1: the objects and what each one has

**Say it aloud.** "A point is a location. A segment joins two points and has a length. A line goes on without end in both directions. A ray starts at one point and goes on without end in one direction. An angle is the amount of turn between two rays that start at the same point." Say "ninety degrees" or "a right angle" for 90°, "a straight angle" for 180° and "a full turn" for 360°.

**How to think about it.** For each geometric word, ask two questions: *what kind of object is it?* and *what number, if any, can be measured on it?*

| Object | What it is | What you can measure | Unit |
|---|---|---|---|
| point | a location | nothing: it has no size | none |
| segment | the straight path between two points | length | a length unit, such as cm |
| line, ray | a straight path with no end (in two directions, or in one) | no finite length | none |
| angle | a turn between two rays | size of the turn | degrees (radians come in lesson 017) |
| rectangle, triangle | a flat closed shape | perimeter and area | length unit; squared length unit |
| box | a solid shape | volume; surface area (the total area of its faces) | cubed length unit; squared length unit |

The mistake this table prevents is asking for a measurement that the object does not have ("the length of a line") or confusing two measurements of one object ("the size of the rectangle" could mean perimeter or area). What is the lesson NOT saying? It does not say a drawing *is* the object. A drawn line has thickness and a measured side has error. The mathematics is about the ideal object, and the drawing approximates it.

Three words in the lesson's text need a plain statement. **Parallel** lines keep the same separation and never meet. **Perpendicular** lines meet at a right angle. **Congruent** shapes have the same shape and the same size; one can be placed exactly on the other after moving, turning or flipping it.

#### Idea 2: perimeter and area of a rectangle

**Say it aloud.** `P = 2(a + b)`: "P equals two times the quantity a plus b", meaning "the distance around the rectangle is twice the sum of its two side lengths". `A = ab`: "A equals a times b", meaning "the area is the number of unit squares that cover the rectangle: a rows of b squares". Say the units every time: "fourteen centimetres", "twelve square centimetres". "Twelve centimetres squared" is also heard; avoid it when it could be mistaken for a square of side 12 cm, whose area is 144 cm².

**How to think about it.**

1. *What kind of quantity?* Perimeter is a length: you could lay a string along the boundary and then measure the string with a ruler. Area is a count of unit squares: you could tile the inside.
2. *What units?* Length × length gives a squared unit. `cm × cm = cm²`. The unit is computed together with the number.
3. *What is fixed and what varies?* The shape is fixed. The unit you choose can vary, and the number changes with it: 12 cm² is 1,200 mm², because one square centimetre holds `10 × 10 = 100` square millimetres.
4. *What would break the area calculation?* A shape that is not a rectangle, or assigning the wrong unit to the product. Different length units can be multiplied: cm times mm is an area unit, but it is not cm². Convert it before reporting square centimetres.
5. *What is the smallest example?* A 1 cm by 1 cm square: perimeter 4 cm, area 1 cm². The numbers 4 and 1 differ, and so do the units. A perimeter and an area can never be "equal", because they are different kinds of quantity.

**By hand, every step.** Rectangle with sides 3 cm and 4 cm.

1. Perimeter: walk around it. `3 + 4 + 3 + 4`. (Add the four sides in order.)
2. `3 + 4 = 7`; `7 + 3 = 10`; `10 + 4 = 14`. Perimeter 14 cm.
3. Check with the formula: `2 × (3 + 4) = 2 × 7 = 14` cm. (Two sides of each length.)
4. Area: 3 rows, each with 4 unit squares. `4 + 4 + 4 = 12`. (Repeated addition.)
5. As a product: `3 × 4 = 12`, with unit `cm × cm = cm²`. Area 12 cm².
6. Check by a different route: count 4 columns of 3 squares: `3 + 3 + 3 + 3 = 12`. The same.

Sides that are fractions: 3/2 cm by 5/2 cm.

1. Cut every centimetre into 2 equal parts. Each small square has side 1/2 cm.
2. Area of one small square: `(1/2) × (1/2) = 1/4` cm². (Four of them fill one unit square.)
3. The side 3/2 cm holds 3 small sides. The side 5/2 cm holds 5 small sides.
4. Count small squares: `3 × 5 = 15`.
5. Total area: `15 × (1/4) = 15/4` cm².
6. Check with the formula: `(3/2) × (5/2) = 15/4` cm². (Multiply numerators and denominators, lesson 004.)

This is the "subdivision extends the rule to rational lengths" step of the lesson, done once in full.

**Picture.** Look first at the left panel. The twelve light-blue squares are numbered 1 to 12: that count is the area, 12 cm². The thick orange-red outline is the boundary, and its four labelled pieces, 4 cm, 3 cm, 4 cm and 3 cm, add to the perimeter, 14 cm. Both axes show position in centimetres. Then look at the right panel, which belongs to Idea 3. Conclude from the left panel: area and perimeter are measured on different parts of the shape (the inside and the edge) and in different units.

![Left: a rectangle 4 by 3 made of 12 numbered unit squares with a thick outline whose sides are labelled 4 cm and 3 cm. Right: a slanted triangle with base 6 and a dashed perpendicular height 4, joined to a hatched second copy to form a parallelogram.](../../figures/016_area_grid.png)

#### Idea 3: the area of a triangle and the perpendicular height

**Say it aloud.** `A = bh/2`: "A equals b times h, divided by two", meaning "half of base times perpendicular height". Say "perpendicular height", not "the side", for h.

**How to think about it.** Where does the "divided by two" come from? Take a second, congruent copy of the triangle, turn it half a turn, and join the two along one of the two sides other than the chosen base b. The result is a parallelogram with base b and height h; joining along b would put b inside the figure as a diagonal instead. When the horizontal lean is at most b, cut a right-angled corner piece off one end and slide it to the other end to make a rectangle b by h. For a larger lean t, enclose the parallelogram in a rectangle of width b + t and height h. The two empty corner triangles each have base t and height h. Together they make a t by h rectangle, so subtract their combined area: `(b + t)h − th = bh`. For b = 1, h = 4 and t = 5: `6 × 4 − 5 × 4 = 24 − 20 = 4`. The same argument works for a lean to the left by reflecting the picture. The triangle is half of that. What is h? It is the distance between the base line and the opposite corner, measured at a right angle to the base line. It is a side of the triangle only when the triangle has a right angle at the base. In the right panel of the picture above, the dashed height stands *outside* the triangle, because the triangle leans.

**By hand, every step.** Triangle with base 6 and perpendicular height 4.

1. Two congruent copies form a parallelogram with base 6 and height 4.
2. Area of the parallelogram: `6 × 4 = 24`. (Rearranged into a 6 by 4 rectangle.)
3. One triangle is half: `24/2 = 12`.
4. Check by a different route. Use a right triangle (a triangle with one right angle) whose legs (the two sides meeting at that angle) have lengths 6 and 4: it is half of a 6 by 4 rectangle cut along a diagonal (a segment joining opposite corners), so its area is `24/2 = 12` as well. Any triangle with base 6 and height 4 has area 12, whatever its lean.
5. A box 2 by 3 by 4: one layer has `2 × 3 = 6` unit cubes, and there are 4 layers: `6 × 4 = 24` cubic units.
6. Its surface area counts the faces, not the cubes inside. One face of each size has area `2 × 3 = 6`, `2 × 4 = 8` and `3 × 4 = 12` square units. Add: `6 + 8 + 12 = 26`. Each has an equal opposite face, so double: `2 × 26 = 52` square units.

**In Python, line by line.** Plain Python and exact fractions.

<!-- run:016-01 -->
```python
from fractions import Fraction

# A rectangle 3 cm by 4 cm: count unit squares one by one.
a = 3
b = 4
squares = 0
for row in range(a):
    for column in range(b):
        squares = squares + 1
print("unit squares counted:", squares, "  a*b:", a * b)
print("perimeter in cm:", a + b + a + b, "  2*(a+b):", 2 * (a + b))

# Sides 3/2 cm and 5/2 cm: cut each unit of length into halves.
a = Fraction(3, 2)
b = Fraction(5, 2)
small_side = Fraction(1, 2)
small_area = small_side * small_side
small_count = int(a / small_side) * int(b / small_side)
print("small squares:", small_count, " each of area", small_area)
print("area by counting:", small_count * small_area, "  a*b:", a * b)

# Triangle with base 6 and perpendicular height 4; box 2 by 3 by 4.
base = 6
height = 4
print("parallelogram from two triangles:", base * height, "  one triangle:", Fraction(base * height, 2))
print("box volume:", 2 * 3 * 4)
print("box surface area:", 2 * (2 * 3 + 2 * 4 + 3 * 4))
```
<!-- out:016-01 -->
```text
unit squares counted: 12   a*b: 12
perimeter in cm: 14   2*(a+b): 14
small squares: 15  each of area 1/4
area by counting: 15/4   a*b: 15/4
parallelogram from two triangles: 24   one triangle: 12
box volume: 24
box surface area: 52
```

- `from fractions import Fraction` gives exact fractions, as in lesson 004.
- The two nested `for` loops visit every unit square once: for each of the 3 rows, each of the 4 columns. `squares = squares + 1` counts one square per visit. Say: "squares becomes squares plus one". The count 12 equals `a * b`.
- `a + b + a + b` walks around the boundary; `2 * (a + b)` is the formula. Both give 14.
- `small_side * small_side` is the area of one small square, 1/4.
- `int(a / small_side)` is the number of small sides that fit along a: `(3/2)/(1/2) = 3`. `int(...)` turns the exact fraction 3 into the whole number 3.
- `small_count * small_area` is `15 × 1/4 = 15/4`, the same as `a * b`.
- `Fraction(base * height, 2)` is the exact value of `24/2`, which prints as 12.
- `2 * 3 * 4` is the volume of the box, 24 cubic units. The last line adds the three different face areas and doubles the sum: 52 square units of surface area.

**Common mistake.** Multiplying lengths in different units and labelling the result with the wrong area unit.

<!-- run:016-02 -->
```python
# One side is given in centimetres and the other in millimetres.
side_a_cm = 3
side_b_mm = 40

mixed_area = side_a_cm * side_b_mm
print("3 times 40 =", mixed_area, "(this number has the unit cm*mm, not cm^2)")

side_b_cm = side_b_mm / 10          # 10 mm in 1 cm
print("side b in cm:", side_b_cm)
print("area in cm^2:", side_a_cm * side_b_cm)

side_a_mm = side_a_cm * 10
print("area in mm^2:", side_a_mm * side_b_mm)
print("mm^2 per cm^2:", (side_a_mm * side_b_mm) / (side_a_cm * side_b_cm))

# Perimeter and area are different quantities with different units.
print("perimeter in cm:", 2 * (side_a_cm + side_b_cm), "  area in cm^2:", side_a_cm * side_b_cm)
```
<!-- out:016-02 -->
```text
3 times 40 = 120 (this number has the unit cm*mm, not cm^2)
side b in cm: 4.0
area in cm^2: 12.0
area in mm^2: 1200
mm^2 per cm^2: 100.0
perimeter in cm: 14.0   area in cm^2: 12.0
```

The product is 120 cm·mm, a valid area. Since `1 mm = 0.1 cm`, it equals `120 × 0.1 = 12` cm². Writing 120 cm² would be wrong. How to notice: write the unit beside every number and multiply the units as well. To report cm², convert the product as above or convert the second side before multiplying, as the code does. The area is 12 cm², or 1,200 mm², and the ratio of the two numbers is 100, the number of square millimetres in one square centimetre (not 10). The last line prints a perimeter of 14 and an area of 12 side by side: the numbers are close, the units differ, and comparing them means nothing.

**Why a researcher cares.** A unit check is the cheapest test in research, and a shape check on arrays is the same idea in another form (the course's notation reference says "Shape and unit checks catch different mistakes"). Reported numbers such as "tokens per second", "gigabytes of memory" or "loss in nats per token" are measurements with units, and comparing two papers needs the same unit on both sides. Areas appear directly as well: for self-attention over one sequence of n tokens, each attention head has an n by n table of weights, so it has n² entries. Attention between different sequences can give a rectangular table: 2 query positions attending to 3 key positions need `2 × 3 = 6` entries. Here a query position requests information from the key positions. [`code/transformer.py`](../../../code/transformer.py), lines 54–57, keeps these two counts separate as `Tq` and `Tk`. [Chapter 25 of the tutorial](../../../tutorial/25_efficient_attention_and_ssms.md) measures the square table's memory and time costs for self-attention.

## Similarity preserves angles and length ratios

**Similar** figures have the same shape with corresponding lengths multiplied by one positive scale factor s. Scaling both dimensions of a rectangle gives `(sa)(sb)=s²ab`, so areas scale by s². Scaling all three dimensions of a box gives volumes scaling by s³. Doubling a square's side multiplies area by four, not two.

For triangles, equal corresponding angles give similarity; corresponding side lengths then have the same ratio. One way to see the ratio is to enlarge one triangle uniformly until a chosen side matches, after which its matching angles force the third vertex to the same intersection. This uses flat geometry and a nondegenerate triangle, one whose vertices are not on a single line.

For example, a 1.5 m vertical pole casts a 2 m shadow while a nearby vertical object casts an 8 m shadow. Under the model of level ground and parallel light rays, the right triangles are similar. The scale is `8/2=4`, so the object height is `4×1.5=6 m`. A different ground slope or a different light direction breaks that model; the proportion alone does not establish the assumptions.

### Step by step: one scale factor, and what it does to lengths, areas and volumes

**A correction to the text above.** The phrase "after which its matching angles force the third vertex to the same intersection" omits the placement step. After scaling, move and rotate the triangle until the chosen side lies exactly on the corresponding side, with matching endpoints together. If the third vertices lie on opposite sides of that line, reflect the moved triangle across it. These moves preserve lengths and angles, as in the earlier definition of congruence. Now the equal angles at the endpoints send the two remaining sides along the same two rays in both triangles. Their intersection is the common third vertex. The nondegenerate assumption ensures that this intersection lies off the matched side.

**Say it aloud.** "Similar" means "the same shape, with every length multiplied by the same positive number s". s is the **scale factor**. `(sa)(sb) = s²ab`: "s a times s b equals s squared times a b", meaning "scaling both sides by s multiplies the area by s squared". For volumes: "scaling all three sides by s multiplies the volume by s cubed". How NOT to say it: "twice as big". That phrase does not say whether a length, an area or a volume doubled. Say "twice as long" or "four times the area".

**How to think about it.**

1. *What kind of object is s?* A positive number with no unit: it is a ratio of two lengths, new length divided by old length, and the length units cancel.
2. *What is fixed and what varies?* The shape (all angles and all ratios between lengths inside the figure) is fixed. The size varies.
3. *How many length factors does the quantity contain?* A perimeter is a sum of lengths: one factor of s. An area is a length times a length: two factors, s². A volume is three lengths multiplied: s³. Count the length dimensions and that is the power of s.
4. *What would break it?* Scaling only one direction (stretching) generally changes the shape. A 2 by 7 rectangle and a 4 by 7 rectangle are not similar. But a special stretch can give a similar shape after turning it: stretching the 2-side of a 2 by 4 rectangle by 4 gives an 8 by 4 rectangle. Uniformly scaling the original by 2 gives 4 by 8; a quarter-turn gives 8 by 4. So stretching is not itself uniform scaling, but its resulting shape can happen to be similar.
5. *What is the smallest example?* A unit square scaled by 2 becomes a 2 by 2 square made of 4 unit squares.
6. *What is it NOT saying?* That similar triangles have equal sides (that is congruence), or that any two triangles with one equal angle are similar.

**By hand, every step.** Rectangle 2 m by 7 m, scaled by s = 3.

1. New sides: `3 × 2 = 6` m and `3 × 7 = 21` m. (Every length is multiplied by s.)
2. Old perimeter: `2 × (2 + 7) = 2 × 9 = 18` m.
3. New perimeter: `2 × (6 + 21) = 2 × 27 = 54` m.
4. Ratio of perimeters: `54/18 = 3 = s`.
5. Old area: `2 × 7 = 14` m².
6. New area: `6 × 21 = 126` m².
7. Ratio of areas: `126/14 = 9 = s²`.
8. Check by a different route, with symbols: `(sa)(sb) = s·a·s·b` (remove the brackets) `= s·s·a·b` (reorder the multiplication) `= s²ab`. With s=3 and ab=14: `9 × 14 = 126`. It matches.
9. Volume, with a third side 3 m: old `2 × 7 × 3 = 42` m³; new `6 × 21 × 9 = 1134` m³; ratio `1134/42 = 27 = s³`.

The shadow problem, slowed down.

1. *The model.* The sun's rays are parallel, the ground is level, and both objects stand vertically. Each object, its shadow and the ray through its top form a right triangle.
2. *Why the triangles are similar.* Both have a right angle at the ground. Both rays meet the ground at the same angle, because the rays are parallel. Two angles agree, so the third agrees as well (the three angles of a triangle add to 180°). Equal angles give similar triangles.
3. *The scale factor.* Match the shadows, which are corresponding sides: `s = 8/2 = 4`. (New length divided by old length; metres cancel.)
4. *Apply it to the heights.* `4 × 1.5 = 6` m.
5. *Check by a different route.* In similar triangles the ratio height/shadow is the same in both. Pole: `1.5/2 = 3/4`. Object: `6/8 = 3/4`. Equal.
6. *What was assumed.* Level ground, parallel rays, vertical objects. If the object stands on a slope, step 2 fails and the number 6 means nothing.

**Picture.** Look first at the smallest square on the left: side 1, area 1, perimeter 4. Then the middle square, scale 2: it holds 4 copies of the small square, and its perimeter is 8. Then the right square, scale 3: 9 copies, perimeter 12. Both axes are lengths in the same unit. Each square has its own colour and its own pattern (plain, dotted, hatched). Conclude: the perimeter went 4, 8, 12 (times s) while the area went 1, 4, 9 (times s²).

![Three squares of side 1, 2 and 3 drawn side by side, built from 1, 4 and 9 unit squares, each labelled with its area and perimeter.](../../figures/016_scaling.png)

**In Python, line by line.** Exact fractions.

<!-- run:016-03 -->
```python
from fractions import Fraction

a = Fraction(2)
b = Fraction(7)
c = Fraction(3)
print(" s     perimeter  ratio   area   ratio   volume  ratio")
for s in [Fraction(1), Fraction(2), Fraction(3), Fraction(1, 2)]:
    perimeter = 2 * (s * a + s * b)
    area = (s * a) * (s * b)
    volume = (s * a) * (s * b) * (s * c)
    print(f"{str(s):5s} {str(perimeter):10s} {str(perimeter / (2 * (a + b))):7s} "
          f"{str(area):6s} {str(area / (a * b)):7s} {str(volume):7s} {str(volume / (a * b * c))}")

# The shadow problem: similar right triangles.
pole_height = Fraction(3, 2)
pole_shadow = Fraction(2)
object_shadow = Fraction(8)
scale = object_shadow / pole_shadow
object_height = scale * pole_height
print("scale:", scale, "  object height in m:", object_height)
print("height/shadow for the pole:", pole_height / pole_shadow, "  for the object:", object_height / object_shadow)
```
<!-- out:016-03 -->
```text
 s     perimeter  ratio   area   ratio   volume  ratio
1     18         1       14     1       42      1
2     36         2       56     4       336     8
3     54         3       126    9       1134    27
1/2   9          1/2     7/2    1/4     21/4    1/8
scale: 4   object height in m: 6
height/shadow for the pole: 3/4   for the object: 3/4
```

- `a`, `b`, `c` are the sides 2, 7 and 3.
- The loop tries the scale factors 1, 2, 3 and 1/2.
- `perimeter = 2 * (s * a + s * b)`, `area = (s * a) * (s * b)` and `volume = (s * a) * (s * b) * (s * c)` are computed from the scaled sides, not from a formula with s² in it. The ratios are then found by division.
- The `print` uses an f-string (lesson 005) across two lines; `{str(s):5s}` pads the text to 5 characters so that the columns line up.
- Read the three ratio columns in the row s = 3: 3, 9, 27. In the row s = 1/2: 1/2, 1/4, 1/8. A scale factor below 1 shrinks, and it shrinks areas and volumes more strongly than lengths.
- The shadow block computes `scale = 8/2 = 4` and the height `4 × 3/2 = 6`. The last line prints the ratio height/shadow for both triangles: 3/4 and 3/4.

**Common mistake.** Two of them: scaling an area by s instead of s², and keeping a difference where a ratio is kept.

<!-- run:016-04 -->
```python
from fractions import Fraction

side = 5
print("area of the square:", side * side)
print("wrong, 'double the side, double the area':", 2 * (side * side))
print("right, area of the square with side", 2 * side, ":", (2 * side) * (2 * side))
print("ratio of the areas:", Fraction((2 * side) * (2 * side), side * side))

# Shadow problem done with a difference instead of a ratio.
pole_height = Fraction(3, 2)
pole_shadow = Fraction(2)
object_shadow = Fraction(8)
wrong = object_shadow - (pole_shadow - pole_height)
right = (object_shadow / pole_shadow) * pole_height
print("wrong, keeps the difference shadow - height:", wrong)
print("right, keeps the ratio height/shadow:", right)
print("ratio check for the wrong answer:", wrong / object_shadow, "against", pole_height / pole_shadow)
```
<!-- out:016-04 -->
```text
area of the square: 25
wrong, 'double the side, double the area': 50
right, area of the square with side 10 : 100
ratio of the areas: 4
wrong, keeps the difference shadow - height: 15/2
right, keeps the ratio height/shadow: 6
ratio check for the wrong answer: 15/16 against 3/4
```

Doubling the side of a 5 by 5 square does not give area 50. The new square is 10 by 10 with area 100, four times 25. The second half does the shadow problem wrongly: "the pole's shadow is 0.5 m longer than the pole, so the object is 0.5 m shorter than its shadow, 7.5 m". The check line exposes it: 7.5/8 is 15/16, and the pole's ratio is 3/4. Similar figures keep *ratios*, not differences. How to notice: test the claimed rule on a case with an easy answer (a unit square; a pole twice as tall must have a shadow twice as long). The repair: count the length dimensions for the power of s, and compare ratios.

**Why a researcher cares.** The same counting of factors explains how model sizes grow. A weight matrix that maps d numbers to d numbers has `d × d = d²` entries. Doubling d multiplies that count by 4, as doubling a side multiplies an area by 4. The study method of this course opens with exactly that question ("why does doubling a model's dimension more than double some parameter counts?" in [STUDY_METHOD.md](../../references/STUDY_METHOD.md)). Chapter 25 of the tutorial states the costs of one Transformer layer as `2n²d` multiply-adds for self-attention and `12nd²` for the rest, with n the sequence length: at fixed d, doubling n multiplies the first by 4 and the second by 2. In this calculation, doubling the context length means four times the self-attention multiply-adds.

## Derive the right triangle relation

In a right triangle, the two sides meeting at the right angle are **legs**, with lengths a and b. The opposite, longest side is the **hypotenuse**, length c. Arrange four congruent copies inside a square of side a+b, leaving a central square of side c. An acute angle is between zero and 90 degrees. We use the Euclidean fact that a triangle's angles total 180 degrees; thus the acute angles of a right triangle add to 90 degrees; the central corners are therefore right angles.

The outer square's area is `(a+b)²`. The four triangles occupy `4(ab/2)=2ab`; the central square occupies c². Equating the two ways of measuring the area yields:

```text
(a+b)² = 2ab+c²
a²+2ab+b² = 2ab+c²
a²+b² = c².
```

This is the **Pythagorean theorem**. It requires a right angle; applying it to any triangle without checking that condition is an error. Given a=3 and b=4, `c=√25=5`. Choose the nonnegative root because c is a length. Given c=13 and a=5, `b=√(169−25)=12`. A leg longer than the proposed hypotenuse would produce a negative radicand, the quantity under the root, and contradict the geometric assumptions.

To construct the arrangement, label an outer square A, B, C, D counterclockwise starting at its lower-left corner. Each side has length a+b. Place P on AB with AP=a, Q on BC with BQ=a, R on CD with CR=a, and S on DA with DS=a. The other portion of each side has length b. Join P,Q,R,S in order. The four corner regions are the given right triangles; every side of the central quadrilateral is one of their hypotenuses, length c. Its angles are right by the preceding angle argument, so it is a square. The segments partition the outer square into these five regions without gaps or overlaps. Draw the arrangement with unequal a and b and label its lengths.

### Step by step: counting one area in two ways

**Say it aloud.** `a² + b² = c²`: symbol by symbol, "a squared plus b squared equals c squared". By meaning: "in a right triangle, the squares built on the two legs have, together, the same area as the square built on the hypotenuse". `c = √(a² + b²)`: "c equals the square root of the quantity a squared plus b squared". How NOT to say it: "a plus b equals c". The relation is between the squares. For legs 3 and 4 the hypotenuse is 5, not 7. Also do not read `√(a² + b²)` as "root a squared plus root b squared": the root covers the whole sum.

**How to think about it.**

1. *What kind of statement is this?* A theorem: a claim proved under a stated condition. The condition is "the triangle has a right angle". a and b are the lengths of the two sides that meet at the right angle, and c is the length of the side opposite it.
2. *What are the inputs and units?* Three lengths in the same unit. Each term is an area, in that unit squared.
3. *What is the method of proof?* Measure one region in two different ways and set the results equal. The region is a big square of side a+b. Way 1: side times side. Way 2: add up the five pieces that fill it.
4. *Where is the right angle used?* Twice. It makes the triangle's area `ab/2` (the two legs are a base and its perpendicular height). And it makes the corners of the central figure right angles, so that the central figure is a square of area c² and not a non-square rhombus. A **rhombus** has four equal sides; its angles need not be right angles. A square is also a rhombus.
5. *What would break it?* A triangle with no right angle. Sides 2, 3, 4: `4 + 9 = 13`, and `4² = 16`.
6. *What is the smallest example?* Legs 1 and 1: `c² = 2`, so `c = √2 ≈ 1.414`. The answer is not a whole number and not even a fraction (lesson 010 proves that √2 is irrational).

**By hand, every step.** First with numbers: a = 3, b = 4.

1. Side of the outer square: `a + b = 3 + 4 = 7`.
2. Area of the outer square: `7 × 7 = 49`. (Area of a square.)
3. Area of one corner triangle: `(3 × 4)/2 = 12/2 = 6`. (Half of base times perpendicular height; the legs are perpendicular.)
4. Area of the four triangles: `4 × 6 = 24`.
5. Area of the central square: `49 − 24 = 25`. (The five pieces fill the outer square with no gap and no overlap.)
6. The central square has side c, so `c² = 25`.
7. `c = √25 = 5`. (The nonnegative root, because c is a length.)
8. Check by a different route: `a² + b² = 9 + 16 = 25`. The same number as step 5.

Now with symbols, each line of the lesson's derivation justified.

1. `(a + b)² = 2ab + c²`. (Outer area counted as side × side on the left; as four triangles `4 × ab/2 = 2ab` plus the central square on the right.)
2. Expand the left side: `(a + b)² = (a + b)(a + b) = a² + ab + ba + b² = a² + 2ab + b²`. (Distributive law twice; `ab = ba`.)
3. So `a² + 2ab + b² = 2ab + c²`. (Replace the left side of line 1 by its expansion.)
4. Subtract `2ab` from both sides: `a² + b² = c²`. (Subtract the same quantity from both sides.)

Why is the central figure a square? Slowed down:

1. Each of its four sides is the hypotenuse of one corner triangle, and the four triangles are congruent. So all four sides have length c.
2. Four equal sides are not enough: a rhombus has four equal sides as well. The angles must be checked.
3. Look at the point P on the bottom side. Three angles meet there on one side of the straight line AB, and together they make a straight angle, 180°.
4. Two of the three come from triangles APS and BPQ. In APS, the side across from P is AS, of length b. In BPQ, the side across from P is BQ, of length a. Thus the two angles at P match the two acute angles of one right triangle. They are equal when a = b: each is `(180° − 90°)/2 = 45°`. They need not be different for the proof to work.
5. The two acute angles of a right triangle add to 90°. (The three angles add to 180°, and the right angle takes 90°. **This is the Euclidean fact the lesson names, and it is where flat geometry is used.**)
6. So the third angle at P, the corner of the central figure, is `180° − 90° = 90°`.
7. The same argument holds at Q, R and S. Four equal sides and four right angles: a square.

The missing leg: c = 13, a = 5.

1. `a² + b² = c²` gives `b² = c² − a²`. (Subtract a² from both sides.)
2. `b² = 169 − 25 = 144`.
3. `b = √144 = 12`. (Nonnegative root.)
4. Check: `5² + 12² = 25 + 144 = 169 = 13²`.

**Picture.** Look first at the outer square with corners A, B, C, D: its side is `3 + 4 = 7`, so its area is 49. Then find the four dotted light-blue triangles in the corners; each is marked with its area, 6. Then the orange square in the middle with corners P, Q, R, S: each of its sides is a hypotenuse, c = 5, and its area is 25. Both axes are positions in the same unit. Conclude: `49 = 24 + 25`, which is `(a+b)² = 2ab + c²` with the numbers put in. Follow the bottom side from A to B: A to P is a = 3 and P to B is b = 4, exactly as the construction in the lesson says.

![A square of side 7 with corners A, B, C, D containing four dotted right triangles in its corners, each of area 6, and a tilted orange central square P Q R S of side 5 and area 25.](../../figures/016_pythagoras_square.png)

**In Python, line by line.** Plain Python with the standard `math` module.

<!-- run:016-05 -->
```python
import math

a = 3
b = 4
outer = (a + b) ** 2
triangles = 4 * (a * b) // 2
centre = outer - triangles
print("outer square:", outer)
print("four triangles:", triangles)
print("central square, c^2:", centre, "  a^2 + b^2:", a**2 + b**2)
print("c:", math.isqrt(centre))

checked = 0
for a in range(1, 21):
    for b in range(1, 21):
        assert (a + b) ** 2 - 4 * (a * b) // 2 == a**2 + b**2
        checked = checked + 1
print("pairs (a, b) where the area count gives a^2 + b^2:", checked)

# A missing leg, and a hypotenuse that is not a whole number.
c = 13
a = 5
print("b^2 =", c**2 - a**2, "  b =", math.isqrt(c**2 - a**2))
print("legs 1 and 1: c^2 =", 1**2 + 1**2, "  c =", math.sqrt(2))
print("c squared again, in floats:", math.sqrt(2) ** 2)
```
<!-- out:016-05 -->
```text
outer square: 49
four triangles: 24
central square, c^2: 25   a^2 + b^2: 25
c: 5
pairs (a, b) where the area count gives a^2 + b^2: 400
b^2 = 144   b = 12
legs 1 and 1: c^2 = 2   c = 1.4142135623730951
c squared again, in floats: 2.0000000000000004
```

- `outer = (a + b) ** 2` is 49. `**` is the power operator.
- `triangles = 4 * (a * b) // 2` is `4 × 12 // 2 = 48 // 2 = 24`. `//` is integer division, exact here because 48 is even.
- `centre = outer - triangles` is 25, and `a**2 + b**2` is 25 as well.
- `math.isqrt(centre)` is the **integer square root**. The documentation describes it as "the floor of the exact square root of n". For a perfect square such as 25 it returns the exact whole root, 5, as an integer.
- The nested loops repeat the area count for every pair of whole numbers from 1 to 20: 400 pairs, with no failed `assert`. This is a test of the algebra in 400 cases. The proof above covers all positive lengths.
- `c**2 - a**2` is 144 and its integer root is 12: the missing leg.
- `math.sqrt(2)` returns a float, `1.4142135623730951`. A float keeps about 16 significant digits, so this is a rounded value of √2.
- Squaring it gives `2.0000000000000004`, not 2. The rounding of the root shows up when it is squared.

**Common mistake.** Three of them in one run.

<!-- run:016-06 -->
```python
import math

# A triangle with sides 2, 3, 4 has no right angle.
print("2^2 + 3^2 =", 2**2 + 3**2, "  4^2 =", 4**2, "  equal?", 2**2 + 3**2 == 4**2)

# The square root does not split over a sum.
print("sqrt(9 + 16) =", math.sqrt(9 + 16), "  sqrt(9) + sqrt(16) =", math.sqrt(9) + math.sqrt(16))

# A "leg" of 13 with a "hypotenuse" of 5.
c = 5
a = 13
print("radicand c^2 - a^2 =", c**2 - a**2)
try:
    print(math.sqrt(c**2 - a**2))
except ValueError as e:
    print(type(e).__name__, "-", e)
```
<!-- out:016-06 -->
```text
2^2 + 3^2 = 13   4^2 = 16   equal? False
sqrt(9 + 16) = 5.0   sqrt(9) + sqrt(16) = 7.0
radicand c^2 - a^2 = -144
ValueError - math domain error
```

- *Using the theorem on a triangle with no right angle.* For sides 2, 3, 4 the comparison prints `False`: `13 ≠ 16`. The theorem says nothing about this triangle.
- *Splitting the root over the sum.* `√(9 + 16) = 5.0` and `√9 + √16 = 7.0`. The square root of a sum is not the sum of the square roots (lesson 006 says the same).
- *Swapping a leg and the hypotenuse.* With "hypotenuse" 5 and "leg" 13 the radicand (the number under the root) is −144, and `math.sqrt` raises `ValueError` with the message `math domain error`. The **domain** of a function is its set of allowed inputs; the real square root allows only nonnegative inputs. The snippet catches the error with `try:` … `except ValueError as e:` and prints its name and message.

How to notice: before using the theorem, point to the right angle and to the side opposite it. The hypotenuse must be the longest side. The repair for an impossible radicand is to recheck which side is which, never to drop the minus sign.

**Why a researcher cares.** The length of a list of numbers `[v_1, …, v_d]` is defined as `√(v_1² + … + v_d²)`: this theorem applied d − 1 times. [Chapter 2 of the tutorial](../../../tutorial/02_math_from_zero.md) (the part "Length and cosine similarity") introduces the length of a vector with the words "Pythagoras in many dimensions". Gradient clipping uses it on every training step: [chapter 18 of the tutorial](../../../tutorial/18_optimization_deep_dive.md), section 18.6, describes `clip_grad_norm_` as computing the square root of the sum of all squared gradient entries, and [`code/13_interpretability.py`](../../../code/13_interpretability.py) calls it at line 389. The float effect in the last line of the first snippet matters as well: a "unit-length" vector computed in floats has length 1 only up to rounding, so tests on norms use a tolerance.

## Coordinate distance comes from perpendicular components

For points `P=(x₁,y₁)` and `Q=(x₂,y₂)` in perpendicular axes with the same unit scale, horizontal and vertical differences form right-triangle legs. Let `Δx=x₂−x₁`, `Δy=y₂−y₁`. Delta means “change in.” The differences can be negative, while leg lengths are their absolute values. Squaring removes their signs:

```text
d(P,Q) = √[(x₂−x₁)²+(y₂−y₁)²].
```

For P=(−1,2), Q=(2,6), the displacement is `(3,4)` and the distance is five. Swapping P and Q negates the displacement but leaves distance unchanged. The midpoint is `((x₁+x₂)/2,(y₁+y₂)/2)`, here `(1/2,4)`. Subtracting the midpoint from either endpoint gives opposite displacements, each half the full one.

A **displacement** records a directed change; a **distance** is an unsigned size. Later vectors generalize displacement beyond physical locations. In three perpendicular coordinates, applying the theorem twice yields `√(Δx²+Δy²+Δz²)`. For displacement `(2,3,6)`, distance is seven because `4+9+36=49`.

The **squared distance** is the expression inside the root. It preserves comparisons of nonnegative distances: the closer of two candidates also has smaller squared distance. But it has squared units and is not itself a distance in the usual geometric sense. On the line, squared separation from 0 to 2 is four, exceeding the sum of squared separations from 0 to 1 and 1 to 2, which is two. Ordinary distances obey the triangle inequality `d(P,R)≤d(P,Q)+d(Q,R)`; squared distances can violate it.

### Step by step: from two points to a displacement, a distance and a squared distance

This section has four ideas: the displacement between two points, the distance formula, the midpoint, and the squared distance with the triangle inequality.

**A correction to the text above.** The statement that the differences "form right-triangle legs" assumes both differences are nonzero. If Δx = 0, the points lie on one vertical line and their distance is `|Δy|`; the formula still gives `√(0² + Δy²) = |Δy|`. If Δy = 0, it gives `|Δx|`. If both are zero, it gives 0. For (2, 1) and (2, 6), it gives `√(0² + 5²) = 5`. These cases use a segment or a single point, with no triangle.

#### Idea 1: displacement

**Say it aloud.** `Δx = x₂ − x₁`: "delta x equals x two minus x one", meaning "the change in x, final minus initial". Δ is the Greek capital letter delta. `Δx` is one symbol, "delta x"; it is not "delta times x". The subscripts in `x₁` and `x₂` are labels for "the x of the first point" and "the x of the second point", as in lesson 015.

**How to think about it.**

1. *What kind of object is a displacement?* An ordered pair of signed numbers `(Δx, Δy)`: how far to move horizontally and how far vertically to get from P to Q. It has a direction. A point is a location; a displacement is a move. Both are written as a pair in parentheses, so say which one you mean.
2. *What order?* Always final minus initial. From P to Q: Q's coordinate minus P's coordinate.
3. *What would break it?* Subtracting in different orders for x and y, or subtracting a y from an x.
4. *What is the smallest example?* From (0, 0) to (3, 4): displacement (3, 4).

**By hand, every step.** P = (−1, 2), Q = (2, 6).

1. `Δx = x₂ − x₁ = 2 − (−1)`. (Substitute; keep the brackets around the negative number.)
2. `2 − (−1) = 2 + 1 = 3`. (Subtracting a negative number is adding its opposite, lesson 003.)
3. `Δy = y₂ − y₁ = 6 − 2 = 4`.
4. Displacement from P to Q: (3, 4). "Three right, four up."
5. The other direction, from Q to P: `Δx = −1 − 2 = −3`, `Δy = 2 − 6 = −4`. Displacement (−3, −4). "Three left, four down."
6. Check: the two displacements are opposites, `(3, 4)` and `(−3, −4)`. Going there and back returns to the start: `3 + (−3) = 0` and `4 + (−4) = 0`.

#### Idea 2: the distance formula

**Say it aloud.** `d(P,Q) = √[(x₂−x₁)² + (y₂−y₁)²]`: symbol by symbol, "d of P and Q equals the square root of the sum of two squares: the quantity x two minus x one squared, and the quantity y two minus y one squared". By meaning: "square both coordinate changes, add their squares, and take the nonnegative root". Short form: "the square root of the quantity delta x squared plus delta y squared". The root covers the whole sum.

**How to think about it.**

1. *What kind of object is the distance?* One nonnegative number with a length unit. It has no direction.
2. *Why is there a right triangle?* The horizontal move and the vertical move are perpendicular, because the axes are perpendicular. When both moves are nonzero, the straight segment from P to Q closes the triangle. The zero cases were handled above.
3. *What does squaring do?* A leg's length is `|Δx|`, the absolute value, and `|Δx|² = (Δx)²` because a negative number times itself is positive. So the signs can be ignored once the differences are squared.
4. *What does the formula assume?* Perpendicular axes with the same unit on both. If one axis is in metres and the other in seconds, the formula still produces a number, and that number is not a geometric length (see the section on units).
5. *What is it NOT?* It is not `|Δx| + |Δy|`. That sum is the length of the path along the two legs, 7 here, which is longer than the straight path, 5.

**By hand, every step.**

1. `(Δx)² = 3² = 9`.
2. `(Δy)² = 4² = 16`.
3. Add: `9 + 16 = 25`. (This number is the squared distance.)
4. Root: `√25 = 5`. Distance 5.
5. Check with the reversed displacement: `(−3)² + (−4)² = 9 + 16 = 25`, root 5. The distance from Q to P equals the distance from P to Q.
6. Three coordinates, displacement (2, 3, 6). First the floor: the diagonal across the floor has squared length `2² + 3² = 4 + 9 = 13`. We use a fact from solid geometry: a line perpendicular to two intersecting lines in a plane, at their intersection, is perpendicular to every line in that plane through that point. At the end of the floor move, draw lines parallel to the x- and y-axes. The vertical direction is perpendicular to both, so it is perpendicular to the floor diagonal through that point. Use the theorem again: `13 + 6² = 13 + 36 = 49`. Root: 7. (The theorem applied twice. The floor diagonal itself is `√13`, and its square is all that is needed.) This additional geometric fact is Euclid XI.4, listed in Sources; the two-dimensional Pythagorean theorem alone does not supply it.

#### Idea 3: the midpoint

**Say it aloud.** `M = ((x₁+x₂)/2, (y₁+y₂)/2)`: "M equals the pair: x one plus x two, all over two; y one plus y two, all over two". By meaning: "average the x-coordinates and average the y-coordinates".

**By hand, every step.**

1. x-coordinate: `(−1 + 2)/2 = 1/2`.
2. y-coordinate: `(2 + 6)/2 = 8/2 = 4`.
3. Midpoint: (1/2, 4).
4. Check: the displacement from the midpoint to Q is `(2 − 1/2, 6 − 4) = (3/2, 2)`, which is half of (3, 4). The displacement from the midpoint to P is `(−1 − 1/2, 2 − 4) = (−3/2, −2)`, the opposite. Equal sizes, opposite directions: the point is in the middle.

**Picture.** Look first at the two black dots, P = (−1, 2) and Q = (2, 6). Then follow the dashed blue segment to the right: that is Δx = 3. Then the dotted green segment up: Δy = 4. The small square at the corner marks the right angle. The solid orange-red arrow from P to Q is the displacement, and its length is the distance, 5. The grey square marker on the arrow is the midpoint (1/2, 4). The axes are x and y with the same unit, and the picture is drawn with equal scales so that the right angle looks right. Conclude: the distance formula is the Pythagorean theorem read off this triangle.

![Points P at minus 1, 2 and Q at 2, 6 on a grid, a dashed horizontal leg of length 3, a dotted vertical leg of length 4, an arrow from P to Q of length 5, and the midpoint at one half, 4.](../../figures/016_distance_triangle.png)

**Moving picture.** [Distance and scale factor](../../viz/pages/016_distance_and_scale_factor.html) It joins P = (−1, 2) to Q = (2, 6) with legs 3 and 4 and straight distance 5. The area construction gives 49 − 24 = 25; scaling the 2 m by 7 m rectangle by s = 3 gives area 126 m². Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, coordinate and scale-factor sliders, a draggable point Q, 2 questions to answer before you look, and a Python program that prints the same numbers. By hand first, compute the squared distance 3² + 4² and the area left after removing four triangles of area 6 from the square of area 49.

**In Python, line by line.** Plain Python with `math` and `Fraction`.

<!-- run:016-07 -->
```python
import math
from fractions import Fraction

p = (-1, 2)
q = (2, 6)
dx = q[0] - p[0]
dy = q[1] - p[1]
print("displacement from P to Q:", (dx, dy))
print("squared distance:", dx**2 + dy**2)
print("distance:", math.sqrt(dx**2 + dy**2))

dx_back = p[0] - q[0]
dy_back = p[1] - q[1]
print("displacement from Q to P:", (dx_back, dy_back))
print("distance:", math.sqrt(dx_back**2 + dy_back**2))

m = (Fraction(p[0] + q[0], 2), Fraction(p[1] + q[1], 2))
print("midpoint:", (str(m[0]), str(m[1])))
print("P minus midpoint:", (str(p[0] - m[0]), str(p[1] - m[1])))
print("Q minus midpoint:", (str(q[0] - m[0]), str(q[1] - m[1])))


def distance(u, v):
    """Distance between two points with any number of coordinates."""
    total = 0
    for i in range(len(u)):
        total = total + (v[i] - u[i]) ** 2
    return math.sqrt(total)


print("our function, 2 coordinates:", distance(p, q), "  math.dist:", math.dist(p, q))
print("our function, 3 coordinates:", distance((0, 0, 0), (2, 3, 6)), "  math.dist:", math.dist((0, 0, 0), (2, 3, 6)))
print("floor diagonal squared:", 2**2 + 3**2, "  then add 6^2:", 2**2 + 3**2 + 6**2)
```
<!-- out:016-07 -->
```text
displacement from P to Q: (3, 4)
squared distance: 25
distance: 5.0
displacement from Q to P: (-3, -4)
distance: 5.0
midpoint: ('1/2', '4')
P minus midpoint: ('-3/2', '-2')
Q minus midpoint: ('3/2', '2')
our function, 2 coordinates: 5.0   math.dist: 5.0
our function, 3 coordinates: 7.0   math.dist: 7.0
floor diagonal squared: 13   then add 6^2: 49
```

- `p = (-1, 2)` binds `p` to a **tuple**, a fixed ordered group of values (lessons 007 and 013 used tuples). `p[0]` is its first item, −1, and `p[1]` its second, 2. Say "p at zero".
- `dx = q[0] - p[0]` is `2 − (−1) = 3`: final minus initial. `dy = q[1] - p[1]` is 4.
- `dx**2 + dy**2` is the squared distance, 25, an exact integer. `math.sqrt(...)` returns the float 5.0.
- The next block computes the displacement in the other direction, (−3, −4), and the same distance.
- `Fraction(p[0] + q[0], 2)` is the exact average of the x-coordinates, 1/2. The midpoint prints as `('1/2', '4')` because `str(...)` was applied to each fraction for readable output.
- The two lines after it subtract the midpoint from each endpoint: (−3/2, −2) and (3/2, 2), opposite displacements.
- `def distance(u, v):` defines a function (a named block of code with inputs; `return` hands back the result). Its loop runs over the index `i` of each coordinate, adds the squared difference to `total`, and returns the root. `len(u)` is the number of coordinates, so the same function serves 2, 3 or 1,000 coordinates.
- `math.dist(p, q)` is the standard-library function for the same thing. The documentation calls it "the Euclidean distance between two points p and q". Both give 5.0 and, for the displacement (2, 3, 6), 7.0.
- The last line prints the two-stage calculation: 13 for the floor, then 49.

**Common mistake.** Four ways to get a wrong distance, all run here.

<!-- run:016-09 -->
```python
import math

p = (2, 6)
q = (-1, 2)
dx = q[0] - p[0]
dy = q[1] - p[1]
print("dx, dy:", dx, dy)

print("right, sqrt(dx^2 + dy^2):", math.sqrt(dx**2 + dy**2))
print("wrong, |dx| + |dy|:", abs(dx) + abs(dy))

# Typing the number instead of the name: the minus sign is applied after the power.
print("-3**2 =", -3**2)
print("(-3)**2 =", (-3)**2)
print("with the name: dx**2 =", dx**2)
print("wrong 'squared distance' from typed numbers:", -3**2 + -4**2)

# Mixing the two points' coordinates.
print("wrong, subtracts a y from an x:", math.sqrt((q[0] - p[1])**2 + (q[1] - p[0])**2))
```
<!-- out:016-09 -->
```text
dx, dy: -3 -4
right, sqrt(dx^2 + dy^2): 5.0
wrong, |dx| + |dy|: 7
-3**2 = -9
(-3)**2 = 9
with the name: dx**2 = 9
wrong 'squared distance' from typed numbers: -25
wrong, subtracts a y from an x: 7.0
```

- `abs(dx) + abs(dy)` gives 7: the length of the path along the legs, not the straight distance.
- `-3**2` is −9 in Python. The Python reference says: "The power operator binds more tightly than unary operators on its left". **Unary** means acting on one input: the minus in `-3` negates one number, unlike the subtraction in `5 - 3`, which has two inputs. So `-3**2` means `-(3**2)`. With brackets, `(-3)**2` is 9. When the value is held in a name, `dx**2` is 9, because the name already stands for the whole number −3.
- The typed version `-3**2 + -4**2` gives −25, a negative "squared distance". A squared distance can never be negative; that sign is the alarm.
- The last line subtracts a y-coordinate from an x-coordinate. It runs without an error and prints 7.0.

How to notice: a negative number under a root, a distance larger than `|Δx| + |Δy|`, or a distance smaller than the larger of `|Δx|` and `|Δy|` are all impossible. Here the true distance 5 lies between 4 and 7, as it must. The repair: compute `dx` and `dy` into names first, then square the names.

#### Idea 4: squared distance and the triangle inequality

**Say it aloud.** `d(P,R) ≤ d(P,Q) + d(Q,R)`: "d of P and R is less than or equal to d of P and Q plus d of Q and R". By meaning: "going directly is never longer than going through a third point". This is the **triangle inequality**.

**How to think about it.** The squared distance is the number before the root is taken. Ask what it keeps and what it loses.

- *It keeps order.* For nonnegative numbers, `u < v` exactly when `u² < v²`. So the nearest candidate by distance is the nearest by squared distance.
- *It loses the unit.* Its unit is length squared. It is not a length.
- *It loses the triangle inequality.* Squaring grows large numbers more than small ones, so one long move costs more than two short moves of the same total length.

**By hand, every step.** Points 0, 1 and 2 on a line.

1. Distances: `d(0,2) = 2`, `d(0,1) = 1`, `d(1,2) = 1`.
2. Triangle inequality: `2 ≤ 1 + 1`. True (with equality, because 1 lies on the direct path).
3. Squared distances: `2² = 4`, `1² = 1`, `1² = 1`.
4. The same inequality with squares: `4 ≤ 1 + 1 = 2`. False.
5. So squared distance violates the triangle inequality: one counterexample is enough.

**In Python, line by line.**

<!-- run:016-08 -->
```python
import math

# Three points on a line: 0, 1 and 2.
d_02 = abs(2 - 0)
d_01 = abs(1 - 0)
d_12 = abs(2 - 1)
print("distance:         d(0,2) =", d_02, "  d(0,1) + d(1,2) =", d_01 + d_12, "  inequality holds:", d_02 <= d_01 + d_12)
print("squared distance: s(0,2) =", d_02**2, "  s(0,1) + s(1,2) =", d_01**2 + d_12**2, "  inequality holds:", d_02**2 <= d_01**2 + d_12**2)

# Squared distance still ranks candidates in the same order as distance.
query = (0, 0)
candidates = [(3, 4), (1, 1), (0, 6), (-2, 2)]
with_squared = []
with_distance = []
for c in candidates:
    squared = (c[0] - query[0]) ** 2 + (c[1] - query[1]) ** 2
    with_squared.append((squared, c))
    with_distance.append((math.sqrt(squared), c))
with_squared.sort()
with_distance.sort()
for i in range(len(candidates)):
    print("rank", i + 1, " by squared distance:", with_squared[i], "  by distance:", (round(with_distance[i][0], 4), with_distance[i][1]))
order_a = [pair[1] for pair in with_squared]
order_b = [pair[1] for pair in with_distance]
print("same order:", order_a == order_b)
```
<!-- out:016-08 -->
```text
distance:         d(0,2) = 2   d(0,1) + d(1,2) = 2   inequality holds: True
squared distance: s(0,2) = 4   s(0,1) + s(1,2) = 2   inequality holds: False
rank 1  by squared distance: (2, (1, 1))   by distance: (1.4142, (1, 1))
rank 2  by squared distance: (8, (-2, 2))   by distance: (2.8284, (-2, 2))
rank 3  by squared distance: (25, (3, 4))   by distance: (5.0, (3, 4))
rank 4  by squared distance: (36, (0, 6))   by distance: (6.0, (0, 6))
same order: True
```

- The first two prints are the hand calculation: the inequality holds for distances (`True`) and fails for squared distances (`False`).
- The loop builds two lists of pairs. Each pair is `(value, point)`: the squared distance with its point, and the distance with its point.
- `.sort()` puts a list in increasing order. Pairs are compared by their first item; ties are broken by their second item, here the point coordinates. Those coordinate pairs are compared first by x, then by y on a tie. For example, `[(2, (1, 1)), (2, (1, -1))]` sorts to `[(2, (1, -1)), (2, (1, 1))]`. This differs from Problem 5, which keeps the first point encountered in a distance tie.
- The four `rank` lines show the same point in each rank under both orderings: (1, 1), (−2, 2), (3, 4), (0, 6).
- `[pair[1] for pair in with_squared]` builds the list of points in that order (a list comprehension: "the second item of each pair"). The two orders are equal: `True`.

**Why a researcher cares.** Nearest-neighbour search, clustering and retrieval compare distances between lists of numbers far more often than they report a distance, so real code skips the square root and compares squared distances. The mean squared error of lesson 013 is a squared distance between predictions and targets divided by a count. The price is the one shown above: squared error punishes one large miss more than several small misses of the same total, which is why a single very wrong example can dominate a loss. [Classical ML foundations](../../../tutorial/00_classical_ml_foundations.md), item 11, defines the nearest-neighbour method in these terms, and its item on least squares describes fitting as finding "the closest permitted prediction vector in squared Euclidean distance".

## A circle is a set of equally distant points

A **circle** of center `(h,k)` and radius r>0 consists of points at distance r from the center:

```text
(x−h)²+(y−k)²=r².
```

Its **disk** includes the interior and boundary, described by `≤r²`. The radius-zero case is the single center point; state that degeneration if allowed. For center `(2,−1)` and radius five, `(5,3)` lies on the circle because `3²+4²=25`. The center lies in its disk but not on its positive-radius circle.

Completing the square can recover the geometry from an expanded equation:

```text
x²+y²−4x+2y−20=0
(x−2)²−4+(y+1)²−1−20=0
(x−2)²+(y+1)²=25.
```

The circle formula relates two variables and usually is not the graph of one function y=f(x) over the full circle: for many x values there are two y values. Algebraic relations and single-valued functions are different concepts.

### Step by step: an equation that describes a set of points

**Say it aloud.** `(x−h)² + (y−k)² = r²`: symbol by symbol, "the quantity x minus h, squared, plus the quantity y minus k, squared, equals r squared". By meaning: "the squared distance from the point (x, y) to the centre (h, k) equals the radius squared". Read the whole thing as a description: "the set of all points whose distance from the centre is r". With `≤` in place of `=`: "the closed disk: all points at distance at most r". How NOT to say it: "the circle equals r squared". The equation is a test that each point passes or fails.

**How to think about it.**

1. *What kind of object is a circle?* A set of points (lesson 009). The equation is the membership test: put a point's coordinates in; if the two sides are equal, the point is in the set.
2. *What is fixed and what varies?* h, k and r are fixed numbers that select one circle. x and y vary over all points of the plane.
3. *Where does the equation come from?* From the distance formula: "distance from (x, y) to (h, k) equals r" is `√[(x−h)² + (y−k)²] = r`. Both sides are nonnegative, so squaring both sides gives an equation with exactly the same solutions.
4. *Watch the signs.* The centre of `(x−2)² + (y+1)² = 25` is (2, −1), because `y + 1 = y − (−1)`. The centre's coordinates are the values that make each bracket zero.
5. *What is the difference between circle and disk?* The circle is the boundary only. The disk is the boundary and everything inside. The centre is in the disk and is not on the circle (when r > 0).
6. *What is it NOT?* It is not the graph of a function y = f(x). A function gives one output for each input (lesson 008). For most x between the left and right edges, two different y values pass the test.

**By hand, every step.** Circle with centre (2, −1) and radius 5. Is (5, 3) on it?

1. `x − h = 5 − 2 = 3`.
2. `y − k = 3 − (−1) = 3 + 1 = 4`. (Subtracting a negative.)
3. Squares: `3² = 9` and `4² = 16`.
4. Left side: `9 + 16 = 25`.
5. Right side: `r² = 5² = 25`.
6. `25 = 25`: the point is on the circle.
7. The centre (2, −1): left side `0² + 0² = 0`. `0 < 25`, so it is inside the disk; `0 ≠ 25`, so it is not on the circle.
8. Which y go with x = 5? `(5−2)² + (y+1)² = 25` gives `9 + (y+1)² = 25`, so `(y+1)² = 16`. (Subtract 9 from both sides.) Then `y + 1 = 4` or `y + 1 = −4`. (Both 4 and −4 have square 16.) So `y = 3` or `y = −5`: two points, (5, 3) and (5, −5).

Completing the square, with every step. Start from `x² + y² − 4x + 2y − 20 = 0`.

1. Group the x terms and the y terms: `(x² − 4x) + (y² + 2y) − 20 = 0`. (Reorder the addition.)
2. For x: half of the coefficient −4 is −2, and `(−2)² = 4`. So `x² − 4x = (x − 2)² − 4`. Check: `(x−2)² = x² − 4x + 4`, and subtracting 4 leaves `x² − 4x`. (Completing the square, lesson 013.)
3. For y: half of the coefficient 2 is 1, and `1² = 1`. So `y² + 2y = (y + 1)² − 1`. Check: `(y+1)² = y² + 2y + 1`, and subtracting 1 leaves `y² + 2y`.
4. Substitute both: `(x−2)² − 4 + (y+1)² − 1 − 20 = 0`.
5. Collect the constants: `−4 − 1 − 20 = −25`. So `(x−2)² + (y+1)² − 25 = 0`.
6. Add 25 to both sides: `(x−2)² + (y+1)² = 25`.
7. Read the geometry: centre (2, −1), radius `√25 = 5`.
8. Check by a different route: the point (5, 3) is on this circle (shown above). Put it into the original expanded equation: `25 + 9 − 20 + 6 − 20 = 0`. It passes the original test as well.

For original exercise 4, the missing intermediate constants work the same way:

1. `x² + 6x = (x + 3)² − 9`, since expanding the square adds 9.
2. `y² − 8y = (y − 4)² − 16`, since expanding this square adds 16.
3. Substitute into `x² + y² + 6x − 8y = 0`: `(x + 3)² − 9 + (y − 4)² − 16 = 0`.
4. Add 9 and 16 to both sides: `(x + 3)² + (y − 4)² = 25`. The centre is (−3, 4) and the radius is 5.

**Picture.** Look first at the black plus-shaped marker: the centre (2, −1). The blue curve is the circle, and the light-blue shading is the inside of the disk. The grey segment from the centre to (5, 3) is one radius, length 5, with its dotted legs 3 and 4: the right triangle of the calculation above. Then look at the dashed green vertical line x = 5: it meets the circle at two green round markers, (5, 3) and (5, −5). The orange square at (0, 0) is inside; the orange-red cross at (6, 3) is outside. Each kind of point has its own marker shape as well as its own colour. Both axes use the same unit. Conclude: one x, two y values, so the circle is a relation between x and y and not a function of x.

![A circle of radius 5 centred at 2, minus 1 with a shaded interior, a radius drawn to the point 5, 3 with legs 3 and 4, a dashed vertical line at x equals 5 meeting the circle at 5, 3 and 5, minus 5, a point inside at the origin and a point outside at 6, 3.](../../figures/016_circle.png)

**In Python, line by line.** The membership comparisons use whole numbers and are exact. The final circle slice uses `math.sqrt`, which returns a float.

<!-- run:016-10 -->
```python
import math

h, k, r = 2, -1, 5


def where(x, y):
    """Say whether (x, y) is inside, on or outside the circle with centre (h, k) and radius r."""
    left = (x - h) ** 2 + (y - k) ** 2
    if left < r**2:
        return "inside"
    if left == r**2:
        return "on"
    return "outside"


for point in [(5, 3), (2, -1), (2, 4), (7, -1), (6, 3), (-3, -1), (0, 0)]:
    x, y = point
    print(point, " (x-h)^2 + (y-k)^2 =", (x - h) ** 2 + (y - k) ** 2, " r^2 =", r**2, " ->", where(x, y))

# The expanded equation x^2 + y^2 - 4x + 2y - 20 = 0 describes the same set.
for point in [(5, 3), (2, 4), (-3, -1), (0, 0)]:
    x, y = point
    print(point, " expanded form gives", x**2 + y**2 - 4 * x + 2 * y - 20)

# Two y values for one x: solve (y + 1)^2 = 25 - (x - 2)^2 at x = 5.
x = 5
rest = r**2 - (x - h) ** 2
if rest < 0:
    print("at x =", x, ": no real y")
else:
    dy = math.sqrt(rest)
    print("at x =", x, ": (y + 1)^2 =", rest, " so y =", k + dy, "or y =", k - dy)
```
<!-- out:016-10 -->
```text
(5, 3)  (x-h)^2 + (y-k)^2 = 25  r^2 = 25  -> on
(2, -1)  (x-h)^2 + (y-k)^2 = 0  r^2 = 25  -> inside
(2, 4)  (x-h)^2 + (y-k)^2 = 25  r^2 = 25  -> on
(7, -1)  (x-h)^2 + (y-k)^2 = 25  r^2 = 25  -> on
(6, 3)  (x-h)^2 + (y-k)^2 = 32  r^2 = 25  -> outside
(-3, -1)  (x-h)^2 + (y-k)^2 = 25  r^2 = 25  -> on
(0, 0)  (x-h)^2 + (y-k)^2 = 5  r^2 = 25  -> inside
(5, 3)  expanded form gives 0
(2, 4)  expanded form gives 0
(-3, -1)  expanded form gives 0
(0, 0)  expanded form gives -20
at x = 5 : (y + 1)^2 = 16  so y = 3.0 or y = -5.0

```

- `h, k, r = 2, -1, 5` binds three names in one line (tuple assignment, as in lesson 013).
- `def where(x, y):` defines the membership test. `left` is the left side of the circle equation. The two `if` conditions compare it with `r**2`: smaller means inside and equal means on. Each `return` ends the function and supplies its label. The final `return "outside"` runs when neither condition succeeds. For (6, 3), `left = 16 + 16 = 32`; both `32 < 25` and `32 == 25` are false, so the final return runs.
- `x, y = point` unpacks the pair into two names.
- The seven printed rows show the left side, r² and the verdict. Four points are on the circle: (5, 3), (2, 4), (7, −1) and (−3, −1). The centre and (0, 0) are inside. (6, 3) is outside: 32 > 25.
- The next four rows evaluate the expanded equation. It gives 0 for the three points on the circle and −20 for (0, 0). The expanded form and the centre form describe the same set.
- The last block computes `rest`, checks that it is nonnegative, and takes its square root into `dy`. At x = 5, `rest = 16`, `dy = 4.0`, and the two y values are 3.0 and −5.0. At x = 2 they become 4.0 and −6.0. If `rest` is zero the two printed values coincide; if it is negative there is no real y. Use `math.sqrt` here, not `math.isqrt`: at x = 3 the root is `√24`, which is not an integer.

**Common mistake.** Testing "on the circle" with `==` on floats.

<!-- run:016-11 -->
```python
import math
from fractions import Fraction

# Circle with centre (0, 0) and radius 1.3. The point (0.5, 1.2) is on it: 5-12-13 scaled by 1/10.
x, y, r = 0.5, 1.2, 1.3
left = x**2 + y**2
print("left side:", left, "  r^2:", r**2)
print("== says on the circle:", left == r**2)
print("math.isclose says close to r^2:", math.isclose(left, r**2))
print("difference:", left - r**2)

# The same test in exact arithmetic.
X, Y, R = Fraction("0.5"), Fraction("1.2"), Fraction("1.3")
print("exact left side:", X**2 + Y**2, "  exact r^2:", R**2, "  equal:", X**2 + Y**2 == R**2)


def where_approx(x, y, r):
    """Compare with the circle about the origin, using a chosen tolerance."""
    left = x**2 + y**2
    if math.isclose(left, r**2, rel_tol=1e-9, abs_tol=0.0):
        return "near boundary"
    if left < r**2:
        return "inside"
    return "outside"


print("inside test first:", "inside" if left < r**2 else "not inside")
print("tolerance test first:", where_approx(x, y, r))

# A point strictly outside the unit circle can pass the float <= test.
x, y, r = 1.0, 1e-8, 1.0
left = x**2 + y**2
exact_left = Fraction(1)**2 + Fraction("0.00000001")**2
print("nearby point: float squared distance:", left, " inside or on:", left <= r**2)
print("nearby point: exact squared distance:", exact_left, " outside:", exact_left > 1)
print("nearby point with tolerance:", where_approx(x, y, r))
```
<!-- out:016-11 -->
```text
left side: 1.69   r^2: 1.6900000000000002
== says on the circle: False
math.isclose says close to r^2: True
difference: -2.220446049250313e-16
exact left side: 169/100   exact r^2: 169/100   equal: True
inside test first: inside
tolerance test first: near boundary
nearby point: float squared distance: 1.0  inside or on: True
nearby point: exact squared distance: 10000000000000001/10000000000000000  outside: True
nearby point with tolerance: near boundary
```

The point (0.5, 1.2) is on the circle of radius 1.3 about the origin: `0.25 + 1.44 = 1.69` and `1.3² = 1.69` (the 5, 12, 13 right triangle divided by 10). In floats the left side is `1.69` and `1.3**2` is `1.6900000000000002`, so `==` says `False`. The signed difference `left - r**2` is about `−2.2e-16`; its magnitude is about `2.2e-16`. With exact fractions the two sides are both 169/100 and the comparison is `True`.

`math.isclose` compares with a tolerance and returns `True` here. Its relative tolerance defaults to `1e-9`; its absolute tolerance defaults to zero (Python 3.13 documentation, Sources). The function above states both explicitly for these positive radii and ordinary-sized inputs. This is a chosen approximate rule: "near boundary" does not prove exact membership. Choose tolerances for the scale and precision of the problem; an absolute tolerance on squared distances has squared length units.

To adapt `where` for floats, test `math.isclose` **before** the inside test. Here `left < r**2` is true, so testing it first returns "inside" before the tolerance can be checked. `where_approx` first returns "near boundary" for close values, then "inside" for smaller values outside that tolerance, and otherwise "outside". Work with exact fractions or integers when exact membership is required for those inputs.

For "inside or on", rounding can also make `<=` misclassify points sufficiently close to the boundary. The final block uses (1, 0.00000001) and radius 1. Exactly, its squared distance is `1 + 10⁻¹⁶ > 1`, so it is strictly outside. The float sum rounds to `1.0`, so `<=` returns `True`. The tolerance rule reports "near boundary", which deliberately leaves exact membership unsettled.

**Why a researcher cares.** "All points within distance r of a centre" is the shape of many definitions in machine learning: a neighbourhood in nearest-neighbour search, the set of inputs within a small distance of a given input when robustness is tested, a constraint that keeps a weight vector's length below a bound. In more than two coordinates the same equation describes a sphere. Embedding vectors that have been scaled to length 1 all lie on a sphere of radius 1; [chapter 35 of the tutorial](../../../tutorial/35_reasoning_agents_rag_moe.md) describes a retrieval system whose embedder "L2-normalizes" its outputs in this way (L2 norm is another name for the length computed with the Pythagorean formula). The float lesson applies there directly: "has length 1" must be tested with a tolerance.

## Units influence a data distance

Suppose a record has height in meters and duration in seconds. Adding a squared height difference to a squared time difference mixes incompatible units. Even when using a numerical feature distance by convention, changing meters to centimeters multiplies that feature's squared contribution by 10,000. The resulting nearest record may change.

One approach is to specify positive reference scales s_x and s_y, then compare dimensionless differences `(x₂−x₁)/s_x` and `(y₂−y₁)/s_y`. Their squared sum defines a chosen comparison rule. Choosing scales is a modeling decision about relative importance, not something the Pythagorean theorem determines. Later statistics will teach ways to estimate scales without using held-out evaluation data.

### Step by step: what a change of unit does to a distance between records

**Say it aloud.** `(x₂−x₁)/s_x`: "the difference in x, divided by the reference scale s sub x", meaning "how many reference scales apart the two records are in the feature x". The result has no unit, because the unit of the difference and the unit of the scale cancel. A number with no unit is called **dimensionless**. Say "normalized difference" for it.

**How to think about it.**

1. *What kind of object is a record?* A list of measurements of different kinds, each with its own unit: here (height in metres, time in seconds). It is not a location in space, even though it is written like a point.
2. *What does the distance formula do with it?* It squares each difference and adds. Adding a squared height to a squared time adds m² to s². No unit describes that sum. The formula runs anyway, because Python numbers carry no units.
3. *What varies when the unit changes?* The number that stands for the height difference. In centimetres it is 100 times larger, and its square is `100² = 10,000` times larger. The time part does not change. So the balance between the two parts changes by a factor of 10,000.
4. *What would make the comparison independent of the unit?* Dividing each difference by a reference scale that is written in the same unit. Then converting the unit multiplies the top and the bottom of each fraction by the same factor, and the ratio stays the same.
5. *What is NOT settled by mathematics?* Which scales to use. "A height difference of 0.1 m counts as much as a time difference of 1 s" is a decision about the problem. The Pythagorean theorem does not make it.

**By hand, every step.** Query: height 1.70 m, time 10.0 s. Records: A = (1.60 m, 10.2 s), B = (1.72 m, 10.9 s), C = (1.95 m, 10.1 s).

Heights in metres.

1. A: height difference `1.60 − 1.70 = −0.10`; squared, `0.01`. Time difference `10.2 − 10.0 = 0.2`; squared, `0.04`. Sum `0.05`.
2. B: height difference `0.02`; squared, `0.0004`. Time difference `0.9`; squared, `0.81`. Sum `0.8104`.
3. C: height difference `0.25`; squared, `0.0625`. Time difference `0.1`; squared, `0.01`. Sum `0.0725`.
4. Smallest sum: A (0.05). Then C (0.0725), then B (0.8104).

Heights in centimetres. Each height difference is multiplied by 100 and each squared height difference by 10,000.

1. A: `(−10)² = 100`; time part `0.04`; sum `100.04`.
2. B: `2² = 4`; time part `0.81`; sum `4.81`.
3. C: `25² = 625`; time part `0.01`; sum `625.01`.
4. Smallest sum: B (4.81). Then A, then C. The nearest record changed from A to B, and nothing about the records changed.

Normalized, with scales `s_x = 0.1` m for height and `s_y = 1` s for time.

1. A: `(−0.10/0.1)² + (0.2/1)² = (−1)² + 0.2² = 1 + 0.04 = 1.04`.
2. B: `(0.02/0.1)² + (0.9/1)² = 0.2² + 0.9² = 0.04 + 0.81 = 0.85`.
3. C: `(0.25/0.1)² + (0.1/1)² = 2.5² + 0.1² = 6.25 + 0.01 = 6.26`.
4. Smallest: B (0.85).
5. Check by a different route: do it in centimetres with the scale also in centimetres, `s_x = 10` cm. A: `(−10/10)² + 0.04 = 1.04`. B: `(2/10)² + 0.81 = 0.85`. C: `(25/10)² + 0.01 = 6.26`. The same three numbers. The unit no longer matters.

**Picture.** Look first at the left panel. The horizontal axis is height in metres, the vertical axis is time in seconds, the black star is the query, and the three records have different marker shapes: a blue circle for A, a green square for B, an orange diamond for C. The thick grey line joins the query to its nearest record, A. Now the right panel: the same records and the same query, with height in centimetres. Both panels are drawn with equal scales on the two axes, so a length on the page is the distance the formula computes. In the right panel the records are spread far apart horizontally and the vertical differences are too small to see; the nearest record is B. Conclude: the nearest record depends on the unit of height, so an unnormalized distance between records with mixed units is not a property of the data.

![Two scatter plots of the same query and three records A, B and C. Left, height in metres: the nearest record is A. Right, height in centimetres: the points are spread along the horizontal axis and the nearest record is B.](../../figures/016_units_nearest.png)

**In Python, line by line.** First plain Python with exact fractions.

<!-- run:016-12 -->
```python
from fractions import Fraction

# (height in metres, time in seconds)
query = (Fraction("1.70"), Fraction("10.0"))
records = {
    "A": (Fraction("1.60"), Fraction("10.2")),
    "B": (Fraction("1.72"), Fraction("10.9")),
    "C": (Fraction("1.95"), Fraction("10.1")),
}


def squared(u, v, scale_x=1, scale_y=1):
    """Squared comparison value after dividing each difference by its scale."""
    return ((v[0] - u[0]) / scale_x) ** 2 + ((v[1] - u[1]) / scale_y) ** 2


print("height in metres:")
for name, rec in records.items():
    print("  ", name, " height part", float((rec[0] - query[0]) ** 2), " time part", float((rec[1] - query[1]) ** 2),
          " sum", float(squared(query, rec)))

print("height in centimetres:")
query_cm = (query[0] * 100, query[1])
for name, rec in records.items():
    rec_cm = (rec[0] * 100, rec[1])
    print("  ", name, " height part", float((rec_cm[0] - query_cm[0]) ** 2), " time part", float((rec_cm[1] - query_cm[1]) ** 2),
          " sum", float(squared(query_cm, rec_cm)))

print("normalized, scales 0.1 m and 1 s:")
for name, rec in records.items():
    print("  ", name, float(squared(query, rec, Fraction("0.1"), 1)))

print("normalized, the same scales written as 10 cm and 1 s:")
for name, rec in records.items():
    rec_cm = (rec[0] * 100, rec[1])
    print("  ", name, float(squared(query_cm, rec_cm, 10, 1)))
```
<!-- out:016-12 -->
```text
height in metres:
   A  height part 0.01  time part 0.04  sum 0.05
   B  height part 0.0004  time part 0.81  sum 0.8104
   C  height part 0.0625  time part 0.01  sum 0.0725
height in centimetres:
   A  height part 100.0  time part 0.04  sum 100.04
   B  height part 4.0  time part 0.81  sum 4.81
   C  height part 625.0  time part 0.01  sum 625.01
normalized, scales 0.1 m and 1 s:
   A 1.04
   B 0.85
   C 6.26
normalized, the same scales written as 10 cm and 1 s:
   A 1.04
   B 0.85
   C 6.26
```

- `Fraction("1.70")` builds the exact fraction 17/10 from text. Building from text avoids the rounding of the float `1.70`.
- `records = {...}` is a **dictionary**: a collection of entries, each a name (the **key**, such as `"A"`) with a value (here a pair of fractions). `records.items()` supplies the entries one at a time, and `for name, rec in records.items():` binds the key to `name` and the value to `rec`.
- `def squared(u, v, scale_x=1, scale_y=1):` defines the comparison value. `scale_x=1` is a **default**: if the caller gives no scale, 1 is used and the difference is left as it is.
- The first block uses heights expressed in metres and times expressed in seconds. It prints the numerical squared contributions and their numerical sums: 0.05, 0.8104 and 0.0725. These sums have no common physical unit. For A, the contributions would be 0.01 m² and 0.04 s²; adding their numerical values gives 0.05, not 0.05 metres. `float(...)` converts each exact fraction to a decimal for display.
- The second block multiplies each height by 100 (`rec[0] * 100`) and repeats: 100.04, 4.81, 625.01.
- The third block uses the scales 0.1 m and 1 s: 1.04, 0.85, 6.26.
- The fourth block uses centimetres with the scale 10 cm: 1.04, 0.85, 6.26 again. The normalized values did not change with the unit.

Now the same calculation with NumPy, the array library (taught in full in lessons 061 and 062).

<!-- run:016-13 -->
```python
import numpy as np

# Rows are records; columns are (height in metres, time in seconds).
X = np.array([[1.60, 10.2],
              [1.72, 10.9],
              [1.95, 10.1]])
q = np.array([1.70, 10.0])
names = ["A", "B", "C"]
print("shape of X:", X.shape, "  shape of q:", q.shape)

diff = X - q
print("differences:")
print(diff)
dist = np.sqrt((diff**2).sum(axis=1))
print("distances, metres and seconds:", np.round(dist, 4))
print("np.linalg.norm gives the same:", np.round(np.linalg.norm(diff, axis=1), 4))
print("nearest:", names[int(np.argmin(dist))])

to_cm = np.array([100.0, 1.0])
dist_cm = np.linalg.norm(X * to_cm - q * to_cm, axis=1)
print("distances, centimetres and seconds:", np.round(dist_cm, 4))
print("nearest:", names[int(np.argmin(dist_cm))])

scale = np.array([0.1, 1.0])
dist_norm = np.linalg.norm((X - q) / scale, axis=1)
print("normalized distances:", np.round(dist_norm, 4))
print("nearest:", names[int(np.argmin(dist_norm))])
```
<!-- out:016-13 -->
```text
shape of X: (3, 2)   shape of q: (2,)
differences:
[[-0.1   0.2 ]
 [ 0.02  0.9 ]
 [ 0.25  0.1 ]]
distances, metres and seconds: [0.2236 0.9002 0.2693]
np.linalg.norm gives the same: [0.2236 0.9002 0.2693]
nearest: A
distances, centimetres and seconds: [10.002   2.1932 25.0002]
nearest: B
normalized distances: [1.0198 0.922  2.502 ]
nearest: B
```

- `X = np.array([[...], [...], [...]])` is a two-dimensional array: 3 rows (records) and 2 columns (features). `X.shape` is `(3, 2)`. `q` has shape `(2,)`: a one-dimensional array of 2 features. A two-dimensional array with one row would have shape `(1, 2)`. Only the latter has an axis 1.
- `diff = X - q` subtracts `q` from every row of `X`. NumPy repeats `q` for each row; this rule is called **broadcasting**. The printed array holds the three displacement pairs.
- `(diff**2).sum(axis=1)` squares every entry and then adds along each row (`axis=1` means "across the columns, one result per row"). `np.sqrt` takes the root of each result. Say: "the square root of the sum of squares along axis one".
- `np.linalg.norm(diff, axis=1)` is the library function for the same thing: the length of each row. The NumPy documentation states that the default is the 2-norm, the Pythagorean length. The two printed lines agree.
- `np.argmin(dist)` returns the *index* of the smallest entry; `names[...]` turns the index into the letter. In metres the nearest is A.
- `to_cm = np.array([100.0, 1.0])` stores the two conversion factors. On the next line, `X * to_cm` multiplies the first column by 100 and leaves the second unchanged; `q * to_cm` does the same to the two query entries. In centimetres the nearest is B.
- `(X - q) / scale` divides each column by its reference scale. The normalized distances are the square roots of 1.04, 0.85 and 6.26, and the nearest is B.

Plain Python with fractions gave exact values; NumPy gives floats, rounded to 4 places for display, and handles all records in one expression.

**Common mistake.** Trusting the number because the code ran. Nothing in the two snippets above raised an error when the numerical values of squared heights and squared times were added. Those physical quantities have incompatible units, m² and s². The wrong move is to treat the resulting raw comparison as independent of the chosen units. The symptom is the one shown: the answer changes when a unit changes (A in metres, B in centimetres), or one feature dominates (in centimetres, A changes from 100 to 100.04 and C from 625 to 625.01, while B changes from 4 to 4.81, including its first decimal place). How to notice: multiply one column by 100 and see whether the conclusion survives. The repair: divide each feature by a scale chosen for the problem and written in the feature's own unit, and report the scales with the result.

**Why a researcher cares.** Every method built on distances inherits this problem: nearest neighbours, clustering, kernel methods, and any loss that adds squared errors of different kinds of output. [Classical ML foundations](../../../tutorial/00_classical_ml_foundations.md), item 11, lists "Mixing unscaled physical units in Euclidean distance" among its common mistakes, and states that multiplying a coordinate by s multiplies its contribution by s². The scikit-learn documentation gives the general warning: a feature whose variance is orders of magnitude larger than the others "might dominate the objective function" (see Sources). One more research rule sits inside the lesson's last sentence. The scales must be estimated without the held-out evaluation data. If the test set helps to set the scales, information from the test set has leaked into the method. This can bias the reported score; it does not guarantee that the score increases. For example, define the scale as the largest observed value minus the smallest. Training values [0, 2] give `2 − 0 = 2`. Adding evaluation values [0, 2] still gives 2, so this scale, the normalized inputs and the resulting predictions can remain unchanged. That coincidence does not make evaluation data a valid source of training choices. The scikit-learn data-leakage guide states the training-only rule (Sources).

## Python calculation

`math.hypot` calculates the length from perpendicular components; `math.dist` accepts two coordinate sequences. Both return floating-point values. See the [official math reference](https://docs.python.org/3.14/library/math.html#math.hypot). Parentheses containing comma-separated values form a Python tuple, an ordered group of values; the later Python sequence teaches it fully.

Predict each output before running. Explain one result aloud afterward, then change an input to a boundary case and predict again.

```python
import math

p = (-1, 2)
q = (2, 6)
dx = q[0] - p[0]
dy = q[1] - p[1]
print(dx, dy)
print(dx**2 + dy**2)
print(math.hypot(dx, dy))
print(math.dist(p, q))
print((3 - 2)**2 + (-1 + 1)**2 <= 5**2)
```

Expect `3 4`, `25`, `5.0`, `5.0`, `True`. Index `[0]` selects the first coordinate and `[1]` the second; these brackets are not interval notation. The last line tests whether `(3,−1)` is in the closed disk centered at `(2,−1)` with radius five. `print(dx,dy)` displays its two arguments separated by a space.

### Step by step: the lesson's program, one line at a time

**Say it aloud.** `math.hypot(dx, dy)`: "math dot hypot of d x and d y", meaning "the length of the hypotenuse for legs dx and dy". `math.dist(p, q)`: "math dot dist of p and q", meaning "the distance between the points p and q". `p[0]`: "p at zero", meaning "the first coordinate of p". `x**2 + y**2 <= 25`: "x squared plus y squared is less than or equal to twenty-five", meaning "the point is in the closed disk of radius five about the origin". How NOT to read `p[0]`: it is not an interval and not multiplication. Square brackets after a name select an item.

**How to think about it.**

1. *What goes in and what comes out?* `math.hypot` takes the components of one displacement and returns one float. `math.dist` takes two points and returns one float. Both return a float even when the answer is a whole number: `5.0`, not `5`.
2. *What is exact and what is rounded?* `dx`, `dy` and `dx**2 + dy**2` are integers here, so they are exact. The square root is a float. When a calculation can stay in integers (comparing squared distances, testing membership in a disk with integer coordinates), keep it there.
3. *What does a comparison return?* `left <= 5**2` is an expression whose value is `True` or `False`. These two values are called **Booleans**.
4. *Which boundary?* `<=` includes the boundary (closed disk). `<` excludes it (the inside only).

**By hand, every step.** Predict the five outputs of the lesson's program.

1. `dx = q[0] - p[0] = 2 − (−1) = 3`. `dy = q[1] - p[1] = 6 − 2 = 4`. First output: `3 4`.
2. `dx**2 + dy**2 = 9 + 16 = 25`. Second output: `25` (an integer, so no decimal point).
3. `math.hypot(3, 4) = √25 = 5`, returned as a float. Third output: `5.0`.
4. `math.dist((-1, 2), (2, 6))` computes the same differences and the same root. Fourth output: `5.0`.
5. `(3 - 2)**2 + (-1 + 1)**2 = 1² + 0² = 1`. Compare: `1 <= 25` is true. Fifth output: `True`.
6. Check the meaning of step 5: the point is (3, −1) and the centre is (2, −1). `−1 + 1` is `y − k` with y = −1 and k = −1: `−1 − (−1) = −1 + 1 = 0`. The point is 1 unit from the centre, well inside radius 5.

**In Python, line by line.** The lesson's program with extra prints that show the intermediate values.

<!-- run:016-14 -->
```python
import math

p = (-1, 2)
q = (2, 6)
print("p[0] =", p[0], "  p[1] =", p[1], "  type of p:", type(p).__name__)
dx = q[0] - p[0]
dy = q[1] - p[1]
print(dx, dy)
print(dx**2 + dy**2)
print(math.hypot(dx, dy), type(math.hypot(dx, dy)).__name__)
print(math.dist(p, q))
print(math.sqrt(dx**2 + dy**2))

left = (3 - 2)**2 + (-1 + 1)**2
print("left side:", left, "  5**2:", 5**2, "  left <= 5**2:", left <= 5**2)
print("boundary point (7, -1):", (7 - 2)**2 + (-1 + 1)**2 <= 5**2, "  strictly inside:", (7 - 2)**2 + (-1 + 1)**2 < 5**2)
print("three coordinates:", math.hypot(2, 3, 6))
print("zero displacement:", math.hypot(0, 0), math.dist(p, p))
```
<!-- out:016-14 -->
```text
p[0] = -1   p[1] = 2   type of p: tuple
3 4
25
5.0 float
5.0
5.0
left side: 1   5**2: 25   left <= 5**2: True
boundary point (7, -1): True   strictly inside: False
three coordinates: 7.0
zero displacement: 0.0 0.0
```

- `import math` loads the standard `math` module.
- `p = (-1, 2)` and `q = (2, 6)` are tuples. The first print shows `p[0]`, `p[1]` and the type name `tuple`.
- `print(dx, dy)` shows `3 4`: two arguments, separated by a space.
- `print(dx**2 + dy**2)` shows `25`.
- `math.hypot(dx, dy)` shows `5.0`, and `type(...).__name__` shows `float`. The documentation of `math.hypot` says it returns "the Euclidean norm", "the length of the vector from the origin to the point given by the coordinates".
- `math.dist(p, q)` shows `5.0`. `math.sqrt(dx**2 + dy**2)` shows `5.0` as well: three routes, one answer.
- `left` is 1; `left <= 5**2` is `True`.
- The boundary point (7, −1) is exactly 5 from the centre: `<=` gives `True` and `<` gives `False`. That one character is the difference between the closed disk and its inside.
- `math.hypot(2, 3, 6)` takes three components and returns `7.0`.
- A zero displacement has length `0.0`, and the distance from a point to itself is `0.0`.

**Common mistake.** Writing `math.sqrt(x*x + y*y)` for numbers that are very large or very small.

<!-- run:016-15 -->
```python
import math

x = 3e200
y = 4e200
print("x*x:", x * x)
print("naive sqrt(x*x + y*y):", math.sqrt(x * x + y * y))
print("math.hypot(x, y):", math.hypot(x, y))

x = 3e-200
y = 4e-200
print("x*x:", x * x)
print("naive sqrt(x*x + y*y):", math.sqrt(x * x + y * y))
print("math.hypot(x, y):", math.hypot(x, y))

# Scaling by hand: divide by the larger size first, then multiply back.
x = 3e200
y = 4e200
big = max(abs(x), abs(y))
if big == 0:
    scaled = 0.0
else:
    scaled = big * math.sqrt((x / big) ** 2 + (y / big) ** 2)
print("scaled by hand:", scaled)
```
<!-- out:016-15 -->
```text
x*x: inf
naive sqrt(x*x + y*y): inf
math.hypot(x, y): 4.9999999999999995e+200
x*x: 0.0
naive sqrt(x*x + y*y): 0.0
math.hypot(x, y): 5e-200
scaled by hand: 4.9999999999999995e+200

```

- A float can hold sizes up to about `1.8e308`. `3e200 * 3e200` would be `9e400`, which is too large, so the result is `inf`, the float value for "too large to represent". This is called **overflow**. The naive formula then returns `inf`.
- `math.hypot(3e200, 4e200)` returns about `5e+200`, the right answer (the last digit shows ordinary float rounding). The true result fits in a float; only the intermediate squares did not.
- At the other end, `3e-200 * 3e-200` would be `9e-400`, too small to represent, and becomes `0.0`. This is **underflow**. The naive formula returns `0.0` for a displacement that is not zero. `math.hypot` returns `5e-200`.
- The last block handles zero first: if both components are zero, the length is 0.0. For finite components not both zero, divide by `big = max(abs(x), abs(y))`. Each scaled component has absolute value at most 1, and at least one has absolute value 1. Square them and add: the sum is between 1 and 2, not at most 1. Here it is `0.75² + 1² = 1.5625`. Take its root, 1.25, and multiply back by `big`. The guard prevents division by zero; for infinities or NaNs, use the library function rather than this demonstration.

How to notice: `inf`, `nan` or an unexpected exact `0.0` in a length. **NaN** means "not a number": a special float value, for example the result of `float("inf") - float("inf")`. In plain Python, `0.0 / 0.0` raises `ZeroDivisionError` instead. The repair for finite components whose length fits in a float: use `math.hypot` or `math.dist`. Do not assume that `np.linalg.norm` uses the same protection: on the large and small pairs above it returns `inf` and `0.0` here. Rescale array values before squaring when their size requires it.

**Why a researcher cares.** Overflow in a sum of squares is not exotic. Half-precision floats, which are used to make training faster, overflow above about 65,000, so a single activation of size 300 already has a square that does not fit. [Chapter 40 of the tutorial](../../../tutorial/40_numerics_and_mixed_precision.md), section 40.3, is about exactly this ("Overflow, underflow and loss scaling"). The two square roots in the Transformer's own code are also lengths in disguise: [`code/transformer.py`](../../../code/transformer.py) divides attention scores by `math.sqrt(d_k)` (line 57) and multiplies embeddings by `math.sqrt(self.d_model)` (line 222). Practice problem 6 below shows where a factor √d comes from: a list of d numbers that are each about 1 in size has length about √d.

## Mental model

Decompose a displacement into perpendicular changes and recombine their sizes using a square-and-root relation. Scaling a shape multiplies each independent length dimension, which explains powers in area and volume. A coordinate drawing helps only when its axes, units, and angle assumptions match the calculation; an arbitrary feature diagram need not describe a physical Euclidean geometry.

## Speaking the language

Read Δx as “delta x, the change in x.” Say “perpendicular height,” “hypotenuse,” “similar triangles,” “squared distance,” “circle,” and “closed disk.” Read `(x−h)²+(y−k)²=r²` as “the sum of the squared coordinate differences from the center equals the radius squared.” Explain that this describes a set of points.

## Translation practice

“At most five units from the origin” becomes `x²+y²≤25`, or Python `x**2 + y**2 <= 25`. “Move three left and four up” becomes displacement `(−3,4)`, whose length is five. Repair “negative displacement means negative distance”: direction may be signed; length is nonnegative. Repair “doubling every side doubles area”: a two-dimensional area scales by four.

## Exercises

1. A rectangle has sides 2 m and 7 m. Find its perimeter and area, then both values when lengths are multiplied by three.
2. Find the missing positive leg of a right triangle with hypotenuse ten and other leg six.
3. Compute displacement, midpoint, and distance from (−2,1) to (4,9).
4. Give center and radius of `x²+y²+6x−8y=0` by completing the square.
5. Is (1,2) inside, on, or outside the circle centered at (−2,−2) with radius five? State the squared calculation.
6. A model uses distances between (height in meters, time in seconds). Explain why converting height alone to centimeters may change rankings. How should a reference height scale change to preserve normalized distances?
7. Give three points showing that squared distance fails the triangle inequality.
8. Translate “strictly inside the circle of radius two centered at (1,−1)” into mathematics and Python. State what happens to a boundary point.

## Worked solutions

1. Perimeter `2(2+7)=18 m`; area `2×7=14 m²`. After scaling, sides are 6 and 21 m, perimeter 54 m, area 126 m². The multipliers are three and nine.
2. `√(10²−6²)=√64=8`. Taking the positive root uses the length interpretation.
3. Displacement `(6,8)`, midpoint `(1,5)`, distance `√100=10`. Reversing direction gives `(−6,−8)` and the same midpoint and distance.
4. `(x+3)²+(y−4)²=25`; center `(−3,4)`, radius five.
5. Differences `(3,4)` give 25, equal to r², so the point lies on the circle and on the boundary of the closed disk.
6. The numeric height difference scales by 100 and its square by 10,000. Convert the reference height scale to centimeters too; numerator and denominator then scale together, preserving the ratio.
7. Points 0, 1, 2 on a line: `4>1+1`. Squared distance is useful in objectives but does not obey all the usual distance rules.
8. `(x−1)²+(y+1)²<4`; Python `(x - 1)**2 + (y + 1)**2 < 4`. Equality is excluded. For (3,−1), the left side is four, so the answer is false.

## Checkpoint

Explain why a threefold enlargement multiplies volume by 27. Then derive the distance between (a,b) and (a+u,b+v) and state the assumptions about axes and units. The result is `√(u²+v²)` in perpendicular coordinates with a common length unit. Neither the absolute location nor the sign of an individual component determines the length.

[Previous lesson](015_sequences_sums_and_recurrences.md) · [Next lesson](017_trigonometry_and_radians.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a length, an area, a distance or the word "similar" appears.

1. **What object is being measured, and which of its measurements?** A length, an area, a volume, an angle? Perimeter or area?
2. **What are the units, and are they the same on every axis?** Write the unit beside each number and carry it through the calculation.
3. **Is this a location, a displacement or a distance?** A point, a signed move, or an unsigned size?
4. **If the theorem `a² + b² = c²` is used: where is the right angle, and which side is opposite it?**
5. **Distance or squared distance?** Squared distance keeps order and loses the unit and the triangle inequality.
6. **If a figure is scaled: how many length factors does the quantity contain?** One for lengths, two for areas, three for volumes.
7. **If two figures are called similar: which angles are equal, and which sides correspond?** Compare ratios, not differences.
8. **If records with mixed units are compared: what are the reference scales, who chose them, and from which data?**
9. **Boundary: is the test `<` or `≤`?** Is the point on the circle, or in the disk?
10. **Exact or float?** Integers and fractions for exact tests; a tolerance for floats; `math.hypot` when squares could overflow.

### Where this lives in real systems

Each pointer below was opened and checked on 2026-12-08.

- **Length of a list of numbers ("norm") as Pythagoras in many dimensions.** [Chapter 2 of the tutorial](../../../tutorial/02_math_from_zero.md), "Length and cosine similarity": "The length (or norm) of a vector is … (Pythagoras in many dimensions)". [Chapter 17](../../../tutorial/17_linear_algebra_deeper.md), section 17.8, extends it to matrices.
- **Gradient clipping caps a length.** [Chapter 18](../../../tutorial/18_optimization_deep_dive.md), section 18.6: the norm of the whole gradient is the square root of the sum of all squared entries; if it exceeds a limit c, every entry is multiplied by c divided by the norm. That is a scaling by one factor: the direction is kept and the length changes, a similarity in the sense of this lesson. [`code/13_interpretability.py`](../../../code/13_interpretability.py), line 389, calls `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`.
- **Square roots of a dimension.** [`code/transformer.py`](../../../code/transformer.py), line 57: attention scores are divided by `math.sqrt(d_k)`. Line 222: embeddings are multiplied by `math.sqrt(self.d_model)`.
- **Nearest neighbours and units.** [Classical ML foundations](../../../tutorial/00_classical_ml_foundations.md), item 11, "Nearest neighbours and the curse of dimensionality", with the common mistake "Mixing unscaled physical units in Euclidean distance".
- **Retrieval with vectors of length 1.** [Chapter 35](../../../tutorial/35_reasoning_agents_rag_moe.md): the embedder "L2-normalizes" its outputs before the search.
- **Overflow in squares.** [Chapter 40](../../../tutorial/40_numerics_and_mixed_precision.md), section 40.3.

### A small investigation

**Question.** Take 1,000 random points and one random query, with every coordinate a random number between 0 and 1. Compare the distance from the query to its farthest point with the distance to its nearest point. How does the ratio farthest/nearest change as the number of coordinates d grows from 2 to 10,000?

**Prediction, written before running.** Write yours now. A tempting prediction is: "among 1,000 random points some are always close to the query and some are far, so the ratio stays large, well above 2, in every dimension".

**Method.** For each d in 2, 10, 100, 1,000 and 10,000: draw the points and the query with a random generator whose seed is fixed at 0 (so that the run repeats exactly), compute the 1,000 distances with `np.linalg.norm`, and print the smallest, the largest and their ratio.

**Criterion, decided before running.** The tempting prediction is accepted if the ratio is above 2 for every d. It is rejected if the ratio falls below 2 for some d.

<!-- run:016-16 -->
```python
import numpy as np

rng = np.random.default_rng(0)
points_count = 1000
print("dimension   nearest   farthest   farthest/nearest")
for d in [2, 10, 100, 1000, 10000]:
    X = rng.random((points_count, d))        # each coordinate is a random number between 0 and 1
    q = rng.random(d)
    dist = np.linalg.norm(X - q, axis=1)
    print(f"{d:<11d} {dist.min():<9.4f} {dist.max():<10.4f} {dist.max() / dist.min():.3f}")

# A different task: retrieve a random record from a perturbed observation of it.
X = np.random.default_rng(0).random((points_count, 10000))
q = X[0] + 0.001
dist = np.linalg.norm(X - q, axis=1)
print(f"perturbed record: distance to record 0 = {dist[0]:.6f}")
print(f"nearest other record = {dist[1:].min():.6f}")
print("retrieved index:", int(np.argmin(dist)))
```
<!-- out:016-16 -->
```text
dimension   nearest   farthest   farthest/nearest
2           0.0098    1.3341     135.618
10          0.4707    2.1108     4.484
100         3.3490    4.6533     1.389
1000        12.1656   13.5527    1.114
10000       39.9975   41.5784    1.040
perturbed record: distance to record 0 = 0.100000
nearest other record = 40.027023
retrieved index: 0
```

- `rng = np.random.default_rng(0)` creates a random number generator with the seed 0. The same seed gives the same numbers on every run.
- `rng.random((points_count, d))` returns an array with 1,000 rows and d columns of random numbers between 0 and 1. `rng.random(d)` returns a one-dimensional array of d numbers for the query.
- `np.linalg.norm(X - q, axis=1)` is the distance from the query to each row, as in the section on units.
- `dist.min()` and `dist.max()` are the smallest and largest of the 1,000 distances.
- The final block draws a fresh random table. `X[0]` selects its first record; adding 0.001 to each coordinate makes the query depend on that record. `dist[1:]` leaves out record 0, so its minimum is the nearest other record. `np.argmin(dist)` reports the retrieved record's index. The distances in these final lines are displayed to six decimal places.

**Result.** The tempting prediction is rejected. With 2 coordinates the farthest point is about 136 times as far as the nearest. With 10 coordinates the ratio is about 4.5. With 100 it is 1.39, with 1,000 it is 1.11, and with 10,000 it is 1.04. In high dimension all 1,000 points are at almost the same distance from the query: between 40.0 and 41.6 when d = 10,000.

**Why the distances bunch together.** Each squared coordinate difference contributes a number between 0 and 1. For a fixed query, the independently drawn coordinates give many separate contributions: a large contribution in one coordinate can be offset by a small one in another. No single coordinate can change the sum by more than 1. As the number of coordinates grows, the fluctuations tend to become a smaller fraction of the total. Taking the root then gives distances with smaller relative differences. This is intuition for this sampling model, not a proof for every high-dimensional dataset.

**What to take from it.** In this experiment with independent uniform records and an independent query, "nearest" and "farthest" differ by a few per cent at high dimension. This effect is one face of what is called the curse of dimensionality (item 11 of Classical ML foundations treats another face of it). It does not establish whether nearest-neighbour search is useful for a particular task. In the final block the stored records are still random, but the query is a perturbed observation of record 0. With exact decimal differences, its squared distance to that record is `10000 × 0.001² = 0.01`, so its distance is 0.1. The float run prints 0.100000; the nearest other record is about 40.027023 away, and the search correctly returns index 0. The relationship between the query and the stored records matters. Note also how the distances in the independent-query experiment grew: the farthest point is at about 1.3 when d = 2 and at about 41.6 when d = 10,000. Recheck a distance threshold when changing the dimension or the sampling model.

**What would have changed my mind.** If the ratio had stayed above 2 at d = 10,000, I would have checked that the points really differ in every coordinate. This is one seed and one kind of random data. Before stating a general claim I would repeat the run with other seeds and with data that have structure (for example, points that vary in only a few coordinates), and I would expect the ratio to stay large for structured data.

### Say it in one minute

"Geometry starts with being exact about the object and the measurement: a segment has a length, a flat shape has a perimeter in length units and an area in squared units, a solid has a volume in cubed units. Two figures are similar when one is the other with every length multiplied by one scale factor s; then perimeters scale by s, areas by s squared and volumes by s cubed. In a right triangle the squares on the two legs add up to the square on the hypotenuse; I can show that by placing four copies of the triangle inside a square of side a plus b and counting the area in two ways. On perpendicular axes with equal units, nonzero horizontal and vertical changes give right-triangle legs. The distance is the square root of the quantity delta x squared plus delta y squared, including when a change is zero. A displacement has signs and a direction; a distance does not. The squared distance ranks candidates in the same order as the distance, and it has squared units and breaks the triangle inequality. A circle is the set of points whose squared distance to the centre equals r squared. When the coordinates are measurements with different units, the distance depends on the units, so I divide each difference by a stated reference scale before I compare anything."

## More practice, fully worked

Try each problem before you read its solution. The problems go from routine to hard.

### Problem 1 (by hand): scaling a box

A box measures 2 cm by 3 cm by 5 cm. Every side is multiplied by 3/2. Find the new sides and the new volume in two ways.

**Solution.**

1. Old volume: `2 × 3 × 5 = 30` cm³.
2. New sides: `(3/2) × 2 = 3` cm; `(3/2) × 3 = 9/2` cm; `(3/2) × 5 = 15/2` cm.
3. New volume, way 1: `3 × (9/2) × (15/2) = 3 × 135/4 = 405/4` cm³.
4. New volume, way 2: volumes scale by s³. `(3/2)³ = 27/8`. `(27/8) × 30 = 810/8 = 405/4` cm³.
5. The two ways agree: `405/4 = 101.25` cm³.

### Problem 2 (by hand): displacement, distance and midpoint

For P = (−3, −2) and Q = (5, 13), find the displacement from P to Q, the distance and the midpoint.

**Solution.**

1. `Δx = 5 − (−3) = 5 + 3 = 8`.
2. `Δy = 13 − (−2) = 13 + 2 = 15`.
3. Displacement: (8, 15).
4. Squared distance: `8² + 15² = 64 + 225 = 289`.
5. Distance: `√289 = 17`, because `17 × 17 = 289`.
6. Midpoint: `((−3 + 5)/2, (−2 + 13)/2) = (2/2, 11/2) = (1, 11/2)`.
7. Check: from the midpoint to Q is `(5 − 1, 13 − 11/2) = (4, 15/2)`, half of (8, 15).

<!-- run:016-17 -->
```python
import math
from fractions import Fraction

s = Fraction(3, 2)
a, b, c = 2, 3, 5
print("volume before:", a * b * c)
print("sides after:", str(s * a), str(s * b), str(s * c))
print("volume after:", (s * a) * (s * b) * (s * c), "  s^3 * volume:", s**3 * (a * b * c))

p = (-3, -2)
q = (5, 13)
dx = q[0] - p[0]
dy = q[1] - p[1]
print("displacement:", (dx, dy), "  squared distance:", dx**2 + dy**2, "  distance:", math.isqrt(dx**2 + dy**2))
print("midpoint:", (str(Fraction(p[0] + q[0], 2)), str(Fraction(p[1] + q[1], 2))))
```
<!-- out:016-17 -->
```text
volume before: 30
sides after: 3 9/2 15/2
volume after: 405/4   s^3 * volume: 405/4
displacement: (8, 15)   squared distance: 289   distance: 17
midpoint: ('1', '11/2')
```

The first three lines check Problem 1 and the last two check Problem 2. `math.isqrt(289)` returns the exact whole root 17.

### Problem 3 (find and repair the error)

A solution reads: "The distance from (1, 2) to (4, 6) is `√((4−1)² + (6−2)²) = √(9 + 16) = 3 + 4 = 7`." Find the wrong step and repair it.

**Solution.**

1. `4 − 1 = 3` and `6 − 2 = 4` are correct.
2. `3² + 4² = 9 + 16` is correct.
3. The wrong step is `√(9 + 16) = 3 + 4`. It takes the root of each term separately. The square root does not split over a sum.
4. Repair: add first, then take the root. `9 + 16 = 25`, and `√25 = 5`.
5. Check by squaring the two candidates: `5² = 25`, which equals `9 + 16`. `7² = 49`, which does not.
6. A second check without arithmetic: the straight distance cannot exceed the path along the two legs, `3 + 4 = 7`, and it equals 7 only if one leg is zero. So 7 is impossible here.

<!-- run:016-18 -->
```python
import math

dx = 4 - 1
dy = 6 - 2
print("dx, dy:", dx, dy)
print("sqrt(dx^2 + dy^2):", math.sqrt(dx**2 + dy**2))
print("sqrt(dx^2) + sqrt(dy^2):", math.sqrt(dx**2) + math.sqrt(dy**2))
print("check by squaring: 5^2 =", 5**2, "  7^2 =", 7**2, "  dx^2 + dy^2 =", dx**2 + dy**2)
```
<!-- out:016-18 -->
```text
dx, dy: 3 4
sqrt(dx^2 + dy^2): 5.0
sqrt(dx^2) + sqrt(dy^2): 7.0
check by squaring: 5^2 = 25   7^2 = 49   dx^2 + dy^2 = 25
```

### Problem 4 (explain aloud): when is squared distance good enough?

Explain to a colleague when it is safe to use the squared distance in place of the distance, and when it is not.

**Model answer.** "It is safe when I only compare. Distances are never negative, and for nonnegative numbers the larger number has the larger square, so the candidate with the smallest squared distance is also the candidate with the smallest distance. That saves a square root and keeps integer inputs exact. It is not safe when I add or report. Squared distances have squared units, so 'the points are 25 apart' is wrong if 25 is the squared value; the distance is 5. And squared distances do not obey the triangle inequality. On a line, going from 0 to 2 directly has squared length 4, while going through 1 has squared lengths 1 and 1, which add to 2. So if I sum squared step lengths along a path, a path with many small steps looks shorter than the direct one. The same effect explains why a squared-error loss punishes one large miss more than several small ones."

### Problem 5 (coding): nearest point without a square root

Write a function `nearest(points, query)` that returns the index of the nearest point and its squared distance, using no square root. It must work for any number of coordinates and must say something sensible for an empty list.

**Solution.**

<!-- run:016-19 -->
```python
import math


def nearest(points, query):
    """Return the index of the point nearest to query, comparing squared distances only."""
    best_index = None
    best_squared = None
    for i in range(len(points)):
        squared = 0
        for j in range(len(query)):
            squared = squared + (points[i][j] - query[j]) ** 2
        if best_squared is None or squared < best_squared:
            best_index = i
            best_squared = squared
    return best_index, best_squared


points = [(3, 4), (1, 1), (0, 6), (-2, 2), (1, -1)]
query = (0, 0)
index, squared = nearest(points, query)
print("nearest index:", index, " point:", points[index], " squared distance:", squared)

distances = [math.dist(p, query) for p in points]
print("distances:", [round(d, 4) for d in distances])
print("index of the smallest distance:", distances.index(min(distances)))
print("empty list:", nearest([], query))
```
<!-- out:016-19 -->
```text
nearest index: 1  point: (1, 1)  squared distance: 2
distances: [5.0, 1.4142, 6.0, 2.8284, 1.4142]
index of the smallest distance: 1
empty list: (None, None)
```

- `best_index = None` and `best_squared = None` start with "nothing found yet". `None` is Python's value for "no value".
- The outer loop visits each point by its index `i`. The inner loop adds the squared difference of each coordinate `j`.
- `if best_squared is None or squared < best_squared:` updates the best when this is the first point or a strictly closer one. Because the comparison is strict (`<`), a tie keeps the earlier point.
- The result is index 1, the point (1, 1), with squared distance 2.
- The check computes all five distances with `math.dist` and finds the index of the smallest. `distances.index(min(distances))` returns the first position of the minimum: 1, the same answer. The point (1, −1) at index 4 has the same distance 1.4142; both methods keep the earlier one.
- For an empty list the loop never runs and the function returns `(None, None)`: "no nearest point".

### Problem 6 (machine learning): how long is a list of d numbers?

A vector has d coordinates and each one equals 1. (a) Find its length for d = 1, 4, 64 and 512. (b) What factor makes the vector (3, 4) have length 1?

**Solution.**

1. The length is `√(1² + 1² + … + 1²)` with d terms under the root. (Pythagoras in d coordinates.)
2. The sum is d, so the length is `√d`.
3. d = 1: `√1 = 1`. d = 4: `√4 = 2`. d = 64: `√64 = 8`. d = 512: `√512 ≈ 22.63` (between `22² = 484` and `23² = 529`).
4. (b) The length of (3, 4) is `√(9 + 16) = 5`. Dividing every coordinate by 5 scales the vector by `s = 1/5`: `(3/5, 4/5) = (0.6, 0.8)`.
5. Check: `0.6² + 0.8² = 0.36 + 0.64 = 1`, and `√1 = 1`. The direction is the same; the length is 1.

<!-- run:016-20 -->
```python
import math

import numpy as np

for d in [1, 4, 64, 512]:
    by_hand = math.sqrt(d * 1**2)                 # d coordinates, each equal to 1
    by_numpy = float(np.linalg.norm(np.ones(d)))
    print(f"d = {d:3d}   sqrt(d) = {by_hand:.4f}   np.linalg.norm(np.ones(d)) = {by_numpy:.4f}")

# The same vector direction at two lengths: divide by the length to get length 1.
v = np.array([3.0, 4.0])
length = np.linalg.norm(v)
unit = v / length
print("v:", v, " length:", length)
print("v / length:", unit, " its length:", np.linalg.norm(unit))
```
<!-- out:016-20 -->
```text
d =   1   sqrt(d) = 1.0000   np.linalg.norm(np.ones(d)) = 1.0000
d =   4   sqrt(d) = 2.0000   np.linalg.norm(np.ones(d)) = 2.0000
d =  64   sqrt(d) = 8.0000   np.linalg.norm(np.ones(d)) = 8.0000
d = 512   sqrt(d) = 22.6274   np.linalg.norm(np.ones(d)) = 22.6274
v: [3. 4.]  length: 5.0
v / length: [0.6 0.8]  its length: 1.0
```

`np.ones(d)` is an array of d ones. `v / length` divides every coordinate by the same number: a scaling by 1/length.

The meaning for research: a vector whose coordinates are each about 1 in size has a length that grows like √d. So the same "typical" vector has length 8 in a model with d = 64 and about 22.6 in a model with d = 512. A threshold on a length or a distance must be set with the dimension in mind, and factors of √d appear whenever a model wants to keep sizes comparable across dimensions. The Transformer's own code has two (lines 57 and 222 of `code/transformer.py`). This problem does not derive those two; chapter 2 of the tutorial explains the first one in its section 2.9.

### Problem 7 (hard): three expanded equations

For each equation, complete the square and say what set of points it describes. (a) `x² + y² − 6x + 10y + 9 = 0`. (b) `x² + y² + 2x + 2 = 0`. (c) `x² + y² − 4x + 2y + 5 = 0`.

**Solution.**

(a)

1. Group: `(x² − 6x) + (y² + 10y) + 9 = 0`.
2. Half of −6 is −3; `(−3)² = 9`. So `x² − 6x = (x − 3)² − 9`.
3. Half of 10 is 5; `5² = 25`. So `y² + 10y = (y + 5)² − 25`.
4. Substitute: `(x − 3)² − 9 + (y + 5)² − 25 + 9 = 0`.
5. Constants: `−9 − 25 + 9 = −25`. So `(x − 3)² + (y + 5)² = 25`.
6. A circle with centre (3, −5) and radius 5.
7. Check with a point: 3 right and 4 up from the centre is (6, −1). In the original equation: `36 + 1 − 36 − 10 + 9 = 0`. It passes.

(b)

1. Group: `(x² + 2x) + y² + 2 = 0`.
2. Half of 2 is 1; `1² = 1`. So `x² + 2x = (x + 1)² − 1`.
3. Substitute: `(x + 1)² − 1 + y² + 2 = 0`, so `(x + 1)² + y² = −1`.
4. The left side is a sum of two squares, so it is never negative. It cannot equal −1.
5. No point satisfies the equation. The set is empty.

(c)

1. `x² − 4x = (x − 2)² − 4` and `y² + 2y = (y + 1)² − 1`.
2. Substitute: `(x − 2)² − 4 + (y + 1)² − 1 + 5 = 0`, so `(x − 2)² + (y + 1)² = 0`.
3. A sum of two squares is zero only when both squares are zero: `x = 2` and `y = −1`.
4. The set is the single point (2, −1): the radius-zero case that the lesson mentions.

The same calculation with symbols explains the code below. Assume real coefficients D, E and F in `x² + y² + Dx + Ey + F = 0`.

1. Expand `(x + D/2)² = x² + Dx + (D/2)²` by the distributive law.
2. Subtract `(D/2)²`: `x² + Dx = (x + D/2)² − (D/2)²`.
3. Do the same for y: `y² + Ey = (y + E/2)² − (E/2)²`.
4. Substitute: `(x + D/2)² + (y + E/2)² − (D/2)² − (E/2)² + F = 0`.
5. Add the two constant squares to both sides, then subtract F: `(x + D/2)² + (y + E/2)² = (D/2)² + (E/2)² − F`.
6. Compare with `(x − h)² + (y − k)² = r²`. Since `x + D/2 = x − (−D/2)`, `h = −D/2`; likewise `k = −E/2`. Thus `r² = h² + k² − F`. Say: "negate and halve each linear coefficient; square those halves, add, then subtract the constant."
7. Check by expanding the completed form: the added constant squares cancel and recover the original equation. The code uses exact fractions for its integer coefficients.

<!-- run:016-21 -->
```python
from fractions import Fraction


def circle_from_expanded(D, E, F):
    """For x^2 + y^2 + D x + E y + F = 0 return the centre and r squared."""
    h = Fraction(-D, 2)
    k = Fraction(-E, 2)
    r_squared = h**2 + k**2 - F
    return h, k, r_squared


for D, E, F in [(-6, 10, 9), (2, 0, 2), (-4, 2, 5), (-4, 2, -20)]:
    h, k, r_squared = circle_from_expanded(D, E, F)
    if r_squared > 0:
        kind = "a circle"
    elif r_squared == 0:
        kind = "one point"
    else:
        kind = "no points"
    print(f"D={D}, E={E}, F={F}: centre ({h}, {k}), r^2 = {r_squared}: {kind}")

# Check one point of the first circle in the expanded equation: centre (3, -5), radius 5, so (6, -1) is on it.
x, y = 6, -1
print("expanded equation at (6, -1):", x**2 + y**2 - 6 * x + 10 * y + 9)
```
<!-- out:016-21 -->
```text
D=-6, E=10, F=9: centre (3, -5), r^2 = 25: a circle
D=2, E=0, F=2: centre (-1, 0), r^2 = -1: no points
D=-4, E=2, F=5: centre (2, -1), r^2 = 0: one point
D=-4, E=2, F=-20: centre (2, -1), r^2 = 25: a circle
expanded equation at (6, -1): 0
```

The function applies the same steps to `x² + y² + Dx + Ey + F = 0`: the centre is `(−D/2, −E/2)` and `r² = (D/2)² + (E/2)² − F`. The sign of r² decides between a circle, one point and no points. The fourth row is the lesson's own example, with r² = 25.

The habit to keep: an equation that *looks* like a circle is a circle only after the right side has been checked to be positive.

### Problem 8 (hard): the distance in three coordinates, derived

Show that the distance for a displacement `(Δx, Δy, Δz)` in three perpendicular directions with one unit is `√(Δx² + Δy² + Δz²)`, and compute it for (2, 3, 6) and (1, 2, 2).

**Solution.**

1. *To show:* the formula. *May assume:* the Pythagorean theorem for right triangles; three mutually perpendicular directions with one unit scale; and the solid-geometry fact stated in the coordinate-distance layer: a line perpendicular to two intersecting lines in a plane at their intersection is perpendicular to every line in that plane through that point (Euclid XI.4).
2. Move first within the floor, by Δx and then by Δy. These two moves are perpendicular. Call the straight floor length f. If both moves are nonzero, the floor segment is the hypotenuse with legs `|Δx|` and `|Δy|`, so `f² = Δx² + Δy²`. If one move is zero, f is the absolute value of the other; if both are zero, f = 0. The same squared formula holds in all cases.
3. At the end of the floor move, draw two floor lines parallel to the x- and y-axes. The vertical line through that point is perpendicular to both. The stated solid-geometry fact makes it perpendicular to every floor line through that point, including the line of the floor segment when f is nonzero. (**This uses both the perpendicular-coordinate assumption and the extra geometric fact.**)
4. Call the final straight distance d. If f and Δz are nonzero, the theorem gives `d² = f² + Δz²`. If f = 0, then `d = |Δz|`; if Δz = 0, then d = f. These cases also satisfy that squared formula, including d = 0 when all moves are zero.
5. Substitute step 2 into step 4: `d² = Δx² + Δy² + Δz²`.
6. Take the nonnegative root: `d = √(Δx² + Δy² + Δz²)`.
7. For (2, 3, 6): `f² = 4 + 9 = 13`; `d² = 13 + 36 = 49`; `d = 7`.
8. For (1, 2, 2): `f² = 1 + 4 = 5`; `d² = 5 + 4 = 9`; `d = 3`.

<!-- run:016-22 -->
```python
import math

dx, dy, dz = 2, 3, 6
floor_squared = dx**2 + dy**2
print("floor diagonal squared:", floor_squared, "  floor diagonal:", math.sqrt(floor_squared))
space_squared = floor_squared + dz**2
print("space diagonal squared:", space_squared, "  space diagonal:", math.isqrt(space_squared))
print("math.hypot(2, 3, 6):", math.hypot(dx, dy, dz))

dx, dy, dz = 1, 2, 2
print("displacement (1, 2, 2): squared", dx**2 + dy**2 + dz**2, " distance", math.hypot(dx, dy, dz))
```
<!-- out:016-22 -->
```text
floor diagonal squared: 13   floor diagonal: 3.605551275463989
space diagonal squared: 49   space diagonal: 7
math.hypot(2, 3, 6): 7.0
displacement (1, 2, 2): squared 9  distance 3.0
```

The floor diagonal `√13 ≈ 3.6056` is not a whole number, and the final distance 7 is. Only f² was needed, which is why the two-stage calculation stays in whole numbers. For more coordinates, Euclidean geometry supplies the corresponding fact: each new coordinate direction is perpendicular to every displacement built from the earlier coordinate directions. With that assumption, add one squared component at a time and repeat the Pythagorean step. This gives the length formula used for vectors in machine learning; the three-dimensional argument alone does not prove the higher-dimensional geometric fact.

## Notebook

The companion notebook follows this lesson in the same order: area by counting squares, scaling, the area count behind the Pythagorean theorem, displacement and distance, the circle as a membership test, the effect of units on the nearest record, and the lesson's `math.hypot` program. Every number you can change is marked `# <- edit me`. It draws the six figures of this lesson live, adds a plot of two points with their right triangle that you can move, and ends with five "Try it" exercises with worked answer cells. Open [pq016_geometry_distance_and_similarity.ipynb](../../../notebooks/prereq_steps/pq016_geometry_distance_and_similarity.ipynb); its source of truth is the paired file `pq016_geometry_distance_and_similarity.py` in the same folder.

## Sources

The original source checks are recorded in `runs/prereq_steps_20261208/016_sources_checked.md`. The second repair opened the Python 3.13 math reference again and added sources 11 and 12 below on 2026-12-08; its supporting phrases are recorded in `runs/prereq_steps_20261208/second_pass/016_disposition.md`.

**Primary sources**

1. *math: Mathematical functions* (Python 3.13 documentation, Python Software Foundation). <https://docs.python.org/3.13/library/math.html>. Accessed 2026-12-08. `math.hypot`: "Return the Euclidean norm, `sqrt(sum(x**2 for x in coordinates))`", with support for n-dimensional points since 3.8; `math.dist`: "Return the Euclidean distance between two points p and q"; `math.isqrt`: "the floor of the exact square root of n"; `math.isclose` and its default tolerance; `math.sqrt`; `math.nan` ("not a number"). Used in the steps for the right-triangle relation, coordinate distance, the circle and the Python calculation.
2. *The Python Language Reference, 6. Expressions* (Python 3.13 documentation). <https://docs.python.org/3.13/reference/expressions.html>. Accessed 2026-12-08. "The power operator binds more tightly than unary operators on its left"; "`-1**2` results in `-1`". Used in the common mistake on `-3**2`. The repair pass also checked its unary-minus definition and its rule that sequences compare lexicographically (corresponding items in order), used in the sorting explanation; reopened 2026-12-08.
3. *fractions: Rational numbers* (Python 3.13 documentation). <https://docs.python.org/3.13/library/fractions.html>. Accessed 2026-12-08. A `Fraction` can be constructed "from a string"; `Fraction(1.1)` is not 11/10. Used where exact decimals are built from text.
4. *numpy.linalg.norm* (NumPy 2.5 manual). <https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html>. Accessed 2026-12-08. "Matrix or vector norm"; the default for a one-dimensional input is the 2-norm; an integer `axis` gives the vector norm along that axis. Used in the steps on units and in the investigation.
5. Euclid, *Elements*, Book I, Proposition 47, in the online edition of D. E. Joyce (Clark University). <https://mathcs.clarku.edu/~djoyce/elements/bookI/propI47.html>. Accessed 2026-12-08. "In right-angled triangles the square on the side opposite the right angle equals the sum of the squares on the sides containing the right angle." The classical statement of the theorem that this lesson derives by a different (rearrangement) argument.
6. Euclid, *Elements*, Book VI, Proposition 4, same edition. <https://mathcs.clarku.edu/~djoyce/elements/bookVI/propVI4.html>. Accessed 2026-12-08. "In equiangular triangles the sides about the equal angles are proportional". The classical statement behind "equal corresponding angles give similarity".
7. Lynn Marecek, MaryAnne Anthony-Smith and Andrea Honeycutt Mathis, *Prealgebra 2e*, section 9.3 "Use Properties of Angles, Triangles, and the Pythagorean Theorem" (OpenStax, 2020). <https://openstax.org/books/prealgebra-2e/pages/9-3-use-properties-of-angles-triangles-and-the-pythagorean-theorem>. Accessed 2026-12-08. States that the angles of a triangle sum to 180°, that similar triangles have equal corresponding angles and side lengths in the same ratio, and the Pythagorean theorem. The standard text for the facts used in the steps on similarity and on the right-triangle relation.
8. Jay Abramson, *College Algebra 2e*, section 2.1 "The Rectangular Coordinate Systems and Graphs" (OpenStax, 2021). <https://openstax.org/books/college-algebra-2e/pages/2-1-the-rectangular-coordinate-systems-and-graphs>. Accessed 2026-12-08. "Derived from the Pythagorean Theorem, the distance formula is used to find the distance between two points in the plane", with the distance and midpoint formulas. Used in the steps on coordinate distance.
9. *Preprocessing data* (scikit-learn 1.9 user guide, section on standardization). <https://scikit-learn.org/stable/modules/preprocessing.html>. Accessed 2026-12-08. "If a feature has a variance that is orders of magnitude larger than others, it might dominate the objective function and make the estimator unable to learn from other features correctly as expected." Used in "Why a researcher cares" for the section on units. scikit-learn is not installed for this lesson and no snippet uses it.
10. Ashish Vaswani and seven co-authors, *Attention Is All You Need* (arXiv:1706.03762, submitted 12 June 2017). <https://arxiv.org/abs/1706.03762>. Accessed 2026-12-08 (abstract page: title, authors and date). The paper whose model `code/transformer.py` implements; cited for identification only. The two square-root factors are quoted from the repository's code, not from the paper.
11. Euclid, *Elements*, Book XI, Proposition 4, in D. E. Joyce's online edition (Clark University). <https://mathcs.clarku.edu/~djoyce/elements/bookXI/propXI4.html>. Opened 2026-12-08 for the second repair. Its proof concludes: "Therefore FE is at right angles to GH drawn at random through E." This supplies the line-to-plane perpendicularity fact used in the coordinate-distance layer and Problem 8.
12. *Common pitfalls and recommended practices*, "How to avoid data leakage" (scikit-learn user guide). <https://scikit-learn.org/stable/common_pitfalls.html#how-to-avoid-data-leakage>. Opened 2026-12-08 for the second repair. The guide warns that fitting transformations to all data can make an evaluation too optimistic. Used to qualify the evaluation warning in the units section.

**Secondary sources to expand with**

- D. E. Joyce's online edition of Euclid's *Elements* (the site of sources 5 and 6) gives every proposition with a diagram and commentary: the original route from axioms to the Pythagorean theorem.
- OpenStax *Prealgebra 2e*, chapter 9 (the book of source 7): many more routine exercises on perimeter, area, volume and similar figures.
- The repository's own [Classical ML foundations](../../../tutorial/00_classical_ml_foundations.md), item 11, and [chapter 2 of the tutorial](../../../tutorial/02_math_from_zero.md): where distance and length are put to work on data and on vectors.
- The next lesson, [017 Trigonometry and radians](017_trigonometry_and_radians.md), which measures the angles that this lesson only names.

**Unverified**

- The sentence in the investigation that names the effect "the curse of dimensionality" relies on the repository's own chapter (opened); no external paper on distance concentration was opened today, so none is cited.
- The statement that half-precision floats overflow "above about 65,000" comes from a run on this machine (`np.finfo(np.float16).max` printed `6.55e+04`), not from an opened document.
- The documentation pages for `numpy.random.default_rng`, `numpy.argmin` and NumPy broadcasting were not opened. What this lesson says about them is what the snippets printed with NumPy 2.5.4.

[Previous lesson](015_sequences_sums_and_recurrences.md) · [Next lesson](017_trigonometry_and_radians.md) · [Course map](../../COURSE_MAP.md)
