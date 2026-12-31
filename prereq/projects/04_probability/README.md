# Exact finite probability: models, conditioning, and dependence

This project asks what follows from a specified finite probability model. It uses exact rational arithmetic to calculate event probabilities, conditional laws, distributions of recorded values, and moments. Two counterexamples separate different meanings of dependence. A final finite record distinguishes two variance divisors.

The models are authored fixtures, not sampled or downloaded observations. Read the [fixed protocol](PROTOCOL.md), predict the answers by hand, then compare with the observed report (not included in public edition) and raw record (not included in this public edition). The implementation uses ordinary functions, dictionaries, lists, and tuples; no object-oriented framework or external package is needed.

## Prerequisites and course position

Begin with [051 Sample spaces, events, and probability](../../lessons/06_probability/051_sample_spaces_events_and_probability.md) and [052 Conditional probability, Bayes, and independence](../../lessons/06_probability/052_conditional_probability_bayes_and_independence.md). Continue the probability stage through finite random variables, [054 Expectation and conditional expectation](../../lessons/06_probability/054_expectation_and_conditional_expectation.md), and [055 Variance, covariance, and correlation](../../lessons/06_probability/055_variance_covariance_and_correlation.md) before treating all the formulas here as established. Python lessons 031–036 supply the programming tools; algebra supplies fractions and finite sums. The [course map](../../COURSE_MAP.md) records the surrounding sequence.

The program calculates small finite instances. Its output does not prove sampling theorems or establish the accuracy of a model for a real device. The sample-variance fixture calculates a definition; an unbiasedness theorem additionally needs a specified sampling model and its hypotheses.

## Run and inspect

From the course root:

```bash
uv run --offline python projects/04_probability/probability.py
uv run --offline python projects/04_probability/probability.py --check
uv run --offline python projects/04_probability/test_probability.py
```

The first command prints JSON. The second recomputes the experiment and checks it against the saved evidence without overwriting it. The third runs ten test methods, including hand cases, invalid inputs, and complete CLI execution from an external working directory. A successful evidence check prints `PASS: exact probability experiment and saved evidence match`.

The result records SHA-256 hashes of the program, tests, and protocol, plus Python/platform metadata. Source or runtime mismatches are reported before whole-result differences. Exact arithmetic avoids floating-point rounding, but the saved artifact deliberately also identifies the environment that produced it. Investigate a mismatch before replacing evidence.

## Interface and exactness contract

A model is a nonempty plain dictionary mapping outcomes to weights. Weights must be `int` or `Fraction`, excluding booleans, nonnegative, and sum to exactly one. The validator copies valid input; it rejects invalid totals rather than silently normalizing them. Use `Fraction(1,3)`, not a floating approximation to one third.

Outcome labels may be strings, exact numbers, or tuples recursively containing these kinds of labels. Boolean and floating-point labels are excluded too. As with Python dictionary keys, numerically equal integer and rational labels name the same outcome. A numeric label `1` and the string label `"1"` are different outcomes.

Validation inspects the dictionary it receives. If Python already merged equal keys while that dictionary was built, the original entries cannot be recovered or diagnosed from the surviving mapping. Keep outcome labels distinct before constructing the model.

An event is a set, frozenset, list, or tuple of known outcomes. Duplicate members in a list still denote a set event, so they do not add probability twice. An empty event is valid; an unknown member is an error, even if that member would disappear in a later intersection. For a tuple-valued outcome, supply a collection containing that tuple.

A numerical random variable is a plain dictionary with exactly the model's outcome keys and exact integer/rational values. It must cover zero-weight outcomes too. Its values may be negative; only probability weights must be nonnegative. All public calculations preserve their input containers.

| Function | Result and boundary |
| --- | --- |
| `validate_model(model)` | A fresh dictionary of `Fraction` weights |
| `probability(model,event)` | Sum of event weights |
| `conditional_probability(model,event,given)` | Intersection probability divided by the conditioning probability |
| `condition(model,given)` | A new law restricted to the given event, retaining any zero-weight members within it |
| `pushforward(model,variable)` | Law of the variable's recorded values |
| `joint_law(model,variables)` | Law with tuple-valued keys; a nonempty list/tuple of variables is required |
| `marginal(joint,axis)` | Law of one coordinate; numeric tuple keys must have equal positive length |
| `expectation`, `variance`, `covariance` | Exact finite weighted sums; covariance takes two variable maps |
| `events_independent(model,left,right)` | Independence of this pair of events |
| `independent(model,variables)` | Mutual independence of at least two random variables |
| `pairwise_independent(model,variables)` | Independence of every pair in a family of at least two variables |
| `sample_summary(values)` | Count, mean, centered sum, and both variance divisors for at least two observations |

Conditioning on probability zero raises `ValueError`, including a nonempty event of zero-weight outcomes. A variable used with a restricted conditional model must be restricted to that model's keys as well. A joint law made from one variable still has one-component tuple keys; `marginal(...,0)` returns its scalar-value law. An axis is a zero-based nonboolean integer.

Joint independence checks the full Cartesian collection of represented values, treating an absent joint cell as zero. It compares each cell with the product of marginal probabilities. Checking only covariances or pairs of variables would be a different condition. The implementation enumerates these cells, so increasing the number of variables can quickly become expensive.

Rational result values are strings such as `"2/13"` or `"0"`; counts used as metadata and Boolean gates retain JSON's integer/Boolean types. Laws use arrays of records rather than JSON object keys. Each outcome carries a type tag (`label`, `rational`, or `tuple`) so numerical labels, textual labels, and tuple structure remain distinct. Exact comparisons occur before encoding; for example a computed `Fraction(1)` and a hand integer `1` compare equal even though their displayed JSON forms differ.

## Task 1: interpret an alarm through a joint model

The component model assigns defect probability 1/100, alarm probability 9/10 among defective components, and alarm probability 1/20 among sound ones. Its four weights are:

| Outcome | Probability |
| --- | ---: |
| Defect and alarm | 9/1000 |
| Defect and quiet | 1/1000 |
| Sound and alarm | 99/2000 |
| Sound and quiet | 1881/2000 |

They sum to one. The two alarm rows have total probability `9/1000+99/2000=117/2000`. Restricting to those rows and dividing by that total gives posterior defect probability `2/13`; the sound probability is `11/13`.

A hand counting representation uses 2000 equally weighted model units: 20 defective units, of which 18 alarm; 1980 sound units, of which 99 alarm. Among the 117 alarm units, 18 are defective. These counts represent the stipulated rational weights; they are not a simulated trial or an actual observed factory batch.

The sensitivity 9/10 conditions on a defect. The posterior 2/13 conditions on an alarm. Reversing the condition changes the denominator and the question. The program also reconstructs the alarm probability by summing the two conditional-rate contributions, checking total probability independently of the direct event sum.

## Task 2: move from outcomes to random-variable laws

The dice model has 36 ordered pairs, each with weight 1/36. Both face values are variables on that same model; their sum is a third variable. `pushforward` groups pairs by their sum. For sums 2 through 12 the multiplicities are:

```text
1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1.
```

Divide each by 36 to obtain the sum law. Its mean is seven and its variance is 35/6. Each individual face has mean 7/2 and variance 35/12. The coordinate covariance is zero, and the joint law factors, so summing the individual variances gives 35/6. The direct centered-sum calculation verifies the same value.

The event “sum at least ten” has probability 1/6, “at least one six” has probability 11/36, and their intersection has probability 5/36. Their union therefore has probability 1/3. The event operations concern sets of pairs; the distributions concern weights collected under a map. A marginal is another such grouping, retaining just one joint coordinate.

Uniform individual faces alone would not establish a uniform pair model. This project declares the full joint weights first, then verifies their factorization. It does not infer physical independence from finite counting.

## Task 3: separate pairwise independence, mutual independence, and covariance

Take two uniform bits X,Y and let Z be their XOR. The four equally weighted triples are `(0,0,0)`, `(0,1,1)`, `(1,0,1)`, and `(1,1,0)`. Each pair has all four bit pairs equally weighted. Thus every pair is independent, while the full triple is not: the probability of `(1,1,1)` is zero, whereas multiplying the three individual one-probabilities gives 1/8.

Now take X uniform on −1,0,1 and Y=X². Then `E[X]=0`, `E[Y]=2/3`, and `E[XY]=E[X³]=0`, giving covariance zero. Nevertheless `P(X=0,Y=0)=1/3`, while `P(X=0)P(Y=0)=1/9`. The two variables are dependent. Covariance measures one weighted product of centered values; it does not test every joint event.

These are deliberate mathematical rejection controls. A program or argument that substitutes pairwise independence for mutual independence, or zero covariance for independence, should fail them exactly. They do not require random sampling or a numerical tolerance.

## Task 4: identify which variance a finite record defines

For the record `[1,2,4]`, the mean is 7/3. The centered deviations are −4/3, −1/3, and 5/3, whose squares sum to 14/3. Dividing by the count three gives 14/9, the variance of the empirical distribution assigning each record position weight 1/3. Dividing by `m-1=2` gives sample variance 7/3.

Both numbers are legitimate for their respective definitions. Using divisor m when asked for the `m-1` statistic answers a different question. The rejection control checks that mismatch. It does not declare the empirical variance invalid, nor prove an unbiasedness property from this one record. Such a property is an expectation over a specified family of repeated samples.

## Exercises and checkpoint

1. Derive the four inspection weights from the three declared rates. Explain why a zero-probability alarm would make the posterior undefined under this interface.
2. Recover a dice marginal by summing its joint-law rows and recover the sum law by a different grouping. Explain why neither operation merely counts distinct recorded values.
3. List all four values for each pair of XOR variables. Then exhibit the three-way factorization failure without relying on covariance.
4. Compute the square example's two variances, obtaining 2/3 and 2/9. Identify a joint event that rules out independence.
5. Recompute both variance divisors for `[1,2,4]`. Under the transformation `3x+2`, explain why either variance multiplies by nine.
6. Give a valid finite model with a zero-weight outcome. Explain why an event containing only that outcome is a legitimate event but cannot be a conditioning event here.

## Worked solutions

1. Multiply each condition's prior by its conditional alarm or quiet probability: `(1/100)(9/10)=9/1000`, `(1/100)(1/10)=1/1000`, `(99/100)(1/20)=99/2000`, and `(99/100)(19/20)=1881/2000`. The alarm total is 117/2000, so its defect posterior is 2/13. A zero alarm probability would make the conditional ratio divide by zero.
2. Each fixed first face has six pair outcomes of weight 1/36, giving marginal mass 1/6. Grouping by the sum instead gives the eleven multiplicities displayed above; for example six different pairs produce seven. Counting labels alone discards these unequal group sizes.
3. XY has all four bit pairs with weight 1/4. For XZ, the four original outcomes produce `(0,0),(0,1),(1,1),(1,0)`; YZ also produces all four pairs once. Every pair therefore factors. The triple `(1,1,1)` has mass zero, whereas its marginal product is 1/8, disproving mutual independence.
4. X has mean zero and second moment 2/3, so its variance is 2/3. Y has mean 2/3 and second moment 2/3, giving variance 2/3−4/9=2/9. The event X=0,Y=0 has probability 1/3 instead of the factorized value 1/9.
5. The original centered sum 14/3 gives 14/9 with divisor three and 7/3 with divisor two. The transformed record is `[5,8,14]`, with mean nine and centered sum 42. Its variances are 14 and 21, respectively, each nine times the original. Translation cancels in centered deviations and scaling by three squares to nine.
6. Give outcomes `a,b` weights one and zero. The event `{b}` is a nonempty valid event of probability zero. Its conditional law cannot be formed by dividing its zero weight by its zero total; the interface correctly rejects that request.

Before moving on, state the experiment, its weights, the event or variable being evaluated, and the relevant denominator. The hand derivations and exact checks in [test_probability.py](test_probability.py) establish consequences of finite models, with no evidence about generalization, central-limit approximations, or the validity of a real sampling mechanism.
