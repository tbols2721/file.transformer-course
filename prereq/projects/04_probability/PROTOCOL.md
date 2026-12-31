# Exact finite-probability protocol

This protocol fixes the models, arithmetic, expected results, and rejection controls before executing the project. All fixtures are authored examples. No observations are downloaded or sampled, and no parameter is selected from observed results.

## Arithmetic and interfaces

Use Python integers and `Fraction` values for weights and numerical random-variable values, rejecting booleans and floats. A finite model is a nonempty dictionary of outcome labels to nonnegative weights summing to exactly one. Keep zero-weight outcomes. Event arguments identify model outcomes; reject unknown members. Conditioning requires a strictly positive conditioning probability.

Random variables are dictionaries covering exactly the model's outcomes. Joint distributions group outcome tuples, and marginals sum their weights. Expectations, variances, covariances, and independence comparisons are exact rational calculations. A separate finite-record helper computes the centered sum of squares and both denominators, requiring at least two observations for the `m-1` result.

## Declared fixtures and hand criteria

1. **Manufactured-component inspection.** The defect prior is `1/100`; the alarm probability given a defect is `9/10`; the alarm probability given no defect is `1/20`. The four joint weights for `(defect,alarm)`, `(defect,quiet)`, `(sound,alarm)`, `(sound,quiet)` are `9/1000`, `1/1000`, `99/2000`, `1881/2000`. Require total probability of an alarm `117/2000`, posterior defect probability given an alarm `2/13`, and the declared conditional rates. This model does not contain measurements of a real inspection system.
2. **Two independent fair dice.** Give each of the 36 ordered pairs weight `1/36`. Require the sum's counts for values 2 through 12 to be `1,2,3,4,5,6,5,4,3,2,1`; mean `7`; variance `35/6`; both marginal laws uniform; coordinate covariance zero; and joint independence true. Require probabilities sum seven `1/6`, sum at least ten `1/6`, at least one six `11/36`, their last two events' intersection `5/36`, and union `1/3`.
3. **Two fair bits and XOR.** Give `(0,0),(0,1),(1,0),(1,1)` weight `1/4` each. Define X and Y as the bits and Z as their XOR. Require each mean `1/2`, variance `1/4`, every pair independent, and the triple not mutually independent. In particular `P(X=1,Y=1,Z=1)=0`, whereas the product of the three probabilities is `1/8`.
4. **Dependence with zero covariance.** Let X be uniform on `{-1,0,1}` and Y=X². Require `E[X]=0`, `E[Y]=2/3`, variances `2/3` and `2/9`, covariance zero, and independence false. The cell `(X=0,Y=0)` has mass `1/3`, different from the marginal product `1/9`.
5. **A finite record and two divisors.** For `[1,2,4]`, require count three, mean `7/3`, centered sum `14/3`, empirical-distribution variance `14/9`, and sample variance with divisor `m-1` equal to `7/3`. The observed computation alone does not establish an estimator's expectation or future predictive quality.

## Deliberate rejection controls

Reject the claim that pairwise independence of the XOR variables implies mutual independence: its explicit three-way cell violates factorization. Reject the claim that zero covariance proves independence: the square example violates a joint cell. Reject using divisor `m` for the quantity defined with divisor `m-1`: `14/9` differs exactly from `7/3`. These are mathematical counterexamples and a definition check, not modifications that secretly corrupt the main implementation.

All declared equalities and inequalities must hold exactly. There are no floating-point tolerances. Unit checks independently exercise hand event/conditioning calculations, missing joint cells, projection to marginals, degenerate variables, preservation of inputs, invalid models/domains, and the independence distinctions. Zero-probability conditioning must raise `ValueError`, including for a nonempty event consisting entirely of zero-weight outcomes.

## Recorded evidence and limits

The CLI prints rational outputs as strings and laws as records with typed outcome encodings, so tuple keys and numerical labels are not silently flattened into JSON object names. Record all models, comparison gates, rejection controls, Python/platform metadata, and SHA-256 hashes of `probability.py`, `test_probability.py`, and this protocol. Include no timestamp or timing in the result. Repeated execution and execution from an external working directory must agree with the saved evidence.

`probability.py --check` diagnoses source/runtime mismatches before comparing the full saved artifact. The exact arithmetic is independent of rounding, while the evidence file also intentionally records its execution environment. Fractions and Cartesian enumeration can consume substantial resources on large inputs; this is a small finite reference, not a scalable inference system.

These computations give no sampling, real-device calibration, generalization, law-of-large-numbers, central-limit-theorem, or statistical-inference evidence. The chosen weights are model assumptions. Conditional independence, continuous measures, densities, and population-estimator guarantees require their own definitions and results beyond this project.
