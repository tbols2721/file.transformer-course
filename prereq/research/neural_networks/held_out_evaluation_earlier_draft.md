# Earlier draft: datasets and held-out evaluation

This is a retained earlier treatment, outside the delivered numbered chapter
inventory. Study the independently accepted
[canonical chapter 07](07_minibatches_and_held_out_evaluation.md) and its
[verified laboratory](generalization/README.md) for current evidence. The original
explanations, exercises and solutions follow unchanged below.

---

# 07 Datasets, minibatches, and held-out evaluation

## Prerequisites

Complete [array reverse mode](06_array_reverse_mode.md), [the Adam tutorial](../../documents/02_adam/TUTORIAL.md), [058 on concentration and fixed-sample bounds](../../lessons/06_probability/058_concentration_and_laws_of_large_numbers.md), [059 on batching](../../lessons/07_scientific_python/059_iterators_generators_and_batching.md), and [064 on numerical contracts](../../lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md). You should be able to differentiate a mean loss, explain Adam's parameter and moment state, and distinguish a random-variable model from one numerical realization. This chapter introduces dataset roles, model selection, and evaluation; it does not assume prior machine-learning vocabulary for them.

The [runnable laboratory](generalization/README.md) uses the existing CPU NumPy environment. It trains beyond the four XOR rows while retaining a small, completely specified target. Its [protocol](generalization/PROTOCOL.md) predates principal execution. The report (not included in public edition) contains the observations; the teaching derivations below do not depend on which declared candidate wins.

## Learning goals

Distinguish an optimization objective from a population evaluation claim. Derive correct minibatch means and weighted aggregate gradients when the last batch is shorter. Explain the different permissions of training, validation, and test data. Preserve all state needed to resume in the middle of an epoch. Select from a finite declared list without inspecting test performance. Apply the fixed-classifier Bernoulli error bound from 058 with its assumptions, and explain what reproducibility does and does not establish.

## Mental model

A learning experiment has two connected machines. The optimizer changes a parameter vector using designated training rows. The experiment's decision process chooses what to keep and decides when an untouched evaluation is allowed. A correct derivative in the first machine cannot repair an invalid decision process in the second.

Think of every row as a draw with an identity and a role. The row's numerical coordinates answer “what was observed?” Its identity answers “which draw was this?” Its role answers “which decisions may use it?” Two independent draws may have equal coordinates. Conversely, copying one observed row and renaming it does not create a new independent observation.

An epoch is one passage through the training identities. A checkpoint is the information needed to continue that passage and its optimizer exactly. A sealed selection fixes one completed checkpoint before the test factory is called. Here “sealed” means immutable saved bytes plus an interface guard. The public seed and Python objects are not a confidentiality or adversarial security system.

## Speaking the language

| Term or notation | Spoken reading | Meaning here |
| --- | --- | --- |
| Population | “the distribution of possible observations” | The declared rule assigning probabilities to coordinate/label pairs. |
| iid | “independent and identically distributed” | Different draws are independent and follow the same distribution in the mathematical model. |
| With replacement | “a later draw may repeat a value” | Selecting one population point does not remove it from future draws. |
| Dataset | “a finite collection of observed rows” | Inputs, targets, draw identities, and one declared role. |
| `theta`, or θ | “theta” | The 33 trainable real coordinates of this particular network. |
| Hyperparameter | “a setting of the training procedure” | A declared learning rate, batch size, epoch count, or hidden width, rather than a coordinate fitted by the gradient. |
| Empirical risk `L_D(θ)` | “L sub D at theta” | Mean loss on a specified finite dataset D. Here risk means expected or average loss, not a security threat. |
| Population risk `R(θ)` | “R at theta” | Expected loss of this fixed model under the declared population. |
| Minibatch `B_j` | “batch B sub j” | A subset of training draw indices used in one update. |
| Epoch | “one full pass” | Every training identity is used exactly once, in shuffled order. |
| Validation selection | “choose using validation measurements” | Choose one completed candidate using its final validation mean BCE. |
| Held out | “reserved from specified decisions” | Test observations do not influence fitting, rate selection, epoch selection, or protocol changes in this experiment. |
| Leakage | “information crossed a role boundary” | Information reserved for evaluation influenced the fitted or selected model. |
| Generalization | “performance on fresh population draws” | Distinct from reproducing training labels or merely reducing an optimization objective. |
| PRNG | “pseudorandom number generator” | A deterministic state machine used to reproduce a sampling record. |
| Checkpoint | “a saved continuation state” | Parameters, optimizer, sampler, data identity, training budget, and partial logging accumulators. |

A **logit** is the real-valued output before the sigmoid. The decision rule here predicts class 1 for a nonnegative logit and class 0 otherwise. **Binary cross-entropy**, abbreviated BCE, is the differentiable loss already derived in the network chapters. A **classification error indicator** is 1 for a wrong predicted class and 0 for a correct class. BCE and classification error answer different questions.

## A finite population with an explicit target

Let S be the 64 nonzero numbers `{-32,...,-1,1,...,32}/32`. Draw each coordinate independently and uniformly from S. Let X=(X₁,X₂) and let Y=1 when X₁X₂>0, otherwise Y=0. There are `64*64=4096` equally likely input pairs. Exactly 32 coordinate values are positive and 32 are negative, so

```text
P(Y=1) = P(both positive) + P(both negative)
       = (32/64)² + (32/64)² = 1/2.
```

This target resembles XOR's quadrant structure, but the observed rows now vary in both sign and magnitude. The origin and axes are excluded. The known target rule is the data-generating mechanism, not an input supplied to the network. A program using that rule directly would solve this synthetic task; our purpose is to audit learning and evaluation under a specified procedure.

The population is balanced. A finite randomly drawn dataset need not have equal class counts. No class-balanced resampling, overlap removal, or stratification is performed. **Stratification** would impose group counts while constructing a sample; that would be a different sampling procedure and require an appropriate analysis.

The protocol assigns 257 draws to training, 257 to validation, and 738 to test. The ideal model says all draws are independent, including across roles. The implementation uses separate local Python `Random` instances with fixed seeds 1101, 2202, and 3303. These instances do not share mutable state. Their deterministic outputs reproduce this record; separate seeds do not prove mathematical independence. The distinction is essential when interpreting a probabilistic bound. Python documents local generator instances and capture/restore of their state in its [primary random documentation](https://docs.python.org/3.14/library/random.html).

Draw identities such as `train:0` and `test:0` differ even if coordinates coincide. On a finite population, overlap of coordinate values is expected under sampling with replacement. Deleting overlaps after drawing changes the test distribution. Copying training rows into a supposed test sample is different: the copies are no longer fresh draws. Our role checks prevent ordinary workflow mistakes; they cannot prove where a caller obtained an array.

## Which data may affect which decisions?

Training rows determine parameter updates. Each candidate starts with the same 33 parameters, but its own Adam state evolves at one of the three rates `.003`, `.01`, `.03`. Every candidate sees the same epoch permutations. This is a controlled comparison of these finite runs, not proof that one rate is best for other seeds or tasks.

Validation rows determine which completed checkpoint to select. All candidates train for the same 60 epochs. The procedure measures each final validation BCE once and takes the smallest. An exact tie favors the first rate in the declared list. A numerically close but unequal pair is not a tie. There is no validation-based early stopping, best-epoch search, or further tuning.

Test rows determine the final evaluation of the selected checkpoint. They do not choose the rate. No model is retrained on combined train and validation data after selection. The code stores the chosen full checkpoint and validation metadata as canonical JSON bytes, hashes those bytes, then allows a delayed test factory to run once. The test record contains the same selection hash and the access trace.

Selecting the minimum validation loss uses validation information. The winning validation measurement can therefore be optimistic as an estimate of fresh performance: selection tends to favor favorable fluctuations as well as good models. This is a reason to keep a separate test sample, not a claim that the winning measurement must be optimistic in every realized run. Repeatedly redesigning the experiment after reading the test result also uses test information, even when no test row enters a gradient.

## Mean losses and the short final batch

For a fixed dataset D with N rows, define its empirical BCE

```text
L_D(θ) = (1/N) Σ from i=1 to N of ℓ_i(θ).
```

For disjoint batches B₁,...,B_k covering every row, write `n_j=|B_j|` and define `L_j(θ)=(1/n_j)Σ over i in B_j of ℓ_i(θ)`. Because the sum of all n_j is N,

```text
L_D(θ) = Σ from j=1 to k of (n_j/N) L_j(θ),
∇L_D(θ) = Σ from j=1 to k of (n_j/N) ∇L_j(θ).
```

The first equality follows by substituting each batch sum and canceling n_j. The second follows by differentiating a finite sum with θ held fixed and using linearity of differentiation. These are exact real-arithmetic identities. Float64 evaluations may differ slightly because addition is rounded and grouping changes.

If N=257 and batch capacity is 32, then `257=8*32+1`. The last batch has one row. Its loss mean and gradient use divisor 1. Dividing by 32 would scale this update incorrectly. For a fixed-parameter full-dataset audit, the last batch has aggregation weight `1/257`, while each full batch has weight `32/257`.

The principal trainer performs a distinct Adam step on each batch mean. It does not multiply that step's gradient by `n_j/N`. Batch-mean updates and epoch aggregation are different operations. A one-row batch receives one update here; this declared choice can make a short final batch influential. Dropping it, scaling its update, or accumulating gradients until a fixed total size would define another algorithm. None is silently substituted.

During sequential updates, θ changes: the second batch's gradient is evaluated at θ₁, not θ₀. Adam's moments also change. Consequently, nine sequential Adam steps are not equivalent to one full-batch step, and size-weighting the logged batch losses does not reconstruct loss at the final parameters. The laboratory records both the weighted **online** epoch loss evaluated along the update path and the training loss recomputed at one fixed end-of-epoch parameter vector.

Shuffling without replacement ensures exact identity coverage within each epoch. It does not make the successive batches independent. In particular, later parameters depend on earlier batches, and the remaining rows are determined partly by those earlier draws. Do not import the conditional-unbiased-gradient argument for fresh independent sampling into this reshuffling procedure without proving its assumptions. No stochastic-optimization convergence theorem is claimed here.

## State sufficient for exact continuation

A scalar seed describes how a stream began. After consuming values, its current generator state describes where the stream is now. At an interior checkpoint, the trainer retains the current permutation and cursor as well as the state used to draw future permutations. Restoring only the seed may preserve the current batch if the permutation was saved, then diverge at the next epoch.

The other essential state is Adam's parameter vector, first moment m, second raw moment v, accepted-step count t, learning rate, decay coefficients, and epsilon. Resetting moments and time while retaining the parameters restarts the optimizer. Keeping an advanced sampler alongside t=0 is rejected by this laboratory's consistency check. A state fingerprint also binds the checkpoint to the exact training arrays, labels, identities, and role. A fingerprint detects accidental mismatch; it is not proof of statistical independence or authenticity against an attacker who can replace both data and hash.

The checkpoint contains epoch target, batch size, current epoch index, permutation, cursor, generator state, and the partial epoch's loss sum and row count. Past emitted log rows are not needed to calculate future updates. Saving the partial accumulators is needed to reproduce the next completed epoch's logged online mean. Copies prevent mutation of the returned state dictionary from changing a live trainer.

At step 137, `137=15*9+2`: fifteen epochs and two batches of epoch sixteen are complete. The cursor is 64, the partial count is 64, and 403 updates remain in the 540-update run. Each candidate is restored from a JSON round trip at this point. Every remaining batch record and final state must match exactly in the recorded runtime. Exact replay across arbitrary Python, NumPy, BLAS, architecture, or algorithm changes is not promised.

## A prespecified bound for one selected classifier

Let h be the selected fixed classifier. For a fresh row `(X,Y)`, define `E=1{h(X)≠Y}` and `p=P(h(X)≠Y)`. The braces mean “the indicator of the stated condition.” Thus E is Bernoulli with expectation p. If test errors E₁,...,E_n are independent draws of E, their sample mean `p_hat=(1/n)Σ E_i` is the observed error rate.

Lesson 058 gives the bounded-variable inequality

```text
P(|p_hat-p| >= r) <= 2 exp(-2 n r²).
```

To make the right side δ, take natural logarithms and solve: `r=sqrt(log(2/δ)/(2n))`. For δ=.05 and desired radius at most .05, require `n >= log(40)/(2*.05²)`, hence the prespecified integer n=738. Report the interval `[max(0,p_hat-r), min(1,p_hat+r)]`. Clipping uses the fact that a probability lies in [0,1].

Why does selecting on validation not invalidate this particular test bound? Condition on all training and validation information and the training procedure's randomness. Once those are fixed, the selected h is fixed. Under the ideal model, the fresh test draws remain iid from the same population. Apply the bound conditionally for that h; averaging the conditional failure probabilities preserves the same upper bound δ. Test-based selection would break this argument. The finite-population construction keeps this reasoning within the finite probability framework already taught.

The coverage statement concerns repetitions of the sampling procedure. It does not mean that, after seeing one interval, a fixed unknown p has posterior probability .95 of lying in it. It does not guarantee this particular deterministic pseudorandom sample represents every feature of the population. A shift in the population, dependence between test observations, adaptive test reuse, or choosing sample size after looking at errors requires another analysis.

BCE is not a Bernoulli variable and has no universal upper bound of 1. For example, a confidently wrong logit can incur a large loss. On this finite input population a particular fixed finite model has a finite maximum BCE, but using it would require establishing a suitable bound and deriving the corresponding inequality. This experiment applies the [0,1] Hoeffding radius only to classification error and reports BCE descriptively.

## Translation practice

Read `Σ_j (n_j/N)∇L_j(θ)` aloud as “sum each batch gradient at the same theta, weighted by its fraction of all rows.” The phrase “at the same theta” is part of the claim. Read `argmin_j L_validation(θ_j)` as “choose the candidate index with the smallest validation mean loss,” using the declared tie rule. Read “conditioning on selection information” as “hold fixed everything used to decide which model to test.” Read “the test gate was called once” as a statement about this invocation's recorded workflow, not a promise that nobody can ever rerun public code.

Translate “the seed is 5401” into “initialize one local shuffle generator from 5401.” Translate “resume” into “restore its current state and sampler position as well as Adam, then continue.” Translate “all examples were used” into the auditable statement “each epoch's concatenated index list is a permutation of 0 through 256.”

## Worked examples

**Unequal means.** Seven fixed per-row losses are `(1,2,3,4,5,6,7)`. Batches of sizes 3,3,1 have means 2,5,7. The equal average of batch means is `14/3`, whereas the dataset mean is 4. Weighting gives `(3*2+3*5+1*7)/7=28/7=4`. The same argument applies separately to each coordinate of a gradient.

**Unequal gradient coordinates.** Suppose three batch gradient vectors at a fixed θ are `(1,2)`, `(3,-1)`, and `(8,4)`, with sizes 3,3,1. Their aggregate is `((3+9+8)/7,(6-3+4)/7)=(20/7,1)`. Averaging the three vectors equally produces `(4,5/3)` and incorrectly gives the singleton batch the same total weight as three observations.

**Selection.** Suppose declared candidates A,B,C have validation BCE .30,.25,.25. B wins because it is the first exact minimum. If C's test accuracy is secretly available and larger, using it to replace B changes the selection procedure and consumes evaluation information. The test gate is intended to prevent that ordinary path, not excuse an outside peek.

**A conditional error interval.** Suppose a selected model makes 37 errors on the prespecified 738 test rows. Then `p_hat=37/738≈.05014`, and `r=sqrt(log(40)/1476)≈.04999`. The clipped interval is approximately `[.00014,.10013]`. These numbers are a worked illustration, not the observed experiment. The bound estimates population classification error under the iid model; it does not bound the model's BCE.

**Exact runtime evidence.** From this checkout, run the verifier below. It tests small fixtures, runs the fixed candidates, selects using validation, invokes the principal test factory once, and compares the entire source-hashed record. It recomputes the same declared experiment; it does not produce a fresh independent statistical replicate.

```console
/home/learner/file.oai/.venv/bin/python /home/learner/file.oai/research/neural_networks/generalization/verify.py --check
```

The expected successful final lines are `PASS: 22 tests, 10 numerical comparison groups, 8 defect controls` and `PASS: exact saved evidence replay`. A changed source, runtime, test inventory, or numerical result causes failure rather than silently accepting stale evidence. For a distinct exploratory experiment, keep a separate protocol and artifact and label its changed choices; do not overwrite this record after searching for a favorable outcome.

## Exercises

1. Count the population's positive-label and negative-label points. Explain why a 257-row sample cannot have exactly half its rows in each class.
2. Two rows have coordinates `(.5,-.25)`, but identities `train:8` and `test:20`. Explain when this is valid and when it represents a copied observation rather than a fresh draw.
3. A developer deletes test points whose coordinates appeared in training. State which sampling assumption changes and why disjoint identities did not require this deletion.
4. Derive the weights and number of updates for N=257, batch capacity 32, and 60 epochs. State the short batch's loss divisor.
5. For batch sizes 3,3,1 and means 2,5,7, compute the correct dataset mean and the unweighted mean. Explain the weighting error in terms of individual rows.
6. Use linearity of differentiation to derive the full-gradient aggregation identity. State exactly what must be fixed for it to apply.
7. At fixed θ, batches of sizes 2,2,1 have gradients `(1,0)`, `(0,2)`, `(5,5)`. Calculate their dataset gradient and the unweighted average.
8. Explain why an epoch of sequential Adam updates is not one full-batch Adam update, even if every row appears once. Identify two changing quantities.
9. A log labels its mean of pre-update batch losses “loss of the final model.” Diagnose the problem and describe the additional evaluation needed.
10. List enough state to resume exactly after update 137. Compute completed epochs, current cursor, and remaining updates. Explain why old log rows need not be inside the checkpoint.
11. A restore keeps θ, m, v, t, the permutation, and cursor but reinitializes the shuffle seed. Explain why divergence may wait until the next epoch and name the missing state.
12. Candidates in order A,B,C have final validation BCE .41,.39,.39. Which wins? What if C's value is .389999999999? What if A's training accuracy is greatest?
13. Give three ways to leak test information without differentiating a test loss. Explain how each changes the selected model or procedure.
14. Derive the minimum integer test size for a Hoeffding radius at most .05 with δ=.05. Explain why this sample size must be fixed before observing test errors for the stated argument.
15. A selected classifier makes 0 errors on 738 rows. Give the bound's interval and explain why the observation does not establish zero population error. Is the same interval a bound on mean BCE?
16. Explain why conditioning on train/validation selection permits the error bound for the selected classifier. Explain what fails if the best of the three test accuracies is chosen instead.
17. Design two independent assertions for the one-use gate, including factory invocation counts. Explain why a public seed and an underscore-prefixed attribute still do not create a security boundary.
18. The source-hashed replay passes exactly and the selected model has low observed test error. State one implementation conclusion, one statistical conclusion with assumptions, and three conclusions the evidence does not support.

## Worked solutions

1. Same-sign pairs number `32*32+32*32=2048`; opposite-sign pairs also number 2048. A sample count is an integer. Half of 257 is 128.5, so exactly balanced counts are impossible for that size. Population balance specifies probabilities, not fixed sample counts.

2. It is valid if each row resulted from its own independent population draw under the stated model. With replacement, equal values may recur. If `test:20` was created by copying `train:8`, changing its identifier does not make the observation independent. Role/identity bookkeeping alone cannot establish provenance.

3. The accepted test values would be conditioned on avoiding coordinates seen in the training sample. Their distribution would depend on training and differ from the originally uniform 4096-point population. Fresh draw identities, not globally unique coordinates, express the intended split. Deletion is not a neutral cleanup.

4. There are eight full batches and one singleton, hence nine updates per epoch and 540 updates total. For fixed-θ aggregation, full batches have weight `32/257` and the singleton `1/257`; these sum to 1. The singleton's own loss mean uses divisor 1. The actual optimizer differentiates each batch mean and performs nine steps, not one weighted aggregate step.

5. Correct: `(3*2+3*5+7)/7=4`. Unweighted: `(2+5+7)/3=14/3`. In the unweighted mean, each row in a three-row batch has weight `1/9`, while the singleton has weight `1/3`; a proper seven-row mean assigns every row `1/7`.

6. Substitute `L_j=(1/n_j)Σ_i∈B_j ℓ_i` into `Σ_j(n_j/N)L_j`; each row's coefficient becomes `1/N`. Differentiate this finite sum to obtain `∇L_D=Σ_j(n_j/N)∇L_j`. The batches must form a disjoint complete partition, and all loss/gradient evaluations must use the same θ, loss definition, and observations. If θ changes from batch to batch, the substitution no longer represents one function evaluation at θ.

7. The weighted vector is `[2(1,0)+2(0,2)+(5,5)]/5=(7/5,9/5)`. The unweighted average is `(6/3,7/3)=(2,7/3)`. Both coordinates differ. A checker that tests only the first coordinate in a larger model could miss other errors, so the laboratory compares all 33 coordinates.

8. Parameters change after the first update, so subsequent gradients are evaluated at different points. Adam's moments and accepted-step count also change after each batch. Its coordinate division is nonlinear in the evolving second-moment state. Complete row coverage establishes coverage, not equivalence of these update sequences.

9. Pre-update losses along the path describe the sequence of visited models. Weighting by row counts makes a well-defined online average, but it does not replace those changing parameters with the final vector. Recompute every training row's loss at the one fixed final vector and average them to report final-model training loss. Preserve both labels if both quantities are useful.

10. Save θ,m,v,t and Adam hyperparameters; training fingerprint; epoch target and batch size; current permutation, epoch, cursor and RNG state; partial weighted loss sum/count. Since `137=15*9+2`, 15 epochs are complete, the cursor is 64 in epoch 16, and 403 updates remain. Earlier logs need not affect future computation; retain them separately as evidence. Partial accumulators do affect the next epoch-end log, so they must be restored for exact suffix records.

11. The saved current permutation can still supply the remaining current-epoch batches correctly. When a new permutation is needed, a restarted generator consumes random values from the wrong point. Save and restore `getstate()` output through `setstate()` as well as the permutation/cursor. A seed describes an initial state, not the current one.

12. B wins the exact tie because it appears first. In the second case C wins: .389999999999 is strictly smaller than .39, and the declared rule has no approximate tie tolerance. A's training accuracy does not change the choice because final validation mean BCE is the selection criterion. Altering that criterion after seeing results would change the protocol.

13. Selecting the learning rate with the best test error uses test observations in rate selection. Choosing the best epoch after reading each epoch's test loss uses them in stopping/checkpoint selection. Repeatedly changing the architecture or seed after disappointing test results uses them in experiment design. None requires a backward pass on test data; each makes the final choice depend on evaluation information.

14. Solve `sqrt(log(2/.05)/(2n))<=.05`: square both nonnegative sides, multiply by `2n`, and divide by `.05²` to get `n>=log(40)/.005≈737.776`. The smallest integer is 738. The stated bound is for a prespecified fixed sample size. Stopping when an observed interval or accuracy looks good requires an analysis that accounts for that data-dependent stopping rule.

15. Here `p_hat=0`, so clipping gives `[0,sqrt(log(40)/1476)]`, approximately `[0,.04999]`. A nonzero-error classifier can make no mistakes on a finite sample. This is a coverage procedure, not a deduction that the realized p is zero or a posterior probability statement. Mean BCE is a different, generally unbounded random quantity; the Bernoulli error interval does not apply to it.

16. Given all selection information, the chosen h is fixed while ideal test draws remain independent of that information and of each other. The conditional failure probability is at most .05 for each such h; averaging preserves at most .05. Choosing the best test score makes h depend on the same errors used in its evaluation. The fixed-h conditional argument no longer has independent untouched test data. A different simultaneous or selection-aware analysis would be needed; it is not supplied by this lab.

17. First, call `evaluate` with an unsealed object and assert rejection with zero factory calls. Second, evaluate a valid sealed selection, call again, and assert rejection with exactly one total factory call. Use a tiny separate fixture for these controls so they do not inspect the principal test draw. A public seed can be regenerated and Python internals can be accessed deliberately. These guards catch ordinary API misuse; they do not enforce secrecy against hostile code.

18. Implementation conclusion: within the recorded runtime, the declared checks, whole-record replay, and selected checkpoint/test trace agree; this is finite evidence rather than proof of every possible execution. Statistical conclusion: under the ideal fresh iid population model and fixed declared procedure, the selected classifier's Bernoulli error interval has the stated coverage guarantee. The evidence does not establish universal superiority of a rate or optimizer, reliable performance under distribution shift, or that all unseen data or future random seeds will match this record. Nor does it prove a PRNG's output is an ideal independent sample.

## Checkpoint

Proceed when you can derive both weighted identities, defend the last batch's divisor, and explain why online and final-model losses differ. You should be able to reconstruct the entire resume state, draw the train→fit, validation→select, test→evaluate information flow, and state the conditional iid assumptions of the error bound without applying it to BCE. Run the laboratory and read its report with those distinctions in mind. This chapter delivers one held-out synthetic study, not a generalization theorem for neural networks or completion of the broader research course.
