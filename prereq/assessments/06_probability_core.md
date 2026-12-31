# Probability core assessment

## Prerequisites and instructions

Complete probability lessons 051–058, the earlier counting and linear-algebra lessons, and calculus through definite and improper integration. This assessment uses exact mathematical models. Every numerical fixture below is stipulated for the problem; none is a claim about observed data or a real system.

Work independently before opening the [worked solutions](06_probability_core_solutions.md). State sample spaces, supports, conditioning denominators, and theorem assumptions. Preserve exact fractions, radicals, and exponential expressions. A correct number without a justified model or valid argument is incomplete. No simulation or Python is required.

The 24 multipart problems test transfer to new examples. Unless stated otherwise, random variables are real-valued, all finite sample spaces allow every subset as an event, and trigonometric or calculus conventions are those of the earlier course.

## Models events and recorded values

1. **Normalize before calculating.** On Ω={0,1,2,3}, propose weights p(k)=c(k+1). Determine c and justify that this is a probability model. Let A be the even outcomes and B the outcomes at least two. Find P(A), P(B), P(A∩B), P(A∪B), and P((A∪B)ᶜ). Derive the union identity using disjoint pieces. Now add outcome four with weight zero. Does that change any original event probability? Construct two nondisjoint events whose intersection has probability zero.

2. **Countable weights and finite truncation.** A positive-integer variable N has masses p(n)=3/4ⁿ, n≥1. Prove normalization, find P(N even), and derive P(N>m) for integers m≥0. Explain why the first m masses alone are not a normalized finite model. Prove there is no countably additive uniform probability on all positive integers, treating positive and zero common singleton weights separately. Identify exactly where countable additivity enters.

3. **Two alarms do not reverse their own condition.** A manufactured-component model has defect prior 1/20, alarm probability 4/5 given a defect, and alarm probability 1/10 given a sound component. Construct the four-cell joint table. Find the alarm probability, the defect probability given an alarm, and the defect probability given no alarm. Two tests have those same rates and are independent conditional on the component's defect state. Find the probability both alarm and the posterior defect probability given both alarms. Are the two alarm events unconditionally independent? Demonstrate your answer with joint and marginal probabilities.

4. **A ternary dependence trap.** X and Y are independent and uniform on {0,1,2}; define Z to be the remainder of X+Y after division by three. Describe the nine equally weighted outcomes. Prove every pair among X,Y,Z is independent, then disprove mutual independence with one three-coordinate cell. Given Z=0, find the conditional law of (X,Y) and determine whether X and Y remain independent. Explain why pairwise and conditional independence statements answer different questions.

5. **CDF endpoints and a many-to-one map.** X has masses 1/5,3/10,2/5,1/10 at −2,0,2,5 respectively. Give its complete piecewise CDF. Find P(0<X≤2), P(0≤X<2), P(X≥2), and the jump at zero. Derive the PMF of X². If a new zero-weight outcome is assigned X=7, what happens to X's image, its positive-mass discrete support, and its CDF? Explain right continuity at a mass point using decreasing events rather than a drawing.

6. **One joint table, several questions.** The joint masses of X∈{−1,1} and Y∈{0,2,4} are the following entries divided by twelve:

   | X \\ Y | 0 | 2 | 4 |
   | --- | ---: | ---: | ---: |
   | −1 | 1 | 2 | 1 |
   | 1 | 2 | 1 | 5 |

   Find both marginals, the law of X given Y=2, and the law of Y given X=1. Find the complete law of X+Y. Does the table factor? Explain why testing only cell (−1,0) would miss the answer. What does the ordinary conditional-PMF formula say about conditioning on Y=9?

7. **Convolution depends on a coupling.** X takes one with probability 2/5 and zero otherwise; Y takes two with probability 1/3 and zero otherwise. Under independence, derive the law of X+Y. Now construct a joint law with the same marginals that gives the largest possible probability to (X=1,Y=2), and calculate its sum law. Prove that your chosen joint cell cannot be larger. Which sum probability directly shows why the two marginals alone were insufficient?

## Expectations information and dispersion

8. **A dependent count with a simple mean.** Choose a permutation of {1,2,3,4,5} uniformly among all 5! permutations. Let I_i indicate that position i contains i, and let C count such fixed positions. Compute E[C] by indicators. For distinct i,j, compute E[I_i I_j] by counting. Use C(C−1) to find Var(C), explaining why independence of the indicators was not assumed. Can C equal four? Explain why the expected count does not determine the possible or most frequent counts.

9. **Conditional means require probability-weighted groups.** Outcomes a,b,c,d have weights 1/10,2/10,3/10,4/10 and X values −1,2,4,7. Let the coarse partition be A={a,b}, B={c,d}. Compute both cell probabilities and cell means, the conditional-mean random variable Z, and E[Z]. Compare with the unweighted average of the two cell means. Refine the partition to {a},{b},{c,d}, compute its conditional variable, and verify the nested tower identity when that information is coarsened again. For H equal to two on A and minus one on B, verify E[HZ]=E[HX].

10. **What the conditional mean removes.** Continue problem 9. Compute the two conditional variances of X, their probability-weighted mean, Var(Z), and Var(X). Verify total variance numerically. Then prove the finite-partition identity by expanding `X−E[X]=(X−Z)+(Z−E[X])` and showing why the cross term has expectation zero. Is X−Z orthogonal in this expectation sense to every random variable? Test H=X. Explain what may be assigned on a zero-probability partition cell without altering these identities.

11. **A covariance matrix encodes all linear combinations.** Let U take −1 and one equally, and V take −2 and two equally, independently. Define X=U+V and Y=2U−V. Compute their means, covariance matrix, and correlation. Find Var(3X+Y) both from the matrix and directly from U,V. For arbitrary a,b, express Var(aX+bY) as a sum of two nonnegative squares; use it to prove the covariance matrix is positive definite. What happens to correlation if Y is replaced by −3Y+5? Is correlation defined if Y is replaced by a constant?

12. **A realized variance and a sampling theorem.** For the stipulated record [0,1,1,4], compute its mean, centered sum of squares, empirical-distribution variance, and the statistic with divisor m−1. For iid X₁,…,X_m with m≥2, mean μ and finite variance σ², prove that the latter statistic has expectation σ² using an identity involving the true mean μ. Identify where independence is used. If instead every X_i is the same shared variable W with positive finite variance, what happens to the statistic and the unbiasedness claim?

13. **Normalization is weaker than moment existence.** Use the countable model in problem 2 and define X=2ᴺ. Calculate E[X] and decide whether E[X²] and Var(X) are finite, justifying every infinite sum. In a separate model, give each pair (sign,n), sign∈{−1,1}, probability `3/(2·4ⁿ)` and set W=sign·4ⁿ. Verify normalization and determine E[W⁺], E[W⁻], and whether E[W] exists. Explain why summing the two signs together at each n does not prove a zero mean.

## Discrete families and their mechanisms

14. **Three binary trials need more than an average rate.** Let three mutually independent Bernoulli trials have success probabilities 1/4,1/2,3/4. Find the full law, mean, and variance of their success count. Compare all three quantities with Binomial(3,1/2). Now make all three trials copies of one Bernoulli(1/2) variable and calculate the resulting law and variance. Identify separately the roles of a common parameter and independence in the ordinary binomial formula.

15. **Name the geometric convention and conditioning event.** T counts trials through the first success in an independent constant-rate mechanism with p=2/5. Derive P(T=4), P(T>5), P(T>8 | T>3), its mean and variance, and the mean number of failures before success. Prove the conditional tail identity from the PMF. Discuss p=1 for the displayed conditioning event and explain why p=0 is not a probability law on the positive finite trial counts.

16. **Poisson sums and a conditional allocation.** Independent counts K₁,K₂ have Poisson parameters 1/2 and 3/2. Find their sum law and P(K₁+K₂=2). By dividing joint probabilities, find the complete conditional law of K₁ given the total is two; do not assume a named conditional distribution without deriving it. Find the conditional mean. Separately, state the fixed-count limit of Binomial(n,2/n) and explain why that limit supplies no declared finite-n accuracy for n=50 or for events whose count threshold changes with n.

17. **Without replacement changes the variance.** A population has nine distinct items, four marked. Choose three uniformly without replacement. Derive the marked-count PMF, mean, and variance. Use ordered draw indicators to compute their pairwise covariance. Compare the count variance with that of three independent Bernoulli(4/9) trials, identifying the finite-population factor. Explain the boundary cases of sampling every item and of a population containing only one item without dividing by zero.

## Densities transformed laws and missing moments

18. **A density height is not an event probability.** Suppose p(x)=c(1−x) on 0<x<1 and zero elsewhere. Normalize it, derive its CDF, and calculate its mean, second moment, variance, and a median. Compare p(1/4), P(X=1/4), and P(0<X≤1/4). Find P(X≤1/4 | X≤1/2). Explain why changing the density's value at x=1/4 does not change the law and why a continuous CDF alone was not proved to guarantee a density.

19. **Asymmetric support changes the number of inverse branches.** Let X~Uniform(−1,2). First find the support and density of V=1−2X. Then derive the complete CDF and piecewise density of Y=X² directly from events. Identify the threshold at which one inverse branch leaves X's support, check normalization, and find P(Y≤1), E[Y], and Var(Y). Are there atoms at zero or one? Explain how the CDF answers this even where the density is unbounded or changes formula.

20. **A nonzero atom cannot be hidden in a density.** Z equals two with probability 1/4 and otherwise has the uniform law on (−1,1). Write its complete CDF, including values at −1,1,2. Find P(Z≥2), P(Z>2), its mean, variance, and a median. State the correct expectation formula for an integrable function g(Z). What total probability would be lost by retaining only the ordinary derivative of the CDF away from its jump? Explain why assigning a large finite density value at two cannot repair it.

21. **A finite mean with infinite variance.** Normalize p(x)=c/x³ for x≥1 and zero below one. Find its survival function, mean, and second moment using truncated improper integrals. Compare the true P(X≥4) with the bound obtained from Markov's inequality. Can the finite-variance Chebyshev proof of the weak law or the finite-valued bounded-variable Hoeffding theorem from 058 be applied to iid samples from this model? Explain why a failed theorem hypothesis does not by itself prove that sample averages fail to converge.

## Concentration convergence and evaluation protocols

22. **Three bounds use different information.** Let X₁,…,X_n be iid Bernoulli(1/4), with average bar_X_n. Apply Markov directly to bound P(bar_X_n≥3/8). Derive the Chebyshev and finite-valued Hoeffding bounds for `P(|bar_X_n−1/4|≥1/8)`, capping each at one. Find the smallest integers certified by these particular two-sided bounds to make that failure probability at most 1/20. For n=8, calculate the exact one-sided probability P(bar_X_8≥3/8) by a binomial sum, and compare it with Markov and the two-sided bounds. Explain why the same-event probabilities need not equal any of the bounds, and why Markov's direct bound does not improve with n here.

23. **Summable failures and a moving-event counterexample.** Assume a common probability space carrying an iid sequence of finite-valued X_i in [−2,3], with mean μ. For ε=1/5, bound the probability that some average with index n≥N has error at least ε by summing Hoeffding tails. Use this bound to show that such errors occur only finitely often almost surely. Then repeat the reasoning at tolerances 1/k to prove almost-sure convergence. State whether the failure events themselves needed independence.

   For a separate construction, take one U~Uniform(0,1) on a common probability space. Every n≥1 has a unique form `n=2^m+j`, where m≥0 and 0≤j<2^m. Define `A_n={j/2^m≤U<(j+1)/2^m}` and Z_n=1_(A_n). Prove Z_n→0 in probability but that Z_n does not converge along any outcome with 0<U<1. Your proof must account for exactly how often an outcome lies in the events within each block. Explain why this does not contradict the strong-law result just proved for iid sample averages.

24. **Selection from a fixed family is a different experiment.** Fix twelve predictors before observing n iid evaluation examples. For each predictor, its error on an example is zero or one; write its true error probability as R_j and its empirical error as hat_R_j. The predictors may make dependent errors on the same example. Derive a simultaneous Hoeffding/union bound for all twelve empirical errors at tolerance 1/10, and find a sufficient integer n for failure probability at most 1/20.

   Choose a predictor minimizing empirical error within this fixed family. On the simultaneous good event, prove that its true error is at most the smallest true error in the family plus 1/5. Was independence between the twelve predictors' error events needed? Explain why the same argument does not automatically cover a new predictor designed after inspecting the evaluation labels, or an unplanned repeated-look stopping rule. Finally identify why duplicating evaluation rows or changing the deployment distribution is a separate failure of assumptions that a nominally larger n does not repair.

## Advancement gate and remediation

Ready answers supply the result, the definitions that identify the object being calculated, and the hypotheses that authorize every shortcut. Before advancing, solve at least one unfamiliar question from each group, reconstruct a proof from event or expectation definitions, and explain a false inference without relying only on a numerical counterexample.

- For problems 1–4, revisit [051](../lessons/06_probability/051_sample_spaces_events_and_probability.md) and [052](../lessons/06_probability/052_conditional_probability_bayes_and_independence.md): normalize the model, preserve conditions, and distinguish kinds of independence.
- For 5–7, revisit [053](../lessons/06_probability/053_random_variables_joint_and_marginal_laws.md): trace inverse images, endpoint masses, and the joint information lost by marginalization.
- For 8–13, revisit [054](../lessons/06_probability/054_expectation_and_conditional_expectation.md) and [055](../lessons/06_probability/055_variance_covariance_and_correlation.md): justify regrouping, use weighted information cells, retain covariance terms, and name moment assumptions.
- For 14–17, revisit [056](../lessons/06_probability/056_bernoulli_binomial_geometric_poisson_and_hypergeometric.md): derive the law from the mechanism and handle parameter boundaries.
- For 18–21, revisit [057](../lessons/06_probability/057_continuous_laws_densities_and_transformations.md) and improper integration: preserve support, inverse branches, atoms, and moment convergence.
- For 22–24, revisit [058](../lessons/06_probability/058_concentration_and_laws_of_large_numbers.md): specify the finite-valued hypothesis, distinguish probability and pathwise convergence, and state the evaluation plan before using a bound.

This is the gate for probability 051–058. It does not establish a general construction of measures, a central limit theorem, asymptotic inference, continuous multivariate density theory, unrestricted adaptive generalization bounds, stochastic-process theory, or the remaining advanced probability curriculum.

[Worked solutions](06_probability_core_solutions.md) · [Course map](../COURSE_MAP.md)
