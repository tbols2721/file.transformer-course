# Calculus core assessment

## Prerequisites and instructions

Complete lessons [037](../lessons/05_calculus/037_real_numbers_sequences_and_completeness.md) through [046](../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md), together with linear algebra 021–030. Python is optional here: the requested evidence is mathematical reasoning. Use radians, real-valued functions, and Euclidean norms unless another convention is stated.

Work independently before consulting the [worked solutions](05_calculus_core_solutions.md). Name the theorem and check its hypotheses whenever a conclusion depends on it. An unsupported correct number is not a complete answer. For a rejected claim, give a specific counterexample or show the failed assumption. Preserve exact fractions and expressions when possible.

The twenty problems include unfamiliar applications. They assess whether you can transfer the definitions and proofs, rather than recognize an example copied from a lesson. Parts within one problem belong to the same investigation.

## Limits completeness and continuity

1. **Quantifier repair and explicit tolerances.** Let `a_n=(2n+1)/(n+2)` for positive integers n. State the full epsilon definition of `a_n→2`, derive an error formula, and give a sufficient integer threshold in terms of ε. A student replaces “every n≥N” with “some n≥N.” Give a sequence that passes that weaker condition for limit two but does not converge to two. Separately, prove `1/(x+2)→1/3` as x→1 using an explicit δ(ε). Explain why δ cannot be selected after seeing the particular x.

2. **Two sensors and one continuity guarantee.** Suppose x_n and y_n both lie in [−2,3], `|x_n−y_n|→0`, and f is continuous on [−2,3]. Prove `|f(x_n)−f(y_n)|→0` by contradiction using a convergent subsequence. Neither input sequence is assumed to converge. Identify where boundedness, closedness, and continuity enter. Show that replacing [−2,3] by (0,1) makes the conclusion false for some continuous f, even though both sequences still lie in a bounded interval.

3. **Small successive changes are not enough.** Define `s_n=Σ_(k=1)^n 1/k`. Its neighboring differences tend to zero. Show nevertheless that `s_(2n)−s_n≥1/2`, and use the Cauchy definition to prove that s_n does not converge to a finite real number. Then explain the extra argument needed to turn a genuinely Cauchy real sequence into a convergent one; merely naming small neighboring differences is insufficient.

## Single-variable derivatives and approximation

4. **Rules must preserve the domain.** Find the real domain and derivative of `q(x)=ln(2−x²)/(1+x)`. Display where the chain and quotient rules enter. Is x=0 a stationary point? Evaluate q′(0) to accept or reject that proposal. A different student differentiates `(x²−4)/(x−2)` and writes “the derivative is one everywhere.” Repair the statement, distinguishing the original function from a continuous extension.

5. **Inverse calibration and stable evaluation.** A calibration curve is `p(t)=t+t³`. Prove it has a continuous inverse on all ℝ, and find the inverse derivative at output two without solving a cubic. Separately, let `s(t)=ln(1+exp(2t))`. Find s′(t), s(0), and s′(0). Give a mathematically equivalent evaluation formula for s that never asks for the exponential of a positive number. Explain why a finite floating-point evaluation and a nonzero mathematical derivative need not imply a nonzero computed derivative at extreme inputs.

6. **A derivative bound is a global claim on an interval.** For `f(x)=ln x` on [1,4], prove `|f(y)−f(x)|≤|y−x|` for every x,y in that interval. Find a point c in (1,4) whose derivative equals the average slope from one to four, and justify that c is inside the interval. Explain why the statement “a function has derivative zero throughout its domain, so it has one constant value” fails if its domain is ℝ without zero.

7. **A certified logarithm approximation.** Construct the degree-two Taylor polynomial of `ln(1+x)` at zero. Use Taylor's theorem to give an exact error bound at x=1/5, with a derivative bound valid on the whole segment. Determine the sign of the error, giving a one-sided enclosure for ln(6/5). Then explain why the existence of derivatives of every order would not by itself justify equality with an infinite Taylor series. State what additional limiting claim about the remainders is needed.

## Integrals and their limits

8. **Signed accumulation from lower and upper sums.** For f(x)=3−2x on [0,2], use n equal subintervals to derive formulas for L_n and U_n. Prove integrability from their gap and find the integral without first using an antiderivative. Give the smallest integer n for which this gap is strictly below 1/100. Finally compute the integral of |f| and explain why it differs from the signed result.

9. **An arbitrarily tall finite spike.** On [0,1], let k(x)=1 except at x=1/3, where k(1/3)=K for a fixed finite real K. Prove from lower and upper sums that k is integrable and its integral is one, including K<1 and K=1. Explain why the partition's required resolution depends on K. Contrast this with a function d that is one on rational inputs and zero on irrational inputs. You may use the fact that both rational and irrational numbers occur in every nonempty open real interval. Is d Riemann integrable?

10. **Both accumulation bounds move.** Define `A(x)=∫_x^(x²) sqrt(1+t⁴) dt` for real x. Derive A′(x) through an accumulation function and the chain rule. Calculate A(0), A′(0), A(1), and A′(1). A student replaces the integral by its unsigned geometric area before differentiating. Explain why that changes the function, using 0<x<1.

11. **Substitution across a turning point.** Calculate `I=∫_(−1)^2 x/(1+x²) dx` with u=1+x². Explain why the derivative-form substitution is valid even though this u is not one-to-one on the integration interval. Then calculate `J=∫_(−1)^2 |x|/(1+x²) dx`. Explain why the same single signed substitution cannot simply be reused without accounting for the absolute value and the two sides of zero.

12. **Integration by parts with a remainder integral.** Evaluate `∫_0^1 x ln(1+x) dx`. Take the logarithm as the factor to differentiate, retain the boundary term, and simplify the resulting rational function by division. Check your final sign and size using pointwise bounds on the original integrand.

13. **Two improper endpoints.** Define `∫_0^∞ 1/[sqrt(x)(1+x)] dx` by splitting at one and taking the two required limits separately. Evaluate it using u=√x and the derivative of arctan. Then determine whether any real p makes `∫_0^∞ x^(−p) dx` converge. Do not treat zero or infinity as ordinary substitution endpoints before constructing the truncated integrals.

14. **A quadrature error budget.** Approximate `∫_0^2 exp(−x) dx` with n equal-width midpoint rectangles. Use a valid bound on |f″| and the midpoint theorem to find the smallest n certified by that bound to make the absolute discretization error at most 1/1000. State the exact integral for a later numerical comparison. Does the theorem guarantee that floating-point evaluation has the same error bound? Does an observed error below the threshold at n=13 contradict your answer?

## Several variables and reverse propagation

15. **Directional tests can miss a curved approach.** Define `r(x,y)=x²y/(x⁴+y²)` away from the origin and r(0,0)=0. Find both partial derivatives at the origin. For a fixed direction v=(a,b), calculate the directional derivative there, separately considering b≠0 and b=0. Then approach the origin along y=x². Decide whether r is continuous or totally differentiable at the origin. Explain exactly why checking every fixed straight-line directional derivative does not establish the required multivariable limit.

16. **A Jacobian with a controlled remainder.** Let `F(x,y,z)=(xy+z², exp(x−z)+y)` and a=(0,2,0). Find F(a), J_F(a), and the linear prediction for perturbation h=(s,t,u). Derive the exact two-component remainder. Bound its norm by C‖h‖² for some explicit constant C when ‖h‖≤1/2, using Taylor's theorem for the exponential. Conclude total differentiability from the definition. State the matrix and perturbation shapes.

17. **Compose, push forward, pull back.** Let `g(a,b)=(ab,a−2b)` and `F(u,v)=(u²+v,uv)`. At (a,b)=(2,−1), compute J_g, J_F at the correct intermediate point, and J_(F∘g). Propagate input direction v_in=(1,1) forward without first multiplying the Jacobians. Propagate output sensitivity w=(3,−1) backward. Verify the identity `wᵀ(J v_in)=(Jᵀw)ᵀv_in`. Explain what scalar function of the outputs the reverse sensitivity corresponds to.

18. **Shared nodes and repeated argument positions.** Consider the scalar graph `t=xy`, `q=t*t`, `r=q+x*t`, `L=r+q+y`, evaluated at x=2,y=−1. Give every forward value. Starting from bar_L=1, perform reverse accumulation and show the contributions reaching q, t, x, and y. Treat x*t as a multiplication node even though the displayed equation combines two operations. Verify the input gradient by differentiating the expanded expression. What changes if the backward seed is −1/2? Identify two distinct places where replacing accumulation with assignment would lose a path.

19. **A dense layer and one mean reduction.** Use observation rows with `A=XWᵀ+b`, and

   `X=[[1,0],[0,2],[−1,1]]`, `W=[[1,−1],[2,0]]`, `b=(0,1)`,

   `Y=[[0,1],[−1,1],[0,−2]]`.

   There are B=3 observations and H=2 output coordinates. Define `L=(1/(2B))Σ_i Σ_j (A_ij−Y_ij)²`: the reduction averages observations, while summing output coordinates. Calculate A, the residual R=A−Y, L, and G=∂L/∂A. Derive and evaluate the gradients for W, b, and X with their shapes. Explain both the factor-of-B error from dividing these gradients again and the factor-of-H change caused by silently replacing this objective with a mean over every array entry.

20. **Regularization, duplicated data, and shared inputs.** Extend problem 19 to `J=L+(λ/2)Σ_jk W_jk²`, with λ=3/10. Compute J and its W gradient; state which other gradients change. Now duplicate every observation and target once, retaining the same shared W and b and using a mean over the six observations. Does the objective or either parameter gradient change? If each duplicate input row is treated as a separate variable, compare its gradient with the corresponding original row gradient. If instead both copies refer to the same mathematical input variable, explain the accumulation required. Would dividing the entire regularized objective by six implement the stated convention?

## Advancement gate

An answer is ready when it includes a justified result, correct domains or shapes, and the theorem hypotheses or limiting argument that support it. Redo a problem after reading its solution until you can explain the reasoning without reproducing memorized wording. A high total of correct calculations does not compensate for an unresolved definition error.

For problems 1–3 revisit 037–038 until you can control whole tails, choose tolerances in the right order, and explain the role of completeness. For 4–7 revisit 039–042 until derivative rules retain their domains and an error bound names its interval. For 8–14 revisit 043–044 until proper bounds, signed accumulation, and each improper limit remain distinct. For 15–20 revisit 045–046 until a total derivative controls all perturbations and every shared use contributes with the correct reduction factor.

Before advancing, independently solve at least one unfamiliar problem in each of those four groups, reconstruct a proof using the definitions, and diagnose a plausible but invalid argument. The spike, two-endpoint integral, curved-path counterexample, and duplicated-input problem are useful transfer checks.

This is a gate for the calculus core delivered in 037–046. It does not establish mastery of Hessians, higher-order automatic differentiation, differential equations, vector integration, measure theory, or the remaining advanced calculus and analysis curriculum.

[Worked solutions](05_calculus_core_solutions.md) · [Course map](../COURSE_MAP.md)
