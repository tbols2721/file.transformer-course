# Six-bit symmetry: 24 reconstruction exercises

Read the [tutorial](TUTORIAL.md), then work without opening the [solutions](SOLUTIONS.md). Keep the historical half **sum** squared error and the local flat parameter order fixed. Every parameter derivative is evaluated before its update. Here σ is the sigmoid, E is total error, θ is the 17-vector, and v is the previous parameter increment.

## Domain, forward calculation and derivatives

1. Enumerate the symmetric six-bit inputs. Derive the 8/56 class counts without assuming each class is equally likely. Identify the labels of `001100` and `001000`.
2. Give TP, FN, TN and FP for always-negative predictions and for a zero-parameter network using `p≥.5`. Calculate accuracy and both class recalls. Why can neither accuracy alone establish symmetry recognition?
3. Count parameters and specify every batched forward shape. Which blocks contain flat coordinates 10–16? Explain why reshaping the first 12 values as (2,6) is not a harmless implementation choice.
4. At θ=0, trace one input through all four forward equations. For the 64-case domain compute half summed squared error and mean squared error. Distinguish those objectives numerically.
5. Derive σ′(t)=σ(t)(1−σ(t)), prove its maximum is .25, and explain why evaluating `exp(-t)` unconditionally is a floating-point hazard.
6. For one case with p=.2 and y=1, derive squared-error sensitivities with respect to p and to the output preactivation z. Derive the corresponding binary-cross-entropy z sensitivity. Explain the different numbers.
7. For p=.999 and y=0, compare squared-error and BCE output seeds. Is a small squared-error seed proof that the classification is correct? Identify the factor causing the difference.
8. Derive all four parameter-gradient blocks for N cases, starting with the output seed. Include each intermediate shape and the hidden bias reduction. Why must the hidden propagation use current W₂ rather than already updated W₂?
9. At zero parameters on all 64 cases, compute output seeds, gW₂, gb₂, gW₁ and gb₁. Execute the first .1 sum-gradient update with zero velocity. Does a zero hidden gradient imply that those units can never learn?
10. Consider one case x=(1,0,0,0,0,0), y=0, with W₁=0, b₁=0, W₂=(2,−1)ᵀ and b₂=−.5. Trace forward and every reverse block numerically. Which first-layer rows receive no gradient, and why?

## Normalization, sweep semantics and continuation

11. Prove that the half mean squared-error gradient is the half sum gradient divided by N. What learning rate gives the same update for N=64, including nonzero saved velocity? State the induction assumption needed for equality across several sweeps.
12. For θ=10, v=0, mean gradient 2 and N=64, compute the next θ and v under (a) sum/.1, (b) mean/.1 and (c) mean/6.4. What algorithmic error does case (b) demonstrate if the intended procedure is (a)?
13. Use v_s=.9v_(s−1)−.1g_s, θ_s=θ_(s−1)+v_s, starting θ₀=1,v₀=0 with supplied g₁=2,g₂=−1. Compute both commits. For a supplied third gradient zero, does movement stop?
14. Unroll the momentum recurrence into a weighted sum of gradients and the initial velocity. Explain why substituting the preceding gradient for the preceding velocity does not implement that recurrence.
15. A checkpoint has θ=.8 and v=−.2. Its next supplied gradient is −1. Compare continuing the checkpoint with resetting v to zero. Specify complete state for this fixed full-domain experiment, and explain why a seed alone is insufficient.
16. In a trace row for sweep 25, identify the parameter timestamp of `loss_before`, `gradient_norm_before`, `velocity_norm_after` and `loss_after`. A learner differentiates the stored sweep-25 parameters and compares that gradient with row-25's norm: what mismatch should they expect?
17. For scalar losses E₁(θ)=θ²/2 and E₂(θ)=(θ−2)²/2, start θ=0, use rate .1 and no momentum. Compare one accumulated full-domain update with two sequential case updates. Why is changing the order not just a faster implementation of one sweep?

## Representations and honest evidence

18. At the rounded supplied Figure 1 parameters, compute a₁,a₂,h₁,h₂,z,p for `000000`. Flip x₁, then flip x₆ too. Predict the labels and calculate the three output values. Describe what this controlled intervention does and does not establish.
19. Derive a₁+a₂ from the rounded pair-difference equations. Are the two columns exact negatives? Does h₁+h₂=1? State a condition under which σ(a)+σ(b)=1 actually holds.
20. Construct a nonsymmetric bit vector with differences (1,−1,0). Show why equal pair weights lose that distinction. Explain how to verify the supplied unequal projection's minimum nonzero magnitude 3.4 without claiming a theorem for arbitrary-length strings.
21. Prove hidden-unit permutation leaves the full function, loss and classification table invariant. Which parameter blocks must move together? Would swapping W₁ columns alone establish this symmetry?
22. Explain why exactly identical hidden units remain identical under this full-domain update. On a slice with x₂=x₃=x₄=x₅=0, prove that a single monotone affine-threshold route cannot implement equality of x₁ and x₆. State how random unequal initialization relates to this obstruction without promising convergence.
23. Set W₁=b₁=W₂=0 and b₂=log(1/7). Derive its constant prediction, all parameter gradients, loss, confusion matrix and recalls. Why is this a stationary failure rather than evidence of a global minimum? Link that distinction to [lesson 047](../../lessons/05_calculus/047_hessians_extrema_and_the_spectral_theorem.md).
24. Evaluate these claims: “1425 updates recovers the authors' original run”; “all 64 cases correct proves held-out generalization”; “five fixed seeds may be replaced by the best five of twenty”; “a passing finite-difference audit proves every future step decreases E”; “the adjustable browser state is a newly trained network.” Replace each with a precise claim justified by this protocol. Design an honest results table that preserves unsuccessful seeds.

## Checkpoint

Explain one correct forward route, one complete reverse route and one saved-state continuation without consulting a library. Use the interactive textbook chapter (not included in public edition) to test input interventions and normalization predictions after doing the hand calculations. Browser exploration and supplied snapshots must remain distinct from frozen Python observations.
