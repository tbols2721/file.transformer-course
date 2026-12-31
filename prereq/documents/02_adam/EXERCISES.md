# Adam exercises

Read the [tutorial](TUTORIAL.md) first. These 18 tasks mix calculations, implementation reasoning, and experiment interpretation. Show intermediate quantities; a final number alone is insufficient.

1. Expand `r_t=beta*r_(t-1)+(1-beta)*a_t`, r0=0, through t=3. Derive its finite weighted-sum form and the sum of its observed weights.
2. Suppose E[g_i]=mu at every time and the expectations exist. Derive E[mhat_t]. Identify whether independence across time is required. Repeat for the second raw moment, specifying the additional assumption.
3. G is equally likely to be -2 or 2. Calculate E[G], E[G squared], and Var(G). Repeat for G always equal to 2. Explain which quantity Adam tracks in v.
4. In the hand fixture, compute m1,v1,mhat1,vhat1, the update, and theta1 for all three coordinates. Use fractions until the final step.
5. Continue the same fixture with g2=[-1,2,0]. Explain why the first parameter does not move despite a negative current gradient. Compute the second update.
6. For constant g=[2,-3,0], prove the corrected moments and the parameter sequence after t steps. Explain why this calculation is not a convergence proof for minimizing an arbitrary objective.
7. Show the exact rearrangement from corrected moments to an uncorrected-moment denominator. What must happen to epsilon if alpha is replaced by `alpha*sqrt(1-beta2^t)/(1-beta1^t)`?
8. At the first hand coordinate, calculate the next theta if epsilon is incorrectly put inside the square root. Compare it with the correct 23/25. Why are the two epsilon parameters dimensionally different?
9. Derive the effect of scaling every gradient by a positive c while keeping epsilon fixed. State the conditions for exact scale cancellation and why the executable contract still insists on positive epsilon.
10. With beta1=.9,beta2=0,alpha=.1,epsilon=.1, let g1=10 and g2=0. Calculate the second update in real arithmetic. Does zero current gradient imply zero movement? Does alpha bound every possible update?
11. A programmer replaces vhat with vhat-mhat squared. Compute the first hand coordinate's update under that change. Then explain why different beta values can even make the proposed centered quantity negative.
12. Write pseudocode for an atomic `step`: list which values must be computed and validated before any state is committed. Give two different overflow routes that should leave the old state intact.
13. Build one optimizer for the hand fixture, run its first gradient, export through JSON, restore, and finish the remaining gradients. Describe the exact equality check. Then predict what changes if you retain only theta and restart moments and count.
14. Explain the role of t in correction. Should an accepted all-zero gradient advance time? What about a rejected shape mismatch? Give the next t after loading a state saved after 73 accepted updates.
15. Derive the quadratic gradient and plain gradient-descent recurrence. For c=[1,10,100] and rate 0.01, identify the three contraction factors and the highest-curvature coordinate's first-step behavior. Why would rate 0.03 fail the usual contraction condition here?
16. List the dense model's four parameter shapes and the flattened parameter count. Describe which code supplies gradients, which code performs updates, and why rebuilding a tape at new parameters matters.
17. Explain what the 80-digit weighted-history oracle checks independently and what assumptions it still shares with the NumPy implementation. Why do a manual-gradient path and wrong controls add useful evidence?
18. A report says, “Adam won on three XOR seeds, therefore Adam always converges and is the best optimizer.” Identify at least four unsupported steps in that inference. State a narrower conclusion the fixed experiment could support, and name the primary follow-up relevant to the convergence claim.

[Worked solutions](SOLUTIONS.md) · [Protocol](PROTOCOL.md)
