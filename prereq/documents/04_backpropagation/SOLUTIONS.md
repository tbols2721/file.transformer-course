# Six-bit symmetry: complete worked solutions

These answer the [24 exercises](EXERCISES.md). Return to the [tutorial](TUTORIAL.md) for definitions and the [protocol](PROTOCOL.md) for the exact executed contract. The calculations are mathematical or explicitly supplied fixtures; they do not imply an unreported learning result.

## 1. Enumerating symmetry

Choose the first three bits freely and append their reverse. The eight cases are `000000`, `001100`, `010010`, `011110`, `100001`, `101101`, `110011`, `111111`. There are 2³=8 choices and 2⁶−8=56 other vectors. `001100` is positive because its reverse is itself; `001000` is negative because its third/fourth bits differ. Class balance follows the rule, not the number of possible labels.

## 2. Baselines and recalls

Always negative gives TP=0,FN=8,TN=56,FP=0. Accuracy is 56/64=.875; positive recall 0/8=0; negative recall 56/56=1. The zero network has p=.5 and predicts positive under the declared inclusive threshold. Its TP=8,FN=0,TN=0,FP=56, accuracy .125, positive recall 1 and negative recall 0. Neither distinguishes inputs. The .875 baseline demonstrates why high accuracy can coexist with total failure on symmetry.

## 3. Owned coordinates and shapes

The count is 6·2+2+2·1+1=17. For a batch: X(N,6),W₁(6,2),b₁(2,),A/H(N,2),W₂(2,1),b₂(1,),Z/P/Y(N,1). Coordinates 10,11 are W₁'s last input row; 12,13 are hidden biases; 14,15 are the two output weights; 16 is the output bias. A (2,6) reshape changes axes and parameter interpretation. Even transposing such a reshape does not recover row-major (6,2): the order of the numbers differs. A checkpoint needs an agreed coordinate convention, not just 17 entries.

## 4. Zero forward route and losses

A=xW₁+b₁=(0,0), H=(.5,.5), Z=HW₂+b₂=0, P=.5. Every squared residual is .25 regardless of target. Half summed squared error is E=.5·64·.25=8. Mean squared error is 64·.25/64=.25. Half mean squared error is .125. The factor of .5 and the normalization by case count are separate choices.

## 5. Sigmoid derivative and range

For u=1+exp(−t), differentiating u⁻¹ gives −u⁻²·(−exp(−t))=exp(−t)/(1+exp(−t))². Multiplying σ(t) by 1−σ(t) gives the same expression. For q∈[0,1], q(1−q)=.25−(q−.5)²≤.25, with equality at q=.5, which occurs at t=0. The derivative is nonnegative. At a very negative t, exp(−t) can overflow even though σ(t) is small and finite. Use exp(t)/(1+exp(t)) on the negative branch. Floating-point endpoints may still round to 0 or 1; branch stability does not make finite arithmetic exact.

## 6. Different output seeds

Half squared error e=.5(p−y)² has ∂e/∂p=p−y=−.8. Since ∂p/∂z=p(1−p)=.16, ∂e/∂z=−.128. BCE is −y log p−(1−y)log(1−p), so its prediction sensitivity is −y/p+(1−y)/(1−p). Multiplying by p(1−p) simplifies to p−y=−.8. The squared objective retains the sigmoid factor while BCE's factor cancels algebraically. This is a distinction of objectives, not two acceptable seeds for the same loss.

## 7. Confident wrong output

Squared-error seed is .999·.999·.001=.000998001; BCE seed is .999. The threshold predicts positive but y=0, so it is wrong. The sigmoid derivative .000999 strongly attenuates the squared-error sensitivity. A small gradient may indicate saturation rather than a small error. The BCE algebra mitigates this particular output factor; it does not remove every hidden-layer sensitivity issue.

## 8. Full shared-parameter reverse route

Set δ=(P−Y)⊙P⊙(1−P), shape (N,1), where ⊙ means coordinatewise multiplication. Then gW₂=Hᵀδ, shape (2,1); gb₂=Σₙδₙ, shape (1,). Hidden sensitivities are D=(δW₂ᵀ)⊙H⊙(1−H), shape (N,2). Then gW₁=XᵀD, shape (6,2), and gb₁=D.sum(axis=0), shape (2,). Each product sums the contributions of all cases sharing a weight. Biases broadcast over cases on the forward pass, so their derivatives sum over that same case axis. These are derivatives of one computational state. Updating W₂ before computing D substitutes another value into the chain rule and no longer differentiates that state. Compute all gradients first, then a full candidate update.

## 9. First zero-state gradient

At p=.5, positive δ=(.5−1)·.25=−.125 and negative δ=.125. Summing over eight positives and 56 negatives gives Σδ=−1+7=6. Each hidden activation is .5, so gW₂=(3,3)ᵀ and gb₂=6. Since W₂=0, D=0, hence gW₁=0 and gb₁=0. With v=0 and rate .1, the new output weights are (−.3,−.3) and output bias −.6; hidden parameters remain zero. Later hidden gradients can become nonzero when output weights are nonzero. Nevertheless identical initialization preserves the equality of the hidden units, so this does not supply a guarantee that the two-unit architecture's full representational capacity will be used.

## 10. One-case reverse calculation

The hidden preactivations are zero, so H=(.5,.5). Z=.5·2+.5·(−1)−.5=0 and p=.5. With y=0, δ=.5·.25=.125. Thus gW₂=(.0625,.0625)ᵀ and gb₂=.125. D₁=.125·2·.25=.0625; D₂=.125·(−1)·.25=−.03125. Hidden bias gradient is (.0625,−.03125). The first W₁ row has those two derivatives because x₁=1; rows 2–6 are zero because their input factors are zero. The loss is .5·.5²=.125. This fixture exposes the sign carried by W₂ in the hidden route, which cannot be dropped merely because sigmoid derivatives are nonnegative.

## 11. Sum versus mean

E_mean=E_sum/N; differentiation is linear, so g_mean=g_sum/N. To preserve −ηg, choose η_mean=Nη_sum=6.4 for N=64. If the old θ and v match, .9v−6.4(g_sum/64)=.9v−.1g_sum, and new θ also matches. Induction gives equality on later sweeps if the starting states match and the gradients use the corresponding same state and data. In finite arithmetic exact bitwise equality need not follow rearranging multiplication/division, even when the mathematical updates agree. The declared experiment retains its sum convention rather than silently changing arithmetic.

## 12. Scalar normalization witness

The sum gradient is 64·2=128. Case (a): v_new=−.1·128=−12.8 and θ_new=10−12.8=−2.8. Case (b): v_new=−.2, θ_new=9.8. Case (c): v_new=−6.4·2=−12.8, θ_new=−2.8. An unchanged rate after replacing sum by mean shrinks the fresh gradient increment by 64. It is a different procedure, even if a run later happens to obtain good accuracy. These supplied numbers illustrate normalization, not a gradient of the historical network at θ=10.

## 13. Two commits and residual movement

First v₁=.9·0−.1·2=−.2, θ₁=1−.2=.8. Then v₂=.9·(−.2)−.1·(−1)=−.18+.1=−.08, θ₂=.8−.08=.72. With g₃=0, v₃=.9·(−.08)=−.072 and θ₃=.648. A zero current gradient does not cancel carried velocity. The supplied gradient sequence defines this recurrence fixture; it is not evidence that these are gradients from a particular scalar objective.

## 14. Unrolled state

Repeated substitution gives v_s=αˢv₀−ηΣₖ₌₁ˢα^(s−k)g_k, with α=.9 and η=.1 here. Verify s=1, then multiply the expression for s−1 by α and subtract ηg_s; the coefficients align. The preceding velocity contains all prior contributions and possibly v₀. The preceding gradient contains only one derivative and has different units from the parameter increment unless scaled. Replacing velocity by gradient loses history and changes signs/scaling. An implementation using a gradient-shaped array is not correct simply because its dimensions fit.

## 15. Complete continuation

The continued state gives v_new=.9(−.2)−.1(−1)=−.08, θ_new=.72. Reset velocity gives v_new=.1, θ_new=.9. The difference .18 equals the discarded .9v_old in magnitude. Save owned parameters, velocity, committed sweep count, flat-order/data/algorithm bindings and fixed remaining budget. No minibatch RNG continuation state exists after initialization in this full-domain deterministic study. A seed identifies the initial draw, not arbitrary current θ/v. Exact resume tests the saved runtime continuation; it is not a proof of crash-safe disk transactions or universal platform identity.

## 16. Trace timestamps

Row 25's `loss_before` and `gradient_norm_before` use θ₂₄. `velocity_norm_after` uses v₂₅, and `loss_after` uses θ₂₅. The sweep-25 snapshot stores θ₂₅ and v₂₅ after the commit. Its newly evaluated derivative therefore belongs to the next sweep's before-state, not row 25's earlier norm. Agreement may occur accidentally; the comparison is semantically wrong regardless. Field names must describe evaluation points, not merely collection time.

## 17. Accumulation versus sequential updates

The case gradients are g₁(θ)=θ and g₂(θ)=θ−2. At θ=0 the sum is −2, so one full-domain update produces .2. Sequentially applying case 1 first leaves θ=0, then case 2 yields .2. This particular order accidentally agrees. Reverse the order: case 2 first gives .2; case 1 then uses gradient .2 and yields .18. Thus sequential processing can depend on order and differs from accumulating both derivatives at one parameter state. The equality in the first order is not a general proof. Momentum would add further state differences because it would recur twice instead of once.

## 18. Input intervention at supplied parameters

For `000000`, all differences vanish. Both a values are −1.1; both h values are σ(−1.1)≈.249739894. Then z=6.4−17.6h≈2.00457786 and p≈.88127690, predicting the positive label. For `100000`, differences are (1,0,0): a₁=13.1,a₂=−15.3, so h₁≈.999997955,h₂≈.000000227; z≈−2.39998400 and p≈.08317392, predicting negative. Completing the pair gives `100001`, differences zero and the original .88127690 positive output. This isolates an input pathway under fixed supplied parameters. It demonstrates a computation and its sensitivity, not that all newly learned networks have the same weights or that the historical unrounded run was recovered.

## 19. Rounded opposition is not complementarity

Adding gives a₁+a₂=−2.2+.1d₃. The 7.2/7.1 mismatch makes the input columns only approximately opposite; their equal negative biases would obstruct complementary preactivations even if the columns exactly negated. Sigmoid satisfies σ(a)+σ(−a)=1. Since it is strictly increasing, σ(a)+σ(b)=1 implies b=−a for real finite preactivations. Here symmetric inputs give h₁+h₂≈.49947979, far from 1. Explain opposite signed-difference detection, not complementary output probabilities.

## 20. Cancellation and finite verification

Choose `100010`. Its differences are (x₁−x₆,x₂−x₅,x₃−x₄)=(1,−1,0), while the vector is nonsymmetric. Equal pair weights give signed projection 1−1+0=0, colliding with symmetry. Enumerate {-1,0,1}³, exclude (0,0,0), and calculate abs(14.2d₁−3.6d₂+7.2d₃). The minimum is 3.4, attained for (1,1,−1) and its negative: 14.2−3.6−7.2=3.4. All these difference vectors can occur in six bits. The enumeration establishes this supplied finite projection's nonzero separation, not arbitrary-length representational power or equality of learned projections.

## 21. Hidden permutation proof

Let Q be the 2×2 swap matrix. Replace W₁ by W₁Q, b₁ by b₁Q and W₂ by QᵀW₂; retain b₂. Elementwise sigmoid commutes with coordinate permutation, so H_new=HQ. Then H_new W₂_new=HQQᵀW₂=HW₂. All output probabilities, errors and threshold labels match. Swapping only W₁'s columns generally changes the function because corresponding biases/output coefficients remain assigned to different units. In the particular rounded snapshot equal biases/output coefficients hide some of that error; a general proof must move every associated block.

## 22. Identical-unit obstruction

If hidden columns, biases, output weights and their velocity coordinates start equal, their forward activations and gradient formulas are equal. The same recurrence therefore preserves equality by induction. The common hidden activation is σ(w·x+b), and the output is σ(cσ(w·x+b)+d). For c≠0 this is monotone in the affine input, possibly decreasing. Thresholding it produces a halfspace; c=0 yields a constant. On the two-free-bit slice, required labels are positive at (0,0),(1,1) and negative at (1,0),(0,1). Orient any candidate halfspace as score≥0 for positives. If s00=b≥0 and s11=b+w₁+w₆≥0, while s10=b+w₁<0 and s01=b+w₆<0, adding each pair contradicts s00+s11=s10+s01. Thus one such route cannot classify equality. Unequal initialization allows two distinct routes; it removes that exact symmetry constraint, not every optimization failure. Randomness is no convergence theorem.

## 23. Stationary majority failure

σ(log(1/7))=1/8. Positive residual is −7/8; negative residual is 1/8. Their sum is 8(−7/8)+56(1/8)=0. The common output sigmoid derivative is (1/8)(7/8), so Σδ=0. H=.5 in both columns; hence gW₂=.5Σδ=0 and gb₂=0. Because W₂=0, all hidden sensitivities and first-layer gradients vanish. E=.5[8(7/8)²+56(1/8)²]=3.5. Predictions are all negative: TP=0,FN=8,TN=56,FP=0, accuracy .875, positive recall 0, negative recall 1. Zero gradient establishes stationarity, not global minimality. The supplied rounded network has lower half SSE (about .346405), which is a concrete lower-value witness. Stationary points in a nonlinear, nonconvex parameterization require further analysis; a convex gradient-descent guarantee cannot be imported without its hypotheses.

## 24. Honest interpretation

The fixed 1425-update budget implements an explicitly declared local recreation; original seed/stopping identity is unavailable. Exhaustive correctness establishes the 64-case defined training function, not held-out generalization. Five prespecified seeds must all remain in the record; choosing the best of twenty is an outcome-dependent selection change requiring another explicitly labeled study. Finite-difference agreement checks derivatives at stated fixtures/tolerances, not every future descent step. The browser performs forward evaluation of a supplied snapshot or an illustrative recurrence, not newly executed training. An honest results table retains each seed, initial/final loss, complete confusion counts, both recalls, all declared snapshots, numerical/resume checks and any execution failure. Put the supplied Figure 1 replay and always-negative baseline in separate clearly labeled rows. Read frozen observations as observations, even if some or all seeds fail to learn the target under this budget.

## Checkpoint

Re-derive exercises 8–10 and 13–15 without reading these answers. Then explain why exercises 19, 21 and 23 rule out three tempting shortcuts: exact complementarity, literal-weight matching and gradient-zero success. The textbook interactive chapter (not included in public edition) should confirm hand predictions while preserving these evidence boundaries.
