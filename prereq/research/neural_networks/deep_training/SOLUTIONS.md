# NN09: complete solutions to sixteen exercises

These solve [the sixteen problems](EXERCISES.md). Every example is stipulated mathematics or the declared workflow contract. No answer is a new principal training observation, accepted implementation or authorization for another principal attempt under the frozen retained-evidence protocol. You may build and train separate practice networks with your own arrays without agent approval.

## 1. Compose a nonsquare classifier

W1 is 3×4, b1 length 4, Z1/H1 5×4; W2 is 4×2, b2 length 2, Z2/H2 5×2; W3 is 2×3, b3 length 3, O and dO 5×3. The parameter count is 12+4+8+2+6+3=35.

dW3=H2ᵀdO is 2×3; db3 length 3; dH2=dOW3ᵀ and dZ2 are 5×2. dW2=H1ᵀdZ2 is 4×2; db2 length 2; dH1=dZ2W2ᵀ and dZ1 are 5×4. dW1=XᵀdZ1 is 3×4; db1 length 4; dX=dZ1W1ᵀ is 5×3. Divide the categorical summed loss by actual B=5 once. B=10 doubles forward/cache rows and reuse contributions but adds no parameter coordinate.

## 2. Differentiate unequal batch and class axes

The first exponent weights are (1,3,1), so P1=(1/5,3/5,1/5), target probability 3/5 and loss log(5/3). The second weights are (2,1,1), so P2=(1/2,1/4,1/4), target probability 1/4 and loss log 4. Mean loss is [log(5/3)+log 4]/2=log(20/3)/2.

Subtract the target rows and divide by two: dO1=(1/10,−1/5,1/10); dO2=(1/4,1/8,−3/8). Both rows sum to zero. Dividing by three instead yields exactly 2/3 of every correct coordinate. It retains the correct 2×3 shape and zero row sums; only the objective normalization witness catches that defect. Internal transpose consistency also cannot certify the scalar objective.

## 3. Shift scores without logging a rounded zero

The centered scores are (0,−1000), log normalizer log(1+exp(−1000)), and target loss 1000+log(1+exp(−1000)). Let u=exp(−1000)>0 mathematically. P=(1/(1+u),u/(1+u)); derivative for class 1 is (1/(1+u),−1/(1+u)). Finite exact logits still give strictly positive class probabilities.

Float64 rounds u to zero, storing P=(1,0), loss 1000 and derivative (1,−1). Adding 1000 gives (1000,0), whose centered differences are again exactly (0,−1000) for these representable integers. The stable computation follows the same route. For arbitrary scores, rounding a common shift may also lose differences, so exact mathematical shift invariance is not a universal bitwise assertion. Logging stored zero would instead create infinity and discard information present in the score difference; use centered log probabilities directly.

## 4. Keep the short batch's actual denominator

The first mean is 3/2 and the second is 9. Size weighting gives [2·(3/2)+1·9]/3=4. Their unweighted mean is [(3/2)+9]/2=21/4=5.25, exceeding the correct mean by 5/4=1.25.

For the one-row uniform three-class scores, P−Y=(−2/3,1/3,1/3). Actual B is one, so that is dO. Dividing by 32 instead gives (−1/48,1/96,1/96), a factor-32 shrink. There is no class-count mean to add. Fixed-θ loss/gradient identities refer to one parameter state. Sequential steps evaluate later batches at changed θ and changed Adam moments, so weighted logs cannot restore a single full-data update.

## 5. Reverse a two-hidden-bank map with another target

The target has no effect on the fixed forward pass: h1=1, h2=2, O=(0,0), P=(1/2,1/2), L=log 2. The class-1 seed is dO=(+1/2,−1/2), the negative of the class-0 seed at these logits.

Thus dW3=(+1,−1), db3=(+1/2,−1/2), dH2=(1/2)·1+(−1/2)·(−1)=1. Hidden mask 2 is one, so dZ2=1, dw2=h1·1=1, db2=1, dH1=1·w2=2. Mask 1 is one, so dZ1=2, dw1=x·2=4, db1=2 and dx=2·w1=1. The full flat gradient is (4,2,1,1,1,−1,1/2,−1/2). All reverse values flip signs; forward values and scalar loss stay the same. This symmetry is specific to the equal-probability two-class fixture, not arbitrary targets/logits.

## 6. A finite difference may cross a kink

The selected slope at zero is zero, so its chosen seeded reverse value is zero. The centered difference of five times ReLU is (5h−0)/(2h)=5/2. That averages behavior across a nondifferentiable corner and cannot verify a nonexistent classical derivative there.

At z=.00005, the perturbed values are .00015 and −.00005. Their ReLU values are .00015 and zero, giving .00015/.0002=3/4. The unperturbed classical slope is one. Strictly require 0<h<.00005 to keep both scalar perturbations positive; a network audit must also inspect every downstream traversed preactivation, which may move by another amount. A broad tolerance would conceal a failed smoothness premise. Test kink convention directly and smooth branches separately.

## 7. Sum shared uses rather than overwrite

z=.2·1+.2·3=.8; L=.8²/2=.32; dL/dz=.8. The first occurrence contributes .8·1=.8; the second .8·3=2.4. Their sum is 3.2. The stipulated overwrite fault retains only 2.4, losing one route. The principal model's banks are distinct parameters; its reuse sum is over examples. The small shared-leaf example separately audits a graph used twice and does not imply arbitrary tied-bank support in the principal model API.

## 8. A flat length is not a semantic layout

The order is W1 offsets [0,2), b1 [2,3), W2 [3,5), b2 [5,7), giving θ=(1,2,3,4,5,6,7). Original hidden value is 1+2+3=6 and O=(6·4+6,6·5+7)=(30,37).

After swapping zero-based positions 2 and 3, θ=(1,2,4,3,5,6,7). The restored b1 is four and first W2 coordinate three. Hidden value is 1+2+4=7 and O=(7·3+6,7·5+7)=(27,42). The old cache held h=6 from different parameters. A reverse pass combining that h with the new banks is not the derivative of either whole map. Reject its version/layout association before computing, even though length, shapes and finite checks succeed.

## 9. Apply the exact Adam convention

Mathematically m1=.1g=(−.2,.05), v1=.001g²=(.004,.00025), mhat1=g and vhat1=(4,.25). The first update vector is (−.02/2.0001, .005/.5001)=(−200/20001,50/5001). Subtraction gives θ1=(1+200/20001,−1−50/5001), approximately (1.009999500025,−1.009998000400). The update magnitudes are similar because square-root second moments normalize the gradient coordinates; epsilon leaves a small difference.

Moving epsilon inside changes denominators from (2+.0001,.5+.0001) to (sqrt(4+.0001),sqrt(.25+.0001)). Those are different functions, particularly near small gradients. They are not interchangeable implementations. Stored β powers and reductions have floating rounding; exact hand expressions guide the mathematics while actual source-order reference arrays guide bitwise continuation.

## 10. Parameter-only continuation changes the next update

Let η=.1/(1+ε). First corrected moments are +1 and one, so θ1=−η. On continuing with g2=−1, m2=.9·.1+.1·(−1)=−.01 and v2=.999·.001+.001=.001999. Dividing by 1−.9²=.19 and 1−.999²=.001999 gives mhat2=−1/19 and vhat2=1. The second update is −η/19 and θ2=−η+η/19=−18η/19.

A reset at θ1 has t=0,m=v=0. Its next g=−1 produces first-step update −η, so θ2=−η−(−η)=0 mathematically. Thus identical θ and next g do not determine the update without state. Also preserve layout/configuration, train identity, current permutation/cursor/epoch, complete current RNG state, total target budget and partial weighted-loss accumulators. Prior emitted logs remain immutable evidence; accumulators needed for future log values are live continuation state.

## 11. Locate the interior checkpoint

There are ceil(257/32)=9 updates per epoch. Fifteen complete epochs give 135. Update 137 has completed two batches in epoch 16, consuming 64 rows and leaving 193 rows, hence seven batches (six full and one single row). Thirty-four later epochs give 306 additional updates: 7+306=313, matching 450−137.

The permutation tells which current rows follow cursor 64. RNG state tells the next epoch's permutation, not only the current one. Keeping just the original seed restarts its stream. Previewing a future permutation on an owned clone does not change the live sampler if proposal acceptance fails. A shallow alias would violate that claim, so ownership needs an actual mutation witness.

## 12. Count proposals and commits truthfully

Before event eight is appended, accepted count remains seven. Retain proposal-eight arrays as uncommitted observations and the error stage. The live trainer is still at seven. No discarded proposal can be silently counted as an accepted update.

After event eight is retained, accepted count is eight even if the manifest file still describes seven and the live trainer has not yet been replaced. Its immutable checkpoint/event establish the eighth accepted state; the failure envelope must expose that discrepancy and truthful count. Stop rather than continue from a mixture. A read-only audit can reconstruct the manifest from events, but that is not an automatic new training attempt. Neither bounded exception path establishes behavior after arbitrary power loss or filesystems with different persistence semantics.

## 13. Seal missing slots without inventing predictors

Choose the first candidate: it and the third both have exact validation .7, and declaration order breaks that tie. The failed second is ineligible, not assigned a perfect or infinite reported finite score. The .9 candidate is valid but larger.

Two dense plus four affine plus one frequency gives seven valid predictors and four unavailable slots out of eleven. Seal all eleven slot states; invoke the delayed test factory once and evaluate those seven on that same sample. If all slots are unavailable, seal them and make zero test-factory calls. A failed affine baseline cannot replace a missing dense selection, and another seed is not substituted. If a later test evaluation raises, retain the generated data, earlier valid results, failed slot/stage and first selection identity; do not reread test results to change candidates.

## 14. Read the imbalanced baseline honestly

Always choosing class 2 gives accuracy 428/625=.6848, error 197/625=.3152 and recalls (0,0,1). It gets the largest class right and every smaller-class point wrong. High total accuracy therefore does not demonstrate useful prediction of all classes.

With counts (2,1,4), add one to each class and divide by N+C=7+3=10, giving probabilities (3/10,2/10,5/10). Finite logits can be (log 3,log 2,log 5), or equivalently their log probabilities plus any common shift. Positive smoothed counts prevent a zero estimated probability/infinite negative logit for an unseen train class. They are a declared baseline rule, not proof of a Bayesian prior or calibrated population probabilities. On a finite test with no examples of a class, recall is undefined rather than zero or one.

## 15. Distinguish diagnostic objects

The unit means are (0,2); their population-divisor variances are (2/3,0). Pooled mean is (−1+0+1+2+2+2)/6=1 and second moment (1+0+1+4+4+4)/6=7/3. Pooled variance is 7/3−1=4/3. Mean within variance is (2/3+0)/2=1/3; variance of unit means around one is [(0−1)²+(2−1)²]/2=1. Their sum is 4/3.

The two gradients need not match: they average loss derivatives over different selected rows, even at the same θ. The snapshot supplies no optimizer update. Most pooled variation here is between unit means; no derivative or causal training conclusion follows from that alone. A fixed mask can coexist with either useful or poor learning under different objectives and outgoing maps. Causal claims need a controlled intervention and a clearly stated outcome, not a relabeled diagnostic curve.

## 16. Audit the study claim, budget and theorem

There are 25·450=11,250 proposed accepted updates if every run completes. Parameter coordinates across runs sum to 10·99+10·643+5·9=7,465. Five float64 vectors per update require 7,465·450·5·8=134,370,000 decoded bytes, about 128.15 MiB. That is shape accounting. Headers, JSON/sampler records, snapshots, captures and failures add logical bytes; allocation blocks add a different filesystem quantity. None is a measured runtime result of an unexecuted study.

Equal updates do not match 99 versus 643 parameters, per-step arithmetic, representation capacity or elapsed time. The comparison identifies the specified finite algorithms under the declared update budget; it does not isolate a pure general effect of depth. Three output labels do not make a continuously parameterized hypothesis class finite. Lesson074 requires a class fixed before the relevant sample and bounded loss; unrestricted categorical log loss is unbounded. Conditioned on independent training, a finite fixed candidate bundle can support an appropriate fresh held-out bounded-error argument, but that does not automatically certify its unbounded validation log loss or an adaptive full parameter family. A storage estimate, source hash or solved exercise supplies no principal release.
