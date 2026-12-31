# NN09: sixteen reconstruction and transfer exercises

Use [the chapter](../09_trainable_deep_dense_networks.md), but attempt each problem before opening [the full solutions](SOLUTIONS.md). All scenarios are stipulated hand inputs, not observations of a new training study. State axes, objective and assumptions; show intermediate results. Model, state/writer and designed interactive checks have separate acceptances; these hand answers are not principal observations or authorization for another frozen-protocol principal attempt. Separate practice networks with your own arrays need no agent approval. The recorded explorer has separate independent acceptance; canonical reader integration is independently accepted.

## 1. Compose a nonsquare classifier

For B=5 and widths 3→4→2→3 with two hidden banks, give every W/b/Z/H/O shape and the parameter count. Give dO, dW3, db3, dH2, dZ2, dW2, db2, dH1, dW1 and dX shapes. Which dimension determines mean-loss normalization? Does adding five more examples add parameters?

## 2. Differentiate unequal batch and class axes

For two rows O₁=(0,log 3,0), O₂=(log 2,0,0), with target classes 1 and 2, derive probabilities, row losses, mean loss and all six dO entries. Check row sums. A wrong implementation divides by three instead of two: express the resulting gradient as a factor of the correct one and explain why shape checks alone do not reject it.

## 3. Shift scores without logging a rounded zero

For logits (0,−1000), target class 1, derive stable centered log loss and its exact derivative. Contrast exact support with float64 exponential underflow and the rounded derivative. Shift both scores by +1000. What stays invariant mathematically, and what occurs in these exactly representable score differences? Why would −log(stored probability) be the wrong numerical route?

## 4. Keep the short batch's actual denominator

Three stipulated per-row losses are (1,2,9), grouped into batches of two and one at the same θ. Derive the whole mean from batch means, the wrong unweighted mean and their difference. For a one-row, three-class uniform-logit batch targeting class 0, give dO. What wrong dO would dividing by configured batch size 32 produce? Why can size weighting not turn sequential Adam steps into one whole-dataset step?

## 5. Reverse a two-hidden-bank map with another target

Use the tutorial's x=2, hidden ReLU banks (.5,0) and (2,0), output weights (1,−1), biases (−2,2), but change the target to class 1. Reconstruct every forward value, output derivative, hidden adjoint, parameter derivative and input derivative. Give the entire flat eight-coordinate gradient. Explain which values changed from the class-0 example and which did not.

## 6. A finite difference may cross a kink

At ReLU input zero with reverse seed five, calculate the selected reverse convention and centered difference for arbitrary h>0. For plain ReLU at z=.00005 and h=.0001, calculate the centered difference and compare to its classical derivative. Give a condition on h that keeps both perturbations strictly on the positive branch. Why is increasing tolerance inappropriate?

## 7. Sum shared uses rather than overwrite

One parameter w=.2 appears twice in z=w·1+w·3, L=z²/2. Compute z, L, each edge's contribution and the total derivative. A broken reverse traversal overwrites the first contribution with the second: what value does it return? Explain why the principal distinct-bank network and this small shared-leaf test have different scopes.

## 8. A flat length is not a semantic layout

For 2→1→2, W1=(1,2)ᵀ, b1=3, W2=(4,5), b2=(6,7), with ReLU hidden and input (1,1), write the declared flat vector and every offset. Calculate O. Swap zero-based flat positions 2 and 3, restore with the original layout and calculate the changed O. Why must a reverse call reject an old cache after this change even though all shapes and the length still fit?

## 9. Apply the exact Adam convention

At t=0, θ=(1,−1), m=v=0, g=(−2,.5), α=.01, β1=.9, β2=.999 and ε=.0001. Calculate m1,v1, corrected moments and the two new parameters as exact rational expressions for the mathematical recurrence. Compare the update magnitudes. Which denominator changes if epsilon is moved inside the square root? Do not claim a hand rational expression is a bitwise oracle for floating operations.

## 10. Parameter-only continuation changes the next update

For θ0=0 and scalar gradients +1 then −1, use Adam α=.1, β1=.9, β2=.999, ε=10⁻⁸. Define η=.1/(1+ε). Derive θ1 and continued θ2. Reset moments/time at θ1 and derive its alternative next parameter. List the remaining nonoptimizer fields needed for an exact interior-epoch continuation.

## 11. Locate the interior checkpoint

There are 257 rows, batches of at most 32, 50 epochs, no dropped rows. At accepted update 137, calculate completed epochs, current epoch, consumed rows, remaining updates in that epoch and total remaining updates. Why are the current permutation and PRNG state both necessary? If a rejected proposal has previewed a future permutation on a clone, what happens to the live sampler under this contract?

## 12. Count proposals and commits truthfully

A run has seven retained commit events. It computes proposal eight and retains its payload. First consider an error before appending that commit event. Then consider an error after appending it but before replacing the derived manifest. In each case state accepted-update count, whether proposal arrays survive, which state the live trainer may still hold and whether silent continuation is valid. Does either witness establish power-loss durability?

## 13. Seal missing slots without inventing predictors

For one seed, valid dense validation losses in declared order are (.7, failed, .7, .9); choose the winner. Across five seeds suppose only two dense selection slots and four affine slots are valid, and the frequency slot is valid. Count valid/unavailable slots and actual test-factory calls. Repeat when all slots are unavailable. Which failed baseline cannot silently fill a missing dense slot? If a later test evaluation fails, what earlier evidence must remain?

## 14. Read the imbalanced baseline honestly

The finite task has 49,148,428 points in classes 0,1,2 out of 625. Give population accuracy/error and all three recalls for the constant-class-2 classifier. For a stipulated train sample with class counts (2,1,4), derive the smoothed frequency baseline probabilities and finite logits up to a common shift. What does smoothing prevent? Would high total accuracy prove useful prediction of the smaller classes?

## 15. Distinguish diagnostic objects

A three-example hidden array has unit columns (−1,0,1) and (2,2,2). Compute pooled mean, second moment, variance, each unit mean/variance and the within/between decomposition. A snapshot uses the first sixteen training IDs at committed θ while the current update batch uses other IDs: must their mean-loss gradients match? Does a large pooled variance or an unchanged mask explain a future candidate's success causally?

## 16. Audit the study claim, budget and theorem

The proposed study has ten 99-parameter dense runs, ten 643-parameter dense runs and five 9-parameter affine runs, each with 450 updates. Five float64 vectors are retained per update. Calculate total updates and decoded numeric bytes, and distinguish that result from measured logical/allocated storage. Someone claims that equal updates isolate depth alone and that three output labels let lesson074 certify the observed log loss over the whole parameter family. Identify the missing premises in both claims. Does a stored shape-accounting result authorize another principal attempt under the frozen retained-evidence protocol?
