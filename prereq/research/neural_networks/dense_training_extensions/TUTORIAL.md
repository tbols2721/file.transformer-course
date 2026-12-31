# One dense batch: function, derivative, update and restart

This supplement connects mechanisms you have already derived separately. Reconstruct the mathematics before reading the corresponding model lines. Designed hand examples below are not new executions. The explicitly labeled saved values come from the accepted fixed development record; they establish bounded implementation behavior, not training improvement.

## Prerequisites

Read [NN06 array reverse mode](../06_array_reverse_mode.md), [NN09 dense training](../09_trainable_deep_dense_networks.md), [NN10 regularization/dropout/stopping](../10_regularization_dropout_and_stopping.md) and [NN11 normalization](../11_normalization_and_state.md). Their full derivations and assessments remain the main route. This unit connects their interfaces rather than retelling their complete chapters.

Use [array shapes](../../../lessons/07_scientific_python/061_array_storage_shapes_strides_and_indexing.md), [broadcast/reduction derivatives](../../../lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md), [floating-point error](../../../lessons/07_scientific_python/063_floating_point_rounding_and_error.md), [ownership](../../../lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md), [stable categorical loss](../../../lessons/09_information_and_learning/073_stable_log_sum_exp_softmax_and_log_loss.md) and [Adam](../../../documents/02_adam/TUTORIAL.md). [NN07](../07_minibatches_and_held_out_evaluation.md) supplies validation/test custody. Mean, variance, adjoint, mask and checkpoint are defined again locally.

## Learning goals

Specify the function evaluated by a batch, reconstruct every reverse route, pack every owned parameter, and distinguish gradient updates from running-state updates. Derive the actual-row denominator, fixed-mask derivative, normalization axes and shared affine reductions. Compute coupled and decoupled Adam transitions. Explain why a restart requires more than weights, why private normalization commits do not publish the whole trainer, and what the saved evidence can establish.

## Mental model

One batch is a function evaluated at old parameters, old normalization buffers, selected rows and realized masks. Its cache describes that function. Reverse mode differentiates that same function. A proposed optimizer transition and proposed buffers then describe the next state. Acceptance publishes the complete next bundle once. A restart must reproduce both the numerical function and the future stream positions.

A running variance is not a trainable parameter. A dropout mask is not a gradient. An epoch loss accumulated while parameters change is not a loss evaluated at one final checkpoint. Keep these objects separate before trying to join them in code.

## Speaking the language

| Object | Local meaning and shape |
| --- | --- |
| B, d_k, C | Actual rows in this batch, hidden width at bank k, output class count |
| X=T_0 | B×d_0 input table; examples are rows |
| W_k, b_k | d_(k−1)×d_k weight bank and length-d_k bias |
| Z_k | Dense preactivation, T_(k−1)W_k+b_k |
| μ_k, v_k, s_k | Group mean, divisor-group-size centered variance, sqrt(v_k+ε_k) |
| h_k | Centered/scaled preactivation, before learned affine parameters |
| γ_k, β_k | Shared feature gain/shift; each has length d_k |
| U_k, H_k, T_k | Affine normalized value; activated value; after-dropout value |
| M_k, q_k, S_k | Realized binary mask; retention in (0,1]; M_k/q_k multiplier |
| O, P, Y | B×C logits, probabilities and one-hot class indicators |
| dA | Entrywise ∂L/∂A for the scalar data loss; a reverse adjoint, not a forward perturbation |
| θ, a | Packed owned parameter vector and its weight-only 0/1 penalty mask |
| m_t, v_t | Adam first/second gradient moments; unrelated to normalization variance |
| running mean/variance/count | Non-gradient BN state from accepted training calls |
| proposal | Private next bundle, not yet the live trainer |

Subscript k names a bank, i a sample row and j a feature/class coordinate. Read `∂L/∂W_k,uj` as “the loss derivative for the weight from input coordinate u to output coordinate j in bank k.” `⊙` is entrywise multiplication. A feature bias broadcasts across rows, so its derivative sums those rows. Sharing, rather than the name of a parameter, determines its reduction.

Normalization ε is inside a square root and has squared activation units. Adam ε is added to a square root of a gradient second moment and has gradient units. The identical letter does not make these settings interchangeable. The actual code calls the BN old-retention coefficient ρ; larger ρ retains more of the old buffer.

## 1. Write the whole forward before updating anything

For D hidden banks and a linear output bank, define:

```text
T_0 = X
for k = 1,...,D:
    Z_k = T_(k−1) W_k + b_k
    h_k = normalize(Z_k)                 # or no normalization
    U_k = gamma_k ⊙ h_k + beta_k         # normalized banks only
    H_k = activation(U_k)
    S_k = M_k/q_k                        # explicit realized training mask
    T_k = H_k ⊙ S_k
O = T_D W_(D+1) + b_(D+1)
```

For an unnormalized hidden bank U_k=Z_k and there are no γ/β entries. At q=1, S is one and the model accepts no redundant mask. Evaluation also uses S=1: no new dropout draws. The output is linear logits, not an extra hidden normalization/activation/dropout block. Both tanh and ReLU are supported hidden activations. ReLU's chosen derivative at zero is zero; its function remains nondifferentiable there unless the surrounding composition removes that dependency.

**Worked example 1: dimensions and packing.** A 2→2→2→2 network has three 2×2 weight banks and three length-2 biases: 12+6=18 dense parameters. Two normalized hidden banks add two gains and two shifts each, another 8: total P=26. In the actual C-order layout:

| Name | Packed interval |
| --- | --- |
| W1, b1, γ1, β1 | [0,4), [4,6), [6,8), [8,10) |
| W2, b2, γ2, β2 | [10,14), [14,16), [16,18), [18,20) |
| W3, b3 | [20,24), [24,26) |

Only W intervals receive the current penalty/decay. Every other interval still receives its data gradient. With B=6, O has shape 6×2; an output-bank derivative is T2ᵀdO, shape 2×2. Reconstruct the layout from shapes before looking at `layout` and `pack` in the actual model (not included in public edition).

<!-- dense-extension-panel: flow -->

<section class="record-panel dense-extensions"><h3 id="dense-extensions-flow">Saved stage shapes and operating values</h3><div data-dense-saved="flow" aria-label="Saved flow mechanism"><p>Retained development values load separately; the complete derivation and worked examples remain readable.</p></div></section>

## 2. Specify the normalization group

Training BN groups **rows for each hidden feature**. On Z∈R^(B×d), reduce axis 0: μ,v,s have shape 1×d. LN groups **features within each row**, reducing the last axis: these have shape B×1. In both cases h=(Z−μ)/sqrt(v+ε), with v the mean of centered squares. γ and β have length d and are reused across rows even for LN; their gradients therefore sum over rows.

**Worked example 2: the same table defines two functions.** For Z=[[1,3],[5,7]], ε=3: BN means are (3,5), centered entries are (−2,−2),(2,2), v=(4,4) and h rows (−2/√7,−2/√7),(2/√7,2/√7). LN means are 2 and 6, each row centers to (−1,1), v=1 and h=(−1/2,1/2). BN compares examples; LN compares coordinates of one example. These are designed exact calculations, not an observed accuracy comparison.

Training BN's divisor-B variance is distinct from this implementation's corrected **running-buffer estimator**, Bv/(B−1). The latter needs B≥2. The generic standalone forward function at B=1 with ε>0 remains mathematically defined; the enclosing trainer refuses a singleton corrected-buffer transition before drawing masks. Its sampler merges a final singleton into the previous batch.

**Worked example 3: a short final batch changes more than one number.** For five rows and requested batch size two, initial cuts are (0,2),(2,4),(4,5). With BN, merge the final singleton: (0,2),(2,5), actual B values 2 and 3. The last batch's data derivative divides by three, its BN means/variance use three rows, and its width-d mask consumes 3d entries. For batch data means 1 and 1/2, the online epoch mean is `(2·1+3·1/2)/5=7/10`, not their unweighted mean 3/4. These means are designed values. Since parameters/masks change across batches, this row-weighted online mean is not a final fixed-model full-dataset evaluation.

## 3. Derive the categorical seed once

For finite logits O, row maximum r_i stabilizes the exponentials:

`P_ij=exp(O_ij−r_i)/Σ_c exp(O_ic−r_i)`.

For labels y_i, `Y_ij=1` when j=y_i, otherwise zero. The actual data objective is

`L_B=(1/B)Σ_i [log Σ_c exp(O_ic−r_i)+r_i−O_i,y_i]`.

The log-sum-exp derivative is P, so

`dO=(P−Y)/B`.

This seed already contains the mean denominator. Subsequent parameter sums do not divide by B again. Stored tie prediction uses the smallest class index among equal maximum logits. Ties in predictions do not change the differentiable log loss.

**Worked example 4: a complete two-row graph.** Take X=(1,3)ᵀ, W1=1, b1=0, training BN ε=3, γ=2, β=2, ReLU, q=1/2 and fixed M=(1,0)ᵀ. Output W2=(1,−1), b2=(0,0), labels (0,1). Then μ=2, c=(−1,1), v=1, s=2, h=(−1/2,1/2), U=(1,3), H=(1,3), S=(2,0), T=(2,0). Logits are (2,−2) and (0,0).

Set p=1/(1+exp(4)). The first row's wrong-class probability is p; the second row's probabilities are (1/2,1/2). Thus

`L=[log(1+exp(−4))+log 2]/2`,

`dO=[(−p/2,p/2),(1/4,−1/4)]`.

The dropped second hidden activation can still give a nonzero **output bias** derivative. Its loss is log 2 because logits are zero, but the target tells the bias which direction to move. A dropped route is not a dropped example or an instruction to change B.

## 4. Reconstruct every reverse route

The output bank gives

`dW_(D+1)=T_DᵀdO`, `db_(D+1)=Σ_i dO_i`, `dT_D=dO W_(D+1)ᵀ`.

For k=D,...,1, use the saved multiplier and activation slope:

`dH_k=dT_k⊙S_k`, `dU_k=dH_k⊙activation′(U_k)`.

For a normalized bank set `u=dU⊙γ`; dγ=Σ_i(dU_i⊙h_i), dβ=Σ_i dU_i. Within each normalization group of size n:

`dZ=[u−mean(u)−h·mean(u⊙h)]/s`.

Derive it rather than treating μ,v as constants: ds=−Σ(u⊙c)/s²; dv=ds/(2s); dc=u/s+2c·dv/n; dμ=−Σdc; dZ=dc+dμ/n. Combining these expressions gives the compact rule. For BN the group sums are across B rows per feature; for LN they are across d features per row. Shared γ/β sums are still across rows. For an unnormalized bank dZ=dU.

Finally `dW_k=T_(k−1)ᵀdZ_k`, `db_k=Σ_i dZ_k,i`, `dT_(k−1)=dZ_k W_kᵀ`. Repeat to dX. Cache each old forward value, normalized c/h/s and exact slope/multiplier. A newly updated weight belongs to the next function, not this reverse pass.

**Worked example 5: finish example 4.** The output derivatives are dW2=(−p,p), db2=(1/4−p/2,−1/4+p/2), dT=(−p,1/2). Fixed dropout gives dH=(−2p,0). Both ReLU inputs are positive, so dU=dH. Then dγ=p, dβ=−2p, u=(−4p,0), mean(u)=−2p, mean(uh)=p. The group reverse yields dZ=(−3p/4,3p/4). Consequently dW1=1·(−3p/4)+3·(3p/4)=3p/2, db1=0, dX=dZ.

Three tempting errors are now visible: dividing db2 by B again, omitting γ in u, and omitting 1/q in dropout reverse. Each changes the derivative of this graph. Central differences must use the **same mask** for plus/minus and reverse; a fresh mask compares different functions. A strict ReLU branch audit withholds kink/crossing cases. Zero downstream multipliers can make the whole composition smooth at an internal zero, so withholding that conservative audit is not proof that the composed objective is nondifferentiable.

**Worked example 6: LN still shares its affine parameters.** Use example 2's LN, γ=(2,−1), β=(2,3), so U=(1,5/2) in both rows. Supply dU=[[1,2],[3,4]] as a scalar linear-probe seed, not a categorical seed. Then dγ=(−2,3), dβ=(4,6). For row 1, u=(2,−2), mean(u)=0, mean(uh)=−1, giving dZ=(3/4,−3/4). Row 2 has u=(6,−4), means 1 and −5/2, giving dZ=(15/8,−15/8). With X=[[1,3],[5,7]] and incoming W1=I, dW1=[[81/8,−81/8],[123/8,−123/8]], db1=(21/8,−21/8), dX=dZ. Averaging the gain/shift sums again would be wrong.

<!-- dense-extension-panel: reverse -->

<section class="record-panel dense-extensions"><h3 id="dense-extensions-reverse">Saved forward values and reverse quantities</h3><div data-dense-saved="reverse" aria-label="Saved reverse mechanism"><p>Retained development values load separately; the complete derivation and worked examples remain readable.</p></div></section>

## 5. Parameters, moments and running buffers take different paths

Normalize using old-batch Z, differentiate that same graph, then create the candidate parameter update. This implementation's running proposal also uses those old-parameter batch moments. It does not recompute them after the optimizer step.

For training BN and old buffers `(m_run,v_run,count)`, the local convention is:

`m_new=ρm_run+(1−ρ)μ`,

`v_new=ρv_run+(1−ρ)·Bv/(B−1)`, `count_new=count+1`.

γ/β receive Adam gradients; buffers receive the above transition, with no gradient. LN has no running buffers. Evaluation BN uses its saved positive-count buffers as constants: h=(Z−m_run)/sqrt(v_run+ε); its input reverse is u/s, without the training mean/variance paths. Evaluation dropout is identity.

**Worked example 7: one calibration update and a singleton query.** Example 4 has μ=2, v=1, B=2. Old buffers (0,1,0), ρ=1/2 propose (1,3/2,1), because corrected variance is 2. Before acceptance the old count remains zero, so fixed inference refuses. With accepted buffers and the same old parameters, x=5 has s=√(9/2), h=4√2/3 and U=2+8√2/3. Evaluation logits are (U,−U); no dropout runs. Training BN on just that query would give h=0,U=2. The forward singleton function exists, but this trainer refuses its corrected running transition. Adding a companion changes training BN; fixed inference's answer for that row stays independent of companion rows.

**Worked example 8: constant is not singleton.** A group x=(7,7,7), ε=1/4, γ=1 has h=0 but core Jacobian `2(I−11ᵀ/3)`. Seed g=(1,2,6) has mean 3, hence dx=2(g−3·1)=(−4,−2,6). For a BN feature shared across these rows, dγ=0 and dβ=9. A one-entry group has zero centering Jacobian, so dx=dγ=0 and its shift still receives its seed. At ε=0 a constant group is undefined. These are different branches, not reasons to silently substitute another denominator.

## 6. Define the objective and update convention

The actual selected-coordinate penalty is `R=(λ/2)Σ_j a_j θ_j²`, where a_j=1 for W entries and zero for b,γ,β. Coupled L2 uses `g_total=g_data+λa⊙θ` and reports data loss, penalty and total loss separately. R has no sample sum, so it is not divided by B. Decoupled decay feeds only g_data to Adam and reports zero objective penalty; afterward this adapter subtracts `αλa⊙θ_old` from the raw Adam candidate. It requires αλ<1 and preserves the raw Adam m,v,t.

Adam on a gradient g updates m=β1m_old+(1−β1)g and v=β2v_old+(1−β2)g², bias-corrects with time t, then subtracts αm̂/(sqrt(v̂)+ε_Adam). The weight-only mask does not freeze excluded coordinates: their data updates remain.

**Worked example 9: compute both complete transitions.** Let θ=(2,−1,3), a=(1,1,0), g_data=(0,2,4), λ=1/2, α=1/10, β1=1/2, β2=3/4, ε_Adam=1/100, old m=v=0. Coupled R=5/4, g=(1,3/2,4); m=(1/2,3/4,2), v=(1/4,9/16,4). At t=1 corrected moments are g and g², yielding θ_new=(192/101,−166/151,1163/401).

Decoupled raw moments are m=(0,1,2), v=(0,1,4). Subtracting `(1/20)a⊙θ_old` gives θ_new=(19/10,−19/20−20/201,1163/401). The third coordinate is identical because it is excluded and receives the same data gradient. The first coordinate changes by decay despite zero data gradient; coupled Adam instead uses a nonzero gradient and different moments. Plain SGD can equate these conventions under matched scaling; Adam generally cannot.

## 7. One live publication requires a complete private trial

The mathematical state is `(θ,m,v,t,sampler,mask streams,BN buffers,controller,epoch accounting)`. Clone this bundle before taking rows/masks. Forward/reverse/Adam and individual BN commits then operate only within that clone. Publish the entire bundle after validation. Parameters, running buffers and streams move together.

**Worked example 10: why serial live BN commits fail.** Suppose two live banks start at counts (0,0). A naive loop commits bank 1, then errors before bank 2. Live counts become (1,0) while the live optimizer/sampler still describe zero accepted steps. This is not an accepted batch. In the actual trainer, commits happen in private realms: the private counts can temporarily be (1,0), while the old live bundle stays (0,0). A failed trial keeps computed observations for diagnosis and publishes nothing. At success one ordinary serial bundle assignment publishes both counts (1,1), θ,m,v,t and stream positions. This is an in-process ownership protocol, not a thread, filesystem-crash or hostile-interpreter atomicity guarantee.

A cache belongs to one actual old network identity/version, not merely equal arrays. Restore creates fresh compatible values, not old cache or proposal handles. Rejecting a proposal leaves the live bundle unchanged; accepting one makes sibling proposals based on the old bundle stale. Observations are detached copies for inspection. Do not teach learner training as an evidence-approval ritual: public numeric calls accept their ordinary arrays/configuration.

If an optional writer retains an accepted event but publication fails, the trainer halts until explicit recovery reads that exact accepted candidate. This is a specialized recording boundary; ordinary practice can use `accept(proposal)` without a writer. Read recording internals only after the model/trainer concepts are clear.

## 8. Continue the same future function

Saving weights alone discards Adam moments/time, the next row order, dropout stream state, BN buffers and the stopping controller. The complete wire also includes shape/layout/configuration, dataset role/fingerprint, actual-batch policy and weighted epoch partials. Float values use canonical hexadecimal tokens; counters retain exact nonboolean integer types. Restore checks compatible values and roles, not label authenticity or historical provenance.

The fixed development F uses six declared rows, two epochs of three B=2 batches, two tanh hidden banks with BN/dropout, 26 parameters and a disabled stopping controller. Its stipulated masks and orders are designed inputs. Separately saved PCG masks/orders test actual generator continuation; reproducible PCG streams do not prove mathematical independence.

**Worked example 11: read the saved first transition.** The retained scalar step 1 uses indices (0,1), X rows (1,3),(3,1), and first-layer mask [[1,0],[0,1]]. Saved Z1 is approximately [[0,0.9],[0.6,0.5]]; the tiny first coordinate is −2.7755575615628914e−17, not exact zero in its float record. Saved μ1=(0.30000000000000004,0.7), v1=(0.09000000000000002,0.03999999999999996). The accepted running state is mean (0.15000000000000002,0.35), variance (0.5900000000000001,0.5399999999999999), count 1. Its stored data loss is 0.7084374495914589, θ[0]=0.19199684855841656, m[0]=0.020039455190156718 and Adam v[0]=0.000401579764318299. These are selected saved values, not newly computed outcomes.

At snapshot step 2 both BN counts are 2. Restored fixed and PCG bundles each continue steps 3–6; the accepted checks compare every old/proposed/accepted state and observation at every step, not only final θ. Fixed scalar losses are saved as approximately 0.708437,0.707278,0.662969,0.664977,0.707952,0.702063. Different batches, masks and parameters explain why these six values cannot establish a training trend or normalization benefit. The separate full-six-row derivative graph has saved loss 0.6846215591751816 under its own functional BN groups/masks; comparing it with step 1 is not a before/after learning measurement.

<!-- dense-extension-panel: continuation -->

<section class="record-panel dense-extensions"><h3 id="dense-extensions-update">Saved parameters, moments, masks and running buffers</h3><div data-dense-saved="update" aria-label="Saved update mechanism"><p>Retained development values load separately; the complete derivation and worked examples remain readable.</p></div></section>

## 9. Stopping is a selected inference checkpoint, not the terminal trainer

The optional controller waits after each committed epoch for a validation-role mean **data** loss. It uses fixed inference buffers, no dropout and no buffer/stream update. Strict improvement resets the bad-count; equality is nonimprovement. Patience is a predetermined count, not a license to extend a budget. The selected checkpoint contains model plus inference buffers, while the terminal continuation state contains all future-training machinery.

**Worked example 12: designed stopping trace.** With scores (1/2,2/5,2/5,9/20,7/20), patience 2 and no epoch-0 choice, epochs 1 and 2 improve, epoch 3 ties and raises bad-count to 1, epoch 4 worsens and raises it to 2. Stop at 4, choose epoch 2. Epoch 5's lower value is a designed counterfactual that this policy would not observe. The F fixtures have controller disabled; this trace is not their outcome. A failed/nonfinite validation is an error with retained state, not ordinary nonimprovement. Test is not a controller input.

## 10. Read the evidence at the right level

The independent saved-outcome review (not included in public edition) checks all 618 stored finite differences: (26 parameters+12 inputs+168 suffix coordinates)×3 step sizes. Suffix cuts test intermediate adjoints through composed normalization, rather than only the final input gradient. All 386 scalar/tape reference coordinates were compared. Six fixed and six PCG transitions, per-step continuation, masks, complete state and retained failure prefixes have scoped evidence. Root/external checks are working-directory checks, not statistical replications.

Some executed assertions have only final receipts, not persisted per-coordinate raw arrays; the review says so. Generic calls, mathematical hand examples, saved reference arrays, candidate assertions and independent read-only audits are distinct evidence. None of them establishes task accuracy, convergence, generalization, a performance advantage or crash safety. Optional comparison/control group 19 remains unselected.

<!-- dense-extension-panel: evidence -->

<section class="record-panel dense-extensions"><h3 id="dense-extensions-continuation">Saved continuation and private-state distinction</h3><div data-dense-saved="continuation" aria-label="Saved continuation mechanism"><p>Retained development values load separately; the complete derivation and worked examples remain readable.</p></div></section>

## Translation practice

Translate “mean categorical loss on a short batch” into `dO=(P−Y)/B_actual`, then carry sums without another mean. Translate “LN shares feature gains” into group axis −1 but dγ/dβ sums on axis 0. Translate “same dropout function” into one realized M retained in forward/reverse/plus/minus. Translate “decoupled Adam” into raw data moments plus a subtraction using old θ. Translate “accepted BN state” into a running proposal published with the rest of the bundle. Translate “resume” into equality of every next input, mask, buffer, optimizer and accounting state, not a matching seed or endpoint alone.

## Exercises

Work [all 24 progressive problems](EXERCISES.md), especially the complete reverse, short-batch transfer, Adam comparison and failed private-bank case. Predict shapes and values before reading code or saved panels.

## Worked solutions

Use [the complete solutions](SOLUTIONS.md) after an attempt. The [code guide](CODE_GUIDE.md) maps every reconstruction stage to actual functions; recording/bootstrap internals are optional after that route.

## Checkpoint

Without importing a trainer, draw one graph with axes, shared affine parameters, mask and data-loss denominator. Reverse it to every parameter and X. Describe an accepted next bundle and a rejected private trial. Explain which buffers are constants at inference, which values a checkpoint must preserve, and why the saved six-step fixture cannot establish learning improvement. If any answer depends on “the library probably handles it,” revisit its local equation and named code function.
