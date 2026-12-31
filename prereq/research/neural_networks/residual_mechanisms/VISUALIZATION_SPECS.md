This complete specification is the original mathematical design, with broader proposed choices than the supported UI. It remains historical source teaching. The current implemented selectors use only 53 available hand/saved views and explicitly refuse missing records; they do not imply evaluated coverage of every combination below. The [scope note](SOURCE_AND_SCOPE.md) distinguishes decoder/functional acceptance from separately accepted three-capture changed-area readability and the bounded canonical reader acceptance (not included in public edition). The design below remains historical and broader than the supported finite controls; no whole-page/offscreen pixel acceptance is inferred.

# Four static desktop interaction specifications

**Specifications only.** No helper, decoder, numerical oracle, JS, DOM, screenshot, browser or native execution was created. This document fixes topic-specific mathematics and finite proposed choices. A later source-plan, independently checked records/helper, desktop implementation and independent native gate must precede publication. Choices below do not imply evaluated coverage. [Hand examples](HAND_EXAMPLES.md) anchor particular states; newly combined states require new independent references before any implementation claim.

## Common control and evidence contract

Controls use the plain-language labels listed below, separate from internal route tags. Every choice has an exact named semantic value; reject unknown/duplicate/missing/inactive fields, unsupported tokens and nonfinite values without fallback/coercion. A future decoder contract must freeze concrete tokens, ordering and typed refusals, not infer them from this prose. No free-form array editor or arbitrary shape is part of these first four mechanisms.

Reset atomically installs each complete state below, clears any refusal/stale display/previous result, resets view selections and recomputes only when a future implementation exists. Normal current success, refused current input, and explicitly retained previous success have separate labels. Refused input has no current numeric result. Disabled inactive fields do not become hidden assumptions; their descriptions state why they are inactive. Every preset must set all dependent dimensions/arrays/controls together, never leave a stale branch or old Jacobian.

Future native controls need visible text labels, keyboard operation, focus indication, text tables accompanying all diagrams, color-independent route identification, headings/status announced without focus theft, and a reset whose effect is explained. Place each mechanism only after its derivation. Preserve complete chapter/code/source download links and mathematical text. Mathematical records must expose inputs, scalar objective/seed, shape/order, intermediate routes, expected versus actual values, source hashes, arithmetic/runtime and refusal reason. A diagram is not a singular-value proof or measured training result. Desktop only; no phone work is proposed.

## Mechanism 1 — two routes, cancellation and local bounds

**Placement:** chapter section5, after both path and bound proofs. **Question:** how can an identity route coexist with attenuation, cancellation or anisotropic stretch?

The branch dropdown has four literal 2×2 linear matrices: “Signed diagonal” A=diag(2,−1); “Cancel identity” A=−I; “Shear” A=[[0,2],[0,0]]; “Rotation-like” A=[[0,−1],[1,0]]. Gain choices are −1,−1/2,0,1/2,1. Input is fixed x=(1,2), scalar objective fixed L=3y₁+4y₂ (g=(3,4)). Direction dropdown is “First coordinate” (1,0), “Second coordinate” (0,1), “Opposing pair” (1,−1); label these as directions, not necessarily unit vectors. View toggle selects “Forward change” JVP or “Reverse routes” VJP without changing mathematical state.

**Default/reset:** signed diagonal, α=1/2, first coordinate, forward-change view; x,g as above. Example1 supplies default y=(2,1), K=diag(2,1/2) and reverse (6,2). Show x,Ax,αAx,y; matrices I,αA,K; separate shortcut/branch reverse and their sum. A unit-direction stretch view may normalize a displayed direction with an explicitly shown denominator; the default table must not call ‖Kδ‖ a singular value unless an actual singular extremum is calculated.

Show exact/symbolic σ values for these named 2D matrices only after future independently checked formulas. Display r=|α|‖A‖ and the proved [max(0,1−r),1+r] enclosure separately from actual σ_min/σ_max. Condition is unavailable when actual σ_min=0; a zero bound with positive exact σ_min says “lower bound inconclusive,” not “singular.” α=1 on cancel identity gives zero K while individual reverse routes are nonzero. Shear α=1 has eigenvalues one but singular values √2±1 (Example8). Rotation-like α=1/2 has κ=1 with norm>1 (Example9). No arrows titled “stable training” are allowed.

**Meaningful future controls:** missing-shortcut witness computes αA alone; wrong spectral witness uses absolute eigenvalues as stretches; cancellation/current-null/refusal states; forward/reverse dot agreement with independent values; alpha zero must retain gα if displayed as trainable. Counts/runtime/source custody require a future concrete freeze. No model is fit by this specification.

## Mechanism 2 — ordered depth paths and shared parameters

**Placement:** section4 after the depth-two expansion. **Question:** which terms and adjoints change when layer order changes?

The first view uses literal A=[[0,1],[0,0]], B=[[0,0],[1,0]], α₁=α₂=1, x=(1,1). Order dropdown: “A then B” means K_BK_A; “B then A” means K_AK_B. Output adjoint dropdown: “First output” g=(1,0), “Second output” g=(0,1). Path display dropdown: “All contributions” or “Highlight double branch”; this is presentation only. Display all four ordered matrices/forward contributions, total product, intermediate x₁/y and stepwise reverse. A path term can be zero at a chosen x; it remains an algebraic route, not a missing record.

A separate “Shared scalar gain example” tab uses x₀=2, θ=1/2, α₁=α₂=1 and L=x₂ from Example7. Its parameter declaration dropdown has “One shared θ” or “Separate θ₁/θ₂ at equal values.” Both forward values are identical, but gradients are one sum six versus two named threes. These are parameterization views, not evidence of different optimizer outcomes. In this tab order/path/adjoint controls are inactive with fixed L; refuse supplied inactive fields in a future decoder. Entering either tab installs its complete literal arrays/objective; no shears leak into the scalar example.

**Default/reset:** shear tab, A then B, second-output adjoint, all contributions. Total output=(2,3), reverse=(1,2), double-branch BA=[[0,0],[0,1]]. The opposite order outputs (3,2); all terms and labels change together. Switching to shared tab atomically installs its complete scalar state and shared θ; switching back restores the shear defaults. Reset returns the complete shear default and clears prior view/refusal.

**Meaningful future controls:** swapped-product witness, missing BA witness, path averaging instead of summing, wrong transpose order, tied parameter overwrite instead of addition. A matrix-path expansion is not execution of four nonlinear subnetworks. A future helper/reference freeze must cover both parameterization layouts and every exposed route before claiming agreement.

## Mechanism 3 — full dense/projection backward and reuse

**Placement:** after section8, with the earlier section3 equations visible by link. **Question:** which bank/bias is differentiated and where does the objective normalization enter?

Use literal row X=(1,−2), W₁=I₂, W₂=[[2,1],[−1,3]], b₂=(1,−1). Hidden-state dropdown: “Both ReLU units active” b₁=(0,3), or “Second unit inactive” b₁=(0,1); these yield Z=(1,1) and (1,−1), respectively, safely away from zero. α choices0,1/2,1. Shortcut dropdown “Fixed identity” or “Learned projection”; learned mode installs S=[[1,2],[0,−1]],c=(0,1), while identity has no S/c parameter gradients. Objective dropdown “2Y₁−Y₂” sets G=(2,−1), or “Half that objective” sets G=(1,−1/2). This is an explicit scalar objective change, not a hidden batch divide.

**Default/reset:** both active, α=1/2, learned projection, objective2Y₁−Y₂; it is Example4 exactly. Show complete X/Z/H/F/shortcut/Y table, slopes, E₂/dH/E₁, dX shortcut/branch/sum, dW₁/db₁/dW₂/db₂/dS/dc/dα and each shape. Matrix cell highlighting connects a coordinate's incoming/outgoing meaning to its gradient product. Zero α keeps the branch value available for displayed trainable dα; it does not erase that calculation. Identity mode says “no trainable shortcut bank”; unavailable dS/dc are null, not zeros of invented parameters.

A separate reuse disclosure links Example5 and Exercise21 as full literal tables; it must retain their specified objective/leading axes and not pretend the default one-row objective is a two-row mean. If a future mechanism makes reuse tables selectable, it needs a new complete typed scenario/record plan first. The present proposed controls do not select arbitrary B/T.

**Meaningful future controls:** alpha on shortcut bias, missing branch scale, wrong matrix transpose, division of shared bias twice, masking shortcut if later mask scope is added, stale cache and refused incompatible shapes. No mask is selectable here. Full bank/intermediate comparisons, not just one dot equality, must support future implementation. No optimizer transition or NN09 study is performed.

## Mechanism 4 — normalization order and a fixed branch multiplier

**Placement:** section7 after actual Transformer code bridge. **Question:** how do evaluation points, matrix order and route adjoints differ?

Use column F(x)=Ax with A=diag(1,2), β=(0,0), g=(1,0). Input dropdown “Constant pair” x=(0,0), “Nonconstant pair” x=(1,3). α choices0,1/2,1. ε choices1,3; always positive. Gain dropdown “Unit gains” γ=(1,1), “Signed coordinate gains” γ=(2,−1). Multiplier dropdown “Unmasked branch” m=(1,1), “Fixed retained-first branch” m=(2,0); this is a fixed declared multiplier, not sampled dropout. Direction dropdown first(1,0), second(0,1), shared shift(1,1). Both pre/post maps are displayed simultaneously; no ambiguous order flag is applied to one shared cache.

Pre is y=x+αD_m A N(x); post is y=N(x+αD_mAx). Display each N input, μ,c,v,s,h,γ/β output, full N Jacobian, branch argument, residual sum, complete K, selected JVP and full reverse/parameter upstream. Formula K_pre=I+αD_m A J_N(x), K_post=J_N(z)(I+αD_m A). Their γ/β gradients use the appropriate upstream; no detachment of statistical paths. Separate output tables show the two functions rather than imply identical predictions.

**Default/reset:** constant pair, α=1,ε=1,unit gains,unmasked,first direction, both maps visible. This is Example10: both outputs0; K_post=[[1,−3/2],[−1,3/2]], K_pre=[[3/2,−1/2],[−1,2]], JVPs(1,−1)/(3/2,−1), VJPs(1,−3/2)/(3/2,−1/2). Constant normalized output is not a zero Jacobian. Shared-shift direction shows K_pre1=1 and K_post1 can be nonzero. Label post rank≤1 without claiming which input vector is killed until the actual matrix is calculated. Every selector change updates both evaluation-point tables atomically and clears prior result on refusal. No shared “normalized cache” is reused between architectures.

**Meaningful future controls:** compute I+J_F instead of post composite; commute factors; use J_N(x) in post even when z≠x; detach moments; apply mask to shortcut; reuse previous α/m-normalizer cache; claim positive ε prevents all arithmetic failure. The actual base Transformer code link must say postnorm/no-dropout; notebook reference link says postnorm/stored branch dropout; pre is proposed comparison. Neither pre's shift route nor post's rank statement proves an overall model/training outcome. All nondefault combinations remain pending independent numerical records/helper comparison; Example10 and prior accepted NN11 hand derivations do not establish exhaustive coverage.

## Release obligations

First independently review these finite source specifications and preset/reset/inactive semantics with the complete teaching. Then, under a separate release, freeze literal tokens/declarations/operation routes, independent expected mathematics, actual source/runtime/commands, retained before/after values and meaningful negative-control plan before any candidate import/execution. Missing/failed outcomes stay unavailable; actual first failures are retained and source fixes create distinct attempts. Only after independent numerical/helper agreement should a desktop UI be implemented and independently checked for all exposed controls, refusal/reset/keyboard/source preservation/link/current-versus-prior behavior. Final shared publication remains Main's authority. No such gate is claimed by this source-only packet.
