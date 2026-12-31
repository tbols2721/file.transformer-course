# Initialization and signal propagation: 14 transfer exercises

These are new transfer problems for [the chapter](../08_initialization_and_signal_propagation.md), separate from the paper tutorial’s 24 reconstruction problems. Each hand scenario is stipulated mathematical input, not an additional observed scientific cell. Show the intermediate calculation, state what varies and identify the limit of each conclusion. Work them before opening [the complete solutions](SOLUTIONS.md).

## 1. A conditional mean contributes to ensemble spread

Let H=2+S and W=T/4, where S and T are independent equally likely signs. Enumerate every WH outcome. Compute the ensemble mean, second moment and centered variance. Fix W=+1/4 and compute the mean/variance across H instead. Account numerically for the difference between the two variances by the two possible conditional means. Add a fixed bias 1/2: which variance changes, and how does the ensemble second moment change?

## 2. Correlated input, independent weight coordinates

Let H_1=H_2=S, with one equally likely sign S. Let W_1=T_1/2 and W_2=T_2/2, independent centered sign weights and independent of S. For Z=W_1H_1+W_2H_2, compute the full output law and its variance. Compare to fixing W=(1/2,1/2). Explain which cross term disappears in the ensemble and why mutual independence of H_1,H_2 is unnecessary for that cancellation. Give one sharing change to the weights that breaks it.

## 3. One width change, four squared gains

Consider a linear 4→16 map. Inputs and output reverse-probe coordinates are mean zero with second moment one, independent of the centered independent weights. For paper-standard and normalized-uniform laws, compute the uniform bound, weight variance, forward/reverse coordinate factors and forward/reverse ratios of expected squared lengths. Identify a factor greater than one that coexists with a factor less than one. Explain why none is an expected unsquared stretch.

## 4. A specified compromise is not every possible optimum

For the same widths, define a purely educational criterion C(v)=(4v−1)²+(16v−1)² for v≥0. Derive its minimizer and compare it to normalized-uniform v=2/(4+16). Compute both criterion values. Explain what this does and does not say about the published normalized law, the frozen two-family study or task learning. This criterion does not add a new experiment family.

## 5. Equal incoming neurons, unequal outgoing coefficients

Use identity hidden activation, input x=1, incoming weights w_1=w_2=1/2, hidden biases b_1=b_2=1/4, and no output bias. Let output o=c_1h_1+c_2h_2, with c_1=1/5 and c_2=2/5, target one and loss (o−1)²/2. Compute both hidden values, output, loss derivative, incoming weight/bias derivatives and outgoing derivatives. After a rate-1/10 gradient-descent step, which symmetry remains and which has broken? State the missing hypothesis in the identical-neuron argument.

## 6. Equal gradients, unequal update state

Return to the chapter’s equal-outgoing example with incoming gradients −7/50. Both incoming weights start at 1/2, but their velocity states are +1/100 and −1/100. Apply v_new=(9/10)v−(1/10)g and w_new=w+v_new. Compute both new velocities/weights. Explain why equal current parameter arrays and gradients do not suffice to preserve symmetry under this stateful rule. This is a hypothetical hand update, not the initialization-only study.

## 7. Zero data variance does not specify a slope

A fixed scalar preactivation equals 10 for every example. Compare identity and raw sigmoid: give their activation data variances and local derivatives. Now stipulate a downstream linear coefficient zero. What is the input sensitivity of the whole composition for either activation? Explain why activation spread, local slope and composed sensitivity answer different questions. You may leave sigmoid’s derivative in exact exponential form.

## 8. A tiny input derivative with zero weight derivatives

Take 12 scalar centered-sigmoid hidden layers, all hidden weights one and all biases zero. The input is zero, followed by a weight-one linear output. The scalar probe is the output itself; its output seed is one. Compute every hidden activation, total input derivative and each hidden weight/bias derivative. At which layers does a local slope fall below 10⁻³? Explain why a zero weight derivative here does not prove the input derivative is zero or that the reverse pass omitted a term.

## 9. A square shape cannot catch reversed composition order

Let J_1=[[1,1],[0,1]] and J_2=[[2,0],[0,1]]. Use v=(1,−1) and q=(1,2). Compute the ordered JVP, VJP and both sides of qᵀJv=(Jᵀq)ᵀv. Repeat the JVP using J_1J_2 instead. Supply a concrete negative witness that catches the ordering error even though all matrix shapes agree.

## 10. A rectangular positive spectrum retains a null direction

Let J=[[2,0,0],[0,1,0]]. Find its conventional singular values, exact rank and input nullspace. For independent equally likely signs U∈R³, compute E‖JU‖², average output-coordinate second moment, and the average squared output length for the unit sign vector U/√3. Explain the two denominators and why the positive conventional list does not imply injectivity. Does √E‖JU‖² automatically equal E‖JU‖?

## 11. Decompose a pooled variance without sampling assumptions

A two-example, two-unit array has unit columns (−1,1) and (2,2). Compute each unit mean/variance, pooled mean, pooled second moment and pooled variance. Verify mean within-unit variance plus variance of unit means. Derive why the cross term vanishes in the finite decomposition. Explain whether a pooled variance above one proves that both units preserve example variation.

## 12. A mean-zero probe can miss a loss-sensitive bias

Use inputs −2,+2 and output o=wx+b. First use probe values −1,+1 with Ψ=Σo_nQ_n. Compute its shared weight and bias derivatives for arbitrary w,b. Then use half-summed squared loss with both targets one and evaluate its derivatives at w=b=0. Explain what the controlled probe measures and which conclusion about bias importance would be invalid. No update is requested.

## 13. Log display does not change an all-seed arithmetic mean

A stipulated five-seed metric list is (.01,.02,.04,.08,.16), displayed as individual log10 curves. Compute the equal-seed arithmetic mean, the mean log value and its back-transformed value. Explain which mean the report should print if its protocol says equal-seed arithmetic averaging. Compute the mean after dropping the final seed and explain the selection change. What confidence or generalization claim follows from these five invented hand values alone?

## 14. Interpret the actual record without inventing a cause

Read the named normalized-uniform, centered-input, raw-sigmoid depth-12 seed-0 illustration in the accepted report (not included in public edition). Its final hidden pooled variance is about .0146446833, mean within-unit variance about 6.7241860135×10⁻¹⁶, and variance of unit means about .0146446833. The full Jacobian has shape 8×16; its recorded mean/RMS singular values are about 2.5883850911×10⁻⁸ and 3.9752484107×10⁻⁸. Explain what each quantity measures, why the mean and RMS differ, what input-nullity limit remains, and why tiny within-unit variation cannot be called preserved example variation. Name the exact numerical display policy that keeps these nonzero values readable. State three claims about learning, paper04 causes or universal initializer preference that the record does not establish.

## Transfer checkpoint

Construct your own three-line counterexample to one tempting shortcut: marginal centering implies all cross terms vanish; incoming equality guarantees neuron symmetry; an activation variance determines its derivative; matching shapes guarantee Jacobian order; or positive returned singular values imply injectivity. Then state the missing hypothesis and a measurable/hand-computed witness. Explain why that counterexample is not another cell in the frozen study.
