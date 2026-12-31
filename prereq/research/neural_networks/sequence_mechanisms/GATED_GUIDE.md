# NN14 continuation: reconstructing LSTM and GRU forward and full reverse

<span id="gated-guide" data-nn14-reading-body="gated-guide"></span>

## 1. Status, prerequisites and the question we are answering

This is a connected continuation of the sequence chapter, not a new chapter or general training framework. The initial lookup/masked-tanh package has accepted evidence for twenty-four fixed checks, including two linear reference-only groups. This separate modern LSTM/write-GRU package has an accepted first thirty-one fixed-check outcome. Neither finite check result demonstrates trained memory.

Start with `staging/nn14_sequence_planning/CHAPTER.md.txt`, especially examples 10 and 11 and the gate reverse derivations. Then read this guide, follow `gated.py`, compare `references.py`, and reconstruct the small arrays in `test_gated.py`. The initial code and its `reviews/attempt01-saved-review.md` remain at their original paths. The source filenames identify the actual preserved Python package; this reading copy changes navigation, not the executable graph.

You need row-vector matrix multiplication, elementwise multiplication, the chain rule, sigmoid and tanh derivatives, shared-parameter accumulation, and the distinction between a state mask and an objective weight. The earlier NN14 guide teaches embeddings, full tanh BPTT and chunk boundaries; it does not silently supply gated implementations. A derivative seed is a caller-supplied sensitivity of a scalar objective to an output. This library does not choose that objective or perform optimization.

Learning goals:

1. Draw every LSTM and GRU forward edge, with its shape and time index.
2. Derive reverse contributions from those edges rather than memorize gate code.
3. Accumulate all batch/time uses of each shared parameter bank.
4. Pass arbitrary inactive-state seeds through identity, including both LSTM states.
5. Reconstruct a complete scalar example and a nonzero nonsquare example.
6. Explain saved-forward ownership, independent references and the scope of numerical checks.

## 2. Local notation and how to say it

| Symbol | Say it | Meaning / shape |
|---|---|---|
| B, T, D, H | batch, time, input width, hidden width | positive integers |
| x_t | input at step t | each batch row has D coordinates |
| h_0, c_0 | initial hidden / cell state | B by H; c exists only for LSTM |
| W_a, U_a, b_a | input bank, recurrent bank, bias for gate a | D by H, H by H, H |
| q_a | gate a preactivation | affine sum before nonlinearity |
| ⊙ | elementwise multiply | corresponding coordinates multiply |
| σ(q) | sigmoid of q | 1/(1+exp(-q)) in real arithmetic |
| m[b,t] | active flag | Boolean B by T; holes are allowed |
| s^h_t, s^c_t | direct output seeds | B by T by H arrays |
| f^h, f^c | extra final-state seeds | B by H arrays |
| bar v | seed arriving at v | sum of every downstream contribution |

The equations use mathematical steps t=1,...,T. The code uses t=0,...,T-1. Saved history[:,0] is the initial state. Saved history[:,t+1] is mathematical state h_(t+1), while returned states[:,t] is that SAME h_(t+1). Returned sequences exclude h_0. LSTM uses this convention for both h and c. A final output is a separate owned copy of the last sequence state; supplying seeds on both outputs adds both paths.

Rows multiply banks on the right. For example q_a[b,j]=b_a[j]+sum_d x[b,d]W_a[d,j]+sum_k h_prev[b,k]U_a[k,j]. Therefore a row seed bar q multiplied by U_a transpose returns a seed on h_prev. The transpose is a consequence of the index contraction, not a reversal of time.

## 3. LSTM: forward graph first

Our cell has independent forget, input and output sigmoid gates and a tanh candidate. It is modern, peephole-free, with no projections, coupled gates, dropout or normalization:

q_a=x_t W_a+h_prev U_a+b_a for a in {f,i,o,g}

f=σ(q_f), i=σ(q_i), o=σ(q_o), g=tanh(q_g)

c=f⊙c_prev+i⊙g

h=o⊙tanh(c).

There are TWO carried states. h feeds all four recurrent affine sums; c has a direct gated edge into the next cell. No gate reads c directly in this chosen variant. Do not import a peephole term from a different LSTM definition.

The original 1997 LSTM introduced constant-error memory and input/output gates with its selected truncated learning algorithm. The adaptive forget gate is subsequent work. These equations are our explicitly declared modern cell, and the reverse below differentiates the full finite unroll rather than reproducing the historical truncated algorithm. Primary sources: Hochreiter and Schmidhuber, https://www.bioinf.jku.at/publications/older/2604.pdf; Gers, Schmidhuber and Cummins, https://doi.org/10.1162/089976600300015015. Their history motivates the mechanism; our row orientation and exact finite graph define the code contract.

For one coordinate, the contribution through the DIRECT cell edge is f. This does not mean the entire joint (h,c) Jacobian is f: h-dependent gates add paths, and the h output feeds future gates. Even with f near one, there is no unconditional promise of perfect memory or well-conditioned gradients.

### Full local reverse, with all seed sources

Before differentiating a step, combine bar h=s^h_t+future_h and bar c_direct=s^c_t+future_c. At the last step future_h and future_c begin with the extra final seeds. Let v=tanh(c). The output edge contributes bar h⊙o⊙(1-v²) into c, so

bar c=bar c_direct+bar h⊙o⊙(1-v²).

Now reverse each forward product:

bar o=bar h⊙v

bar f=bar c⊙c_prev; bar c_prev_direct=bar c⊙f

bar i=bar c⊙g; bar g=bar c⊙i.

Move through the nonlinearities:

bar q_f=bar f⊙f⊙(1-f), bar q_i=bar i⊙i⊙(1-i),

bar q_o=bar o⊙o⊙(1-o), bar q_g=bar g⊙(1-g²).

Reverse the four affine sums:

bar x=sum_a bar q_a W_a^T

bar h_prev=sum_a bar q_a U_a^T

dW_a += x^T bar q_a; dU_a += h_prev^T bar q_a; db_a += sum_batch bar q_a.

Here x^T bar q denotes the sum of outer products across batch rows. The implementation performs the scalar outer products explicitly and adds them into shared banks across every time step. bar c_prev has the direct product contribution above; the indirect paths through future h are already represented by future_h when that earlier step is visited. Do not add them again to future_c.

## 4. GRU: choose a gate convention before calculating

The exported GRU uses a WRITE gate z and reset BEFORE the candidate recurrent matrix:

r=σ(xW_r+h_prev U_r+b_r), z=σ(xW_z+h_prev U_z+b_z)

u=r⊙h_prev

n=tanh(xW_n+u U_n+b_n)

h=(1-z)⊙h_prev+z⊙n.

Cho et al.'s original section 2.3, equations 5–8, uses a RETAIN gate z_Cho in h=z_Cho⊙h_prev+(1-z_Cho)⊙n and reset before the recurrent matrix. Source: https://aclanthology.org/D14-1179.pdf. To convert the exact function, z_write=1-z_Cho=σ(-q_Cho). Negate the update-gate input bank, recurrent bank and bias, not just the displayed gate value. Our biases are explicit and row banks transpose the paper's column orientation. A reset-after cell r⊙(h_prev U_n) is a different graph.

### Derive reverse from interpolation and reset

Combine bar h=s_t+future. The interpolation has three paths:

bar n=bar h⊙z,

bar z=bar h⊙(n-h_prev),

bar h_prev_direct=bar h⊙(1-z).

Then bar q_n=bar n⊙(1-n²). Candidate-affine reverse gives bar u=bar q_n U_n^T, candidate input seed bar q_n W_n^T, dU_n+=u^T bar q_n, dW_n+=x^T bar q_n, db_n+=sum_batch bar q_n.

Reverse u=r⊙h_prev:

bar r=bar u⊙h_prev; bar h_prev_reset=bar u⊙r.

bar q_r=bar r⊙r⊙(1-r); bar q_z=bar z⊙z⊙(1-z).

The final hidden seed is

bar h_prev=bar h_prev_direct+bar h_prev_reset+bar q_r U_r^T+bar q_z U_z^T.

The final input seed is the sum of the n, r and z affine input contributions. Reset/update U banks use h_prev in their outer products; the candidate U_n uses u. Confusing those recurrent inputs is a specific wrong rule. All bank gradients sum across batch and time. No averaging is implicit.

## 5. Masks, returned-state seeds and chunks

If active[b,t] is false, LSTM sets (h,c)=(h_prev,c_prev) and GRU sets h=h_prev. The code branches BEFORE any gate affine arithmetic. A supplied finite padding value such as 1e308 can be safely skipped; a supplied NaN/Inf is still refused by input validation. This admission rule is not 'all padding values are acceptable'.

Reverse of the inactive identity sends total hidden seed to previous h and, for LSTM, total cell seed to previous c. The total includes direct seeds at the inactive output. Candidate, input and parameter contributions are zero. A loss mask may separately make a direct seed zero, but this core cannot presume it. A hole followed by an active step resumes from the frozen state.

To split an unroll without changing its derivative, use identical saved parameters in both chunks. Forward passes both LSTM final states into the next chunk. Reverse the right chunk first, then supply its initial_h and initial_c gradients as the left chunk's extra final seeds. Sum the bank gradients and concatenate the input gradients. For GRU only the hidden carry is needed. Detaching uses the same forward values but discards those connecting derivatives; it is a different derivative calculation. No parameter update occurs between chunks here.

## 6. Worked reconstruction A: chapter LSTM example and direct cell seed

Set all W/U banks to zero. Set b_f=b_i=b_o=0, b_g=ln(3)/2. Then f=i=o=1/2 and g=1/2 at every step. Choose c_prev=1 and any finite h_prev. The candidate hidden value cannot affect gates in this particular zero-U realization. The graph gives c=1/2+1/4=3/4 and h=(1/2)tanh(3/4).

Let v=tanh(3/4), direct hidden seed 1 and direct cell seed 2, no future or final seeds. bar c=2+(1/2)(1-v²). Hence bar c_prev=1+(1/4)(1-v²), bar o=v, and

bar q_f=[2+(1/2)(1-v²)]/4,

bar q_i=[2+(1/2)(1-v²)]/8,

bar q_o=v/4,

bar q_g=3[2+(1/2)(1-v²)]/8.

With x=0 all dW entries vanish. With a nonzero chosen h_prev, dU still equals h_prev times bar q even though the saved U VALUE is zero. Zero bank values do not imply zero bank derivatives! However bar h_prev=sum bar q U^T is zero for this complete realization. This is not a rule for arbitrary gate-dependent recurrent paths.

Code reconstruction: build zero_banks('lstm'), assign bg[0], inputs=zeros((1,1,1)), initial_h=[[.2]], initial_c=[[1.]], active=[[True]]. The returned c coordinate is .75; returned h is .5*tanh(.75). Pass h_seeds=[[[1.]]] and c_seeds=[[[2.]]] to reverse. Tests 01/02 specify these hand values within the accepted thirty-one-check outcome; the derivation itself remains a hand calculation.

## 7. Worked reconstruction B: finite GRU gate convention

Choose h_prev=1/2, candidate n=-1/2 and write z=1/4. This is a finite realizable cell: candidate W_n/U_n zero, b_n=-ln(3)/2; update W_z/U_z zero, b_z=-ln(3); reset W_r/U_r and b_r zero, hence r=1/2. Then h=(3/4)(1/2)+(1/4)(-1/2)=1/4.

Calling the same numerical 1/4 a retain gate gives -1/4. The matching retain gate is 3/4 with logit ln(3). Those are different from silently swapping interpolation coefficients with unchanged banks.

With hidden seed 1, bar n=1/4, bar z=-1, bar q_n=3/16, bar q_z=-3/16. Since saved U_n/U_r/U_z are zero, bar h_prev is the direct 3/4 and reset seed is zero. Parameter gradients still depend on their input values: e.g. dU_z=(1/2)(-3/16)=-3/32 and dU_n=(1/4)(3/16)=3/64. Tests 03/04 check the finite forward/bias/direct-state witness; the nonzero reference fixture checks all banks separately.

## 8. Worked reconstruction C: reset placement is observable

Use h_prev=(1/2,1/2), r=(1/2,3/4), U_n=[[1,2],[3,4]], candidate input bank and bias zero. Reset input/recurrent matrices zero with b_r=(0,ln3) realize those finite reset gates. Update matrices zero with b_z=(-ln3,-ln3) give z=(1/4,1/4).

Reset-before u=(1/4,3/8), and u U_n=(11/8,2). Reset-after h_prev U_n=(2,3) and then r⊙that=(1,9/4). These four numbers are PREACTIVATIONS. Apply tanh, then interpolate with h_prev: correct h=(3/8+(1/4)tanh(11/8), 3/8+(1/4)tanh(2)). The wrong graph uses tanh(1) and tanh(9/4). The noncommuting matrix mixes coordinates, so reset order matters.

For reverse, candidate affine creates a two-coordinate bar u using U_n transpose before the product splits it into reset and hidden seeds. Multiplying bar q_n directly by r coordinate j before contracting U_n is the reset-after derivative, not this graph.

## 9. Worked reconstruction D: all inactive outputs still receive seeds

Take three inactive steps with h_0=2, c_0=-3. Every LSTM returned h is 2 and every returned c is -3. Supply hidden seeds (1,2,3), final hidden seed4; cell seeds (-1,-2,-3), final cell seed5. No gates run. Reverse initial_h is 10 and initial_c is -1. Every input and parameter gradient is zero.

The total initial seed is the sum of all copied output paths. Returning zero for inactive h/c would be wrong. Multiplying the seed by the mask would be wrong unless the objective itself had separately supplied zero seeds. The GRU hidden version is the same sum 10.

## 10. Worked reconstruction E: two steps and shared banks

Use reconstruction A's zero-matrix LSTM gates, c_0=1. Then c_1=3/4, c_2=5/8; h_j=(1/2)tanh(c_j). With a seed only on c_2, bar c_2=1, bar c_1=1/2, bar c_0=1/4. The forget bias gets BOTH uses: at step2 bar q_f=(3/4)/4=3/16; at step1 bar q_f=(1/2)*1/4=1/8; sum db_f=5/16. Keeping only the last step would give 3/16.

If instead a hidden seed is placed on h_2, first multiply by (1/2)(1-tanh(c_2)^2) before following that direct cell path. With nonzero U banks the hidden gate paths add to this calculation; the independent nonsquare fixture includes them.

## 11. Read gated.py line by line through the operations

The file has no runtime action at import beyond definitions. Follow these blocks in source order. Every named helper below is local; the accepted initial candidate is not imported.

### Admission, scalar arithmetic and saved ownership

- `_finite`: converts a scalar arithmetic result to a Python float and refuses nonfinite values. `_add` and `_mul` call it immediately after each addition/product. Thus a huge active affine product cannot disappear behind a saturated tanh. It raises FloatingPointError rather than returning partially completed outputs.
- `_sigmoid`: if q>=0, compute exp(-q); otherwise compute e=exp(q). The exponent is never positive. In real arithmetic sigmoid is interior; finite float64 arithmetic may round to 0 or 1 and underflow e to zero. These numerical endpoints and zero local derivatives are admitted, not a promise of exact real values.
- `_array`: requires a base ndarray with exact native float64 or bool dtype, specified rank, positive axes and at most 4096 input elements. It checks ALL supplied float values for finiteness before taking an owned C-order copy. Noncontiguous base arrays are allowed by copying; subclasses, lists, float32 and nonnative dtype are not silently converted.
- `_shape`: checks exact shape, never broadcasts a bias, seed or initial state.
- `_forward_inputs`: validates inputs B,T,D, initial_h B,H and mask B,T; B/T/D/H<=16. Work admission is number_of_gates*B*T*H*(D+H)<=1,000,000 scalar affine products. It checks the exact parameter key set and copies every W/U/b with its own shape. These are educational finite admission limits, not a wall-clock or memory-isolation guarantee. Internal history has T+1 slots and is allowed to be larger than one external input's 4096-element bound.
- `_affine`: begins at bias[j]. The d loop adds input[d]*W[d,j]; the k loop adds recurrent_input[k]*U[k,j]. Each product/add is checked. j always labels the output coordinate; k the recurrent input coordinate.
- `_Cache`, `_cache`, `_saved`: a frozen opaque object stores immutable byte snapshots with shapes/dtypes and module stamp. Reverse reconstructs read-only array views of those bytes. It uses the old forward values even if callers mutate arrays or returned outputs. This protects ordinary API ownership, not hostile Python access to private constructors/stamps, deserialization, thread mutation during copying or process persistence.
- `_seed`: optional None becomes zeros; supplied seeds still get exact dtype/shape/finite/copy checks. Required hidden-sequence seeds use `_array` directly, so None is not silently accepted there.
- `_grad_banks`: makes a fresh zero array for every gradient bank. All repeated reverse calls return independent arrays.
- `_affine_reverse`: for each j, add dq[j] to bias gradient. Each d adds dq[j]*W[d,j] to input seed and x[d]*dq[j] to dW[d,j]. Each k adds dq[j]*U[k,j] to recurrent seed and recurrent_input[k]*dq[j] to dU[k,j]. The recurrent seed destination can be an accumulating h_prev seed or a fresh u seed. This is a local affine derivative helper, not a generic recording engine.

### LSTM forward

- Call `_forward_inputs` for f/i/o/g banks; separately validate/copy initial_c B,H.
- Allocate hh/cc histories B,T+1,H and set slot0 to the two initial states.
- Allocate gate-value arrays B,T,H. Inactive gate entries remain unused zeros.
- Loop t forward, then batch row b. On an inactive flag, copy both prior states and continue before any affine arithmetic.
- Loop output j. For each gate compute its affine q from x[b,t] and the COMPLETE prior h row; sigmoid f/i/o and tanh g. No gate reads the partly written current hidden row.
- Form checked f*c_prev+i*g, write cc[b,t+1,j], then checked o*tanh(cell), write hh[b,t+1,j].
- Snapshot inputs, mask, both histories, all banks and gate values. Return sequence slices excluding slot0 and separate final copies. Mutating any return cannot mutate the cache or another returned copy.

### LSTM reverse

- Restore the matching LSTM cache. Infer B,T,D/H from SAVED inputs/history, validate required hidden seeds, optional cell/final seeds.
- Allocate dx and bank gradients; initialize future_h/future_c from final seeds.
- Loop t downward. Make fresh previous h/c arrays for this entire step.
- Per row form total_h and total_c from direct + future seeds. Inactive copies them into previous; continue without gate gradients.
- Per active j restore f/i/o/g, recompute v=tanh(saved cell), add hidden-output contribution into cell_seed.
- Assign direct previous cell seed, calculate df/di/dg/do, then the four nonlinear preactivation seeds. Every potentially unbounded product or sum is checked.
- Call affine reverse four times. The same dx[b,t] and previous_h[b] ACCUMULATE all gate contributions. Every shared bank receives an addition, not an assignment overwriting another time step.
- Set the two future arrays to the previous arrays. After the earliest step they are the initial-state derivatives. Return fresh arrays and the named bank dictionary.

### GRU forward

- Validate/copy r/z/n banks and initial hidden state, then allocate hidden history and gate/reset-input values.
- At an inactive position copy h_prev and continue.
- FIRST compute every r[k], z[k] and u[k]=r[k]*h_prev[k]. This finishes the whole recurrent input row before any candidate j is computed.
- THEN for each j compute q_n with u as recurrent input, tanh it, and add (1-z[j])*h_prev[j]+z[j]*n[j]. No current-state value enters another coordinate's candidate.
- Snapshot u as well as gates/history; reverse needs exactly the saved reset input for the candidate U_n outer product.

### GRU reverse

- Restore cache, validate/copy seeds, start future at the final seed, and allocate fresh banks.
- At each reverse row add direct+future. Inactive copies that total.
- For each j initialize previous_h with direct interpolation contribution. Compute qn and qz seeds from saved candidate, write gate and prior hidden values.
- Candidate affine reverse accumulates input and candidate banks and writes its recurrent seed into a NEW du array, not directly into h_prev.
- For each k split du[k] through r[k]*h_prev[k]: add du*r to previous_h, form qr with du*h_prev*r*(1-r).
- Reset/update affine reverse adds their hidden and input seeds and banks using the prior h input row. Set future to previous; return initial hidden seed after the last reverse iteration.

## 12. Read the independent reference and fixed checks

`references.py` imports no candidate module. `_coordinates` gives every scalar input, initial state and parameter a distinct basis tangent, up to512 total coordinates. A `_Dual` carries one forward value and the full tangent vector. Product tangent is da*b+a*db; sigmoid/tanh tangent multiplies that vector by the local scalar derivative. `_linear` builds a forward affine sum. The reference updates states forward, accumulates the caller's scalar objective using the returned states and final seeds, then EXTRACTS its tangent vector into gradient-shaped banks. There is no reverse time loop or candidate reverse helper.

The accepted finite run uses this structurally independent BPTT reference. It still shares the declared mathematical cell and floating-point transcendental functions; it is not an exact rational oracle for arbitrary sigmoid/tanh. Hand symbolic examples independently set expected quantities. The reference is for small trusted finite fixtures, not a public production validator or overflow oracle.

Tests 06/07 use B=2,T=3,D=2,H=3, nonzero signed h0/c0, signed seeds at multiple times and final seeds, and nonzero every-bank values. Zero h0 alone could hide U paths, so it is not the reference fixture. Mask holes test resumed state. Tests12/13 join full chunk reverse with carried initial seeds. Tests14/15 expose detach and reset paths. Tests18–20 mutate inputs/outputs/gradients after saved forward. Refusal and overflow checks ask for an explicit exception. Test30 uses a fixed central-difference step1e-6 and absolute threshold2e-8, diagnostic thresholds for these small fixtures, not proved/universal error bounds. Forward-Jacobian comparisons use4e-12 relative/absolute tolerance; hand finite examples use1e-15 where specified. Test31 distinguishes checked backward shared-bank overflow from forward-affine and seed-addition overflow. The accepted first thirty-one-check outcome (not included in public edition) records these finite checks; no per-call tensor or gradient-error archive is supplied.

An ordinary fixed-case practice command from the workspace root is:

```text
/usr/bin/python3 -I -B staging/nn14_gated_sequence_development/test_gated.py
```

The test source explicitly adds its own directory to sys.path, so isolation does not rely on the current directory being an import path. No install, download, RNG, GPU or model framework is needed. A successful finite run would establish only its fixed checks, not a sequence task or memory benchmark.

## 13. Reconstruction practice with complete solutions

1. **Shapes.** With B=2,T=3,D=2,H=3, list W_f,U_f,b_f,h output,c output. **Solution:** (2,3),(3,3),(3,),(2,3,3),(2,3,3). Bias broadcasts conceptually across batch but the API accepts exactly (3,), not (1,3).
2. **History slots.** Which saved and returned entries are h_2? **Solution:** saved history[:,2] and returned states[:,1]. Initial h0 appears only in saved slot0, not returned states[:,0].
3. **Forget contribution.** For reconstruction A and a cell-only seed1, what is dc_prev? **Solution:** .5; output h has zero seed, so no output-to-cell contribution. With hidden seed1 and direct cellseed2, use 1+.25(1-v²), not just1.
4. **Forget bias.** With cell-only seed1,c_prev1,f=.5, what is db_f? **Solution:** dc*c_prev*f*(1-f)=1/4. That is one step; multiple steps add.
5. **Zero recurrent VALUE.** Is dU_f necessarily zero when U_f=0? **Solution:** no, dU_f=h_prev^T dq_f. Only the seed into h_prev from that affine edge multiplies the saved zero U_f.
6. **Cell versus hidden.** Does dc_prev include dq_f U_f^T? **Solution:** no; that affine contribution is into h_prev. The two carried states have different graph inputs. The earlier step will route its h/c seeds through its own graph.
7. **Output gate.** Derive do for h=o*tanh(c). **Solution:** do=dh*tanh(c). Multiplying by1-tanh(c)^2 belongs to dc, not do.
8. **Candidate derivative.** At g=.5 with dg=2, find dq_g. **Solution:**2*(1-.25)=1.5. Applying a sigmoid derivative here would incorrectly yield.5.
9. **Shared sum.** Reconstruct two-step db_f in exampleE. **Solution:** step2 dq_f=3/16; step1 dc=.5 gives dq_f=1/8; total5/16. No time average occurs.
10. **Write versus retain.** h_prev=.5,n=-.5,writez=.25: find h, then the equivalent retain logit. **Solution:**h=.25; retain=.75, logitln3. Same-numberretain=.25 gives-.25 and is not equivalent.
11. **Gate bank mapping.** How do retain banks map to write banks? **Solution:**negate W_z,U_z,b_z because σ(-q)=1-σ(q). Leaving the preactivation banks unchanged changes the cell.
12. **Reset-before.** Compute u and q_n for exampleC. **Solution:**u=(.25,.375); q_n=(.25+1.125,.5+1.5)=(11/8,2). These are not the candidate values until tanh is applied.
13. **Candidate U bank.** Is dU_n=h_prev^T dq_n? **Solution:**not in reset-before; it is u^T dq_n. Reset/update banks use h_prev. A diagonal identity matrix alone can hide this wrong rule.
14. **Reset hidden path.** With du=(2,-1),r=(.5,.75),h_prev=(.5,.5), find reset-related seeds before sigmoid derivative. **Solution:**dh_prev_reset=(1,-.75);dr=(1,-.5). Then dqr=dr*r*(1-r).
15. **Inactive arbitrary seeds.** Solve exampleD. **Solution:**dh0=1+2+3+4=10;dc0=-1-2-3+5=-1;dx/dparameterszero. Loss masking is a separate choice and cannot erase these supplied seeds.
16. **Hole mask.** A row has active flags True,False,True. What recurrent state feeds step3? **Solution:**the state from active step1 copied through step2. Step3 is evaluated; this is not a prefix-length-only API.
17. **Final copies.** Last hidden direct seed2 and extra final seed3 are supplied on identical returned values. What total arrives before future recurrence? **Solution:**5. The output copies represent two caller objective contributions, not an API deduplication request.
18. **Chunk reverse.** Which seeds connect LSTM right chunk to left? **Solution:**right initial_h into left final_h_seed AND right initial_c into left final_c_seed. Omitting the cell connection discards memory-path derivatives. Sum each bank from both chunks.
19. **Ownership.** Caller overwrites U_n after GRU forward. Which U_n does reverse use? **Solution:**the immutable saved old U_n. Returned arrays are also separate copies. Concurrent mutation DURING the copy and hostile private-cache forging are outside this ordinary trusted contract.
20. **Numerical extreme.** Why refuse an active input*W overflow if tanh(inf) would be finite? **Solution:**the declared affine graph's intermediate was not representable under checked float64 arithmetic. Saturating later cannot prove the lost finite preactivation or gradient. An inactive finite huge input can be skipped before multiplication.
21. **Reference independence.** Why does comparing reverse to a second reverse loop risk circular evidence? **Solution:**both may omit the same recurrent path. The provided reference carries all input-coordinate tangents FORWARD, then dots with seeds, with no candidate imports. It still requires hand fixtures and explicit scope.
22. **Float sigmoid endpoints.** Does finite q=1e308 mathematically yield exactly1? **Solution:**no, real sigmoid is interior; float64 may round to1. The implementation's admitted numerical derivative then uses its saved rounded gate and may be0. Stable exponent avoids overflow, not rounding.
23. **Reduction.** If a caller wants a mean loss over ten valid tokens, where does1/10 enter? **Solution:**the caller supplies appropriately scaled direct seeds. Reverse sums uses; dividing its banks again would double-reduce. This package provides no objective-weight policy.
24. **Scope.** Would green31 fixed checks demonstrate long-memory task learning? **Solution:**no. They would validate stated forward/reverse/refusal/ownership fixtures. Data, objective, trainer, sequence task, memory evaluation and desktop integration remain separate work.

## 14. Checkpoint and remaining curriculum

Reconstruct chapter examples10/11 without the source; derive both reverse graphs; explain every loop index and bank sum; distinguish masks, objective seeds, chunk carry and detach. Then independently rebuild the nonsquare fixture and identify which nonzero h0/U/reset values expose each recurrent path.

The full research stage9 includes embeddings, recurrence, gated cells, BPTT, masks, sequence tasks and meaningful memory/evaluation work. This source continuation covers declared gated mechanisms only. Stage8 residual vision models and image classification with meaningful baselines remain open. Attention/Transformer study and the wider mathematics-first ML/DL curriculum are not completed by this package. The course/roadmap at research/neural_networks/README.md and the chapter's full roadmap remain the destinations, not a claim of completion.
