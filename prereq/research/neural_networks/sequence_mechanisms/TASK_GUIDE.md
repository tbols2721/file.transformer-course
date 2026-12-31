# NN14: from full derivatives to a finite delayed-copy study

## Reading route and current evidence

Read the [full sequence chapter](../14_sequence_networks_and_temporal_gradients.md),
[initial implementation guide](CORE_GUIDE.md),
[gated implementation guide](GATED_GUIDE.md),
then the [composition guide](COMPOSITION_GUIDE.md) and
its fixed study method (not included in public edition). The
dated evidence bridge (not included in public edition) explains what their accepted
24, 31 and 23 checks establish. This guide adds an actual task generator,
initialization, optimizer and selection workflow. The cumulative fixed-check outcome is accepted as eight unchanged passes from a failed focused invocation plus five corrected passes, not a clean full suite. The separate first study completed all twelve runs and selected constant `[1,1,1]` test predictions; it provides no successful memory result. The frozen method's old composition-status sentence
is historical; the bridge carries its later finite check acceptance.

This is one connected NN14 implementation, not another chapter or a general
trainer. Common hidden width does not make parameter counts equal. Residual
vision models and meaningful classification baselines from stage 8 remain open.
The full ML/DL textbook and wider sequence/task work remain destinations.

## 1. Mathematics and notation before code

An episode is an ordered triple `(a,b,c)` and a delay `d`. Data symbols are
integers 0 through 3. QUERY is 4, BLANK is 5, PAD is 6. Vocabulary size V=7,
embedding width D=4, hidden width H=4, batch size B=4, padded length T=16.
Say “B by T” for an array with four rows and sixteen time columns. Integer IDs
choose embedding rows; they are not real parameters to differentiate.

The input is `(a,b,c, BLANK repeated d, QUERY,QUERY,QUERY)`. Its valid length is
`3+d+3`. The three answers are `(a,b,c)`. A QUERY input is always QUERY, never
the answer. PAD fills the remaining rightmost positions. At zero-based index
`q=3+d`, the first QUERY begins. Targets at indices q,q+1,q+2 are a,b,c;
all other targets are structural zero with weight zero.

Let `m[b,t]` be the Boolean state mask and `w[b,t]` the nonnegative loss weight.
Every data, BLANK and QUERY step has m=true. Only appended PAD has m=false.
Freezing an inactive state means identity: hidden/cell values carry through;
their total direct-plus-future derivatives also carry through. An active BLANK
is a learned transition receiving embedding row 5; it is not identity padding.
Weights remove loss contributions, not state transitions. All input values and
targets remain valid even where weight is zero.

For each query the head computes logits `z=h O+b` (or `h E.T+b` when tied).
For target y the stable cross-entropy is

`CE(z,y)=log(sum_v exp(z_v-M)) + M-z_y`, with `M=max_v z_v`.

The exponentials have nonpositive arguments. A target probability can underflow
to zero without taking `log(0)`. Arithmetic overflow in a supplied finite vector
or checked intermediate is refused; it is not rescued by later weight zero.
Seven finite model logits are distinct from an analytic uniform four-data-class
baseline. A baseline CE of ln(4) does not require injecting negative infinity
for QUERY/BLANK/PAD into the model API.

The batch objective is `L=sum_(b,t) w[b,t] CE(z[b,t],y[b,t])`. There are twelve
query predictions in each B4 batch. Set each query weight to 1/12 so L is their
mean. Reverse starts with loss seed 1.0 and introduces **no additional mean**.
Full BPTT follows the saved embedding/recurrent/head graph through every active
time, summing shared banks across rows and times. Initial h0, and LSTM c0,
are fresh zeros for each minibatch and are not trained banks here. Their valid
derivatives are excluded from the optimizer, rather than silently omitted from
the core reverse API.

In tied mode the one E gradient is `dE_lookup+dO.T`. The diagnostic route arrays
are not additional optimizer parameters. Equal-valued untied E and O stay
independent. No head projection, implicit detach, carried state or tied gated
comparison is added to the four configurations in this method.

List all trained scalar derivatives as one vector g. Its Euclidean norm is
`n=sqrt(sum_i g_i^2)`. The clip multiplier is `s=1` if n<=1, otherwise `s=1/n`.
One SGD step is `theta_new=theta_old-0.03*s*g`. Clipping bounds the norm of the
gradient passed to the optimizer. It does not bound the forward state, alter the
mathematical derivative, or generally bound every possible optimizer update.
Here plain SGD's update norm is at most 0.03 in real arithmetic. The code checks
finite operations and refuses a finite-entry gradient whose norm overflows.
It constructs every new bank before returning, so a failed step cannot leave a
half-updated input model. Neither momentum nor decay is hidden in the update.

Initialization seeds 101,202,303 name replications. They never choose splits,
batch order, task symbols or test examples. PCG64 streams use SeedSequence
`[seed,0]` for E, `[seed,1]` for untied O, `[seed,2]` for recurrent matrices.
Matrices draw normal mean 0, standard deviation 0.1, in C order. Recurrent keys
are sorted lexically. Gated matrices use the accepted uppercase W (input) and
U (recurrent) prefixes; biases retain lowercase b. LSTM's matrix draw order is
Uf, Ug, Ui, Uo, Wf, Wg, Wi, Wo; GRU's is Un, Ur, Uz, Wn, Wr, Wz.
The former lowercase names had the corresponding u-before-w matrix order.
Biases consume no random draws, so moving b after uppercase matrix names does
not shift those corresponding stream-2 matrix draw slots. This is a source-order
argument, not a new measured random-stream result. Biases are zero except LSTM forget bias 1. Tied tanh does
not draw O, but its absence cannot shift E or recurrent streams. Reproducible
selected-library draws are not a theorem about cross-version bit identity.

## 2. Six complete worked examples

### Example 1: build one episode and its objective

Take payload `(0,1,2)` and d=2. The sixteen input slots are
`[0,1,2,5,5,4,4,4,6,6,6,6,6,6,6,6]`. The active mask is true at 0 through 7,
false at 8 through 15. Targets are zero everywhere except query slots 5,6,7,
where they are 0,1,2. Query inputs remain 4,4,4. Their three weights are 1/12.
This row contributes `(CE_0+CE_1+CE_2)/12`; four such rows contribute the mean
of twelve predictions. d=10 moves the queries to 13,14,15, using all T=16
slots without PAD. d=11 would need seventeen slots and is refused.

### Example 2: derive the splits and baselines

Set bucket=(a+b+c) mod4. For fixed a,b and a chosen bucket, exactly one c in
0..3 satisfies it, so each bucket contains 4*4=16 triples. Training buckets 0,1
contain 32 triples; delays 0,1,2,4 give 128 episodes. Validation bucket 2 with
delays 3,6 gives 32. Test bucket 3 with delays 0,1,2,4 gives 64; delays 8,10
give another 32. A triple cannot occur in both train and validation/test,
although the test cohorts intentionally share their bucket-3 payloads.

Every coordinate marginal is uniform in each bucket, because fixing one
coordinate still leaves four completions for each other choice. Predicting
class 0 always therefore has token accuracy 1/4. Its exact-triple success
requires 000, which occurs only in bucket 0: training exact accuracy 1/32,
validation/test exact accuracy 0. Cubing 1/4 would incorrectly give 1/64.
Repeating the last symbol c gives first/second accuracy 1/4, third accuracy 1,
so token accuracy 1/2. It succeeds exactly if a=b=c. Equation `3a mod4=bucket`
has one solution in each bucket, giving exact accuracy 1/16 for all cohorts.
The three-slot protocol oracle stores all three symbols and is exact by
construction. These are analytic/algorithmic comparisons, not trained models.

### Example 3: count parameter identities

E has 7*4=28 entries. Untied O has 4*7=28 and output bias has 7, totaling 63
outside recurrence. Tanh has Wx16+Wh16+b4=36, hence 99 trained entries.
Each LSTM gate has W16+U16+b4=36; four gates give 144, hence 207 entries.
Three GRU gates give 108, hence 171. Tied tanh removes the independent O28,
leaving E28+output-bias7+recurrence36=71. h0/c0, caches and derivative route
copies add no trained entries. The common width four is not matched capacity.

### Example 4: one global clip, including a tied identity

Suppose the only nonzero trainable derivatives are 3 in one E entry and 4 in
one output-bias entry. Norm is sqrt(9+16)=5, factor 1/5, clipped values .6,.8.
Starting from zero, updates are -.018,-.024. Separate per-bank clipping would
give -0.03,-0.03 and is a different algorithm. The Fraction reference computes
`0-(3/100)*(1/5)*3=-9/500` and `-3/125` independently.
For a tied E coordinate with lookup derivative 3 and output derivative 4,
the combined derivative is 7 before clipping. If it is the only nonzero
coordinate, norm7 makes its single update -0.03. Updating two clipped route
copies separately would wrongly give -0.06. These are synthetic optimizer
coordinates, not claims about a measured task gradient.

### Example 5: reconstruct a complete first task step by hand

Use zero E, all recurrent matrices/biases, O and output bias, with four episodes
000 at d=0. Each declared cell has hidden state zero: LSTM's gates are 1/2 but
candidate/cell remain zero; GRU also has zero candidate/state. All seven logits
are zero, so loss=ln7. Twelve targets are 0 with total weight one. Output-bias
gradient is `[-6/7,1/7,1/7,1/7,1/7,1/7,1/7]`. Every other bank gradient is zero.
Norm=sqrt42/7<1, so there is no clipping. Bias becomes
`[0.03*6/7,-0.03/7,...,-0.03/7]`. New CE is
`log(exp(0.03*6/7)+6*exp(-0.03/7))-0.03*6/7`.
The proposed one-step check tests this wrapper in all four configurations.
It is a finite correctness fixture, not evidence of learning delayed payloads.

### Example 6: checkpoint selection and total work

Imagine validation CE at steps 0,25,50,75 is 1.5,1.4,1.4,1.6. Minimum CE1.4
selects step25, because an exact tie keeps the earliest step. Accuracy and test
loss do not enter the selector. A successful run still completes 500 updates;
validation continues every25 through500. There are 1+500/25=21 checkpoints.
Each validation cohort has32 rows, or8 B4 forwards: 21*8=168 per run and
12*168=2016 across runs. Selected testing has64+32=96 episodes, or24 B4
forwards per run and288 total. These are in addition to6000 training forwards
and6000 full reverses. Thus planned model forwards total8304, not6000.
The external time limit is a resource guard, not a prediction these calls fit.
All four cohort bytes/hash commitments are made before training. Test escrow
is opened only after all12 selected models and the selection digest are saved.

## 3. Source-order reconstruction: task.py

Read task.py (not included in public edition) alongside this section. No array/dataset/RNG is created
at import time; ordinary future module import loads the source-bound accepted
composition and its two primitive dependencies. Filesystem/source digests
detect drift; they do not contain hostile Python or secure a public task law.

1. Constants V,D,H,B,T make the four-architecture resource contract literal.
   SEEDS and CONFIGS are tuples; STEPS500 and VALIDATE_EVERY25 are fixed.
2. `_load_composition` resolves the repository from this file, reads the accepted
   composition bytes, compares SHA-256, installs a unique module name, and loads
   it. That composition binds the accepted initial/gated code. No old test file
   or trainer is imported. Preparation here has not called this loader.
3. `_finite` converts a scalar arithmetic result and refuses nonfinite values.
   `_integer` uses exact Python int, so True is not a permitted delay/seed/token.
   `_payload` requires a tuple of three IDs0..3, rather than accepting an array
   whose mutable contents could later change the episode.
4. Frozen `Episode` stores payload and delay, validates both in `__post_init__`,
   and exposes no method that mutates them. Private object tampering is outside
   the trusted learner contract; this is not hostile-memory isolation.
5. `episodes` selects only the four named partition policies. Its nested loops
   run a,b,c in lexical order, admit the declared modular bucket, then delays
   in fixed ascending order. There are no RNG draws or row-wise split calls.
6. `batch` accepts exactly a tuple of four Episode values. It first allocates
   all slots as PAD, targets0, maskfalse, weight0. For each row it copies the
   three payload IDs, writes active BLANK up to q=3+d, writes QUERY three times,
   marks the valid prefix active, places the answers only in targets, and places
   three weights1/12. Returned arrays are separately owned. Every array rank,
   dtype and position is reconstructable from these writes.
7. `training_batch` insists on the exact128-row training tuple. Offset is
   `(step*4)%128`; four indices advance cyclically. Step31 uses rows124..127;
   step32 returns to rows0..3. This is deterministic minibatching, not a shuffle.
8. `recurrent_shapes` gives tanh keys wx,wh,bias, or gate-specific W/U/b keys
   for f/i/o/g and z/r/n. All matrices have fixed4x4 shape and biases length4.
   `Model` holds cell/tie/E/recurrence/head. Its dataclass freezing prevents
   rebinding fields but does not itself freeze ndarray contents.
9. `_bank` requires exact base float64 ndarray, exact shape and finite entries,
   then copies it. `own_model` checks the declared four configurations and exact
   bank keys, creates new recurrence/head/E banks, and refuses gated tied models.
   Copying gives ordinary ownership, not concurrent mutation protection.
10. `initialize` validates one seed/configuration, creates three PCG64 streams,
    draws E from stream0 and untied O from stream1, then handles recurrence in
    sorted key order. Bias branches allocate fixed zero/forget-one rather than
    draw random bias entries. All returned banks pass `own_model` validation.
11. `banks` returns one copy per trained identity with stable names:
    embedding, output_bias, optional output_bank, recurrent/key. Canonical gated
    names stay W/U/b through ownership, forward/reverse, gradient validation and
    update reconstruction; no lower-to-upper runtime adapter is hidden.
    Uppercase U/W now precede b in sorted recurrent optimizer names. The single
    norm still includes every trainable entry once, but its floating-point
    accumulation order changes relative to biases; no bit-identical norm or
    optimizer trajectory is promised. `gradient_banks`
    validates the complete composition reverse dictionary but selects only
    these trainable banks. It copies their gradients and refuses a second tied
    output bank. It intentionally excludes h0/c0 and diagnostic route arrays.
12. `clip_and_step` accumulates one norm by repeated `math.hypot`, avoiding
    naive squaring overflow. A norm too large to represent is refused. One
    factor multiplies every derivative; each coordinate subtracts .03 times
    that value from its old bank. All scalar results are checked. Every bank is
    completed before a new Model is returned; input arrays remain unchanged.
13. `forward` validates/copies the model, builds a batch, creates zero h0/c0
    for this batch, and passes exact arrays/cell/tie to composition. `training_step`
    differentiates THAT cache once with seed1, forms the update, and returns
    only the new model and finite loss/norm/factor. Its local cache is discarded;
    there is no cross-step tape or hidden-state carry.
14. `_query_predictions` validates B4T16V7 logits and uses argmax only at the
    three query positions. Equal maxima choose the lowest ID via NumPy's first
    maximum. IDs4/5/6 are permitted predictions and count as wrong answers.
15. `score_predictions` counts all three comparisons and exact tuple equality,
    accumulating totals and per-delay counts. It saves literal payload, delay,
    targets and predictions. Rates divide counts by their actual denominators;
    they never assume independent coordinates.
16. `evaluate` accepts a nonempty multiple-of-four cohort and runs forward only,
    fresh states in every group. It recomputes stable individual query CE from
    returned logits to aggregate per-delay and overall CE, and records predictions.
    It invokes no reverse or optimizer and mutates no model. All aggregate
    arithmetic is finite-checked; its finite admission is not universal accuracy.
17. `baselines` produces constant0, last-symbol-repeat and exact protocol triples,
    then calls the same literal scorer. Frequency CEln4 is an explicitly analytic
    field; no trainable current-input classifier is implemented or in this budget.
18. `better` accepts finite float CE values and schedule steps0..500 divisible by25.
    It compares CE first and earlier step only for exact equality. It has no
    parameter for test accuracy/loss, so those cannot silently change selection.

## 4. Source-order reconstruction: study.py

Read study.py (not included in public edition). This ordinary entry point has no import-time study.
It takes one fresh result path. It is not resumable and does not overwrite an
existing study. Larger model/data/trainer settings need separate implementation;
there is no generic configuration surface to accidentally change this method.

1. Before task import, `_sibling` resolves the fixed neighboring task.py path,
   checks its literal source digest and file-spec origin, and registers the
   module under `_nn14_task_task`. It never relies on the script directory being
   in sys.path, so the documented `-I` command retains isolated mode. If that
   named module already exists, both its exact origin and loader digest must
   match. A failed load removes its own partial registration and rethrows.
   The checks use the same identity, so mocks patch the task actually called by
   study. This is ordinary accidental-drift protection, not hostile module safety.
   `_dump` emits deterministic sorted ASCII JSON and refuses nonfinite JSON
   numbers. `_publish` writes a fresh numbered temporary artifact, then replaces
   the last complete result. A killed partial temporary file is retained; the
   old complete result stays. This is ordinary task-artifact writing, not a
   general logger/recorder. It promises no disk/crash durability against SIGKILL,
   filesystem failure or malicious edits. No missing outcome is reconstructed.
2. `_model_value` snapshots owned bank values, exact shapes/dtypes and SHA-256
   of C-order bytes. It records E once when tied. `_dataset_value` walks B4 groups,
   stores literal episode identities and all four array values/shape/dtype/byte
   digests, then commits the canonical literal rows. Hashes complement, rather
   than replace, the reconstructable small arrays.
3. `_open_test` checks all12 runs selected,6000 updates, an unchanged digest of
   selections and no earlier opening of that cohort. It decodes the serialized
   pretraining escrow, verifies its row commitment, reconstructs Episodes, then
   checks their complete array commitment. Only then records access and returns
   them. It does not choose a new test split or call the test generator afresh.
4. `run_study` starts with all12 run identities explicitly unstarted and reserves
   the output before constructing data or RNG. It creates train/validation
   cohorts and BOTH test escrow byte commitments before the first initialization.
   Training/selection receive train/validation only. The public result exposes
   the committed task law/bytes; escrow is a trusted control-flow discipline,
   not a cryptographic or hostile-process confidentiality boundary.
5. For each fixed configuration and seed, mark the existing run initializing,
   generate/snapshot its banks, evaluate validation at step0, and own-copy the
   current best model. Each subsequent loop uses the fixed training minibatch,
   performs one update and retains its loss/norm/clip trace. Every25 completed
   steps, evaluate validation, retain checkpoint hash/metrics and update the
   owned best snapshot only if `better` says so. A successful run always reaches
   step500. Nonselected checkpoint bank values are not retained, only their hashes;
   initialization and selected banks have literal values.
6. After all12 runs, publish `all_selected_test_unopened` and the digest of all
   choices. Open each committed cohort once, recompute its fixed baselines, and
   evaluate each selected model once. No result is fed into initialization,
   clipping, steps or selection. Both test cohorts share held-out payloads and
   are reported separately; they are not independent statistical replications.
7. Only after all testing completes mark the study complete. An exception retains
   phase/type/message/traceback and marks the attempted run failed; remaining
   unstarted runs stay unstarted. Already computed results/trace remain in the
   record. Failure publication is best effort, logs its own unavailability and
   rethrows the original failure. There is no seed substitution, restart, silent
   skip or fallback. A watchdog kill may leave only the previous complete partial
   artifact and a literal temp; that is an incomplete outcome, not a successful study.
8. `main` accepts only `--output`, then calls the fixed study. No task generator,
   classifier fitting, initialization or training is triggered merely by importing
   its source. The CLI path is ordinary learner use, not a production job service.

## 5. Independent controls and ordinary practice

Read references.py (not included in public edition) before test_task.py (not included in public edition).
The test entrypoint uses the same explicit neighboring-file loader before
importing task/study/reference code. It loads task first, then pinned study,
whose loader reuses that exact task module. References has its own pinned
origin/name and no candidate calls. No ambient same-named package is accepted.
The reference solves c=(bucket-a-b) mod4 instead of filtering all triples,
builds slots using position predicates instead of candidate slices, counts
literal prediction booleans, and computes the known-norm SGD fixture in Fraction
arithmetic. It calls no task candidate helper. It is not an independent full
nonlinear training oracle or a universal floating-point norm validator.

The 27 declared fixed groups include task-law/mask/weight/split controls, exact
baseline triples, identity counts, selected PCG stream/bias contracts, rational
global clipping, a complete zero-model one-step check for every configuration,
owned results, refusal/overflow, synthetic all12 workflow and escrow/error gates,
and a nonzero wrong-BLANK-freeze witness. Synthetic workflow call counts do not
constitute6000 numerical updates. At the retained first SOURCE02 invocation,
groups1–15 reported OK, group16 errored on lowercase task w/u versus the accepted
gated W/U inventory, and groups17–27 were not reached. The first raw result stays
failed. The corrected SOURCE03 focused invocation reported group10 and groups16–22 OK,
then group23 failed its mock's missing access-ledger/testing transition; groups24–27
were not reached. Both original failed results remain immutable. The subsequent
source correction changes only group23 to wrap the real escrow gate using real
deterministic pretraining dataset commitments. Initialization, training, model
publication and evaluation remain synthetic in that control. Its exact ordered
four commits, one frozen-selection barrier and two cohort consumptions must still
match; a missing transition and repeated opening must be refused. The third command selected only existing groups23–27 (five checks), which passed and were independently accepted. Those five complement the retained eight finite checks; no clean thirteen-result or full27 invocation is being relabeled here.
Comparison tolerances2e-13 describe these fixed small fixtures, not universal
roundoff bounds. Existing primitive/composition checks are carried, not replayed.

For practice, inspect the law and solve the examples first, then use a fresh
ordinary output path after reading the code and the current evidence status:

```text
python3 -I -B staging/nn14_sequence_task_development/test_task.py TaskChecks.test_23_study_workflow_synthetic_counts_and_test_boundary TaskChecks.test_24_first_failure_blocks_test_and_retains_phase TaskChecks.test_25_test_escrow_gate_exact_bytes_and_once TaskChecks.test_26_publication_failure_never_returns_success TaskChecks.test_27_nonzero_blank_transition_and_target_feedback_controls
python3 -I -B staging/nn14_sequence_task_development/study.py --output my-fresh-copy-study.json
```

The corrected test23 and groups24–27 passed in the retained third invocation; both earlier failed results remain retained. Read the cumulative acceptance (not included in public edition), first-study report (not included in public edition) and [loss/memory interpretation](INTERPRETATION.md). Finite derivative checks, completed training, desktop controls and successful memory are separate claims. A run that fails its finite
contract is evidence to examine, not permission to quietly choose easier delays,
a new seed or a different learning rate and overwrite its first result.

## 6. Twelve exercises with complete solutions

### 1. Maximum admitted delay

What d fits T16 with three payload and three query steps?

**Solution.** Length=6+d<=16 gives d<=10. d10 has no padding. d11 is refused,
not truncated. Memory claims cannot extend to unsupported longer calls.

### 2. Different batch normalization

Why do four episodes require query weight1/12? What would happen with1/3?

**Solution.** Four episodes times three queries gives12 predictions. Weight1/12
forms their mean once. Weight1/3 yields four times that mean and four times its
derivative before clipping. Reverse division cannot silently correct a changed
objective, and global clipping can make later updates differ nonlinearly.

### 3. Solve a held-out payload

For a=1,b=2 in test bucket3, find c. Is `(1,2,c)` permitted in training?

**Solution.** c=(3-1-2)mod4=0. Sum3 lies in bucket3. Training accepts only0/1,
so the exact triple never trains at any delay. Reusing its test delays does not
change that payload split.

### 4. Why QUERY inputs cannot reveal answers

What would replacing QUERY with its target do? Can the current-input-only
frequency baseline recover the delayed payload?

**Solution.** Inputting the target would leak each answer into the scored step,
creating a different task solvable without delayed memory. True query IDs are
all4. A state-free model seeing only that constant has uniform data marginals,
so fixed class0 has1/4 token accuracy. No fitted alternative exists in the12-run
budget. Query phase alone also has uniform coordinate marginals in these buckets.

### 5. Active delay versus PAD

Explain both forward and reverse consequences of masking a BLANK false.

**Solution.** A true BLANK runs the recurrence with E[5], changing state and
contributing to shared bank gradients even though its own loss weight is zero.
False freezes the prior state through identity and gives no candidate/input/bank
contribution for that step. Future/direct state seeds still pass through identity.
Thus false BLANK removes a real learned delay transition; false PAD is intended.

### 6. Baseline exact-triple accuracy

Why is the last-symbol baseline's exact accuracy1/16 rather than(1/2)^3?

**Solution.** It predicts(c,c,c); exact success is the single event a=b=c, not
three independent trials. In one bucket 3a mod4 chooses exactly one diagonal
triple among16. In the training two buckets there are2 among32. Marginal token
accuracy1/2 averages different coordinate probabilities and cannot be cubed.

### 7. Tied bank count and gradient

Why does tied tanh have71 trained scalars? Where does dO go?

**Solution.** E28+headbias7+recurrence36=71, since O is E.T and has no separate
optimizer identity. dO.T adds to lookup dE before norm clipping. The combined
bank is clipped/updated once. Diagnostic routes, h0 and caches add no parameters.

### 8. Global clipping arithmetic

Start theta=(2,-1), derivative=(3,4). Compute one step and compare per-bank clips.

**Solution.** Norm5 gives factor.2. Delta=.03*(.6,.8)=(.018,.024). New theta=
(1.982,-1.024). Independent unit clipping would instead give(1.97,-1.03), so
it does not implement the frozen whole-vector rule.

### 9. Initial-state gradients

The core returns nonzero dh0/dc0. Should this study clip/update them?

**Solution.** No: each minibatch starts from fixed zeros, not learned banks.
The full derivative is still correct and available. Optimizer bank selection
excludes initial states deliberately. Learning them would change the method,
parameter count and initialization/update budget semantics.

### 10. Tie in validation

At steps0,25,50, validation CE is1.1,.9,.9; test accuracy of step50 might be higher.
Which model is selected, and is step50 test accuracy available to choose it?

**Solution.** Step25 wins the earliest exact CE tie. Test data is committed but
not opened/evaluated until every run has its frozen choice; it is not a selector
input. Choosing step50 from a test score would invalidate the test policy.

### 11. Work beyond optimizer steps

How many validation/test B4 forwards accompany the6000 update budget?

**Solution.** Validation:12runs*21snapshots*(32/4)=2016. Test:12*(64+32)/4=288.
These add2304 forwards to6000 training forwards, total8304. Full reverse occurs
only for6000 training calls. Dataset commitment/JSON/RNG/hash/control work adds
overhead; an external watchdog is not a guarantee of completion or a benchmark.

### 12. Failure and evidence

If initialization of run3 fails, or a hard kill interrupts a JSON temporary
write, what may be reported?

**Solution.** A caught failure retains phase/error/traceback and already completed
runs; the attempted run is failed and later ones unstarted. No new seed is tried.
If the process is killed, the previous complete artifact and literal partial temp
may be all that exists; do not invent the missing final group or failure footer.
Neither incomplete training nor successful finite checks establish test memory.

## Checkpoint for the learner

Reconstruct one B4 episode bank, prove the modular payload split, enumerate
baseline exact triples, identify every trainable bank, calculate a global clip,
and trace all12 selection barriers before testing. Explain what a delayed-copy
result could establish and why it would not complete natural-language modeling,
unbounded memory, stage8 vision studies or the full math-first ML/DL destination.


## Read the negative result after reconstructing the task

The report (not included in public edition) retains every configuration and seed: twelve selected step-500 models, each constant `[1,1,1]`, with 25% token and 6.25% triple accuracy in both test cohorts. The [interpretation](INTERPRETATION.md) derives the correlated sixteen-triple inventory and a hypothetical decreasing-loss/no-memory counterexample. Missing saved logits prevent treating that counterexample as the observed cause. [Entropy and cross-entropy](../../../lessons/09_information_and_learning/072_finite_entropy_cross_entropy_and_kl_divergence.md), [stable log loss](../../../lessons/09_information_and_learning/073_stable_log_sum_exp_softmax_and_log_loss.md), [Transformer notebook 07](../../../documents/03_transformer/notebooks/07_token_loss_smoothing_and_tying.ipynb) and [notebook 10](../../../documents/03_transformer/notebooks/10_greedy_beam_eos_and_failures.ipynb) connect the mathematical distinctions without importing their different task conventions.
