# Transformer mechanism recreation protocol — version 1

Frozen on 2026-10-04 before principal training. The target is the original post-normalization encoder–decoder architecture and scaled attention equations, not translation benchmarks. All departures are in SOURCE.md and model.py. Repairs must be described; do not search seeds, change splits, tune after evaluation, or relax numerical tests to make results attractive.

## Dataset and protected roles

Enumerate lexicographically all 256 length-four sequences over integer token IDs 1,2,3,4. Token 0 is BOS (beginning of sequence), never a data label. Target is the source in reverse order. Repeated tokens are allowed. Permute indices with NumPy default_rng(20261004). First160 are training, next48 validation, final48 test. All sources are unique and the three roles disjoint. This is held-out combinations at an already seen fixed length and alphabet; it cannot establish length extrapolation or language ability. No external data/download is involved.

Training labels enter gradients. Validation labels supply diagnostic metrics at initialization and updates100,200,400,600, without any checkpoint selection, early stopping, or tuning. Test labels supply final metrics only after update600. Controls use the same final model. All seeds are retained. This protocol declares the hypothesis: a tiny model may learn a conditional reversal rule better than source-independent guesses; failure remains evidence.

## Fixed model and update

One encoder layer and one decoder layer, vocabulary5, width16, heads2, head width8, feed-forward width32; float64, normalization epsilon1e-5. Model initialization seeds0,1,2. No dropout, smoothing, padding, EOS, shared embeddings, beam search, gradient clipping, schedule, or checkpoint averaging. Embeddings scale by sqrt16, fixed sinusoidal positions. Decoder inputs are [0,y0,y1,y2] for targets [y0,y1,y2,y3]; causal mask allows j<=i.

Flatten all parameter arrays in insertion order to use the delivered documents/02_adam/adam.py Adam algorithm; reshape updates back without changing shapes. Alpha=.003, beta1=.9,beta2=.999,epsilon1e-8,600 mini-batch updates,32 sequences per batch. Every epoch permutes the160 training indices with an independent default_rng(1000+model_seed), exactly five complete batches per epoch. No validation/test example enters gradients. Record every pre-update mini-batch loss and final complete training metrics. Parameters, gradient arrays, losses must remain finite. Loss decrease is an observation, not a required quality gate.

## Metrics and comparisons

For each split, mean token cross entropy (natural logarithm, all4 positions), greedy token accuracy (correct tokens/(4*examples)), and greedy exact sequence accuracy (entirely correct sequences/examples). Greedy uses only source and generated prefix, not reference labels. No BOS suppression: predicting0 counts wrong. Report each seed separately and their arithmetic means; no uncertainty claims from three runs.

Report identity baseline (predict source unchanged) token/exact accuracy on each split. Its cross entropy is omitted: a hard identity predictor assigns zero probability to any differing target, producing infinite CE on errors. Report a source-independent baseline: empirical training count for each position and data ID, add one to each of four counts, normalize; CE uses those probabilities, greedy takes smallest-ID argmax. BOS probability is zero since it is not a label. This is a task-aware baseline, not another Transformer. Final source-conditioning control rotates each split's source batch by one row while holding its targets; report greedy token/exact metrics and CE. This is an input corruption comparison, not retraining an ablation or proving causal necessity of each layer.

## Independent mechanism gates

Run the copied test_model.py inventory: independent indexed attention output, primitive attention/layer-normalization/token-loss gradients, every parameter family finite differences, prefix causality, source influence, greedy/teacher-forced agreement on generated prefixes, validation rejection, and tiny loss reduction. Preserve tolerances. Add experiment tests for exact split sizes/disjointness/reversal/shift, metrics with a deliberately exact predictor, flatten/restore identity and Adam adapter first step versus direct formula. Negative controls: deliberately unmasked attention changes first output under future-value perturbation while masked attention does not; unshifted inputs expose own target at the diagonal, with an explicit constructed identity readout. These controls establish sensitivity and the reason for both safeguards. They do not claim that any trained model will exploit a particular leak.

## Reproducibility and accounting

Execute on Linux CPU with existing Python/NumPy environment, no install. Set OPENBLAS_NUM_THREADS=1,OMP_NUM_THREADS=1 before importing NumPy. Record host architecture, Python/NumPy versions, parameter count, updates, examples processed, nominal training tokens, full losses, final parameter hash, deterministic split hash, and hashes of executed modules and protocol. Record elapsed monotonic wall seconds separately as non-replayable accounting. No GPU, FLOP estimate, or peak-memory measurement is claimed. `--output` creates results.json and run_metadata.json; `--check` reruns the entire frozen study and compares deterministic results exactly, excluding timing/host metadata. Failure to match on another runtime is not automatically mathematical failure. Run from an unrelated current directory to test paths. There are1800updates,57600training examples,230400trainingtargettokens across principal runs; forward/backward overhead and evaluation are additional work.

## Evidence boundary

These experiments demonstrate finite numerical derivatives and tiny held-out combinatorial behavior. They are neither a reproduction of WMT datasets/BLEU, original optimization schedule, nor production-efficient inference. Tests cover selected points, including parameter-family checks; they do not prove universal correctness. A green mechanism gate does not require high held-out accuracy. Report all failures and controls without silently redefining the target.
