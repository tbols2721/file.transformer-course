# From raw observations to an owned, replayable feature transform

> **Current companion route — recorded feature-pipeline practice.** Read the derivations and actual Python code beside the four retained-case views. The panels select recorded Python values and perform no live fit/load. The original worked companion below retains its historical status wording and complete code. This project-only route does not deliver ML01–04 chapters.

[Project guide](README.md) · [Worked companion](TUTORIAL.md) · [Code guide](CODE_GUIDE.md) · [Book contents](#contents)

<a data-original-source href="../staging/ml/feature_pipeline_development/learner_planning/CHAPTER.md">Read the exact historical worked companion source</a> · <a data-original-source href="../verification/feature-pipeline-ui-independent-2026-10-05/REVIEW.md">Accepted isolated UI review</a>

**New teaching source for bounded independent review; not a registered chapter or delivered desktop lesson.** The staged Python transform has independent behavior/math/ownership/replay/trace acceptance in the E1 supplement (not included in public edition). This connected lesson, its exercises and proposed interactions have their own pending review. Main and the ML lead retain original ML01–04 ownership, integration and publication authority.

## Prerequisites and goals

Read staged ML01 tasks and splits (not included in public edition), ML03 features and owned preprocessing (not included in public edition), and ML04 units and regularization (not included in public edition). Reuse [033 mutation/copying](../../../../lessons/04_python/033_collections_mutation_and_copying.md), [063 floating arithmetic](../../../../lessons/07_scientific_python/063_floating_point_rounding_and_error.md) and [064 dtype/ownership contracts](../../../../lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md). You need finite sums, division, square roots, row/column order, basic Python tuples/lists and the distinction between a value and an object identity. No regression solver, QR execution or model fitting is needed here.

By the checkpoint you should derive the transform, predict every branch in the worked cases, explain its units/unknown categories/ownership, read the six actual public APIs and distinguish a saved transform from a provenance or generalization claim. There are **eight worked examples and twelve exercises with full solutions**.

## 1. Start with the observation, not the matrix

A raw observation is an ordered pair `(age,color)`. This v1 accepts1–30 rows with exact schema `('age','color')`. At the Python boundary, the outer container and each row are base list/tuple objects; each age is a finite base Python float or `None`. An integer such as `2`, a boolean, NumPy scalar or numeric string is not silently converted. Write `2.0` when you mean an accepted observed age. `None` is the sole numeric missing sentinel.

Color is a literal base string,1–30 characters, using ASCII letters/digits/spaces/underscore/hyphen and at least one nonspace character. `red`, `Red` and ` red ` are different. There is no trimming/case folding; categorical `None` and a space-only label reject. Targets and observation IDs are not discarded extra columns: the raw row has exactly two fields, and declaration metadata is separate.

The transform is fitted from training rows. A query supplies an observation to apply those frozen choices. It cannot change the training imputer, mean, scale or known vocabulary. A later predictor would use this named feature matrix; this pipeline itself predicts no target.

## 2. Derive train-only imputation and population scaling

| Symbol | Say it aloud | Meaning |
| --- | --- | --- |
| `m` | “m, the number of training rows” | Every imputed training row contributes to population scaling |
| `O`, `n` | “O, observed indices; n, their count” | `n≥1` is required for an observed-age mean |
| `h` | “h, the fitted imputer” | Mean of observed training ages only |
| `a_i` | “a sub i, the imputed training age” | Observed age, or fitted `h` for missing age |
| `mu`, `v`, `s` | “mu, mean; v, population squared spread; s, divisor” | Three stored scaling values |
| `z` | “z, the centered age divided by training scale” | First output feature |
| `I_missing` | “indicator of missing age” |1 if raw age is `None`,0 otherwise |

For nonempty observed set `O`, derive these values in order:

```text
h = (sum of observed training ages) / n
a_i = observed age_i, or h when age_i is missing
mu = (sum_i a_i) / m
v = (sum_i (a_i−mu)^2) / m
s = sqrt(v) if v>0; s=1 in the guarded zero-variance branch
z(query_age) = ((query_age if observed, else h)−mu) / s
```

For positive variance, `h` and `mu` have the age unit, `v` has its square, and `s` has the age unit, so `z` is dimensionless. The indicator and categorical coordinates are unitless0/1 facts. In the constant branch, the fixed numerical divisor1 is a convention: an off-training query becomes its numerical difference from the constant, rather than a measured number of nonzero training standard deviations. Changing the raw age unit changes that off-training numerical difference. Thus the guarded constant policy is not a claim of unit-invariant scaling.

This is the population spread of the chosen training column, with denominator `m`. It is not the `m−1` estimator of an unknown sampling variance. In exact real arithmetic the imputed mean equals the observed mean: observed sum is `nh`; the missing rows contribute `(m−n)h`; dividing their total `mh` by `m` gives `h`. The actual engine independently computes and stores `h` and `mu`, in row-order binary64 arithmetic. It does not replace that computation with the exact-real identity.

If real `v>0`, the centered mean is zero, so training `z` has mean0. Its squared population mean is `sum (a_i−mu)^2/(m v)=1`. This derivation assumes exact arithmetic and the stated population divisor. The implementation instead checks its positive-variance normalized mean and squared mean within the fixed absolute`1e−12` guard. A plotted mean near zero is not a proof for every possible input.

### Worked example 1 — A complete ordinary transform (H01)

Train ages`0,2,4`, all red: observed sum6, `h=6/3=2`, imputed mean2, centered values`−2,0,2`, square sum8, `v=8/3`, `s=sqrt(8/3)`. Query10 gives `z=8/sqrt(8/3)=2sqrt(6)`. Its missing indicator is0 and known-red coordinate is1, so the complete output is `[2sqrt(6),0,1,0]`. The last0 is the separate internal unknown category.

### Worked example 2 — A query changes pooled statistics (H02)

If the query10 is wrongly pooled into the training calculation, the ages become`0,2,4,10`. Mean4; centered values`−4,−2,0,6`; square sum56; variance14. The same query then gives `6/sqrt(14)`. These are different computations. H02 is a separately declared diagnostic calculation, not permission to replace H01's frozen state. The core supports learners' own valid train declarations; it cannot authenticate that newly invented IDs really come from an independent training collection.

### Worked example 3 — Missing age is not an observed mean (H03/H04)

Train `(1,red),(missing,blue),(3,red)`. Observed mean2, imputed ages`1,2,3`, mean2, variance`2/3`; scaled ages`−sqrt(3/2),0,sqrt(3/2)`; indicators`0,1,0`. Vocabulary sorts as`blue,red`. Output order is `scaled_age,age_missing,color=blue,color=red,color=UNKNOWN (internal state)`.

Apply three queries: `(missing,green)`→`[0,1,0,0,1]`; `(2,red)`→`[0,0,0,1,0]`; `(2,blue)`→`[0,0,1,0,0]`. Missing age and observed2 share a scaled number but remain different observations/features. Missing-value imputation makes no claim of unbiased recovery of an unobserved age.

## 3. Give categories names and preserve their meanings

For `k` distinct training labels, retain all known one-hot coordinates, sorted by ASCII, then one typed internal unknown coordinate. Add the unscaled missing indicator immediately after `z`. Width is `k+3≤33`. Each row activates exactly one categorical coordinate, so their sum is1. The internal unknown column is zero on training rows because those labels define the known vocabulary.

If a later solver adds a ones intercept column, that column equals the sum of the full categorical columns. It is an exact dependence, and the unknown column is also train-zero. This pipeline removes no column and performs no numerical rank diagnosis. The future predictor/solver must declare its separate policy. Feature units and encoding affect penalty geometry; changing them is not automatically equivalent to the original model objective.

### Worked example 4 — Literal labels and rawUNKNOWN (H07/H08)

Training known labels`UNKNOWN,red` produce known descriptors for both, plus a distinct `internal_unknown` descriptor. With constant age2, query `(2,UNKNOWN)` gives`[0,0,1,0,0]`; unseen green gives`[0,0,0,0,1]`. A raw word is not an internal sentinel. Separately, labels`Red,red, red ` sort as`' red ','Red','red'`. There is no case/space normalization. The full H08 output has six columns, including two numeric/indicator columns and four categorical coordinates.

### Worked example 5 — A declared zero branch, not division by zero (H05/H06)

For the supported hand case ages`7,7,7`, mean7 and variance0. The divisor is1, with zero-variance flag true; training numerical features are0 and query9 gives2. With one observed7 and two missing ages, imputation yields the same constant numerical column, while indicators still record`0,1,1`. If every training age is missing, `n=0`: the imputer has no definition and fit rejects with `no_observed_age`, before publishing state or incrementing a successful-fit counter. A missing query after a valid fit is supported.

Zero variance is guarded: a rounded zero on nonidentical imputed ages must reject. Even constant finite data can encounter unsupported sum/arithmetic ranges outside the closed hand cases; “constant” is not a blanket promise that every binary64 computation succeeds.

## 4. Finite input is not a finite computation

The engine uses separate binary64 operations, left-to-right sums starting at`+0.0`, independently accumulated imputed mean, centered squares, population division and runtime `math.sqrt`. Every intermediate and output must be finite. A nonzero product/quotient rounding to zero rejects; there is no clipping, dropping, resampling, coercion or hidden precision fallback. The accepted supported domain includes the required guards, not every possible finite raw float.

### Worked example 6 — Five different machine-arithmetic branches (H10–H14)

| Hand case | Required observed branch and reason |
| --- | --- |
| Train one`−1e154`; query`1e308` | Finite exactly`1e308`: the small relative offset does not change that rounded representable value; divisor1 |
| Train one`−1e308`; query`1e308` | `transform/range`: centered subtraction exceeds the finite range; no output published |
| Train`0,1e−200,2e−200` | `fit_transform_state/range`: nonzero centered squares round to zero; no false constant result/state/counter increment |
| Two least-positive constant binary64 ages | Supported H13 constant result: sum/division returns the original imputer hex, variance0, divisor1 and zero numerical features |
| Train`−1e150,+1e150`; least-positive query | `transform/range`: the nonzero normalized quotient underflows to zero |

These are the frozen14 hand records (not included in public edition) and independently checked bounded results, not broad benchmarks. Ordinary radical-output comparisons use the predeclared`3e−13*max(1,abs(expected))` policy. Exact indicators/categories/zeros/constant outputs and H10's`1e308` are compared exactly where required. Those oracle tolerances do not relax range failures or serialized-state validation.

## 5. An owned declaration is a workflow contract

A context is an owned local realm. A batch declaration freezes role, exact schema, aligned observation IDs, row order and values. Context/batch/observation IDs are ASCII strings in`[A-Za-z0-9_-]{1,64}`; observation IDs must be a base tuple aligned to rows and distinct within a batch. Roles are exactly`train,validation,test,query`. Only an owned same-context train batch fits; any supported role can be applied using owned frozen state.

An observation ID cannot change role/value within its context. The same observation ID with the same role/value can appear in another batch. Equal-valued observations across roles are allowed with distinct IDs. Exact batch redeclaration returns its existing handle. Caller list mutation after ingress cannot change the copied immutable witness. Every successful application returns its own writable base float64 C-contiguous NumPy storage and an immutable column tuple; changing one output does not change state or another output.

### Worked example 7 — Same values, different identity claims

Train observation`t0=(2,red)` and validation observation`v0=(2,red)` can coexist. Reusing`t0` as validation rejects `declaration_conflict`; reusing`t0` in a second train batch with the same values succeeds; changing its age to3 under the same identity rejects. Neither numeric equality nor a value fingerprint proves that two declared IDs are truly independent draws. H09 makes the copying claim concrete: caller ages`0,2,4` become`100,2,4` after ingress, with caller mean`106/3`, while owned imputer/mean stay2 and the original query10 transform remains`[2sqrt(6),0,1,0]`. Clones/equal dictionaries/foreign-context handles reject `ownership` by actual identity. Ordinary registries and frozen Python objects are a trusted-interpreter API contract, not a hostile-Python security boundary.

## 6. Save values, then establish new ownership on load

The actual engine (not included in public edition) exports these six APIs:

| Signature | Role in the workflow |
| --- | --- |
| `create_split_context(context_id)` | New context; successful-fit counter starts0 |
| `declare_batch(context,batch_id,role,rows,observation_ids,schema=RAW_SCHEMA)` | Public validate/copy/freeze/registration |
| `fit_transform_state(context,train_batch,schema=RAW_SCHEMA,choices=V1_CHOICES)` | Train-only moments/vocabulary; new state and one successful-fit increment |
| `transform(context,state,batch,schema=RAW_SCHEMA)` | Frozen application; no fit increment/vocabulary growth |
| `serialize_state(context,state)` | Owned consistency check to bounded canonical bytes |
| `load_state(context,serialized_bytes)` | Compatible public value validation to new owned state; no successful-fit increment |

### Worked example 8 — Complete actual API bridge and replay

The following unregistered staged example uses real exported functions and the ordinary H01 numbers. Read it inside the isolated engine namespace; it has no global stdout fixture and was not executed while authoring this lesson.

```python-stage
from feature_pipeline import (
    create_split_context, declare_batch, fit_transform_state,
    transform, serialize_state, load_state,
)

c = create_split_context('my_example')
t = declare_batch(c, 'train', 'train',
                  [(0.0, 'red'), (2.0, 'red'), (4.0, 'red')],
                  ('t0', 't1', 't2'))
s = fit_transform_state(c, t)
q = declare_batch(c, 'query', 'query', [(10.0, 'red')], ('q0',))
matrix, names = transform(c, s, q)
saved = serialize_state(c, s)

fresh = create_split_context('my_example')
loaded = load_state(fresh, saved)
q2 = declare_batch(fresh, 'query', 'query', [(10.0, 'red')], ('q0',))
matrix2, names2 = transform(fresh, loaded, q2)
```

Predict before running: the named query transform is`[2sqrt(6),0,1,0]`; original context has one successful fit, fresh context has zero. `loaded` is a new owned object. Artifact label`fit_1` is preserved, but it is not a global unique identity, credential or provenance token. Repeated load registers another new owned state, can reuse the exact train declaration, and still increments no fit counter. No public load receipt or manifest approval is required.

Canonical JSON is ASCII-escaped, sorted-key, compact and terminated by exactly one newline, at most128KiB. Its eleven keys retain fixed choices, schemas/column descriptors, counts, exact finite hex moments, complete row witness/fingerprint, learner declarations, artifact label and actual source/contract/runtime identities. Raw signed zero is preserved in the witness. No pickle/eval or executable object hook is used. A detached decoded dictionary has values but no registry ownership; only the public loader validates/reconstructs new owned state. It checks canonical structure before context ownership, then compatibility, detailed witness, existing declaration consistency, guarded arithmetic and exact recomputed state before atomic registration.

Moment tampering, invalid types/canonicality, swapped output meanings, incompatible identities or conflicting declared observations reject without partial state/batch registration. A different internally consistent witness describes another declared learner transform, not proven external collection truth. Loading gives no principal/test-data access. Matching reported version labels is a compatibility condition; the staged evidence does not promise universal bit equality across every OS/libm or accepted cross-runtime migration.

Read [CODE_GUIDE.md](CODE_GUIDE.md) beside the actual source in this order: domain validators and declaration conflicts → immutable registry/value storage → `_compute` arithmetic → fit/application → canonical parser/witness/recomputation/load. These private function names identify existing code to read; they are not additional public learner APIs. The development manifest (not included in public edition) is read only by the evidence driver and never gates these public calls.

## 7. Errors and evidence say what happened

`PipelineError` exposes exact `code`, `operation`, `schema`; its English detail is incidental. Direct unsupported IDs, ID tuple/alignment or within-batch duplicates use`metadata`; unsupported role/forbidden fit role uses`fit_role`; changed declared identities use`declaration_conflict`; unregistered/foreign handles use`ownership`. Raw schema/width/options use`schema`, unsupported raw types/labels use`raw_type`, size/count limits use`empty_or_limit`, no observed training age uses`no_observed_age`, guarded arithmetic uses`range`, malformed/inconsistent wire/state/compatibility uses`serialization`.

The archived contract (not included in public edition) Section7 fixes first-failure order. Direct duplicate IDs precede raw validation; alignment follows complete raw validation. Fit checks ownership, then train role, then schema/choices, witness and arithmetic. Serializer ownership precedes consistency. Loader canonical structural parse precedes ownership; detailed compatibility/witness semantics follow it. A malformed JSON payload plus foreign context therefore gives`serialization`; structurally canonical bytes with incompatible runtime plus foreign context give`ownership` first.

Every failed operation preserves checked caller values, registered declarations/state and counters. Retained E1 traces bind actual local context/batch/state labels, stable variants, observed code/schema/operation, five before/after fingerprint categories and actual code/runtime binding. Labels/hashes are evidence metadata, not authentication. Unsupported opaque inputs carry an honest no-value-snapshot marker. Source-bound checked snapshots are useful reproducibility evidence, but establish neither external collection truth nor a mathematical claim for every possible input.

## Exercises

1. For ages`0,2,4`, speak each of`h,mu,v,s,z` and derive them. Give complete red query outputs at age2 and10.
2. Replace the variance divisor3 in exercise1 with2. Derive the new query10 numerical coordinate. Explain why that is another transform, even though both center at2.
3. Derive the pooled mean/variance for`0,2,4,10`. Why does re-declaring query IDs as newly invented train IDs evade external truth checks without validating the scientific split?
4. For train`(1,red),(missing,blue),(3,red)`, give complete named outputs for `(missing,green)` and`(2,red)`. Explain the indicators and known/unknown coordinates.
5. With constant age2 and known colors`UNKNOWN,red`, compare queries`UNKNOWN` and`green`. Then sort the known labels`red,Red, red ` and calculate total output width.
6. For one observed age7 and two missing ages, compute imputed ages, variance/divisor and training indicators. What changes if all three ages are missing? Can “finite raw age” guarantee that every fitted sum is finite?
7. Classify H10–H14 from worked example6 as success, failed fit or failed application; identify the code and whether a state/fit counter was already created. Explain why a blanket subnormal ban gives the wrong H13 conclusion.
8. Prove the exact-real training mean0/squared mean1 identities when`v>0`. State what the binary64 engine checks instead and what its guard cannot prove.
9. Determine which declarations succeed: equal-valued`t0` train and`v0` validation; `t0` validation after`t0` train; `t0` same-role/same-value in a second batch; `t0` age3 after age2. Explain caller/output mutation isolation without inventing a security guarantee.
10. After worked example8, load the same bytes once more into`fresh`. Predict `fresh.successful_fits`, `fresh.registration_snapshot[2]` (state count), and artifact labels. Can a decoded dictionary be passed straight to transform?
11. Predict exact first error codes: (a) valid owned context, role`pooled` and list-valued observation IDs; (b) role`pooled` with a short otherwise valid ID tuple for two valid rows; (c) same short tuple with role`train`; (d) owned validation batch fit with wrong schema; (e) foreign state plus inconsistent apparent metadata at serialization; (f) malformed JSON plus foreign context; (g) structurally canonical incompatible runtime plus foreign context. Justify each order.
12. A colleague claims “the manifest approves learner inputs, the saved hash proves an honest train split, accepted14 fixtures prove all finite inputs work, and these desktop panels already reproduce Python exactly.” Correct all four claims and name the future integration/acceptance work.

## Full solutions

1. `h` is observed mean2; `mu` is independently computed imputed mean2; centered ages`−2,0,2`; `v=8/3`; `s=sqrt(8/3)`; `z` is the queried centered age divided by that scale. Age2 gives`[0,0,1,0]`; age10 gives`[2sqrt(6),0,1,0]`. Vocabulary is one known red label plus internal unknown. All age literals become base floats at the actual Python boundary.
2. Square sum8 divided by2 gives4, so divisor2 and query numerical coordinate`(10−2)/2=4`. Population scaling gave`2sqrt(6)`. Equal centers do not make different divisors equal, and they change distance/penalty units. This v1 freezes denominator`m`; it does not choose a sampling estimator or secretly switch policies.
3. Sum16 divided by4 gives4; centered squares`16,4,0,36` total56, giving variance14 and query`6/sqrt(14)`. Existing query IDs cannot be relabeled within their context. Invented new IDs are caller assertions, however; public ingress validates the declared workflow, not an external measurement/collection history. A scientific split needs separately bound entity/time/group/provenance/test-custody evidence, not a value hash or renamed IDs.
4. Imputer/mean2 and variance`2/3`; sorted vocabulary`blue,red`; names are`scaled_age,age_missing,color=blue,color=red,color=UNKNOWN (internal state)`. Missing green gives`[0,1,0,0,1]`; observed red2 gives`[0,0,0,1,0]`. Their numerical zeros are equal but indicator/category semantics differ. Green is supported yet unseen; it does not enlarge the fitted vocabulary.
5. The five-column outputs are`[0,0,1,0,0]` for known rawUNKNOWN and`[0,0,0,0,1]` for unseen green. Known rawUNKNOWN's descriptor is a known category, not the internal unknown. Literal labels sort`' red ','Red','red'`; k3 gives width6. Their one-hot sum equals1, so adding a ones intercept creates the exact dependence; no rank/solver call is warranted here.
6. Observed imputer7; imputed ages`7,7,7`; supported hand mean7, variance0, divisor1, indicators`0,1,1`; numerical features all0. All missing instead rejects`fit_transform_state/no_observed_age`: no fitted state or successful-fit increment. Finite raw floats may overflow during summation or squaring; for example two`1e308` training ages have an unsupported sum, despite each being finite.
7. H10 succeeds after one committed fit; application output is finite exactly`1e308` and count stays1. H11 fails application with`range`; its earlier singleton fit/state exists and count stays1. H12 fails fitting with`range`; no new state and count0. H13 succeeds with a supported constant least-positive imputer, zero variance/divisor1 and count1; it loses no nonzero centered product because centering is zero. H14 fails application with`range` after one fit because the scaled nonzero query rounds to zero; count remains1. All failures preserve existing registration/state/counters.
8. Exact centering gives`sum(a_i−mu)=sum a_i−m mu=0`; division by positive`s` gives mean`z=0`. With`s²=v`, squared population mean is`sum(a_i−mu)²/(m v)=1`. The engine independently performs guarded binary64 operations and requires its computed normalized mean within`1e−12` of0 and squared mean within`1e−12` of1. Passing a bounded fixture/guard neither proves exact arithmetic nor guarantees arbitrary input support, cross-platform equivalence or external generalization.
9. Distinct IDs`t0` and`v0` with equal values across roles succeed. Relabeling`t0` to validation rejects`declaration_conflict`. Same`t0`, same train role/value in a new batch succeeds; age3 under its bound identity rejects. Ingress copies rows into immutable tuples/state values, so caller list mutation changes only the caller. Each returned matrix owns detached writable storage, so output mutation changes only that matrix. Frozen objects/registries are ordinary trusted-interpreter invariants; Python reflection is not contained, and equal declared IDs are not authenticated external identities.
10. A second successful load makes state count2 in`fresh`, successful-fit count still0. Both saved artifact labels remain`fit_1`, but the owned states are distinct objects; no global-unique/authentication claim is attached. The exact train declaration can be reused. A decoded dictionary lacks owned registry identity and rejects`ownership` when used directly; only public validation/reconstruction establishes a new owned state. New valid learner data and public loading need no manifest approval.
11. (a)`metadata`: ID base-tuple validation precedes role. (b)`fit_role`: role precedes the later alignment check. (c)`metadata`: valid role/raw rows allow the alignment failure to be reached. (d)`fit_role`: after valid ownership, registered fit role precedes schema/choices. (e)`ownership`: serializer ownership precedes complete state consistency. (f)`serialization`: canonical structural parse precedes owned-context checking. (g)`ownership`: structurally canonical parsing succeeds, but context ownership precedes detailed runtime compatibility. The type/code/operation/schema attributes are stable; incidental prose is not the test oracle. Every failure preserves checked inputs/state/registrations/counters.
12. The manifest binds fixed development evidence and is not read by the core APIs. A saved hash binds bytes but proves no truthful collection or split. The14 records/46 groups establish bounded checked behavior under pinned source/runtime, including range refusals, not all finite floats or predictive quality. The four desktop domains are source-only proposals: their input decoder, record routing, calculations, source preservation and actual accessible desktop/reset behavior need future independent acceptance. Any JavaScript calculations need a separately frozen UI-to-Python/domain comparison gate before claiming numerical agreement; no such implementation/run occurred here. Main/ML retain integration, original-source ownership and later publication/scientific authority.

## Checkpoint and next reading

Without looking up an answer, reconstruct the operation order and ordinary/missing/constant calculations; explain full known-plus-unknown encoding and its intercept dependence; predict the finite-positive/overflow/underflow branches; distinguish immutable declared identity from external truth; and explain new owned load identity with preserved artifact label and no fit increment. Locate the six actual APIs and their typed first-failure order in the source. Then read the four proposed desktop domains (not included in public edition), separating requested UI work from accepted Python evidence. This chapter introduces no predictor, solver, study or canonical ID.
