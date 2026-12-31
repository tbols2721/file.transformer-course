# Feature pipeline v1: mathematics before the implementation

> **Current companion route — recorded feature-pipeline practice.** Read the derivations and actual Python code beside the four retained-case views. The panels select recorded Python values and perform no live fit/load. The original code guide below retains its historical status wording and complete code. This project-only route does not deliver ML01–04 chapters.

[Project guide](README.md) · [Worked companion](TUTORIAL.md) · [Code guide](CODE_GUIDE.md) · [Book contents](#contents)

<a data-original-source href="../staging/ml/feature_pipeline_development/CODE_GUIDE.md">Read the exact historical code guide source</a> · <a data-original-source href="../verification/feature-pipeline-ui-independent-2026-10-05/REVIEW.md">Accepted isolated UI review</a>

**Staged author development candidate. Independent implementation acceptance is pending.** This code transforms declared observations into named features. It learns no predictor, loss minimizer, target relationship or generalization result. Main and the ML lead retain integration and scientific release authority.

Read the complete staged ML03 feature/ownership lesson (not included in public edition) and ML04 units/penalty lesson (not included in public edition) first. The exact contract archive (not included in public edition) has the statically cleared bytes; its historical header describes the earlier planning stage. Later F1 closure (not included in public edition) and Main's separate activation authorize this isolated development. This guide does not rewrite those records.

## 1. The transform, in symbols and words

Each raw row is `(age,color)`. Age is a finite base Python float or `None`; color is a literal supported ASCII label. The ordered raw schema is exactly `('age','color')`. Training has `m` rows, from1 to30; let `O` be indices with observed age and `n=|O|≥1`.

```text
h = (Σ over i in O of age_i) / n       observed training imputer
a_i = age_i if observed, else h        imputed training ages
mu = (Σ_i a_i) / m                     imputed population mean
v = (Σ_i (a_i−mu)²) / m                population squared spread
s = sqrt(v) if v>0; else1              divisor, with the guarded constant case
z(age) = ((age if observed else h)−mu) / s
```

Read `mu` as “mu, the fitted training mean,” `v` as “population variance of the imputed training column,” and `s` as “the positive fitted divisor.” The denominator is `m`, not `m−1`. No assumption of unbiased missing-value recovery follows from using an observed mean. In exact arithmetic `h=mu`; binary64 left-fold operations independently compute and store them, so the implementation never substitutes that algebraic equality for the specified arithmetic.

The missing indicator is1 for `None`,0 otherwise. It distinguishes an imputed mean from an observed age equal to the mean, even though their numerical `z` can coincide. For `k` distinct training colors, preserve all `k` known categories sorted by ASCII plus one separate internal unknown category. An unseen supported color activates that last category without changing the vocabulary.

The output is `[z, missing, known_0, ..., known_(k−1), unknown]`, width `k+3≤33`. Every row's categorical coordinates sum to1; the unknown column is zero on training rows. A later intercept column of ones is therefore dependent on the complete categorical sum. This pipeline removes no column and proves no numerical rank diagnosis. Raw color `UNKNOWN` can be a known category: its descriptor is `known_category`, while the other has descriptor `internal_unknown` and display name `color=UNKNOWN (internal state)`.

### Work a complete example before running it

Train ages `0,2,4`, all red: `h=mu=2`, centered ages `−2,0,2`, square sum8, `v=8/3`, `s=sqrt(8/3)`. Query10 yields `z=8/sqrt(8/3)=2sqrt(6)`. Output names are `(scaled_age,age_missing,color=red,color=UNKNOWN (internal state))`, output `[2sqrt(6),0,1,0]`.

Pooling the query into training instead gives mean4 and variance14, producing `6/sqrt(14)`. H02 deliberately computes that contrasting state under separate development declarations; it never replaces H01's fitted state. This comparison exposes a changed computation, without claiming that declared IDs prove how observations were collected.

Train `1,missing,3`: imputer2, imputed ages`1,2,3`, variance`2/3`. Training numerical features are `−sqrt(3/2),0,sqrt(3/2)` and indicators`0,1,0`. A missing query and observed2 retain different indicators. Constant ages7 give variance0 and divisor1; query9 then gives2. The constant convention applies only when all imputed ages are numerically identical.

## 2. Finite arithmetic is a domain condition

`_sum` starts at `+0.0` and adds in row order. `_compute` forms the observed sum/count, independently forms the imputed sum/count, subtracts the stored mean, multiplies each centered value by itself, sums those squares, divides by the training count, then takes `math.sqrt`. Python operations remain separate; NumPy is used for the final owned array, not for reassociated mean/variance arithmetic.

`_finite`, `_product` and `_quotient` reject nonfinite intermediates and a nonzero product or quotient that rounds to zero. A rounded zero variance on a nonidentical imputed column rejects. Positive variance also requires training normalized mean and squared mean within absolute`1e−12` of0 and1. This is an unsupported-range diagnostic, not an exact-real theorem or adjustable acceptance knob.

Binary64 has finite spacing. One training age`−1e154` with divisor1 can transform query`1e308` to finite exactly`1e308`: adding the tiny relative offset cannot change that representable value. Training`−1e308` instead creates a centered difference beyond the finite range and rejects. Ages near`1e−200` create nonzero squares that underflow and reject. A constant least-positive binary64 value can use divisor1; subnormal values are not blanket forbidden. With training`±1e150`, dividing a least-positive query by the fitted scale loses a nonzero result and rejects. H10–H14 separate these cases explicitly.

The ordinary hand oracle tolerance is `3e−13*max(1,abs(expected))`, independent of the normalization guard. Zeros, indicators, categories, constant integer outputs, structure and H10's`1e308` use exact comparisons where required. Saved-state validation always recomputes canonical hex values exactly, never under an oracle tolerance. `math.sqrt` is the current runtime's implementation; pinned Python/NumPy identity and measured source/host evidence do not establish universal bit equality across every OS/libm with the same version labels. Migration is unsupported.

## 3. Public declarations, ownership and six functions

Use your own valid1–30-row example directly. There is no approval argument or manifest lookup in the core API.

```python-stage
from feature_pipeline import (
    create_split_context, declare_batch, fit_transform_state,
    transform, serialize_state, load_state,
)

c = create_split_context('my_example')
t = declare_batch(c, 'my_train', 'train',
                  [(0.0, 'red'), (2.0, 'red'), (4.0, 'red')],
                  ('t0', 't1', 't2'))
s = fit_transform_state(c, t)
q = declare_batch(c, 'my_query', 'query', [(10.0, 'red')], ('q0',))
matrix, columns = transform(c, s, q)
saved = serialize_state(c, s)

fresh = create_split_context('my_example')
loaded = load_state(fresh, saved)
q2 = declare_batch(fresh, 'my_query', 'query', [(10.0, 'red')], ('q0',))
matrix2, columns2 = transform(fresh, loaded, q2)
```

| API | What it establishes |
| --- | --- |
| `create_split_context(context_id)` | Fresh registered context with empty registries and successful-fit count0; equal valid textual IDs still name separate ownership realms |
| `declare_batch(context,batch_id,role,rows,observation_ids,schema=RAW_SCHEMA)` | Validated copied immutable values and aligned tuple IDs, registered within this context |
| `fit_transform_state(context,train_batch,schema=RAW_SCHEMA,choices=V1_CHOICES)` | Owned train-only state; commits once and increments successful fits once |
| `transform(context,state,batch,schema=RAW_SCHEMA)` | Frozen application on an owned batch of any supported role; fresh detached matrix and immutable column tuple |
| `serialize_state(context,state)` | Owned, consistent state to bounded canonical JSON bytes |
| `load_state(context,serialized_bytes)` | Publicly validated compatible witness to fresh owned state, without a successful-fit increment |

Identifiers are base strings in `[A-Za-z0-9_-]{1,64}`. Roles are exactly `train`, `validation`, `test`, `query`. A batch ID freezes role, ordered rows, observation IDs and schema. Exact redeclaration returns the same batch handle. An observation ID freezes its role and raw value within a context; the same ID/role/value can recur in another batch. Reusing that ID under another role/value rejects. Identical values across roles succeed with distinct IDs. Signed zero is retained in canonical witness bytes, so its raw identity can differ even though its numerical value is zero.

`Context`, `Batch`, `State` are frozen slot dataclasses. Context registries are module-private, keyed by actual context objects; batch/state membership is actual object identity. Equal dictionaries, shallow clones or foreign-context/foreign-module handles do not gain ownership. The loader constructs new owned objects from values. Registries enforce an ordinary trusted Python workflow, not truthful external provenance or containment of a hostile interpreter. Do not mutate private internals/module constants. The controlled `object.__setattr__` fault fixture in T06 demonstrates detection of inconsistent owned state; it is not a public mutation interface.

`State.values` returns a detached diagnostic JSON-shaped copy; mutating it changes no owned state. `Context.registration_snapshot` returns immutable names/state count/fit count; `Context.successful_fits` is read-only. State storage consists of tagged immutable tuples/scalars, and batches own tuple rows. Each output is a base `numpy.ndarray`, float64, writable C-contiguous owned storage with no base owner. Two calls share no memory. All validation and local arithmetic precede published results; failure changes no inputs, registered state/declarations or counters.

Artifact labels are `fit_<successful-fit ordinal>` within the source context. Loading preserves that serialized label but creates a fresh owned-object identity; labels are not global unique keys, credentials or provenance proofs. Loading a label already seen never authorizes a foreign handle. Repeated load is supported; it can reuse the exact owned train batch and registers a new state each time, without fitting.

## 4. Read the implementation in this order

1. Read constants, identifier/raw/schema validators and `_wire_rows`: understand accepted domains before transformations.
2. Read `_freeze`/`_thaw`, frozen classes and registry helpers: distinguish immutable values, detached diagnostics and actual owned identity. Tags retain JSON object/array/scalar distinctions.
3. Read `declare_batch`, `_signature`, `_conflicts`, `_register_batch`: inspect all validations before atomic publication and signed-zero-sensitive fingerprints.
4. Derive Section1 formulas, then read `_finite`, `_sum`, `_product`, `_quotient`, `_compute` and `_columns`. Explain each check before its corresponding operation.
5. Read `fit_transform_state` and `transform`: train role, counter commit, fixed output semantics and allocation after application arithmetic.
6. Read `_structure`, `_parse`, `_decode_hex`, `_wire_semantics`, `_consistent_state`, `serialize_state`, `load_state`: follow structure → owned context → compatibility → witness/declared identity → arithmetic → exact state comparison → commit.

Canonical JSON uses ASCII escapes, sorted keys, compact separators and exactly one trailing newline; cap128KiB. Duplicate/unknown/missing keys, NaN/Infinity, noncanonical bytes, incorrect nested shapes and unsupported versions reject. Hex floats must be finite and canonically round-trip; witness rows preserve order and labels. The fingerprint is SHA256 of the specified canonical typed raw record. The payload includes all eleven contract keys, choices, descriptors, counts, witness/declarations and actual code/contract/Python/NumPy identities. A content hash is recorded externally, not embedded as a self-hash or treated as authenticated collection evidence.

The loader reconstructs absent train declarations only after all checks succeed. Existing observations cannot be relabeled through loading. Tampered moments can pass parsing yet fail exact recomputation; no partial train batch/state is then registered. A wholly different internally consistent witness describes another learner-declared transform; it need not appear in the development fixture manifest. Loading confers no held-out principal-data access.

## 5. Typed errors and precedence

Every `PipelineError` has exact `code`, `operation` and `schema` attributes. Use those rather than incidental English text. The archived contract Section7 is normative: direct metadata checks precede role; duplicate IDs precede raw validation; alignment follows complete raw validation. Declaration then checks existing batch before observation conflicts. Fit checks ownership before train role, then schema/choices and witness before arithmetic. Transform checks context/state/batch ownership before schema/state consistency/batch witness/application.

Serialization ownership precedes state consistency and byte cap. Load byte input/cap/canonical structural parsing precede context ownership; compatibility/detailed witness semantics follow it. Thus malformed JSON plus foreign context reports `serialization`; structurally canonical bytes plus foreign context and incompatible runtime report `ownership`. Invalid direct metadata uses `metadata`; invalid wire metadata uses `serialization`. A valid witness conflicting with an existing declared identity uses `declaration_conflict`. Unsupported guarded arithmetic uses `range`.

## 6. Evidence and learner checkpoints

HAND_FIXTURES.json (not included in public edition) freezes fourteen typed raw fixtures and independently specified rational/radical expectations. FIXTURE_MANIFEST.json (not included in public edition) binds their bytes before first engine execution. Only check_development.py (not included in public edition) reads that manifest, for evidence continuity. The implementation never consults it. The runner derives hand numbers using `Fraction`/80-digit `Decimal.sqrt`, not engine moments or the engine's `math.sqrt` path, and records exact API behavior and output storage checks.

The retained author results (local/historical artifact omitted) report46/46 groups,104 typed rejections, exact compatible save/load replay and fresh storage. Execution receipt (local/historical artifact omitted) retains command, source hashes, timestamps, exit and stdout/stderr. The earlier attempt01 (local/historical artifact omitted) also passed46 groups, with102 rejections; its archived source/test bytes and the structural-type precedence fix are retained in repair evidence (local/historical artifact omitted). The fixture bytes never changed. These results are author evidence pending independent rederivation and runtime review; they establish no predictive improvement, solver correctness, full curriculum or scientific study.

Before inspecting code, answer these and then verify against the complete ML03/04 solved lessons:

1. Why is the imputed mean computed separately from the observed-only mean? Which equality is exact-real, and which behavior is the binary64 specification?
2. How can equal age values have different missing indicators? Why can a known raw `UNKNOWN` coexist with the internal unknown coordinate?
3. Why does full one-hot plus an intercept create a dependence? Why is removing a column a later model/solver decision?
4. Which declaration fails when an observation ID is relabeled? Which succeeds for equal-valued independent observations with distinct IDs?
5. Why does a successful load create ownership without proving external provenance or incrementing the fit counter?
6. Predict H10's success and H11/H12/H14's rejection before executing them. Distinguish a finite input from finite representable intermediate arithmetic.
7. Predict T07's two different codes from the specified load order. Explain why failure must leave all registration/state/counter snapshots unchanged.

Model selection, QR/solver calls, training, principal studies, canonical integration and desktop publication remain outside this candidate.
