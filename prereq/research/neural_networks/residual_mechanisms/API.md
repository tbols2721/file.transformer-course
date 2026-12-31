# Residual block: actual standalone API

This standalone implementation follows the [NN12 teaching](../12_residual_connections_and_path_sums.md). Read residual.py.txt (not included in public edition) and [the full code guide](CODE_GUIDE.md). Its independent runnable review (not included in public edition) accepts the fixed finite forward/reverse/ownership/refusal evidence and states remaining custody limits; it is not a trainer, task study or automatic publication acceptance.

## The actual three calls

```text
ResidualBlock(config, parameters) -> owned immutable block
residual_forward(block, x, *, multiplier=None) -> (detached y, owned cache)
residual_reverse(block, cache, dy) -> (detached dx, insertion-ordered dict of detached gradients)
```

`ResidualError` subclasses `ValueError`, with stable `code`, `operation` and `field`. Explanatory message text is not a serialization schema. Block properties `config`, `parameters`, `layout` and `version` and cache property `values` are actual readable diagnostics. No public update, serialization, optimizer, parameter tying, random sampling or BN state API exists.

Valid ordinary learner arrays need no fixture enrollment or approval. A development freeze restricts evidence generation, not calls to these functions. Declare the scalar objective independently; `dy` already contains any objective normalization.

## Configuration is explicit

An exact base `dict` has these ten exact base-string keys, with no defaults or extras:

| Key | Value |
|---|---|
| `input_width`, `hidden_width`, `output_width` | Base `int`, excluding bool/NumPy scalars, each >=1 |
| `activation` | Base string `relu` or `tanh` |
| `shortcut` | Base string `identity` or `projection` |
| `projection_bias` | Base bool; false for identity |
| `trainable_alpha` | Base bool |
| `alpha` | Finite base float for fixed alpha; exactly `None` for trainable alpha |
| `normalization` | Base string `none`, `pre_ln` or `post_ln` |
| `epsilon` | Exactly `None` for none; positive finite base float for active LN |

Identity requires equal input/output width and no projection bias. A learned projection is an arbitrary row matrix S:(d,e), not promised orthogonal, idempotent, invertible or full rank. Configuration `alpha=None` with a trainable bank avoids two competing gain values. A fixed zero gain still evaluates the branch under this contract and can refuse a branch arithmetic overflow; there is no implicit skip optimization.

## Bank names, shapes and order

`parameters` is an exact base dict with exactly the active names. Every value is an exact base native-endian NumPy `float64` ndarray. No list, ndarray subclass, matrix, complex/int/float32/object/bool array or implicit conversion is accepted. Every declared element must be finite. Strided/Fortran/read-only arrays are valid and copied into private C-order storage. Equal values or overlapping caller banks do not create tied parameters: each bank is independently copied.

The deterministic bank order is `W1`, `b1`, `W2`, `b2`, optional `S`, optional `c`, optional `gamma`, `beta`, optional `alpha`:

| Bank | Shape |
|---|---|
| W1, b1 | (d,h), (h,) |
| W2, b2 | (h,e), (e,) |
| S, c | (d,e), optional (e,) for learned projection only |
| gamma, beta | (d,) for pre LN; (e,) for post LN; absent for none |
| alpha | () — one zero-dimensional float64 array for trainable alpha; absent for fixed alpha |

Every bank is a differentiated parameter. There is no per-bank trainability selector. `layout` is an immutable tuple `(name, shape, start, stop)` for each C-order bank span; a scalar has one coordinate. `version` is SHA256 of canonical explicit configuration/layout and little-endian bank bytes. Equal-valued distinct blocks can have equal versions; **actual block identity**, not digest equality, binds a cache. Digests are computation labels, not authentication or data-provenance proof.

## Input, multiplier and graph

X is a nonempty rank-at-least-one plain native float64 ndarray, shape (...,d), every axis positive. Rank one is one row. All leading axes survive. Multiplier None creates ones; otherwise it must be a finite plain float64 array of exact output shape (...,e). No broadcasting, Boolean interpretation, retention-rate decoding or random draw occurs. Signed multipliers are valid ordinary fixed diagonal values; a dropout-law interpretation belongs to another protocol.

Let N be last-axis population LN with learned coordinate gamma/beta, positive epsilon inside the square root, and no running buffers. The forward computes:

```text
u=N(x) for pre_ln, otherwise x
Z1=u@W1+b1; H=activation(Z1); F=H@W2+b2
shortcut=x for identity, otherwise x@S [+c]
masked_F=m*F; branch=alpha*masked_F; z=shortcut+branch
y=N(z) for post_ln, otherwise z
```

No activation follows the residual sum. Pre LN normalizes width d; post LN width e. Input norm groups and leading-axis parameter reuse are distinct axes. At exact constant/singleton groups, c and v are zero and h is zero, but the core derivative can be nonzero for width>1. ReLU slope is zero at zero as a declared algorithmic convention; that kink is not a smooth finite-difference claim. Tanh slope uses `1-H*H` at the stored forward value.

Reverse first applies full post-LN reverse if active, obtaining q at z. It sends q through the shortcut and alpha*(q*m) through the branch. It retains masked_F to calculate trainable d_alpha=sum(q*masked_F), including alpha=0. Learned dS uses **x**, not pre-normalized u; optional dc sums q. Dense weights/biases use H and u and sum every leading use once. Full pre-LN reverse receives du from the dense branch, then its dx adds the unnormalized shortcut dx. gamma/beta receive the respective normalizer's actual upstream. No multiplier gradient or invented identity-bank gradient is returned. Final gradients have exactly bank names/shapes/order, including scalar alpha shape ().

## Deterministic errors and precedence

The first failing check wins. Python signature binding errors remain ordinary `TypeError` for wrong argument counts/unrecognized keyword arguments; interpreter allocation failures are outside the typed numerical contract. The supported bounded driver uses available memory, ordinary trusted Python objects and no concurrent caller mutation.

| Operation | Complete ordered checks |
|---|---|
| constructor | Config container (`type`), key types (`type`), exact keys (`layout`); widths in d/h/e order (base type then positive shape); activation/shortcut/normalization in that order (base type then supported enum); projection_bias/trainable_alpha base bools; identity equal-width (`shape`) then inactive projection bias (`layout`); trainable alpha inactive config value (`layout`) or fixed scalar base type then finite domain; inactive epsilon (`layout`) or active base type then positive finite domain; parameter container, key types, exact active names; each bank in layout order checks base array/dtype (`type`), exact shape (`shape`), finite entries (`domain`), then private copy; digest and registration last |
| forward | Exact owned block from this loaded module (`ownership`), unchanged handle version (`mismatch`); X base array/dtype (`type`), nonempty rank/axes and incoming width (`shape`), finite (`domain`); supplied multiplier base array/dtype, exact shape, finite in that order; full ordered forward arithmetic (`range`); detached output and complete private values prepared; cache registered last |
| reverse | Owned block, version metadata; owned exact cache (`ownership`); cache metadata unchanged (`mismatch`); actual originating block and version match (`mismatch`); dy base array/dtype, exact output shape, finite; complete reverse arithmetic (`range`); internal full bank-name set (`layout`), then gradient shape (`shape`)/finite (`range`) in bank order; detached return last |
| `config`, `parameters`, `layout` properties | Owned block then version metadata, with operation strings `config`, `parameters`, `layout` |
| `cache.values` | Owned cache identity, its captured block/metadata matching; recursively detached array diagnostics; operation string `cache.values` |

Codes are exactly `type`, `shape`, `domain`, `layout`, `ownership`, `mismatch`, `range`. Constructor operation is `ResidualBlock`; function operation is its exact public name. Fields identify exact config/bank/input names; arithmetic overflow trapped by NumPy reports field `arithmetic`, while explicit finite checks report their labeled expression. External tests assert operation and code; controls with one deterministic structural failure also assert field. Combined-invalid controls freeze the first structural field explicitly. No outcome depends on dict insertion order: config and banks have the fixed sequence above.

An unregistered forged handle or handle from a separately loaded module fails ownership, even if its printed version matches. An owned cache with another block fails mismatch, even for equal values/layout. Changing parameters means constructing a new block; the original immutable block/cache remain valid together. There is no global current-version pointer and no in-place update. Calling that old cache invalid with its own original block would invent a different contract.

## Finite arithmetic and atomicity

Every matrix product, bias sum, gain/multiplier product, residual sum, LN moment/centering/square/root/division, reverse product/reduction and returned gradient checks finiteness. NumPy over/invalid/divide faults map to range; underflow can round. Nonconstant LN variance rounded to exactly zero refuses; a nonpositive rounded scale refuses. This is the same bounded mathematical convention explained by accepted NN11, independently implemented here; no old engine is imported. Mean overflow can refuse even a mathematically constant group before its constant correction. A zero gain does not rescue a nonfinite evaluated branch. Finite output does not certify relative accuracy, exact-real derivatives, nonsingularity or stable training.

Validation and arithmetic do not mutate caller arrays, private banks, existing caches or external state. Constructor registers only after all validation/copies/digest; forward registers only a fully computed cache; reverse registers nothing and returns only after all gradients pass. On refusal, no partial success tuple/gradient/cache is published. Memory exhaustion/interpreter-hostile access to private registries is not an atomic-security promise.

Output y, dx, every gradient and property diagnostics are separate writable copies, detached from private storage and each other. Private arrays are readonly and not returned by public properties. Frozen handles resist ordinary assignment. Readonly flags, private names and weak registries support ordinary ownership workflows; hostile `object.__setattr__`, monkeypatching/private-registry access and concurrent mutation are not a security boundary. Strong live handles are retained by the future driver when auditing weak registry membership. A cache retains its actual block strongly so its matching parameters survive while the cache exists.

## Demonstrated scope and remaining work

The literal inputs (not included in public edition) identify bounded retained development evidence, not public permission. Final acceptance (not included in public edition) binds the demonstrated numerical and one actual negative source-guard scope. The full contract above remains separate from residual trainer integration, sampled-mask/RNG or optimizer state, any task study and actual canonical reader placement. Ordinary valid learner calls do not require an approved fixture manifest.