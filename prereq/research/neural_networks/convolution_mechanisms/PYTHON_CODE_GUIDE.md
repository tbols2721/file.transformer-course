# Read every spatial loop from the chapter

Start with the accepted [chapter](../13_convolutions_shared_weights_and_pooling.md),
[12 calculations](HAND_EXAMPLES.md) and
[roadmap](CODE_ROADMAP.md). This actual code has separately accepted finite numerical checks and an ordinary
walkthrough. The namespace changes no existing array tape. Read the [21-group
saved review](../../../staging/nn13_convolution_development/reviews/attempt01-saved-review.md) and
walkthrough review (not included in public edition)
for the bounded evidence after deriving the equations.
The contract (not included in public edition) defines types and refusal behavior.

## Arrays, settings and returned values before code

`NCHW` names batch, channel, height and width. To represent hand example1's
vector, use shape `(1,1,1,4)`; its kernel `(1,1,1,2)` has one output channel,
one local input channel, one row and two unflipped taps. `np.array(...,
dtype=np.float64)` is deliberate conversion into this interface; `.reshape`
names those logical axes. It does not create a hidden mean-loss denominator.

`parameters(K,b,version=0)` returns a registered handle with owned snapshots.
`conv_forward(X,p,...)` returns `(Y,cache)`. This tuple contract is local and
differs from NN09's dense Network cache-return contract. `conv_backward(Delta,
cache,p)` returns `(dX,dK,db)` in original shapes. Delta is fixed by your scalar
objective. A cache is saved forward state; changing caller X/K/b later changes
neither the saved function nor its reverse. Create a new parameter handle for
new values and do a new forward, rather than reverse an old cache with it.

`parameter_values(p)` and `cache_values(cache)` are detached inspection copies.
The fixed-kernel adjoint takes `(Delta,K,original_input_shape)` with no bias.
Average/max pool forward return `(Y,cache)`, and their matching reverse returns
only dX. Average divisor is explicitly `full` or `real`. Max has the declared
`first_row_major` tie policy. No call asks for an agent/root approval.

## Map the forward code to chapter sections2–3

Read `convolution.py:_conv_geometry` first. It checks C/O group divisibility and
local kernel width C/G. `_spatial` implements E=d*(K-1)+1, then the floor shape
formula from section2. Positive extents and declared loop budgets precede
allocation; top/bottom affect height, left/right affect width.

In `conv_forward`, the n/o/u/v loops enumerate legal outputs. `og=O/G`,
`group=o//og`, `global_c=group*cg+c` implement section3's group block. The a/t
loops name actual trainable kernel taps. The i/j formulas are the original
input coordinate: stride moves the output origin, padding subtracts its
offset, dilation spaces taps. The inside check reads no padded array at all;
out-of-range terms are constant zero. `value=b[o]` occurs once before taps.
The kernel is never flipped. Example2 can distinguish these orientations.

## Map scatter and sums to section4

`conv_backward` allocates fresh dx/dk/db. Its output/tap coordinates repeat the
declared forward map, not a new flipped/cropped convention. `q` is one Delta
entry. `db[o]+=q` is outside c/a/t, exactly once per output. At a real input,
`dx[...] += q*K[...]` adds every route to that input; `dk[...] += q*X[...]`
adds every use of that shared parameter. Example1's middle-input collisions,
example5's center pixel and example7's disconnected groups catch distinct
mistakes. Returning fresh arrays lets a surrounding graph sum intentionally
tied calls; this library does not update a parameter or record a global tape.

## Read the adjoint without calling it an inverse

Section5 and example8 define a fixed-kernel linear operator. `conv_adjoint`
validates the exact original input shape, then scatters Delta times K into
that space. The length-five case returns an uncovered zero coordinate; it
does not recover its missing value. The affine forward's bias is absent here.
For a biased forward dot check, include b dot db separately, as example6 does.

## Read pooling and branch custody

`_pool_forward` uses the same i/j coordinate formulas and checks real entries.
Average accumulates values and records the real count, choosing either the
fixed full tap count or the real count divisor. No padded constant gets a
gradient slot. Max initializes its winner from the first real value; it never
uses zero as a candidate padding value. Strict `sample>value` keeps the first
tie. The saved winner, not a recomputation after X changes, controls reverse.
`_pool_backward` scatter-adds overlapping routes. Example11's negative values
and two divisors, and example12's repeated winner/tie, make these rules visible.

## Reconstruct ordinary small examples

The runnable `walkthrough.py` displays examples1,3,11 with every shape and
fixed seed exposed. From the repository root, once using the supplied code in
your own practice environment:

```text
/usr/bin/python3 -I -B staging/nn13_convolution_development/walkthrough.py
/usr/bin/python3 -I -B staging/nn13_convolution_development/test_convolution.py
```

These are ordinary learner commands, not an approval protocol. The ordinary walkthrough was run once from the repository root and its saved
values for examples 1, 3 and 11 were independently checked. The 21-group test
outcome is separate retained evidence; neither is rerun by reading this guide.
External-cwd walkthrough execution is not claimed. The existing system NumPy
source is `/usr/lib/python3/dist-packages/numpy`; no install is requested here.

Predict Y=(1,2,3), dX=(2,3,-4,1), dK=(2,4), db=2 before running example1.
Change a signed seed and enumerate its paths yourself. Then draw example3's
origins -1,1,3 and identify padding constants. Rebuild example5's2D arrays,
then example7's groups. Compare the test's independent Fraction matrix rows:
they search all input coordinates and solve congruences rather than calling
the candidate's geometry/tap helpers. The dense reference is deliberately
small and slow for inspection, not an optimized backend.

## Checkpoint and remaining work

Can you explain every index and every `+=`, name the scalar objective and
original shape, show a wrong-rule witness, and state why max ties are not
smooth? Follow the chapter's24 exercises and full solutions, then the full
course map. Shape-matched residual composition, channel/spatial normalization,
trainer/data/optimizer/checkpoint/evaluation and acceleration remain separate
work. The canonical browser views are bounded hand demonstrations, not that
training system. A correct primitive test would establish
only its declared finite programming scope.
