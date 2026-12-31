# Complete worked solutions — 24 historical mechanism exercises

These are author-derived exact hand solutions, not independently executed model results. Read the [exercises](EXERCISES.md) first, and use the [full trace](WORKED_TRACE.md) to check state order. Historical alpha motivation, local timing/teacher/readout conventions and intentionally altered controls are different kinds of claim. These remain hand-derived solutions; the separate [code guide](CODE_GUIDE.md) and retained report (not included in public edition) describe the implementation and recorded outcomes.

## 1. Equality is part of the detector

In input order 00,01,10,11, `−x_0−x_1` is `0,−1,−1,−2`. Threshold `>=0` gives activities `1,0,0,0`. Strict `>0` gives four zeros. The only activity occurs exactly on the threshold; a strict-rule replacement erases the represented 00 pattern. This is a legal boundary input, so it genuinely distinguishes the two algorithms rather than testing outside the input domain.

## 2. Three other prefix detectors

For 11, use `x_0+x_1>=2`. Sums are `0,1,1,2`, so activities are `0,0,0,1`. For 01, use `−x_0+x_1>=1`; sums `0,1,−1,0` give `0,1,0,0`. For 10, use `x_0−x_1>=1`; sums `0,−1,1,0` give `0,0,1,0`.

Origins and thresholds are fixed, and their signs describe incoming contributions. Alpha does not change them. The persistent outgoing `V_j` changes when a cell is actually active during the reinforced interval. Rewriting the fixed threshold as a negative offset changes notation, not ownership or the learning rule.

## 3. Shapes, metadata and changing coordinates

Six sensory bits and sixteen association cells give `C:(16,6)`, `theta:(16,)`, `M:(2,16)`, `V:(16,)`. C stores 96 entries. Twelve two-origin rows contribute 24 nonzero coefficients; four one-origin rows contribute four, for 28 nonzeros. Each response has ten memberships, so M contains twenty ones among its 32 stored entries. There are sixteen thresholds. The changing state has sixteen cell values, not twenty membership-owned values.

Stored fixed scalar entries total `96+16+32=144`, separately from sixteen changing values. Counting nonzeros is another useful count but does not replace shape. There is no changing threshold or output bias. An algebraically equivalent expression `sum Cx−theta` is still evaluated using fixed theta; it does not introduce an update coordinate.

## 4. Sets and shared column

Union is `{0,1,2}`; intersection `{2}`. Relative to U, `U\S_0={1,3}` and `U\S_1={0,3}`. The disjoint categories are exclusive-to-0 `{0}`, exclusive-to-1 `{1}`, shared `{2}`, neither `{3}`. Together they cover U without duplication.

Membership rows are `(1,0,1,0)` and `(0,1,1,0)`. Shared column 2 contains two ones, representing two response memberships of one cell. Its single owned value is read twice by different source sums; it is not two values or two updates. The complement of a source is not generally another whole source.

## 5. Complement inhibition versus other-set suppression

Origin rows applied to `(1,0,1)` give z=`(1,0,1,1)`. All thresholds are one, so raw=`(1,0,1,1)`. Teacher 0 multiplies by M's first row, giving actual=`(1,0,1,0)`. Alpha delta is that same vector.

Suppressing S_1 instead leaves cells in `U\S_1={0,3}`, giving `(1,0,0,1)`. It wrongly removes shared cell 2 and wrongly permits outside-union cell 3. This fixture detects both errors. If source sets were disjoint and covered U, complement and other-set suppression might accidentally coincide; that narrower example would be insufficient for this contract.

## 6. Correct response and persistent gain

Old scores are `I_0=1/2+1/4=3/4`, `I_1=1/4`; free response 0 is unique and positive. Actual delta `(1,0,1,0)` gives `(3/2,1,5/4,2)`. Source totals are `3/2+5/4=11/4` and `1+5/4=9/4`.

Same-input post-update scores are `11/4` and `5/4`. The exclusive response-1 cell is inactive, so its value one appears in T_1 but not I_1. Alpha depends on actual reinforced activity, not correctness; both active cells gain despite a correct old response. A mistake-gated update would leave the initial values unchanged and would violate the declared alpha transition.

## 7. Events 2 and 3

Event 2 input `(0,1,0)` has raw/actual `(0,1,1,0)` under teacher 1. From `(3/2,1,5/4,2)`, old scores are `(5/4,9/4)` and old difference `−1`. New values `(3/2,2,9/4,2)` give same-input scores `(9/4,17/4)` and difference `−2`. Source gains `(1,2)` follow from the shared and exclusive active cells.

Event 3 input `(1,1,0)` has raw `(1,1,1,0)`. Old scores `(15/4,17/4)` give difference `−1/2`, free response 1, wrong for teacher 0. Forced actual `(1,0,1,0)` gives new `(5/2,2,13/4,2)`, source gains `(2,1)`, and same-input scores `(23/4,21/4)`, difference `1/2`. The wrong exclusive cell 1 stays two: it is inhibited, not negatively corrected. The shared gain cancels in both score differences; the changed exclusive value explains the difference movement.

## 8. Event 4 is not deletable history

Input `(0,0,1)` gives origin sums/raw `(0,0,0,1)`. Source sets omit cell 3, so scores `(0,0)` produce abstention. Teacher 0 inhibits cell 3, leaving actual/delta all zero. State remains `(5/2,2,13/4,2)`.

Raw activity is not reinforced activity. Cell 3 gains zero because it is outside the forced source, not because a free score was zero. The event still consumes a prescribed presentation and supplies an observed abstention. A cursor/journal must retain it. Skipping it might leave final values unchanged while falsifying exposure count, input sequence and reported coverage.

## 9. Owned counts and final vector

Cell 0 is actually active at events 1,3,5,7: count four. Cell 1 is active at 2,6,8: three. Cell 2 is active at 1,2,3,5,6,7,8: seven. Cell 3 is never actually active: zero. Add to initial state:

```text
(1/2,1,1/4,2) + (4,3,7,0) = (9/2,4,29/4,2).
```

The total is `4+3+7=14` owned increments. This calculation is a recurrence sum over actual activity; counting raw-active cell 3 or source memberships would give a different, incorrect result for this convention.

## 10. Source-total proof and counts

Define `T_r(V)=sum_{j in S_r}V_j`. Substitute `V_new,j=V_old,j+a_j` and distribute the finite sum:

```text
T_r(V_new)-T_r(V_old)
= sum_{j in S_r}(V_old,j+a_j)-sum_{j in S_r}V_old,j
= sum_{j in S_r}a_j.
```

For event 1, source-0 cells 0 and 2 are active, so count two; source-1 cell 2 is active and cell 1 inactive, so count one. Both sets have total size two: active count one is not total count two. Over the trace, source 0 gains cell-0 count four plus shared count seven, totaling eleven; source 1 gains three plus seven, totaling ten. No approximation or statistical assumption is used.

## 11. Fourteen versus twenty-one

Source sums count shared cell 2 twice, once per set. Cumulative source gains are `11+10=21`, whereas owned gain is fourteen. Their difference seven is precisely the shared-cell gain. Initial totals `(3/4,5/4)` plus `(11,10)` give `(47/4,45/4)`.

An update per membership would give shared cell 2 two increments in every event where it is actually active. Its seven actual intervals would then add fourteen, producing `V_2=57/4` instead of `29/4`. That changes the cell recurrence, not merely aggregation. The valid duplication is in reading a sum, not owning or updating a cell.

## 12. Shared-only actual activity and score cancellation

Input `(1,0,0)` gives raw `(1,0,1,0)`. In this separate forced-response-1 fixture, multiply by `(0,1,1,0)` to obtain actual/delta `(0,0,1,0)`. This is realizable actual reinforced activity under that contrary intervention; it is not a claim that the original OR origin row could be raw-active while both x_0 and x_1 are zero.

For any fixed evaluated input x*,

```text
I_0(x*,V)-I_1(x*,V)
= sum_j (M[0,j]-M[1,j]) a_raw,j(x*) V_j.
```

Shared j=2 has coefficient zero. Incrementing only V_2 leaves the difference unchanged for every x*: when its raw bit is one both scores rise by one, and when zero both rise by zero. Each source total nevertheless rises by one. This depends on equal shared contributions in the frozen local readout, not a universal property of every overlapping network.

## 13. Different readouts, different winners

All cells are active. Sum scores are `3` and `2+2=4`, predicting response 1. Source sizes one and two give means `3/1=3` and `4/2=2`, predicting response 0. Both readouts are well-defined, with a unique positive winner.

The fixture does not prove mean readouts are intrinsically wrong. It shows sums and means are different algorithms when sizes differ. If a protocol freezes sums, silently normalizing violates it. Equal-sized main sets can conceal the substitution because dividing both scores by the same positive ten preserves order; an unequal fixture is therefore meaningful verification.

## 14. Teacher forcing versus endogenous reinforcement

Before event 3, old values are `(3/2,2,9/4,2)`, raw `(1,1,1,0)`, scores `(15/4,17/4)`. Teacher-forced response 0 yields actual `(1,0,1,0)` and new `(5/2,2,13/4,2)`. Same-input difference is `5/2−2=1/2`.

The old endogenous winner is response 1. Forcing it yields actual `(0,1,1,0)` and new `(3/2,3,13/4,2)`. Difference is `3/2−3=−3/2`, strengthening the teacher-incorrect preference. Both use alpha delta equal to actual activity; they differ in the dominance intervention. The gain equation alone cannot establish supervised error correction or a convergence theorem.

## 15. A tie does not specify the reinforced phase

After event 3, old V=`(5/2,2,13/4,2)`. Event-4 raw activity `(0,0,0,1)` produces no transmitting source cells and a `(0,0)` tie. Teacher-forced response 0 suppresses outside S_0, including cell 3, giving zero delta and unchanged V.

The separately declared endogenous tie convention selects no winner and leaves raw activity uninhibited during one reinforced interval. Alpha then increments cell 3, producing `(5/2,2,13/4,3)`. Neither response acquires a transmitting cell for that input. Abstention describes readout, not raw or actual activity by itself. These are local alternatives; the chosen phase convention must be recorded before interpreting a transition.

## 16. Two wrong update witnesses

Event 1 has correct free prediction 0 and nonzero delta `(1,0,1,0)`. It refutes a mistake-only alpha rule on a legal input. Event 3 has teacher-incorrect free response 1, but inhibited cell 1 receives delta zero and retains value two. It refutes a negative-error correction attributed to alpha.

Introducing an error predicate or signed subtraction adds objects absent from the cell-activity recurrence. A modern mistake-update classifier may be useful as a different algorithm, but it needs its own specification and cannot be substituted while claiming to reconstruct this historical mechanism.

## 17. Structured representation already solves the task

Each binary prefix is exactly one of 00,01,10,11, and the four threshold tables give one active detector type. Three copies feed the stipulated correct source. Let q count active shared nuisance bits. Initial values one give scores `I_y=3+q`, `I_(1−y)=q`; teacher-oriented gap three is strictly positive. That proves all 64 classifications, including unpresented suffixes, are already correct.

Teacher forcing preserves all three active signal copies. After prefix p appeared `n_p` times, each has value `1+n_p`. Shared nuisance values are `1+c_k`; their identical terms cancel. Gap becomes `3(1+n_p)>=3`. Reinforcement increases that score difference but cannot improve classification from an initial zero error. The initial assignment proves representational construction, not discovered or learned classification. Scores are unnormalized local amplitudes, not probabilities.

## 18. Exact finite family counts

There are `2^6=64` binary inputs. Each of four first-two-bit prefixes has `2^4=16` suffixes. Two prefixes have equal first bits, two unequal, giving 32 per class. Selecting four suffixes per prefix yields `4×4=16` training inputs, `2×4=8` per class. The remaining twelve suffixes per prefix yield `4×12=48`, `2×12=24` per class.

These are deliberately enumerated fixed families. A held-family error is a count over that finite complement. Calling it “held out” does not turn its patterns into iid random draws; a fixed-sample confidence interval requires its own sampling/inference premises. No such interval is selected in this proposal.

## 19. Exposure counts and structured final states

Twelve complete 16-row cycles give 192 events. Every row appears twelve times; the first eight rows appear once more. Lexicographic prefix groups are 00,01,10,11, each with four training suffixes. Hence final prefix counts are `(52,52,48,48)` in that order. Each nuisance bit is one in two of the four suffixes, eight events per full cycle. Twelve cycles give 96; the first eight rows contain two complete prefix groups, adding four. Each nuisance count is 100.

Signal blocks are stored in 00,11,01,10 order, so their three identical values are `(53,49,53,49)`. Shared values are 101. Source 0 total is `3×53+3×49+4×101=159+147+404=710`; source 1 is also 710. Owned gain is `3×200+4×100=1,000`. Source gains total `2×(710−10)=1,400`; shared gain 400 explains the extra counting. Final gap is 159 for 00/01 and 147 for 10/11.

## 20. Marginal activity does not determine joint representation

Under a uniform cube, two distinct bits are independent uniform Bernoulli coordinates. Their four ordered patterns each have probability 1/4. Any of the four specified two-origin detectors recognizes exactly one, so its activity probability is 1/4. A positive one-bit detector fires on the half of inputs where that bit is one, giving 1/2.

Replacing sensory origins with distinct random pairs preserves each two-origin unit's fan-in, sign/threshold template and this uniform-domain marginal; each one-origin detector preserves fan-in one and marginal 1/2. Those facts do not match dependence between units, because units may share origins, nor activation frequency in the selected training family, nor alignment with x_0/x_1 labels. They do not prove that the random representation solves the task. The ideal random-choice law is separate from the recorded reproducible PCG materialization; no map is drawn by this hand derivation.

## 21. Wrong feedback changes states without changing errors

Raw structured signal activity lies exclusively in correct source S_y. Force `1−y`: those active signal cells are inhibited, and signal cells in the forced source are raw-inactive. Only shared active nuisance cells remain. Exclusive values therefore remain one. Nuisance values are `1+c_k`, as under correct teacher forcing, and teacher-oriented gap is always three because shared terms cancel.

At the final schedule, wrong-feedback owned gain is only four nuisance counts of 100, totaling 400. Its source totals are `6×1+4×101=410` each, initial ten plus 400. No reinforcement keeps every value one, source totals ten and owned gain zero. Both classify perfectly. Correct structured feedback instead gives source totals 710 and nontrivial signal values. Retain actual activity, signal deltas, cell values, source gain and score gaps to distinguish these transitions; free classification error alone cannot.

## 22. Constant arm and explicit abstention metrics

All raw cells fire. A teacher-r event reinforces its six exclusive cells; every event reinforces all four shared cells. Thus each exclusive value is `1+n_r`, each shared value `1+t`, and

```text
I_0-I_1 = [6(1+n_0)+4(1+t)]-[6(1+n_1)+4(1+t)]
        = 6(n_0-n_1).
```

Each full 16-row cycle has eight labels per class; its first four are class 0, next eight class 1, final four class 0. Snapshot counts `(n_0,n_1)` are `(0,0),(1,0),(12,13),(26,24),(52,48),(76,74),(100,100)` at the specified t values. Differences are `0,6,−6,12,24,12,0`. Responses are abstain,0,1,0,0,0,abstain on every input.

For a nontie, either class predicted everywhere has eight wrong training rows and 24 wrong held-family rows, full coverage, covered error 1/2 and unsuccessful fraction 1/2. At a tie, all rows abstain: coverage zero, covered error undefined (zero denominator), unsuccessful fraction one. Separately, the eight-event trace has six correct, one wrong, one abstention: coverage `7/8`, covered error `1/7`, unsuccessful fraction `2/8=1/4`. Do not combine these designed records as if they were independent population samples.

## 23. Cursor, zero-delta history and commit boundary

Event 73 contains four complete cycles (`4×16=64`) plus nine rows of cycle five. A checkpoint after it must select the tenth row of that cycle next; 127 events remain. Store owned V and next cursor, fixed origins/threshold/membership identities, the input family/label rule/schedule identities, and completed map-generation provenance. Do not redraw origins or advance an event cursor during diagnostics.

In the hand trace, event 4 has zero gain. Skipping it may leave final V unchanged, so final-values equality alone does not prove exact continuation. Journal/input/cursor comparison catches the missing event and its abstention.

If event 3's complete observation is retained but its commit entry has not occurred, the pending new vector is `(5/2,2,13/4,2)` while committed state is still event-2 vector `(3/2,2,9/4,2)` with cursor 2. Counts are three completed transitions but two committed transitions. Preserve both without relabeling the pending vector as accepted state. A later resumed failure must retain the resumed branch's actual partial arrays rather than only the already complete uninterrupted result.

## 24. Repair the scientific claim

A defensible statement is: “The hand-designed structured representation already classifies the entire local finite domain at initialization. Alpha reinforcement changes its cell values and score gaps; no reduction from an initial classification error is available. Structured/control trajectories duplicated across five random-map groups are fixed references, not independent successful dataset replications. The held family supplies an exact descriptive count on specified nuisance suffixes. Wrong feedback can preserve accuracy while producing different activity and signal gains, so state witnesses are necessary.”

The retained report (not included in public edition) contains the actual random-origin outcomes. Neither these hand calculations nor the local comparison validates the original probability curves, biological theory or hardware, or establishes a modern convergence theorem. All outcomes and evidence boundaries remain visible; the hand solutions are separate from executable and recorded evidence.