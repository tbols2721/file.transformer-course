# Eight designed events, worked from old state to new state

This is a complete hand calculation, not an observed run or independent executable audit. It reproduces the fixed proposal fixture (not included in public edition) without changing its bytes. Learn the [terms and phase order](TUTORIAL.md) first. This three-bit trace's teacher is 1 only for prefix 01; it is different from the local six-bit task's equality/inequality labels.

## Fixed data and calculations

Association origin rows are `(1,0,0),(0,1,0),(1,1,0),(0,0,1)`, with thresholds all one. Therefore raw activity is `(x_0,x_1,1{x_0+x_1>=1},x_2)`. `S_0={0,2}`, `S_1={1,2}`. Each event computes old free scores `(a_raw,0 V_0+a_raw,2 V_2, a_raw,1 V_1+a_raw,2 V_2)`. The teacher-forced actual activity is raw multiplied by membership of `S_y`; actual activity is also the unit-time alpha delta.

Initial values `V=(1/2,1,1/4,2)` have source totals `(3/4,5/4)`. Each event's input and teacher are already fixed; nothing is drawn, chosen from errors or optimized.

## Event 1: a correct prediction still reinforces

Input `(1,0,1)`, teacher 0. Origin sums are `(1,0,1,1)` and raw activity `(1,0,1,1)`. Old scores are `(1/2+1/4,1/4)=(3/4,1/4)`, so free response 0 is correct. Inhibit outside `S_0={0,2}`: actual/delta `(1,0,1,0)`. Add it coordinate by coordinate:

```text
V_new = (1/2+1, 1+0, 1/4+1, 2+0)
      = (3/2, 1, 5/4, 2).
```

Source counts are `(2,1)`; new source totals `(11/4,9/4)`. Re-evaluating this same input without reinforcement gives scores `(11/4,5/4)`. The second score is not its source total because cell 1 is inactive. Alpha's gain was nonzero even though the old response was correct.

## Event 2: reinforce the other source without cloning the shared value

Input `(0,1,0)`, teacher 1. Origin sums `(0,1,1,0)` yield raw `(0,1,1,0)`. Old values are exactly event 1's new values. Scores are `(5/4,1+5/4)=(5/4,9/4)`; free response 1 is correct. Actual/delta remains `(0,1,1,0)` under `S_1`.

```text
V_new = (3/2, 2, 9/4, 2).
```

Source counts `(1,2)` raise totals from `(11/4,9/4)` to `(15/4,17/4)`. Same-input post-update scores are `(9/4,17/4)`. Cell 2 has incremented once in each of two events, not twice in either event.

## Event 3: separate a wrong free prediction from teacher forcing

Input `(1,1,0)`, teacher 0. Origin sums `(1,1,2,0)` meet thresholds in cells 0–2; raw `(1,1,1,0)`. Old scores are

```text
I_0 = 3/2+9/4 = 15/4,
I_1 = 2+9/4 = 17/4.
```

The free response is 1, not the teacher 0. Forced feedback suppresses cell 1, leaving actual/delta `(1,0,1,0)`:

```text
V_new = (5/2, 2, 13/4, 2).
```

Source counts `(2,1)` give totals `(23/4,21/4)`. Both source cells of both responses are raw-active, so same-input post-update scores happen to equal those totals. Old difference was `−1/2`; new difference is `1/2`. Cell 1 stays at two; alpha does not subtract from the wrong response's inactive reinforced cell.

The separate endogenous contrast forces old winner 1 instead. Its actual/delta is `(0,1,1,0)`, and values become `(3/2,3,13/4,2)`. Difference on this raw input becomes `3/2−3=−3/2`. That contrast starts from the same old state and is not substituted into the eight-event teacher trace.

## Event 4: abstention and raw activity are different facts

Input `(0,0,1)`, teacher 0. Origin sums `(0,0,0,1)` yield raw `(0,0,0,1)`. Neither response receives cell 3, so both old scores are zero. The free response abstains. Forced `S_0` inhibits cell 3: actual/delta is all zero. Values remain `(5/2,2,13/4,2)`, source gains `(0,0)` and totals `(23/4,21/4)`.

Same-input post-update scores remain zero. A zero-gain event is still an event: its input, phase, abstention and cursor must remain in the trace. A continuation that skips it can accidentally reproduce final values while failing to reproduce the event history.

## Event 5: return to a previously reinforced pattern

Input `(1,0,0)`, teacher 0. Origin sums/raw are `(1,0,1,0)`. Old scores are `(5/2+13/4,13/4)=(23/4,13/4)`, free response 0. Actual/delta `(1,0,1,0)` gives values `(7/2,2,17/4,2)`. Source counts `(2,1)` give totals `(31/4,25/4)`; same-input post-update scores `(31/4,17/4)`.

The difference between this input and event 1 is the nuisance bit. It changes raw cell 3, but forced feedback removes that cell in both cases. Its persistent value has remained two throughout.

## Event 6: the other exclusive cell gains again

Input `(0,1,1)`, teacher 1. Origin sums/raw `(0,1,1,1)`. Old scores `(17/4,2+17/4)=(17/4,25/4)`, free response 1. Actual/delta `(0,1,1,0)` gives new values `(7/2,3,21/4,2)`. Source counts `(1,2)` yield totals `(35/4,33/4)`; same-input post-update scores `(21/4,33/4)`. Raw-active cell 3 still does not reinforce: its source membership is absent, not merely its teacher class.

## Event 7: both exclusive cells fire, but only the forced one gains

Input `(1,1,1)`, teacher 0. Origin sums `(1,1,2,1)` give raw `(1,1,1,1)`. Old scores `(7/2+21/4,3+21/4)=(35/4,33/4)`, so free response 0 is now correct. Actual/delta `(1,0,1,0)` gives new values `(9/2,3,25/4,2)`. Source counts `(2,1)` yield totals `(43/4,37/4)`, also the post-update raw scores in this event. Cell 1 was raw-active but becomes inactive during the reinforced phase. A raw-activity-only update would incorrectly increase it.

## Event 8: finish with the complete owned state

Input `(0,1,0)`, teacher 1. Origin sums/raw `(0,1,1,0)`. Old scores `(25/4,3+25/4)=(25/4,37/4)`, free response 1. Actual/delta `(0,1,1,0)` gives final values `(9/2,4,29/4,2)`. Source counts `(1,2)` yield final totals `(47/4,45/4)`. Same-input post-update scores `(29/4,45/4)` again differ from the first source total because cell 0 is raw-inactive.

## Reconcile counts, ownership and response quality

Cell 0 gains in events 1,3,5,7: four increments. Cell 1 gains in 2,6,8: three. Shared cell 2 gains in every event except 4: seven. Cell 3 gains never. Add `(4,3,7,0)` to initial values to recover the final vector. There are fourteen owned increments. The gains of `S_0` are `4+7=11`; `S_1` gains `3+7=10`. Shared gain seven appears in both totals; neither cell's owned value is doubled.

Free predictions in event order are `0,1,1,abstain,0,1,0,1`. Against teachers `0,1,0,0,0,1,0,1`, six are correct, one wrong and one abstains. Coverage is `7/8`; covered error is `1/7`. Counting abstention as unsuccessful gives `(1+1)/8=1/4`. None of those fractions is a probability estimate for new random inputs.

These calculations independently expose different wrong algorithms, but the authored table itself is not independent verification. A later reviewer/reference must derive them from fixed origins, memberships, old state and schedule. The [actual implementation/code guide](CODE_GUIDE.md) separately links fixed hand and retention evidence; this handwritten walkthrough alone is not that executable evidence.
