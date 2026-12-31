# Mock review and addressed revision: planning simulation
Draft claim: Small-model research requires many seeds.
Review: No trained model supplied the noise distribution. The evidence is a
known-SD Gaussian simulation, not a measurement of seed variance in transformers.
The claim also ignores practical effect size and the cost of false negatives.
Evidence: runs/52/power/results.csv; delta=0.01, sigma=0.02, 20000 trials.
Strongest alternative: real paired differences have different variance or tails.
Deciding experiment: measure independent pilot pairs; rerun sensitivity analysis
at a range of plausible SD values before allocating main compute.

| Concern | Response | Exact change | Unresolved |
|---|---|---|---|
| Simulation generalized to all small models | Agree | Claim now says "Under an assumed Gaussian paired-difference model"; chapter abstract explicitly denies trained-model variance estimation | Empirical seed distribution is unknown |
| Searching configurations creates selection bias | Agree | Include null-family rejection and Bonferroni rows | Real configurations may be correlated |
| Monte Carlo noise mistaken for model uncertainty | Agree | Explain mc_se as uncertainty of simulated frequency only | Structural assumptions need real pilot validation |
| Ten proposed pairs may be underpowered | Agree | W4 gate explicitly allows more precision, defensible scope narrowing or stopping | Budget/runtime assumptions unverified |

Decision: publish only as a planning demonstration until empirical evidence exists.
This is an author self-review, not an external review or venue decision.
