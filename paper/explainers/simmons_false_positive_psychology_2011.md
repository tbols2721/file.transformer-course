# False-Positive Psychology
**Learner P. Simmons, Leif D. Nelson, and Uri Simonsohn, 2011** · 2011 · [source](https://www2.psych.ubc.ca/~schaller/528Readings/SimmonsNelsonSimonsohn2011.pdf) · `paper/09_research_craft/simmons_false_positive_psychology_web.pdf`
**Read this when you reach:** [Chapter 63.4](../../tutorial/63_evaluating_research_claims.md) · **Difficulty:** 3/5 · **Time:** ~10 min

## The problem (what was broken before)

Researchers make many defensible choices about data collection and analysis: when to stop, which outcome to emphasize, whether to include a covariate, and which conditions to compare. If those choices depend on the results, the final p-value can conceal a much larger opportunity to find a favorable pattern.

Simmons, Nelson, and Simonsohn illustrate the problem with deliberately implausible experimental conclusions and simulations. Their target is undisclosed flexibility, not the claim that every flexible analysis is fraudulent. The reader needs to distinguish an exploratory analysis from a test whose error rate was calibrated for a fixed procedure.

## The key idea, in plain words

The false-positive rate belongs to the whole procedure used to obtain a claim, not only to the last statistical test printed in the paper. Trying or selecting among reasonable alternatives can make a nominal significance threshold much easier to cross.

The music-and-age demonstration makes this visible: a credible-looking analysis can support a conclusion that cannot be a causal effect of the intervention. The methodological lesson is to inspect how the analysis was selected, rather than assume that a plausible-looking result section guarantees a valid inference.

## The method, step by step

1. Begin with data generated under a null condition, so the simulations have no true effect to discover.
2. Allow specific researcher choices, such as selecting among outcome measures or collecting more observations after an initial analysis.
3. Evaluate the available analyses and record whether at least one crosses the stated threshold.
4. Repeat across simulated samples and compare the observed false-positive frequency with the nominal level.
5. Combine degrees of freedom to see their joint effect.
6. Propose reporting and review requirements that expose these choices. Table 2 includes stopping rules, disclosure of collected variables and conditions, and sensitivity reporting for exclusions and covariates.

In ML, equivalent choices can include selecting a seed, dataset slice, metric, or stopping checkpoint after seeing results. These are teaching analogies; the paper's experiments are psychological studies. The analogy is strongest when the reporting procedure hides the choices that generated the selected claim.

## What they measured (and what they did not)

Table 1 reports **15,000** simulated samples per situation, with a baseline design of **20 observations per cell**. At nominal **p < .05**, choosing among two correlated dependent variables and their average produces **9.5%** false positives. Adding another **10 observations per cell** after an initial test produces **7.7%**.

Combining the table's outcome, sample-size, covariate, and condition-selection choices produces **60.7%** false positives at **p < .05**. This is a simulation result for the specified procedure, not a claim that 60.7% of psychology or ML papers are false. The distinction is essential: a procedure's error rate and the fraction of published claims that are false are different quantities.

## What to take away

Disclosure should make the decision process inspectable. Reporting only the final sample size does not reveal whether data collection continued in response to an inconvenient result. Reporting only the selected outcome does not reveal what else was measured.

The proposed minimum of **20 observations per cell** in Table 2 is historical advice from this article, not a general sample-size justification. Your design requires attention to effect size, uncertainty, dependence, and available resources. Likewise, a predeclared analysis can be scientifically weak even when it avoids hidden selection.

The constructive response is to preserve exploration while naming it. Use exploratory findings to improve hypotheses, then test the important prediction under a design that separates its formulation from its evaluation. Keep the exploratory record so readers can understand how you arrived there.

## Where it connects

[Gelman and Loken](gelman_forking_paths_2013.md) explain why even a single executed analysis can be data-dependent. [Nosek and colleagues](nosek_preregistration_2018.md) discuss preserving the distinction between prediction and postdiction. [Lakens](lakens_sample_size_2022.md) supplies alternatives to treating a fixed historical sample minimum as sufficient justification.

## Questions to ask yourself

- Does a .05 test guarantee a 5% error rate after flexible selection? *Not when the larger procedure changes the opportunity to obtain significance.*
- Is 60.7% a measured prevalence of false papers? *No; it is a simulated error rate under specified choices.*
- Must exploration stop? *No; it must be distinguished from independent confirmation.*

## One thing to try

List the choices still open in a planned experiment: outcomes, exclusions, sample size, stopping, and subgroup comparisons. Mark which could plausibly change after seeing results.

Freeze the choices needed for your primary claim and create a separate place for exploratory analyses. Ask a reviewer to reconstruct your stopping and selection rules from that document alone. If they cannot, add the missing detail before collecting the decisive evidence.
