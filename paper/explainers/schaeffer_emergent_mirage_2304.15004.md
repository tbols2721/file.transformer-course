# Are Emergent Abilities of Large Language Models a Mirage?
**Rylan Schaeffer, Brando Miranda, and Sanmi Koyejo, 2023** · arXiv 2304.15004 · `paper/09_research_craft/schaeffer_emergent_mirage_2304.15004.pdf`
**Read this when you reach:** [Chapter 58.4](../../tutorial/58_building_evals_from_scratch.md) · **Difficulty:** 3/5 · **Time:** ~10 min

## The problem (what was broken before)

A plot shows small models failing a task and a larger model suddenly succeeding. It is tempting to infer that a qualitatively new ability appeared at a particular scale. But a scoring rule can turn gradual changes in underlying predictions into an abrupt-looking curve.

Schaeffer, Miranda, and Koyejo investigate this alternative explanation for reported emergent abilities. Their target is a specific claim: sharp, unpredictable performance changes with scale. They do not ask whether larger models can become more useful, or whether passing a practical threshold matters. Those questions can have different answers from the question of a discontinuity in model behavior.

## The key idea, in plain words

Hold the outputs fixed and change how they are measured. Exact-match scoring gives no partial credit: a nearly correct sequence and a completely wrong sequence can receive the same score. A multiple-choice grade also changes abruptly when the correct option becomes the highest-scoring one, even if probabilities move smoothly.

The paper shows how such nonlinear or discontinuous transformations can create apparent emergence. Continuous alternatives can reveal gradual improvement that the original metric concealed. This is a competing explanation to test, not a license to assume every surprising capability is an artifact. The burden is to distinguish properties of the model from properties of the measurement.

## The method, step by step

First, construct a simple mathematical account in which per-token prediction improves smoothly with model scale. Examine what happens when the evaluation requires an entire sequence to be correct or converts probabilities into a discrete choice.

Second, derive predictions about changing the metric and increasing measurement resolution. Test those predictions using language-model outputs on tasks previously associated with emergence. Reusing outputs isolates scoring from changes in model training.

Third, analyze BIG-Bench results and the distribution of emergence claims across metrics. Ask whether the phenomenon appears broadly across measures or concentrates in particular scoring rules.

Finally, demonstrate that metric choices can induce analogous-looking transitions in vision models. This provides a constructive example of the proposed mechanism. It does not establish that all language-model mechanisms are identical to vision-model mechanisms; the common element is the transformation from predictions to scores.

## What they measured (and what they did not)

Section 4 and Figure 5 of the downloaded **arXiv v2** examine **39 preferred BIG-Bench metrics**. The authors find possible emergence under at most **five** metrics using their emergence-score analysis. In the separately hand-annotated examples, emergence appears under **four of 39** metrics, and **more than 92%** of the claims use just **two**: Multiple Choice Grade and Exact String Match.

Those are results about the analyzed claims and scoring procedures, not a percentage of all possible model abilities that are unreal. The study also changes metrics on fixed model outputs and presents vision demonstrations, supporting a measurement-based explanation in the tested cases.

The analysis does not prove that every future scaling curve will be smooth or predictable. Nor does a smoother diagnostic metric make a discontinuous application requirement irrelevant. A system that must return an entirely correct answer may still have a practically meaningful success threshold. The scientific interpretation of the curve and the engineering requirement should be stated separately.

## What to take away

When a surprising graph appears, inspect the measurement pipeline before explaining a new mechanism. Plot quantities closer to the underlying predictions when available, preserve individual outputs, and examine uncertainty at small measured success rates.

For a transformer project, this can produce a useful study without retraining every model. Saved predictions may permit alternative scoring and error analysis. The key is to define the alternative before selectively searching for the most persuasive-looking curve, and to report how its interpretation differs from the original metric.

Treat apparent absence carefully. A small evaluation sample with no successes does not establish that success probability is exactly zero. Likewise, a sudden change in a thresholded score need not identify a sudden internal reorganization. Mechanistic claims require evidence beyond the visual shape of a benchmark curve.

## Where it connects

[Raji et al.](raji_everything_benchmark_2111.15366.md) introduce the distinction between a construct and its benchmark operationalization. [Dehghani et al.](dehghani_benchmark_lottery_2107.07002.md) show another way evaluation choices affect conclusions.

[Platt](platt_strong_inference_1964.md) provides the research pattern: formulate competing explanations and design a test that distinguishes them. Here, holding predictions fixed while changing the metric directly probes one alternative explanation for the observed curve.

## Questions to ask yourself

Does your claimed transition occur in raw predictive quantities or only after a scoring transformation? What does the metric do with partially correct answers?

How much evaluation data supports an apparent zero? Would the same outputs support a smoother account under another scientifically meaningful measure? Are you claiming a practical threshold, a behavioral discontinuity, or a mechanistic change? What additional evidence would distinguish those claims?

## One thing to try

Choose an existing set of model predictions with an all-or-nothing metric. Before inspecting the alternative result, define a partial-credit diagnostic that reflects a meaningful aspect of the task. Compare the two summaries on exactly the same outputs and document uncertainty and failure examples. Write separate conclusions about application success and the underlying pattern of improvement, avoiding claims about internal mechanisms that the outputs cannot establish.
