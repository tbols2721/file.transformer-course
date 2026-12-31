# Deep Reinforcement Learning that Matters
**Peter Henderson et al., 2017** · arXiv 1709.06560 · `paper/09_research_craft/henderson_deep_rl_matters_1709.06560.pdf`
**Read this when you reach:** [Chapter 49.5](../../tutorial/49_reproducing_papers.md) · **Difficulty:** 3/5 · **Time:** ~10 min

## The problem (what was broken before)

A learning curve can look decisive while hiding how much the result depends on implementation details. In reinforcement learning, the agent changes the experiences it collects, so an early random difference can alter the entire training trajectory. Comparing one successful run of a new method with a published baseline can therefore confuse luck, tuning, and algorithmic improvement.

Henderson and colleagues examine this problem using continuous-control policy-gradient methods. The paper matters even if your project is a transformer: stochastic optimization, implementation differences, and selective reporting also complicate supervised learning. That transfer is a research-design lesson, not evidence that transformers have exactly the same variance as these agents.

## The key idea, in plain words

Treat the experimental procedure as part of the result. An algorithm name does not specify its neural network, initialization, reward preprocessing, hyperparameters, environment version, or codebase. A comparison becomes interpretable when those choices are visible and the observed variability is reported.

Repeated runs help answer whether an apparent improvement persists beyond a favorable seed. They do not automatically repair an unfair baseline or an unsuitable benchmark. The paper combines practical controls with statistical summaries because both are needed: carefully controlled experiments can remain noisy, and precise statistics can summarize the wrong comparison.

## The method, step by step

First, choose established policy-gradient algorithms and continuous-control environments. The main analysis uses TRPO, DDPG, PPO, and ACKTR, with Hopper-v1 and HalfCheetah-v1 providing different dynamics.

Second, vary details that a paper might leave implicit: network shape and activation, reward scaling, seed, and implementation. Change the factor under investigation while retaining the stated defaults for other factors. This makes a discrepancy easier to attribute, although interacting hyperparameters still limit simple explanations.

Third, repeat runs and inspect learning trajectories, rather than only the endpoint of a favorable trial. Distinguish variability across training runs from variability in evaluation episodes.

Finally, compare statistical summaries and consider the detectable size of an improvement. Confidence intervals, bootstrap comparisons, and significance tests provide different views of uncertainty; they are not interchangeable stamps of correctness. Record enough configuration and code information for another group to reconstruct the experiment.

## What they measured (and what they did not)

In the downloaded arXiv v3, the experimental-analysis section states that evaluations generally use **five trials with different preset seeds**, with graphs reporting means and standard errors. The architectural comparisons in Tables 1–2 train for **2 million environment timesteps**. The three tested hidden-layer configurations are **(64, 64), (100, 50, 25), and (400, 300)**.

For a concrete outcome, supplementary Table 13 reports HalfCheetah-v1 bootstrap mean returns and **95% confidence bounds**: DDPG **5037.26 (3664.11, 6574.01)** and TRPO **1254.55 (999.52, 1464.86)**. These numbers describe that setup, not a universal ranking of the algorithms. The broad intervals are part of the result.

The experiments do not establish that five seeds are sufficient for every research question. Nor do these older environments measure general intelligence or real-world robotics reliability. The appropriate repetition budget depends on variability, the effect worth detecting, and the claim being made.

## What to take away

For a small training project, preserve the complete command, code revision, environment details, seed, checkpoint-selection rule, and evaluation settings. When comparing alternatives, give the baseline a documented tuning opportunity. A configuration that worked in another repository is a starting point, not guaranteed evidence of a strong baseline here.

Report failed and unstable runs under a declared rule. Removing them after seeing results changes the population your summary describes. If resources allow only limited repetition, narrow the conclusion explicitly instead of presenting a single run as the expected behavior of an algorithm. This is especially useful when moving from a laptop prototype to longer DGX Spark experiments.

## Where it connects

[Bouthillier et al.](bouthillier_benchmark_variance_2103.03098.md) broaden variance analysis beyond seeds to sampling and hyperparameter selection. [Pineau et al.](pineau_reproducibility_2003.12206.md) turn reproducibility concerns into reporting and community practices.

[Chapter 49](../../tutorial/49_reproducing_papers.md) is the place to build the run ledger. [Wasserstein and Lazar](wasserstein_asa_pvalues_2016.md) explain why a significance threshold alone cannot establish scientific importance. Together these readings connect honest bookkeeping, experimental design, and interpretation.

## Questions to ask yourself

Which sources of randomness vary between your runs, and which remain fixed? Does your interval describe training variability, evaluation variability, or both?

If a baseline fails, have you found an algorithmic weakness or a mismatch in preprocessing and tuning? Would the conclusion survive a different justified checkpoint-selection rule? Can another reader tell how many unsuccessful attempts preceded the reported curve?

## One thing to try

Create a run-ledger template before your next comparison. Include configuration, seed, budget, stopping rule, evaluation protocol, success or failure status, and artifact paths. Fill it with every existing run, including failed ones. Then write the strongest conclusion the ledger currently supports and the additional replication needed for a stronger claim. Do not invent uncertainty estimates when the necessary independent runs are absent.
