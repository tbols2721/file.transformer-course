# A paired learning-rate screen rejects a consistent short-budget gain in a character language model

## Abstract

Short training screens can guide local recipe choices, but a favorable run alone cannot establish that a learning-rate change improves prediction under repeated initialization and sampling. We compared three schedule peaks in a character language model on one paper’s text, fixing architecture, training budget, validation windows, and the draws within each seed. The registered prediction required raising the peak from 0.001 to 0.003 to reduce final validation loss by at least 0.05 nats per character in both primary seeds. Observed paired improvements were 0.057597 and −0.207475 nats per character, while a declared fresh-seed follow-up produced smaller improvements of 0.005733 and 0.024432 nats per character. These observations reject the registered consistency claim and support retaining the inherited recipe for this exercise, while the seed sample, reference-heavy validation text, and absence of an untouched test set prevent conclusions about preferred rates or larger training regimes.

## Introduction

A short training run is often the first affordable test of a proposed recipe change. Its value depends on the decision it can support. Selecting the most favorable run after inspecting a sweep answers a different question from asking whether a specified intervention consistently improves an inherited recipe. This distinction matters especially when random initialization and sampled training windows can change the direction of an apparent gain.

We examine a narrowly specified learning-rate intervention in the repository’s small character language model. Increasing the peak also scales the schedule floor, so the treatment is the scale of the learning-rate schedule. The question is whether that change improves final validation prediction at the same training budget. It is not a test of a new architecture, a search for a global optimum, or a reproduction of the Transformer translation results.

The earlier Chapter 36 screen motivated preserving resolved configurations and reporting seed variation. Its archived baseline values were 2.7297, 2.7294, and 2.7122 nats per character, summarized there as a mean of 2.7238 and sample standard deviation of 0.0100 nats per character. Those runs used a different configuration and budget from the present experiment. Their variation is contextual evidence about the importance of repetition, not an error bar for the present comparison.

Our contributions are:

- A paired, fixed-budget screen with an explicit practical improvement threshold and a final-update endpoint.
- A complete primary comparison that retains the unfavorable seed alongside the favorable seed.
- A separately identified fresh-seed follow-up and an auditable account of what the combined evidence cannot establish.

The purpose of this report is a local recipe decision and a demonstration of evidential discipline. Its scientific scope is deliberately smaller than a general claim about optimization. A useful negative result states which expectation failed, under which conditions, and which possible explanations remain distinguishable by future experiments.

## Related work

Vaswani et al.’s *Attention Is All You Need* [1] establishes the attention-based encoder–decoder architecture for translation. Our task instead predicts characters in a single text with a decoder-only model. Sharing architectural ancestry does not make our loss comparable with translation quality or reproduce the original model’s training regime.

Loshchilov and Hutter’s work on decoupled weight decay [2] distinguishes adaptive optimization with direct parameter shrinkage from adding a squared-parameter penalty to the loss. The present experiment inherits that optimizer family. It varies schedule scale while preserving the specified decay coefficient, so it does not isolate the optimizer family or establish a new regularization mechanism.

Xiong et al. [3] analyze normalization placement and initialization behavior in Transformers. Their work motivates care when transferring learning-rate intuitions across block layouts. We do not vary normalization placement, measure its causal contribution, or interpret our unfavorable seed as evidence for their particular mechanism. An architecture-dependent explanation would require another intervention.

Goyal et al. [4] investigate large-minibatch training and the accompanying learning-rate recipe. Their comparison changes a resource dimension that remains fixed here. McCandlish et al. [5] study gradient noise and useful batch sizes. Together these works motivate specifying the batch and budget when discussing a learning rate; neither supplies a universal preferred peak for this character corpus.

Kaplan et al. [6] and Hoffmann et al. [7] study relationships among model size, data, training compute, and language-model loss. Our fixed-size screen estimates no scaling exponent and compares no compute-allocation frontier. Repeated exposure to a small text also differs from the broader data regimes underlying those studies. The known–new connection is methodological: resource accounting and schedule choices condition the interpretation of measured loss. The new observation here is a bounded failure of a registered recipe prediction, not a revision of those broader results.

## Method

Let the final validation loss under seed $s$ and schedule peak $a$ be $L_{s,a}$. We define the paired improvement as $d_s=L_{s,0.001}-L_{s,0.003}$. Positive improvement means that the higher peak assigns greater average probability to the observed validation characters. The registered rule requires $d_s$ to reach at least 0.05 nats per character for each primary seed. Requiring success in each seed is a practical decision rule for this exercise, not a probability statement about all future seeds.

The prediction target is next-character negative log-likelihood (NLL), averaged over fixed validation targets using natural logarithms. We compare final-update loss rather than the lowest value observed during training. A minimum over checkpoints would depend on the evaluation schedule and would change the endpoint. All arms use the same validation windows, so changes in which targets are scored cannot explain their within-seed differences.

The intervention changes the schedule peak among 0.0003, 0.001, and 0.003. Each schedule uses the same warmup duration and cosine decay shape, ending toward a floor equal to one tenth of its peak. The inherited peak is the comparison baseline, not a claim to the best possible tuned baseline. Reverting the peak increase also supplies the ablated condition for this particular intervention. A training-frequency unigram predictor and an untrained neural model provide additional checks that optimization changes predictive behavior.

Within a seed, initialization and training-window draws are paired across rates. The model parameters then evolve differently because the schedules differ. Pairing reduces one source of comparison noise but does not make different seeds identical or remove dependence on the data partition. The analysis preserves paired differences rather than treating the two arms as unrelated collections of measurements.

## Experimental setup

The archived configuration specifies 1,120,896 parameters, model width 128, six layers, four query heads, two key/value heads, and feed-forward width 352. Training uses float32 computation on a central processing unit (CPU), with batches of 16 sequences and context length 64. Each run performs 120 optimizer updates and processes 122,880 target characters, including repeated draws from the training text. That processed count must not be read as the number of distinct training characters.

Data come from the repository’s extracted text of *Attention Is All You Need*. Whitespace normalization produces 39,652 characters. The contiguous training prefix contains 35,686 characters; the validation suffix contains 3,966 characters. The alphabet contains 104 symbols and is constructed from the whole text. This disclosed transductive alphabet exposes which symbols occur in validation, although training updates use the training prefix. The evaluation scores 3,904 targets in fixed non-overlapping windows and excludes the incomplete tail. There is no untouched final test set.

The optimizer uses decoupled weight decay with coefficient 0.1 and moment coefficients 0.9 and 0.95. Gradient clipping uses threshold 1.0. Warmup lasts 12 updates; schedule scale is the intended changing variable. Primary seeds are zero and one. A seed-99 pilot uses 12 updates to check finite computation and artifact production and is excluded from the primary table. Because its budget ends at warmup, its loss is not evidence for the full schedule comparison.

The primary experiment records all grid cells, completion status, resolved configuration, timing, evaluation losses, environment information, and source hashes. Its declared stopping rules protect the execution budget and preserve failures rather than selecting promising runs. No significance test was registered for this small seed sample. Reported standard deviations describe observed seed spread, not confidence intervals for a population mean.

## Results

Table 1 contains the complete primary grid. The lowest rate produced higher final loss than the inherited rate in both primary seeds. The increased rate improved the first seed but worsened the second, so the registered requirement failed. A report based only on the favorable seed would give a different practical impression from the full comparison.

Table 1: Final validation negative log-likelihood in nats per character. Rate is dimensionless; the spread is sample standard deviation across the paired primary seeds.

| Peak (dimensionless) | First seed (nats/character) | Second seed (nats/character) | Mean ± sample spread (nats/character) |
|---|---|---|---|
| 0.0003 | 3.004109 | 3.006916 | 3.005512 ± 0.001984 |
| 0.001 | 2.719324 | 2.706120 | 2.712722 ± 0.009337 |
| 0.003 | 2.661727 | 2.913595 | 2.787661 ± 0.178097 |

The paired improvements were 0.057597 nats per character and −0.207475 nats per character. Their mean was −0.074939 nats per character, with sample standard deviation 0.187434 nats per character. This negative mean describes the observed primary seeds; it does not estimate a universal disadvantage of the increased rate with useful precision. The threshold comparison, rather than an unreported significance test, determines the stated decision.

Figure 1 makes the pairing visible: individual seed trajectories connect each seed’s final losses across the ordered rate settings, with a mean and sample-spread summary at each setting. The trajectories move in different directions between the inherited and increased peaks. The figure therefore communicates the inconsistency that a favorable-run headline would suppress. The vertical axis is final validation loss in nats per character; the horizontal axis identifies schedule peak. It is not a training-time curve or a plot of uncertainty over corpus samples.

Figure 1: Description of the archived paired screen in `tutorial/figures/47_lr_screen.png`; individual paired seeds and mean ± sample standard deviation across primary seeds. No new figure is generated for this report.

A separately declared follow-up used fresh seeds under the same corpus and budget. Its improvements were 0.005733 nats per character and 0.024432 nats per character. Both favored the increased peak in direction but remained below the original 0.05 nats per character threshold. We retain their follow-up status rather than pooling them into a retroactively enlarged primary experiment.

## Discussion

The registered prediction made consistency a condition of adopting the change. That condition failed. Retaining the inherited recipe is therefore justified for this exercise without claiming that the increased rate is always worse. The follow-up reinforces the distinction between a positive direction and a gain large enough to satisfy the chosen rule. It also shows why the original practical threshold should remain visible after results arrive.

Several explanations remain possible. Larger updates could interact with initialization, alter the balance between fitting and generalization, or simply produce variable outcomes within the short budget. Final validation losses alone do not identify which explanation dominates. A diagnostic study would inspect matched training trajectories and predeclared intermediate measurements; a transfer study would repeat the comparison on a distinct text. Neither additional seed repetition on the same suffix nor a more elaborate summary statistic supplies that missing data diversity.

The screen also illustrates a boundary between useful local evidence and publication-scale significance. The result is worth retaining because it prevents a particular unsupported recipe change and exposes selective reporting. The present study does not establish broad novelty or community impact merely by being carefully documented. A broader investigation would need a question whose answer transfers beyond this single training exercise.

## Limitations

The experiment uses one small text with a contiguous validation suffix rich in references and formatting artifacts. That suffix is a specific prediction problem, not a random sample of ordinary language use. The whole-text alphabet is transductive, and there is no untouched test set on which to evaluate a recipe chosen after inspecting validation. The primary seed sample is small, while the fresh-seed follow-up remains on the same data. Consequently, neither seed spread nor directional repetition establishes reliability across corpora, tokenizers, model sizes, or budgets.

The intervention scales the whole schedule, including its floor, and uses an optimizer whose effective shrinkage depends on learning rate. It therefore cannot attribute an effect solely to a single constant step size. The inherited baseline was not globally tuned. The short budget does not establish converged performance or time to a target quality. Finally, source provenance is incomplete for one historical helper module: the archive documents a later recovered version and a replay check rather than claiming exact recovery of every original file. These restrictions narrow both scientific transfer and exact historical reconstruction.

## Conclusion

The increased learning-rate schedule failed the registered requirement of a practically sufficient improvement in each primary seed. Reporting every primary cell and retaining the separate follow-up status supports a bounded decision to keep the inherited recipe for this exercise. The evidence does not select a universal learning rate or establish a mechanism for the unfavorable seed. The next useful comparison would state a new question about data transfer or training dynamics before collecting its evidence.

## Reproducibility statement

The primary evidence is preserved in `runs/47/preregistration.md`, `runs/47/sweep/`, `runs/47/analysis.stdout.txt`, and `runs/47/replication/`. Resolved configurations include the data hash, vocabulary, target count, and source hashes. The source-recovery qualification appears in `runs/47/source_snapshot/README.md`, with a replay transcript in `runs/47/replay_audit.stdout.txt`. Chapter 36 context comes from `tutorial/36_experiments_one_gpu_to_many.md` and the original `runs/36/` records. The requested alternate locations `runs/research/reference/ch36/` and `runs/research/reference/ch47/` are absent in this checkout; this report cites actual evidence locations rather than inventing archived copies.

This manuscript is an educational reconstruction of recorded experiments. Preparing it required reading and recomputing archived observations, not new model training. The accompanying writing checker tests reporting structure; it does not verify the experimental conclusions or certify a submission. A reproducer should inspect the source-recovery note before treating current code as identical to historical code.

## References

[1] Vaswani et al. *Attention Is All You Need*. 2017. [Local explainer](../../../../paper/explainers/attention_is_all_you_need_1706.03762.md).

[2] Loshchilov and Hutter. *Decoupled Weight Decay Regularization*. 2017; conference publication 2019. [Local explainer](../../../../paper/explainers/loshchilov_hutter_adamw_1711.05101.md).

[3] Xiong et al. *On Layer Normalization in the Transformer Architecture*. 2020. [Local explainer](../../../../paper/explainers/xiong_on_layer_normalization_2002.04745.md).

[4] Goyal et al. *Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour*. 2017. [Local explainer](../../../../paper/explainers/goyal_linear_scaling_rule_1706.02677.md).

[5] McCandlish et al. *An Empirical Model of Large-Batch Training*. 2018. [Local explainer](../../../../paper/explainers/mccandlish_gradient_noise_scale_1812.06162.md).

[6] Kaplan et al. *Scaling Laws for Neural Language Models*. 2020. [Local explainer](../../../../paper/explainers/kaplan_scaling_laws_2001.08361.md).

[7] Hoffmann et al. *Training Compute-Optimal Large Language Models*. 2022. [Local explainer](../../../../paper/explainers/hoffmann_chinchilla_2203.15556.md).
