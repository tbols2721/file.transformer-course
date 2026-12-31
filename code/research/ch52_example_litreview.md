# Literature review: evaluation reliability for small decoders

Status: filled library-based design review, not a completed global novelty search.
Question: how do document evaluation and training seeds change a recipe ranking?
Library review date: 2026-10-06. Version status: local explainer/PDF identifiers
below; exact PDF versions require verification before manuscript citations except
Post v2, checked against its arXiv record. No paper has been reproduced here.
Search log: proposed next queries are "language model evaluation subset ranking",
"paired training seeds loss variance", "document bootstrap perplexity" and
"benchmark reliability". Run across arXiv, Semantic Scholar, Google Scholar and
alphaXiv; save dates, result links and exclusions. Current competitor search pending.
Include work on measurement comparability, allocation and confounder controls.
Exclude application leaderboards that do not inform this design after a first pass.

| Paper / local record | Claim and evidence location | Models/data/compute context | What it does not settle | Role / reading depth / next check |
|---|---|---|---|---|
| [BLEU reporting, 1804.08771v2](../../paper/explainers/post_clarity_bleu_1804.08771.md) | Metric configuration changes reported scores; What they showed and method sections | Translation outputs, reference processing; evaluation rather than training | Decoder document/seed uncertainty decomposition | Closest measurement precedent; explainer + arXiv record checked; inspect paper's comparison table |
| [Chinchilla, 2203.15556](../../paper/explainers/hoffmann_chinchilla_2203.15556.md) | Compute allocation fitted from model/token sweeps; method and fitted-loss discussion | Decoder pretraining; compute-matched designs | Reliability of a local tiny-model ranking evaluator | Budget-control precedent; explainer read; inspect fit uncertainty in PDF |
| [Kaplan, 2001.08361](../../paper/explainers/kaplan_scaling_laws_2001.08361.md) | Loss depends on scale and allocation; scaling-law discussion | Autoregressive models at varied size/data/compute | Which source of variation dominates our small comparison | Competing allocation framework; targeted explainer pass; check assumptions |
| [Gradient noise scale, 1812.06162](../../paper/explainers/mccandlish_gradient_noise_scale_1812.06162.md) | Gradient variability informs batch/compute allocation; method | Multiple training settings; gradient statistics | Training-seed loss SD cannot be substituted by gradient noise | Statistical distinction; targeted pass; derive the two estimands separately |
| [LoRA, 2106.09685](../../paper/explainers/hu_lora_2106.09685.md) | Rank and placement ablations; Tables 5–6 discussed in explainer | Adaptation across model/task settings; adapter budget | Our full-training LR contrast or document resampling | Example of a comparison requiring capacity controls; targeted method/results pass |
| [GPTQ, 2210.17323](../../paper/explainers/frantar_gptq_2210.17323.md) | Calibration-based compensated weight quantization; reconstruction objective | Fixed pretrained checkpoints, calibration and evaluation text | Evaluation uncertainty across our independently trained recipes | Adjacent application for evaluator reuse; method pass; inspect calibration split |
| [Induction heads, 2209.11895](../../paper/explainers/olsson_induction_heads_2209.11895.md) | Behavioral transitions and causal small-model ablations; evidence-strength discussion | Synthetic repeated sequences and language-model observations | A detector trajectory is not independent training replication | Dependence/causality control; method and limitations pass |
| [Control tasks for probes, 1909.03368](../../paper/explainers/hewitt_liang_control_tasks_probes_1909.03368.md) | Control tasks separate probe capacity from representation evidence | Linguistic probing with control labels | Loss ranking variance in our decoder | Negative-control design; first pass; inspect selectivity definition |
| [Attention is not Explanation, 1902.10186](../../paper/explainers/jain_wallace_attention_not_explanation_1902.10186.md) | Attention and claimed explanations can diverge; intervention tests | Attention-based NLP tasks | A visually stable evaluator is not proof of causal mechanism | Interpretation caution; first pass; read counterexamples before citing broadly |
| [DPO, 2305.18290](../../paper/explainers/rafailov_dpo_2305.18290.md) | Preference objective and comparisons; method/results discussion | Preference data and adapted models | Reliability under our pretraining metric and document scheme | Adjacent comparison; method pass; identify data-acquisition confounds |

Strongest direct competing evaluation-variance paper: not yet established;
this is the priority of the current search, not evidence of novelty.
Gap statement: the local BLEU case study does not answer our specific decoder
seed/document allocation question. Broader novelty remains unverified.
Disconfirmation: a current paper or artifact measuring the same estimand under
sufficiently similar resource constraints could eliminate the proposed addition.
BibTeX: ch52_references.bib contains the checked central measurement reference.
Add verified entries for papers actually cited in the eventual manuscript;
do not cite every background row merely to make a bibliography longer.
