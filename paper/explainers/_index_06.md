# Interpretability reading path

Start with measurable attention patterns, read the attention debate as a pair, and learn probe controls before treating decoded information as an explanation. Then follow FFN memories and layer decoding into causal circuits and editing, and finish with superposition and sparse dictionaries; the Chapter 17 superposition paper can also be previewed before Chapter 20.

| file | explainer | one-line hook | difficulty | read at chapter |
|---|---|---|---|---|
| [clark_what_does_bert_look_at_1906.04341.pdf](https://arxiv.org/pdf/1906.04341) | [Explainer](clark_what_does_bert_look_at_1906.04341.md) | Measure what heads attend to before calling it an explanation | 2/5 | 20 |
| [voita_analyzing_multihead_attention_1905.09418.pdf](https://arxiv.org/pdf/1905.09418) | [Explainer](voita_analyzing_multihead_attention_1905.09418.md) | Learn which attention heads survive pruning | 3/5 | 20 |
| [jain_wallace_attention_not_explanation_1902.10186.pdf](https://arxiv.org/pdf/1902.10186) | [Explainer](jain_wallace_attention_not_explanation_1902.10186.md) | Different attention maps can preserve the prediction | 2/5 | 20 |
| [wiegreffe_pinter_attention_not_not_explanation_1908.04626.pdf](https://arxiv.org/pdf/1908.04626) | [Explainer](wiegreffe_pinter_attention_not_not_explanation_1908.04626.md) | Test attention within the model that produces it | 2/5 | 20 |
| [hewitt_liang_control_tasks_probes_1909.03368.pdf](https://arxiv.org/pdf/1909.03368) | [Explainer](hewitt_liang_control_tasks_probes_1909.03368.md) | Separate information in a representation from probe memorization | 3/5 | 20 |
| [belinkov_probing_classifiers_survey_2102.12452.pdf](https://arxiv.org/pdf/2102.12452) | [Explainer](belinkov_probing_classifiers_survey_2102.12452.md) | A checklist for interpreting any hidden-state classifier | 2/5 | 20 |
| [geva_ffn_key_value_memories_2012.14913.pdf](https://arxiv.org/pdf/2012.14913) | [Explainer](geva_ffn_key_value_memories_2012.14913.md) | Rewrite the FFN as pattern detectors that add value vectors | 3/5 | 08 |
| [belrose_tuned_lens_2303.08112.pdf](https://arxiv.org/pdf/2303.08112) | [Explainer](belrose_tuned_lens_2303.08112.md) | Learn a translator before decoding intermediate vectors | 3/5 | 20 |
| [olsson_induction_heads_2209.11895.pdf](https://arxiv.org/pdf/2209.11895) | [Explainer](olsson_induction_heads_2209.11895.md) | Trace the two-head mechanism behind repeat-and-complete behavior | 4/5 | 20 |
| [wang_interpretability_in_the_wild_ioi_2211.00593.pdf](https://arxiv.org/pdf/2211.00593) | [Explainer](wang_interpretability_in_the_wild_ioi_2211.00593.md) | Follow a natural-language answer through a circuit of heads | 4/5 | 20 |
| [meng_rome_2202.05262.pdf](https://arxiv.org/pdf/2202.05262) | [Explainer](meng_rome_2202.05262.md) | Locate a factual association, then insert a rank-one update | 5/5 | 20 |
| [elhage_toy_models_superposition_2209.10652.pdf](https://arxiv.org/pdf/2209.10652) | [Explainer](elhage_toy_models_superposition_2209.10652.md) | Understand how more features can fit than there are dimensions | 4/5 | 17 |
| [cunningham_sparse_autoencoders_2309.08600.pdf](https://arxiv.org/pdf/2309.08600) | [Explainer](cunningham_sparse_autoencoders_2309.08600.md) | Learn a sparse dictionary of feature directions from activations | 4/5 | 20 |
