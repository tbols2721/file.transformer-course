# Model card: {{MODEL_NAME}}

<!--
Template for Chapter 55.6. Section list follows Figure 1 of Mitchell et al., "Model Cards for Model
Reporting" (arXiv 1810.03993): Model Details, Intended Use, Factors, Metrics, Evaluation Data, Training
Data, Quantitative Analyses, Ethical Considerations, Caveats and Recommendations. The YAML block follows
the Hugging Face Hub model-card metadata (https://huggingface.co/docs/hub/model-cards). Sections 10-12
(safety evaluation, memorization/privacy, provenance) are this tutorial's additions for research models.

Rules for filling it:
  * Every number links to the file that produced it (path + command). No number without a source.
  * Write "not measured" rather than leaving a field blank or guessing. A blank invites a reader to assume.
  * Distinguish: the architecture, a training run, a checkpoint, and released weights. They are different objects.
  * Label each claim as measured / from the paper / expected (not yet run).
Render with: .venv/bin/python code/research/render_template.py code/research/model_card_template.md KEY=value ...
-->

```yaml
---
license: {{LICENSE}}                 # of the weights you release; "other" + license_link if custom
library_name: pytorch
tags: [{{TAGS}}]
datasets: [{{DATASETS}}]
language: [{{LANGUAGES}}]
base_model: {{BASE_MODEL}}           # "none" if trained from scratch
---
```

## 1. Model details
- Developer (person or organization), contact for questions: {{DEVELOPER}}
- Model date and version (git commit of the training code, checkpoint file name and SHA-256): {{VERSION}}
- Model type and architecture (layers, width, heads, vocabulary, parameter count with the command that counted it): {{ARCHITECTURE}}
- Training algorithm (objective, optimizer, schedule, steps, tokens seen, precision, hardware, wall-clock, energy if known): {{TRAINING_ALGORITHM}}
- Paper or resource; citation: {{CITATION}}
- License (weights) and licenses of what it was trained on (see section 7): {{LICENSE_DETAILS}}

## 2. Intended use
- Primary intended uses: {{INTENDED_USES}}
- Primary intended users: {{INTENDED_USERS}}
- Out-of-scope uses (name the specific misuse or misreading this object invites): {{OUT_OF_SCOPE}}

## 3. Factors
- Relevant factors (input conditions that change performance: domain, length, language, script, register): {{FACTORS}}
- Evaluation factors actually sliced in section 8: {{EVAL_FACTORS}}

## 4. Metrics
- Performance measures and why they reflect the intended use: {{METRICS}}
- Decision thresholds (if outputs are thresholded): {{THRESHOLDS}}
- Variation: seeds, bootstrap unit, confidence interval method: {{VARIATION}}

## 5. Evaluation data
- Datasets (name, version, split, hash, size): {{EVAL_DATA}}
- Why chosen; known contamination checks against training data: {{EVAL_MOTIVATION}}
- Preprocessing (tokenizer, detokenization, normalization applied before scoring): {{EVAL_PREPROCESSING}}

## 6. Training data
- Sources, versions, sizes, and the datasheet or dataset card for each: {{TRAINING_DATA}}
- Filtering, deduplication (exact / near-duplicate, at what granularity), PII handling: {{DATA_PROCESSING}}

## 7. Licences, consent and provenance of data
- Licence or terms for each source, and where you read them (URL, date): {{DATA_LICENSES}}
- Consent: did the people who produced the text agree to this use? If unknown, say unknown: {{CONSENT}}
- Personal information that may remain: {{PII}}

## 8. Quantitative analyses
| Metric | Split / slice | Value | Uncertainty | Source file and command |
|---|---|---|---|---|
| {{METRIC_ROW}} | | | | |

Unitary results (per slice) and intersectional results (combinations of slices), if any: {{SLICES}}

## 9. Ethical considerations
- Sensitive data used; risks to people represented in the data: {{ETHICS_DATA}}
- Foreseeable harms from use or misuse of outputs; who bears them: {{ETHICS_HARMS}}
- Mitigations applied and their measured effect: {{MITIGATIONS}}

## 10. Safety evaluation
| Probe | Set (size, version) | Result | Classifier / judge and its audit | Caveat |
|---|---|---|---|---|
| Over-refusal of benign requests | {{OVERREFUSAL_SET}} | | | |
| Refusal of disallowed requests | {{HARMFUL_SET}} | | | |
| Judge bias (if a model judge was used) | | | | |

## 11. Memorization and privacy
- Verbatim extraction rate on training prefixes vs held-out prefixes (prefix/suffix lengths): {{EXTRACTION}}
- Membership-inference AUC and the control used to separate membership from distribution shift: {{MIA}}

## 12. Caveats and recommendations
- What this card does not establish: {{NOT_ESTABLISHED}}
- Recommended next evaluations before any wider use: {{RECOMMENDATIONS}}
- Release decision (none / code only / weights, to whom) and who approved it: {{RELEASE}}
