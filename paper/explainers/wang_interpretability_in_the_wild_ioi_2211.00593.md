# Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 Small
**Kevin Wang, Alexandre Variengien, Arthur Conmy, Buck Shlegeris, Jacob Steinhardt, 2022** · arXiv 2211.00593 · `paper/06_interpretability/wang_interpretability_in_the_wild_ioi_2211.00593.pdf`
**Read this when you reach:** Chapter 20 (activation patching and backup heads) · **Difficulty:** 4/5 · **Time:** ~12 min

## The problem (what was broken before)

Small synthetic models can be easier to interpret than pretrained language models. But a convincing explanation of a natural-language behavior must follow how several components cooperate in a real network. The paper studies indirect object identification, abbreviated IOI, in GPT-2 small.

An example is “When John and Mary went to the store, John gave a drink to …”. The expected completion is Mary, the recipient, rather than John, the repeated subject. The model must distinguish the two names and route the right one to the output. Showing a head that attends to Mary is a start, but does not explain how it knew which name to copy.

## The key idea, in plain words

Trace backward from the answer. Some heads write the recipient name toward the output. Other heads change their queries so they avoid the repeated subject. Earlier heads detect duplicates, move positional information, or implement induction-like patterns.

The discovered circuit contains interacting head classes, not one “Mary neuron.” The authors test their explanation by replacing activations, the numerical values produced inside the model, with activations from other prompts. These controlled substitutions ask whether a particular component or communication path is necessary for the behavior under study.

## The method, step by step

Create a dataset of IOI prompts and related replacement prompts. Measure the difference between the two candidate names' output scores. Use activation patching to replace a component's state, and path patching to isolate its influence on a chosen downstream receiver. Group heads by measured function, then evaluate the proposed circuit under additional knockouts.
\[
D(x)=z_{\mathrm{IO}}(x)-z_{\mathrm S}(x),\qquad
F(C)=\mathbb E_{x\sim p_{\mathrm{IOI}}}[D_C(x)].
\]

- $x$: an IOI prompt.
- $z_{\mathrm{IO}}$: output logit for the indirect-object name.
- $z_{\mathrm S}$: output logit for the repeated subject name.
- $D$: logit difference; positive favors the recipient.
- $C$: proposed circuit, a selected set of head computations.
- $D_C$: difference after retaining the circuit under the paper's ablation protocol.
- $p_{\mathrm{IOI}}$: evaluation distribution of IOI examples.
- $F$: average circuit performance.

Logits are pre-softmax scores. Their difference compares two candidates without requiring all other vocabulary scores to be unchanged. Circuit evaluation replaces excluded computations with controlled activations; it is not simply deleting Python modules.

**Teaching example:** logits Mary=4 and John=1 yield a difference of 3. If patching a name-moving head changes them to 2 and 1, the difference falls to 1. This supports that head's contribution under that replacement, but does not establish it is the only contributor. A backup head can take over after another head is removed.

Faithfulness asks whether the circuit reproduces the model's performance. Completeness asks whether it captures behavior under further component removals. Minimality asks whether its included components are needed. These three requirements prevent a good average score from becoming the sole criterion for understanding.

## What they showed (numbers)

The abstract reports 26 heads in 7 main classes. On 100,000 generated examples, GPT-2 small has mean logit difference 3.56, ranks IO above S 99.3% of the time, and gives the IO name mean probability 49%. Ranking the correct name above the wrong name is easier than assigning it nearly all probability mass.

The circuit's mean performance differs from the full model by 0.46, giving 87% of the full model's logit-difference performance. That percentage is not a circuit classification accuracy. It measures preserved average score under the paper's circuit evaluation.

The important ablation removes the primary Name Mover heads and reveals Backup Name Movers. This shows why a circuit explanation must consider redundancy. Completeness testing also finds hard cases with substantial unexplained differences. The authors explicitly acknowledge gaps; their circuit is a substantial partial explanation, not a claim to understand GPT-2 in full.

## Why it matters and what came after

This work makes mechanistic interpretability, the study of internal computations that implement behavior, concrete in natural language. It joins attention patterns, output projections, and causal interventions into one account. Later feature-level methods aim to refine these head-level units, because each head or residual vector can carry several unrelated features.

Read alongside [Induction heads](olsson_induction_heads_2209.11895.md), [ROME causal tracing](meng_rome_2202.05262.md), [Feature-level analysis](cunningham_sparse_autoencoders_2309.08600.md).

## Where it shows up in this tutorial

[Chapter 20.6](../../tutorial/20_inside_a_trained_transformer.md#206-tool-4-ablation), cites Wang for patching; 20.9 cites backup heads when interpreting group ablations. `code/13_interpretability.py` implements `ablate_heads`, but not the paper's path-patching IOI pipeline. The tutorial's repeated-token experiment illustrates redundancy; it is not a reproduction of the IOI circuit or its 87% figure.

## How to read the paper

Read the task definition and Figure 2's circuit diagram first. Then read the Name Mover section before following the earlier head classes. Read the three evaluation criteria and their failure cases next. Save appendix robustness variations for later. Compute a logit difference before and after one intervention, then explain why a backup mechanism could hide the effect of single-head removal.

## Common misreadings

The circuit explains one behavior on a specified prompt distribution. Its 26 heads are not all of GPT-2's useful computation. Faithfulness is not completeness: two redundant circuits may preserve ordinary performance while behaving differently under knockouts. Patching is not automatically perfect causal evidence; its replacement distribution and which paths remain active affect the conclusion.

## ✅ Check yourself (3 questions, answers in italics)

1. What does the logit difference compare? *The recipient name with the repeated subject name.*
2. Why can single-head ablation understate importance? *Backup components may compensate.*
3. Why test completeness separately? *Ordinary performance can match while responses to further interventions still differ.*
