# Troubling Trends in Machine Learning Scholarship
**Zachary C. Lipton and Jacob Steinhardt, 2018** · arXiv 1807.03341 · `paper/09_research_craft/lipton_troubling_trends_1807.03341.pdf`
**Read this when you reach:** [PhD §P3.5](../../tutorial/00_phd_research_3_phd_research_in_ai.md) · **Difficulty:** 3/5 · **Time:** ~10 min

## The problem (what was broken before)

Machine-learning papers can improve predictive performance while communicating poorly about why the improvement occurred. Lipton and Steinhardt examine habits that make that confusion harder to notice: speculation presented as explanation, unclear attribution of empirical gains, decorative mathematics, and misleading language.

The introduction distinguishes several legitimate research goals, including theory, empirical understanding, and useful systems. The problem is not that every paper must pursue the same goal. It is that readers need to know which goal a result actually supports. A working implementation does not by itself validate the mechanism proposed to explain its success.

## The key idea, in plain words

Make the evidential status of each claim visible. An intuition can be valuable if labeled as an intuition. A theorem can be useful if its assumptions and connection to the empirical claim are explicit. An engineering improvement can matter without being dressed up as proof of a new conceptual mechanism.

The authors write as participants in the community and include their own work among the examples. Section 2 explicitly limits the article: it is intended to provoke discussion, not provide a balanced census of all ML scholarship or condemn individual researchers. Read it as a diagnostic tool for your own paper.

## The method, step by step

1. Mark the difference between an observation and its explanation. Section 3.1 examines explanations whose key quantities are insufficiently defined to test.
2. Trace the source of each empirical gain. Section 3.2 asks whether tuning, preprocessing, or another change explains an improvement attributed to an architectural innovation.
3. Check the role of every equation and theorem. Section 3.3 uses “mathiness” for slippage between formal statements and informal claims, not for mathematics itself.
4. Audit terminology. Section 3.4 distinguishes suggestive definitions, overloaded technical terms, and broad words that bundle different ideas together.
5. Revise for the reader. The suggestions for authors and reviewers favor clear explanation and evaluation that helps others understand what was learned.

A practical application is to annotate your abstract with labels such as measured, derived, hypothesized, and recommended. These labels are a teaching exercise rather than the paper's own formal taxonomy. Any sentence carrying multiple labels needs closer inspection of how its clauses are connected.

## What they measured (and what they did not)

The article identifies **four** patterns in its introduction; it does not estimate their prevalence through a random sample of papers. Its examples therefore establish the existence and character of problems rather than a population rate.

Section 3.2 reports findings from a cited reading-comprehension dataset analysis: **73%** of questions could be answered from a single sentence, **2%** required multiple sentences, and the remaining **25%** were ambiguous or contained coreference errors. These are numbers repeated from another study, not new measurements by Lipton and Steinhardt. Their role is to illustrate how inspecting a benchmark can reveal a mismatch between its stated motivation and what solving it requires.

## What to take away

Do not respond by removing all speculation or all mathematical exposition. The paper explicitly values intuition and formal reasoning when their roles are clear. The question is whether a reader can tell where evidence ends and a proposed explanation begins.

Likewise, an ablation is not an automatic certificate of understanding. Removing a component changes a system, sometimes in several ways at once. The authors note that ablation can be impractical and is neither necessary nor sufficient for understanding. Alternative evidence can include robustness checks and error analysis.

For your first paper, a useful contribution may be a careful explanation of a previously obscure gain. You need not invent a complicated module to make the work scientific. The investigation must instead make a claim that survives the comparison you actually performed.

## Where it connects

[Melis and colleagues](melis_language_model_evaluation_1707.05589.md) provide a concrete case of tuning altering conclusions about language-model architectures. [Sculley and colleagues](sculley_winners_curse_2018.md) examine incentives around performance competition. [PhD Part 3](../../tutorial/00_phd_research_3_phd_research_in_ai.md) connects these issues to reviewing and conference expectations.

## Questions to ask yourself

- Is an intuitive explanation worthless? *No; it becomes misleading when presented as established without adequate evidence.*
- Does a theorem automatically explain a neural-network result? *Only if its assumptions and conclusion connect to the evaluated setting and claim.*
- Are the four trends a measured ranking of the field's problems? *No; they are selected critical categories.*

## One thing to try

Choose an abstract from your own project and highlight every causal verb, broad capability term, and claim of novelty. For each, point to the exact result that supports it.

Rewrite unsupported explanations as hypotheses or narrow them to observations. Add the baseline or ablation needed to distinguish your favored interpretation. Ask a peer whether they can now tell what was measured, what was reasoned from it, and what remains conjectural.
