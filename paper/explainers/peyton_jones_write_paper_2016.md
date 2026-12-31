# How to write a great research paper
**Simon Peyton Jones, 2016** · 2016 · [source](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/07/How-to-write-a-great-research-paper.pdf) · `paper/09_research_craft/peyton_jones_write_paper_web.pdf`
**Read this when you reach:** [Chapter 54.6](../../tutorial/54_communicating_like_a_researcher.md) · **Difficulty:** 2/5 · **Time:** ~10 min

## The problem (what was broken before)

A researcher may postpone writing until the idea feels impressive and the experiments feel complete. That delay can hide unclear assumptions, an undefined contribution, and missing evidence. Another common problem appears in the finished paper: the reader encounters technical machinery before understanding the problem or the reusable idea.

Peyton Jones's slides treat writing as part of research itself. They encourage early drafts, explicit contributions, concrete examples, and feedback from readers. This shelf uses the Microsoft-hosted slide file in its 2016 upload path; the year identifies that hosted version, not a claim that every idea in the talk originated in 2016.

## The key idea, in plain words

Write to discover what you mean, then organize the paper so another person can understand and use the idea. An early draft exposes gaps in the reasoning and creates something concrete for collaborators to criticize.

The final paper should have a clear central insight. Readers need to know the problem, why it matters, what the proposed idea is, and which evidence supports it. Technical detail becomes easier to follow after the intuition is established. The slides repeatedly favor examples and direct explanations over impressive-looking abstraction that leaves the reader unable to reconstruct the contribution.

## The method, step by step

First, begin writing before the research is finished. Use the draft to clarify the question and reveal what you do not yet understand. Treat feedback as part of developing the idea rather than as a final proofreading service.

Second, state the contributions explicitly. Make claims concrete enough that evidence could support or contradict them. Then connect each claim to the section, analysis, theorem, measurement, or case study that supplies its support.

Third, introduce the problem and idea with examples. General definitions and technical machinery should build on an understandable case. Organize the exposition for the reader's learning process, which need not match the chronology of discovery.

Finally, seek both expert and nonexpert readers and revise where they become confused. Describe related work fairly, acknowledge weaknesses, and give credit generously. The advice to place detailed related-work comparisons later is a presentation strategy, not permission to conceal prior work or exaggerate novelty in the introduction.

## What they measured (and what they did not)

These are presentation slides, not an empirical study of writing. They provide no new participant sample, comprehension effect size, or controlled estimate of publication success.

The closing summary contains **seven recommendations**. A conference-paper structure slide suggests an abstract of **four sentences**, an introduction of **one page**, and a central-idea section of **two pages**. The same slide uses illustrative readership counts such as **1,000** for the title, **100** for the abstract, and **three** for technical details. The slides give no sampling method for those counts; read them as rhetorical illustrations of uneven readership, not measured statistics.

The contribution examples include hypothetical systems and performance claims. They illustrate the difference between vague praise and a refutable statement; they are not results from an experiment conducted in this tutorial. The useful test of the recommendations is whether a real reader can identify the idea and assess its evidence, not whether a draft matches every suggested page allocation.

## What to take away

Create a claim-to-evidence map while drafting. If an introduction promises a more efficient model, identify the exact resource measurement and comparison that support that promise. If it promises an explanation, identify the experiment that distinguishes that explanation from plausible alternatives.

Early writing can help a beginner make progress without pretending to have a completed discovery. Mark placeholders and speculative claims clearly. A provisional draft is a thinking tool, not a reason to write expected results as observations. Preserve the research record so changes in the question remain distinguishable from planned tests.

Use examples to make technical ideas inspectable. For an attention modification, a small input and an explicit account of what changes may be more useful than immediately introducing all notation. The general formulation still matters, but the reader should know what problem it solves before carrying its details.

## Where it connects

[Whitesides](whitesides_writing_paper_2004.md) offers a closely related evidence-outline workflow. [Mensh and Kording](mensh_structuring_papers_2017.md) explain how context, content, and conclusion organize the paper at several scales.

[Peyton Jones, Hughes, and Launchbury](peyton_jones_research_talk_1993.md) apply example-driven explanation to oral presentations. [Platt](platt_strong_inference_1964.md) strengthens the contribution list by asking whether the proposed tests genuinely distinguish competing explanations.

## Questions to ask yourself

What single reusable insight should the reader leave with? Can you state each contribution without vague claims of importance or superiority?

Where is the evidence for every promise in the introduction? Does an example make the idea clearer before formal detail begins? Which part of the draft reveals something you still do not understand? Have you interpreted reader confusion as useful evidence about the exposition rather than a failure of the reader?

## One thing to try

Write a provisional introduction for an unfinished project. Include a concrete motivating example, the precise question, and candidate contributions linked to existing or planned evidence. Label untested claims and missing results explicitly. Give the draft to a reader and ask them to identify the idea and the weakest evidential link. Use that response to choose the next research step before polishing the draft.
