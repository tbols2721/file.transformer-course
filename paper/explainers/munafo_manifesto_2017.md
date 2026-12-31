# A manifesto for reproducible science
**Marcus R. Munafò et al., 2017** · 2017 · [source](https://ora.ox.ac.uk/objects/uuid%3A2dcc8584-7b1f-453d-822d-0893aec8428f/files/m9751f896d041943582057f0d2bd4362c) · `paper/09_research_craft/munafo_manifesto_web.pdf`
**Read this when you reach:** [Chapter 64.8](../../tutorial/64_ai_research_as_science.md) · **Difficulty:** 3/5 · **Time:** ~10 min

## The problem (what was broken before)

Unreliable findings cannot always be explained by a single bad statistical choice. Research practices are shaped by training, publication rules, incentives, and access to methodological support. Munafò and colleagues argue that improving reproducibility requires changes across that system.

The opening separates debate over the word crisis from the practical question of whether research could be more reliable and efficient. For a beginner, this avoids a false choice between trusting every published result and dismissing science altogether. The constructive task is to identify where an evidence chain can fail and which practice would make that failure less likely or easier to detect.

## The key idea, in plain words

Treat reproducibility as a property supported throughout the research process. Methods, reporting, openness, evaluation, and incentives interact. A repository released at the end helps, but it cannot retroactively repair an unsuitable design or reveal decisions that were never recorded.

Figure 1 maps threats across an idealized research cycle. Table 1 maps proposals to possible initiatives and responsible stakeholders. This makes the manifesto more than advice to individual authors: journals, funders, institutions, and regulators can change which behaviors are feasible and rewarded.

## The method, step by step

1. Locate the threat. Distinguish biased design or analysis from incomplete reporting, inaccessible materials, and incentives that favor a selective story.
2. Improve methods through training, blinding where feasible, independent methodological input, and collaboration.
3. Preserve the planned design and analysis through preregistration, while reporting deviations and exploratory work transparently.
4. Improve reporting with relevant checklists and disclosure of conflicts, rather than assuming a polished manuscript contains all necessary information.
5. Share the data, materials, and software needed for scrutiny where appropriate.
6. Align evaluation and rewards with reliable work. The manifesto discusses replication support, Registered Reports, and recognition of open practices.

These interventions address different mechanisms. For an ML project, blinding model identities during a comparison may reduce interpretive preference, while releasing preprocessing code addresses a different reproducibility obstacle. Choose the intervention that matches the identified threat rather than treating every item as an interchangeable badge of rigor.

## What they measured (and what they did not)

This Perspective synthesizes prior evidence and proposes reforms; it does not report a randomized trial of the whole package. Its opening cites an estimate that **85%** of biomedical research effort is wasted and a survey in which **90%** of respondents agreed there was a reproducibility crisis. These are cited background claims, not new measurements by the manifesto's authors and not estimates of the fraction of false papers.

Table 1 divides estimated adoption into **<5%**, **5–30%**, **30–60%**, and **>60%** categories. The table explicitly labels them estimates of current adoption. They describe the authors' contemporary assessment, not an audited inventory or a present-day adoption rate. Use the proposals as historical arguments to evaluate, not as current platform instructions.

## What to take away

A good reform makes a particular failure harder or more visible. Before adopting a checklist, ask what evidence it preserves and who can inspect that evidence. Compliance without informative content can reproduce the appearance of rigor while leaving the inferential problem intact.

The institutional perspective is especially useful for a self-directed researcher. You cannot set a conference's incentives, but you can build a local review process that rewards careful negative results and reusable evidence. State the claim a release supports and invite criticism of that claim rather than seeking approval for the amount of work invested.

Open materials enable checking; they do not guarantee that someone has checked them or that the conclusions are correct. Record an actual independent reproduction separately from the availability of code.

## Where it connects

[Feynman](feynman_cargo_cult_science_1974.md) articulates the disclosure and self-criticism this infrastructure should support. [Pineau and colleagues](pineau_reproducibility_2003.12206.md) describe related changes within ML publication practice. [Chapter 64](../../tutorial/64_ai_research_as_science.md) links individual scientific standards to the research community's cumulative evidence.

## Questions to ask yourself

- Is code release enough? *No; design, analysis, reporting, and incentives can fail independently.*
- Are the adoption categories current measurements? *No; they are estimates in the historical Perspective.*
- Why identify stakeholders? *Different reforms require changes by different actors, not only individual researchers.*

## One thing to try

Draw your project's evidence chain from question to public claim. At each transition, identify a plausible failure and a practice that would reveal or reduce it.

Choose the weakest transition you can improve now. Produce an artifact, such as a registered analysis plan or a complete preprocessing record, and ask another reader to use it. Evaluate whether it answers their actual audit questions before adding more paperwork.
