# How to give a good research talk
**Simon L. Peyton Jones, John Hughes, and John Launchbury, 1993** · 1993 · [source](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/08/giving-a-talk.pdf) · `paper/09_research_craft/peyton_jones_research_talk_web.pdf`
**Read this when you reach:** [Chapter 54.7](../../tutorial/54_communicating_like_a_researcher.md) · **Difficulty:** 2/5 · **Time:** ~10 min

## The problem (what was broken before)

A technically correct research talk can leave the audience unable to explain the idea. Presenters often show abstractions without motivating examples, attempt to cover every detail, or use slides as a script. The result may demonstrate expertise without transferring understanding.

Peyton Jones, Hughes, and Launchbury offer advice grounded in their computing-science talks. The downloaded 1993 paper lists those three authors. Its presentation technology is historical, but the central problem remains recognizable: how to help intelligent listeners outside a narrow specialty understand enough of an idea to become interested and ask useful questions.

## The key idea, in plain words

Treat the talk as an invitation into the research. Decide whom you are addressing and what they should remember, then use concrete examples to make the idea accessible.

A talk cannot carry all the detail of a paper. The authors recommend uneven depth: explain the central idea carefully and give less time to secondary material. This is a deliberate communication choice, not a lowering of scientific standards. The supporting paper can supply full definitions and proofs, while the talk gives listeners the conceptual route needed to approach them.

## The method, step by step

First, identify the primary audience and intended takeaway. Use those decisions to select material. A generic list of sections is less useful than an opening example that makes the problem tangible.

Second, explain each important definition, theorem, or algorithm through a case. Show what the idea does and why the framework is needed before presenting abstraction. The example should reveal the scientific point rather than merely decorate the slide.

Third, prune the talk. Preserve enough detail for the central argument, but remove secondary branches that would force you to rush everything. Provide signposts when changing direction so listeners can reconnect if they missed a step.

Finally, prepare delivery and timing. Make visuals legible, avoid distracting handling or transitions, and plan places to shorten the talk without losing its conclusion. Be open about unresolved problems: informed listeners may suggest a useful direction. The paper treats audience interaction as a possible contribution to the research itself.

## What they measured (and what they did not)

The authors define their intended research talk as **30–60 minutes** for motivated, intelligent listeners who may know little about the specialty. They report no controlled audience study and no measured improvement caused by their advice.

Section 4.3 estimates that a slide often takes **two to three minutes**, while Section 3.2 suggests **six or seven items** as enough for a slide. Section 3.1 proposes at least **17-point type** if overhead slides are typeset. These are historical rules of thumb for the presentation medium described, not experimentally established limits or universal recommendations for modern screens.

The article also describes personal habits, including thinking about a talk well before producing the final slides. Such habits are not a requirement to prepare at the last minute. A beginner should judge preparation by whether the talk has been understood and timed in rehearsal. The enduring lesson is to allocate effort to content and comprehension rather than to the appearance of elaborate visual materials.

## What to take away

A clear example can carry substantial intellectual weight. In a transformer talk, show the input, the relevant computation, and the behavior your change predicts. Then connect that example to the experiment and its limitations. Do not let a simplified demonstration stand in for empirical evidence of general performance.

Make the central conclusion reachable even if listeners miss a technical detail. Reintroduce the question before a result and explain what the result changes about the audience's understanding. This helps the talk function as a coherent argument rather than a sequence of disconnected slides.

Retain honesty when selecting material. You can omit routine derivations without hiding a limitation that changes the claim. The paper explicitly encourages disclosing known difficulties. That openness can improve the discussion and make clear which parts of the work are established, tentative, or still unresolved.

## Where it connects

[Bourne](bourne_oral_presentations_2007.md) adds practical guidance on rehearsal, recording, and audience fit. [Peyton Jones's writing slides](peyton_jones_write_paper_2016.md) apply the same emphasis on examples and a clear central idea to papers.

[Gopen and Swan](gopen_scientific_writing_1990.md) help with transitions and sentence-level clarity. [Chapter 54](../../tutorial/54_communicating_like_a_researcher.md) is the place to apply these lessons when turning a project report into a lab presentation.

## Questions to ask yourself

Can a nonspecialist explain the motivating example before you introduce the formalism? What should remain in memory if every technical detail is forgotten?

Which secondary material could be removed without weakening the central argument? Have you made known limitations visible? Is a visual supporting an explanation or competing with it? If time runs short, do you have a planned route to the conclusion rather than a rushed sequence of skipped slides?

## One thing to try

Design the opening of a research talk around one concrete example. Explain the problem and candidate solution without using the full formal notation, then introduce only the notation the example makes necessary. Rehearse with a listener outside the immediate topic. Ask them to describe the idea and name an unresolved question. Revise the example or transitions wherever their account differs from the intended message.
