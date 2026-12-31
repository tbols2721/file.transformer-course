# Hacker's guide to Neural Networks
**Andrej Karpathy, 2014** · [source](https://karpathy.github.io/neuralnets/) · HTML original (web only); local print/status: [essay shelf](../README.md)
**Read this when you reach:** [Chapter 15](../../tutorial/15_backprop_by_hand.md) · **Difficulty:** 2/5 · **Time:** ~10 min

> Added curriculum explanation; source claims are attributed, and proposed exercises are editorial.

## The problem (what was broken before)

The Hacker's guide starts from the difficulty of connecting derivative notation to executable neural-network code. Its historical teaching strategy is to build intuition from small computations and their local sensitivities, then connect those pieces into a network that can learn.

There is a crucial present-day qualification: the current page says the material is old and recommends newer resources. This shelf preserves it as a historical explanation of a teaching approach, not as the maintained primary implementation for this program. Use Chapter 15 and the current introductory course for the actual lab.

## The key idea, in plain words

A complicated computation can be understood as a composition of simple gates. Each gate has a forward computation and a local rule for how changes to its input affect its output. Combining those local rules explains how a loss influences parameters earlier in the graph.

This viewpoint turns backpropagation from a mysterious global algorithm into bookkeeping with derivatives. It also explains why code-level details matter: a variable used in several places receives several contributions, and a gradient must follow the graph actually evaluated. The abstraction becomes useful when you can predict behavior in a small example.

## The method, step by step

Begin with the guide's simple numerical functions. Distinguish changing an input from changing a parameter, even when both are ordinary numbers in the program. Compare trial changes with derivative-guided changes and ask what local information the derivative supplies.

Next, trace a composed circuit. Save the intermediate values needed for backward computation. Work backward from the desired output change and accumulate contributions where paths meet. Then connect this mechanism to a classifier and an objective that rewards correct predictions.

Tutorial adaptation: translate the reasoning into the maintained Chapter 15 lab instead of copying historical JavaScript into a modern training stack. Match each scalar gate to a tensor operation only after you can explain its scalar derivative. The point is to preserve the reasoning while using a current, tested environment.

## What they measured (and what they did not)

The guide uses small worked computations and classifier examples to teach an algorithm. It is not a benchmark comparing learning curricula, and its examples do not establish that scalar implementations are efficient ways to train modern models.

The 2014 attribution identifies the historical guide; an exact publication day is not displayed on the current source page. The archive records that limitation. The deprecation notice is part of the present document and should travel with any recommendation to read it. Omitting that notice would misrepresent the author's current guidance even if the old calculations remained educational.

## What to take away

Use minimal examples to isolate mechanisms, then state what was removed. A scalar graph can make accumulation and the chain rule clear, but it does not teach GPU scheduling, batched memory layout, or stable mixed-precision reductions by itself. Those are later layers of implementation.

The research-craft lesson is to shrink a confusing system until you can make a sharp prediction. If a model fails to learn, a tiny controlled computation can distinguish a derivative mistake from a broader modeling problem. But do not let success on the simplified case stand in for checking the original path after the repair.

## Where it connects

[Chapter 15](../../tutorial/15_backprop_by_hand.md) is the maintained destination for doing the derivative work. [Yes you should understand backprop](karpathy_backprop.md) explains why this knowledge remains useful when a framework handles differentiation. [microgpt](karpathy_microgpt.md) extends the minimalist approach to a complete language-model training loop.

The [C primer](../../tutorial/00_primer_c.md) becomes useful when moving from conceptual scalar gates to explicit buffers in llm.c.

## Questions to ask yourself

When should gradient contributions be added? Whenever the same value influences the loss through multiple downstream uses, the total derivative includes the contributions from those uses. Replacing accumulation with assignment can silently drop a path.

Why preserve a deprecated explanation at all? Historical material can reveal a useful line of reasoning and the evolution of teaching practice. Preservation is compatible with clearly directing new implementation work to maintained material.

## One thing to try

Choose a small graph in Chapter 15 where one value is reused. Draw the graph and predict which backward contributions reach that value. Compare the prediction with the existing CPU calculation, keeping forward values and gradients together.

Now explain how an implementation could accidentally overwrite one contribution. Write a short diagnostic that would expose the error without training a large network. End by naming one property of the full model that this tiny example does not test. This editorial exercise uses the guide's strongest teaching idea while respecting the source's recommendation to rely on newer materials for the main course.
