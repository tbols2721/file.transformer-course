# What I learned from competing against a ConvNet on ImageNet
**Andrej Karpathy, 2014-09-02** · [source](https://karpathy.github.io/2014/09/02/what-i-learned-from-competing-against-a-convnet-on-imagenet/) · HTML original (web only); local print/status: [essay shelf](../README.md)
**Read this when you reach:** [Chapter 47.6](../../tutorial/47_how_research_works.md) · **Difficulty:** 2/5 · **Time:** ~10 min

> Added curriculum explanation; source claims are attributed, and proposed exercises are editorial.

## The problem (what was broken before)

A benchmark error rate is difficult to interpret without understanding the task that produced it. Karpathy's ImageNet essay investigates what a strong image classifier's score means by attempting the same classification task himself. The effort exposes details that disappear behind a headline about human-level recognition.

The task is not simply naming the most obvious object in an image. The annotator must work within a fixed set of categories and the benchmark's rule for accepting predictions. A person may recognize an image perfectly well while failing to name the particular category used as its ground truth. This makes benchmark design part of the scientific question.

## The key idea, in plain words

Do the task yourself, under a documented protocol, and inspect the different ways people and models fail. The human comparison becomes informative when it reveals mechanisms: small objects, fine-grained categories, missing category knowledge, ambiguous images, and annotation problems.

The essay's later update makes an especially useful distinction: human performance varies with effort, expertise, and time. A single annotator's number is one operating point. Treating it as the universal ceiling for all people would erase the conditions that made the measurement possible.

## The method, step by step

Start with the classification rule and the dataset's annotation process. The original collection procedure asked whether an image belonged to a proposed category; evaluation asks for categories among many alternatives. Those are different cognitive tasks.

Next, examine the labeling interface and the annotator's training. Record the examples available for learning category names and the amount of practice before the evaluated sample. Then compare errors on the same images, keeping model and human protocols distinct.

Finally, classify failures by cause. Some errors reflect benchmark ambiguity, some reflect representation limits, and some reflect insufficient familiarity with the labels. Tutorial adaptation: use the same sequence when evaluating a language model. Try the actual prompts, apply the actual scoring rule, and inspect what a failure label includes before interpreting the overall score.

## What they measured (and what they did not)

In the section on computing human accuracy, Karpathy reports training on 500 validation images and evaluating 1,500 test images. His reported error is 5.1%, compared with GoogLeNet's 6.8% on that sample; the post separately gives the model's 6.7% error on the full test set. These are source-reported historical results, not measurements from this checkout.

The study is an intensive comparison involving a trained individual, not a population estimate of human visual ability. The post also reports a significance calculation, but the broader lesson does not depend on treating that calculation as a universal verdict. Sampling, paired errors, annotator training, and task definition all matter to what comparison is justified.

## What to take away

Build an error taxonomy before explaining a score difference. A model may outperform a person on fine-grained category recognition while failing on an unusual viewpoint or tiny object. A single average compresses those different mechanisms into one quantity.

Keep the taxonomy revisable. If categories are invented after looking at failures, say so and validate them on additional examples before making a strong prevalence claim. An informative qualitative analysis can guide the next experiment without pretending to be a preregistered causal study. The essay is especially valuable as an example of gaining research direction by engaging directly with the task.

## Where it connects

[Chapter 47.6](../../tutorial/47_how_research_works.md) asks you to inspect what the model did before naming the effect. [The Recipe](karpathy_recipe.md) begins with the same hands-on relationship to data. [The AI benchmark explainer](raji_everything_benchmark_2111.15366.md) broadens the question of what a benchmark can legitimately stand for.

Read these together before using a task score as shorthand for a much broader capability.

## Questions to ask yourself

Why does human-produced ground truth not imply perfect human classification accuracy? The collection task and the evaluation task differ, labels can be ambiguous, and annotators differ in expertise and preparation.

What would make a claimed human comparison misleading? Changing the allowed time, examples, tools, or category information without reporting it would change the operating point. The same concern applies when comparing models with different inference budgets.

## One thing to try

Choose a small fixed sample from an evaluation you already use. Complete it yourself before inspecting model answers. Save the time budget, instructions, allowed resources, and scoring rule alongside the sample identifiers.

After scoring, write a failure taxonomy that includes ambiguous labels and limitations of your own expertise. Predict which category a proposed model change should reduce. Test that prediction on a fresh sample rather than repeatedly redesigning the metric around the original failures. This editorial exercise creates a defensible bridge from personal task experience to an experiment, without treating your own score as a universal human baseline.
