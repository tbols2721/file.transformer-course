# Software 2.0
**Andrej Karpathy, 2017-11-11** · [source](https://karpathy.medium.com/software-2-0-a64152b37c35) · HTML original (web only); local print/status: [essay shelf](../README.md)
**Read this when you reach:** [Chapter 19](../../tutorial/19_build_a_modern_gpt.md) · **Difficulty:** 2/5 · **Time:** ~10 min

> Added curriculum explanation; source claims are attributed, and proposed exercises are editorial.

## The problem (what was broken before)

Ordinary software descriptions emphasize instructions written by people. A learned system also contains a large body of behavior encoded in parameters selected by optimization. The Software 2.0 essay asks what changes when the developer increasingly specifies data and objectives while training produces much of the executable behavior.

The distinction matters when deciding what to debug. If a model repeatedly mishandles a category, the most useful intervention might concern labels, coverage, or the objective rather than a conditional statement in the inference code. A repository containing the model class alone therefore omits much of the practical specification.

## The key idea, in plain words

Treat datasets and training procedures as central development artifacts. The learned weights implement a mapping, but that mapping emerges from the examples, the function family, and the criterion used to choose parameters. The essay frames this as a shift in how software can be constructed and maintained.

This framing does not make conventional programming disappear. Someone still implements the loader, tokenizer, objective, optimizer, evaluation, and deployment system. Those explicit programs shape what the learned program can become. For a researcher, the useful insight is that apparently peripheral data work can change the effective behavior as much as an architectural edit.

## The method, step by step

Follow the essay's comparison of explicit programs and parameterized neural networks. Identify which decisions are written directly and which are delegated to an optimization process. Then examine its discussion of the resulting advantages and limitations, including uniform computation and the difficulty of inspecting learned behavior.

Tutorial adaptation: trace one Chapter 19 prediction backward through the tokenizer, checkpoint, training configuration, and source corpus. Mark each artifact needed to explain the output. If you can recover the network definition but not the training mixture, you have recovered an execution mechanism without recovering its full development history.

Next, propose a behavior change and identify the intervention level: software bug fix, data edit, objective change, or parameter update. Write what evidence would show the intended behavior changed and what regression tests would detect unintended changes.

## What they measured (and what they did not)

Software 2.0 is a conceptual argument supported by examples, not a benchmark proving that learned systems should replace every conventional program. Its scope is the development pattern and its implications. The label itself does not supply a measured threshold at which learning becomes preferable.

Do not turn claims about implementation advantages into universal guarantees. A compact inference graph may depend on costly training and data curation. A hardware-friendly operation may still be difficult to debug semantically. Evaluate a proposed application against the required accuracy, available supervision, failure costs, and ability to inspect behavior. Those are project-specific questions rather than conclusions settled by the essay's terminology.

## What to take away

Version the inputs that shape learned behavior as carefully as the Python files. Record dataset revisions, filters, tokenization, split construction, optimization settings, and evaluation decisions. A checkpoint name without that context is insufficient for attributing a later improvement.

Also resist treating a neural network as an unstructured black box. You can test invariances, probe failure categories, inspect gradients, and compare controlled variants even when you cannot express every learned rule in ordinary language. The essay's shift in perspective makes those tools more necessary, because behavior is distributed across parameters and their training history.

## Where it connects

[The Recipe](karpathy_recipe.md) turns this development perspective into a concrete workflow for inspecting data and validating learning. [Chapter 19](../../tutorial/19_build_a_modern_gpt.md) makes the explicitly programmed parts visible. [Chapter 36](../../tutorial/36_experiments_one_gpu_to_many.md) explains how to preserve configurations and compare runs.

Read [the ImageNet essay](karpathy_imagenet.md) next if the data specification feels abstract. Its labeling task shows why the way a benchmark is constructed changes what its accuracy can mean.

## Questions to ask yourself

What is the specification of a learned assistant? A response should include the task and evaluation contract, not merely its architecture or parameter count. What training artifact would you need to recover if the assistant changed behavior unexpectedly?

When would ordinary code remain the better tool? Consider tasks with exact rules, limited training examples, or a requirement for transparent guarantees. The essay offers a perspective on a class of systems, not an exemption from choosing tools carefully.

## One thing to try

Create a provenance card for a model you can already run locally. Include the origin of its weights, the tokenizer, known training-data information, the inference settings, and an evaluation you can repeat. Mark missing information explicitly rather than inventing a complete history.

Now select one failure and propose two interventions at different levels, such as a preprocessing correction and an additional training example category. Explain what each would predict and how a controlled comparison could distinguish them. Keep the proposal CPU-feasible by using the tutorial's small task. The card and proposal are editorial exercises, not experiments reported in the original essay.
