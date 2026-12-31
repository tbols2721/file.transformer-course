# Flamingo: a Visual Language Model for Few-Shot Learning
**Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, Antoine Miech, Iain Barr, Yana Hasson, Karel Lenc, Arthur Mensch, Katie Millican, Malcolm Reynolds, Roman Ring, Eliza Rutherford, Serkan Cabi, Tengda Han, Zhitao Gong, Sina Samangooei, Marianne Monteiro, Jacob Menick, Sebastian Borgeaud, Andrew Brock, Aida Nematzadeh, Sahand Sharifzadeh, Mikolaj Binkowski, Ricardo Barreira, Oriol Vinyals, Andrew Zisserman, Karen Simonyan, 2022** · arXiv 2204.14198 · `paper/07_multimodal/alayrac_flamingo_2204.14198.pdf`
**Read this when you reach:** Chapter 26 (connecting visual features to a language model) · **Difficulty:** 4/5 · **Time:** ~11 min

## The problem (what was broken before)

An image encoder can recognize visual patterns, and a language model can generate text. Connecting them does not automatically produce a model that understands a sequence of images, questions, and example answers. Tasks also differ: captioning describes an image; visual question answering answers a particular question; video understanding must use changing scenes.

**Few-shot learning** means adapting to a task from a small set of examples. Flamingo seeks **in-context learning**, where those examples appear in the prompt and model weights remain fixed during task adaptation. The challenge is to support this across both images and videos while reusing already trained models.

## The key idea, in plain words

Freeze the visual encoder and the language model. Train a bridge between them. One bridge component compresses visual features into a fixed number of vectors. Another inserts gated cross-attention into the language model so text positions can consult those vectors.

Train on sequences that interleave images and text, not just isolated image–caption pairs. At evaluation, show a few examples in the same format and ask for the next answer. **Frozen** means parameters are not updated; it does not mean their activations are inaccessible to trainable neighboring modules.

## The method, step by step

1. Section 2.1 uses an NFNet-F6 image encoder, a convolutional network trained contrastively on image–text pairs. Unlike LLaVA, this is not a CLIP ViT. Video frames are encoded separately and given time information.
2. A **Perceiver Resampler** turns a variable-size visual feature sequence into 64 visual tokens. It starts with learned query vectors and repeatedly cross-attends to features. These queries learn how to collect useful information; they are not class labels.
3. Insert new cross-attention and feed-forward blocks between frozen language-model blocks. Text hidden states provide queries; resampled visual features provide visual keys and values.
4. Gate each new residual contribution with a learned scalar. Initialize the scalar to zero so adding the bridge initially preserves the language model's behavior.
5. Train next-text-token predictions on a mixture of web pages, image–text pairs, and video–text pairs. At task time, put examples and the unanswered query in one prompt.

Section 2.2's gate can be written as:

\[
x'=x+\tanh(\alpha)\,\operatorname{CrossAttention}(x,v).
\]

- \(x\): text hidden states, with the language model's \(d_{model}\) width.
- \(v\): visual tokens from the resampler.
- \(\alpha\): learned scalar for the new layer, initialized to zero.
- \(\tanh\): hyperbolic tangent, a smooth function bounded between minus one and one.
- CrossAttention uses the tutorial's \(Q,K,V\) mechanism, with text queries and visual keys/values.

The complete added module also has a gated dense, or feed-forward, contribution. The equation isolates the cross-attention branch to make its initialization understandable.

For a constructed scalar example, let \(x=2\) and the new branch output be 3. With \(\alpha=0\), \(x'=2\). If the gate later becomes \(\tanh(\alpha)=0.5\), \(x'=3.5\). The model can gradually learn to use vision instead of immediately disturbing a pretrained text network.

The multi-dataset objective in Equation (2) is:

\[
\mathcal L=\sum_{m=1}^{M}\lambda_m
\mathbb E_{(x,y)\sim\mathcal D_m}
\left[-\sum_{\ell=1}^{L}\log p(y_\ell\mid y_{<\ell},x_{\leq\ell})\right].
\]

- \(M\): number of training datasets; \(\mathcal D_m\): dataset \(m\).
- \(\lambda_m\): its training weight; \(\mathbb E\): average over sampled examples.
- \(y\): text sequence; \(L\): length; \(\ell\): current text position.
- \(x_{\leq\ell}\): visual inputs preceding that text position.
- \(p\): the model's next-token probability.

The notation includes all preceding visual inputs, but direct cross-attention is masked to the most recent image. Earlier images can still influence the answer through language-model self-attention. Section 2.3 explains this distinction; “sees only one image directly” does not mean “forgets every earlier image.”

## What they showed (numbers)

Table 1 evaluates a single trained model with different prompt-example counts. On OKVQA, a visual question-answering benchmark that often requires background knowledge, Flamingo scores 57.8 with 32 examples, compared with 54.4 for the listed pretrained-and-fine-tuned state of the art. On VQAv2 it scores 67.6 with 32 examples, below the listed fine-tuned 80.2. These are task-specific scores, not one universal accuracy.

The table caption reports that Flamingo beats the previous fine-tuned best on seven tasks using 32 examples without weight updates. It does not beat all tasks. The “zero-shot” protocol still uses two text-only task examples, clarified below Table 1.

Table 3's essential ablation removes the interleaved webpage dataset M3W. The aggregate normalized score falls from 70.7 to 53.4. Removing tanh gating lowers it to 66.5. This aggregate normalizes task results against reference performance; it is not a percentage of answers correct. These comparisons use Flamingo-3B, not the largest model.

## Why it matters and what came after

Flamingo shows a way to add visual conditioning while preserving pretrained language parameters. [CLIP](radford_clip_2103.00020.md) explains its contrastive-pretraining background, and [Chinchilla](hoffmann_chinchilla_2203.15556.md) supplies its language-model family. [LLaVA](liu_llava_2304.08485.md) later explores a simpler projection and instruction tuning. These are different bridge designs with different training and adaptation choices, rather than interchangeable implementations.

## Where it shows up in this tutorial

Chapter 26.10 contrasts Flamingo's resampler with LLaVA-style projectors. `code/18_vision_transformer.py` implements the simpler `MiniVLM` and `gpt_forward_with_prefix`; it does not implement Flamingo's resampler, inserted cross-attention, or interleaved few-shot protocol. Use it to understand the connector's role, then return to Figure 3 for Flamingo's actual architecture.

## How to read the paper

Read Figures 3–4 with Sections 2.1–2.3. Next inspect Table 3, then Table 1, keeping few-shot and fine-tuned rows separate. Skip the dataset documentation and qualitative galleries initially. Compute the gate example by hand and trace which image one text position may directly attend to.

## Common misreadings

Few-shot evaluation does not retrain the model for each task. Freezing does not make the bridge parameter-free. The visual encoder is NFNet, not the CLIP ViT used by LLaVA. Sixty-four resampled tokens are learned summaries, not sixty-four fixed image crops. Interleaved training data matters alongside the architecture.

## ✅ Check yourself (3 questions, answers in italics)

1. Why initialize the gate to zero? *To preserve the pretrained language model's initial behavior.*
2. What changes with more prompt examples? *The context, not the weights.*
3. Can earlier images still affect later text? *Yes, through the language model's self-attention states.*
