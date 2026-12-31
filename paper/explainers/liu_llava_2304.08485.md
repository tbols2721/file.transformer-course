# Visual Instruction Tuning
**Haotian Liu, Chunyuan Li, Qingyang Wu, Yong Jae Lee, 2023** · arXiv 2304.08485 · `paper/07_multimodal/liu_llava_2304.08485.pdf`
**Read this when you reach:** Chapter 12 (multimodal assistants), then Chapter 26 (building a vision–language connector) · **Difficulty:** 3/5 · **Time:** ~10 min

## The problem (what was broken before)

An image encoder can produce useful visual features. A language model can answer questions in text. But the language model has not learned what the image encoder's vectors mean. Even after connecting them, caption prediction alone does not necessarily teach the assistant to follow varied visual instructions.

**Instruction tuning** means training on requests paired with desired responses. LLaVA asks whether machine-generated instruction data can teach a model to discuss images, explain details, and answer questions using a simple architecture. The paper develops both a connector and a way to create that data.

## The key idea, in plain words

Use a pretrained CLIP image encoder, a linear projection, and a pretrained language model called Vicuna. The projection turns image-patch features into vectors with the language model's input width. Put those vectors beside text embeddings and train the model to generate the assistant's answers.

For training data, give a text-only GPT-4 captions and object bounding boxes—rectangles describing object locations—and ask it to write visual conversations, detailed descriptions, and reasoning questions. GPT-4 does not inspect the image in this generation pipeline. The resulting assistant is called LLaVA, Large Language and Vision Assistant.

## The method, step by step

1. Section 3 builds instruction examples from textual image descriptions and object-location information. The three response styles aim to teach more than brief captioning.
2. Encode the actual training image using CLIP ViT-L/14. Retain a sequence of spatial features rather than only one pooled image vector.
3. Project the features into the language model's embedding space. **Embedding space** here means vectors of the width expected at the model input, not a guarantee that every projected feature equals a known word.
4. In feature alignment, freeze the image encoder and language model and train only the projection on image–caption pairs.
5. In visual instruction tuning, keep the image encoder frozen but update the projection and language model. Train on assistant-answer tokens in conversations. The user requests and image provide context.

Equation (1) gives the connector:

\[
Z_v=g(X_v),\qquad H_v=W\cdot Z_v.
\]

- \(X_v\): input image.
- \(g\): pretrained visual encoder.
- \(Z_v\): visual feature sequence.
- \(W\): trainable projection matrix.
- \(H_v\): projected visual tokens, with the language model's input width.

The paper writes a feature as a column vector. With a row-per-token tensor in Python, the same map uses the transposed weight. Mapping to the tutorial: projected width is \(d_{model}\); these tokens enter the usual layers that form \(Q,K,V\). No new visual cross-attention block is inserted into the language model.

For a constructed numeric example, let one visual feature be \(z=[1,2]^T\), and let the projector be

\[
W=\begin{bmatrix}1&0\\0&1\\1&1\\1&-1\end{bmatrix}.
\]

Then \(Wz=[1,2,3,-1]^T\): a feature of width two becomes a language input of width four. A learned projector performs the same kind of multiplication with larger matrices. This is a shape example, not a trained semantic translation.

```python
# PyTorch-shaped sketch; Linear handles row-per-token features.
with no_grad():
    visual = vision_encoder(image)
prefix = projector(visual)
inputs = concatenate([prefix, text_embeddings], dim=1)
logits = language_model(inputs_embeds=inputs)
loss = cross_entropy(logits[answer_positions], answer_targets)
```

Section 4.2 uses ordinary autoregressive answer likelihood: multiply the probabilities of answer tokens conditioned on the image, instructions, and earlier tokens. Taking negative logs gives the familiar sum of cross-entropies. The loss mask matters: **masking the loss** excludes context positions from supervision while retaining them as inputs. Causal attention still permits each answer token to use preceding image and text tokens.

This does not force a patch feature to become a discrete word token. The model consumes a continuous vector. Likewise, freezing the language model during alignment still allows gradients to pass through its computations back to the projector.

## What they showed (numbers)

The headline visual-chat number is a **relative score**, not ordinary accuracy. In Table 4, text-only GPT-4 both supplies reference answers using image descriptions and judges answer quality. LLaVA receives an overall 85.1 relative score on the synthetic COCO benchmark. Without instruction tuning the score is 21.5; conversation-only training yields 73.8. This ablation supports using varied instruction types.

Table 5 compares assistants on LLaVA-Bench In-the-Wild. LLaVA scores 67.3 ± 2.0, BLIP-2 scores 38.1 ± 1.0, and OpenFlamingo scores 19.1 ± 0.4. These are judged relative scores under that protocol; they should not be compared as if they were percentages of questions correctly answered.

ScienceQA has a different evaluation: selecting correct answers. Table 7 reports:

| Method | ScienceQA average accuracy |
|---|---:|
| MM-CoT Large | 91.68% |
| LLaVA | 90.92% |
| LLaVA + text-only GPT-4, judge ensemble | 92.53% |

An **ensemble** combines multiple models' outputs. The 92.53% headline belongs to the combined judge system, not standalone LLaVA. The ScienceQA model is task-fine-tuned; its result is not the general-chat model's zero-shot score. These distinctions change what the experiment establishes.

## Why it matters and what came after

LLaVA makes the architecture easy to inspect while showing that instruction data changes visual behavior. [CLIP](radford_clip_2103.00020.md) explains the visual features. [Flamingo](alayrac_flamingo_2204.14198.md) is the alternative of resampling and inserted cross-attention. [LLaVA-1.5](liu_llava_1_5_2310.03744.md) then tests a nonlinear connector, richer task data, and higher image resolution. The papers distinguish architectural complexity from the effects of data and training.

## Where it shows up in this tutorial

Chapter 12.13 introduces the beyond-text family. Chapter 26.10, “Multimodal LLMs: a vision-language model in miniature,” implements a related frozen-vision-to-GPT path. In `code/18_vision_transformer.py`, `MiniVLM`, `gpt_forward_with_prefix`, and `train_vlm` demonstrate a projector and staged training. The toy uses handwritten digits and the Chapter 19 GPT, not CLIP, Vicuna, or the paper's instruction corpus.

## How to read the paper

Read Figure 1 and Sections 3–4 first. Inspect Table 2's answer-only supervision, then Table 4's instruction-data ablation. Read Table 7 only after identifying the ensemble rows. Skip long qualitative conversations and prompt appendices initially. Compute the tiny projector multiplication and draw the sequence positions that contribute to loss.

## Common misreadings

The data-generating GPT-4 is text-only in this work. The projector does not output vocabulary IDs. Updating the language model in stage two differs from Flamingo's frozen-language-model recipe. Neither 85.1 nor 92.53 describes one universal visual accuracy; they use different datasets, metrics, and model configurations.

## ✅ Check yourself (3 questions, answers in italics)

1. What is trainable during feature alignment? *Only the projection.*
2. Which conversation positions receive answer supervision? *Assistant-answer positions, including their stopping behavior.*
3. Who achieves the 92.53% headline? *LLaVA combined with text-only GPT-4 in the judge ensemble.*
