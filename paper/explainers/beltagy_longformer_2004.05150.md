# Longformer: The Long-Document Transformer
**Iz Beltagy, Matthew E. Peters, Arman Cohan, 2020** · arXiv 2004.05150 · `paper/05_efficiency_and_systems/beltagy_longformer_2004.05150.pdf`
**Read this when you reach:** Chapter 25 (understand local windows and global tokens) · **Difficulty:** 2/5 · **Time:** ~12 min

## The problem (what was broken before)

A document may contain evidence scattered across many paragraphs. A model limited to a short input either truncates that evidence or processes separate chunks and needs another mechanism to combine them. Full self-attention is expensive because every token compares itself with every token.

Longformer targets long-document tasks, including classification and question answering. It is not only a faster character language model. Its central question is whether a pretrained Transformer can process the whole document with a cheaper attention pattern and then be adapted to several tasks. Pretraining means learning general representations before training on the particular task.

## The key idea, in plain words

Most tokens look at their neighbors. A small set of task-selected global tokens also communicates with the entire document. A global token both reads all positions and is visible to ordinary tokens, creating a route for distant information.

For classification, the special summary token can be global. For question answering, question tokens can be global. This is an architectural choice about which comparisons exist. Unlike FlashAttention, Longformer does not calculate every comparison from full attention and merely rearrange its execution. Locality supplies an assumption about useful connections.

## The method, step by step

Begin with the paper's scaled dot-product attention, but restrict each row to its allowed neighbors:
\[
o_i=\sum_{j\in\mathcal N(i)}
\frac{\exp(q_i^\top k_j/\sqrt{d_k})}
{\sum_{r\in\mathcal N(i)}\exp(q_i^\top k_r/\sqrt{d_k})}\,v_j.
\]

- \(i,j,r\): token positions; \(r\) runs over the denominator's positions.
- \(\mathcal N(i)\): positions token \(i\) may read, including its window and global positions.
- \(q_i,k_j,v_j\): projected query, key, and value vectors.
- \(d_k\): head width; \(o_i\) is the output vector at position \(i\).

For a global query, the neighborhood includes the whole sequence. The paper uses separate local projections \(Q_s,K_s,V_s\) and global projections \(Q_g,K_g,V_g\), initialized with matching pretrained values. The subscripts name the attention type, not additional heads. Those projections let global communication learn a different role from local communication.

With fixed window width and a fixed number of global tokens, the number of attention edges grows linearly with document length:
\[
\text{edges}=O(nw+ng).
\]

- \(n\): document length; \(w\): local window width.
- \(g\): number of global tokens, held fixed in this growth statement.
- \(O\): growth order, suppressing constant factors and duplicate edges.

A **toy document** has six positions. Let position one be global and let each ordinary token read itself and immediate neighbors. Position five can directly read positions four, five, six, and one. It cannot directly read position two. Across layers, information can go from position two to the global representation and then to position five. This requires successive updates; a global token is not an instantaneous read-and-broadcast within one layer.

The authors also experiment with dilation: gaps between selected local neighbors widen the reach without adding the same number of comparisons. Implementation matters: computing a full dense score matrix and masking it afterward would retain much of the unwanted cost.

## What they showed (numbers)

Table 7 compares base-sized models on development sets. WikiHop accuracy increases from RoBERTa's 72.4 to Longformer's 75.0. Hyperpartisan document-classification F1 rises from 87.4 to 94.8. F1 combines precision, the fraction of predicted positives that are correct, with recall, the fraction of actual positives recovered.

Table 10 controls several changes on WikiHop. Its five-epoch Longformer reference scores 73.8; fifteen epochs score 75.0. Removing separate global projections gives 72.2. Removing both those projections and global attention gives 65.5. This combined removal should not be described as a clean global-only ablation.

Table 4 also finds increasing window sizes up the stack better than decreasing them: development bits per character are 1.21 versus 1.24. Lower bits per character mean less prediction uncertainty. These results concern particular training setups, not a guarantee for every document task.

## Why it matters and what came after

[Big Bird](zaheer_bigbird_2007.14062.md) adds random connections and studies expressiveness. [FlashAttention](dao_flashattention_2205.14135.md) can improve execution without removing dense edges. [Mistral 7B](jiang_mistral_7b_2310.06825.md) uses sliding windows in an autoregressive language model.

The later Longformer-Encoder-Decoder variant in this PDF uses sparse encoder attention for summarization. Its decoder still has different costs, so the encoder's linear input scaling should not be applied indiscriminately to every operation.

## Where it shows up in this tutorial

[Chapter 25.5](../../tutorial/25_efficient_attention_and_ssms.md#255-sliding-window-and-sparse-attention) discusses Longformer and implements `WindowedAttention` and `sliding_window_mask` in `code/17_efficient_attention.py`. The tutorial's causal window experiment does not reproduce Longformer's bidirectional encoder, global projections, or pretrained checkpoints.

## How to read the paper

Read Figure 2 and Section 3 first, then Tables 7 and 10. Skip pretrained-model hyperparameter appendices initially. By hand, draw a short window graph, add one global node, and trace which layer first allows a distant token to influence another.

## Common misreadings

A local window does not mean each output only ever depends on that window: depth expands the receptive field, the set of inputs able to influence it. Global attention is task-selected. Sparse edges do not make a dense masked implementation automatically efficient. Longer input capacity still requires appropriate positional embeddings and training.

## ✅ Check yourself (3 questions, answers in italics)

1. What makes global tokens useful? *They provide short communication routes between distant positions.*
2. Why separate global projections? *Global and local attention can learn different transformations.*
3. Is the tutorial window class the full paper model? *No; it demonstrates the local-window component.*
