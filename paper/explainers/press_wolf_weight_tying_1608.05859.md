# Using the Output Embedding to Improve Language Models
**Ofir Press and Lior Wolf, 2016** · arXiv 1608.05859; EACL 2017 · `paper/01_foundations/press_wolf_weight_tying_1608.05859.pdf`
**Read this when you reach:** Chapter 09 (embedding and output matrices); Chapter 19 (sharing weights) · **Difficulty:** 3 · **Time:** ~8 min

## The problem (what was broken before)

A language model usually stores two large vocabulary-related matrices. The input embedding converts a token ID into a vector. The output matrix converts a hidden vector into a score for every possible next token. Both contain a vector associated with each vocabulary entry, but models often train them independently.

With a large vocabulary these matrices use many parameters. The paper asks whether the output vectors are useful word embeddings and whether a single shared matrix can do both jobs. It studies language modeling and translation, where vocabulary projections can dominate the parameter count.

## The key idea, in plain words

Tie the input embedding and output projection weights: make them the same trainable parameter. A token's vector is then used both when reading that token and when scoring it as a possible output. Gradients from both uses accumulate into the same object.

The output embedding is not merely a classifier with arbitrary labels. Its rows contain learned relationships useful for word similarity. The authors analyze how tying changes updates and find that the shared representation evolves more like the untied output embedding than the untied input embedding in their models.

## The method, step by step

The paper names the input matrix \(U\) and output matrix \(V\), and ties them by setting \(U=V\). With row-vector hidden states, the same computation is:
\[
e_t=U_{i_t,:},\qquad z_t=h_tV^\top+b,\qquad p_t=\operatorname{softmax}(z_t).
\]
This is a tutorial-oriented matrix spelling of the paper's shared input/output parameters, with the row orientation made explicit.

- \(U,V\): vocabulary-by-embedding-width input and output matrices, shared when tied.
- \(i_t\): input token ID at position \(t\); \(e_t\): its retrieved embedding.
- \(h_t\): model hidden vector used for next-token prediction.
- \(z_t\): vocabulary logits; \(b\): optional output bias.
- \(p_t\): predicted next-token probabilities; \(\top\): transpose.

First read a token by selecting its row from \(U\). Process it with the neural network. To predict a next token, compare the hidden vector with every row of \(V\) using dot products. During backpropagation, reading and prediction both contribute to the gradient of the shared matrix. This requires compatible embedding and hidden widths, or a deliberate additional projection.

Illustrative example: let the three embedding rows be \((1,0)\), \((0,1)\), and \((1,1)\), with hidden vector \((2,1)\) and zero bias. Output logits are \((2,1,3)\). Reading the third token returns \((1,1)\), while predicting it uses that same row to compute logit 3. These are teaching vectors, not fitted paper embeddings.

```python
# Both modules must refer to the same Parameter object.
output_projection.weight = input_embedding.weight
```

Copying numerical values once is not tying: separately stored tensors would diverge after updates. An optimizer also must avoid treating a shared parameter as two independent parameters. Shared vocabulary is important in translation: three-way tying can link source embedding, target embedding, and target output when IDs refer to a common vocabulary.

In Transformer notation, the embedding width usually equals \(d_{model}\), and the output projects to vocabulary size. The paper's output matrix \(V\) is unrelated to the attention value tensor also called \(V\) in the tutorial. The original Transformer additionally scales input embeddings by \(\sqrt{d_{model}}\); weight sharing and embedding scaling are separate decisions.

## What they showed (numbers)

Table 5 reports Penn Treebank word-level perplexity. The large baseline has 66 million parameters and test perplexity 78.4. Adding weight tying reduces size to 51 million and test perplexity to 74.3. With Bayesian dropout, a dropout variant used by the cited baseline, the untied model gets 75.2 while the tied version gets 73.2. Lower perplexity means the model assigns greater average probability to the observed tokens under that evaluation.

Table 8 shows the translation tradeoff. English–French baseline size is 168 million parameters with test BLEU 33.13; three-way tying uses 80 million and gives 33.46. English–German changes from 165 million and 16.79 to 79 million and 17.15. Decoder-only tying is a useful intermediate ablation: English–German gets 16.54, so not every tying variant improves every score. The strong conclusion is parameter reduction with competitive or improved quality in the tested settings.

## Why it matters and what came after

[BPE](sennrich_bpe_1508.07909.md) supplies a route to shared source–target pieces. The [Transformer](attention_is_all_you_need_1706.03762.md) shares embedding and output weights in §3.4. [Dropout](srivastava_dropout_web.md) provides a complementary regularizer used in some comparisons. Sharing removes degrees of freedom; dropout adds activation noise. Both can affect generalization, but neither mechanism is a substitute for checking held-out performance.

## Where it shows up in this tutorial

[Chapter 7.7](../../tutorial/07_transformer_architecture.md#77-step-5-output-projection-and-softmax-34) explains output projection. Chapter 19 Step 6 implements tying in `code/lab_gpt/my_gpt.py`. `code/transformer.py` assigns its source, target, and generator weights to the same parameter under its sharing configuration. Chapter 9 builds the corresponding modules. Inspect object sharing rather than checking only that initial values match.

## How to read the paper

Read the introduction, gradient-update analysis, and Table 5 first. Then read the translation sharing subsection and Table 8. Save the several word-similarity benchmark tables until you understand the two matrix roles. By hand, calculate the logits for the tiny matrix above and count how many weights are saved by sharing rather than storing a second vocabulary matrix.

## Common misreadings

Tying does not mean every token gets the same vector. It does not tie attention keys and values. Similar input/output values at initialization do not imply a shared parameter. Finally, three-way translation tying requires aligned vocabulary identities; equal vocabulary sizes alone are insufficient.

## ✅ Check yourself (3 questions, answers in italics)

1. What is shared? *The trainable matrix used for token lookup and output scoring.*
2. Why do two uses give one gradient update? *Their gradient contributions accumulate into the same parameter.*
3. Is copying a matrix once enough? *No; the modules must continue sharing the parameter.*
