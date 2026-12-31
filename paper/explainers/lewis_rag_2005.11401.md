# Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks
**Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, Douwe Kiela, 2020** · arXiv 2005.11401 · `paper/04_post_training_and_reasoning/lewis_rag_2005.11401.pdf`
**Read this when you reach:** Chapter 24 (adding external knowledge to generation) · **Difficulty:** 3/5 · **Time:** ~13 min

## The problem (what was broken before)

A language model stores knowledge indirectly in its learned weights. Updating one fact usually requires changing training data or weights, and it is difficult to identify which source supported an answer. A model can also produce fluent but unsupported statements.

A retrieval system instead looks up passages in an external collection. Earlier systems often extract an answer span from a passage. That can work for short factual questions, but it does not naturally produce a synthesized answer or combine stored knowledge with retrieved context.

The authors seek a trainable combination: retrieve useful passages, then generate an answer conditioned on them. NLP means natural language processing, the collection of tasks involving human language.

## The key idea, in plain words

Combine two memories. Parametric memory is knowledge in model parameters. Non-parametric memory is a searchable collection of passage representations and their text. A retriever selects likely helpful passages; a generator predicts the answer using each passage.

The original RAG paper is more specific than the modern habit of calling any “search, then prompt” system RAG. Its objective sums over alternative retrieved passages, and training adjusts the query encoder together with the generator.

## The method, step by step

Build an index of Wikipedia passages using a document encoder, a model mapping passage text to a vector. Encode the input with a query encoder. Retrieve passages whose vectors have large dot products with the query vector. This is dense retrieval: similarity uses learned vectors rather than word overlap alone.

The retriever assigns probabilities to selected passages. Concatenate each passage with the input and feed it to BART, a pretrained encoder–decoder Transformer. The generator then assigns answer probabilities. BART's encoder reads the supplied text and its decoder generates the answer.

The two central formulations are:

\[
p_{\rm RAG\text{-}Sequence}(y\mid x)\approx
\sum_{z\in\operatorname{top}k}p_\eta(z\mid x)
\prod_{i=1}^{N}p_\theta(y_i\mid x,z,y_{1:i-1}),
\]
\[
p_{\rm RAG\text{-}Token}(y\mid x)\approx
\prod_{i=1}^{N}\sum_{z\in\operatorname{top}k}p_\eta(z\mid x)
 p_\theta(y_i\mid x,z,y_{1:i-1}).
\]

- \(x\): input, such as a question; \(y\): output answer.
- \(y_i\): output token at position \(i\); \(N\): number of output tokens.
- \(y_{1:i-1}\): already generated output tokens.
- \(z\): candidate retrieved passage.
- \(\operatorname{top}k\): highest-scoring retrieved passages, approximating a sum over the full collection.
- \(p_\eta\): retriever probability, with query-encoder parameters \(\eta\).
- \(p_\theta\): generator's token probability, with weights \(\theta\).
- \(\sum\): add alternatives; \(\prod\): multiply successive token probabilities.
- \(\approx\): approximation because only selected passages are considered.

In Sequence, one passage explains a complete answer, but the model sums over which passage that was. In Token, each token's probability is a mixture over passages. This does not mean issuing a new search query for every token; the same retrieved candidate set can support changing token-level contributions.

For an illustrative two-passage, two-token example, passage weights are 0.6 and 0.4. Token probabilities under passage A are 0.5 and 0.2; under B they are 0.1 and 0.8, each evaluated at the same output prefix. Sequence probability is \(0.6(0.5)(0.2)+0.4(0.1)(0.8)=0.092\). Token probability is \((0.6(0.5)+0.4(0.1))(0.6(0.2)+0.4(0.8))=0.1496\). Moving the sum inside the product changes the model.

Train by minimizing negative log probability of the known answer. The passage choice is latent, meaning not explicitly supplied as a training label. The paper freezes the document encoder and index, while training the query encoder and generator. Thus the discrete search itself is not an ordinary fully differentiable matrix operation over the whole corpus.

The query vector is distinct from an attention query matrix \(Q\). Retrieval finds external text; the Transformer's internal \(Q,K,V\) then process the selected text.

## What they showed (numbers)

Table 1 reports open-domain question answering, meaning the system must find supporting information itself. NQ is Natural Questions; WQ is WebQuestions; CT is CuratedTrec. Scores are exact-match percentages, comparing the normalized answer with a reference.

| Model | NQ | WQ | CT |
|---|---:|---:|---:|
| T5-11B, closed book | 34.5 | 37.4 | — |
| DPR | 41.5 | 41.1 | 50.6 |
| RAG-Token | 44.1 | 45.5 | 50.0 |
| RAG-Sequence | 44.5 | 45.2 | 52.2 |

DPR is the dense retrieval comparison system; closed book means no retrieval. RAG does not win every dataset–variant comparison.

Table 6 gives a useful retrieval ablation on development data: RAG-Sequence's NQ score is **44.0**, versus **41.2** with its retriever frozen and **31.8** using BM25, a word-overlap retrieval method. These development scores differ from Table 1's test scores. On FEVER claim classification, BM25 is stronger, so learned dense retrieval is not always best.

The index-swapping experiment also matters: world-leader answer accuracy changes when the Wikipedia snapshot changes, without retraining the generator. This supports updateable external memory; it does not guarantee every replaced fact will be used correctly.

## Why it matters and what came after

[ReAct](yao_react_2210.03629.md) lets a model choose further searches after observations. [Toolformer](schick_toolformer_2302.04761.md) learns explicit call behavior. [T5](raffel_t5_1910.10683.md) supplies the text-to-text comparison context. [BERT](devlin_bert_1810.04805.md) supplies the encoder family underlying the retriever.

RAG offers a route to inspectable and replaceable information. Whether a generated answer faithfully uses a retrieved passage remains an evaluation question.

## Where it shows up in this tutorial

No dedicated named RAG citation or implementation appears in the targeted search. It belongs after [Chapter 24](../../tutorial/24_post_training.md), as a complementary way to improve answers using external information. `code/transformer.py` provides an encoder–decoder architecture to relate to the generator, but no dense passage index or RAG marginal-likelihood implementation.

## How to read the paper

Read Figure 1, Section 2.1, Section 2.4, Tables 1 and 6, and Section 6. Leave approximate decoding and index-engineering details until later. Compute the two-passage example and explain why Sequence and Token disagree. That calculation is the core distinction.

## Common misreadings

The original RAG is not merely concatenating one search result into a prompt. Retrieved text does not guarantee factual accuracy. Token-level marginalization does not require fresh retrieval at every step. The document encoder is frozen in the reported training setup.

## ✅ Check yourself (3 questions, answers in italics)

1. What makes the passage latent? *Training supplies the answer but does not label the passage that must explain it.*
2. Where is the sum in RAG-Token? *Inside the product over output tokens.*
3. What can change without generator retraining? *The external passage index and its stored knowledge.*
