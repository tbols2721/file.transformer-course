# Big Bird: Transformers for Longer Sequences
**Manzil Zaheer, Guru Guruganesh, Avinava Dubey, Joshua Ainslie, Chris Alberti, Santiago Ontanon, Philip Pham, Anirudh Ravula, Qifan Wang, Li Yang, Amr Ahmed, 2020** · arXiv 2007.14062 · `paper/05_efficiency_and_systems/zaheer_bigbird_2007.14062.pdf`
**Read this when you reach:** Chapter 25 (extend local attention with random and global connections) · **Difficulty:** 4/5 · **Time:** ~12 min

## The problem (what was broken before)

Full attention gives every token a direct route to every other token, but its storage and compute grow quadratically with length. Removing connections saves resources, yet may also remove the model's ability to combine distant evidence.

Big Bird asks two questions together. Does a sparse pattern work on long-document tasks? Does it retain useful theoretical expressive power? Expressive power means which functions an architecture can represent in principle, rather than how easily optimization learns them. Keeping these questions separate is essential: a mathematical existence proof is not a benchmark result.

## The key idea, in plain words

Combine three kinds of attention connections: local neighbors, randomly selected distant positions, and global tokens that communicate with the whole sequence. Local edges preserve nearby structure. Random edges add distant routes. Global tokens act as shared hubs.

Think of a document as a graph: tokens are nodes, and permitted attention comparisons are directed edges. A window-only graph may require many layers to pass information across a long document. Shortcuts improve connectivity while using far fewer edges than the complete graph. The paper also organizes connections into blocks to make the sparse pattern practical on accelerators.

## The method, step by step

Use ordinary scaled dot-product attention within a permitted neighborhood:
\[
\mathcal N(i)=\mathcal W(i)\cup\mathcal R(i)\cup\mathcal G,\qquad
o_i=\sum_{j\in\mathcal N(i)}
\operatorname{softmax}_{j\in\mathcal N(i)}
(q_i^\top k_j/\sqrt{d_k})\,v_j.
\]

- \(i,j\): token indices.
- \(\mathcal W(i)\): local window; \(\mathcal R(i)\): random neighbors.
- \(\mathcal G\): global token positions.
- \(q_i,k_j,v_j\): query, key, value vectors; \(d_k\): query/key width.
- \(o_i\): output at position \(i\); softmax normalizes over the allowed keys only.

Global-query rows can read all positions. For fixed window width, random-neighbor count, and global-token count, the paper's graph has linear edge growth:
\[
\text{edges}=O(n(w+r+g)).
\]

- \(n\): sequence length.
- \(w,r,g\): window, random, and global connection counts, independent of \(n\) in this claim.
- \(O\): asymptotic growth, ignoring constants and overlap among the sets.

A **toy graph** has eight tokens. Suppose token four reads local positions three, four, five; random position seven; and global position one. It computes only the softmax over that union. If all five permitted scores are equal, each receives one-fifth of the probability. Dense attention would normalize over eight positions, so even equal-score outputs generally differ. This is a changed attention function, not just a different storage layout.

The theoretical analysis identifies a role for a constant number of global tokens. A universal approximator can approximate functions in a specified class under stated assumptions. Turing completeness means the architecture can simulate a general computation under the theorem's idealized setup. Neither statement says a finite trained checkpoint remembers arbitrary documents perfectly. Section 3 also establishes limitations of sparsity; read its assumptions alongside its positive results.

## What they showed (numbers)

Table 2 compares base models on question-answering development sets. Big Bird-ITC gets WikiHop accuracy 75.9 versus Longformer 75.0 and RoBERTa 72.4. HotpotQA joint F1 is 67.7 versus 64.4 and 63.5. ITC uses global tokens inside the existing sequence; ETC adds global tokens outside it.

Table 3's test results give Big Bird-ETC TriviaQA Full F1 of 84.5 versus Longformer 77.3, and WikiHop accuracy 82.3 versus 81.9. These test comparisons are reported from leaderboards and are not all controlled same-training comparisons.

The important component check is Table 1 at sequence length 512. Random plus window attention gets SQuAD 85.1, compared with BERT-base 88.5; random alone gets 83.0 and window alone 76.4. Those components alone do not close the gap. The surrounding discussion motivates global tokens rather than pretending locality plus randomness automatically reproduces dense BERT.

## Why it matters and what came after

[Longformer](beltagy_longformer_2004.05150.md) supplies the local/global comparison. [Linear attention](katharopoulos_linear_attention_2006.16236.md) saves cost by changing similarity rather than deleting selected edges. [S4](gu_s4_2111.00396.md) offers another long-sequence route through a recurrent state.

These papers make different bets about how information should move. Comparing them requires checking both sequence cost and the kind of task: classification, exact retrieval, and generation are not interchangeable workloads.

## Where it shows up in this tutorial

[Chapter 25.5](../../tutorial/25_efficient_attention_and_ssms.md#255-sliding-window-and-sparse-attention) names BigBird. `sliding_window_mask` and `receptive_field` in `code/17_efficient_attention.py` demonstrate the local graph only. They do not implement the paper's complete random/global block-sparse pattern. Chapters 12 and 21 provide earlier architectural context.

## How to read the paper

Read Figure 1 and Section 2, then Tables 1–3. Read the theorem statements next, leaving proofs in the appendix for a later pass. Compute a neighborhood union by hand and trace a distant communication path through a global token. Check whether it takes more than one layer.

## Common misreadings

Theoretical expressiveness is not a guarantee of learned accuracy. “Linear” assumes the per-token connection counts stay fixed. Random edges are additional connections, not random attention weights. A dense tensor with most scores masked can still consume quadratic storage.

## ✅ Check yourself (3 questions, answers in italics)

1. Which three connection types are combined? *Window, random, and global.*
2. Why can equal-score sparse and dense outputs differ? *They normalize over different key sets.*
3. What does a universality theorem establish? *Representability under its assumptions, not training success.*
