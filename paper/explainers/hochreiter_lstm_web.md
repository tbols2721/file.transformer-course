# Long Short-Term Memory
**Sepp Hochreiter and Jürgen Schmidhuber, 1997** · Neural Computation · `paper/01_foundations/hochreiter_lstm_web.pdf`
**Read this when you reach:** Chapter 05 (why sequence models need memory) · **Difficulty:** 4 · **Time:** ~8 min

## The problem (what was broken before)

A recurrent neural network, or RNN, carries a hidden state from one time step to the next. That state can summarize earlier inputs. But having a place to store information does not mean the network can learn what to store. During backpropagation through time, the training signal passes through repeated derivatives. Products of small derivatives shrink; products of large derivatives grow. These are the vanishing and exploding gradient problems.

The paper asks how a network can learn a dependency when the useful input and its training signal are far apart. Its experiments use artificial sequences, so we can isolate memory from language knowledge. This is a paper about learning long delays, not a translation system or a language benchmark.

## The key idea, in plain words

Give the network a memory cell with an additive internal state. A learned input gate controls writing; a learned output gate controls reading. A gate is a number between zero and one that multiplies another signal. Closing the input gate protects stored information from irrelevant later inputs.

The internal self-connection has fixed weight one. The authors call this the constant error carousel: a route through which the internal-state derivative can remain unchanged. The name describes a specific gradient path, not a guarantee that every gradient in the entire network behaves well.

## The method, step by step

The original paper's cell is:
\[
s_{c_j}(t)=s_{c_j}(t-1)+y_{in_j}(t)g(net_{c_j}(t)),\qquad
 y_{c_j}(t)=y_{out_j}(t)h(s_{c_j}(t)).
\]

- \(j\): memory-cell index; \(t\): time step.
- \(s_{c_j}\): internal stored state; \(y_{c_j}\): exposed cell output.
- \(y_{in_j}\), \(y_{out_j}\): input and output gate activations.
- \(net_{c_j}\): weighted input to the cell's candidate update.
- \(g\): function that squashes the candidate input; \(h\): function that scales the stored state for output.

First compute gate activations from weighted inputs. Then compute the candidate content, multiply it by the input gate, and add it to memory. Finally expose a gated transformation of memory. The nonlinear functions are part of the cell design; the unit self-connection concerns the internal accumulation.

Illustrative arithmetic, not a reported experiment: let old state be 0.4, input gate 0.5, and squashed candidate 0.2. The new state is 0.5. If the next input gate is zero, the state stays 0.5 regardless of that step's candidate. Holding other paths fixed, the direct derivative of new state with respect to old state is one.

```python
state = state + input_gate * candidate
output = output_gate * squash(state)
```

Modern LSTMs usually multiply the previous state by a forget gate. That gate is a later addition, absent from these original equations. Tutorial notation \(h_t\) generally names the exposed hidden representation; it should not be confused with this paper's function \(h\). There are no Transformer queries, keys, or values here.

## What they showed (numbers)

Table 1 tests an embedded Reber grammar, an artificial grammar with dependencies. One LSTM configuration with three blocks of two cells, learning rate 0.5, succeeds in 100% of trials and needs 8,440 sequence presentations on average. The recurrent cascade-correlation comparator succeeds in 50% and needs 182,000 presentations among successful trials. Several baseline figures come from earlier papers, so these are not all reruns under one identical implementation.

Table 2 gives a clearer long-delay comparison. At a 100-step delay, LSTM succeeds in 100% of trials after 5,040 presentations on average; the sequence chunker succeeds in 33% after 32,400. Backpropagation through time and real-time recurrent learning have no successful trials in the listed setting. The abstract also reports successful learning across delays exceeding 1,000 steps. These controlled tasks support the memory mechanism; they do not establish universal superiority on real language.

## Why it matters and what came after

[Seq2seq](sutskever_seq2seq_1409.3215.md) uses deep LSTMs to encode and decode translations. [Bahdanau attention](bahdanau_nmt_align_translate_1409.0473.md) adds access to source states, addressing a different bottleneck. The [Transformer](attention_is_all_you_need_1706.03762.md) replaces recurrent sequence processing with attention. LSTM improved learning through long sequences; attention later changed how information could be retrieved and how training could be parallelized.

## Where it shows up in this tutorial

[Chapter 5.6](../../tutorial/05_sequences_before_transformers.md#56-lstms-and-grus-rnns-with-gates) introduces gated RNNs; §5.7 explains encoder–decoder models. Chapter 21.5 discusses the recurrent predecessors of the Transformer. There is no original-1997 LSTM implementation in the tutorial's Transformer code. `code/transformer.py` is the later attention-based model, useful for comparing the absence of a recurrent state update.

## How to read the paper

Read the abstract, §3's gradient problem, §4's cell definition, and Figure 1. Then read Table 2 before the larger collection of tasks in §5. Save the detailed training derivatives in the appendix for a second pass. By hand, make several updates with the input gate closed and differentiate the direct internal-state path. Then ask what changes when an output gate closes: storage and visible output are different quantities.

## Common misreadings

“Long short-term” distinguishes activations that remember inputs from weights that learn across examples. It does not mean two separate sequence buffers. The original architecture is not identical to today's library LSTM. Nor does LSTM eliminate sequential processing: the next recurrent state still depends on the previous one. Its experiments measure learnability, not the parallel training throughput emphasized by the Transformer.

## ✅ Check yourself (3 questions, answers in italics)

1. What happens to memory when the input gate closes? *The candidate contributes nothing, so the direct stored state is retained.*
2. Does closing the output gate erase memory? *No; it hides the state from the output.*
3. Is the usual modern forget gate in these equations? *No; it belongs to a later LSTM variant.*
