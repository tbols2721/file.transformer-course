# Sequence to Sequence Learning with Neural Networks
**Ilya Sutskever, Oriol Vinyals, and Quoc V. Le, 2014** · arXiv 1409.3215 · `paper/01_foundations/sutskever_seq2seq_1409.3215.pdf`
**Read this when you reach:** Chapter 05 (the encoder–decoder framing) · **Difficulty:** 3 · **Time:** ~8 min

## The problem (what was broken before)

Translation maps a sequence of source words to a sequence of target words. Their lengths can differ, and corresponding words need not occupy the same positions. A feed-forward classifier with a fixed collection of inputs and outputs does not directly express this problem. An ordinary RNN that emits one output per input also assumes too much about alignment.

The authors investigate a general trainable mapping between sequences. Their baseline context is statistical machine translation, or SMT: systems assembled from translation and language-model components. They ask whether a neural model can produce translations directly and also improve candidate translations from an existing system.

## The key idea, in plain words

Use one LSTM to read the entire input into a fixed-size representation, then another LSTM to generate the output. The encoder is the network that reads; the decoder is the network that writes. The decoder predicts the next word given that representation and the words already produced.

A surprisingly effective practical choice is to reverse source words while keeping target order unchanged. This places early source words nearer the first target predictions in the combined computation. It changes distances through the recurrent graph, without changing which translation is correct.

## The method, step by step

The paper writes the conditional sequence probability as:
\[
p(y_1,\ldots,y_{T'}\mid x_1,\ldots,x_T)
=\prod_{t=1}^{T'}p(y_t\mid v,y_1,\ldots,y_{t-1}).
\]

- \(x_1,\ldots,x_T\): source tokens and source length \(T\).
- \(y_1,\ldots,y_{T'}\): target tokens and target length \(T'\), including an end marker.
- \(v\): fixed-dimensional representation obtained by the encoder.
- \(p\): learned probability; \(t\): current target position.

First embed each input word into a vector. Run the encoder LSTM over the reversed input. Use the resulting representation to initialize the decoder. At each target step, the decoder state produces vocabulary logits and softmax probabilities. During training, previous correct target words supply the decoder input. This is teacher forcing: the training prefix comes from the example rather than the model's guesses.

The objective maximizes the log probability of correct translations. Taking logs turns the product into a sum, so ordinary token cross-entropy can train the model. At inference the correct target is unknown. Beam search keeps several promising partial translations, expands them, and stops when an end-of-sentence token is produced. A beam is a set of retained candidates, not a guarantee of finding the global maximum.

Illustrative calculation: if a two-word output followed by its end marker has conditional probabilities 0.5, 0.4, and 0.8, its sequence probability is 0.16. Its negative log probability is the sum of three negative logs. Choosing each locally most likely word need not yield the highest-probability full sentence.

```python
state = encoder(list(reversed(source)))
for previous_token, correct_next in target_pairs:
    state, logits = decoder(previous_token, state)
    loss += cross_entropy(logits, correct_next)
```

This is a conceptual sketch, not the complete stacked-cell implementation. In Transformer terms, there is no matrix of source \(K,V\) states available for lookup: the source travels through \(v\). That distinction matters more than the exact width of the LSTM.

## What they showed (numbers)

The paper's main direct-translation result is 34.81 BLEU on WMT14 English–French, versus 33.30 for the phrase-based SMT baseline. BLEU scores overlap between generated text and reference translations; higher is better under a fixed scoring procedure. The 34.81 result uses an ensemble of five deep LSTMs, rather than a single network. Each model has 384 million parameters.

Rescoring the baseline's 1,000-best candidate lists reaches 36.5 BLEU. That experiment depends on SMT candidates and should not be labeled direct neural generation. The key ablation in §3.3 reverses the source: test perplexity falls from 5.8 to 4.7 and decoded BLEU rises from 25.9 to 30.6. The authors acknowledge that they do not have a complete explanation; shortening early dependency paths is their proposed account.

## Why it matters and what came after

[LSTM](hochreiter_lstm_web.md) supplies the recurrent memory mechanism. [Bahdanau](bahdanau_nmt_align_translate_1409.0473.md) allows the decoder to retrieve source annotations rather than depend only on a fixed vector. [GNMT](wu_gnmt_1609.08144.md) develops a deeper production translation system. The [Transformer](attention_is_all_you_need_1706.03762.md) keeps the encoder–decoder probability framing while replacing the sequence-processing layers.

## Where it shows up in this tutorial

[Chapter 5.7](../../tutorial/05_sequences_before_transformers.md#57-sequence-to-sequence-seq2seq-and-its-bottleneck) introduces this framing and the fixed-vector limitation. Chapter 5.4 covers autoregressive generation, meaning generation conditioned on previous outputs. Chapter 21.5 situates the model historically. `code/02_train_reverse_task.py` trains the later Transformer on sequence reversal; its name describes the task, not this paper's source-order preprocessing trick.

## How to read the paper

Start with Figure 1 and §2, then §3.3's reversal experiment. Read direct decoding and rescoring results separately. Inspect the sentence-length plots before accepting a blanket claim that fixed-vector models cannot handle long sentences: this paper reports substantial success. Save the large-model training details for later. Compute one sequence probability by multiplying next-token probabilities and check that summing log probabilities gives the same ranking.

## Common misreadings

The fixed vector is a potential information and optimization bottleneck, not a proof that translation is impossible. Reversing input does not mean generating backward. The headline result is an ensemble result. Finally, this is not self-attention: an LSTM state update and an attention lookup are different operations even when both process sequences.

## ✅ Check yourself (3 questions, answers in italics)

1. Why can output length differ from input length? *The decoder continues until an end marker, independently of source length.*
2. What gets reversed? *Source word order, not target order.*
3. Why distinguish rescoring from direct decoding? *Rescoring relies on candidates generated by another system.*
