# Robust Speech Recognition via Large-Scale Weak Supervision
**Alec Radford, Jong Wook Kim, Tao Xu, Greg Brockman, Christine McLeavey, Ilya Sutskever, 2022** · arXiv 2212.04356 · `paper/07_multimodal/radford_whisper_2212.04356.pdf`
**Read this when you reach:** Chapter 12 (audio Transformers), then Chapter 26 (spectrograms and encoder–decoder shapes) · **Difficulty:** 3/5 · **Time:** ~10 min

## The problem (what was broken before)

A speech recognizer turns recorded sound into text. Some systems perform very well on the dataset they were trained for but become unreliable with different microphones, speakers, or background noise. This is **distribution shift**: the new inputs differ from the training or benchmark inputs.

Pretraining an audio encoder without labels can produce useful features, but a decoder still needs training to turn those features into words. Requiring dataset-specific fine-tuning makes an otherwise capable system harder to use. Whisper investigates training the whole recognizer on varied audio–text pairs so it works on new datasets directly.

## The key idea, in plain words

Keep a conventional Transformer encoder–decoder and broaden the supervision. **Weak supervision** here means using large amounts of imperfect audio–transcript data collected from the web rather than only carefully curated benchmark labels.

The encoder reads a compact representation of sound. The decoder generates text and special task tokens. Transcription, translation into English, and other speech-related tasks share the same model. The paper's central contribution is the scale and diversity of this training setup, not a new attention equation.

## The method, step by step

1. Resample audio to 16,000 samples per second. A sample is one waveform measurement.
2. Convert the waveform to an 80-channel log-magnitude **Mel spectrogram**. A spectrogram records frequency content over time; the Mel scale groups frequencies in a way motivated by human hearing. Log magnitude compresses the range of signal strengths.
3. Section 2.2 uses 25-millisecond analysis windows separated by 10 milliseconds. Two convolution layers process these frames; the second has stride two, meaning it advances two input positions per output position.
4. Add sinusoidal position embeddings and run the Transformer encoder. The decoder uses masked self-attention over previous output tokens and cross-attention to encoded audio.
5. Specify the task with special tokens: language, transcribe versus translate, and timestamp settings. Train next-token predictions for the prescribed output sequence.

The familiar attention equation remains:

\[
\operatorname{Attention}(Q,K,V)=
\operatorname{softmax}(QK^T/\sqrt{d_k})V.
\]

- \(Q\): decoder queries in a cross-attention layer.
- \(K,V\): keys and values projected from encoder audio features.
- \(d_k\): query/key width per attention head.
- Softmax assigns weights across available audio positions for each query.

Within encoder self-attention, all three matrices instead come from audio features. The encoder width is the tutorial's \(d_{model}\); multiple heads divide the attention work. This equation explains the connection to your existing code, rather than presenting a new Whisper-specific formula.

The training objective can be expressed as the usual conditional language-model loss:

\[
\mathcal L=-\sum_{i=1}^{L}\log p_\theta(y_i\mid y_{<i},X).
\]

- \(X\): the input audio representation.
- \(y_i\): output token at position \(i\), including supervised task and timestamp tokens as applicable.
- \(y_{<i}\): earlier output tokens; \(L\): output length.
- \(\theta\): trainable model parameters; \(p_\theta\): predicted token probability.

This is an explanatory restatement of standard autoregressive training: **autoregressive** means predicting the next item from previous items. The decoder receives correct previous tokens during training, but uses its own generated tokens during inference.

For a hand shape calculation derived from Section 2.2, a 30-second segment at a 10-millisecond frame spacing has approximately 3,000 frames; the stride-two stem gives approximately 1,500 encoder positions. Exact boundary counts depend on padding. This is far shorter than attending directly over waveform samples. Cross-attention scores have an output-token axis and an audio-position axis; they need not form a square matrix.

## What they showed (numbers)

**Word error rate**, WER, counts substitutions, deletions, and insertions relative to the reference word count. Lower is better. It can exceed 100% when insertions are numerous. Table 2 compares zero-shot Whisper Large V2 against the supervised LibriSpeech model identified as “Large (no LM)” in the paper's robustness comparison.

| Dataset | Large (no LM) WER | Whisper Large V2 WER |
|---|---:|---:|
| LibriSpeech Clean | 2.7% | 2.7% |
| Common Voice | 29.9% | 9.0% |
| CHiME6 | 65.8% | 25.5% |
| Average | 29.3% | 12.8% |

The important observation is equal clean-benchmark performance with different robustness elsewhere. Scores use the authors' text normalizer, which standardizes textual differences before scoring. These are not raw transcript-string comparisons.

The dataset-size ablation in Table 6 gives average English WER of 30.5 at 3,405 hours, 10.9 at 54,486 hours, and 9.9 at 681,070 hours. Improvements continue but become smaller. That table's task averages differ from Table 2's average, so do not mix the columns. The abstract rounds training size to 680,000 hours. Large V2 also changes training duration and regularization; its improvements cannot be attributed to one architectural change.

## Why it matters and what came after

Whisper makes the original [Transformer](https://arxiv.org/pdf/1706.03762) encoder–decoder relevant to speech with a new input representation. [CLIP](radford_clip_2103.00020.md) provides a parallel lesson about varied web supervision and transfer. [T5](raffel_t5_1910.10683.md) offers another way to express multiple tasks through a common output format. (my inference) These papers make data and task formatting as important to study as attention blocks.

## Where it shows up in this tutorial

Chapter 12.13 introduces Whisper. Chapter 26.9 explains its spectrogram and task-token pipeline. In `code/18_vision_transformer.py`, `log_mel_spectrogram`, `AudioEncoderStem`, and `WhisperShaped` demonstrate those shapes using synthetic audio. This is an architecture demonstration, not a trained speech recognizer or a reproduction of the WER table.

## How to read the paper

Read Sections 2.2–2.3 and Table 1 first. Then study Figure 2 and Table 2 for the robustness argument, followed by Table 6 for data scaling. Skip language-by-language appendix tables initially. Compute the frame-count reduction by hand and sketch which matrices provide queries, keys, and values during decoding.

## Common misreadings

Whisper does not turn every raw audio sample into a token. Weak supervision still uses transcripts as targets. Zero-shot here means no adaptation on the target benchmark, not no training. It is not equally accurate across languages; training coverage and resulting errors vary. The updated PDF includes Large V2, which should be named when its numbers are quoted.

## ✅ Check yourself (3 questions, answers in italics)

1. What does the encoder read? *Features derived from a log-Mel spectrogram through convolution layers.*
2. Where do cross-attention keys come from? *Encoded audio positions.*
3. Why compare matched LibriSpeech scores? *To expose robustness differences that the clean benchmark alone hides.*
