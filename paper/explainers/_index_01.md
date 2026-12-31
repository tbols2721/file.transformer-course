# Foundations: a reading path

Start with prediction and memory, follow the encoder–decoder and attention sequence, then study tokenization and the training ingredients. Compare GNMT and ConvS2S, learn how to interpret BLEU, and finish by assembling the Transformer; the chapter column tells you where to return to each paper in the tutorial.

| file | explainer | one-line hook | difficulty | read at chapter |
|---|---|---|---|---|
| [shannon_entropy_printed_english_web.pdf](https://www.princeton.edu/~wbialek/rome/refs/shannon_51.pdf) | [explainer](shannon_entropy_printed_english_web.md) | Connect next-symbol prediction to information and compression. | 4 | 16 |
| [hochreiter_lstm_web.pdf](https://people.idsia.ch/~juergen/lstm1997-2024head.pdf) | [explainer](hochreiter_lstm_web.md) | Learn why storing a state is easier than learning long-term memory. | 4 | 05 |
| [sutskever_seq2seq_1409.3215.pdf](https://arxiv.org/pdf/1409.3215) | [explainer](sutskever_seq2seq_1409.3215.md) | Understand the probability model that the Transformer kept. | 3 | 05 |
| [bahdanau_nmt_align_translate_1409.0473.pdf](https://arxiv.org/pdf/1409.0473) | [explainer](bahdanau_nmt_align_translate_1409.0473.md) | See how a decoder learns to retrieve source information. | 3 | 05 |
| [luong_effective_attention_1508.04025.pdf](https://arxiv.org/pdf/1508.04025) | [explainer](luong_effective_attention_1508.04025.md) | Compare attention scorers and learn what local retrieval means. | 3 | 05 |
| [sennrich_bpe_1508.07909.pdf](https://arxiv.org/pdf/1508.07909) | [explainer](sennrich_bpe_1508.07909.md) | Turn unknown words into learnable sequences of pieces. | 2 | 05, 14 |
| [kudo_subword_regularization_1804.10959.pdf](https://arxiv.org/pdf/1804.10959) | [explainer](kudo_subword_regularization_1804.10959.md) | Use token-boundary uncertainty as training data augmentation. | 3 | 14, 16 |
| [kudo_richardson_sentencepiece_1808.06226.pdf](https://arxiv.org/pdf/1808.06226) | [explainer](kudo_richardson_sentencepiece_1808.06226.md) | Make tokenization a saved, reproducible part of the model. | 2 | 14, 23 |
| [glorot_bengio_init_web.pdf](https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf) | [explainer](glorot_bengio_init_web.md) | Choose random weight scale from the layer widths. | 3 | 09, 18 |
| [he_kaiming_init_1502.01852.pdf](https://arxiv.org/pdf/1502.01852) | [explainer](he_kaiming_init_1502.01852.md) | Account for the signal removed by ReLU. | 3 | 18 |
| [he_resnet_1512.03385.pdf](https://arxiv.org/pdf/1512.03385) | [explainer](he_resnet_1512.03385.md) | Learn a change to the representation while keeping a shortcut. | 3 | 07 |
| [ba_layer_normalization_1607.06450.pdf](https://arxiv.org/pdf/1607.06450) | [explainer](ba_layer_normalization_1607.06450.md) | Normalize one token across its features, independently of the batch. | 3 | 07 |
| [srivastava_dropout_web.pdf](https://jmlr.org/papers/volume15/srivastava14a/srivastava14a.pdf) | [explainer](srivastava_dropout_web.md) | Train features to remain useful when other activations disappear. | 2 | 07, 09 |
| [kingma_adam_1412.6980.pdf](https://arxiv.org/pdf/1412.6980) | [explainer](kingma_adam_1412.6980.md) | Track direction and scale separately, then correct startup bias. | 3 | 10, 18 |
| [szegedy_inception_v3_label_smoothing_1512.00567.pdf](https://arxiv.org/pdf/1512.00567) | [explainer](szegedy_inception_v3_label_smoothing_1512.00567.md) | Train against a less certain target distribution. | 3 | 10, 07 |
| [press_wolf_weight_tying_1608.05859.pdf](https://arxiv.org/pdf/1608.05859) | [explainer](press_wolf_weight_tying_1608.05859.md) | Use one vocabulary matrix for both reading and prediction. | 3 | 09, 19 |
| [wu_gnmt_1609.08144.pdf](https://arxiv.org/pdf/1609.08144) | [explainer](wu_gnmt_1609.08144.md) | See the full recurrent translation recipe and its length penalty. | 4 | 07, 21 |
| [gehring_convs2s_1705.03122.pdf](https://arxiv.org/pdf/1705.03122) | [explainer](gehring_convs2s_1705.03122.md) | Replace recurrent updates with gated local computations. | 4 | 05, 07 |
| [post_clarity_bleu_1804.08771.pdf](https://arxiv.org/pdf/1804.08771) | [explainer](post_clarity_bleu_1804.08771.md) | Make a BLEU score describe a reproducible measurement. | 2 | 10, 23 |
| [attention_is_all_you_need_1706.03762.pdf](https://arxiv.org/pdf/1706.03762) | [explainer](attention_is_all_you_need_1706.03762.md) | Assemble attention, position, residuals, normalization, and training into one model. | 4 | 07, 21, 23 |
