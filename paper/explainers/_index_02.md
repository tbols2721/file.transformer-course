Start with normalization and feed-forward changes, then learn the optimizer and precision choices needed to train the block. Continue through rotary positions and cache sharing before tackling long-context methods; finish by reusing the encoder for images.

| file | explainer | one-line hook | difficulty | read at chapter |
|---|---|---|---|---|
| [xiong_on_layer_normalization_2002.04745.pdf](https://arxiv.org/pdf/2002.04745) | [On Layer Normalization in the Transformer Architecture](xiong_on_layer_normalization_2002.04745.md) | Move normalization to understand early gradients. | 3/5 | 18 |
| [zhang_sennrich_rmsnorm_1910.07467.pdf](https://arxiv.org/pdf/1910.07467) | [Root Mean Square Layer Normalization](zhang_sennrich_rmsnorm_1910.07467.md) | Normalize size without subtracting the mean. | 2/5 | 12 |
| [shazeer_glu_variants_swiglu_2002.05202.pdf](https://arxiv.org/pdf/2002.05202) | [GLU Variants Improve Transformer](shazeer_glu_variants_swiglu_2002.05202.md) | Multiply two feature paths for a gated FFN. | 2/5 | 12 |
| [loshchilov_hutter_adamw_1711.05101.pdf](https://arxiv.org/pdf/1711.05101) | [Decoupled Weight Decay Regularization](loshchilov_hutter_adamw_1711.05101.md) | Shrink weights outside Adam’s adaptive calculation. | 3/5 | 18 |
| [micikevicius_mixed_precision_1710.03740.pdf](https://arxiv.org/pdf/1710.03740) | [Mixed Precision Training](micikevicius_mixed_precision_1710.03740.md) | Preserve small updates while using cheaper arithmetic. | 3/5 | 18 |
| [su_roformer_rope_2104.09864.pdf](https://arxiv.org/pdf/2104.09864) | [RoFormer: Enhanced Transformer with Rotary Position Embedding](su_roformer_rope_2104.09864.md) | Rotate queries and keys to encode distance. | 3/5 | 17 |
| [shazeer_multi_query_attention_1911.02150.pdf](https://arxiv.org/pdf/1911.02150) | [Fast Transformer Decoding: One Write-Head is All You Need](shazeer_multi_query_attention_1911.02150.md) | Keep many questions but share one stored history. | 3/5 | 12 |
| [ainslie_gqa_2305.13245.pdf](https://arxiv.org/pdf/2305.13245) | [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](ainslie_gqa_2305.13245.md) | Share history in groups and adapt an existing checkpoint. | 3/5 | 19 |
| [press_alibi_2108.12409.pdf](https://arxiv.org/pdf/2108.12409) | [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](press_alibi_2108.12409.md) | Penalize distance directly in attention scores. | 3/5 | 25 |
| [peng_yarn_2309.00071.pdf](https://arxiv.org/pdf/2309.00071) | [YaRN: Efficient Context Window Extension of Large Language Models](peng_yarn_2309.00071.md) | Stretch slow rotations and adjust attention temperature. | 4/5 | 25 |
| [xiao_streamingllm_attention_sinks_2309.17453.pdf](https://arxiv.org/pdf/2309.17453) | [Efficient Streaming Language Models with Attention Sinks](xiao_streamingllm_attention_sinks_2309.17453.md) | Keep initial sinks to stabilize a bounded stream cache. | 3/5 | 20 |
| [dosovitskiy_vit_2010.11929.pdf](https://arxiv.org/pdf/2010.11929) | [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](dosovitskiy_vit_2010.11929.md) | Turn image patches into encoder tokens. | 3/5 | 26 |
