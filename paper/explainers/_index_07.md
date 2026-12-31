Before this folder, read [ViT](https://arxiv.org/pdf/2010.11929), then follow DeiT → Swin → MAE to understand image tokens, local attention, and image pretraining. Continue with CLIP → Whisper → Flamingo → LLaVA → LLaVA-1.5, and finish with DiT for image generation rather than recognition or conversation.

| file | explainer | one-line hook | difficulty | read at chapter |
|---|---|---|---|---|
| [touvron_deit_2012.12877.pdf](https://arxiv.org/pdf/2012.12877) | [DeiT](touvron_deit_2012.12877.md) | A teacher supervises an extra token so ViT can learn from ImageNet alone. | 2/5 | 26.7 |
| [liu_swin_2103.14030.pdf](https://arxiv.org/pdf/2103.14030) | [Swin](liu_swin_2103.14030.md) | Shift local windows to connect patches and build features at several scales. | 3/5 | 26.7 |
| [he_mae_2111.06377.pdf](https://arxiv.org/pdf/2111.06377) | [MAE](he_mae_2111.06377.md) | Hide most patches; let a small decoder teach a large encoder to reconstruct them. | 3/5 | 26.7 |
| [radford_clip_2103.00020.pdf](https://arxiv.org/pdf/2103.00020) | [CLIP](radford_clip_2103.00020.md) | Matching images and captions makes class descriptions usable as classifiers. | 2/5 | 12.13 → 26.8 |
| [radford_whisper_2212.04356.pdf](https://arxiv.org/pdf/2212.04356) | [Whisper](radford_whisper_2212.04356.md) | A familiar encoder–decoder learns speech from varied web transcripts. | 3/5 | 12.13 → 26.9 |
| [alayrac_flamingo_2204.14198.pdf](https://arxiv.org/pdf/2204.14198) | [Flamingo](alayrac_flamingo_2204.14198.md) | Train a gated visual bridge and adapt to tasks through prompt examples. | 4/5 | 26.10 |
| [liu_llava_2304.08485.pdf](https://arxiv.org/pdf/2304.08485) | [LLaVA](liu_llava_2304.08485.md) | A linear bridge plus generated instructions turns image features into conversation. | 3/5 | 12.13 → 26.10 |
| [liu_llava_1_5_2310.03744.pdf](https://arxiv.org/pdf/2310.03744) | [LLaVA-1.5](liu_llava_1_5_2310.03744.md) | Improve the connector, data, answer formatting, and resolution within one framework. | 3/5 | 26.10 |
| [peebles_xie_dit_2212.09748.pdf](https://arxiv.org/pdf/2212.09748) | [DiT](peebles_xie_dit_2212.09748.md) | Use latent patch attention to predict noise and generate images. | 4/5 | 26.11 |
