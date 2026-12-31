# nanoGPT to the Chapter 19 lab

Source commit: `3adf61e154c3fe3fca428ad6bc3818b27a3b8291`.

Read the dataflow, not only the names. No existing lab code is modified.

| nanoGPT: equivalent and difference | Chapter 19 `my_gpt.py`: equivalent and difference |
|---|---|
| `LayerNorm`, `ln_1`, `ln_2`, `ln_f`: centre, rescale, learned gain and optional bias. | `RMSNorm`, `attn_norm`, `ffn_norm`, `norm`: rescale by root mean square without centring; no normalisation bias. |
| `wte` + learned `wpe`: position information enters the residual stream directly. | `embed` + `rope_cache` / `apply_rope`: position changes attention queries and keys; no learned position table. |
| `c_attn`: packed Q/K/V with the same head count: multi-head attention, MHA. | `wq`, `wk`, `wv`: separate maps; fewer KV heads can share among query heads: grouped-query attention, GQA. |
| SDPA or explicit attention; no cache argument in this model's forward. | Explicit attention, diagnostic weights, a mutable per-layer KV dictionary, and a cache-offset causal mask. |
| `MLP.c_fc` → GELU → `c_proj`; linear biases optional. | `SwiGLU.w1` gate and `w3` content → product → `w2`; no biases. |
| `Block`: pre-norm residual additions. | `Block`: the same outside composition, with different inside functions. |
| `wte.weight` and `lm_head.weight` share one parameter. | `embed.weight` and `head.weight` share one parameter. Both count tied weights once in parameter iteration. |
| Matrix initialisation is normal; residual `c_proj` weights receive depth scaling. | Matrix initialisation is normal; `wo` and `w2` receive analogous depth scaling. Read actual names before adding a new projection. |
| `GPT.generate`: reruns the cropped prefix; multinomial sampling and top-k. | Module-level `generate`: optional cache and top-p as well as top-k; resets a window when context fills. |
| `configure_optimizers`: decay all matrices, including embeddings. | `train_gpt.make_optimizer`: deliberately excludes `embed.weight` from decay. Same optimizer family, different parameter grouping. |

Entry-point checklist: config → loader → model → loss → backward → optimizer → checkpoint.

Actual model.py definition locations [run here, inspected with rg]:

```text
18:class LayerNorm(nn.Module):
26:    def forward(self, input):
29:class CausalSelfAttention(nn.Module):
52:    def forward(self, x):
78:class MLP(nn.Module):
87:    def forward(self, x):
94:class Block(nn.Module):
103:    def forward(self, x):
109:class GPTConfig:
118:class GPT(nn.Module):
170:    def forward(self, idx, targets=None):
263:    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
289:    def estimate_mfu(self, fwdbwd_per_iter, dt):
306:    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
```

GPT-2 compatibility: the supplied adapter uses LayerNorm, learned positions, biased MHA, tanh-approximate GELU, and a tied head. It is an inference subclass with lab names, not the unchanged modern GPT.
