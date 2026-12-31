"""
checkpoints.py -- automatic checks for each step of the modern-GPT lab
(tutorial/19_build_a_modern_gpt.md).

Put this file next to your my_gpt.py (and train_gpt.py for step 8) and run:
    python checkpoints.py 3      # checks steps 1, 2 and 3
    python checkpoints.py 8      # checks everything
"""

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

torch.manual_seed(0)
import my_gpt as mg  # noqa: E402  (your file!)


def ok(msg):
    print(f"  [ok] {msg}")


def rope_reference(x, base=10000.0):
    """Chapter 12's `rope` from code/07_modern_blocks.py, copied verbatim."""
    T, d = x.shape[-2], x.shape[-1]
    theta = base ** (-torch.arange(0, d, 2, dtype=torch.float32) / d)
    ang = torch.arange(T, dtype=torch.float32)[:, None] * theta
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


def step1():
    norm = mg.RMSNorm(16)
    x = torch.randn(3, 5, 16) * 7 + 2                      # big scale, non-zero mean
    y = norm(x)
    assert y.shape == x.shape, f"shape {tuple(y.shape)} != {tuple(x.shape)}"
    rms = y.pow(2).mean(-1).sqrt()
    assert torch.allclose(rms, torch.ones(3, 5), atol=1e-4), f"RMS of output is {rms}, expected 1"
    ok("output RMS is 1 for every token")
    assert torch.allclose(y.mean(-1), x.mean(-1) / x.pow(2).mean(-1).sqrt(), atol=1e-4)
    ok("mean is NOT subtracted (unlike LayerNorm)")
    assert len(list(norm.parameters())) == 1 and norm.weight.numel() == 16
    ok("one learned vector of size d_model, no bias")
    with torch.no_grad():
        norm.weight.fill_(3.0)
    assert torch.allclose(norm(x), 3 * y, atol=1e-5)
    ok("the gain multiplies the normalised output")


def step2():
    cos, sin = mg.rope_cache(32, 8)
    assert cos.shape == (32, 4) and sin.shape == (32, 4), "cos/sin must be (max_seq_len, d_head/2)"
    assert torch.allclose(cos[0], torch.ones(4)) and torch.allclose(sin[0], torch.zeros(4))
    ok("position 0 is the identity rotation (cos 1, sin 0)")
    assert abs(sin[3, 0].item() - math.sin(3.0)) < 1e-5
    assert abs(sin[3, 1].item() - math.sin(3 / 10000 ** (2 / 8))) < 1e-5
    ok("angles are pos * 10000^(-2i/d_head), the paper's frequencies")
    x = torch.randn(2, 3, 32, 8)
    assert torch.allclose(mg.apply_rope(x, cos, sin), rope_reference(x), atol=1e-5)
    ok("apply_rope matches Chapter 12's rope() (code/07_modern_blocks.py)")
    assert torch.allclose(mg.apply_rope(x, cos, sin).norm(dim=-1), x.norm(dim=-1), atol=1e-4)
    ok("rotation preserves vector length")
    q = torch.randn(1, 1, 1, 8).expand(1, 1, 32, 8)        # same q at every position
    k = torch.randn(1, 1, 1, 8).expand(1, 1, 32, 8)
    rq, rk = mg.apply_rope(q, cos, sin), mg.apply_rope(k, cos, sin)
    s_3_7, s_10_14, s_3_8 = (rq[0, 0, 3] @ rk[0, 0, 7]).item(), (rq[0, 0, 10] @ rk[0, 0, 14]).item(), \
        (rq[0, 0, 3] @ rk[0, 0, 8]).item()
    assert abs(s_3_7 - s_10_14) < 1e-4, "same offset must give the same score"
    assert abs(s_3_7 - s_3_8) > 1e-3, "different offsets should give different scores"
    ok(f"q.k depends only on the offset: score(3,7)={s_3_7:.4f} == score(10,14)={s_10_14:.4f}")


def step3():
    attn = mg.CausalSelfAttention(d_model=32, n_heads=4, n_kv_heads=2).eval()
    cos, sin = mg.rope_cache(16, 8)
    x = torch.randn(2, 7, 32)
    out = attn(x, cos[:7], sin[:7])
    assert out.shape == (2, 7, 32), f"got {tuple(out.shape)}"
    ok("output shape (2, 7, 32)")
    assert attn.attn_weights.shape == (2, 4, 7, 7)
    assert attn.attn_weights[0, 0].triu(1).abs().max() < 1e-6
    assert torch.allclose(attn.attn_weights.sum(-1), torch.ones(2, 4, 7), atol=1e-5)
    ok("attention weights (2, 4, 7, 7): causal (zeros above diagonal), rows sum to 1")
    n = sum(p.numel() for p in attn.parameters())
    assert n == 2 * 32 * 32 + 2 * 32 * 16, f"{n} parameters, expected {2 * 32 * 32 + 2 * 32 * 16}"
    ok(f"no biases; wk/wv are half size: {n} parameters")
    x2 = x.clone()
    x2[:, 4] += 1.0
    assert torch.allclose(attn(x2, cos[:7], sin[:7])[:, :4], out[:, :4], atol=1e-5)
    ok("changing token 4 does not change outputs 0..3 (causal)")
    cache = {}
    a = attn(x[:, :4], cos[:4], sin[:4], cache)
    b = attn(x[:, 4:], cos[4:7], sin[4:7], cache)
    assert cache["k"].shape == (2, 2, 7, 8), f"cache k shape {tuple(cache['k'].shape)}"
    assert torch.allclose(torch.cat([a, b], dim=1), out, atol=1e-5), "cached output differs"
    ok("KV cache: 4 tokens then 3 tokens == all 7 at once; cache holds (B, Hkv=2, 7, Dk)")
    mha = mg.CausalSelfAttention(d_model=32, n_heads=4, n_kv_heads=4).eval()
    with torch.no_grad():
        mha.wq.weight.copy_(attn.wq.weight)
        mha.wo.weight.copy_(attn.wo.weight)
        mha.wk.weight.copy_(attn.wk.weight.view(2, 8, 32).repeat_interleave(2, dim=0).reshape(32, 32))
        mha.wv.weight.copy_(attn.wv.weight.view(2, 8, 32).repeat_interleave(2, dim=0).reshape(32, 32))
    assert torch.allclose(mha(x, cos[:7], sin[:7]), out, atol=1e-5)
    ok("GQA == standard MHA whose KV heads are duplicated per group")
    q = mg.apply_rope(mha.wq(x).view(2, 7, 4, 8).transpose(1, 2), cos[:7], sin[:7])
    k = mg.apply_rope(mha.wk(x).view(2, 7, 4, 8).transpose(1, 2), cos[:7], sin[:7])
    v = mha.wv(x).view(2, 7, 4, 8).transpose(1, 2)
    ref = mha.wo(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(2, 7, 32))
    assert torch.allclose(ref, mha(x, cos[:7], sin[:7]), atol=1e-5)
    ok("n_kv_heads == n_heads matches torch's scaled_dot_product_attention(is_causal=True)")


def step4():
    ffn = mg.SwiGLU(d_model=32, d_ff=96)
    x = torch.randn(2, 5, 32)
    assert ffn(x).shape == (2, 5, 32)
    ok("shape preserved (2, 5, 32)")
    n = sum(p.numel() for p in ffn.parameters())
    assert n == 3 * 32 * 96, f"{n} parameters, expected 3*d*d_ff = {3 * 32 * 96}"
    ok(f"3 * d_model * d_ff = {n} parameters, no biases")
    ref = ffn.w2(F.silu(ffn.w1(x)) * ffn.w3(x))
    assert torch.allclose(ffn(x), ref, atol=1e-6)
    ok("W2(SiLU(x W1) * x W3)")
    assert torch.allclose(ffn(x)[:, 2:3], ffn(x[:, 2:3]), atol=1e-6)
    ok("position-wise: each token processed independently")


def step5():
    blk = mg.Block(d_model=32, n_heads=4, n_kv_heads=2, d_ff=96).eval()
    cos, sin = mg.rope_cache(16, 8)
    x = torch.randn(2, 6, 32)
    y = blk(x, cos[:6], sin[:6])
    assert y.shape == (2, 6, 32)
    ok("block keeps shape (2, 6, 32)")
    with torch.no_grad():
        blk.attn.wo.weight.zero_()
        blk.ffn.w2.weight.zero_()
    assert torch.allclose(blk(x, cos[:6], sin[:6]), x, atol=1e-6)
    ok("with zeroed output projections the block is the identity (pre-norm residual path)")
    n = sum(p.numel() for p in blk.parameters())
    assert n == (2 * 32 * 32 + 2 * 32 * 16) + 3 * 32 * 96 + 2 * 32, f"{n} parameters"
    ok(f"parameters = attention + SwiGLU + 2 RMSNorm gains = {n}")
    names = [n for n, _ in blk.named_parameters()]
    assert any("attn_norm" in n for n in names) and any("ffn_norm" in n for n in names)
    ok("two RMSNorms: attn_norm and ffn_norm")


def step6():
    cfg = mg.GPTConfig(vocab_size=50, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=96, max_seq_len=16)
    model = mg.GPT(cfg).eval()
    idx = torch.randint(0, 50, (2, 10))
    logits = model(idx)
    assert logits.shape == (2, 10, 50), f"logits shape {tuple(logits.shape)}"
    ok("logits shape (batch 2, T 10, vocab 50)")
    assert model.head.weight is model.embed.weight
    ok("output head shares the embedding matrix (tied)")
    idx2 = idx.clone()
    idx2[:, 5] = (idx[:, 5] + 1) % 50
    assert torch.allclose(model(idx2)[:, :5], logits[:, :5], atol=1e-5)
    assert not torch.allclose(model(idx2)[:, 5:], logits[:, 5:], atol=1e-5)
    ok("changing token 5 changes predictions 5.. but not 0..4 (causal)")
    d, L, V, dff, dkv = 32, 2, 50, 96, 16
    formula = V * d + L * (2 * d * d + 2 * d * dkv + 3 * d * dff + 2 * d) + d
    assert model.num_params() == formula, f"{model.num_params()} parameters, formula gives {formula}"
    ok(f"parameter count {model.num_params():,} matches V*d + L*(2d^2 + 2d*d_kv + 3d*d_ff + 2d) + d")
    big = mg.GPT(mg.GPTConfig(vocab_size=104))
    assert big.num_params() == 751_744, f"default config has {big.num_params():,} parameters, expected 751,744"
    ok("default config (vocab 104) has 751,744 parameters")
    stds = {n: p.std().item() for n, p in model.named_parameters() if p.dim() == 2}
    assert abs(stds["embed.weight"] - 0.02) < 0.005
    assert abs(stds["blocks.0.attn.wo.weight"] - 0.02 / math.sqrt(4)) < 0.003
    assert abs(stds["blocks.0.ffn.w2.weight"] - 0.02 / math.sqrt(4)) < 0.003
    ok("init: std 0.02, residual projections wo/w2 scaled by 1/sqrt(2L)")
    assert "cos" not in model.state_dict() and len(list(model.buffers())) == 2
    ok("RoPE tables are non-persistent buffers (not saved, not trained)")


def step7():
    cfg = mg.GPTConfig(vocab_size=50, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=96, max_seq_len=64)
    model = mg.GPT(cfg).eval()
    prompt = torch.randint(0, 50, (2, 5))
    a = mg.generate(model, prompt, 30, temperature=0, use_cache=True)
    b = mg.generate(model, prompt, 30, temperature=0, use_cache=False)
    assert a.shape == (2, 35)
    ok("generate returns prompt + 30 new tokens: (2, 35)")
    assert torch.equal(a, b), "greedy with cache != greedy without cache"
    ok("greedy decoding with the KV cache == without it")
    logits = torch.tensor([[0.0, 1.0, 2.0, 3.0]]).log()  # probs 0, .17, .33, .5
    counts = torch.zeros(4)
    for _ in range(200):
        counts[mg.sample_next(logits, temperature=1.0, top_k=2).item()] += 1
    assert counts[0] == 0 and counts[1] == 0, f"top-k=2 must only pick the top 2: {counts}"
    ok("top-k=2 never samples outside the 2 most likely tokens")
    counts = torch.zeros(4)
    for _ in range(200):
        counts[mg.sample_next(logits, temperature=1.0, top_p=0.6).item()] += 1
    assert counts[0] == 0 and counts[1] == 0 and counts[2] > 0, f"top-p=0.6 should keep {{3, 2}}: {counts}"
    ok("top-p=0.6 keeps the smallest set with mass >= 0.6 (tokens 3 and 2)")
    assert mg.sample_next(logits, temperature=0).item() == 3
    ok("temperature 0 is greedy")


def step8():
    import train_gpt as tg
    tok = tg.CharTokenizer(sorted(set("hello world")))
    assert tok.vocab_size == 8 and tok.decode(tok.encode("hello world")) == "hello world"
    ok("round trip encode/decode; vocab of 8 symbols for 'hello world'")
    try:
        tok.encode("hello!")
    except KeyError:
        pass
    else:
        raise AssertionError("unknown characters must fail explicitly")
    ok("unknown characters raise KeyError")
    candidates = [tg.DEFAULT_TXT, Path("attention_is_all_you_need.txt")]
    paths = [p for p in candidates if p.exists()]
    assert paths, "paper text not found: copy paper/attention_is_all_you_need.txt next to this file"
    text = tg.load_text(paths[0])
    assert "\n" not in text and "  " not in text
    ok(f"paper loaded: {len(text):,} characters after collapsing whitespace")
    tok = tg.CharTokenizer(sorted(set(text)))
    train, val = tg.split_data(tok.encode(text))
    assert len(train) + len(val) == len(text) and abs(len(val) / len(text) - 0.1) < 0.001
    ok(f"split: {len(train):,} train / {len(val):,} val tokens")
    x, y = tg.get_batch(train, block_size=16, batch_size=4)
    assert x.shape == (4, 16) and y.shape == (4, 16) and x.dtype == torch.long
    assert torch.equal(x[:, 1:], y[:, :-1])
    ok("get_batch: y is x shifted one position to the left")
    g = torch.Generator().manual_seed(7)
    x1, _ = tg.get_batch(train, 16, 4, generator=g)
    g = torch.Generator().manual_seed(7)
    x2, _ = tg.get_batch(train, 16, 4, generator=g)
    assert torch.equal(x1, x2)
    ok("a seeded generator gives reproducible windows (used for validation)")


STEPS = [step1, step2, step3, step4, step5, step6, step7, step8]

if __name__ == "__main__":
    upto = int(sys.argv[1]) if len(sys.argv) > 1 else len(STEPS)
    for i, fn in enumerate(STEPS[:upto], start=1):
        print(f"Step {i}:")
        fn()
    print(f"\nAll checks up to step {upto} passed!")
