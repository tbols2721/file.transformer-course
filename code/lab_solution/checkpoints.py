"""
checkpoints.py -- automatic checks for each step of the lab
(tutorial/09_build_it_yourself.md).

Put this file next to your my_transformer.py and run, e.g.:
    python checkpoints.py 3      # checks steps 1, 2 and 3
    python checkpoints.py 9      # checks everything
    python checkpoints.py -h     # this help
"""

import argparse
import math

import torch

torch.manual_seed(0)
import my_transformer as mt  # noqa: E402  (your file!)


def ok(msg):
    print(f"  [ok] {msg}")


def step1():
    q, k, v = torch.randn(2, 5, 8), torch.randn(2, 5, 8), torch.randn(2, 5, 8)
    out, w = mt.attention(q, k, v)
    assert out.shape == (2, 5, 8), f"output shape {tuple(out.shape)}, expected (2, 5, 8)"
    assert w.shape == (2, 5, 5), f"weights shape {tuple(w.shape)}, expected (2, 5, 5)"
    ok("shapes")
    assert torch.allclose(w.sum(-1), torch.ones(2, 5), atol=1e-5), "rows must sum to 1"
    ok("attention weights in each row sum to 1")
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    assert torch.allclose(out, ref, atol=1e-5), "doesn't match PyTorch's attention"
    ok("matches torch.nn.functional.scaled_dot_product_attention")
    mask = torch.tril(torch.ones(5, 5))
    _, w = mt.attention(q, k, v, mask)
    assert w[0].triu(1).abs().max() < 1e-6, "masked positions must get ~0 weight"
    ok("masked positions get zero weight")


    for dtype in (torch.float32, torch.float16):
        q = torch.ones(1, 2, 4, dtype=dtype, requires_grad=True)
        mask = torch.tensor([[[True, False], [False, False]]])
        out, weights = mt.attention(q, q, q, mask)
        assert torch.equal(weights[0, 1], torch.zeros(2, dtype=dtype))
        assert torch.equal(out[0, 1], torch.zeros(4, dtype=dtype))
        out.sum().backward()
        assert torch.isfinite(q.grad).all()
    ok("all-masked rows have zero weights/output and finite fp32/fp16 gradients")


def step2():
    mha = mt.MultiHeadAttention(d_model=32, n_heads=4)
    x = torch.randn(3, 7, 32)
    out = mha(x, x, x)
    assert out.shape == (3, 7, 32), f"got {tuple(out.shape)}, expected (3, 7, 32)"
    ok("self-attention keeps shape (3, 7, 32)")
    assert mha.attn_weights.shape == (3, 4, 7, 7), \
        f"attn_weights {tuple(mha.attn_weights.shape)}, expected (3, 4, 7, 7)"
    ok("one 7x7 attention map per head: (3, 4, 7, 7)")
    mem = torch.randn(3, 9, 32)
    assert mha(x, mem, mem).shape == (3, 7, 32)
    assert mha.attn_weights.shape == (3, 4, 7, 9)
    ok("cross-attention: 7 queries over 9 keys -> (3, 4, 7, 9)")
    mha(x, x, x)                                   # self-attention again, so attn_weights is (3, 4, 7, 7)
    d_k = 32 // 4
    q0 = mha.w_q(x)[..., :d_k]                     # head 0 = the first d_k features of each projection
    k0 = mha.w_k(x)[..., :d_k]
    v0 = mha.w_v(x)[..., :d_k]
    _, w0 = mt.attention(q0, k0, v0)               # (3, 7, 7)
    assert torch.allclose(w0, mha.attn_weights[:, 0], atol=1e-6), (
        "head 0 is not attention over the first d_k features of w_q/w_k/w_v: "
        "split with `.view(B,T,H,d_k).transpose(1,2)`")
    ok("head 0 equals attention over the first d_k features (heads split correctly)")
    n = sum(p.numel() for p in mha.parameters())
    assert n == 4 * (32 * 32 + 32), f"{n} parameters, expected {4 * (32 * 32 + 32)}"
    ok(f"parameter count 4*(d^2+d) = {n}")


def step3():
    ffn = mt.FeedForward(d_model=32, d_ff=128)
    assert ffn(torch.randn(2, 5, 32)).shape == (2, 5, 32)
    ok("shape preserved (2, 5, 32)")
    x = torch.randn(1, 5, 32)
    full = ffn(x)
    single = ffn(x[:, 2:3])
    assert torch.allclose(full[:, 2:3], single, atol=1e-6)
    ok("position-wise: each token processed independently")


def step4():
    rn = mt.ResidualNorm(d_model=16, dropout=0.0)
    x = torch.randn(2, 3, 16)
    y = rn(x, lambda t: t * 0)          # zero sublayer -> LayerNorm(x)
    assert torch.allclose(y, torch.nn.functional.layer_norm(x, (16,)), atol=1e-5)
    ok("zero sub-layer gives LayerNorm(x): the residual path works")
    assert torch.allclose(y.mean(-1), torch.zeros(2, 3), atol=1e-5)
    ok("outputs are normalised (mean 0 per token)")


def step5():
    enc = mt.Encoder(n_layers=2, d_model=32, n_heads=4, d_ff=64, dropout=0.0)
    x = torch.randn(2, 6, 32)
    mask = torch.ones(2, 1, 1, 6, dtype=torch.bool)
    assert enc(x, mask).shape == (2, 6, 32)
    ok("encoder output shape (2, 6, 32)")
    assert len(enc.layers) == 2
    ok("2 stacked layers")
    params = sum(p.numel() for p in enc.parameters())
    assert params == 17088, (f"{params:,} parameters, expected 17,088 = 2 x 8,544: "
                             "use nn.ModuleList + comprehension")
    ok("17,088 parameters: both layers registered, each with its own weights")


def step6():
    dec = mt.Decoder(n_layers=2, d_model=32, n_heads=4, d_ff=64, dropout=0.0)
    x, mem = torch.randn(2, 5, 32), torch.randn(2, 8, 32)
    src_mask = torch.ones(2, 1, 1, 8, dtype=torch.bool)
    tgt_mask = torch.tril(torch.ones(5, 5, dtype=torch.bool))
    assert dec(x, mem, src_mask, tgt_mask).shape == (2, 5, 32)
    ok("decoder output shape (2, 5, 32)")
    w = dec.layers[0].cross_attn.attn_weights
    assert w.shape == (2, 4, 5, 8)
    ok("cross-attention weights (2, 4, 5, 8): 5 target tokens look at 8 source tokens")


def step7():
    pe = mt.PositionalEncoding(d_model=16, max_len=50)
    assert pe.pe.shape == (50, 16)
    assert torch.allclose(pe.pe[0, 0::2], torch.zeros(8)) and torch.allclose(pe.pe[0, 1::2], torch.ones(8))
    ok("position 0 = [sin 0, cos 0, ...] = [0, 1, 0, 1, ...]")
    assert abs(pe.pe[3, 0].item() - math.sin(3)) < 1e-5
    assert abs(pe.pe[3, 2].item() - math.sin(3 / 10000 ** (2 / 16))) < 1e-5
    ok("PE[3, 0] = sin(3) and PE[3, 2] = sin(3 / 10000^(2/16))")
    x = torch.zeros(2, 7, 16)
    assert torch.allclose(pe(x)[1], pe.pe[:7])
    ok("forward adds the first T rows to every sentence in the batch")
    assert "pe" in dict(pe.named_buffers()) and len(list(pe.parameters())) == 0
    ok("registered as a buffer (not a learned parameter)")


def step8():
    src = torch.tensor([[5, 6, 7, 0, 0]])
    m = mt.make_src_mask(src, pad_idx=0)
    assert m.shape == (1, 1, 1, 5) and m.tolist() == [[[[True, True, True, False, False]]]]
    ok("source mask hides the two <pad> tokens")
    tgt = torch.tensor([[1, 5, 6, 0]])
    m = mt.make_tgt_mask(tgt, pad_idx=0)
    assert m.shape == (1, 1, 4, 4)
    expected = [[True, False, False, False], [True, True, False, False],
                [True, True, True, False], [True, True, True, False]]
    assert m[0, 0].tolist() == expected, f"got {m[0, 0].int().tolist()}"
    ok("target mask = causal AND not-padding")


def step9():
    model = mt.Transformer(vocab_size=50, d_model=32, n_heads=4, n_layers=2, d_ff=64)
    model.eval()
    src, tgt = torch.randint(1, 50, (2, 7)), torch.randint(1, 50, (2, 5))
    logits = model(src, tgt)
    assert logits.shape == (2, 5, 50)
    ok("logits shape (batch=2, tgt_len=5, vocab=50)")
    assert model.out.weight is model.embed.weight
    ok("output layer shares the embedding matrix")
    tgt2 = tgt.clone()
    tgt2[:, 3] = (tgt[:, 3] % 49) + 1
    assert torch.allclose(model(src, tgt)[:, :3], model(src, tgt2)[:, :3], atol=1e-5), (
        "changing target token 3 changed predictions 0..2. Three usual causes: "
        "(1) the causal mask (make_tgt_mask, or masked_fill in attention); "
        "(2) split_heads (use .view(B,T,H,d_k).transpose(1,2)); "
        "(3) layers kept in a plain Python list are not registered, so .eval() never reaches them "
        "and their dropout stays on (use nn.ModuleList)")
    ok("changing target token 3 does not affect predictions 0..2 (causal)")
    big = mt.Transformer(vocab_size=37000)
    n = sum(p.numel() for p in big.parameters())
    assert n == 63_082_496, (f"paper-sized model has {n:,} parameters, expected 63,082,496. "
                             "Check weight tying and that every Linear has the right size.")
    ok(f"paper-sized model (vocab 37000) has {n:,} parameters (paper: ~65M)")

STEPS = [step1, step2, step3, step4, step5, step6, step7, step8, step9]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Check steps 1..N of the Chapter 9 lab against your my_transformer.py "
                    "(run it in the folder that holds my_transformer.py).")
    parser.add_argument("upto", nargs="?", type=int, default=len(STEPS),
                        choices=range(1, len(STEPS) + 1), metavar="N",
                        help=f"check steps 1..N (1-{len(STEPS)}; default {len(STEPS)}: everything)")
    upto = parser.parse_args().upto
    for i, fn in enumerate(STEPS[:upto], start=1):
        print(f"Step {i}:")
        fn()
    print(f"\nAll checks up to step {upto} passed!")
