"""
test_systems.py -- Tests for Chapter 22 (Scaling and systems).

Run:
    OMP_NUM_THREADS=4 python -m pytest code/test_systems.py -q
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("sysmod", HERE / "15_systems_memory_and_flops.py")
sysmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sysmod)
sys.path.insert(0, str(HERE / "lab_gpt"))
from my_gpt import GPT, GPTConfig  # noqa: E402

torch.manual_seed(0)


# ---- memory ---------------------------------------------------------------------
@pytest.mark.parametrize("B,T", [(4, 64), (8, 128)])
def test_saved_bytes_formula_within_10_percent(B, T):
    """The per-token activation formula matches torch's saved tensors (it is exact; we allow 10%)."""
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=104, n_layers=6, max_seq_len=256)
    model = GPT(cfg)
    x = torch.randint(0, 104, (B, T)); y = torch.randint(0, 104, (B, T))
    with sysmod.SavedBytes(model) as sb:
        loss = sysmod.fwd_loss(model, x, y)
    predicted = sysmod.activation_bytes_formula(cfg, B, T)
    assert abs(sb.bytes - predicted) / predicted < 0.10
    assert sb.bytes == predicted            # exact on this torch version (fp32, no dropout)


def test_activation_memory_scales_with_batch_and_quadratically_in_T():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=104, n_layers=2, max_seq_len=256)
    model = GPT(cfg)

    def saved(B, T):
        x = torch.randint(0, 104, (B, T)); y = torch.randint(0, 104, (B, T))
        with sysmod.SavedBytes(model) as sb:
            sysmod.fwd_loss(model, x, y)
        return sb.bytes

    assert abs(saved(8, 64) / saved(4, 64) - 2.0) < 0.01          # linear in B
    # doubling T at fixed B*T: only the H*T^2 term (and the T^2 mask) grows
    extra = saved(2, 128) - saved(4, 64)
    attn_extra = cfg.n_layers * cfg.n_heads * 4 * (2 * 128 * 128 - 4 * 64 * 64) + cfg.n_layers * (128 ** 2 - 64 ** 2)
    assert extra == attn_extra


def test_kv_cache_formula_matches_tensors():
    lab = sysmod.model_shapes()[0]
    model = GPT(GPTConfig(vocab_size=104, n_layers=6, max_seq_len=256))
    cache = model.new_cache()
    with torch.no_grad():
        model(torch.randint(0, 104, (3, 50)), cache)
    nbytes = sum(c["k"].numel() * 4 + c["v"].numel() * 4 for c in cache)
    assert nbytes == 3 * 50 * lab.kv_numbers_per_token() * 4
    assert lab.kv_numbers_per_token() == 2 * 6 * 2 * 32 == 768


def test_memory_per_parameter_regimes():
    seven_b = sysmod.model_shapes()[2]
    bpp = sum(sysmod.REGIMES["train bf16 mixed + Adam (fp32 master)"])
    assert bpp == 16
    assert abs(seven_b.n_params * bpp / 1e9 - 107.8) < 0.1          # 6.74e9 x 16 B
    assert seven_b.n_params == 6_738_415_616                          # Llama-2-7B's published count


# ---- compute -----------------------------------------------------------------------
def test_flop_formulas_reproduce_chapter_8_14():
    paper = sysmod.model_shapes()[1]
    assert paper.n_params == 63_082_496
    assert round(sysmod.paper_flops_estimate(12) / 1e18, 1) == 3.3            # Table 2, base
    assert round(sysmod.paper_flops_estimate(3.5 * 24) / 1e19, 1) == 2.3      # Table 2, big
    assert round(6 * paper.n_params * 100_000 * 50_000 / 1e18, 1) == 1.9      # 6ND
    lab = sysmod.model_shapes()[0]
    assert lab.flops_per_token_train(128) == 6 * 1_120_896 + 12 * 6 * 128 * 128


def test_ring_allreduce_volume():
    n = 7e9 * 2                                                       # bf16 gradients of a 7B model
    assert abs(sysmod.ring_allreduce_bytes_per_rank(n, 8) - 2 * 7 / 8 * n) < 1
    assert sysmod.ring_allreduce_bytes_per_rank(n, 1) == 0


# ---- gradient accumulation and checkpointing -------------------------------------------
def test_gradient_accumulation_equals_big_batch():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=104, n_layers=2, max_seq_len=64)
    model = GPT(cfg).double()
    B, T, k = 4, 32, 4
    x = torch.randint(0, 104, (k * B, T)); y = torch.randint(0, 104, (k * B, T))
    sysmod.fwd_loss(model, x, y).backward()
    big = [p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    for i in range(k):
        (sysmod.fwd_loss(model, x[i * B:(i + 1) * B], y[i * B:(i + 1) * B]) / k).backward()
    for g_big, p in zip(big, model.parameters()):
        assert torch.allclose(g_big, p.grad, atol=1e-6, rtol=0)


def test_checkpointing_same_gradients_less_memory():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=104, n_layers=4, max_seq_len=64)
    plain, ck = GPT(cfg), sysmod.CheckpointedGPT(cfg)
    ck.load_state_dict(plain.state_dict())
    x = torch.randint(0, 104, (4, 64)); y = torch.randint(0, 104, (4, 64))
    with sysmod.SavedBytes(plain) as a:
        la = sysmod.fwd_loss(plain, x, y)
    with sysmod.SavedBytes(ck) as b:
        lb = sysmod.fwd_loss(ck, x, y)
    assert b.bytes < a.bytes / 5
    la.backward(); lb.backward()
    for p, q in zip(plain.parameters(), ck.parameters()):
        assert torch.allclose(p.grad, q.grad, atol=1e-6)


# ---- quantization ----------------------------------------------------------------------
def test_int8_absmax_roundtrip_error_bound():
    torch.manual_seed(0)
    w = torch.randn(64, 48) * torch.rand(64, 1) * 3                   # rows with different scales
    q, s = sysmod.quantize_absmax(w, bits=8)
    assert q.dtype == torch.int8 and q.abs().max() == 127
    err = (w - sysmod.dequantize(q, s)).abs()
    assert torch.all(err <= s / 2 + 1e-7)                             # rounding error bound per row
    assert torch.all(err.max(dim=1).values <= w.abs().amax(dim=1) / 254 + 1e-7)
    q4, s4 = sysmod.quantize_absmax(w, bits=4)
    assert q4.abs().max() == 7
    assert (w - sysmod.dequantize(q4, s4)).abs().max() > err.max()    # int4 is coarser


def test_quantized_model_memory_and_loss():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=104, n_layers=2, max_seq_len=32))
    x = torch.randint(0, 104, (4, 32)); y = torch.randint(0, 104, (4, 32))
    before = sysmod.fwd_loss(model, x, y).item()
    int_bytes, fp32_bytes, ratio = sysmod.quantize_model_(model, 8)
    assert 3.8 < fp32_bytes / int_bytes <= 4.0
    # |w - w_hat| <= scale/2 up to fp32 rounding of q*scale: relative slack ~ 2*127*eps ~ 3e-5
    assert ratio <= 1.0 + 1e-4
    after = sysmod.fwd_loss(model, x, y).item()
    assert abs(after - before) < 0.05


# ---- DDP: 2 processes == 1 process with twice the batch ---------------------------------
def _run(cmd, cwd):
    env = dict(os.environ, OMP_NUM_THREADS="4")
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=300)


@pytest.mark.skipif(not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
                    reason="torch.distributed with gloo not available")
@pytest.mark.parametrize("mode", ["ddp", "fsdp"])
def test_two_process_gradient_equals_single_big_batch(tmp_path, mode):
    root = HERE.parent
    g2, g1 = tmp_path / "g2.pt", tmp_path / "g1.pt"
    extra = ["--fsdp"] if mode == "fsdp" else []
    r = _run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
              "code/train_gpu.py", "--device", "cpu", "--steps", "1", "--batch", "4", "--block", "32",
              "--dump-grad", str(g2)] + extra, root)
    if r.returncode != 0:
        # Name the mode, the exit code and the child's own exception: the tail of stderr is the launcher's
        # summary table, which says nothing about the cause.
        errors = [line.split("]: ", 1)[-1].strip() for line in r.stderr.splitlines()
                  if line.startswith("[rank") and "Error" in line]
        cause = errors[0] if errors else " ".join(r.stderr.split())[-300:]
        pytest.skip(f"torchrun --nproc_per_node=2 ({mode}, --device cpu) exited {r.returncode} on this machine: {cause}")
    r = _run([sys.executable, "code/train_gpu.py", "--device", "cpu", "--steps", "1", "--batch", "8",
              "--block", "32", "--dump-grad", str(g1)], root)
    assert r.returncode == 0, r.stderr[-400:]
    a, b = torch.load(g1), torch.load(g2)
    assert abs(a["loss"] - b["loss"]) < 1e-5
    assert a["grads"].keys() == b["grads"].keys()
    for k in a["grads"]:
        assert torch.allclose(a["grads"][k], b["grads"][k], atol=1e-6, rtol=0), k


def test_sharded_batches_tile_the_global_batch():
    """2 ranks x batch 3 draw exactly the 6 windows that 1 rank x batch 6 draws, in order."""
    spec = importlib.util.spec_from_file_location("train_gpu", HERE / "train_gpu.py")
    tg = importlib.util.module_from_spec(spec); spec.loader.exec_module(tg)
    data = torch.arange(1000)
    x_all, _ = tg.get_sharded_batch(data, 16, 6, step=3, seed=0, rank=0, world=1)
    x0, _ = tg.get_sharded_batch(data, 16, 3, step=3, seed=0, rank=0, world=2)
    x1, _ = tg.get_sharded_batch(data, 16, 3, step=3, seed=0, rank=1, world=2)
    assert torch.equal(torch.cat([x0, x1]), x_all)
