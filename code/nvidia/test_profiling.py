"""
Tests for Chapter 32's scripts. CPU-only, a few seconds:
    OMP_NUM_THREADS=4 python -m pytest code/nvidia/test_profiling.py -q
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ch32_common import (PRESETS, autocast_ctx, build, flops_per_token, get_batch_cpu, get_batch_device,  # noqa: E402
                         make_opt, train_step, use_sdpa)

torch.set_num_threads(4)


class Args:
    def __init__(self, **kw):
        self.config, self.batch, self.block, self.seed = "1.1M", None, None, 0
        self.data = str(HERE.parent.parent / "paper" / "attention_is_all_you_need.txt")
        self.__dict__.update(kw)


def test_flops_per_token_matches_chapter_22_5():
    model, _, cfg, preset = build(Args(), "cpu")
    assert model.num_params() == 1_120_896                                   # 6N = 6,725,376 (Chapter 22.5)
    assert flops_per_token(model, cfg, 128) == 7_905_024                    # 6N + 12 L T d


def test_sdpa_attention_equals_hand_written_with_and_without_cache():
    torch.manual_seed(0)
    model, train, cfg, preset = build(Args(), "cpu")
    x, _ = get_batch_cpu(train, 32, 3, generator=torch.Generator().manual_seed(1))   # (3, 32)
    with torch.no_grad():
        ref = model(x)                                                       # (3, 32, V) hand-written attention
        use_sdpa(model)
        out = model(x)
        assert torch.allclose(ref, out, atol=1e-5), (ref - out).abs().max()
        cache = model.new_cache()                                            # prefill 31 tokens, decode 1
        model(x[:, :31], cache)
        last = model(x[:, 31:], cache)[:, -1]                                # (3, V)
        assert torch.allclose(ref[:, -1], last, atol=1e-5)
        assert cache[0]["k"].shape == (3, cfg.n_kv_heads, 32, cfg.d_model // cfg.n_heads)


def test_get_batch_device_is_shifted_by_one():
    data = torch.arange(1000)
    x, y = get_batch_device(data, 16, 4, generator=torch.Generator().manual_seed(0))
    assert x.shape == (4, 16) and y.shape == (4, 16)
    assert torch.equal(y, x + 1)


def test_train_step_reduces_loss_and_returns_device_tensor():
    model, train, cfg, preset = build(Args(batch=8), "cpu")
    opt = make_opt(model)
    g = torch.Generator().manual_seed(0)
    losses = []
    for _ in range(12):
        x, y = get_batch_cpu(train, 128, 8, generator=g)
        loss = train_step(model, opt, x, y, autocast_ctx("cpu", bf16=False))
        assert isinstance(loss, torch.Tensor) and loss.dim() == 0 and not loss.requires_grad
        losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_profile_train_cpu_writes_chrome_trace(tmp_path):
    r = subprocess.run([sys.executable, str(HERE / "profile_train.py"), "--device", "cpu", "--config", "1.1M",
                        "--batch", "4", "--active", "1", "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "aten::mm" in r.stdout and "3_backward" in r.stdout
    traces = list(tmp_path.glob("*.pt.trace.json"))
    assert len(traces) == 1
    events = json.loads(traces[0].read_text())["traceEvents"]
    assert any(e.get("name") == "3_backward" for e in events)                # record_function label in the trace


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the CPU fallback message")
def test_memory_snapshot_needs_cuda_on_cpu():
    r = subprocess.run([sys.executable, str(HERE / "memory_snapshot.py"), "--device", "cpu"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "needs CUDA" in r.stdout


def test_presets_match_chapter_22_12():
    assert PRESETS["10M"]["d_model"] == 384 and PRESETS["10M"]["block"] == 512
    model, _, cfg, _ = build(Args(config="10M"), "cpu")
    assert model.num_params() == 9_482_112                                   # Chapter 22.12 Step 2
