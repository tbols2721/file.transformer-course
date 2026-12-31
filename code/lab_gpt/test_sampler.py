"""Boundary support and RNG contracts for the lab-GPT sampler family."""
import sys
from pathlib import Path
import pytest
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_gpt import get_batch
from nvidia.ch32_common import get_batch_cpu, get_batch_device
from nvidia.multigpu_train import canonical_batch
from train_gpu import get_sharded_batch

SAMPLERS = [get_batch, get_batch_cpu, get_batch_device,
            lambda d, t, b: canonical_batch(d, t, b, 0, 7, 0, 1, 1),
            lambda d, t, b: get_sharded_batch(d, t, b, 0, 7, 0, 1)]

@pytest.mark.parametrize('n,t', [(6, 4), (5, 4), (2, 1), (7, 1)])
@pytest.mark.parametrize('sample', SAMPLERS)
def test_complete_legal_support(monkeypatch, n, t, sample):
    def enumerate_starts(high, size, **kwargs):
        assert high == n - t
        assert size == (n - t,)
        return torch.arange(high, device=kwargs.get('device', 'cpu'))
    monkeypatch.setattr(torch, 'randint', enumerate_starts)
    x, y = sample(torch.arange(n), t, n - t)
    expected = torch.arange(n).unfold(0, t + 1, 1)
    assert x.shape == y.shape == (n - t, t)
    assert x.dtype == y.dtype == torch.long
    assert torch.equal(x, expected[:, :-1])
    assert torch.equal(y, expected[:, 1:])
    assert y[-1, -1].item() == n - 1

@pytest.mark.parametrize('sample', [get_batch, get_batch_cpu, get_batch_device])
def test_seeded_recipe_and_rng_isolation(sample):
    data = torch.arange(101)
    torch.manual_seed(17)
    state = torch.get_rng_state().clone()
    x, y = sample(data, 8, 12, generator=torch.Generator().manual_seed(9))
    assert torch.equal(torch.get_rng_state(), state)
    starts = torch.randint(93, (12,), generator=torch.Generator().manual_seed(9))
    assert torch.equal(x[:, 0], starts)
    assert torch.equal(y, x + 1)
    xx, yy = sample(data, 8, 12, generator=torch.Generator().manual_seed(9))
    assert torch.equal(x, xx) and torch.equal(y, yy)
    torch.manual_seed(23)
    a = sample(data, 8, 12)
    torch.manual_seed(23)
    b = sample(data, 8, 12)
    assert all(torch.equal(u, v) for u, v in zip(a, b))
