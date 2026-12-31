import copy
import json
import os
from pathlib import Path
import torch
from .support import tiny
from lab_gpt.my_gpt import generate
from evals.train_checks import train, bounded_probe
import pytest

# The reviewed golden is tracked. CH60_GOLDEN=<path> points the test at a scratch copy so
# `--update-goldens` can be demonstrated without rewriting the reviewed reference.
GOLDEN = Path(os.environ.get('CH60_GOLDEN') or Path(__file__).with_name('goldens') / 'tiny_cpu.json')

def snapshot():
    m = tiny().eval()
    ids = torch.tensor([[1,2,3]])  # (B,T)
    with torch.no_grad():
        logits = m(ids)  # (B,T,V)
        tokens = generate(m, ids, 5, temperature=0)  # (B,T+5)
    return dict(torch_version=torch.__version__, logits=logits.tolist(), tokens=tokens.tolist())

def test_golden_logits_and_greedy_tokens(request):
    actual = snapshot()
    if request.config.getoption('--update-goldens'):
        GOLDEN.write_text(json.dumps(actual, indent=2)+'\n')
    expected = json.loads(GOLDEN.read_text())
    # CPU repeat variance measured separately; cross-platform allowance remains provisional.
    torch.testing.assert_close(torch.tensor(actual['logits']), torch.tensor(expected['logits']), atol=1e-6, rtol=1e-5)
    assert actual['tokens'] == expected['tokens']

def test_checkpoint_resume_next_update(tmp_path):
    model = tiny()
    opt = torch.optim.AdamW(model.parameters(), lr=.01)
    def step(m, o):
        x = torch.randint(0,16,(2,4))  # (B,T)
        o.zero_grad(set_to_none=True)
        loss = m(x).square().mean()  # scalar, deterministic objective given x
        loss.backward()
        o.step()
        return x, loss.detach()
    step(model,opt)
    path = tmp_path / 'checkpoint.pt'
    torch.save({'model':model.state_dict(), 'opt':opt.state_dict(), 'rng':torch.get_rng_state()},path)
    x, loss = step(model,opt)
    restored = tiny(9)
    other = torch.optim.AdamW(restored.parameters(),lr=.01)
    state = torch.load(path, weights_only=True)
    restored.load_state_dict(state['model'])
    other.load_state_dict(state['opt'])
    torch.set_rng_state(state['rng'])
    xx, ll = step(restored,other)
    assert torch.equal(x,xx) and torch.equal(loss,ll)
    for a,b in zip(model.parameters(),restored.parameters()):
        torch.testing.assert_close(a,b,atol=0,rtol=0)
    for key, slot in opt.state_dict()['state'].items():
        for name, value in slot.items():
            torch.testing.assert_close(value,other.state_dict()['state'][key][name],atol=0,rtol=0)

@pytest.mark.slow
def test_training_smoke_overfits_one_batch():
    train()

def test_oom_probe_classifies_only_allocator_failure():
    def oom(): raise torch.OutOfMemoryError('injected allocator failure')
    def bug(): raise RuntimeError('shape mismatch')
    assert bounded_probe(lambda: torch.empty(16)) == 'fits'
    assert bounded_probe(oom) == 'oom'
    with pytest.raises(RuntimeError,match='shape'): bounded_probe(bug)
