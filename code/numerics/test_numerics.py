"""CPU-only checks of mathematical contracts, including failure detection."""
import math
import numpy as np
import pytest
import torch
from float_formats import fields, nvfp4_example
from error_experiments import gamma,kahan,serial_dot
from mixed_precision_train import TinyDynamicScaler
from nan_hunter import check_finite,install_hooks,BadLog


def test_bit_fields_decode_known_value():
    for dtype, fraction in [(torch.float32,'101'+'0'*20),(torch.bfloat16,'101'+'0'*4)]:
        assert fields(6.5,dtype)==('0','10000001',fraction)


def test_epsilon_and_subnormal_are_different():
    for dtype in [torch.float32,torch.bfloat16,torch.float16]:
        f = torch.finfo(dtype)
        one = torch.tensor(1.,dtype=dtype)
        assert torch.nextafter(one,one*2).item()-1 == f.eps
        assert 0 < torch.nextafter(torch.tensor(0.,dtype=dtype),one).item() < f.tiny


def test_serial_fp32_dot_respects_bound():
    torch.manual_seed(0)
    a,b = torch.randn(1024),torch.randn(1024)  # (1024,), (1024,)
    ref = (a.double()*b.double()).sum().item()
    bound = gamma(len(a),2**-24)*(a.double()*b.double()).abs().sum().item()
    assert abs(serial_dot(a,b,torch.float32)-ref)<=bound
    assert math.isinf(gamma(1024,2**-8))


def test_kahan_recovers_small_terms():
    x = np.array([1e8]+[1.]*10000+[-1e8],dtype=np.float32)  # (10002,)
    assert kahan(x)==10000.
    assert float(np.cumsum(x)[-1])==0.


def test_stability_reformulations():
    x = torch.tensor([100.,101.])  # (2,)
    assert not torch.isfinite(x.exp()/x.exp().sum()).all()
    assert torch.isfinite(x.softmax(0)).all()
    y = torch.tensor([10000.,10001.,10002.])  # (3,)
    assert (y.square().mean()-y.mean().square()).item()!=pytest.approx(2/3)
    assert ((y-y.mean())**2).mean().item()==pytest.approx(2/3)


def test_fp16_overflow_bf16_range():
    a = torch.full((2,2),200.,dtype=torch.float16)  # (2,2)
    assert torch.isinf(a@a).all()
    assert torch.isfinite(a.bfloat16()@a.bfloat16()).all()
    assert torch.tensor(1e-8,dtype=torch.float16).item()==0


def test_dynamic_scaler_matches_torch_skip_and_growth():
    p,q = [torch.nn.Parameter(torch.tensor(1.)) for _ in range(2)]  # scalars
    op,oq = torch.optim.SGD([p],lr=.1),torch.optim.SGD([q],lr=.1)
    tiny = TinyDynamicScaler()
    standard = torch.amp.GradScaler('cpu',init_scale=128.,growth_interval=2)
    for inject in [False,False,True,False]:
        op.zero_grad();oq.zero_grad()
        (p.square()/2*tiny.scale).backward()
        standard.scale(q.square()/2).backward()
        if inject:
            p.grad.fill_(float('inf'));q.grad.fill_(float('inf'))
        before = p.detach().clone()
        applied = tiny.step(op)
        standard.step(oq);standard.update()
        assert p.item()==q.item()
        assert tiny.scale==standard.get_scale()
        if inject:
            assert not applied and torch.equal(before,p)


def test_fp4_scaled_decode():
    x,q,restored = nvfp4_example()
    assert torch.equal(x,restored)
    assert q.max().item()==6


def test_nonfinite_hooks_and_removal():
    model = torch.nn.Sequential(BadLog())
    handles = install_hooks(model)
    with pytest.raises(FloatingPointError,match='output'):
        model(torch.tensor([0.]))
    for h in handles:
        h.remove()
    assert torch.isneginf(model(torch.tensor([0.]))).all()
    with pytest.raises(FloatingPointError):
        check_finite('nested',{'x':[torch.tensor(float('nan'))]})


def test_master_weights_preserve_small_updates():
    a,b = torch.tensor(1.),torch.tensor(1.,dtype=torch.bfloat16)
    for _ in range(100):
        a-=.001;b-=.001
    assert a.item()==pytest.approx(.9,abs=2e-6)
    assert b.item()==1.
