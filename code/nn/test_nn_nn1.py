"""Mathematical and state tests; no dataset downloads in CPU pytest."""
import importlib.util
import os
from pathlib import Path
import pytest
import torch
from torch import nn
from torch.nn import functional as F

spec=importlib.util.spec_from_file_location('nn1',Path(__file__).with_name('nn1.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


@pytest.fixture(autouse=True)
def _figures_to_temp(tmp_path, monkeypatch):
    """Tests must not overwrite the tracked tutorial/figures/nn/*.png; send figures to a temp dir."""
    monkeypatch.setattr(m, 'FIG', tmp_path / 'figures')


def test_three_layer_manual_matches_autograd():
    x,y,ws,bs=m.audit_fixture()
    loss,manual=m.manual_mlp(x,y,ws,bs)
    automatic=torch.autograd.grad(loss,[p for pair in zip(ws,bs) for p in pair])
    for a,b in zip(automatic,[p for pair in manual for p in pair]):
        torch.testing.assert_close(a,b,rtol=1e-12,atol=1e-12)


def test_full_gradient_numerical_and_negative_controls():
    result=m.backprop()
    primary=next(r for r in result['sweep'] if r['epsilon']==1e-5)
    assert primary['scaled_error']<1
    assert all(v>1 for v in result['negative_controls'].values())
    assert result['hand']['weight_gradients']==[72.,54.,30.]
    assert result['hand']['bias_gradients']==[36.,18.,6.]
    assert result['hand']['fd_max_abs'] < 1e-7


@pytest.mark.parametrize('axis',[0,1])
def test_normalization_backward(axis):
    torch.manual_seed(4)
    x=torch.randn(3,4,dtype=torch.float64,requires_grad=True)
    gamma=torch.randn(4,dtype=torch.float64);g=torch.randn_like(x)
    h=(x-x.mean(axis,keepdim=True))/(x.var(axis,unbiased=False,keepdim=True)+.03).sqrt()
    expected,=torch.autograd.grad((h*gamma*g).sum(),x)
    torch.testing.assert_close(m.norm_backward(x,g,gamma,axis,.03),expected,atol=1e-12,rtol=1e-12)


def test_softmax_ce_gradient_and_shift():
    z=torch.tensor([[1.,-2.,.5],[0.,1.,3.]],dtype=torch.float64,requires_grad=True);y=torch.tensor([2,0])
    loss=F.cross_entropy(z,y);g,=torch.autograd.grad(loss,z)
    expected=(z.softmax(1)-F.one_hot(y,3))/2
    torch.testing.assert_close(g,expected)
    torch.testing.assert_close(F.cross_entropy(z+1000,y),loss)


def test_mean_reduction_duplicate_batch():
    x,y,ws,bs=m.audit_fixture()
    _,ga=m.manual_mlp(x,y,ws,bs)
    _,gb=m.manual_mlp(x.repeat(2,1),y.repeat(2,1),ws,bs)
    for a,b in zip([g for pair in ga for g in pair],[g for pair in gb for g in pair]):torch.testing.assert_close(a,b)


def test_bn_state_and_eval_independence():
    model=nn.BatchNorm1d(2,momentum=.1,affine=False)
    x=torch.tensor([[1.,3.],[5.,7.]])
    model(x)
    torch.testing.assert_close(model.running_mean,torch.tensor([.3,.5]))
    torch.testing.assert_close(model.running_var,torch.tensor([1.7,1.7]))
    model.eval();before=model.running_mean.clone()
    y=x.clone();y[1]=100
    torch.testing.assert_close(model(x)[0],model(y)[0])
    torch.testing.assert_close(before,model.running_mean)


def test_dropout_expectation_exact_enumeration():
    # Bernoulli retention q=.5: exhaustive finite law, not a loose random test.
    x=torch.tensor([2.,-3.]);zero=torch.zeros_like(x)
    torch.testing.assert_close(.5*zero+.5*(x/.5),x)
    layer=nn.Dropout(.5).eval();torch.testing.assert_close(layer(x),x)


def test_residual_can_cancel():
    x=torch.tensor([2.,3.],requires_grad=True)
    y=x+(-x);g,=torch.autograd.grad(y.sum(),x)
    torch.testing.assert_close(g,torch.zeros_like(x))


def test_decoupled_decay_differs_from_adam_l2():
    a=nn.Parameter(torch.tensor([1.,2.]));b=nn.Parameter(a.detach().clone())
    oa=torch.optim.Adam([a],lr=.01,weight_decay=.1)
    ob=torch.optim.AdamW([b],lr=.01,weight_decay=.1)
    a.grad=torch.zeros_like(a);b.grad=torch.zeros_like(b);oa.step();ob.step()
    assert not torch.allclose(a,b)
    torch.testing.assert_close(b,torch.tensor([.999,1.998]))


@pytest.mark.skipif(os.environ.get('NN1_GPU_TEST')!='1',reason='opt in under flock .gpu.lock; CPU suite never probes CUDA')
def test_gpu_training_smoke():
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    m.seed(0);x,y=m.task2d('cuda',128);model=m.MLP(2,[16],2).cuda()
    initial=F.cross_entropy(model(x),y).item()
    result=m.fit2d(model,x,y,x,y,steps=40)
    assert result['loss']<initial


def test_cpu_tiny_training_path():
    m.seed(0)
    x,y=m.task2d('cpu',128)
    model=m.MLP(2,[16],2)
    initial=F.cross_entropy(model(x),y).item()
    result=m.fit2d(model,x,y,x,y,steps=40)
    assert result['loss']<initial


def test_import_keeps_matplotlib_cache_out_of_repo():
    """Importing nn1 (as pytest collection does) must not write under work/ or anywhere in the tree."""
    import subprocess, sys
    env={k:v for k,v in os.environ.items() if k!='MPLCONFIGDIR'}
    code=("import importlib.util,os,sys;s=importlib.util.spec_from_file_location('nn1',sys.argv[1]);"
          "x=importlib.util.module_from_spec(s);s.loader.exec_module(x);print(os.environ['MPLCONFIGDIR'])")
    out=subprocess.run([sys.executable,'-c',code,str(Path(__file__).with_name('nn1.py'))],
                       env=env,capture_output=True,text=True,check=True).stdout.strip()
    cache=Path(out).resolve()
    assert m.ROOT not in cache.parents and cache!=m.ROOT, cache
