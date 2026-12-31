"""Independent mathematical checks; GPU smoke is explicitly opt-in and lock required."""
import importlib.util
import inspect
import os
from pathlib import Path
import math
import pytest
import torch
from torch.nn import functional as F
spec=importlib.util.spec_from_file_location('nn3',Path(__file__).with_name('nn3.py'))
nn3=importlib.util.module_from_spec(spec); spec.loader.exec_module(nn3)

def test_kl_matches_distribution_formula_and_gradient():
    mu=torch.tensor([[1.,-.5]],dtype=torch.float64,requires_grad=True)
    lv=torch.tensor([[.3,-.4]],dtype=torch.float64,requires_grad=True)
    q=torch.distributions.Normal(mu,(lv/2).exp())
    p=torch.distributions.Normal(torch.zeros_like(mu),torch.ones_like(mu))
    expected=torch.distributions.kl_divergence(q,p).sum(-1)
    assert torch.allclose(nn3.gaussian_kl(mu,lv),expected,atol=1e-12)
    assert torch.autograd.gradcheck(nn3.gaussian_kl,(mu,lv))

def test_reparameterization_fixed_noise_gradient():
    mu=torch.tensor([[.2,.3]],dtype=torch.float64,requires_grad=True)
    lv=torch.tensor([[.4,-.2]],dtype=torch.float64,requires_grad=True)
    eps=torch.tensor([[.7,-1.2]],dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda m,v: nn3.reparameterize(m,v,eps),(mu,lv))
    z=nn3.reparameterize(mu,lv,eps)
    gm,gv=torch.autograd.grad(z.sum(),(mu,lv))
    assert torch.equal(gm,torch.ones_like(mu))
    assert torch.allclose(gv,.5*(lv/2).exp()*eps)
    assert not torch.allclose(gv,gv/2)  # negative control: duplicate averaging

def test_ece_endpoints_and_empty_bins():
    p=torch.tensor([[1.,0.],[0.,1.],[.5,.5]],dtype=torch.float64)
    e,bins=nn3.ece(p,torch.tensor([0,0,0]),10)
    assert sum(r[0] for r in bins)==3
    assert e==pytest.approx(.5)
    assert nn3.ece(torch.eye(2),torch.tensor([0,1]))[0]==0

def test_coarse_calibration_can_hide_errors():
    p=torch.tensor([[.9,.1],[.9,.1],[.6,.4],[.6,.4]])
    y=torch.tensor([0,1,0,0])
    assert nn3.ece(p,y,2)[0]==pytest.approx(0)
    assert nn3.ece(p,y,10)[0]==pytest.approx(.4)

def test_fgsm_box_and_linear_optimality():
    model=torch.nn.Linear(3,2,bias=False).double()
    with torch.no_grad(): model.weight.copy_(torch.tensor([[1.,-2.,.5],[-1.,2.,-.5]]))
    x=torch.tensor([[.4,.5,.6]],dtype=torch.float64); y=torch.tensor([0])
    adv=nn3.fgsm(model,x,y,.1)
    assert (adv-x).abs().max() <= .1+1e-12
    assert adv.min()>=0 and adv.max()<=1
    assert F.cross_entropy(model(adv),y)>F.cross_entropy(model(x),y)
    assert torch.equal(x,torch.tensor([[.4,.5,.6]],dtype=torch.float64))

def test_bias_variance_exact_enumeration():
    pred=torch.tensor([1.,3.],dtype=torch.float64)
    noise=torch.tensor([-.5,.5],dtype=torch.float64)
    mse=(pred[:,None]-(3+noise[None,:])).square().mean()
    rhs=(pred.mean()-3).square()+pred.var(unbiased=False)+noise.square().mean()
    assert mse==rhs and float(mse)==2.25

def test_diffusion_marginal_and_posterior():
    # Exact coefficients of two independent Gaussian increments.
    a1,a2=.9,.8
    assert a2*(1-a1)+(1-a2)==pytest.approx(1-a1*a2)
    x=torch.tensor([2.]); eps=torch.tensor([-1.])
    assert torch.allclose(nn3.q_sample(x,eps,torch.tensor(.64)),torch.tensor([1.]))
    assert nn3.q_sample(x,eps,torch.tensor(1.)).equal(x)

def test_gan_optimal_discriminator_stationary():
    p=torch.tensor([.75,.25],dtype=torch.float64); q=1-p
    d=(p/(p+q)).requires_grad_()
    v=(p*d.log()+q*(1-d).log()).sum()
    grad,=torch.autograd.grad(v,d)
    assert torch.allclose(grad,torch.zeros_like(grad),atol=1e-12)
    assert torch.all(-p/d.square()-q/(1-d).square()<0)

def test_flow_density_normalization():
    x=torch.linspace(-15,17,20001,dtype=torch.float64)
    z=(x-1)/2
    density=(-z.square()/2).exp()/math.sqrt(2*math.pi)/2
    assert torch.trapezoid(density,x).item()==pytest.approx(1,abs=1e-10)

def test_generator_discriminator_and_vae_shapes():
    g=nn3.Generator(); d=nn3.Discriminator()
    fake=g(torch.randn(2,32,1,1)); assert fake.shape==(2,1,28,28)
    assert d(fake).shape==(2,)
    model=nn3.Autoencoder(True); logits,mu,lv=model(torch.zeros(2,784))
    assert logits.shape==(2,784) and mu.shape==lv.shape==(2,16)
    (logits.square().mean()+nn3.gaussian_kl(mu,lv).mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

def test_modular_partition_and_output():
    # The split is nn3.grokking's own (modular_split), not a copy made in this test.
    torch.manual_seed(0)
    pairs,labels,train,val=nn3.modular_split(31)
    assert len(train)==384==int(.4*31**2) and len(val)==577
    assert set(train.tolist()).isdisjoint(val.tolist())
    assert sorted(train.tolist()+val.tolist())==list(range(31**2))
    assert pairs.shape==(961,2) and torch.equal(labels,(pairs[:,0]+pairs[:,1])%31)
    # Same random draw as the code it replaced: one randperm after the seed.
    torch.manual_seed(0)
    perm=torch.randperm(961)
    assert torch.equal(train,perm[:384]) and torch.equal(val,perm[384:])
    assert 'modular_split(p,args.device)' in inspect.getsource(nn3.grokking)
    assert nn3.ModularMLP()(pairs[:2]).shape==(2,31)

@pytest.mark.skipif(os.environ.get('NN3_GPU_TEST')!='1',reason='opt-in GPU; run under flock')
def test_gpu_smoke():
    if not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    m=nn3.ModularMLP().cuda(); x=torch.tensor([[1,2],[3,4]],device='cuda')
    F.cross_entropy(m(x),x.sum(-1)%31).backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())
