"""CPU-only mathematical and mask regression tests."""
import sys
from pathlib import Path
import pytest
import torch
sys.path.insert(0,str(Path(__file__).parent))
from policy_gradient import distribution_stats, reinforce_loss, leave_one_out
from ppo_min import gae, clipped_surrogate
from grpo_min import group_normalize, grpo_loss
from toy_env import TinyPolicy, train_reinforce


def test_score_function_matches_exact_expected_reward_derivative():
    z = torch.tensor([.5,.3,.2],dtype=torch.float64).log().requires_grad_()
    r = torch.tensor([2.,0.,-1.],dtype=torch.float64)
    p = z.softmax(-1)
    exact = torch.autograd.grad(p@r,z,retain_graph=True)[0]
    objective = (p.detach()*(r-.8)*z.log_softmax(-1)).sum()
    estimate = torch.autograd.grad(objective,z)[0]
    assert torch.allclose(exact,estimate,atol=1e-12)


def test_leave_one_out_unbiased_by_exhaustive_two_sample_enumeration():
    p = torch.tensor([.5,.3,.2],dtype=torch.float64)
    r = torch.tensor([2.,0.,-1.],dtype=torch.float64)
    scores = torch.eye(3,dtype=torch.float64)-p
    total = torch.zeros(3,dtype=torch.float64)
    for i in range(3):
        for j in range(3):
            adv = leave_one_out(torch.stack([r[i],r[j]])[None])[0]
            total += p[i]*p[j]*(adv[0]*scores[i]+adv[1]*scores[j])/2
    assert torch.allclose(total,p*(r-p@r),atol=1e-12)


def test_self_including_baseline_has_finite_group_shrinkage():
    p = torch.tensor([.5,.5],dtype=torch.float64)
    r = torch.tensor([0.,1.],dtype=torch.float64)
    scores = torch.eye(2,dtype=torch.float64)-p
    total = torch.zeros(2,dtype=torch.float64)
    for i in range(2):
        for j in range(2):
            mean = (r[i]+r[j])/2
            total += p[i]*p[j]*((r[i]-mean)*scores[i]+(r[j]-mean)*scores[j])/2
    assert torch.allclose(total,.5*p*(r-p@r),atol=1e-12)


def test_terminal_gae_lambda_one_is_return_minus_value():
    r = torch.tensor([[0.,0.,1.]],dtype=torch.float64)
    v = torch.tensor([[.4,.5,.6,0.]],dtype=torch.float64)
    a,target = gae(r,v,lam=1.)
    assert torch.allclose(a,1-v[:,:-1],atol=1e-12)
    assert torch.allclose(target,torch.ones_like(target),atol=1e-12)


def test_gae_zero_and_bootstrap():
    r = torch.tensor([[1.,2.]])
    v = torch.tensor([[.2,.3,.7]])
    a,_ = gae(r,v,gamma=.9,lam=0.)
    assert torch.allclose(a,r+.9*v[:,1:]-v[:,:-1])


@pytest.mark.parametrize("adv,ratio,expected",[(2.,1.5,2.4),(-2.,.6,-1.6),(-2.,1.5,-3.),(2.,.6,1.2)])
def test_ppo_clips_only_helpful_direction(adv,ratio,expected):
    out = clipped_surrogate(torch.tensor(ratio).log(),torch.tensor(0.),torch.tensor(adv))
    assert float(out) == pytest.approx(expected,abs=1e-6)


def test_group_normalization_zero_variance_and_std_convention():
    r = torch.tensor([[1.,1.,0.,0.],[0.,0.,0.,0.]])
    a = group_normalize(r)
    assert torch.isfinite(a).all()
    assert torch.equal(a[1],torch.zeros(4))
    assert torch.allclose(a[0],torch.tensor([.866025,.866025,-.866025,-.866025]),atol=2e-6)
    with pytest.raises(ValueError): group_normalize(torch.zeros(3,1))


def test_mask_removes_padding_and_uses_equal_response_weight():
    new = torch.zeros(2,4,requires_grad=True)
    mask = torch.tensor([[1.,1.,0.,0.],[1.,1.,1.,0.]])
    loss = grpo_loss(new,new.detach(),torch.tensor([1.,-1.]),mask,torch.zeros_like(new),0.)
    loss.backward()
    assert torch.equal(new.grad[mask==0],torch.zeros(3))
    assert new.grad[0,:2].sum().item() == pytest.approx(-.5)
    assert new.grad[1,:3].sum().item() == pytest.approx(.5)


def test_exact_categorical_kl_and_k3_expectation():
    p = torch.tensor([.7,.2,.1],dtype=torch.float64)
    q = torch.tensor([.5,.3,.2],dtype=torch.float64)
    _,kl = distribution_stats(p.log(),q.log())
    ratio = q/p
    assert torch.allclose(kl,p@(ratio-ratio.log()-1),atol=1e-12)
    _,zero = distribution_stats(p.log(),p.log())
    assert abs(float(zero)) < 1e-12


def test_advantages_detached_from_reward_and_reference():
    logp = torch.zeros(2,3,requires_grad=True)
    reward = torch.ones(2,requires_grad=True)
    reinforce_loss(logp,reward).backward()
    assert reward.grad is None


def test_reinforce_improves_count_in_short_cpu_run():
    torch.manual_seed(0)
    policy = TinyPolicy(horizon=3)
    hist = train_reinforce(policy,steps=20)
    assert hist[-1]["reward"] > 2.0
    assert policy.logits.device.type == "cpu"
