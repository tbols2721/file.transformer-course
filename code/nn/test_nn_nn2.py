"""Independent numerical and semantic checks; CUDA needs explicit opt-in and flock."""
import os
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from nn2 import out_size, receptive_field, manual_filter_grad, rnn_manual, additive, causal_conv, graph_mean, sgns, TinyCNN, CopyNet

torch.set_num_threads(4)

@pytest.mark.parametrize('length,k,s,p,d',[(9,3,2,1,2),(5,3,1,0,1),(8,2,3,2,2)])
def test_output_geometry(length,k,s,p,d):
    y=F.conv1d(torch.ones(1,1,length),torch.ones(1,1,k),stride=s,padding=p,dilation=d)
    assert y.shape[-1]==out_size(length,k,s,p,d)


def test_invalid_geometry():
    with pytest.raises(ValueError): out_size(2,5)
    with pytest.raises(ValueError): out_size(5,2,0)


def test_filter_gradient_signed_seed_and_finite_difference():
    torch.manual_seed(31)
    x=torch.randn(5,5,dtype=torch.float64)
    k=torch.randn(3,3,dtype=torch.float64,requires_grad=True)
    seed=torch.tensor([[1.,-2.,1.],[.3,1.,-.7],[2.,0.,-1.]],dtype=x.dtype)
    loss=lambda kernel:(F.conv2d(x[None,None],kernel[None,None])[0,0]*seed).sum()
    auto=torch.autograd.grad(loss(k),k)[0]
    manual=manual_filter_grad(x,seed)
    torch.testing.assert_close(manual,auto,atol=1e-12,rtol=1e-12)
    for eps in [1e-4,1e-5,1e-6]:
        numerical=torch.empty_like(k)
        for i in range(3):
            for j in range(3):
                delta=torch.zeros_like(k); delta[i,j]=eps
                numerical[i,j]=(loss(k.detach()+delta)-loss(k.detach()-delta))/(2*eps)
        torch.testing.assert_close(manual,numerical,atol=1e-8,rtol=1e-5)
    # Negative controls: reversed sign and overwritten final spatial contribution.
    assert not torch.allclose(manual,-auto)
    wrong=x[2:5,2:5]*seed[-1,-1]
    assert not torch.allclose(wrong,auto)


def test_transpose_adjoint_with_shape_remainder():
    torch.manual_seed(2)
    x=torch.randn(1,2,8,dtype=torch.float64); k=torch.randn(3,2,3,dtype=x.dtype)
    y=F.conv1d(x,k,stride=2,padding=1); seed=torch.randn_like(y)
    reverse=F.conv_transpose1d(seed,k,stride=2,padding=1,output_padding=1)
    torch.testing.assert_close((y*seed).sum(),(x*reverse).sum(),atol=1e-12,rtol=1e-12)


def test_receptive_field_holes():
    assert receptive_field([(3,2,1),(3,1,2)])==(11,2)
    support={a+2*(2*b) for a in range(3) for b in range(3)}
    assert max(support)-min(support)+1==11 and 3 not in support


def test_rnn_full_bptt_nonsquare_multiple_seeds():
    torch.manual_seed(9)
    arrays=[torch.randn(*s,dtype=torch.float64,requires_grad=True) for s in [(4,2),(2,3),(3,3),(3,),(3,)]]
    x,wx,wh,b,h0=arrays; seeds=torch.randn(4,3,dtype=torch.float64)
    states,manual=rnn_manual(*arrays,seeds)
    auto=torch.autograd.grad((states*seeds).sum(),arrays)
    for a,g in zip(auto,manual): torch.testing.assert_close(a,g,atol=1e-12,rtol=1e-12)
    assert not torch.allclose(manual[2],torch.outer(states[-2],seeds[-1]*(1-states[-1]**2)))


def test_additive_attention_gradcheck():
    torch.manual_seed(5)
    args=[torch.randn(*s,dtype=torch.float64,requires_grad=True) for s in [(2,),(3,2),(3,2),(2,4),(2,4),(4,)]]
    assert torch.autograd.gradcheck(lambda *a:additive(*a)[0],tuple(args))
    context,alpha=additive(*args)
    torch.testing.assert_close(alpha.sum(),torch.tensor(1.,dtype=torch.float64))


def test_causal_future_intervention():
    torch.manual_seed(4)
    x=torch.randn(2,3,12); k=torch.randn(4,3,3)
    changed=x.clone(); changed[:,:,7:]+=100
    torch.testing.assert_close(causal_conv(x,k,2)[:,:,:7],causal_conv(changed,k,2)[:,:,:7])


def test_graph_permutation():
    torch.manual_seed(1)
    x=torch.randn(4,3); adj=torch.tensor([[0.,1.,0.,0.],[1.,0.,1.,0.],[0.,1.,0.,1.],[0.,0.,1.,0.]])
    p=torch.tensor([2,0,3,1])
    torch.testing.assert_close(graph_mean(x[p],adj[p][:,p]),graph_mean(x,adj)[p])


def test_sgns_gradient_and_repeated_lookup():
    torch.manual_seed(8)
    args=tuple(torch.randn(*s,dtype=torch.float64,requires_grad=True) for s in [(2,3),(2,3),(2,4,3)])
    assert torch.autograd.gradcheck(sgns,args)
    e=nn.Embedding(3,2); e(torch.tensor([1,1,2])).sum().backward()
    torch.testing.assert_close(e.weight.grad,torch.tensor([[0.,0.],[2.,2.],[1.,1.]]))


def test_batchnorm_eval_state_frozen():
    bn=nn.BatchNorm2d(2); bn(torch.randn(3,2,4,4)); bn.eval()
    old=bn.running_mean.clone(); bn(torch.randn(3,2,4,4)+50)
    torch.testing.assert_close(old,bn.running_mean)

@pytest.mark.parametrize('residual,bn',[(False,False),(True,False),(False,True),(True,True)])
def test_vision_train_step(residual,bn):
    model=TinyCNN(residual,bn); logits=model(torch.randn(2,3,32,32))
    assert logits.shape==(2,10)
    F.cross_entropy(logits,torch.tensor([1,7])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

@pytest.mark.parametrize('attention',[False,True])
def test_copy_greedy_and_training_shapes(attention):
    model=CopyNet(attention); src=torch.tensor([[1,2,3],[4,2,1]])
    for teacher in [False,True]:
        logits,weights=model(src,teacher)
        assert logits.shape==(2,3,9)
        if attention: torch.testing.assert_close(weights.sum(-1),torch.ones(2,3))

@pytest.mark.skipif(os.environ.get('NN2_GPU_TEST')!='1',reason='opt-in CUDA test must run under flock')
def test_cuda_training_smoke():
    assert torch.cuda.is_available()
    model=TinyCNN().cuda(); loss=model(torch.zeros(2,3,32,32,device='cuda')).square().mean()
    loss.backward(); assert torch.isfinite(loss)
