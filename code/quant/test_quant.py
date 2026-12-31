"""CPU-only mathematical checks; no model downloads or CUDA calls."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import pytest
import torch
from quantize_basics import quantize,dequantize,quantize_torch
from gptq_toy import obs_round
from perplexity_eval import shifted_nll

@pytest.mark.parametrize('bits',[3,4,8])
@pytest.mark.parametrize('layout',['tensor','channel','group'])
def test_error_bound_and_shape(bits,layout):
    w=np.random.default_rng(0).normal(size=(3,71))
    q=quantize(w,bits,layout,32);r=dequantize(q)
    assert r.shape==w.shape
    e=np.abs(r-w)
    if layout=='tensor': bound=q.scale.squeeze()/2
    elif layout=='channel':bound=q.scale/2
    else:bound=np.repeat(q.scale[:,:,0],32,axis=1)[:,:71]/2
    assert np.all(e<=bound+1e-12)

@pytest.mark.parametrize('symmetric',[False,True])
def test_zero_constant_and_affine(symmetric):
    for w in [np.zeros((2,7)),np.ones((2,7))*3,np.ones((2,7))*-3]:
        r=dequantize(quantize(w,4,'channel',symmetric=symmetric))
        np.testing.assert_allclose(r,w,atol=1e-12)
    q=quantize(np.array([[-1.,-.4,.2,1.]]),3,symmetric=False)
    np.testing.assert_array_equal(q.codes,[[0,3,5,7]])
    np.testing.assert_allclose(q.scale,[[2/7]])

@pytest.mark.parametrize('bits',[3,4,8])
def test_torch_matches_numpy_group(bits):
    w=np.random.default_rng(2).normal(size=(3,71)).astype(np.float32)
    _,_,r=quantize_torch(torch.from_numpy(w),bits,32)
    np.testing.assert_allclose(r.numpy(),dequantize(quantize(w,bits,'group',32)),atol=2e-7)

def test_smaller_groups_reduce_constructed_outlier_error():
    w=np.ones((2,64))*.1;w[0,0]=20
    tensor=dequantize(quantize(w,4,'tensor'))
    grouped=dequantize(quantize(w,4,'group',32))
    assert np.mean((w-grouped)**2)<np.mean((w-tensor)**2)

def test_obs_update_solves_constraint_and_beats_no_compensation():
    h=np.array([[2.,1.],[1.,2.]]);inv=np.linalg.inv(h);error=.05
    d=-error*inv[:,0]/inv[0,0]
    assert d[0]==pytest.approx(-error)
    assert .5*d@h@d==pytest.approx(error**2/(2*inv[0,0]))
    assert .5*d@h@d<.5*np.array([-error,0])@h@np.array([-error,0])

def test_obs_identity_inputs_equal_rtn():
    w=np.array([[.2,.9,-.5],[.3,-.9,.1]])
    q=obs_round(w,np.eye(3),bits=3)
    s=np.max(np.abs(w),axis=1,keepdims=True)/3
    np.testing.assert_allclose(q,np.rint(w/s)*s)

def test_ppl_shift_count_and_uniform_distribution():
    ids=torch.tensor([[0,1,2,1]])                      # (1,4)
    logits=torch.zeros(1,4,3)                        # (1,4,3)
    nll,n=shifted_nll(logits,ids)
    assert n==3
    assert np.exp(nll/n)==pytest.approx(3,rel=1e-6)
    # Last-position logits cannot affect the score: they predict an absent target.
    logits[:,-1]=100
    assert shifted_nll(logits,ids)==(nll,n)

def test_invalid_inputs():
    with pytest.raises(ValueError):quantize(np.array([[np.nan]]))
    with pytest.raises(ValueError):quantize(np.ones((2,3)),bits=1)
    with pytest.raises(ValueError):obs_round(np.ones((2,3)),np.ones((2,4)))
