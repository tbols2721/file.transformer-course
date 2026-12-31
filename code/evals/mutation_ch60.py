"""A single deliberate mask mutation. Exit success only if the assertion kills it."""
import torch
from tests_examples.support import CODE
from transformer import scaled_dot_product_attention as attention, make_causal_mask

def check(fn):
    x=torch.tensor([[[[1.,0.],[0.,1.],[2.,3.]]]])  # (B,H,T,D)
    out,_=fn(x,x,x,make_causal_mask(3))
    changed=x.clone()
    changed[:,:,2] += 10
    actual,_=fn(changed,changed,changed,make_causal_mask(3))
    torch.testing.assert_close(out[:,:,:2],actual[:,:,:2],atol=1e-6,rtol=1e-5)

check(attention)
print('original causal attention: PASS')
try:
    check(lambda q,k,v,mask: attention(q,k,v,mask=None))
except AssertionError:
    print('mutant ignores mask: KILLED by future-token perturbation')
else:
    raise AssertionError('mutant survived')
