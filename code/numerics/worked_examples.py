"""Small runnable expressions printed in the chapter, all CPU-only."""
import importlib.metadata
import torch
from error_experiments import kahan
from float_formats import fields
from mixed_precision_train import TinyDynamicScaler

print('versions')
for package in ['torch','numpy','matplotlib','pytest','transformer-engine','transformer-engine-torch']:
    try:
        print(package,importlib.metadata.version(package))
    except importlib.metadata.PackageNotFoundError:
        print(package,'not installed as this distribution')
print('decode bits')
for dtype in [torch.float32,torch.bfloat16]:
    print(' '.join(fields(6.5,dtype)))
print('stable softmax')
x = torch.tensor([100.,101.])  # (2,)
y = (x-x.max()).exp()  # (2,)
print((y/y.sum()).tolist())
print('fp32 gradient clipping')
p = torch.nn.Parameter(torch.zeros(2))  # (2,)
p.grad = torch.tensor([3.,4.])  # (2,)
print('norm',torch.nn.utils.clip_grad_norm_([p],1.).item(),'gradient',p.grad.tolist(),'dtype',p.grad.dtype)
print('fp8 scale decode')
x = torch.tensor([.1,2.,1000.])  # (3,)
s = x.abs().max()/torch.finfo(torch.float8_e4m3fn).max  # scalar
q = (x/s).to(torch.float8_e4m3fn)  # (3,)
print('scale',s.item(),'payload',q.float().tolist(),'decoded',(q.float()*s).tolist())
print('Kahan three terms')
import numpy as np
print(kahan(np.array([1e8]+[1.]*10000+[-1e8],dtype=np.float32)))
print('ULP example at 1 and 2')
print(torch.finfo(torch.bfloat16).eps,2*torch.finfo(torch.bfloat16).eps)
