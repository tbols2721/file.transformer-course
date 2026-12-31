import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import math
import sys
from pathlib import Path
folder = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
sys.path.insert(0,str(folder))
import numpy as np
from model import attention_forward,attention_backward,layer_norm_forward,layer_norm_backward,Transformer

# Independent scalar algebra for tutorial examples; code is compared only after deriving expected values.
p=np.array([1/4,3/4]); g=np.array([2.,-1.])
np.testing.assert_array_equal(p*(g-float(p@g)),[.5625,-.5625])
q=np.array([[1.]]); k=np.array([[0.],[math.log(3)]]); v=np.array([[2.],[6.]])
out,cache=attention_forward(q,k,v)
np.testing.assert_allclose(out,[[5.]],atol=1e-15)
dq,dk,dv=attention_backward(np.ones((1,1)),cache)
np.testing.assert_allclose(dq,[[.75*math.log(3)]],atol=1e-15)
np.testing.assert_allclose(dk,[[-.75],[.75]],atol=1e-15)
np.testing.assert_allclose(dv,[[.25],[.75]],atol=1e-15)
np.testing.assert_array_equal(np.array([2.,6.])@np.array([[1.,1.],[1.,-1.]]),[8.,-4.])
a=1/math.sqrt(1.25)
y,cache=layer_norm_forward(np.array([1.,3.]),np.array([2.,1.]),np.array([.5,-.5]),epsilon=.25)
np.testing.assert_allclose(y,[-2*a+.5,a-.5],atol=1e-15)
_,cache=layer_norm_forward(np.array([1.,3.]),np.ones(2),np.zeros(2),epsilon=.25)
dx,_,_=layer_norm_backward(np.array([1.,0.]),cache)
np.testing.assert_allclose(dx,[a*.1,-a*.1],atol=1e-15)
x=np.array([1.,-2.]); w1=np.eye(2); b1=np.array([0.,1.]); w2=np.array([[2.,3.],[4.,5.]]); b2=np.array([.5,-.5])
hidden=np.maximum(x@w1+b1,0)
np.testing.assert_array_equal(hidden@w2+b2,[2.5,2.5])
np.testing.assert_array_equal((np.ones(2)@w2.T)*(x@w1+b1>0),[5.,0.])
model=Transformer(vocab_size=5,d_model=16,heads=2,d_ff=32)
assert sum(p.size for p in model.parameters.values())==5621
assert len(model.parameters)==34
print('PASS: tutorial softmax/VJP, attention forward/backward, projected heads, layer normalization forward/backward, FFN examples and 5,621-parameter accounting independently checked.')
