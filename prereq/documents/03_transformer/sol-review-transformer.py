"""Independent finite spot checks, not a proof or a training experiment."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import sys
from pathlib import Path
folder = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
sys.path.insert(0,str(folder))
import numpy as np
from model import Transformer, sinusoidal_positions, token_cross_entropy

errors=[]
for case,(v,d,h,f) in enumerate([(5,4,1,5),(6,6,3,7),(7,8,2,9)]):
    rng=np.random.default_rng(90+case)
    model=Transformer(vocab_size=v,d_model=d,heads=h,d_ff=f,seed=21+case)
    source=rng.integers(1,v,size=(3,5))
    target=rng.integers(1,v,size=(3,3))
    decoder=np.column_stack((np.zeros(3,dtype=int),target[:,:-1]))
    _,gradients=model.loss_and_grad(source,decoder,target)
    original={name:p.copy() for name,p in model.parameters.items()}
    for direction_index in range(3):
        direction={name:rng.normal(size=p.shape) for name,p in original.items()}
        norm=np.sqrt(sum(float((z*z).sum()) for z in direction.values()))
        direction={name:z/norm for name,z in direction.items()}
        analytic=sum(float((gradients[name]*z).sum()) for name,z in direction.items())
        step=1e-6
        values=[]
        for sign in [1,-1]:
            for name,p in model.parameters.items():p[...] = original[name]+sign*step*direction[name]
            values.append(token_cross_entropy(model.forward(source,decoder),target)[0])
        for name,p in model.parameters.items():p[...] = original[name]
        numerical=(values[0]-values[1])/(2*step)
        errors.append(abs(analytic-numerical))
        np.testing.assert_allclose(analytic,numerical,atol=2e-8,rtol=3e-5)
    generated=model.greedy(source,0,3)
    shifted=np.column_stack((np.zeros(3,dtype=int),generated[:,:-1]))
    np.testing.assert_array_equal(model.forward(source,shifted).argmax(axis=-1),generated)

positions=sinusoidal_positions(14,6)
for channel in range(0,6,2):
    angle=3/(10000**(channel/6))
    rotation=np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
    for pos in range(11):
        np.testing.assert_allclose(rotation@positions[pos,channel:channel+2],positions[pos+3,channel:channel+2],atol=2e-15,rtol=2e-15)
print(f'PASS: 9 whole-network directional gradient checks across 3 additional configurations; max absolute error {max(errors):.3g}; 3 generated-prefix causal checks; 33 positional pair rotation checks.')
