"""Independent hand fixtures, derivative audits, and textbook/output contract."""
import contextlib
import io
import re
import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest
import torch

import math3 as m


# Hand-derived values, not loaded from the transcript being tested.
EXPECTED = {
    'limits': [1.9,1.99,2.01,2.1],
    'derivative': [6.5,6.25,5.75,.25,.0625,.0625],
    'finite_difference': [12.25,12.0625,12.015625,.25,.0625,.015625],
    'sum': [17,13], 'product': [20,16,15,31], 'quotient':[5,-1],
    'chain':[7,49,42], 'powers':[8,12,.125,-.1875],
    'exponential':[1,2,2.718282], 'logarithm':[.693147,.5,1.386294,-4],
    'roots':[.25,-.0625,2,.25], 'trig':[0,1,0,.017453],
    'sigmoid':[.75,.1875], 'tanh':[.5,.75], 'relu':[0,0,3,0,0,1,.5],
    'partials':[7,4,7], 'gradient':[.6,.8,5,-5],
    'jacobian':[4,1,3,2,1,-2,.2,-.1,.5,.01,-.02,0],
    'vector_chain':[12,9,3,12,9],
    'softmax':[.25,.75,.1875,-.1875,-.1875,.1875,-.75,.75],
    'hessian':[2,8,4,10], 'taylor':[10.5,10.5625,10.5625,1.5,.0625],
    'descent':[.25,1,.5,.25,.125,.75,1,-.5,.25,-.125,1,1,-1,1,-1,1.25,1,-1.5,2.25,-3.375],
    'convexity':[3,0,3,.0001,-.0001],
    'integrals':[.21875,.46875,.333333,.5,.666667],
    'backprop':[3,1,3,1,5,-1,10,-6,14,4,8,10,20,4,10,12,4,-6,-2,4,-2],
    'autodiff':[10,7,2,14,4], 'constraints':[1,.5,0,0,.25,.75,1],
    'sgd':[1,5,1,2.5],
    'momentum':[1,1,1,.75,2,.75,1.25,.4375,3,.4375,1.0625,.171875],
    'adam':[1,1,2,2,4,.9,2,0,1.5,0,2,.9,3,1,2.75,1.142857,3.142857,.835534],
    'schedules':[0,.5,1,1,1,0,.5,1,.5,0,0,.5,1,.707107,.57735],
}
NUMBER = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?'


@pytest.mark.parametrize('name', list(m.SNIPPETS))
def test_every_item_python_check(name):
    output = m.capture_item(name)
    if name == 'numerics':
        lines = output.splitlines()
        errors = [float(line.split()[1]) for line in lines[:4]]
        assert errors[1] < errors[0]
        assert errors[1] < errors[2] < errors[3]
        assert lines[-3:] == ['0.0','4.0','True']
    else:
        actual = np.array([float(v) for v in re.findall(NUMBER,output)])
        np.testing.assert_allclose(actual, EXPECTED[name], atol=5e-7, rtol=0)
        if name == 'softmax':
            assert 'True' in output


@pytest.mark.parametrize('f,df,x', [
    (lambda x: 4*x*x-3*x+7,lambda x:8*x-3,2.),
    (lambda x:(x*x+1)*(3*x-2),lambda x:9*x*x-4*x+3,2.),
    (lambda x:(x*x+1)/(x-1),lambda x:(x*x-2*x-1)/(x-1)**2,2.),
    (lambda x:(3*x+1)**2,lambda x:6*(3*x+1),2.),
    (lambda x:x**3,lambda x:3*x*x,2.),
    (lambda x:x**-3,lambda x:-3*x**-4,2.),
    (lambda x:np.exp(2*x),lambda x:2*np.exp(2*x),.3),
    (np.log,lambda x:1/x,2.),
    (lambda x:1/x,lambda x:-1/x**2,4.),
    (np.sqrt,lambda x:1/(2*np.sqrt(x)),4.),
    (np.sin,np.cos,.3), (np.cos,lambda x:-np.sin(x),.3),
    (lambda x:1/(1+np.exp(-x)),lambda x:np.exp(-x)/(1+np.exp(-x))**2,.3),
    (np.tanh,lambda x:1-np.tanh(x)**2,.3),
    (lambda x:np.maximum(0,x),lambda x:float(x>0),-2.),
    (lambda x:np.maximum(0,x),lambda x:float(x>0),3.),
])
def test_elementary_derivatives_against_displaced_values(f,df,x):
    h = 1e-5
    assert (f(x+h)-f(x-h))/(2*h) == pytest.approx(df(x),abs=1e-8,rel=1e-7)


@pytest.mark.parametrize('z', [np.array([0.,np.log(3.)]), np.array([-2.,.2,1.3]), np.array([1000.,1001.,999.])])
def test_softmax_jacobian_and_ce(z):
    p = m.softmax(z)
    J = np.diag(p)-np.outer(p,p)
    np.testing.assert_allclose(J,m.central_jacobian(m.softmax,z),atol=1e-8,rtol=1e-6)
    np.testing.assert_allclose(J@np.ones(z.size),0,atol=1e-15)
    target = np.arange(1,z.size+1,dtype=float)
    target /= target.sum()
    numeric = m.central_jacobian(lambda a:-target@np.log(m.softmax(a)),z)
    np.testing.assert_allclose(numeric,p-target,atol=1e-8,rtol=1e-6)
    np.testing.assert_allclose(m.softmax(z+50),p,atol=1e-14)


@pytest.mark.parametrize('name', ['x','w','b','v','c'])
def test_network_every_coordinate_and_negative_controls(name):
    args = dict(x=np.array([1.,2.]),w=np.array([[1.,1.],[-1.,1.]]),
                b=np.zeros(2),v=np.array([[1.,2.],[0.,-1.]]),c=np.zeros(2))
    original = args[name].copy()
    def loss(value):
        return m.network(**{**args,name:value})[0]['loss']
    numeric = m.central_jacobian(loss,args[name]).reshape(args[name].shape)
    analytic = m.network(**args)[1][name]
    np.testing.assert_allclose(numeric,analytic,atol=1e-8,rtol=1e-7)
    np.testing.assert_array_equal(args[name],original)
    for wrong in (-analytic,analytic/2):
        assert not np.allclose(numeric,wrong,atol=1e-8,rtol=1e-7)


def test_network_against_torch_and_inactive_relu():
    for b in ([0.,0.],[-4.,0.]):
        x=torch.tensor([1.,2.],dtype=torch.float64,requires_grad=True)
        w=torch.tensor([[1.,1.],[-1.,1.]],dtype=torch.float64,requires_grad=True)
        bt=torch.tensor(b,dtype=torch.float64,requires_grad=True)
        v=torch.tensor([[1.,2.],[0.,-1.]],dtype=torch.float64,requires_grad=True)
        c=torch.zeros(2,dtype=torch.float64,requires_grad=True)
        out=v@torch.relu(w@x+bt)+c
        loss=.5*((out-torch.ones(2))**2).sum()
        loss.backward()
        values,grads=m.network(b=np.array(b))
        assert loss.item() == values['loss']
        for name,tensor in [('x',x),('w',w),('b',bt),('v',v),('c',c)]:
            np.testing.assert_allclose(tensor.grad.numpy(),grads[name],atol=1e-12)


def test_hessian_and_taylor_models():
    x=torch.tensor([.4,-.7],dtype=torch.float64,requires_grad=True)
    H=torch.autograd.functional.hessian(lambda v:v[0]**2+4*v[1]**2,x).numpy()
    np.testing.assert_array_equal(H,np.diag([2.,8.]))
    g=np.array([.8,-5.6])
    h=np.array([.1,.2])
    base=x.detach().numpy()
    f=lambda z:z[0]**2+4*z[1]**2
    assert f(base+h) == pytest.approx(f(base)+g@h+.5*h@H@h,abs=1e-15)


def test_layernorm_full_chain():
    x=np.array([-.5,1.,3.])
    eps=.2
    def norm(a):
        return (a-a.mean())/np.sqrt(a.var()+eps)
    h=norm(x)
    s=np.sqrt(x.var()+eps)
    J=(np.eye(3)-np.ones((3,3))/3-np.outer(h,h)/3)/s
    np.testing.assert_allclose(J,m.central_jacobian(norm,x),atol=1e-9,rtol=1e-7)
    np.testing.assert_allclose(J@np.ones(3),0,atol=1e-14)
    # Epsilon attenuates rather than exactly removing the radial direction.
    np.testing.assert_allclose(J@h,eps*h/s**3,atol=1e-14)


def test_attention_backward_exercise():
    rng=np.random.default_rng(0)
    Q,K,V=[rng.normal(size=(2,2)) for _ in range(3)]
    G=rng.normal(size=(2,2))
    A=m.softmax(Q@K.T/np.sqrt(2))
    dA=G@V.T
    dS=A*(dA-(A*dA).sum(axis=1,keepdims=True))
    grads=[dS@K/np.sqrt(2),dS.T@Q/np.sqrt(2),A.T@G]
    arrays=[Q,K,V]
    for j in range(3):
        def loss(value):
            q,k,v=[value if i==j else a for i,a in enumerate(arrays)]
            return np.sum((m.softmax(q@k.T/np.sqrt(2))@v)*G)
        numeric=m.central_jacobian(loss,arrays[j]).reshape((2,2))
        np.testing.assert_allclose(numeric,grads[j],atol=1e-9,rtol=1e-7)


def test_tape_sharing_fresh_seeds_disconnected_and_validation():
    t=m.Tape()
    x=t.node(2)
    q=t.mul(x,x)
    r=t.mul(t.node(3),q)
    s=t.add(q,x)
    out=t.add(r,s)
    t.mul(out,t.node(100))  # later descendants must not affect selected output
    unused=t.node(7)
    first=t.backward(out)
    assert t.nodes[out][0] == 18
    assert first[x] == 17 and first[unused] == 0
    assert t.backward(out)[x] == 17
    assert t.backward(out,-2)[x] == -34 and first[x] == 17
    broken=[0.]*len(t.nodes)
    broken[out]=1
    for child in range(out,-1,-1):
        for parent,partial in t.nodes[child][1]:
            broken[parent]=broken[child]*partial
    assert broken[x] != 17
    with pytest.raises(ValueError): t.node(float('inf'))
    with pytest.raises(ValueError): t.node(1,((len(t.nodes),1),))
    with pytest.raises(ValueError): t.backward(len(t.nodes))
    with pytest.raises(ValueError): m.central_jacobian(lambda a:a*a,np.array([2.]),1e-30)


def test_forward_reverse_tanh_agree():
    t=m.Tape()
    x=t.node(.3)
    out=t.tanh(t.mul(x,x))
    analytic=2*.3*(1-np.tanh(.3**2)**2)
    assert t.backward(out)[x] == pytest.approx(analytic)


def test_schedules_domains_joins_derivatives():
    ramp,cosine,inverse=m.schedule(np.array([4.,12.,16.]))
    np.testing.assert_allclose(cosine,[1,0,0],atol=1e-15)
    assert inverse[0]==1 and ramp[0]==1
    h=1e-5
    derivative=(m.schedule(8+h)[1]-m.schedule(8-h)[1])/(2*h)
    assert derivative == pytest.approx(-np.pi/16,abs=1e-10)
    with pytest.raises(ValueError): m.schedule(-1)
    with pytest.raises(ValueError): m.schedule(1,warmup=4,total=4)


def test_experiment_against_closed_form():
    for row in m.experiment():
        lr=row['lr']
        steps=np.arange(21)
        expected=np.column_stack([(1-lr)**steps,(1-10*lr)**steps])
        np.testing.assert_allclose(row['history'],expected,atol=1e-12,rtol=1e-13)
        if lr<.2:
            assert row['final_loss']<.07
        elif lr==.2:
            assert abs(row['final_x'][1])==1
        else:
            assert row['final_loss']>1e7


def test_temperature_entropy_derivative():
    z=np.array([0.,np.log(3.)])
    beta=.7
    p=m.softmax(beta*z)
    variance=p@(z*z)-(p@z)**2
    entropy=lambda b: -m.softmax(b*z)@np.log(m.softmax(b*z))
    h=1e-5
    assert (entropy(beta+h)-entropy(beta-h))/(2*h) == pytest.approx(-beta*variance,abs=1e-10)


def test_hand_arithmetic_and_integral_bounds():
    # Exact rationals verify worked solution arithmetic and approximation bounds.
    assert -4*F(1,10)+F(1,100)==F(-39,100)
    assert 3*F(1,4)*(1-F(1,4))==F(9,16)
    assert sum(F(k,4)**2/F(4) for k in range(4))==F(7,32)
    assert sum(F(k,4)**2/F(4) for k in range(1,5))==F(15,32)
    assert F(1,5)-F(1,5)**2/2==F(9,50)
    assert 0<np.log(1.2)-float(F(9,50))<float(F(1,375))
    assert 2**2-2**4==-12
    assert 2**2+2*1**2==6
    assert F(3,4)-F(1,4)*F(5,4)==F(7,16)
    assert F(7,16)-F(1,4)*F(17,16)==F(11,64)


def test_textbook_contract_and_executed_blocks():
    text=(m.ROOT/'tutorial/00_math_foundations_3_calculus_optimization.md').read_text()
    entries=re.findall(r'<a id="([^"]+)"></a>\n### (\d+\. [^\n]+)',text)
    assert [a for a,_ in entries]==list(m.SNIPPETS)
    labels=['Definition.','Why it exists / intuition.','Worked example, by hand.',
            'In Python.','Common mistakes.','Where you will use this.','Exercises.']
    for name,title in entries:
        section=text.split(f'<a id="{name}"></a>')[1].split('<a id=')[0]
        assert f'[{title}](#{name})' in text
        for label in labels:
            assert f'**{label}**' in section
        assert m.SNIPPETS[name] in section
        assert f'```text\n{m.capture_item(name)}```' in section
        exercises=section.split('**Exercises.**')[1].split('<details>')[0]
        assert 4<=len(re.findall(r'^\d+\. ★',exercises,re.M))<=6
        assert '★★★' in exercises
        assert '<details><summary>Solutions</summary>' in section
    assert text.count('<details>')==text.count('</details>')==33
    assert not re.search(r'@(PY|TOC|ENGINE|EXPERIMENT)',text)
    assert text.rstrip().endswith('Next: [Math Foundations part 4 →](00_math_foundations_4_probability_statistics_information.md)')
    assert text.count('### 🔬 Do:')==text.count('### 📓 Act:')==1
    assert not any(s in text for s in ['### 🧠','### 🛠','### 🗣'])


def test_cli_independent_of_working_directory(tmp_path):
    result=subprocess.run([sys.executable,'-B',str(m.ROOT/'code/math/math3.py'),'--item','autodiff'],
                          cwd=tmp_path,capture_output=True,text=True,check=True)
    assert result.stdout=='[autodiff]\n'+m.capture_item('autodiff')


def test_momentum_threshold_from_characteristic_roots():
    beta=.5
    for eta_lambda, stable in [(.2,True),(2.9,True),(3.1,False)]:
        roots=np.roots([1,-(1+beta-eta_lambda),beta])
        assert bool(np.max(np.abs(roots))<1)==stable
    roots=np.roots([1,-(1+beta-3),beta])
    assert np.max(np.abs(roots))==pytest.approx(1.)
