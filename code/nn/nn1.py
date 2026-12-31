"""NN foundations part 1. CPU by default; CUDA commands must hold .gpu.lock.

Examples: OMP_NUM_THREADS=4 .venv/bin/python code/nn/nn1.py --item backprop
flock .gpu.lock timeout 600 env OMP_NUM_THREADS=4 .venv/bin/python code/nn/nn1.py --item mnist --device cuda
All results are independent experiments, not reproductions of paper benchmarks.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'work/day0/nn1'
FIG = ROOT / 'tutorial/figures/nn'
# Matplotlib's font cache goes to a temp dir, never into work/: importing this module must not write in the repo.
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'file_transformer_mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def seed(value=0):
    torch.manual_seed(value)
    np.random.seed(value)
    torch.set_num_threads(4)


def savefig(name):
    FIG.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIG / f'nn1_{name}.png', dpi=150)
    plt.close()


def rounded(x):
    return np.asarray(x).round(6).tolist()


def perceptron(device='cpu'):
    x = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])  # (4,2)
    scores = x.sum(1) - 1.5  # (4,)
    hidden = F.relu(x @ torch.tensor([[1., -1.], [-1., 1.]]))  # (4,2)
    pred = hidden.sum(1)  # (4,)
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    for a, points, title in zip(ax, [x, hidden], ['XOR input', 'ReLU representation']):
        a.scatter(points[:, 0], points[:, 1], c=[0, 1, 1, 0], cmap='coolwarm', s=100)
        a.set(xlabel='coordinate 1', ylabel='coordinate 2', title=title)
    savefig('perceptron')
    return {'AND_scores': scores.tolist(), 'XOR_features': hidden.tolist(), 'XOR_output': pred.tolist()}


ACTIVATIONS = {'sigmoid': torch.sigmoid, 'tanh': torch.tanh, 'relu': F.relu,
               'leaky_relu': lambda x: F.leaky_relu(x, .1), 'gelu': F.gelu, 'silu': F.silu,
               'prelu_alpha_0.1': lambda x: F.prelu(x, x.new_tensor(.1)),
               'swiglu_slice_v=2': lambda x: 2*F.silu(x)}


def activations(device='cpu'):
    x = (torch.arange(-300, 301, dtype=torch.float64) / 50).requires_grad_()  # (601,)
    fig, axes = plt.subplots(2, 4, figsize=(13, 6))
    values = {}
    for ax, (name, fun) in zip(axes.flat, ACTIVATIONS.items()):
        y = fun(x)  # (601,)
        d, = torch.autograd.grad(y.sum(), x)  # (601,)
        ax.plot(x.detach(), y.detach(), label='activation')
        ax.plot(x.detach(), d, label='derivative')
        ax.fill_between(x.detach(), -1, 2, where=d.abs() < .05, alpha=.12, color='red', label='|slope| < .05')
        ax.set(title=name, ylim=(-1, 2)); ax.legend(fontsize=6)
        values[name] = {'value_at_0': float(y[300].detach()), 'slope_at_0': float(d[300]), 'slope_at_6': float(d[-1])}
    savefig('activations')
    return values


def layers(device='cpu'):
    x = torch.tensor([[1., 2.], [-1., 0.]])  # (B=2,d=2)
    w = torch.tensor([[2., -1.], [1., 3.], [-2., 1.]])  # (h=3,d=2)
    b = torch.tensor([1., 0., -1.])  # (h=3,)
    z = F.linear(x, w, b)  # (2,3)
    plt.figure(figsize=(6, 3)); plt.imshow(z, cmap='coolwarm'); plt.colorbar(label='preactivation')
    plt.xticks(range(3)); plt.yticks(range(2)); plt.xlabel('output feature'); plt.ylabel('example')
    savefig('layers')
    return {'preactivation': z.tolist(), 'relu': z.relu().tolist(), 'parameters': w.numel()+b.numel()}


class MLP(nn.Module):
    def __init__(self, inp, widths, out, dropout=0., norm='none'):
        super().__init__()
        modules = []
        for width in widths:
            modules.append(nn.Linear(inp, width))
            if norm == 'bn': modules.append(nn.BatchNorm1d(width))
            if norm == 'ln': modules.append(nn.LayerNorm(width))
            if norm == 'rms': modules.append(nn.RMSNorm(width))
            modules.append(nn.ReLU())
            if dropout: modules.append(nn.Dropout(dropout))
            inp = width
        modules.append(nn.Linear(inp, out))
        self.net = nn.Sequential(*modules)
    def forward(self, x):
        return self.net(x)  # (B,out)


def approximation(device='cpu'):
    x = torch.linspace(-math.pi, math.pi, 128, device=device)[:, None]  # (128,1)
    grid = torch.linspace(-math.pi, math.pi, 1001, device=device)[:, None]  # (1001,1)
    results = []; plt.figure(figsize=(7, 4))
    plt.plot(grid.cpu(), grid.sin().cpu(), 'k--', label='sin')
    for width in (4, 16, 64, 256):
        seed(0)
        model = nn.Sequential(nn.Linear(1, width), nn.Tanh(), nn.Linear(width, 1)).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=.01)
        for _ in range(1600):
            loss = F.mse_loss(model(x), x.sin())  # scalar, mean over 128 rows
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            prediction = model(grid)  # (1001,1)
            row = {'width': width, 'parameters': sum(p.numel() for p in model.parameters()),
                   'train_mse': F.mse_loss(model(x), x.sin()).item(),
                   'grid_mse': F.mse_loss(prediction, grid.sin()).item()}
            results.append(row)
            plt.plot(grid.cpu(), prediction.cpu(), label=str(width))
    plt.legend(); plt.xlabel('x'); plt.ylabel('f(x)'); savefig('approximation')
    return results


def task2d(device, n=1024, rng_seed=123):
    gen = torch.Generator().manual_seed(rng_seed)
    x = torch.rand(n, 2, generator=gen)*2-1  # (n,2), uniform square
    y = ((x[:, 0]*x[:, 1]) > 0).long()  # (n,), quadrant agreement
    return x.to(device), y.to(device)


def fit2d(model, x, y, xv, yv, steps=300, lr=.003):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    curve = []
    for step in range(steps):
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 25 == 0: curve.append([step, loss.item()])
    model.eval()
    with torch.no_grad():
        return {'loss': F.cross_entropy(model(x), y).item(),
                'train_accuracy': (model(x).argmax(1)==y).float().mean().item(),
                'validation_accuracy': (model(xv).argmax(1)==yv).float().mean().item(), 'curve': curve}


def depth(device='cpu'):
    x,y = task2d(device); xv,yv = task2d(device, 4096, 456)
    rows=[]; plt.figure(figsize=(7,4))
    for widths in ([128], [16]*4, [16]*12, [16]*20):
        for s in (0,1,2):
            seed(s); model=MLP(2,widths,2).to(device)
            row=fit2d(model,x,y,xv,yv)
            row.update(depth=len(widths),width=widths[0],seed=s,parameters=sum(p.numel() for p in model.parameters()))
            rows.append(row)
            plt.plot(*np.array(row['curve']).T,label=f"D{len(widths)} s{s}",alpha=.7)
    plt.legend(ncol=3,fontsize=6); plt.xlabel('update'); plt.ylabel('training CE'); savefig('depth')
    return rows


def losses(device='cpu'):
    z = torch.tensor([[math.log(2),0.,0.]],dtype=torch.float64,requires_grad=True)  # (1,3)
    loss = F.cross_entropy(z,torch.tensor([2])); loss.backward()
    pred = torch.tensor([2.,4.],requires_grad=True)  # (2,)
    mse=F.mse_loss(pred,torch.tensor([1.,2.])); mse.backward()
    p=torch.linspace(.001,.999,400)
    plt.figure(figsize=(6,3)); plt.plot(p,-p.log(),label='CE target=1'); plt.plot(p,(p-1)**2,label='squared error')
    plt.xlabel('probability of class 1'); plt.ylabel('loss'); plt.legend(); savefig('losses')
    return {'probabilities':z.softmax(1).detach().tolist(),'cross_entropy':loss.item(),'logit_gradient':z.grad.tolist(),
            'mse':mse.item(),'mse_gradient':pred.grad.tolist()}


def audit_fixture():
    x=torch.tensor([[1.,2.],[-1.,.5]],dtype=torch.float64)  # (2,2)
    target=torch.tensor([[.3],[-.2]],dtype=torch.float64)  # (2,1)
    gen=torch.Generator().manual_seed(7)
    dims=[2,3,2,1]
    weights=[(torch.randn(dims[i+1],dims[i],generator=gen,dtype=torch.float64)*.3).requires_grad_() for i in range(3)]
    biases=[(torch.randn(dims[i+1],generator=gen,dtype=torch.float64)*.1).requires_grad_() for i in range(3)]
    return x,target,weights,biases


def manual_mlp(x,target,weights,biases):
    hs=[x]; zs=[]
    for i,(w,b) in enumerate(zip(weights,biases)):
        zs.append(hs[-1]@w.T+b)
        hs.append(zs[-1].tanh() if i<len(weights)-1 else zs[-1])
    delta=(hs[-1]-target)/x.shape[0]  # derivative of sum squared / (2B)
    grads=[]
    for i in reversed(range(len(weights))):
        grads.append((delta.T@hs[i],delta.sum(0)))
        if i: delta=(delta@weights[i])*(1-hs[i]**2)
    return ((hs[-1]-target)**2).sum()/(2*x.shape[0]),list(reversed(grads))


def backprop(device='cpu'):
    # A scalar-width three-layer hand calculation, deliberately away from ReLU kinks.
    x=torch.tensor([[2.]],dtype=torch.float64)
    ws=[torch.tensor([[v]],dtype=torch.float64,requires_grad=True) for v in (1.,2.,3.)]
    bs=[torch.tensor([v],dtype=torch.float64,requires_grad=True) for v in (1.,-1.,1.)]
    h1=F.relu(F.linear(x,ws[0],bs[0])); h2=F.relu(F.linear(h1,ws[1],bs[1])); out=F.linear(h2,ws[2],bs[2])
    loss=.5*(out-10).square().sum(); loss.backward()
    hand={'activations':[h1.item(),h2.item(),out.item()],'loss':loss.item(),
          'weight_gradients':[w.grad.item() for w in ws],'bias_gradients':[b.grad.item() for b in bs]}
    hand_fd=[]
    def hand_loss():
        h=F.relu(F.linear(x,ws[0],bs[0]))
        h=F.relu(F.linear(h,ws[1],bs[1]))
        return .5*(F.linear(h,ws[2],bs[2])-10).square().sum().item()
    with torch.no_grad():
        for p in ws+bs:
            old=p.item()
            try:
                p.fill_(old+1e-5);hi=p.item();plus=hand_loss()
                p.fill_(old-1e-5);lo=p.item();minus=hand_loss()
                hand_fd.append((plus-minus)/(hi-lo))
            finally:p.fill_(old)
    hand['finite_difference']=hand_fd
    hand['fd_max_abs']=max(abs(a-b) for a,b in zip(hand_fd,hand['weight_gradients']+hand['bias_gradients']))
    x,t,ws,bs=audit_fixture()
    loss,manual=manual_mlp(x,t,ws,bs)
    ordered=[p for pair in zip(ws,bs) for p in pair]
    ag=torch.autograd.grad(loss,ordered)
    mg=torch.cat([g.detach().flatten() for pair in manual for g in pair])
    av=torch.cat([g.flatten() for g in ag])
    sweep=[]
    for eps in (1e-2,1e-3,1e-4,1e-5,1e-6,1e-7,1e-8):
        numeric=[]
        with torch.no_grad():
            for p in ordered:
                for k in range(p.numel()):
                    original=p.view(-1)[k].item()
                    try:
                        p.view(-1)[k]=original+eps; upper=p.view(-1)[k].item(); plus=manual_mlp(x,t,ws,bs)[0].item()
                        p.view(-1)[k]=original-eps; lower=p.view(-1)[k].item(); minus=manual_mlp(x,t,ws,bs)[0].item()
                        numeric.append((plus-minus)/(upper-lower))
                    finally: p.view(-1)[k]=original
        ng=torch.tensor(numeric,dtype=torch.float64)
        allowance=1e-8+1e-5*torch.maximum(mg.abs(),ng.abs())
        sweep.append({'epsilon':eps,'max_abs':(mg-ng).abs().max().item(),'scaled_error':((mg-ng).abs()/allowance).max().item()})
        if eps==1e-5:
            controls={name:((bad-ng).abs()/(1e-8+1e-5*torch.maximum(bad.abs(),ng.abs()))).max().item() for name,bad in [('sign',-mg),('double_mean',mg/2)]}
    plt.figure(figsize=(6,3)); plt.loglog([r['epsilon'] for r in sweep],[r['max_abs'] for r in sweep],'o-')
    plt.xlabel('finite-difference step'); plt.ylabel('maximum absolute error'); savefig('backprop')
    return {'hand':hand,'coordinates':len(mg),'manual_autograd_max_abs':(mg-av).abs().max().item(),'sweep':sweep,'negative_controls':controls}


def initialization(device='cpu'):
    rows=[]; fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for name,var in [('small',.01**2),('xavier',1/128),('he',2/128),('large',.3**2)]:
        seed(0); h=torch.randn(512,128,device=device,requires_grad=True)  # (B,width)
        acts=[]
        for _ in range(20):
            w=torch.randn(128,128,device=device)*math.sqrt(var)  # (out,in)
            h=(h@w.T).relu(); h.retain_grad(); acts.append(h)
        probe=torch.randn_like(h); (h*probe).sum().backward()
        row={'init':name,'activation_variance':[a.detach().var(unbiased=False).item() for a in acts],
             'second_moment':[a.detach().square().mean().item() for a in acts],
             'gradient_variance':[a.grad.var(unbiased=False).item() for a in acts]}
        rows.append(row)
        for ax,key in zip(axes,['activation_variance','second_moment','gradient_variance']):
            vals=np.asarray(row[key]); ax.semilogy(range(1,21),np.maximum(vals,1e-38),label=name)
            ax.set(xlabel='hidden layer',title=key.replace('_',' ')); ax.legend(fontsize=7)
    savefig('initialization')
    return rows


def norm_backward(x,g,gamma,axis,eps):
    centered=x-x.mean(axis,keepdim=True)
    inv=(centered.square().mean(axis,keepdim=True)+eps).rsqrt()
    h=centered*inv; u=g*gamma
    return inv*(u-u.mean(axis,keepdim=True)-h*(u*h).mean(axis,keepdim=True))


def normalization(device='cpu'):
    x=torch.tensor([[1.,3.],[5.,7.]],dtype=torch.float64,requires_grad=True)
    g=torch.tensor([[3.,4.],[-1.,2.]],dtype=torch.float64)
    gamma=torch.tensor([2.,-1.],dtype=torch.float64)
    bn=(x-x.mean(0,keepdim=True))/(x.var(0,unbiased=False,keepdim=True)+3).sqrt()
    ref,=torch.autograd.grad((bn*gamma*g).sum(),x)
    err=(ref-norm_backward(x,g,gamma,0,3.)).abs().max().item()
    a=torch.tensor([[1.,3.],[5.,7.],[2.,8.]])
    b=torch.tensor([[1.,3.],[50.,70.],[2.,8.]])
    changes={}
    outputs=[]
    for name,layer in [('bn',nn.BatchNorm1d(2,affine=False,track_running_stats=False)),('ln',nn.LayerNorm(2,elementwise_affine=False)),('rms',nn.RMSNorm(2,elementwise_affine=False))]:
        ya,yb=layer(a),layer(b); changes[name]=(ya[0]-yb[0]).abs().max().item(); outputs.append(ya.detach().numpy())
    running=nn.BatchNorm1d(2,momentum=.1,affine=False)
    running(torch.tensor([[1.,3.],[5.,7.]])); running.eval()
    eval_change=(running(a)[0]-running(b)[0]).abs().max().item()
    fig,axes=plt.subplots(1,3,figsize=(9,3))
    for ax,name,out in zip(axes,['BN','LN','RMSNorm'],outputs):
        ax.imshow(out,cmap='coolwarm',vmin=-1.5,vmax=1.5);ax.set(title=name,xlabel='feature',ylabel='example')
    savefig('normalization')
    return {'batch_context_change':changes,'backward_max_abs':err,'running_mean':running.running_mean.tolist(),
            'running_var':running.running_var.tolist(),'eval_batch_context_change':eval_change,'outputs':[o.tolist() for o in outputs]}


class ResidualMLP(nn.Module):
    """30 hidden affine maps: a stem and 29 plain or scaled residual branches."""
    def __init__(self,residual):
        super().__init__(); self.residual=residual
        self.stem=nn.Linear(2,32); self.blocks=nn.ModuleList([nn.Linear(32,32) for _ in range(29)]); self.head=nn.Linear(32,2)
        for layer in [self.stem,*self.blocks]:
            nn.init.kaiming_normal_(layer.weight); nn.init.zeros_(layer.bias)
    def forward(self,x):
        h=self.stem(x).relu()  # (B,32)
        for layer in self.blocks:
            branch=layer(h).relu()  # (B,32)
            h=h+branch/math.sqrt(29) if self.residual else branch
        return self.head(h)  # (B,2)


def residual(device='cpu'):
    x,y=task2d(device); xv,yv=task2d(device,4096,456)
    rows=[];plt.figure(figsize=(7,4))
    for res in (False,True):
        for s in (0,1,2):
            seed(s);model=ResidualMLP(res).to(device)
            row=fit2d(model,x,y,xv,yv,steps=250,lr=.001)
            row.update(residual=res,seed=s); rows.append(row)
            plt.plot(*np.array(row['curve']).T,label=f'{res}, seed {s}')
    plt.legend(fontsize=7);plt.xlabel('update');plt.ylabel('training CE');savefig('residual')
    return rows


def mnist_data(device, test=False):
    from torchvision.datasets import MNIST
    ds=MNIST(ROOT/'runs/nn/data',train=not test,download=True)
    x=ds.data.flatten(1).float()/255  # (N,784), fixed unit scaling, no fit
    y=ds.targets  # (N,)
    if test: return x.to(device),y.to(device)
    order=torch.randperm(len(x),generator=torch.Generator().manual_seed(2026))
    return x[order[:55000]].to(device),y[order[:55000]].to(device),x[order[55000:]].to(device),y[order[55000:]].to(device)


@torch.no_grad()
def evaluate(model,x,y):
    model.eval();total=0.;correct=0
    for a,b in zip(x.split(1024),y.split(1024)):
        z=model(a);total+=F.cross_entropy(z,b,reduction='sum').item();correct+=(z.argmax(1)==b).sum().item()
    return {'ce':total/len(x),'accuracy':correct/len(x)}


def train_digits(model,x,y,xv,yv,epochs=12,mode='baseline',lr=.001,batch=256,patience=None):
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01 if mode=='decay' else 0.)
    shuffle=torch.Generator(device=x.device).manual_seed(55)
    history=[]; best=float('inf'); state=None; bad=0
    start=time.monotonic()
    for epoch in range(epochs):
        model.train(); order=torch.randperm(len(x),generator=shuffle,device=x.device)
        for idx in order.split(batch):
            xb=x[idx]  # (batch,784)
            if mode=='augmentation':
                # Same bounded translation per batch; zero-fill avoids wraparound pixels.
                dx,dy=torch.randint(-2,3,(2,),generator=shuffle,device=x.device).tolist()
                img=xb.view(-1,28,28); moved=torch.zeros_like(img)
                moved[:,max(0,dy):min(28,28+dy),max(0,dx):min(28,28+dx)]=img[:,max(0,-dy):min(28,28-dy),max(0,-dx):min(28,28-dx)]
                xb=moved.flatten(1)
            z=model(xb); loss=F.cross_entropy(z,y[idx],label_smoothing=.1 if mode=='smoothing' else 0.)
            opt.zero_grad();loss.backward();opt.step()
        tr=evaluate(model,x,y);va=evaluate(model,xv,yv)
        history.append({'epoch':epoch+1,'train_ce':tr['ce'],'train_accuracy':tr['accuracy'],'validation_ce':va['ce'],'validation_accuracy':va['accuracy']})
        if va['ce']<best:
            best=va['ce'];state=copy.deepcopy(model.state_dict());best_epoch=epoch+1;bad=0
        else: bad+=1
        if patience is not None and bad>=patience: break
    if x.device.type=='cuda':torch.cuda.synchronize()
    return history,state,best_epoch,time.monotonic()-start


def regularization(device='cpu'):
    x,y,xv,yv=mnist_data(device);x,y=x[:3000],y[:3000]
    rows=[];plt.figure(figsize=(7,4))
    for mode in ('baseline','decay','dropout','augmentation','smoothing','early_stopping'):
        seed(0);model=MLP(784,[128,64],10,dropout=.3 if mode=='dropout' else 0.).to(device)
        history,state,best_epoch,seconds=train_digits(model,x,y,xv,yv,epochs=60 if mode=='early_stopping' else 16,mode=mode,patience=3 if mode=='early_stopping' else None)
        model.load_state_dict(state)
        selected_score=evaluate(model,xv,yv)
        rows.append({'selected_score':selected_score,'mode':mode,'last':history[-1],'best_epoch':best_epoch,'best_validation':history[best_epoch-1], 'seconds':seconds,'history':history})
        plt.plot([h['epoch'] for h in history],[h['validation_ce'] for h in history],label=mode)
    plt.legend();plt.xlabel('epoch');plt.ylabel('validation CE (unsmoothed)');savefig('regularization')
    return rows


def landscape(device='cpu'):
    rows=[];fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for lr in (.001,.05,.19,.21):
        theta=torch.tensor([1.,1.],dtype=torch.float64);curve=[]
        for _ in range(50):
            curve.append(float(.5*(theta[0]**2+10*theta[1]**2)))
            theta-=lr*torch.tensor([theta[0],10*theta[1]])
        rows.append({'lr':lr,'final_loss':float(.5*(theta[0]**2+10*theta[1]**2))})
        axes[0].semilogy(curve,label=str(lr))
    axes[0].legend();axes[0].set(xlabel='step',ylabel='quadratic loss')
    t=np.linspace(-2,2,101);u,v=np.meshgrid(t,t)
    axes[1].contour(u,v,u*u-v*v,levels=15);axes[1].set(title='saddle: x² − y²',xlabel='x',ylabel='y')
    savefig('landscape');return rows


def recipe(device='cpu'):
    x,y,_,_=mnist_data(device);x,y=x[:64],y[:64]
    seed(0);model=MLP(784,[128,64],10).to(device);opt=torch.optim.Adam(model.parameters(),lr=.003)
    before=evaluate(model,x,y)
    for _ in range(200):
        model.train();loss=F.cross_entropy(model(x),y);opt.zero_grad();loss.backward();opt.step()
    after=evaluate(model,x,y)
    # Fresh model and optimizer; range trajectory is diagnostic and is discarded.
    seed(0);model=MLP(784,[128,64],10).to(device);opt=torch.optim.Adam(model.parameters(),lr=1e-5)
    curve=[]
    for lr in np.geomspace(1e-5,1.,100):
        for group in opt.param_groups:group['lr']=float(lr)
        loss=F.cross_entropy(model(x),y);opt.zero_grad();loss.backward();opt.step()
        curve.append([float(lr),loss.item()])
    plt.figure(figsize=(6,3));plt.loglog(*np.array(curve).T);plt.xlabel('learning rate');plt.ylabel('one-batch loss before update');savefig('recipe')
    return {'before':before,'after':after,'lr_curve':curve,'range_min':min(curve,key=lambda p:p[1])}


def mnist(device='cpu'):
    x,y,xv,yv=mnist_data(device)
    seed(0);model=MLP(784,[512,256],10,dropout=.1).to(device)
    history,state,epoch,seconds=train_digits(model,x,y,xv,yv,epochs=12,mode='decay',lr=.001,batch=256)
    model.load_state_dict(state)
    # Test is first loaded only after validation checkpoint choice has completed.
    xt,yt=mnist_data(device,test=True);score=evaluate(model,xt,yt)
    torch.save({'model':state,'selected_epoch':epoch,'widths':[512,256],'seed':0},OUT/'mnist_selected.pt')
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for key in ('train_ce','validation_ce'):axes[0].plot([h[key] for h in history],label=key)
    axes[0].legend();axes[0].set(xlabel='epoch index (zero based)',ylabel='CE')
    axes[1].plot([100*h['validation_accuracy'] for h in history]);axes[1].set(xlabel='epoch index',ylabel='validation accuracy (%)')
    savefig('mnist')
    fig,axes=plt.subplots(2,5,figsize=(9,4))
    with torch.no_grad():pred=model(xt[:10]).argmax(1).cpu()
    for i,ax in enumerate(axes.flat):
        ax.imshow(xt[i].view(28,28).cpu(),cmap='gray');ax.set_title(f'y={yt[i].item()}, pred={pred[i].item()}');ax.axis('off')
    savefig('mnist_examples')
    return {'architecture':'784-512-256-10, ReLU, dropout .1','parameters':sum(p.numel() for p in model.parameters()),
            'train_rows':len(x),'validation_rows':len(xv),'test_rows':len(xt),'selected_epoch':epoch,'training_seconds':seconds,
            'test':score,'history':history}


ITEMS={f.__name__:f for f in (perceptron,activations,layers,approximation,depth,losses,backprop,initialization,normalization,residual,regularization,landscape,recipe,mnist)}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--item',choices=list(ITEMS)+['basics'],required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--tag',default='')
    p.add_argument('--example',action='store_true',help='run the chapter hand example on CPU')
    args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True);seed()
    path=OUT/f'{args.item}{"_example" if args.example else ""}{args.tag}.json'
    if path.exists():raise FileExistsError(f'{path}: preserve evidence; supply a new --tag')
    start=time.monotonic()
    names=['perceptron','activations','layers','losses','backprop','normalization','landscape'] if args.item=='basics' else [args.item]
    results={name:(run_example(name) if args.example else ITEMS[name](args.device)) for name in names}
    if args.device=='cuda':torch.cuda.synchronize()
    record={'item':args.item,'device':args.device,'host':platform.node(),'architecture':platform.machine(),'torch':torch.__version__,
            'python':platform.python_version(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'seconds':time.monotonic()-start,'results':results}
    if args.device=='cuda':record['gpu']=torch.cuda.get_device_name(0)
    path=OUT/f'{args.item}{"_example" if args.example else ""}{args.tag}.json'
    if path.exists():raise FileExistsError(f'{path}: preserve evidence; supply a new --tag')
    path.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print(json.dumps(record,indent=2,allow_nan=False))



# These exact short programs appear in the chapter. --example executes the text.
EXAMPLES = {
'perceptron': '''import torch
x = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])  # (4,2)
w = torch.tensor([[1., -1.], [-1., 1.]])  # (2,2)
h = (x @ w).relu()  # (4,2)
print(h.sum(1).tolist())  # (4,)
''',
'activations': '''import torch
from torch.nn import functional as F
x = torch.tensor([0., 6.], dtype=torch.float64, requires_grad=True)  # (2,)
p = x.sigmoid()  # (2,)
g, = torch.autograd.grad(p.sum(), x)  # (2,)
print(p.detach().tolist(), g.tolist())
a = torch.tensor([0., 2.], requires_grad=True)  # (2,), gate and value
out = F.silu(a[0]) * a[1]  # scalar gate product
print(out.item(), torch.autograd.grad(out, a)[0].tolist())
''',
'layers': '''import torch
from torch.nn import functional as F
x = torch.tensor([[1., 2.], [-1., 0.]])  # (2,2)
w = torch.tensor([[2., -1.], [1., 3.], [-2., 1.]])  # (3,2)
b = torch.tensor([1., 0., -1.])  # (3,)
z = F.linear(x, w, b)  # (2,3)
print(z.tolist())
print(z.relu().tolist())
''',
'approximation': '''import torch
x = torch.tensor([-1., 0., 1.])  # (3,)
f = x.relu() + (-x).relu()  # (3,), exact |x| construction
print(f.tolist())
for width in (4, 16, 64, 256):
    model = torch.nn.Sequential(torch.nn.Linear(1, width), torch.nn.Tanh(), torch.nn.Linear(width, 1))
    print(width, sum(p.numel() for p in model.parameters()))
''',
'depth': '''import torch
x = torch.tensor([0., .25, .5, .75, 1.])  # (5,)
def tent(u):
    return 2*u.relu() - 4*(u-.5).relu() + 2*(u-1).relu()
print(tent(x).tolist())  # (5,)
print(tent(tent(x)).tolist())  # (5,)
''',
'losses': '''import torch
from torch.nn import functional as F
z = torch.tensor([[2., 1., 1.]]).log().requires_grad_()  # (1,3)
loss = F.cross_entropy(z, torch.tensor([2]))  # scalar
loss.backward()
print(round(loss.item(), 6), z.grad.tolist())
pred = torch.tensor([2., 4.], requires_grad=True)  # (2,)
mse = F.mse_loss(pred, torch.tensor([1., 2.]))
mse.backward()
print(mse.item(), pred.grad.tolist())
''',
'backprop': '''import torch
w = torch.tensor([1., 2., 3.], requires_grad=True)  # (3,)
b = torch.tensor([1., -1., 1.], requires_grad=True)  # (3,)
h1 = (2*w[0]+b[0]).relu()  # scalar
h2 = (h1*w[1]+b[1]).relu()  # scalar
out = h2*w[2]+b[2]  # scalar
loss = (out-10).square()/2
loss.backward()
print(h1.item(), h2.item(), out.item(), loss.item())
print(w.grad.tolist(), b.grad.tolist())
''',
'initialization': '''import torch
fan = torch.tensor(4.)  # scalar
for name, variance in [('Xavier', 1/fan), ('He', 2/fan)]:
    gain = fan*variance/2  # scalar, symmetric ReLU second-moment gain
    print(name, variance.item(), gain.item())
z = torch.tensor([-2., -1., 1., 2.])  # (4,), symmetric finite law
h = z.relu()  # (4,)
print(z.square().mean().item(), h.square().mean().item(), h.var(unbiased=False).item())
''',
'normalization': '''import torch
x = torch.tensor([1., 3.], dtype=torch.float64, requires_grad=True)  # (2,)
h = (x-x.mean())/(x.var(unbiased=False)+3).sqrt()  # (2,)
y = h*torch.tensor([2., -1.])+torch.tensor([1., 3.])  # (2,)
g, = torch.autograd.grad((y*torch.tensor([3., 4.])).sum(), x)
print(h.tolist(), y.tolist(), g.tolist())
''',
'residual': '''import torch
x = torch.tensor(2., requires_grad=True)  # scalar
for scale in (.1, -1.):
    y = x + scale*x  # scalar, identity plus branch
    g, = torch.autograd.grad(y, x)
    print(round(y.item(), 6), round(g.item(), 6))
a = torch.tensor([[0., 1.], [0., 0.]])  # (2,2)
b = torch.tensor([[0., 0.], [1., 0.]])  # (2,2)
print(((torch.eye(2)+b)@(torch.eye(2)+a)).tolist())
''',
'regularization': '''import torch
x = torch.tensor([0., 4.])  # (2,), equiprobable dropout outcomes for h=2
print(x.mean().item(), x.var(unbiased=False).item())
a = torch.nn.Parameter(torch.tensor([1., 2.]))  # (2,)
b = torch.nn.Parameter(a.detach().clone())  # (2,)
oa = torch.optim.Adam([a], lr=.01, weight_decay=.1)
ob = torch.optim.AdamW([b], lr=.01, weight_decay=.1)
a.grad = torch.zeros_like(a); b.grad = torch.zeros_like(b)
oa.step(); ob.step()
print(a.detach().tolist(), b.detach().tolist())
print((.9*torch.tensor([0.,1.,0.])+.1/3).tolist())  # (3,), smooth target
''',
'landscape': '''import torch
x = torch.tensor([1., 1.], dtype=torch.float64)  # (2,)
hessian = torch.diag(torch.tensor([1., 10.], dtype=torch.float64))  # (2,2)
for lr in (.05, .21):
    after = x-lr*(hessian@x)  # (2,)
    print(lr, after.tolist())
print(torch.linalg.eigvalsh(torch.diag(torch.tensor([2., -2.]))).tolist())
''',
'recipe': '''import torch
from torch.nn import functional as F
z = torch.zeros(4, 10)  # (B=4,C=10), uniform-probability baseline
print(round(F.cross_entropy(z, torch.tensor([0, 1, 2, 3])).item(), 6))
model = torch.nn.Linear(2, 1, bias=False)
with torch.no_grad(): model.weight.fill_(1.)
x = torch.tensor([[1., 2.], [3., 4.]], requires_grad=True)  # (2,2)
g, = torch.autograd.grad(model(x)[0].sum(), x)  # (2,2)
print(g.tolist())
''',
'mnist': '''import torch
from torch.nn import functional as F
logits = torch.tensor([[2., 0.], [0., 2.], [0., 2.]])  # (3,2)
y = torch.tensor([0, 1, 0])  # (3,)
losses = F.cross_entropy(logits, y, reduction='none')  # (3,)
weighted = (losses[:2].mean()*2+losses[2:].mean())/3
print(round(weighted.item(), 6), round(losses.mean().item(), 6))
print(round((logits.argmax(1)==y).float().mean().item(), 6))
'''
}


def run_example(name):
    import contextlib
    import io
    stream=io.StringIO()
    with contextlib.redirect_stdout(stream):exec(EXAMPLES[name],{})
    return {'source':EXAMPLES[name],'stdout':stream.getvalue()}


if __name__=='__main__':main()
