"""NN2: executable architecture experiments. CPU is the default; CUDA is opt-in.
Run from any directory with --item NAME. GPU commands must be externally flocked.
Evidence is append-only in timestamped folders; latest.json points to each result.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import tarfile
import time
from collections import Counter
from datetime import datetime, timezone
import pickle
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'work/day0/nn2'
FIG = ROOT / 'tutorial/figures/nn'
DATA = ROOT / 'runs/nn/data'
ITEMS = ['convolution', 'equivariance', 'pooling', 'cnn_hand', 'history',
         'batchnorm', 'cifar', 'transpose', 'rnn', 'gates', 'bidirectional',
         'seq2seq', 'attention', 'temporal_conv', 'embeddings', 'gnn',
         'comparison', 'zoo']


def out_size(length, kernel, stride=1, padding=0, dilation=1):
    if min(length, kernel, stride, dilation) < 1 or padding < 0:
        raise ValueError('invalid convolution geometry')
    n = (length + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1
    if n < 1:
        raise ValueError('kernel exceeds padded input')
    return n


def receptive_field(layers):
    r, jump = 1, 1
    for k, s, d in layers:
        r, jump = r + (k - 1) * d * jump, jump * s
    return r, jump


def plot(name, values, labels=None, title='', ylabel='value', log=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.4, 3.6), layout='constrained')
    a = np.asarray(values)
    if a.ndim == 2:
        im = ax.imshow(a, aspect='auto', cmap='viridis')
        fig.colorbar(im, ax=ax)
        ax.set_xlabel('column / source position'); ax.set_ylabel('row / destination')
    else:
        ax.bar(range(len(a)), a, color='#236c8b')
        if labels:
            ax.set_xticks(range(len(a)), labels, rotation=20, ha='right')
        ax.set_ylabel(ylabel)
        if log:
            ax.set_yscale('log')
    ax.set_title(title)
    fig.savefig(FIG / f'nn2_{name}.png', dpi=150)
    plt.close(fig)


def convolution(device='cpu'):
    x = torch.tensor([1., 2., 3., 4.]).reshape(1, 1, 4)  # B,C,L
    k = torch.tensor([2., -1.]).reshape(1, 1, 2)  # O,C,K
    corr, conv = F.conv1d(x, k), F.conv1d(x, k.flip(-1))
    shaped = F.conv1d(torch.arange(7.).view(1, 1, 7),
                      torch.ones(1, 1, 3), stride=2, padding=1, dilation=2)
    plot('convolution', [corr.flatten().tolist(), conv.flatten().tolist()],
         title='Cross-correlation (top) versus reversed kernel (bottom)')
    return dict(correlation=corr.flatten().tolist(), convolution=conv.flatten().tolist(),
                dilated_output=shaped.flatten().tolist(), size=out_size(7, 3, 2, 1, 2))


def equivariance(device='cpu'):
    x = torch.arange(8.).reshape(1, 1, 8)
    k = torch.tensor([1., 2., -1.]).view(1, 1, 3)
    def circular(z):
        return F.conv1d(F.pad(z, (1, 1), mode='circular'), k)
    error = (circular(x.roll(1, -1)) - circular(x).roll(1, -1)).abs().max()
    phase = (circular(x.roll(1, -1))[..., ::2] - circular(x)[..., ::2]).abs().max()
    rf = receptive_field([(3, 2, 1), (3, 1, 2)])
    plot('equivariance', [circular(x).flatten().tolist(), circular(x.roll(1, -1)).flatten().tolist()],
         title='A circular input shift moves the feature map')
    return dict(circular_error=error.item(), stride_phase_difference=phase.item(),
                receptive_span=rf[0], jump=rf[1], kernel_parameters=3*3*3*16+16)


def pooling(device='cpu'):
    x = torch.tensor([1., 3., 2., 0.], requires_grad=True)
    avg = F.avg_pool1d(x.view(1, 1, 4), 2, stride=1)
    mx = F.max_pool1d(x.view(1, 1, 4), 2, stride=1)
    ga = torch.autograd.grad(avg.sum(), x, retain_graph=True)[0]
    gm = torch.autograd.grad(mx.sum(), x)[0]
    plot('pooling', [x.detach().tolist(), ga.tolist(), gm.tolist()],
         title='Input, overlapping average gradient, overlapping max gradient')
    return dict(average=avg.flatten().tolist(), maximum=mx.flatten().tolist(),
                average_grad=ga.tolist(), max_grad=gm.tolist())


def manual_filter_grad(x, seed, kernel=3):
    return torch.stack([torch.stack([(x[i:i+seed.shape[0], j:j+seed.shape[1]] * seed).sum()
                                     for j in range(kernel)]) for i in range(kernel)])


def cnn_hand(device='cpu'):
    x = torch.arange(1., 26., dtype=torch.float64).view(5, 5)
    k = torch.tensor([[1., 0., -1.]] * 3, dtype=torch.float64, requires_grad=True)
    y = F.conv2d(x[None, None], k[None, None])[0, 0]
    seed = torch.tensor([[1., -2., 1.], [0., 1., 0.], [2., 0., -1.]], dtype=x.dtype)
    g = torch.autograd.grad((y * seed).sum(), k)[0]
    manual = manual_filter_grad(x, seed)
    plot('cnn_hand', g.tolist(), title='Filter gradient: add every spatial use')
    return dict(output=y.tolist(), filter_grad=g.tolist(),
                max_error=(g-manual).abs().max().item(), objective=(y*seed).sum().item())


def history(device='cpu'):
    x = torch.tensor([2., -1.], requires_grad=True)
    y = x + .25 * x
    grad = torch.autograd.grad(y.sum(), x)[0]
    plot('history', [25*16*16, 2*9*16*16], ['one 5x5', 'two 3x3'],
         title='Same nominal span; different depth and parameter count', ylabel='weights, no bias')
    return dict(residual=y.tolist(), gradient=grad.tolist(),
                conv5_weights=25*16*16, two_conv3_weights=2*9*16*16)


def batchnorm(device='cpu'):
    x = torch.tensor([1., 3., 5., 7.]).reshape(2, 1, 1, 2)
    bn = nn.BatchNorm2d(1, momentum=1., affine=False)
    train = bn(x)
    bn.eval()
    evaluation = bn(x)
    plot('batchnorm', [train.flatten().tolist(), evaluation.flatten().tolist()],
         title='Same input: batch statistics versus stored statistics')
    return dict(mean=x.mean().item(), biased_variance=x.var(unbiased=False).item(),
                running_variance=bn.running_var.item(), train=train.flatten().tolist(),
                evaluation=evaluation.flatten().tolist())


class VisionBlock(nn.Module):
    def __init__(self, width, residual=True, bn=True):
        super().__init__()
        self.residual = residual
        norm = lambda: nn.BatchNorm2d(width) if bn else nn.Identity()
        self.branch = nn.Sequential(nn.Conv2d(width, width, 3, padding=1, bias=False), norm(),
                                    nn.ReLU(), nn.Conv2d(width, width, 3, padding=1, bias=False), norm())
    def forward(self, x):
        return F.relu(self.branch(x) + x) if self.residual else F.relu(self.branch(x))


class TinyCNN(nn.Module):
    def __init__(self, residual=True, bn=True):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 3, padding=1, bias=False)
        self.blocks = nn.Sequential(*[VisionBlock(24, residual, bn) for _ in range(4)])
        self.head = nn.Linear(24, 10)
    def forward(self, x):
        x = F.avg_pool2d(F.relu(self.stem(x)), 2)  # B,24,16,16
        x = self.blocks(x).mean((2, 3))  # B,24
        return self.head(x)  # B,10


def prepare_data():
    """Use torchvision's official URL/checksum, avoid archive+extraction disk duplication."""
    from torchvision.datasets import CIFAR10
    from torchvision.datasets.utils import download_url
    DATA.mkdir(parents=True, exist_ok=True)
    target = DATA / 'nn2_cifar10.npz'
    if target.exists():
        return dict(path=str(target.relative_to(ROOT)), bytes=target.stat().st_size)
    download_url(CIFAR10.url, str(DATA), CIFAR10.filename, CIFAR10.tgz_md5)
    archive = DATA / CIFAR10.filename
    arrays, labels = [], []
    with tarfile.open(archive) as tar:
        for name in [f'data_batch_{i}' for i in range(1, 6)] + ['test_batch']:
            member = tar.extractfile('cifar-10-batches-py/' + name)
            batch = pickle.load(member, encoding='bytes')
            arrays.append(batch[b'data'].reshape(-1, 3, 32, 32))
            labels.append(np.asarray(batch[b'labels']))
    archive.unlink()  # only the verified, just-downloaded archive; no shared extracted files
    np.savez_compressed(target, train=np.concatenate(arrays[:5]), labels=np.concatenate(labels[:5]),
                        test=arrays[5], test_labels=labels[5])
    return dict(path=str(target.relative_to(ROOT)), bytes=target.stat().st_size,
                archive_md5=CIFAR10.tgz_md5, source=CIFAR10.url)


def cifar(device='cpu'):
    if not (DATA / 'nn2_cifar10.npz').exists():
        raise RuntimeError('First run --item data (CPU download, <=200 MB stored).')
    begin = time.monotonic()
    data = np.load(DATA / 'nn2_cifar10.npz')
    split = np.random.default_rng(0).permutation(50000)
    tx = torch.tensor(data['train'][split[:12000]], device=device).float()/255
    ty = torch.tensor(data['labels'][split[:12000]], device=device)
    vx = torch.tensor(data['train'][split[12000:14000]], device=device).float()/255
    vy = torch.tensor(data['labels'][split[12000:14000]], device=device)
    ex = torch.tensor(data['test'], device=device).float()/255
    ey = torch.tensor(data['test_labels'], device=device)
    rows = []
    for residual, bn in [(False, False), (True, False), (False, True), (True, True)]:
        torch.manual_seed(0)
        model = TinyCNN(residual, bn).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
        rng = torch.Generator(device=device).manual_seed(11)
        trace = []
        start = time.monotonic()
        for step in range(220):
            if time.monotonic()-begin > 420:
                raise RuntimeError('420-second compute guard reached; keep partial transcript')
            idx = torch.randint(len(tx), (128,), generator=rng, device=device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model((tx[idx]-.5)/.5), ty[idx])
            loss.backward(); opt.step()
            if step in [0, 49, 99, 149, 219]:
                trace.append([step+1, loss.item()])
        model.eval()
        def accuracy(x, y):
            correct = 0
            with torch.no_grad():
                for i in range(0, len(y), 256):
                    correct += (model((x[i:i+256]-.5)/.5).argmax(-1)==y[i:i+256]).sum().item()
            return correct/len(y)
        row = dict(residual=residual, bn=bn, parameters=sum(p.numel() for p in model.parameters()),
                   steps=220, train_accuracy=accuracy(tx[:2000],ty[:2000]),
                   validation_accuracy=accuracy(vx,vy), test_accuracy=accuracy(ex,ey), trace=trace,
                   seconds=time.monotonic()-start)
        torch.save(model.state_dict(), ACTIVE / f'cifar_r{int(residual)}_b{int(bn)}.pt')
        rows.append(row); print(json.dumps(row), flush=True)
        (ACTIVE/'partial.json').write_text(json.dumps(rows, indent=2))
    plot('cifar', [r['test_accuracy'] for r in rows], ['plain', 'residual', 'BN', 'residual+BN'],
         title='CIFAR-10: fixed 220-update budget, seed 0', ylabel='official test accuracy')
    return dict(rows=rows, train_count=12000, validation_count=2000, test_count=10000,
                seed=0, batch=128, augmentation='none', split_seed=0, selection='final fixed update')


def transpose(device='cpu'):
    x = torch.tensor([1., 2., 3., 4.]).view(1, 1, 4)
    k = torch.ones(1, 1, 2)
    y = F.conv1d(x, k, stride=2)
    back = F.conv_transpose1d(y, k, stride=2)
    seed = torch.tensor([2., -1.]).view(1, 1, 2)
    lhs = (y*seed).sum()
    rhs = (x*F.conv_transpose1d(seed,k,stride=2)).sum()
    plot('transpose', [x.flatten().tolist(), back.flatten().tolist()],
         title='Transpose returns to the input space, not the original values')
    return dict(forward=y.flatten().tolist(), transpose=back.flatten().tolist(),
                adjoint_left=lhs.item(), adjoint_right=rhs.item(), unet_concat_channels=16+16)


def rnn_manual(x, wx, wh, b, h0, seeds):
    """Row convention, x(T,D); arbitrary direct seeds(T,H)."""
    states = [h0]
    for xt in x:
        states.append(torch.tanh(xt@wx + states[-1]@wh + b))
    gx, gwx, gwh, gb = torch.zeros_like(x), torch.zeros_like(wx), torch.zeros_like(wh), torch.zeros_like(b)
    future = torch.zeros_like(h0)
    for t in reversed(range(len(x))):
        dz = (seeds[t]+future)*(1-states[t+1]**2)
        gx[t] = dz@wx.T
        gwx += torch.outer(x[t],dz); gwh += torch.outer(states[t],dz); gb += dz
        future = dz@wh.T
    return torch.stack(states[1:]), (gx, gwx, gwh, gb, future)


def rnn(device='cpu'):
    x = torch.tensor([1., 2., 0.], dtype=torch.float64, requires_grad=True)
    w = torch.tensor(.5, dtype=torch.float64, requires_grad=True)
    h = torch.tensor(0., dtype=torch.float64); states=[]
    for xt in x:
        h = xt + w*h
        states.append(h.item())
    gx, gw = torch.autograd.grad(h, (x,w))
    factors = [.5**32, 1.1**32]
    plot('rnn', factors, ['0.5^32', '1.1^32'], title='Exact zero-state tanh Jacobian products', log=True)
    return dict(linear_states=states, input_gradient=gx.tolist(), shared_weight_gradient=gw.item(),
                zero_state_products=factors)


def gate_curves():
    rows=[]
    for seed in [0,1,2]:
        for kind in ['RNN','LSTM','GRU']:
            torch.manual_seed(seed)
            cell = getattr(nn,kind+'Cell')(1,16).double()
            if kind == 'LSTM':
                with torch.no_grad():
                    cell.bias_ih[16:32].fill_(1.); cell.bias_hh[16:32].zero_()
            for length in [8,32,64,128]:
                gen=torch.Generator().manual_seed(100+seed)
                x=(.1*torch.randn(length,1,1,generator=gen,dtype=torch.float64)).requires_grad_()
                h=torch.zeros(1,16,dtype=torch.float64); c=torch.zeros_like(h)
                for xt in x:
                    if kind=='LSTM': h,c=cell(xt,(h,c))
                    else: h=cell(xt,h)
                probe=h.sum()/math.sqrt(16)
                grad=torch.autograd.grad(probe,x)[0]
                rows.append(dict(seed=seed,kind=kind,length=length,first_input_norm=grad[0].norm().item()))
    return rows


def gates(device='cpu'):
    rows=gate_curves()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7.4,3.6),layout='constrained')
    for kind in ['RNN','LSTM','GRU']:
        vals=[np.median([r['first_input_norm'] for r in rows if r['kind']==kind and r['length']==t]) for t in [8,32,64,128]]
        ax.semilogy([8,32,64,128],vals,'o-',label=kind)
    ax.set(xlabel='sequence length',ylabel='median norm d(probe)/dx_first',title='Initialized cells; three seeds; float64')
    ax.legend(); fig.savefig(FIG/'nn2_gates.png',dpi=150); plt.close(fig)
    return dict(rows=rows,cell=.5*1+.5*.5,hidden=.5*math.tanh(.75),
                gru_retain=.25*.5+.75*(-.5),forget_route_128=torch.sigmoid(torch.tensor(1.,dtype=torch.float64)).item()**128)


def memory(device='cpu'):
    """Long-sequence supervised task: retain first binary sign through 63 distractors."""
    rows=[]; begin=time.monotonic()
    for kind in ['RNN','LSTM','GRU']:
        torch.manual_seed(0)
        recurrent=getattr(nn,kind)(1,32,batch_first=True).to(device)
        if kind=='LSTM':
            with torch.no_grad():
                recurrent.bias_ih_l0[32:64].fill_(1.); recurrent.bias_hh_l0[32:64].zero_()
        head=nn.Linear(32,2).to(device)
        opt=torch.optim.Adam(list(recurrent.parameters())+list(head.parameters()),lr=.003)
        gen=torch.Generator(device=device).manual_seed(40)
        def batch(n):
            y=torch.randint(2,(n,),generator=gen,device=device)
            x=.1*torch.randn(n,64,1,generator=gen,device=device); x[:,0,0]=2*y-1
            return x,y
        trace=[]
        for step in range(250):
            if time.monotonic()-begin>230: raise RuntimeError('memory time guard')
            x,y=batch(64); opt.zero_grad(set_to_none=True)
            states,_=recurrent(x); loss=F.cross_entropy(head(states[:,-1]),y)
            loss.backward(); nn.utils.clip_grad_norm_(list(recurrent.parameters())+list(head.parameters()),1.)
            opt.step()
            if step in [0,249]: trace.append(loss.item())
        gen.manual_seed(91); x,y=batch(1024)
        with torch.no_grad():
            states,_=recurrent(x); accuracy=(head(states[:,-1]).argmax(-1)==y).float().mean().item()
        x=x[:64].detach().requires_grad_(); states,_=recurrent(x)
        loss=F.cross_entropy(head(states[:,-1]),y[:64])
        g=torch.autograd.grad(loss,x)[0][:,0].norm().item()
        rows.append(dict(kind=kind,accuracy=accuracy,first_input_loss_gradient=g,loss_endpoints=trace))
        print(json.dumps(rows[-1]),flush=True)
    plot('memory',[r['accuracy'] for r in rows],[r['kind'] for r in rows],title='Recall the first bit after 63 distractors',ylabel='held-out accuracy')
    return dict(rows=rows,length=64,train_steps=250,seed=0,evaluation_seed=91)


def bidirectional(device='cpu'):
    torch.manual_seed(0)
    model=nn.RNN(1,2,num_layers=2,bidirectional=True,batch_first=True)
    x=torch.tensor([1.,2.,3.]).view(1,3,1)
    y,h=model(x)
    altered=x.clone(); altered[:,2]=9
    change=(model(altered)[0][:,0]-y[:,0]).abs()
    plot('bidirectional',change.detach().flatten().tolist(),['f0','f1','b0','b1'],title='Stacked bidirectional output at time 0 sees future input')
    return dict(output_shape=list(y.shape),state_shape=list(h.shape),future_change=change.detach().flatten().tolist())


class CopyNet(nn.Module):
    def __init__(self, attention=False):
        super().__init__(); self.attention=attention
        self.emb=nn.Embedding(9,24); self.enc=nn.GRU(24,48,batch_first=True)
        self.dec=nn.GRUCell(24+48,48); self.head=nn.Linear(96,9)
        self.key=nn.Linear(48,48,bias=False); self.query=nn.Linear(48,48,bias=False)
        self.energy=nn.Linear(48,1,bias=False)
    def forward(self, src, teacher=True):
        states,final=self.enc(self.emb(src)); h=final[0]; fixed=h
        prev=torch.zeros(src.shape[0],dtype=torch.long,device=src.device)
        logits=[]; maps=[]; keys=self.key(states)
        for t in range(src.shape[1]):
            if self.attention:
                scores=self.energy(torch.tanh(keys+self.query(h)[:,None])).squeeze(-1)
                a=scores.softmax(-1); context=torch.bmm(a[:,None],states).squeeze(1); maps.append(a)
            else: context=fixed
            h=self.dec(torch.cat([self.emb(prev),context],-1),h)
            logit=self.head(torch.cat([h,context],-1)); logits.append(logit)
            prev=src[:,t] if teacher else logit.argmax(-1)
        return torch.stack(logits,1), torch.stack(maps,1) if maps else None


def seq2seq(device='cpu'):
    rows=[]; begin=time.monotonic()
    for attn in [False,True]:
        torch.manual_seed(0); model=CopyNet(attn).to(device)
        opt=torch.optim.Adam(model.parameters(),lr=.003)
        gen=torch.Generator(device=device).manual_seed(70)
        trace=[]
        for step in range(450):
            if time.monotonic()-begin>230: raise RuntimeError('copy time guard')
            src=torch.randint(1,9,(64,12),generator=gen,device=device)
            opt.zero_grad(set_to_none=True); logits,_=model(src)
            loss=F.cross_entropy(logits.flatten(0,1),src.flatten()); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
            if step in [0,149,299,449]: trace.append([step+1,loss.item()])
        model.eval()
        for length in [12,24]:
            gen.manual_seed(900+length); src=torch.randint(1,9,(256,length),generator=gen,device=device)
            with torch.no_grad():
                pred,maps=model(src,teacher=False); hits=pred.argmax(-1)==src
                tf,_=model(src,teacher=True)
            row=dict(attention=attn,length=length,token_accuracy=hits.float().mean().item(),
                     exact_accuracy=hits.all(-1).float().mean().item(),
                     teacher_forced_accuracy=(tf.argmax(-1)==src).float().mean().item(),trace=trace,
                     parameters=sum(p.numel() for p in model.parameters()))
            rows.append(row); print(json.dumps(row),flush=True)
            if attn and length==12:
                plot('seq2seq',maps[0].cpu().tolist(),title='Learned additive attention: held-out copy sequence')
                (ACTIVE/'copy_example.json').write_text(json.dumps(dict(source=src[0].tolist(),prediction=pred.argmax(-1)[0].tolist(),weights=maps[0].tolist()),indent=2))
        torch.save(model.state_dict(),ACTIVE/f'copy_attention{int(attn)}.pt')
    return dict(rows=rows,steps=450,train_length=12,seed=0)


def additive(query, keys, values, wq, wk, v):
    energy=torch.tanh(query@wq + keys@wk)@v
    alpha=energy.softmax(-1)
    return alpha@values,alpha


def attention(device='cpu'):
    scores=torch.tensor([0.,math.log(3.)],dtype=torch.float64,requires_grad=True)
    values=torch.tensor([[2.,0.],[0.,4.]],dtype=torch.float64)
    alpha=scores.softmax(-1); context=alpha@values
    grad=torch.autograd.grad(context.sum(),scores)[0]
    plot('attention',alpha.detach().tolist(),['source 0','source 1'],title='Soft retrieval: probabilities share a denominator')
    return dict(alpha=alpha.tolist(),context=context.tolist(),score_gradient=grad.tolist())


def causal_conv(x,k,dilation=1):
    return F.conv1d(F.pad(x,((k.shape[-1]-1)*dilation,0)),k,dilation=dilation)


def temporal_conv(device='cpu'):
    x=torch.arange(1.,9.).view(1,1,8); k=torch.ones(1,1,3)
    y=causal_conv(x,k,2); changed=x.clone(); changed[...,6:]=100
    error=(y[...,:6]-causal_conv(changed,k,2)[...,:6]).abs().max()
    rf=receptive_field([(2,1,2**i) for i in range(5)])[0]
    plot('temporal_conv',y.flatten().tolist(),title='Causal dilation 2: current, two-back, four-back')
    return dict(output=y.flatten().tolist(),future_leak=error.item(),five_layer_span=rf)


def sgns(center,positive,negative):
    pos=(center*positive).sum(-1)
    neg=torch.einsum('bd,bkd->bk',center,negative)
    return -(F.logsigmoid(pos)+F.logsigmoid(-neg).sum(-1)).mean()


def embeddings(device='cpu'):
    corpus_paths=sorted((ROOT/'paper/explainers').glob('*.md'))+[ROOT/'paper/attention_is_all_you_need.txt']
    texts=[p.read_text(errors='replace') for p in corpus_paths]
    tokens=re.findall(r'[a-z]{3,}', '\n'.join(texts).lower())
    counts=Counter(tokens); words=sorted(w for w,c in counts.items() if c>=5)
    ids={w:i for i,w in enumerate(words)}
    # Reject out-of-vocabulary pairs; never collapse gaps into false neighbors.
    pairs=[]
    for text in texts:
        for line in text.splitlines():
            ts=re.findall(r'[a-z]{3,}',line.lower())
            for i,w in enumerate(ts):
                if w not in ids: continue
                for j in range(max(0,i-2),min(len(ts),i+3)):
                    if i!=j and ts[j] in ids: pairs.append((ids[w],ids[ts[j]]))
    pairs=torch.tensor(pairs,device=device); torch.manual_seed(0)
    e=nn.Embedding(len(words),48).to(device); u=nn.Embedding(len(words),48).to(device)
    nn.init.uniform_(e.weight,-.5/48,.5/48); nn.init.zeros_(u.weight)
    probs=torch.tensor([counts[w]**.75 for w in words],device=device); probs/=probs.sum()
    opt=torch.optim.Adam(list(e.parameters())+list(u.parameters()),lr=.01)
    start=time.monotonic(); trace=[]; steps=0
    while steps<1500 and time.monotonic()-start<110:
        idx=torch.randint(len(pairs),(512,),device=device); batch=pairs[idx]
        neg=torch.multinomial(probs,512*5,replacement=True).view(512,5)
        opt.zero_grad(set_to_none=True); loss=sgns(e(batch[:,0]),u(batch[:,1]),u(neg))
        loss.backward(); opt.step(); steps+=1
        if steps in [1,500,1000,1500]: trace.append([steps,loss.item()])
    if device=='cuda': torch.cuda.synchronize()
    trained_seconds=time.monotonic()-start
    vec=F.normalize(e.weight.detach(),dim=-1); neighbors={}
    for word in ['attention','gradient','recurrent','model','memory']:
        if word in ids:
            sims=vec@vec[ids[word]]; sims[ids[word]]=-float('inf')
            val,ind=sims.topk(5); neighbors[word]=[[words[i],round(v,4)] for i,v in zip(ind.tolist(),val.tolist())]
    selected=[ids[w] for w in neighbors]
    plot('embeddings',(vec[selected]@vec[selected].T).cpu().tolist(),title='Cosine similarities: attention, gradient, recurrent, model, memory')
    torch.save(dict(input=e.state_dict(),output=u.state_dict(),words=words),ACTIVE/'embeddings.pt')
    toy=sgns(torch.tensor([[1.,0.]]),torch.tensor([[2.,1.]]),torch.tensor([[[-1.,0.],[0.,1.]]]))
    return dict(vocabulary=len(words),tokens=len(tokens),pairs=len(pairs),steps=steps,training_seconds=trained_seconds,
                neighbors=neighbors,trace=trace,toy_loss=toy.item(),
                corpus=[dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in corpus_paths])


def graph_mean(x,adj):
    a=adj+torch.eye(len(adj),dtype=adj.dtype,device=adj.device)
    return (a/a.sum(-1,keepdim=True))@x


def gnn(device='cpu'):
    x=torch.tensor([[1.],[2.],[4.]])
    adj=torch.tensor([[0.,1.,0.],[1.,0.,1.],[0.,1.,0.]])
    y=graph_mean(x,adj); p=torch.tensor([2,0,1])
    error=(graph_mean(x[p],adj[p][:,p])-y[p]).abs().max()
    plot('gnn',(adj+torch.eye(3)).tolist(),title='Message routes, including self-loops')
    return dict(mean_messages=y.flatten().tolist(),permutation_error=error.item())


def comparison(device='cpu'):
    n,d,k=128,64,3
    ops=dict(dense_attention=n*n*d+n*d*d,recurrent=n*d*d,convolution=k*n*d*d)
    plot('comparison',list(ops.values()),list(ops),title='Symbolic leading-term counts at n=128, d=64',ylabel='term count, not timed FLOPs')
    return dict(terms=ops,attention_score_entries=n*n,recurrent_live_state=d)


def zoo(device='cpu'):
    a=torch.tensor(.5); b=torch.tensor(2.); inputs=torch.tensor([1.,0.,3.])
    h=torch.tensor(0.); states=[]
    for x in inputs: h=a*h+b*x; states.append(h.item())
    left=(.5,.2); right=(.8,.3)
    compose=lambda q,p:(q[0]*p[0],q[0]*p[1]+q[1])
    plot('zoo',states,['t1','t2','t3'],title='State-space recurrence: carry plus input-dependent write')
    return dict(states=states,affine_composition=list(compose(right,left)),
                expert_total_weights=8*64*128,expert_active_weights=2*64*128)


ACTIVE=OUT

def main():
    global ACTIVE
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--item',choices=ITEMS+['all_cpu','memory','data'],required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=parser.parse_args()
    torch.set_num_threads(4); torch.manual_seed(0)
    FIG.mkdir(parents=True,exist_ok=True); OUT.mkdir(parents=True,exist_ok=True)
    if args.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA required, no silent fallback')
    names=[n for n in ITEMS if n not in ['cifar','seq2seq','embeddings']] if args.item=='all_cpu' else [args.item]
    for name in names:
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        ACTIVE=OUT/f'{stamp}_{name}'; ACTIVE.mkdir()
        start=time.monotonic()
        meta=dict(item=name,device=args.device,host=platform.node(),machine=platform.machine(),
                  torch=torch.__version__,timestamp_utc=stamp,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        if args.device=='cuda': meta['gpu']=torch.cuda.get_device_name(0)
        try:
            result=prepare_data() if name=='data' else globals()[name](args.device)
            if args.device=='cuda': torch.cuda.synchronize()
            meta.update(seconds=time.monotonic()-start,result=result)
            (ACTIVE/'result.json').write_text(json.dumps(meta,indent=2,allow_nan=False))
            pointer=OUT/f'{name}_latest.json'; pointer.write_text(json.dumps({'path':str((ACTIVE/'result.json').relative_to(ROOT))}))
            printable=dict(meta); printable['result']={k:v for k,v in result.items() if k!='corpus'}
            print(json.dumps(printable,indent=2),flush=True)
        except Exception as error:
            (ACTIVE/'failure.json').write_text(json.dumps(dict(meta,error=repr(error),seconds=time.monotonic()-start),indent=2))
            raise


if __name__=='__main__': main()
