"""NN foundations part 3. CPU mathematical items; bounded, explicitly selected GPU labs.
Run from any directory. Every execution creates an immutable timestamped receipt.
GPU commands must be wrapped in flock ROOT/.gpu.lock timeout 600.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import platform
import time
from datetime import datetime, timezone
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'work/day0/nn3'
FIG = ROOT / 'tutorial/figures/nn'
ITEMS = ['generalization','bias_variance','capacity','double_descent','grokking',
         'implicit','scaling','calibration','robustness','interpretability','taxonomy',
         'autoencoder','vae','gan','diffusion','flows','energy','evaluation','language']

def ece(prob, target, bins=10):
    """Top-label ECE, bins [0,1/B], (1/B,2/B], ...; never discard confidence=1."""
    confidence, prediction = prob.max(-1)  # (N,), (N,)
    correct = prediction.eq(target).float()  # (N,)
    bucket = (confidence * bins).ceil().long().clamp(1, bins) - 1  # (N,)
    rows, total = [], confidence.new_zeros(())
    for i in range(bins):
        mask = bucket == i  # (N,)
        if mask.any():
            acc, conf = correct[mask].mean(), confidence[mask].mean()  # scalar
            total += mask.float().mean() * (acc-conf).abs()
            rows.append([int(mask.sum()), float(conf), float(acc)])
    return float(total), rows

def gaussian_kl(mu, logvar):
    return .5 * (mu.square() + logvar.exp() - 1 - logvar).sum(-1)  # (B,)

def reparameterize(mu, logvar, eps):
    return mu + (.5 * logvar).exp() * eps  # (B,Z)

def fgsm(model, x, y, epsilon):
    leaf = x.detach().clone().requires_grad_(True)  # (B,D)
    loss = F.cross_entropy(model(leaf), y)  # scalar
    gradient, = torch.autograd.grad(loss, leaf)  # (B,D)
    return (leaf + epsilon * gradient.sign()).clamp(0,1).detach()

def q_sample(x, eps, alpha_bar):
    return alpha_bar.sqrt()*x + (1-alpha_bar).sqrt()*eps

def savefig(name):
    FIG.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIG / f'nn3_{name}.png', dpi=140)
    plt.close()

def grid(x, name, title, ncol=8):
    a = x.detach().cpu().reshape(-1,28,28).numpy()
    nrow = math.ceil(len(a)/ncol)
    fig, axs = plt.subplots(nrow,ncol,figsize=(ncol,nrow+0.5),squeeze=False)
    for ax, im in zip(axs.flat,a):
        ax.imshow(im,cmap='gray',vmin=0,vmax=1); ax.axis('off')
    for ax in list(axs.flat)[len(a):]: ax.axis('off')
    fig.suptitle(title); savefig(name)

def demos(name):
    """Small operands used in hand examples; outputs are executable evidence."""
    d = torch.float64
    if name == 'generalization':
        result = {'empirical_risk':float(torch.tensor([0.,1.,0.,0.]).mean()),
                  'population_risk':float(torch.tensor([.1,.2,.3,.4])@torch.tensor([0.,1.,0.,0.])),
                  'weighted_batch_mean':13/7,'unweighted_batch_mean':7/3,
                  'hoeffding_radius_n1000':math.sqrt(math.log(40)/2000)}
    elif name == 'bias_variance':
        predictions = torch.tensor([1.,3.],dtype=d); truth=3.
        result = {'bias_squared':float((predictions.mean()-truth)**2),
                  'variance':float(predictions.var(unbiased=False)),'noise_variance':.25,
                  'total':float(((predictions-truth)**2).mean()+.25)}
    elif name == 'capacity':
        signs = torch.tensor([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]],dtype=d)
        result = {'constant_class_rademacher':float(signs.sum(1).abs().mean()/2),
                  'all_labelings_rademacher':1.,'threshold_vc':1}
    elif name == 'double_descent':
        x=torch.diag(torch.tensor([1.,.01],dtype=d)); y=torch.tensor([1.,.1],dtype=d)
        w=torch.linalg.solve(x,y)
        result={'readout':w.tolist(),'norm':float(w.norm()),'train_residual':float((x@w-y).norm())}
    elif name == 'grokking':
        result={'modular_sum':(4+5)%7,'chance_accuracy_p31':1/31,'adamw_shrink_1000':(1-.001)**1000}
    elif name == 'implicit':
        x=torch.tensor([[1.,1.]],dtype=d); y=torch.tensor([2.],dtype=d)
        ws=[]
        for start in ([0.,0.],[2.,0.]):
            w=torch.tensor(start,dtype=d)
            for _ in range(100): w-=.1*x.T@(x@w-y)
            ws.append(w.tolist())
        result={'zero_start':ws[0],'nullspace_start':ws[1]}
    elif name == 'scaling':
        n=torch.tensor([1.,4.,16.],dtype=d); loss=1+2*n.pow(-.5)
        result={'sizes':n.tolist(),'losses':loss.tolist(),'excess_ratio':float((loss[1]-1)/(loss[0]-1))}
    elif name == 'calibration':
        p=torch.tensor([[.9,.1],[.9,.1],[.6,.4],[.6,.4]],dtype=d)
        val,rows=ece(p,torch.tensor([0,1,0,0]),2)
        result={'ece_two_bins':val,'bins':rows,'brier':float(((p-F.one_hot(torch.tensor([0,1,0,0]),2))**2).sum(1).mean())}
    elif name == 'robustness':
        grad=torch.tensor([2.,-3.],dtype=d); delta=.1*grad.sign()
        result={'delta':delta.tolist(),'linear_loss_increase':float(grad@delta),'linf':float(delta.abs().max())}
    elif name == 'interpretability':
        x=torch.tensor([2.,3.],dtype=d,requires_grad=True); z=x[0]**2+2*x[1]
        g,=torch.autograd.grad(z,x)
        result={'score':float(z.detach()),'saliency':g.tolist(),'gradient_times_input':(g*x).detach().tolist()}
    elif name == 'taxonomy': result={'joint_probability':.6*.25,'negative_log_joint':-math.log(.6*.25)}
    elif name == 'autoencoder':
        x=torch.tensor([2.,2.],dtype=d); u=torch.tensor([1.,1.],dtype=d)/math.sqrt(2)
        result={'code':float(x@u),'reconstruction':((x@u)*u).tolist(),'squared_error':float((x-(x@u)*u).square().sum())}
    elif name == 'vae':
        mu=torch.tensor([[1.,0.]],dtype=d); lv=torch.tensor([[math.log(4),0.]],dtype=d)
        result={'kl':float(gaussian_kl(mu,lv)), 'sample':reparameterize(mu,lv,torch.tensor([[.5,-1.]],dtype=d)).tolist(),
                  'elbo_if_reconstruction_minus3':float(-3-gaussian_kl(mu,lv))}
    elif name == 'gan':
        p=torch.tensor([.75,.25],dtype=d); q=torch.tensor([.25,.75],dtype=d); disc=p/(p+q)
        result={'optimal_discriminator':disc.tolist(),'value':float((p*disc.log()+q*(1-disc).log()).sum()),'equal_value':-math.log(4)}
    elif name == 'diffusion':
        result={'noisy_value':float(q_sample(torch.tensor(2.,dtype=d),torch.tensor(-1.,dtype=d),torch.tensor(.64,dtype=d))),
                  'posterior_variance_t2':.2*(1-.9)/(1-.9*.8)}
    elif name == 'flows':
        result={'z':(3.-1)/2,'log_density_x3':-.5-.5*math.log(2*math.pi)-math.log(2),'logdet':math.log(2)}
    elif name == 'energy':
        e=torch.tensor([0.,math.log(3)],dtype=d); p=(-e).softmax(0)
        result={'partition':float((-e).exp().sum()),'probabilities':p.tolist()}
    elif name == 'evaluation':
        result={'one_dimensional_fid':(0-1)**2+1+4-2*math.sqrt(4),'same_moments_fid':0.}
    elif name == 'language':
        probs=torch.tensor([.5,.25,.8],dtype=d)
        result={'sequence_probability':float(probs.prod()),'mean_nll':float(-probs.log().mean()),'perplexity':float((-probs.log().mean()).exp())}
    else: raise ValueError(name)
    plot_fixture(name,result)
    return result

def plot_fixture(name,result):
    """Computed teaching figures: separate units and show the underlying mechanism."""
    if name == 'generalization':
        fig,axs=plt.subplots(1,2,figsize=(8,3))
        axs[0].bar(['sample','population'],[result['empirical_risk'],result['population_risk']])
        axs[0].set_ylabel('Error probability')
        axs[1].bar(['row weighted','equal batches'],[result['weighted_batch_mean'],result['unweighted_batch_mean']])
        axs[1].set_ylabel('Mean loss in unequal-batch fixture')
    elif name == 'bias_variance':
        plt.figure(figsize=(6,3)); left=0
        for key in ['bias_squared','variance','noise_variance']:
            plt.barh(['expected squared error'],[result[key]],left=left,label=key)
            left+=result[key]
        plt.xlabel('Additive risk components'); plt.legend(fontsize=8)
    elif name == 'capacity':
        fig,axs=plt.subplots(1,2,figsize=(8,3))
        signs=np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
        axs[0].imshow(signs,cmap='coolwarm',vmin=-1,vmax=1,aspect='auto')
        axs[0].set(xticks=[0,1],xticklabels=['input 1','input 2'],yticks=range(4),yticklabels=['--','-+','+-','++'],title='All random-sign assignments')
        axs[1].bar(['constant class','all labelings'],[.5,1]);axs[1].set_ylabel('Mean best alignment')
    elif name == 'implicit':
        plt.figure(figsize=(5,4)); u=np.linspace(-.5,2.5,100)
        plt.plot(u,2-u,label='All perfect fits: w1+w2=2')
        for key in ['zero_start','nullspace_start']:
            a=result[key];plt.scatter(*a,s=70,label=key)
        plt.scatter(0,0,c='gray');plt.arrow(0,0,1,1,length_includes_head=True,head_width=.07,color='gray')
        plt.xlabel('w1');plt.ylabel('w2');plt.axis('equal');plt.legend(fontsize=8)
    elif name == 'scaling':
        plt.figure(figsize=(6,3)); n=np.asarray(result['sizes']);loss=np.asarray(result['losses'])
        plt.plot(n,loss,'o-',label='Total loss');plt.plot(n,loss-1,'s-',label='Excess above floor')
        plt.axhline(1,color='gray',ls='--',label='Stipulated floor');plt.xscale('log',base=4)
        plt.xlabel('Stipulated size N');plt.ylabel('Calculated loss');plt.legend(fontsize=8)
    elif name == 'flows':
        plt.figure(figsize=(6,3)); x=np.linspace(-6,8,500)
        plt.plot(x,np.exp(-x*x/2)/np.sqrt(2*np.pi),label='Base: N(0,1)')
        z=(x-1)/2;plt.plot(x,np.exp(-z*z/2)/np.sqrt(2*np.pi)/2,label='Flow: x=2z+1')
        plt.xlabel('Coordinate');plt.ylabel('Density');plt.legend()
    elif name == 'energy':
        fig,axs=plt.subplots(1,2,figsize=(7,3))
        axs[0].bar(['state A','state B'],[1,1/3]);axs[0].set_ylabel('Unnormalized weight')
        axs[1].bar(['state A','state B'],result['probabilities']);axs[1].set_ylabel('Normalized probability')
    elif name == 'taxonomy':
        fig,ax=plt.subplots(figsize=(8,3));ax.axis('off')
        for y,left,right,label in [(0.8,'Past tokens','Next-token distribution','Autoregressive: normalized factors'),(.5,'Prior latent z','Decoder distribution','VAE: integrate latent uncertainty'),(.2,'Noise sample z','Generated observation','GAN: sampler without tractable density')]:
            ax.text(.02,y,left,bbox=dict(boxstyle='round',fc='#d7e8ec'),va='center')
            ax.annotate('',(.57,y),(.27,y),arrowprops=dict(arrowstyle='->'))
            ax.text(.58,y,right,bbox=dict(boxstyle='round',fc='#e4ecd7'),va='center')
            ax.text(.3,y-.12,label,fontsize=8,ha='center')
    elif name == 'language':
        plt.figure(figsize=(6,3));plt.bar(['factor 1','factor 2','factor 3','joint'],[.5,.25,.8,result['sequence_probability']])
        plt.ylabel('Probability');plt.title('Product of conditional token probabilities')
    else:
        numeric={k:v for k,v in result.items() if isinstance(v,(float,int))}
        plt.figure(figsize=(7,3));plt.barh(list(numeric),list(numeric.values()),color='#287c8e')
        plt.title(name.replace('_',' ')+' — calculated fixture')
    savefig(name+'_fixture')

def mnist(device):
    from torchvision.datasets import MNIST
    train=MNIST(ROOT/'runs/nn/data',train=True,download=True)
    test=MNIST(ROOT/'runs/nn/data',train=False,download=True)
    gen=torch.Generator().manual_seed(123)
    ids=torch.randperm(len(train),generator=gen)
    # train and validation identities disjoint; test is official test split.
    def rows(ds,ix): return ds.data[ix].flatten(1).to(device).float()/255,ds.targets[ix].to(device)
    return rows(train,ids[:10000]),rows(train,ids[10000:12000]),rows(test,torch.arange(2000)),ids

class MLP(nn.Module):
    def __init__(self,width=128):
        super().__init__(); self.net=nn.Sequential(nn.Linear(784,width),nn.ReLU(),nn.Linear(width,10))
    def forward(self,x): return self.net(x)  # (B,10)

@torch.no_grad()
def classification(model,x,y):
    logits=model(x)  # (N,10)
    return {'accuracy':float(logits.argmax(-1).eq(y).float().mean()),'nll':float(F.cross_entropy(logits,y)),
            'ece':ece(logits.softmax(-1),y)[0]}

def classifier(args):
    (x,y),(vx,vy),(tx,ty),ids=mnist(args.device)
    model=MLP().to(args.device); opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    history=[]
    for epoch in range(20):
        model.train(); perm=torch.randperm(len(x),device=x.device)
        for ix in perm.split(256):
            opt.zero_grad(set_to_none=True); loss=F.cross_entropy(model(x[ix]),y[ix]); loss.backward(); opt.step()
        model.eval(); history.append({'epoch':epoch+1,'train':classification(model,x,y),'validation':classification(model,vx,vy)})
    # Temperature selected solely on validation NLL; checkpoint epoch predeclared.
    with torch.no_grad():
        v=model(vx); temps=torch.linspace(.5,3,51,device=x.device)
        losses=torch.stack([F.cross_entropy(v/t,vy) for t in temps]); temperature=float(temps[losses.argmin()])
        logits=model(tx); calibrated=ece((logits/temperature).softmax(-1),ty)[0]
    shifted=torch.zeros_like(tx.view(-1,28,28)); shifted[:,:,3:]=tx.view(-1,28,28)[:,:,:-3]
    adversarial=fgsm(model,tx,ty,.2)
    leaf=tx[:1].detach().requires_grad_(True); score=model(leaf)[0,ty[0]]
    saliency,=torch.autograd.grad(score,leaf)
    feature=torch.rand(1,784,device=x.device,requires_grad=True)
    for _ in range(100):
        score=model(feature)[0,3]-.01*feature.square().mean()
        g,=torch.autograd.grad(score,feature)
        feature=(feature+.03*g/g.norm().clamp_min(1e-8)).clamp(0,1).detach().requires_grad_(True)
    grid(torch.cat([tx[:1],saliency.abs()/saliency.abs().max(),adversarial[:1],feature.detach()]),'interpretability','Input | absolute saliency | FGSM | class-3 ascent',4)
    grid(torch.cat([tx[:8],shifted.flatten(1)[:8],adversarial[:8]]),'robustness','Clean / shifted right 3 pixels / FGSM epsilon=.2')
    _,bins=ece(logits.softmax(-1),ty)
    plt.figure(figsize=(5,4)); plt.plot([0,1],[0,1],'k--'); plt.scatter([r[1] for r in bins],[r[2] for r in bins],s=[r[0]/8+15 for r in bins]); plt.xlabel('Mean confidence'); plt.ylabel('Accuracy'); savefig('calibration')
    torch.save({'model':model.state_dict(),'temperature':temperature,'train_ids':ids[:10000], 'validation_ids':ids[10000:12000]},args.dest/'classifier.pt')
    return {'history':history,'test':classification(model,tx,ty),'temperature':temperature,'calibrated_test_ece':calibrated,
            'shifted':classification(model,shifted.flatten(1),ty),'fgsm':classification(model,adversarial,ty),
            'n_train':len(x),'n_validation':len(vx),'n_test':len(tx),'epsilon':.2}

def double_descent(args):
    (x,y),_,(tx,ty),_=mnist(args.device)
    x=x[:256].double(); y=y[:256]; tx=tx.double()
    noisy=y.clone(); noisy[:52]=(noisy[:52]+torch.randint(1,10,(52,),device=x.device))%10
    target=F.one_hot(noisy,10).double()  # (256,10)
    widths=[8,16,32,64,128,192,240,256,272,320,512,1024,2048]
    # One nested bank per seed. Frozen nonlinear first layer, trained minimum-norm readout.
    rows=[]
    for seed in [0,1,2]:
        torch.manual_seed(seed); w=torch.randn(784,2048,device=x.device,dtype=torch.float64)/28
        b=torch.randn(2048,device=x.device,dtype=torch.float64)*.1
        h=F.relu(x@w+b); ht=F.relu(tx@w+b)
        for width in widths:
            a=h[:,:width]; at=ht[:,:width]
            # SVD on CPU is reliable for rank-deficient ReLU designs; GPU computes features.
            readout=torch.linalg.lstsq(a.cpu(),target.cpu(),driver='gelsd',rcond=1e-10).solution.to(x.device)
            fit=a@readout; pred=at@readout
            rows.append({'seed':seed,'width':width,'train_mse':float((fit-target).square().mean()),
                         'train_error':float(fit.argmax(-1).ne(noisy).double().mean()),
                         'test_error':float(pred.argmax(-1).ne(ty).double().mean()),'readout_norm':float(readout.norm())})
    plt.figure(figsize=(7,4))
    for key in ['train_error','test_error']:
        values=np.array([[r[key] for r in rows if r['seed']==s] for s in [0,1,2]])
        plt.errorbar(widths,values.mean(0),yerr=values.std(0),label=key,marker='o',capsize=3)
    plt.xscale('log',base=2); plt.axvline(256,color='gray',ls='--'); plt.xlabel('Frozen ReLU hidden width'); plt.ylabel('Error fraction; mean ± seed SD'); plt.legend(); savefig('double_descent')
    return {'protocol':'random-feature MLP; only final linear layer fitted; not end-to-end SGD', 'label_flips':52,'n_train':256,'n_test':len(tx),'rows':rows}

class ModularMLP(nn.Module):
    def __init__(self,p=31):
        super().__init__(); self.embed=nn.Embedding(p,64); self.hidden=nn.Linear(128,128); self.out=nn.Linear(128,p)
    def forward(self,x):
        h=self.embed(x).flatten(1)  # (B,128)
        return self.out(self.hidden(h).square())  # (B,p)

def modular_split(p=31,device='cpu',fraction=.4):
    """Every (a,b) pair mod p with its label (a+b) mod p, and a random train/validation index split.
    One randperm call, so grokking draws the same random numbers as before this helper existed."""
    pairs=torch.cartesian_prod(torch.arange(p),torch.arange(p)).to(device)
    labels=pairs.sum(-1)%p; perm=torch.randperm(len(pairs),device=device)
    cut=int(fraction*len(pairs))
    return pairs,labels,perm[:cut],perm[cut:]

def grokking(args):
    p=31; pairs,labels,train,val=modular_split(p,args.device)
    model=ModularMLP(p).to(args.device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=args.weight_decay,betas=(.9,.98))
    history=[]; start=time.monotonic()
    for step in range(1,args.steps+1):
        opt.zero_grad(set_to_none=True); loss=F.cross_entropy(model(pairs[train]),labels[train]); loss.backward(); opt.step()
        if step==1 or step%100==0:
            with torch.no_grad():
                logits=model(pairs); row={'step':step,'train_accuracy':float(logits[train].argmax(-1).eq(labels[train]).float().mean()),'validation_accuracy':float(logits[val].argmax(-1).eq(labels[val]).float().mean()),'train_loss':float(F.cross_entropy(logits[train],labels[train])),'validation_loss':float(F.cross_entropy(logits[val],labels[val])),'norm':float(sum(v.square().sum() for v in model.parameters()).sqrt())}
                history.append(row)
            if step%2000==0: print(json.dumps(row),flush=True)
            if time.monotonic()-start>420: break
    suffix=f'grokking_wd{args.weight_decay:g}'
    plt.figure(figsize=(7,4))
    for key in ['train_accuracy','validation_accuracy']: plt.plot([r['step'] for r in history],[r[key] for r in history],label=key)
    plt.xlabel('AdamW update'); plt.ylabel('Accuracy'); plt.legend(); savefig(suffix)
    torch.save({'model':model.state_dict(),'train':train,'validation':val},args.dest/'grokking.pt')
    return {'p':p,'train_size':len(train),'validation_size':len(val),'weight_decay':args.weight_decay,'history':history,
            'first_train_100':next((r['step'] for r in history if r['train_accuracy']==1),None),
            'first_validation_95':next((r['step'] for r in history if r['validation_accuracy']>=.95),None)}

class Autoencoder(nn.Module):
    def __init__(self,variational=False):
        super().__init__(); self.variational=variational
        self.encoder=nn.Sequential(nn.Linear(784,256),nn.ReLU(),nn.Linear(256,32 if variational else 16))
        self.decoder=nn.Sequential(nn.Linear(16,256),nn.ReLU(),nn.Linear(256,784))
    def forward(self,x):
        h=self.encoder(x)  # (B,32) VAE or (B,16) AE
        if self.variational:
            mu,lv=h.chunk(2,-1); z=reparameterize(mu,lv,torch.randn_like(mu))
            return self.decoder(z),mu,lv
        return self.decoder(h)

def autoencoder(args):
    (x,_),_,(tx,_),_=mnist(args.device); var=args.lab=='vae'
    if var:
        # Fixed threshold: actual binary observations for a Bernoulli decoder.
        x=(x>.5).float()  # (N,784)
        tx=(tx>.5).float()  # (Ntest,784)
    model=Autoencoder(var).to(args.device); opt=torch.optim.Adam(model.parameters(),lr=.001)
    history=[]
    for epoch in range(25):
        perm=torch.randperm(len(x),device=x.device); sums=np.zeros(2)
        for ix in perm.split(256):
            opt.zero_grad(set_to_none=True)
            if var:
                logits,mu,lv=model(x[ix]); kl=gaussian_kl(mu,lv).mean()
            else: logits=model(x[ix]); kl=logits.new_zeros(())
            reconstruction=F.binary_cross_entropy_with_logits(logits,x[ix],reduction='none').sum(-1).mean()
            loss=reconstruction+kl; loss.backward(); opt.step(); sums += np.array([float(reconstruction.detach()),float(kl.detach())])*len(ix)
        history.append({'epoch':epoch+1,'reconstruction_nats':float(sums[0]/len(x)),'kl_nats':float(sums[1]/len(x))})
    model.eval()
    with torch.no_grad():
        h=model.encoder(tx[:8]); z=h[:,:16]; recon=model.decoder(z).sigmoid()
        interpolated=torch.lerp(z[:1],z[1:2],torch.linspace(0,1,8,device=x.device)[:,None])
        grid(torch.cat([tx[:8],recon,model.decoder(interpolated).sigmoid()]),args.lab+'_recon','Input / reconstruction / latent interpolation')
        samples=model.decoder(torch.randn(32,16,device=x.device)).sigmoid()  # (32,784)
        if var:
            grid(samples,'vae_means','VAE decoder means for unselected prior latents')
            samples=torch.bernoulli(samples)  # (32,784), actual Bernoulli observations
        grid(samples,args.lab+'_samples',args.lab.upper()+' standard-normal latent samples (unselected)')
        if var: logits,mu,lv=model(tx); kl=gaussian_kl(mu,lv).mean()
        else: logits=model(tx); kl=logits.new_zeros(())
        test_bce=F.binary_cross_entropy_with_logits(logits,tx,reduction='none').sum(-1).mean()
    torch.save(model.state_dict(),args.dest/(args.lab+'.pt'))
    return {'history':history,'test_reconstruction_nats':float(test_bce),'test_kl_nats':float(kl),'latent_dimensions':16,'epochs':25,'n_train':len(x),'binarized':var}

class Generator(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.ConvTranspose2d(32,64,7),nn.BatchNorm2d(64),nn.ReLU(),nn.ConvTranspose2d(64,32,4,2,1),nn.BatchNorm2d(32),nn.ReLU(),nn.ConvTranspose2d(32,1,4,2,1),nn.Tanh())
    def forward(self,z): return self.net(z)  # (B,1,28,28)

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(1,32,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(32,64,4,2,1),nn.LeakyReLU(.2),nn.Flatten(),nn.Linear(64*7*7,1))
    def forward(self,x): return self.net(x).flatten()  # (B,)

def gan(args):
    (x,_),_,_,_=mnist(args.device); x=x.reshape(-1,1,28,28)*2-1
    g=Generator().to(x.device); d=Discriminator().to(x.device)
    go=torch.optim.Adam(g.parameters(),lr=.0002,betas=(.5,.999)); do=torch.optim.Adam(d.parameters(),lr=.0002,betas=(.5,.999))
    history=[]; start=time.monotonic(); fixed=torch.randn(32,32,1,1,device=x.device)
    for step in range(1,2001):
        real=x[torch.randint(len(x),(64,),device=x.device)]; noise=torch.randn(64,32,1,1,device=x.device)
        fake=g(noise); do.zero_grad(set_to_none=True)
        dl=F.softplus(-d(real)).mean()+F.softplus(d(fake.detach())).mean(); dl.backward(); do.step()
        go.zero_grad(set_to_none=True)
        for p in d.parameters(): p.requires_grad_(False)
        gl=F.softplus(-d(fake)).mean(); gl.backward(); go.step()
        for p in d.parameters(): p.requires_grad_(True)
        if step%100==0:
            history.append({'step':step,'d_loss':float(dl.detach()),'g_loss':float(gl.detach())})
            if time.monotonic()-start>250: break
    g.eval()
    with torch.no_grad(): samples=(g(fixed)+1)/2
    grid(samples,'gan_samples','DCGAN: fixed, unselected latent grid')
    torch.save({'generator':g.state_dict(),'discriminator':d.state_dict()},args.dest/'gan.pt')
    return {'history':history,'steps':step,'batch_size':64,'sample_pixel_std':float(samples.std()),'n_train':len(x)}

class Denoiser(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(6,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,2))
    def forward(self,x,t):
        ts=t[:,None].float()/100  # (B,1)
        return self.net(torch.cat([x,ts,ts.square(),torch.sin(2*math.pi*ts),torch.cos(2*math.pi*ts)],-1))

def diffusion(args):
    device=args.device; steps=100
    beta=torch.linspace(.0001,.1,steps,device=device); alpha=1-beta; ab=alpha.cumprod(0)
    angles=torch.arange(8,device=device)*2*math.pi/8; centers=2*torch.stack([angles.cos(),angles.sin()],-1)
    def draw(n): return centers[torch.randint(8,(n,),device=device)]+.12*torch.randn(n,2,device=device)
    model=Denoiser().to(device); opt=torch.optim.Adam(model.parameters(),lr=.001); history=[]
    for step in range(1,20001):
        x=draw(256); t=torch.randint(steps,(256,),device=device); eps=torch.randn_like(x)
        xt=q_sample(x,eps,ab[t,None]); opt.zero_grad(set_to_none=True)
        loss=F.mse_loss(model(xt,t),eps); loss.backward(); opt.step()
        if step%200==0: history.append({'step':step,'noise_mse':float(loss.detach())})
    with torch.no_grad():
        z=torch.randn(4000,2,device=device)
        for t in reversed(range(steps)):
            pred=model(z,torch.full((len(z),),t,device=device)); mean=(z-beta[t]/(1-ab[t]).sqrt()*pred)/alpha[t].sqrt()
            variance=beta[t]*(1-ab[t-1])/(1-ab[t]) if t>0 else beta.new_zeros(())
            z=mean+variance.sqrt()*torch.randn_like(z) if t>0 else mean
        reference=draw(4000); nearest=torch.cdist(z,centers).argmin(-1); counts=torch.bincount(nearest,minlength=8)
        distances=torch.cdist(z,centers).min(-1).values
    fig,axs=plt.subplots(1,3,figsize=(11,3.5))
    for ax,a,title in zip(axs,[reference,q_sample(reference,torch.randn_like(reference),ab[-1]),z],['Data','Forward t=100','Reverse samples']):
        a=a.cpu().numpy(); ax.scatter(a[:,0],a[:,1],s=2,alpha=.3); ax.set(xlim=(-4,4),ylim=(-4,4),title=title,aspect='equal')
    savefig('diffusion'); torch.save(model.state_dict(),args.dest/'diffusion.pt')
    return {'history':history,'mode_counts':counts.tolist(),'mean_distance_to_mode':float(distances.mean()),'within_035':float((distances<.35).float().mean()),'terminal_alpha_bar':float(ab[-1]),'steps':20000}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--item',choices=ITEMS+['all'],default=None)
    parser.add_argument('--lab',choices=['classifier','double_descent','grokking','autoencoder','vae','gan','diffusion'])
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--steps',type=int,default=100000)
    parser.add_argument('--weight-decay',type=float,default=1.)
    parser.add_argument('--out',type=Path,default=None,help='write receipts and figures under this directory instead of work/day0/nn3 and tutorial/figures/nn (use it for your own runs)')
    args=parser.parse_args()
    global OUT, FIG
    if args.out is not None: OUT = FIG = args.out.resolve()
    if not args.item and not args.lab: parser.error('select --item or --lab')
    torch.set_num_threads(4); torch.manual_seed(args.seed); np.random.seed(args.seed)
    name=args.lab or args.item; stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    args.dest=OUT/(stamp+'_'+name); args.dest.mkdir(parents=True)
    start=time.monotonic(); metadata={'host':platform.node(),'architecture':platform.machine(),'torch':torch.__version__, 'command':__import__('sys').argv,'seed':args.seed,'device':args.device,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if args.device=='cuda':
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; run under host GPU access and flock')
        metadata['gpu']=torch.cuda.get_device_name(0)
    if args.lab:
        fn={'classifier':classifier,'double_descent':double_descent,'grokking':grokking,'autoencoder':autoencoder,'vae':autoencoder,'gan':gan,'diffusion':diffusion}[args.lab]
        result=fn(args)
    else: result={i:demos(i) for i in (ITEMS if args.item=='all' else [args.item])}
    if args.device=='cuda': torch.cuda.synchronize()
    record={'metadata':metadata,'seconds':time.monotonic()-start,'result':result}
    (args.dest/'result.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print(json.dumps(record,indent=2,allow_nan=False)); print('RECEIPT',args.dest)

if __name__=='__main__': main()
