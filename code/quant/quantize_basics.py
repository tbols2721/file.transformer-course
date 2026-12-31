"""CPU reference quantizers. Integer codes are unpacked: this is NOT a fast kernel.
All examples are deterministic. Run with --demo, --tables, --activations, or --layer.
"""
from dataclasses import dataclass
from pathlib import Path
import argparse, json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT/'runs/hf_cache/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775'

@dataclass
class Quantized:
    codes: np.ndarray
    scale: np.ndarray
    zero: np.ndarray
    shape: tuple
    layout: str
    group_size: int
    bits: int

def quantize(w, bits=8, layout='tensor', group_size=128, symmetric=True):
    """w: (out, in). Groups run along the input columns within each output row.
    Symmetric excludes the most negative signed code; affine includes zero in range.
    """
    a = np.asarray(w, dtype=np.float64)                 # (out, in)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError('finite 2-D weights required')
    if not 2 <= bits <= 8 or group_size <= 0:
        raise ValueError('bits must be 2..8 and group_size positive')
    if layout == 'tensor':
        v = a.reshape(1, -1)                           # (1, out*in)
    elif layout == 'channel':
        v = a                                         # (out, in)
    elif layout == 'group':
        pad = (-a.shape[1]) % group_size
        v = np.pad(a, ((0,0),(0,pad))).reshape(a.shape[0],-1,group_size) # (out, groups, g)
    else:
        raise ValueError('layout must be tensor/channel/group')
    if symmetric:
        hi = 2**(bits-1)-1
        scale = np.max(np.abs(v),axis=-1,keepdims=True)/hi # (...,1)
        scale = np.where(scale == 0, 1., scale)          # (...,1)
        zero = np.zeros_like(scale)                     # (...,1)
        q = np.clip(np.rint(v/scale), -hi, hi)           # (..., g)
    else:
        hi = 2**bits-1
        lo_w = np.minimum(v.min(axis=-1,keepdims=True),0) # (...,1)
        hi_w = np.maximum(v.max(axis=-1,keepdims=True),0) # (...,1)
        scale = (hi_w-lo_w)/hi                           # (...,1)
        scale = np.where(scale == 0, 1., scale)          # (...,1)
        zero = np.clip(np.rint(-lo_w/scale),0,hi)         # (...,1)
        q = np.clip(np.rint(v/scale)+zero,0,hi)          # (...,g)
    return Quantized(q.astype(np.int16), scale, zero, a.shape, layout, group_size,bits)

def dequantize(q):
    v = (q.codes.astype(np.float64)-q.zero)*q.scale       # layout-dependent
    if q.layout == 'group':
        return v.reshape(q.shape[0],-1)[:,:q.shape[1]]    # (out,in), discard padding
    return v.reshape(q.shape)                           # (out,in)

def quantize_torch(w, bits=8, group_size=None):
    """Symmetric torch implementation: (out,in), per-channel or per-group.
    Returns codes (unpacked int8), scales (fp32), reconstructed weights (fp32).
    """
    if w.ndim != 2 or not 2 <= bits <= 8 or not torch.isfinite(w).all():
        raise ValueError('finite matrix and bits in 2..8 required')
    g = w.shape[1] if group_size is None else group_size
    if g <= 0: raise ValueError('positive group size required')
    x = torch.nn.functional.pad(w.float(),(0,(-w.shape[1])%g)) # (out,padded_in)
    x = x.reshape(w.shape[0],-1,g)                      # (out,groups,g)
    hi = 2**(bits-1)-1
    s = x.abs().amax(-1,keepdim=True)/hi                 # (out,groups,1)
    s = torch.where(s == 0, torch.ones_like(s),s)        # (out,groups,1)
    q = (x/s).round().clamp(-hi,hi).to(torch.int8)        # (out,groups,g)
    r = (q.float()*s).reshape(w.shape[0],-1)[:,:w.shape[1]] # (out,in)
    return q, s, r

def load_cpu():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAPSHOT,local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(SNAPSHOT,local_files_only=True,dtype=torch.float32).eval()
    return tok,model

def examples():
    a=np.array([[-1.,-.4,.2,1.]])                        # (1,4)
    q=quantize(a,3,symmetric=False)
    print('affine: scale',q.scale.ravel(),'zero',q.zero.ravel(),'codes',q.codes.ravel(),'reconstruction',np.round(dequantize(q),6).ravel())
    q=quantize(a,3)
    print('symmetric: scale',q.scale.ravel(),'codes',q.codes.ravel(),'reconstruction',np.round(dequantize(q),6).ravel())
    d=.25; e=np.random.default_rng(0).uniform(-d/2,d/2,1_000_000)
    print(f'Delta={d}, analytic variance={d*d/12:.8f}, sampled variance={e.var():.8f}')
    print('int4 packed bytes plus fp16 scales per weight:',[(g,round(.5+2/g,6)) for g in (32,64,128)])
    print('MSE example',np.mean((np.array([1.,2.])-np.array([1.1,1.9]))**2))
    u=np.array([1.,2.]);v=np.array([1.1,1.9])
    print('cosine example',u@v/np.linalg.norm(u)/np.linalg.norm(v))

def tables():
    print('7B payload and ideal bandwidth ceiling, decimal GB, reference bandwidth=262 GB/s')
    for name,b in [('fp16/bf16',2),('int8',1),('int4/plain-fp4',.5),('NVFP4+block-scale',.5625)]:
        print(f'{name:20s} weights={7e9*b/1e9:.4f} GB ceiling={262e9/(7e9*b):.4f} tok/s')
    print('Ch32 exact shape: 6476697600 bf16 parameters; measured 70.497 ms ->',f'{1000/70.497:.4f} tok/s; 262 GB/s weight-only ceiling={262e9/(6476697600*2):.4f}')
    L,H,D,T=32,8,128,32768
    for b in (2,1):
        per=2*L*H*D*b
        print(f'GQA KV: bytes/value={b} B/token={per} context={T} total={per*T/1e9:.9f} GB')
    print('7B combined @32768 context: weight GB | bf16 KV GB | int8/fp8 KV GB')
    for name,b in [('bf16',2),('int8',1),('int4',.5),('NVFP4',.5625)]:
        print(name,f'{7*b:.6f}',f'{7*b+2*L*H*D*2*T/1e9:.6f}',f'{7*b+2*L*H*D*T/1e9:.6f}')
    print('MHA KV @32768, 32 KV heads bf16 GB=',2*32*32*128*2*32768/1e9)
    print('Weight-only deployment, decimal GB; planning budget=121 GB')
    for N in (7,14,70):
        print(f'{N}B bf16={N*2:.3f} int8={N:.3f} int4-g128-fp16scales={N*(.5+2/128):.3f} NVFP4={N*.5625:.3f} GB')
    print('121 GiB in decimal GB=',121*2**30/1e9)
    levels=np.array([0,.5,1,1.5,2,3,4,6])
    x=np.array([.7,1.7,2.6,5.4]); q=levels[np.abs(x[:,None]-levels).argmin(1)]
    print('E2M1 positive levels',levels,'example',x,'->',q)
    print('NVFP4 block bytes=',16*.5+1,'bytes/weight=',(16*.5+1)/16,'7B storage with tensor scale=',7e9*.5625+4)
    print('PPL example: mean NLL=2 ->',np.exp(2),'delta from NLL=2.01 ->',np.exp(2.01)-np.exp(2))

def activations():
    x=np.array([[1.,100.],[2.,-100.]])                   # (2,2)
    w=np.array([[.5,.02]])                             # (1,2)
    s=np.array([1.,100.])                              # (2,)
    qs=quantize(x,8); out=dequantize(qs)@w.T            # (2,1)
    smooth=(x/s)@(w*s).T                               # (2,1)
    smooth_q=dequantize(quantize(x/s,8))@(w*s).T         # (2,1)
    print('X',x.tolist(),'W',w.tolist(),'baseline',(x@w.T).ravel())
    print('int8 per-tensor X',(dequantize(qs)).tolist(),'output',out.ravel())
    print('SmoothQuant identity',smooth.ravel(),'smoothed int8 output',smooth_q.ravel())
    print('AWQ identity max error',np.max(np.abs((x/s)@(w*s).T-x@w.T)))

@torch.inference_mode()
def layer():
    tok,model=load_cpu()
    ids=tok((ROOT/'runs/41/wikitext_slice.txt').read_text(),return_tensors='pt').input_ids[:,:256] # (1,T)
    captured=[]
    lin=model.model.layers[0].self_attn.q_proj
    hook=lin.register_forward_pre_hook(lambda m,args:captured.append(args[0].detach().float().cpu()))
    model(ids,use_cache=False); hook.remove()
    x=captured[0].reshape(-1,lin.in_features)            # (tokens,in)
    w=lin.weight.detach().float().cpu()                 # (out,in)
    torch.save(dict(x=x,w=w),ROOT/'runs/41/layer.pt')
    y=x@w.T                                           # (tokens,out), q_proj bias omitted in BOTH outputs
    print('real layer=model.layers.0.self_attn.q_proj; weights',tuple(w.shape),'activations',tuple(x.shape))
    print(f'weight absmax={w.abs().max():.6f}, median abs={w.abs().median():.6f}; activation absmax={x.abs().max():.6f}')
    print('bits layout weight_MSE output_MSE mean_output_cosine')
    rows=[]
    for bits in (8,4,3):
        for layout,g in [('tensor',128),('channel',128),('group',32),('group',64),('group',128)]:
            q=quantize(w.numpy(),bits,layout,g); r=torch.from_numpy(dequantize(q)).float() # (out,in)
            yh=x@r.T                                  # (tokens,out)
            mse=(w-r).square().mean().item(); omse=(y-yh).square().mean().item()
            cos=torch.nn.functional.cosine_similarity(y,yh,dim=-1).mean().item() # scalar
            print(f'{bits} {layout+str(g) if layout=="group" else layout:10s} {mse:.8g} {omse:.8g} {cos:.8f}')
            rows.append(dict(bits=bits,layout=layout,group_size=g,weight_mse=mse,output_mse=omse,cosine=cos))
    (ROOT/'runs/41/layer.json').write_text(json.dumps(rows,indent=2))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(10,3.5))
    ax[0].hist(w.numpy().ravel(),bins=160,log=True);ax[0].set(xlabel='q_proj weight',ylabel='count (log)',title='Actual cached Qwen weights')
    ax[1].plot(w.abs().amax(1).numpy());ax[1].set(xlabel='output row',ylabel='max |weight|',title='Different rows need different scales')
    fig.tight_layout();fig.savefig(ROOT/'tutorial/figures/quant41_weights.png');plt.close(fig)
    print('saved runs/41/layer.pt and tutorial/figures/quant41_weights.png')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['demo','tables','activations','layer'],default='demo')
    args=p.parse_args();globals()[{'demo':'examples'}.get(args.mode,args.mode)]()
