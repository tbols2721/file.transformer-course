"""Chapter 44 bounded bug reproductions. No downloads or installs.

GPU: flock ~/file.transformer/.gpu.lock timeout 600 .venv/bin/python ...
Each case writes JSON under runs/44; --bug all is CPU-compatible as well.
"""
import argparse
import contextlib
import copy
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import tempfile
import time

import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
OUT = None
FIG = None

def output_root():
    return OUT if OUT is not None else ROOT / "runs/44"

def figure_root():
    return FIG if FIG is not None else ROOT / "tutorial/figures"
sys.path.insert(0, str(ROOT / "code/lab_gpt"))
from my_gpt import GPT, GPTConfig, RMSNorm
from train_gpt import CharTokenizer, make_optimizer, lr_at, load_text, get_batch
from diagnostics import Diagnostics, grad_norm, require_finite, masked_loss, noise_scale

torch.set_num_threads(4)


def build(device="cpu", post=False, dropout=False, tiny=False):
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=90, d_model=32 if tiny else 128,
                    n_layers=1 if tiny else 6, n_heads=4, n_kv_heads=2,
                    d_ff=80 if tiny else 352, max_seq_len=512)
    model = GPT(cfg).to(device)
    if post:
        for block in model.blocks:
            block.__class__ = PostBlock
            block.attn_norm = nn.LayerNorm(cfg.d_model).to(device)
            block.ffn_norm = nn.LayerNorm(cfg.d_model).to(device)
    if dropout:
        model.embed = nn.Sequential(model.embed, nn.Dropout(0.5))
    return model


class PostBlock(nn.Module):
    """Local intervention: Ch19 scaffold with post-residual LayerNorm."""
    def forward(self, x, cos, sin, cache=None):
        x = self.attn_norm(x + self.attn(x, cos, sin, cache))  # (B,T,D)
        return self.ffn_norm(x + self.ffn(x))  # (B,T,D)


def batch(device, seed=10, B=4, T=32):
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randint(90, (B, T + 1), generator=g)  # (B,T+1)
    return tokens[:, :-1].to(device), tokens[:, 1:].to(device)


def loss_fn(model, x, y):
    logits = model(x)  # (B,T,V)
    return F.cross_entropy(logits.float().flatten(0, 1), y.flatten())


def trace(device, lr=0.003, steps=60, warmup=0, post=False, target_self=False,
          schedule=None, zero=True, dropout=False):
    model = build(device, post=post, dropout=dropout)
    opt = make_optimizer(model, lr, 0.0)
    x, y = batch(device)
    if target_self:
        y = x
    losses, norms, lrs = [], [], []
    for step in range(steps):
        rate = schedule(step) if schedule else lr * min(1.0, (step + 1) / max(1, warmup))
        for group in opt.param_groups:
            group["lr"] = rate
        if zero:
            opt.zero_grad(set_to_none=True)
        loss = loss_fn(model, x, y)
        loss.backward()
        norms.append(grad_norm(model))
        losses.append(float(loss.detach()))
        lrs.append(rate)
        opt.step()
    return dict(loss=losses, norm=norms, lr=lrs), model, opt


def compact(name, values):
    print(f"{name}: first={values['loss'][0]:.4f} final={values['loss'][-1]:.4f} "
          f"max={max(values['loss']):.4f} max_grad={max(values['norm']):.4f}")


def toolkit(device):
    model = build(device)
    opt = make_optimizer(model, 0.003, 0.1)
    x, y = batch(device)
    print(f"params={model.num_params()} B={x.shape[0]} T={x.shape[1]} V={model.cfg.vocab_size}")
    with Diagnostics(model) as diag:
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model, x, y)
        require_finite("loss", loss)
        loss.backward()
        norm = grad_norm(model)
        diag.before_step()
        opt.step()
        ratios = diag.update_ratios()
        if device == "cuda":
            torch.cuda.synchronize()
        diag.dashboard(0, float(loss.detach()), opt, norm, ratios, x.numel(), time.perf_counter()-t0)
        print(f"hooked_forward={len(diag.forward)} hooked_backward={len(diag.backward)} "
              f"ratio_layers={len(ratios)}")
    noise = noise_scale(torch.tensor([1., 3.]), torch.tensor([3., 1.]), 2)
    print("noise_example=" + json.dumps(noise))
    # Real independent microbatch gradients at frozen parameters.
    gradients = []
    for seed in (11, 12):
        opt.zero_grad(set_to_none=True)
        a, b = batch(device, seed)
        loss_fn(model, a, b).backward()
        gradients.append(torch.cat([p.grad.detach().flatten().cpu() for p in model.parameters()]))
    print("noise_measured=" + json.dumps(noise_scale(*gradients, 4)))
    # Capture the actual traceback separately; print just the decisive line.
    import io
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stderr(buffer), torch.autograd.detect_anomaly():
            z = torch.tensor(0.0, device=device, requires_grad=True)  # ()
            (z / z).backward()
    except RuntimeError as exc:
        print("anomaly=" + str(exc).splitlines()[0])
    (output_root() /  "anomaly.txt").write_text(buffer.getvalue())
    return dict(params=model.num_params(), noise=noise)


def lr(device):
    result = {}
    for name, rate in (("high", .1), ("low", 1e-7), ("fixed", .003)):
        result[name], _, _ = trace(device, lr=rate)
        compact(name, result[name])
    return result


def warmup(device):
    result = {}
    for name, rate, warm in (("no_warmup", .01, 0), ("warmup_only", .01, 40),
                             ("fixed", .005, 40)):
        result[name], _, _ = trace(device, lr=rate, steps=100, warmup=warm, post=True)
        compact(name, result[name])
    print("intervention=post-residual LayerNorm; Ch19 decoder scaffold, not Ch18's reversal task")
    return result


def fp16(device):
    model = build(device)
    x, y = batch(device)
    opt = make_optimizer(model, .003, 0.)
    with torch.autocast(device_type=device, dtype=torch.float16):
        logits = model(x)  # (B,T,V)
        huge = logits * 1e6
    badloss = F.cross_entropy(huge.float().flatten(0, 1), y.flatten())
    print(f"forward_overflow: logits_finite={bool(torch.isfinite(huge).all())} loss={float(badloss.detach())}")
    scaler = torch.amp.GradScaler(device, init_scale=2**20, backoff_factor=.5)
    rows = []
    for step in range(8):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=torch.float16):
            goodloss = loss_fn(model, x, y)
        old = model.embed.weight.detach().clone()
        scale = scaler.get_scale()
        scaler.scale(goodloss).backward()
        scaler.unscale_(opt)
        finite = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())
        if finite:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        scaler.step(opt)
        scaler.update()
        moved = bool((old != model.embed.weight).any())
        rows.append(dict(scale=scale, finite=finite, updated=moved))
        print(f"scaler step={step} scale={scale:.0f} grad_finite={finite} updated={moved}")
    return dict(forward_loss=str(float(badloss.detach())), scaler=rows)


def bf16(device):
    model = build(device)
    result = {}
    for T in (32, 512):
        x, _ = batch(device, B=1, T=T)
        with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.bfloat16):
            model(x)
            block = model.blocks[0]
            h = block.attn_norm(model.embed(x))  # (1,T,D)
            q = block.attn.wq(h).view(1,T,4,32).transpose(1,2)  # (1,H,T,Dk)
            k = block.attn.wk(h).view(1,T,2,32).transpose(1,2).repeat_interleave(2,1)
            scores = q @ k.transpose(-1,-2) / math.sqrt(32)  # (1,H,T,T)
        result[str(T)] = float(scores.abs().max())
        print(f"T={T} normal_scores_finite={bool(torch.isfinite(scores).all())} maxabs={result[str(T)]:.4f}")
    with torch.no_grad():
        q_bad, k_bad = q * 1e20, k * 1e20
        scores_bad = q_bad @ k_bad.transpose(-1,-2) / math.sqrt(32)
        scores32 = q_bad.float() @ k_bad.float().transpose(-1,-2) / math.sqrt(32)
        fixed = (q.float() / math.sqrt(32)) @ k.float().transpose(-1,-2)
    print(f"injected_runaway: bf16_finite={bool(torch.isfinite(scores_bad).all())} "
          f"fp32_finite={bool(torch.isfinite(scores32).all())} "
          f"softmax_finite={bool(torch.isfinite(scores_bad.softmax(-1)).all())}")
    print(f"fixed_original_scale: finite={bool(torch.isfinite(fixed.softmax(-1)).all())}")
    return result


def masking(device):
    result = {}
    for name, same in (("self_target", True), ("fixed_shift", False)):
        result[name], model, _ = trace(device, target_self=same)
        compact(name, result[name])
    x, y = batch(device)
    with torch.no_grad():
        logits = model(x)
        keep = torch.zeros_like(y, dtype=torch.bool)
        keep[:, -4:] = True
        losses = F.cross_entropy(logits.flatten(0,1), y.flatten(), reduction="none").view_as(y)
        wrong = (losses * keep).mean()
        right = masked_loss(logits,y,keep)
    print(f"mask_wrong_denominator={float(wrong):.6f} fixed={float(right):.6f} "
          f"supervised={int(keep.sum())} total={keep.numel()}")
    print(f"x_prefix={x[0,:5].tolist()} y_prefix={y[0,:5].tolist()}")
    return result


def leakage(device):
    values, model, _ = trace(device)
    x, y = batch(device)
    freshx, freshy = batch(device, seed=99)
    with torch.no_grad():
        train = float(loss_fn(model, freshx, freshy))
        val = float(loss_fn(model,x,y))
    train_ids, bad_ids, fixed_ids = set(range(128)), set(range(128)), set(range(128,256))
    print(f"fresh_train_loss={train:.4f} leaked_val_loss={val:.4f} "
          f"bad_overlap={len(train_ids & bad_ids)} fixed_overlap={len(train_ids & fixed_ids)}")
    print(f"fixed_disjoint_val_loss={train:.4f} (same fresh batch as control)")
    return dict(train=train, leaked_val=val, fixed_val=train, memorized=values)


def modes(device):
    model=build(device,dropout=True)
    x,y=batch(device)
    model.train()
    with torch.no_grad():
        a,b=model(x),model(x)
    model.eval()
    c,d=model(x),model(x)
    print(f"forgot_eval_equal={bool(torch.equal(a,b))} fixed_eval_equal={bool(torch.equal(c,d))} "
          f"eval_requires_grad={c.requires_grad}")
    print(f"forgot_train_dropout_active={model.embed[1].training}")
    model.train()
    print(f"fixed_train_dropout_active={model.embed[1].training}")
    return dict(train_equal=bool(torch.equal(a,b)),eval_equal=bool(torch.equal(c,d)))


def zero_grad(device):
    model=build(device)
    x,y=batch(device)
    loss_fn(model,x,y).backward()
    first=grad_norm(model)
    loss_fn(model,x,y).backward()
    second=grad_norm(model)
    model.zero_grad(set_to_none=True)
    loss_fn(model,x,y).backward()
    fixed=grad_norm(model)
    print(f"first_norm={first:.6f} accumulated_norm={second:.6f} fixed_norm={fixed:.6f} ratio={second/first:.6f}")
    return dict(first=first,bad=second,fixed=fixed)


def clipping(device):
    model=build(device)
    x,y=batch(device)
    (loss_fn(model,x,y)*1e4).backward()
    before=grad_norm(model)
    returned=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
    after=grad_norm(model)
    print(f"injected_loss_multiplier=10000 before={before:.4f} clip_return={returned:.4f} after={after:.6f}")
    return dict(before=before,after=after)


def heads(device):
    model=build(device)
    x,_=batch(device)
    with torch.no_grad():
        model(x)
        p=model.blocks[0].attn.attn_weights[:,:,-1,:]  # (B,H,T), fully visible row
        base=p.clamp_min(1e-30).log()  # (B,H,T)
        for temp in (.00001,1.,1000.):
            scores=(base/temp).requires_grad_()
            probs=scores.softmax(-1)
            entropy=-(probs*probs.clamp_min(1e-30).log()).sum(-1).mean()
            print(f"temperature={temp:g} entropy={float(entropy):.6f} maxprob={float(probs.max()):.6f}")
    # Use a representative nonconstant value readout to see saturation gradients.
    rows=[]
    for temp in (.00001,1.):
        scores=(base/temp).detach().requires_grad_()
        probs=scores.softmax(-1)
        values=torch.arange(probs.shape[-1],device=device).float()  # (T,)
        (probs*values).sum().backward()
        rows.append(float(scores.grad.norm()))
    print(f"score_gradient_norm cold={rows[0]:.6f} fixed={rows[1]:.6f}")
    with torch.no_grad():
        model.blocks[0].attn.wq.weight.zero_()
        model(x)
        dead=model.blocks[0].attn.attn_weights[:,:,-1,:]
        print(f"zero_query_heads_std_across_keys={float(dead.std(-1).max()):.6f}")
    return dict(score_grads=rows)


def tokenizer(device):
    _,model,_=trace(device)
    good=CharTokenizer([chr(33+i) for i in range(90)])
    wrong=CharTokenizer(list(reversed(good.chars)))
    x,_=batch(device)
    text=good.decode(x[0,:5].tolist())
    a,b=good.encode(text),wrong.encode(text)
    with torch.no_grad():
        pa=model(torch.tensor([a],device=device))[:,-1].argmax(-1).item()
        pb=model(torch.tensor([b],device=device))[:,-1].argmax(-1).item()
    print(f"train_ids={a} wrong_ids={b} train_decode={good.decode(a)!r} wrong_decode={wrong.decode(a)!r}")
    print(f"next_good={good.decode([pa])!r} next_wrong={wrong.decode([pb])!r}")
    restored=CharTokenizer(good.chars)
    print(f"fixed_ids={restored.encode(text)} match={restored.encode(text)==a}")
    return dict(good=a,bad=b)


def schedule(device):
    bad=lambda s: .003*max(0.,1-s/8)
    fixed=lambda s: lr_at(s,.003,.0003,8,60)
    result={}
    for name,fn in (("early_zero",bad),("fixed",fixed)):
        result[name],_,_=trace(device,schedule=fn)
        compact(name,result[name])
        print(f"{name}: lr[0,8,30,59]={[fn(s) for s in (0,8,30,59)]}")
    return result


def decay(device):
    result={}
    for name,wrong in (("all_parameters",True),("fixed_groups",False)):
        model=build(device)
        opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.5) if wrong else make_optimizer(model,.01,.5)
        initial=model.norm.weight.detach().clone()
        embedding=model.embed.weight.detach().clone()
        for step in range(20):
            for p in model.parameters():
                p.grad=torch.zeros_like(p)
            opt.step()
        ratio=float(model.norm.weight.detach().norm()/initial.norm())
        eratio=float(model.embed.weight.detach().norm()/embedding.norm())
        print(f"{name}: norm_ratio={ratio:.6f} embedding_ratio={eratio:.6f}")
        result[name]=dict(norm=ratio,embedding=eratio)
    print("zero gradients isolate decay; grad=None would skip AdamW for that parameter")
    return result


def determinism(device):
    def one(reseed_data):
        model=build(device)
        starts=[random.randrange(1000) for _ in range(4)]
        x,y=batch(device,seed=sum(starts))
        loss=loss_fn(model,x,y)
        loss.backward()
        return starts,float(loss.detach()),model.embed.weight.grad.detach().cpu()
    random.seed(7)
    a,la,ga=one(False)
    b,lb,gb=one(False)
    random.seed(7)
    c,lc,gc=one(True)
    random.seed(7)
    d,ld,gd=one(True)
    print(f"torch_seed_only: starts_a={a} starts_b={b} losses={la:.6f},{lb:.6f} grad_equal={torch.equal(ga,gb)}")
    print(f"fixed_python_and_torch: starts_equal={c==d} loss_equal={lc==ld} grad_equal={torch.equal(gc,gd)}")
    return dict(bad_equal=bool(torch.equal(ga,gb)),fixed_equal=bool(torch.equal(gc,gd)))


class Windows(torch.utils.data.IterableDataset):
    def __init__(self,fixed=False):
        self.fixed=fixed
    def __iter__(self):
        worker=torch.utils.data.get_worker_info()
        wid=worker.id if worker else 0
        g=torch.Generator().manual_seed(123+wid if self.fixed else 123)
        for _ in range(4):
            yield wid,int(torch.randint(100000,(1,),generator=g))


def workers(device):
    result={}
    for name,fixed in (("duplicated",False),("fixed_seed",True)):
        data=list(torch.utils.data.DataLoader(Windows(fixed),batch_size=None,num_workers=2,
                                             multiprocessing_context="spawn"))
        by={i:[v for w,v in data if w==i] for i in (0,1)}
        print(f"{name}: worker0={by[0]} worker1={by[1]} equal={by[0]==by[1]}")
        result[name]=by
    return result


def eval_memory(device):
    model=build(device)
    x,y=batch(device,B=2,T=64)
    model.eval()
    retained=[]
    count=[0]
    def pack(t):
        count[0]+=t.numel()*t.element_size()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
        for _ in range(4):
            retained.append(loss_fn(model,x,y))
    bad=count[0]
    graph=retained[0].grad_fn is not None
    retained.clear()
    count[0]=0
    with torch.no_grad(),torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
        for _ in range(4):
            retained.append(float(loss_fn(model,x,y)))
    fixed=count[0]
    print(f"eval_without_no_grad: saved_tensor_bytes_total={bad} loss_has_graph={graph}")
    print(f"fixed_no_grad: saved_tensor_bytes_total={fixed} retained_python_scalars={len(retained)}")
    print("actual_global_OOM=not_attempted; saved bytes count references, not unique allocator bytes")
    if device=="cuda":
        # Bound this process's allocator, never exhaust the Spark's global RAM.
        cap=256*1024**2
        retained.clear()
        x,y=batch(device,B=4,T=128)
        with torch.no_grad(): model(x)  # Replace stored attention graphs.
        torch.cuda.empty_cache()
        total=torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(cap/total)
        failed=False
        try:
            for _ in range(30): retained.append(loss_fn(model,x,y))
        except torch.OutOfMemoryError:
            failed=True
        retained.clear()
        with torch.no_grad(): model(x)
        torch.cuda.empty_cache()
        completed=0
        try:
            with torch.no_grad():
                for _ in range(30):
                    retained.append(float(loss_fn(model,x,y)))
                    completed+=1
        finally:
            torch.cuda.set_per_process_memory_fraction(1.)
        print(f"allocator_cap_bytes={cap} missing_no_grad_OOM={failed} fixed_eval_batches={completed}")
    return dict(bad_saved=bad,fixed_saved=fixed)


def promotion(device):
    model=build(device)
    x,_=batch(device)
    with torch.no_grad(),torch.autocast(device_type=device,dtype=torch.bfloat16):
        h=model.blocks[0].attn.wq(model.embed(x))  # (B,T,D), bf16
    bias=torch.zeros(h.shape[-1],device=device,dtype=torch.float32)  # (D,)
    bad=h+bias
    fixed=h+bias.to(h.dtype)
    print(f"projection={h.dtype} bad_add={bad.dtype} fixed_add={fixed.dtype} "
          f"bad_bytes={bad.numel()*bad.element_size()} fixed_bytes={fixed.numel()*fixed.element_size()}")
    return dict(bad_dtype=str(bad.dtype),fixed_dtype=str(fixed.dtype))


def resume(device):
    values,model,opt=trace(device,steps=12,schedule=lambda s:lr_at(s,.003,.0003,8,60))
    ck=dict(model=model.state_dict(),optimizer=opt.state_dict(),step=12,rng=torch.get_rng_state(),
            schedule=dict(max_lr=.003,min_lr=.0003,warmup=8,total_steps=60))
    path=output_root() / "resume.pt"
    torch.save(ck,path)
    restored=build(device)
    restored.load_state_dict(ck["model"])
    restored_opt=make_optimizer(restored,.003,0.)
    restored_opt.load_state_dict(copy.deepcopy(ck["optimizer"]))
    bad=lr_at(0,**ck["schedule"])
    right=lr_at(ck["step"],**ck["schedule"])
    x,y=batch(device)
    for m,o,rate in ((model,opt,right),(restored,restored_opt,right)):
        o.zero_grad(set_to_none=True)
        for group in o.param_groups:
            group["lr"]=rate
        loss_fn(m,x,y).backward()
        o.step()
    maxdiff=max(float((a.detach()-b.detach()).abs().max()) for a,b in zip(model.parameters(),restored.parameters()))
    # Reproduce the inspected Ch19 ordering independently of its main().
    old_model=build(device)
    stale=make_optimizer(old_model,.003,0.)
    new_model=build(device)
    optimizer_ids={id(p) for g in stale.param_groups for p in g["params"]}
    new_ids={id(p) for p in new_model.parameters()}
    print(f"resume_step={ck['step']} restarted_lr={bad:.8f} restored_lr={right:.8f} fixed_next_update_maxdiff={maxdiff:.8f}")
    print(f"Ch19_resume_order: optimizer_matches_loaded_model={optimizer_ids==new_ids}; fixed_order={ {id(p) for g in restored_opt.param_groups for p in g['params']} == {id(p) for p in restored.parameters()} }")
    return dict(bad_lr=bad,fixed_lr=right,maxdiff=maxdiff)


def performance(device):
    model=build(device)
    opt=make_optimizer(model,.003,0.)
    data=torch.arange(20000)%90  # (N,), periodic controlled stream
    g=torch.Generator().manual_seed(10)
    starts=torch.randint(19000,(4,),generator=g)  # (B,)
    window=data[starts[:,None]+torch.arange(33)[None,:]]  # (B,T+1)
    x,y=window[:,:-1].to(device),window[:,1:].to(device)
    def run(slow):
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            loss_fn(model,x,y).backward()
            opt.step()
        if device=="cuda": torch.cuda.synchronize()
        t0=time.perf_counter()
        for _ in range(15):
            if slow:
                # Real Python arithmetic occupies the CPU before launching kernels.
                sum(i*i % 97 for i in range(400000))
                xx=torch.stack([data[i:i+32] for i in starts]).to(device)
                yy=torch.stack([data[i+1:i+33] for i in starts]).to(device)
            else:
                xx,yy=x,y
            opt.zero_grad(set_to_none=True)
            loss_fn(model,xx,yy).backward()
            opt.step()
        if device=="cuda": torch.cuda.synchronize()
        return time.perf_counter()-t0
    slow,fast=run(True),run(False)
    print(f"controlled_loader_wait: slow_seconds={slow:.6f} cached_seconds={fast:.6f} ratio={slow/fast:.3f}")
    base=torch.randn(128,128,device=device)  # (M,N)
    print(f"base_stride={base.stride()} transpose_stride={base.T.stride()} "
          f"transpose_contiguous={base.T.is_contiguous()} fixed_contiguous={base.T.contiguous().is_contiguous()}")
    return dict(slow=slow,fast=fast)


def curves(device):
    if "MPLCONFIGDIR" not in os.environ:  # matplotlib cache goes to a temp dir, never into runs/ or work/
        os.environ["MPLCONFIGDIR"]=tempfile.mkdtemp(prefix="mplconfig-")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names=("lr","warmup","masking","schedule")
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,name in zip(axes.flat,names):
        record=output_root() / f"{name}.json"
        if not record.exists():
            record=output_root() / f"{name}_cpu.json"
        data=json.loads(record.read_text())["result"]
        for label,row in data.items():
            if isinstance(row,dict) and "loss" in row:
                ax.plot(row["loss"],label=label)
        ax.set(title=name,xlabel="optimizer update (zero-based)",ylabel="cross-entropy (nats)")
        ax.legend()
    fig.tight_layout()
    out=figure_root() / "44_loss_curves.png"
    fig.savefig(out,dpi=130)
    plt.close(fig)
    print(f"figure={out}")
    return dict(figure=str(out))


def protocol(device):
    initial=build(device)
    x,y=batch(device)
    print(f"uniform_ln_vocab={math.log(90):.6f} initial_random_target_loss={float(loss_fn(initial,x,y).detach()):.6f}")
    values,_,_=trace(device)
    compact("overfit_one_batch",values)
    tiny=build(device,tiny=True)
    opt=make_optimizer(tiny,.01,0.)
    losses=[]
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        loss=loss_fn(tiny,x,y)
        loss.backward();opt.step()
        losses.append(float(loss.detach()))
    print(f"tiny_params={tiny.num_params()} first={losses[0]:.6f} final={losses[-1]:.6f}")
    weight=torch.tensor([3.,4.],device=device)  # (2,)
    gradient=torch.tensor([6.,8.],device=device)  # (2,)
    delta=-.01*gradient
    print(f"norm_example={float(gradient.norm()):.6f} update_ratio_example={float(delta.norm()/weight.norm()):.6f}")
    print(f"decay_example={(1-.01*.5)**20:.6f}")
    return dict(overfit=values,tiny=losses)


def distributed(name):
    import torch.distributed as dist
    from datetime import timedelta
    rank=int(os.environ["RANK"])
    # A healthy collective before the failure avoids reusing a poisoned group.
    dist.init_process_group("gloo",timeout=timedelta(seconds=4))
    if name=="dist_hang":
        t=torch.tensor([float(rank+1)])  # (1,)
        dist.all_reduce(t)
        if rank==0: print(f"fixed_collective_sum={float(t):.6f}",flush=True)
        if rank==0:
            try:
                dist.all_reduce(torch.ones(1))
            except RuntimeError:
                print("rank0 missing_collective=RuntimeError (peer did not participate)",flush=True)
        else:
            time.sleep(5)
    else:
        # A real scalar DDP regression: local mean gradients with unequal counts.
        from torch.nn.parallel import DistributedDataParallel as DDP
        net=nn.Linear(1,1,bias=False)
        with torch.no_grad(): net.weight.zero_()
        net=DDP(net)
        y=torch.tensor([[1.]]) if rank==0 else torch.tensor([[3.],[3.],[3.]])
        x=torch.ones_like(y)  # (Nlocal,1)
        local_count=torch.tensor(float(y.numel()))
        total=local_count.clone();dist.all_reduce(total)
        ((net(x)-y).square().mean()).backward()
        bad=float(net.module.weight.grad)
        net.zero_grad(set_to_none=True)
        ((net(x)-y).square().sum()*dist.get_world_size()/total).backward()
        fixed=float(net.module.weight.grad)
        if rank==0: print(f"unequal_local_mean_ddp_grad={bad:.6f} fixed_global_token_mean_grad={fixed:.6f} single_process_reference=-5.000000",flush=True)
    dist.destroy_process_group()


BUGS={name:fn for name,fn in [("toolkit",toolkit),("lr",lr),("warmup",warmup),
    ("fp16",fp16),("bf16",bf16),("masking",masking),("leakage",leakage),
    ("modes",modes),("zero_grad",zero_grad),("clipping",clipping),("heads",heads),
    ("tokenizer",tokenizer),("schedule",schedule),("decay",decay),
    ("determinism",determinism),("workers",workers),("eval_memory",eval_memory),
    ("promotion",promotion),("resume",resume),("performance",performance),
    ("protocol",protocol),("curves",curves)]}


def main():
    global OUT, FIG
    ap=argparse.ArgumentParser()
    ap.add_argument("--bug",required=True,choices=[*BUGS,"all","dist_hang","dist_mean"])
    ap.add_argument("--device",default="cpu",choices=["cpu","cuda"])
    ap.add_argument("--out",type=Path,help="write receipts and figures here instead of author reference paths")
    args=ap.parse_args()
    if args.out is not None:
        OUT = FIG = args.out
    output_root().mkdir(parents=True,exist_ok=True)
    if args.bug.startswith("dist_"):
        distributed(args.bug);return
    if args.device=="cuda":
        if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable on this execution surface")
        print(f"host={platform.node()} arch={platform.machine()} torch={torch.__version__} gpu={torch.cuda.get_device_name()}")
    for name in BUGS if args.bug=="all" else [args.bug]:
        print(f"--- {name} ---",flush=True)
        t0=time.perf_counter()
        result=BUGS[name](args.device)
        if args.device=="cuda": torch.cuda.synchronize()
        elapsed=time.perf_counter()-t0
        record=dict(bug=name,device=args.device,host=platform.node(),torch=torch.__version__,
                    seconds=elapsed,result=result)
        suffix="_cpu" if args.device=="cpu" else ""
        (output_root() / f"{name}{suffix}.json").write_text(json.dumps(record,indent=2))
        print(f"elapsed_seconds={elapsed:.3f}",flush=True)


if __name__=="__main__": main()
