"""Bounded precision comparison using the unchanged Chapter 19 GPT."""
import argparse
from contextlib import nullcontext
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import torch

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'AUTHORING.md').is_file())
sys.path.insert(0, str(ROOT/'code'/'lab_gpt'))
from my_gpt import GPT, GPTConfig


class TinyDynamicScaler:
    """Single optimizer teaching scaler: finite check, skip, backoff, growth."""
    def __init__(self, scale=128., growth_interval=2):
        self.scale = scale
        self.good_steps = 0
        self.growth_interval = growth_interval

    def step(self, optimizer):
        params = [p for group in optimizer.param_groups for p in group['params'] if p.grad is not None]
        finite = all(bool(torch.isfinite(p.grad).all()) for p in params)
        if not finite:
            self.scale *= .5
            self.good_steps = 0
            return False
        for p in params:
            p.grad.div_(self.scale)
        optimizer.step()
        self.good_steps += 1
        if self.good_steps == self.growth_interval:
            self.scale *= 2.
            self.good_steps = 0
        return True


def scaler_demo():
    for name in ['tiny','torch']:
        p = torch.nn.Parameter(torch.tensor(1.))  # scalar, fp32 master
        opt = torch.optim.SGD([p],lr=.1)
        scaler = TinyDynamicScaler() if name == 'tiny' else torch.amp.GradScaler('cpu',init_scale=128.,growth_interval=2)
        for step, inject in enumerate([False,False,True,False]):
            opt.zero_grad(set_to_none=True)
            loss = p.square()/2  # scalar
            if name == 'tiny':
                (loss*scaler.scale).backward()
            else:
                scaler.scale(loss).backward()
            if inject:
                p.grad.fill_(float('inf'))
            if name == 'tiny':
                applied = scaler.step(opt)
                scale = scaler.scale
            else:
                before = p.item()
                scaler.step(opt); scaler.update()
                applied = p.item() != before
                scale = scaler.get_scale()
            print(name,'step',step,'injected_inf',inject,'applied',applied,'scale',scale,'weight',p.item())


def run(device, steps, out):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.benchmark = False
    text = (ROOT/'paper'/'attention_is_all_you_need.txt').read_text()
    chars = sorted(set(text))
    ids = torch.tensor([chars.index(c) for c in text],dtype=torch.long)  # (text_len,)
    generator = torch.Generator().manual_seed(0)
    starts = torch.randint(len(ids)-65,(steps+3,8),generator=generator)  # (steps+3,B)
    batches = [(torch.stack([ids[s:s+64] for s in row]).to(device),  # (B,T)
                torch.stack([ids[s+1:s+65] for s in row]).to(device)) for row in starts]  # (B,T)
    cfg = GPTConfig(vocab_size=len(chars),d_model=128,n_layers=2,n_heads=4,n_kv_heads=2,d_ff=352,max_seq_len=64)
    print('device=',device,'vocab=',len(chars),'B=8 T=64 d=128 layers=2 steps=',steps,'warmup=3')
    results = {}
    modes = ['fp32','bf16','fp16'] if device == 'cuda' else ['fp32','bf16']
    for mode in modes:
        torch.manual_seed(0)
        model = GPT(cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(),lr=.001,foreach=False)
        scaler = torch.amp.GradScaler(device,enabled=mode=='fp16',init_scale=128.)
        losses = []
        skipped = 0
        duration = 0.
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        def step(batch):
            nonlocal skipped
            x,y = batch  # (B,T), (B,T)
            opt.zero_grad(set_to_none=True)
            ctx = nullcontext() if mode=='fp32' else torch.autocast(device,dtype=torch.bfloat16 if mode=='bf16' else torch.float16)
            with ctx:
                logits = model(x)  # (B,T,V)
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1,len(chars)),y.reshape(-1))  # scalar
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f'{mode}: nonfinite loss')
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=mode!='fp16')  # scalar
            if not bool(torch.isfinite(norm)):
                skipped += 1
            scaler.step(opt); scaler.update()
            return loss.detach()
        for batch in batches[:3]:
            step(batch)
        if device=='cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        loss_tensors = [step(batch) for batch in batches[3:]]  # scalar per step
        if device=='cuda':
            torch.cuda.synchronize()
        duration = time.perf_counter()-t
        losses = [x.item() for x in loss_tensors]
        peak = torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None
        state = opt.state[next(model.parameters())]
        row = dict(losses=losses,ms_per_step=duration/steps*1000,peak_MiB=peak,skipped=skipped,
                   scale=scaler.get_scale(),parameters=model.num_params())
        results[mode] = row
        print(mode,'params=',model.num_params(),'first=',f'{losses[0]:.6f}','last=',f'{losses[-1]:.6f}',
              'ms/step=',f'{row["ms_per_step"]:.3f}','peak_MiB=',f'{peak:.3f}' if peak else 'CPU:n/a',
              'skipped=',skipped,'scale=',scaler.get_scale())
        print('parameter/gradient/Adam moments:',next(model.parameters()).dtype,next(model.parameters()).grad.dtype,
              state['exp_avg'].dtype,state['exp_avg_sq'].dtype)
        del model,opt,scaler,loss_tensors
        gc.collect()
        if device=='cuda':
            torch.cuda.empty_cache()
    out.mkdir(parents=True,exist_ok=True)
    (out/'training.json').write_text(json.dumps(dict(device=device,steps=steps,results=results),indent=2))
    if 'MPLCONFIGDIR' not in os.environ:  # matplotlib cache goes to a temp dir, never into runs/ or work/
        os.environ['MPLCONFIGDIR']=tempfile.mkdtemp(prefix='mplconfig-')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(figsize=(8,4))
    for mode,row in results.items():
        ax.plot(range(1,steps+1),row['losses'],label=mode)
    ax.set(xlabel='Measured training step (after warm-up)',ylabel='Cross-entropy (nats)',title=f'Chapter 19 lab GPT: {device}, identical initialization and batches')
    ax.legend(); fig.tight_layout()
    target = ROOT/'tutorial'/'figures'/('ch40_precision_losses.png' if device=='cuda' else 'ch40_cpu_smoke.png')
    fig.savefig(target,dpi=160); plt.close(fig)
    print('saved',str(out/'training.json'),'and',str(target))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--scaler-demo',action='store_true')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--steps',type=int,default=60)
    parser.add_argument('--out',type=Path,default=ROOT/"work" / "chapters" / "ch40")
    args = parser.parse_args()
    if args.steps<1 or args.steps>100:
        parser.error('steps must be between 1 and 100 for this bounded chapter lab')
    scaler_demo() if args.scaler_demo else run(args.device,args.steps,args.out)
