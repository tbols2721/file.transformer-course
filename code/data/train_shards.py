"""Bounded Chapter 19 lab GPT on subword shards, with honest corpus identity."""
import argparse, contextlib, hashlib, json, math, os, platform, sys, time
from dataclasses import asdict
from pathlib import Path
import subprocess
import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[2]  # code/data/x.py -> repo root
sys.path.insert(0,str(ROOT/'code/lab_gpt'))
from my_gpt import GPT,GPTConfig,generate
from train_gpt import make_optimizer,lr_at
from loader import ShardLoader

def main():
    p=argparse.ArgumentParser(); p.add_argument('--device',default='cpu'); p.add_argument('--steps',type=int,default=1000); p.add_argument('--seconds',type=float,default=450); p.add_argument('--out',default='work/chapters/ch39/wikitext'); p.add_argument('--tiny',action='store_true'); p.add_argument('--corpus',choices=['wikitext','paper'],default='wikitext'); a=p.parse_args()
    torch.set_num_threads(4); torch.manual_seed(0)
    if a.device=='cuda':
        if not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
        active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
        others=[line for line in active.splitlines() if line.split(',')[0].strip()!=str(os.getpid())]
        if others: raise RuntimeError('Other GPU compute processes active; release lock and wait: '+str(others))
    root=ROOT/'work/chapters/ch39'; out=ROOT/a.out
    if out.exists(): raise FileExistsError('Choose a new output directory; existing run is preserved')
    out.mkdir(parents=True); (out/'ckpt').mkdir()
    sp=spm.SentencePieceProcessor(model_file=str(root/'bpe.model'))
    cfg=GPTConfig(vocab_size=sp.vocab_size(),d_model=32 if a.tiny else 384,n_layers=1 if a.tiny else 3,n_heads=4 if a.tiny else 6,n_kv_heads=2,d_ff=64 if a.tiny else 896,max_seq_len=32 if a.tiny else 128)
    batch=2 if a.tiny else 16
    shard_dir=root/('shards' if a.corpus=='wikitext' else 'paper_shards')
    train=ShardLoader(shard_dir/'train.index.json',cfg.max_seq_len,batch,0)
    val=ShardLoader(shard_dir/'validation.index.json',cfg.max_seq_len,batch,1234)
    model=GPT(cfg).to(a.device); opt=make_optimizer(model,6e-4,.1)
    ctx=torch.autocast('cuda',dtype=torch.bfloat16) if a.device=='cuda' else contextlib.nullcontext()
    config=dict(corpus=a.corpus,model=asdict(cfg),seed=0,steps=a.steps,batch=batch,block=cfg.max_seq_len,device=a.device,seconds_limit=a.seconds,lr=6e-4,min_lr=6e-5,warmup=50,weight_decay=.1,clip=1.,eval_batches=8,eval_every=100,attention='lab explicit causal',pin=False,
        tokenizer_sha256=hashlib.sha256((root/'bpe.model').read_bytes()).hexdigest(),train_index_sha256=hashlib.sha256((shard_dir/'train.index.json').read_bytes()).hexdigest())
    (out/'config.json').write_text(json.dumps(config,indent=2))
    (out/'env.txt').write_text(f'host={platform.node()} arch={platform.machine()} python={sys.executable}\ntorch={torch.__version__} CUDA={torch.version.cuda}\n')
    def sync():
        if a.device=='cuda': torch.cuda.synchronize()
    def observe(step,elapsed):
        model.eval(); losses=[]
        for loader in [train,val]:
            state=loader.rng.bit_generator.state; loader.rng=np.random.default_rng(1234)
            values=[]
            with torch.no_grad():
                for _ in range(8):
                    x,y=loader.batch_torch(a.device)  # (B,T)
                    with ctx: logits=model(x)  # (B,T,V)
                    values.append(F.cross_entropy(logits.float().flatten(0,1),y.flatten()).item())
            loader.rng.bit_generator.state=state; losses.append(sum(values)/len(values))
        model.train()
        record=dict(step=step,train_loss=losses[0],val_loss=losses[1],perplexity=math.exp(losses[1]),seconds=elapsed)
        with (out/'metrics.jsonl').open('a') as f: f.write(json.dumps(record)+'\n')
        print('step',step,'train',round(losses[0],4),'val',round(losses[1],4),'ppl',round(math.exp(losses[1]),2),'seconds',round(elapsed,2),flush=True)
        return record
    print('device',a.device,'parameters',model.num_params(),'tokens/step',batch*cfg.max_seq_len,flush=True)
    observe(0,0); sync(); start=time.perf_counter(); train_seconds=0; best=float('inf'); completed=0
    for step in range(a.steps):
        if time.perf_counter()-start>=a.seconds: break
        sync(); tick=time.perf_counter()
        x,y=train.batch_torch(a.device)  # (B,T)
        lr=lr_at(step,6e-4,6e-5,50,a.steps)
        for group in opt.param_groups: group['lr']=lr
        with ctx: logits=model(x)  # (B,T,V)
        loss=F.cross_entropy(logits.float().flatten(0,1),y.flatten())  # scalar
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step(); opt.zero_grad(set_to_none=True); sync()
        train_seconds+=time.perf_counter()-tick; completed=step+1
        if completed%100==0 or completed==a.steps:
            record=observe(completed,time.perf_counter()-start)
            ck=dict(config=asdict(cfg),model=model.state_dict(),optimizer=opt.state_dict(),step=completed,torch_rng=torch.get_rng_state(),numpy_rng=train.rng.bit_generator.state,
                cuda_rng=torch.cuda.get_rng_state_all() if a.device=='cuda' else [],tokenizer_sha256=config['tokenizer_sha256'],train_index_sha256=config['train_index_sha256'])
            torch.save(ck,out/'ckpt/last.pt')
            if record['val_loss']<best: best=record['val_loss']; torch.save(ck,out/'ckpt/best.pt')
    if completed%100 and completed!=a.steps: observe(completed,time.perf_counter()-start)
    sync(); elapsed=time.perf_counter()-start
    print('trained_tokens',completed*batch*cfg.max_seq_len,'train_seconds',round(train_seconds,3),'train_tokens/s',round(completed*batch*cfg.max_seq_len/train_seconds),'wall_seconds',round(elapsed,3),flush=True)
    print('fractional_sampled_epoch',round(completed*batch*cfg.max_seq_len/train.manifest['tokens'],6),flush=True)
    prompt=torch.tensor([sp.encode('The history of science')],device=a.device)  # (1,Tprompt)
    sample=generate(model,prompt,60,temperature=.8,top_k=30)  # (1,Tprompt+60)
    print('sample',repr(sp.decode(sample[0].tolist())),flush=True)
    (out/('done.json' if completed==a.steps else 'budget_stop.json')).write_text(json.dumps(dict(step=completed,wall_seconds=elapsed,train_seconds=train_seconds,planned_steps=a.steps)))
if __name__=='__main__': main()
