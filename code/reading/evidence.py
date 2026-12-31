"""Small, deterministic experiments used in the chapter's mental-model boxes."""
from pathlib import Path
import hashlib
import importlib.util
import os
import sys
import subprocess
import torch
import transformers
ROOT=Path(__file__).resolve().parents[2]
READER=ROOT/'work/chapters/ch45'  # where the chapter's commands clone, train and write the fixture


def asset(name):
    """Prefer the reader's copy under work/chapters/ch45; fall back to the author's runs/45 copy."""
    for base in (READER, ROOT/'runs/45'):
        if (base/name).exists():
            return base/name
    raise FileNotFoundError(f'{name} not found under {READER} or runs/45; run the chapter commands that create it first')


def hf_hub_cache():
    """The Hugging Face hub cache, resolved the way huggingface_hub does:
    HF_HUB_CACHE, else HF_HOME/hub, else XDG_CACHE_HOME/huggingface/hub, else ~/.cache/huggingface/hub."""
    if os.environ.get('HF_HUB_CACHE'):
        return Path(os.environ['HF_HUB_CACHE']).expanduser()
    if os.environ.get('HF_HOME'):
        return Path(os.environ['HF_HOME']).expanduser()/'hub'
    return Path(os.environ.get('XDG_CACHE_HOME') or Path.home()/'.cache').expanduser()/'huggingface/hub'


def gpt2_revision():
    snapshots=hf_hub_cache()/'models--gpt2/snapshots'
    if not snapshots.is_dir() or not any(snapshots.iterdir()):
        raise FileNotFoundError(f'no cached GPT-2 under {snapshots}; download it first (hf download gpt2) or set HF_HOME')
    return sorted(p.name for p in snapshots.iterdir())[0]


def main(section):
    if section=='map':
        print('torch',torch.__version__,'transformers',transformers.__version__,'CUDA available',torch.cuda.is_available())
        llama=Path(transformers.__file__).parent/'models/llama/modeling_llama.py'
        print('installed Llama:',llama.relative_to(ROOT))
        print('Llama source SHA256:',hashlib.sha256(llama.read_bytes()).hexdigest())
        for name in ('nanoGPT','llama.cpp'):
            print(name,subprocess.check_output(['git','-C',str(asset(name)),'rev-parse','HEAD'],text=True).strip())
        print('cached GPT-2 revision:',gpt2_revision())
    elif section=='nano':
        sys.path.insert(0,str(asset('nanoGPT')))
        from model import GPT,GPTConfig
        torch.manual_seed(0)
        model=GPT(GPTConfig(vocab_size=65,block_size=64,n_layer=2,n_head=4,n_embd=64)).eval()
        ids=torch.tensor([[1,2,3,4]])  # (B,T)
        with torch.no_grad():
            infer,_=model(ids)
            all_logits,loss=model(ids,ids)
        print('SDPA API branch',model.transformer.h[0].attn.flash,'device',next(model.parameters()).device)
        print('inference logits',tuple(infer.shape),'training logits',tuple(all_logits.shape))
        print('embedding/head same object',model.transformer.wte.weight is model.lm_head.weight)
        print('tokens per update',1*1*4*64)
        print('tiktoken installed',importlib.util.find_spec('tiktoken') is not None)
    elif section=='cpp':
        repo=asset('llama.cpp')
        for p in ('src/llama-model.cpp','src/models/llama.cpp','src/llama-sampling.cpp','src/llama-sampler.cpp'):
            print(p,'exists', (repo/p).exists())
        lines=(repo/'src/models/llama.cpp').read_text().splitlines()
        for text in ('build_arch_graph','LLM_NORM_RMS','ggml_rope_ext','LLM_FFN_SILU','ggml_build_forward_expand'):
            print(text, 'lines', [i for i,line in enumerate(lines,1) if text in line])
        print('GGUF magic/version/header hex', asset('lab-weights.gguf').read_bytes()[:24].hex(' '))
    elif section=='extras':
        block_size=4; logical_token=9; block_table=[7,2,5]
        logical_block,offset=divmod(logical_token,block_size)
        print('illustrative paging: token',logical_token,'logical block',logical_block,'offset',offset,'physical block',block_table[logical_block])
        x=torch.tensor([[1.,2.]])  # (B,input)
        w=torch.tensor([[1.,2.,3.,4.],[5.,6.,7.,8.]])  # (input,output)
        pieces=[x@part for part in w.chunk(2,dim=1)]  # (B,local output)
        print('full linear', (x@w).tolist(),'concatenated shards',torch.cat(pieces,dim=-1).tolist())
    elif section=='numbers':
        x=torch.tensor([3.,4.]); eps=1e-6
        print('RMS example',f'{torch.sqrt(x.square().mean()+eps).item():.6f}',(x*torch.rsqrt(x.square().mean()+eps)).tolist())
        print('LayerNorm example',torch.nn.functional.layer_norm(x,(2,),eps=eps).tolist())
        print('head dimension',16//4,'KV repeats',4//2,'KV scalars per layer',2*1*2*4*4)
        print('warmup LR',.001*(0+1)/(100+1),'cosine endpoint',.0001+.5*(1+__import__('math').cos(__import__('math').pi))*(.001-.0001))
        print('alignment example',((1300+32-1)//32)*32)
    elif section=='sample':
        import pickle
        sys.path.insert(0,str(asset('nanoGPT')))
        from model import GPT,GPTConfig
        torch.manual_seed(0)
        # Explicit unsafe-pickle opt-in only for the checkpoint we just produced.
        checkpoint=torch.load(asset('nanogpt-out/ckpt.pt'),map_location='cpu',weights_only=False)
        model=GPT(GPTConfig(**checkpoint['model_args'])).eval()
        model.load_state_dict(checkpoint['model'])
        with open(asset('nanoGPT/data/shakespeare_char/meta.pkl'),'rb') as f: meta=pickle.load(f)
        ids=torch.tensor([[meta['stoi']['\n']]])
        with torch.no_grad(): out=model.generate(ids,32,temperature=.8,top_k=20)
        print('checkpoint iteration',checkpoint['iter_num'])
        print('sample repr',repr(''.join(meta['itos'][i] for i in out[0].tolist())))
    else: raise ValueError(section)

if __name__=='__main__': main(sys.argv[1])
