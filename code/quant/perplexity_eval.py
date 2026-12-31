"""Exact shifted-token mean NLL for fixed disjoint blocks; no dataset downloads here.
Default CPU, model and tokens supplied by bench_decode_quant.py.
"""
import argparse, hashlib, json, math
from pathlib import Path
import torch
import torch.nn.functional as F
from quantize_basics import ROOT, SNAPSHOT

def shifted_nll(logits,ids):
    """logits: (B,T,V), ids: (B,T). Predict ids[:,1:] from logits[:,:-1]."""
    if ids.shape[1]<2: raise ValueError('at least two tokens required')
    loss=F.cross_entropy(logits[:,:-1].float().reshape(-1,logits.shape[-1]),ids[:,1:].reshape(-1),reduction='sum') # scalar
    return loss.item(),ids[:,1:].numel()

@torch.inference_mode()
def evaluate(model,ids,block=256):
    """Disjoint full blocks, no padding. Boundary targets intentionally omitted."""
    if block<2 or ids.shape[1]<block: raise ValueError('a full block of at least two tokens is required')
    nll=0.;count=0
    for start in range(0,ids.shape[1]-block+1,block):
        batch=ids[:,start:start+block]                  # (1,block)
        logits=model(batch,use_cache=False).logits     # (1,block,V)
        s,n=shifted_nll(logits,batch);nll+=s;count+=n
    return dict(nll=nll/count,ppl=math.exp(nll/count),scored_tokens=count,block=block)

def token_prefix(tok,text,tokens=1024):
    ids=tok(text,return_tensors='pt',add_special_tokens=False).input_ids[:,:tokens] # (1,T)
    if ids.shape[1]<tokens: raise ValueError('text too short for requested token prefix')
    return ids

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu',choices=['cpu','cuda']);p.add_argument('--tokens',type=int,default=1024);p.add_argument('--block',type=int,default=256)
    a=p.parse_args()
    from transformers import AutoModelForCausalLM,AutoTokenizer
    tok=AutoTokenizer.from_pretrained(SNAPSHOT,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(SNAPSHOT,local_files_only=True,dtype=torch.float32).to(a.device).eval()
    text=(ROOT/'runs/41/wikitext_slice.txt').read_text()
    ids=token_prefix(tok,text,a.tokens).to(a.device)     # (1,T)
    print(json.dumps(evaluate(model,ids,a.block),sort_keys=True))
if __name__=='__main__':main()
