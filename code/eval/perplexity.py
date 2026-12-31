"""Exact-once target accounting for bounded-context causal language models."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]


def windows(length, context, stride):
    """Yield (start, end, first_target) in GLOBAL coordinates, end exclusive."""
    if length < 2 or context < 2 or not 1 <= stride < context:
        raise ValueError('need length/context >= 2 and 1 <= stride < context')
    previous=1
    end=min(context,length)
    while True:
        start=max(0,end-context)
        yield start,end,previous
        previous=end
        if end==length:
            break
        end=min(length,end+stride)


def load_lab(checkpoint, device='cpu'):
    """Both Ch19 architecture configs and Ch36 experiment configs are supported."""
    sys.path.insert(0,str(ROOT/'code/lab_gpt'))
    from my_gpt import GPT, GPTConfig
    from train_gpt import CharTokenizer
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)  # Own trusted lab files only.
    c=ck['config']
    if 'layers' in c:  # Ch36 experiment config, not a GPTConfig.
        c=dict(vocab_size=len(ck['chars']),d_model=c['d_model'],n_layers=c['layers'],
               n_heads=c['heads'],n_kv_heads=c['kv_heads'],d_ff=c['d_ff'],max_seq_len=c['block'])
    model=GPT(GPTConfig(**c))
    model.load_state_dict(ck['model'],strict=True)
    return model.to(device).eval(),CharTokenizer(ck['chars']),ck


def encode_exact(tok,text,lab=False):
    if lab:
        unknown=sorted(set(text)-set(tok.chars))
        if unknown:
            raise ValueError(f'lab vocabulary cannot encode {unknown!r}; do not drop them')
        ids=tok.encode(text)
        prefix=tok.stoi.get('\n',tok.stoi.get(' '))
        if prefix is None:
            raise ValueError('lab needs newline or space for a conditioning prefix')
    else:
        ids=tok.encode(text,add_special_tokens=False)
        prefix=tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
        if prefix is None:
            raise ValueError('no explicit conditioning token')
    if not ids or tok.decode(ids)!=text:
        raise ValueError('tokenizer must round-trip nonempty raw text exactly')
    return [prefix]+ids


@torch.inference_mode()
def score_ids(model,ids,context,stride,device='cpu',byte_count=None):
    model.eval()
    total=0.; count=0; details=[]
    for start,end,first in windows(len(ids),context,stride):
        x=torch.tensor([ids[start:end]],dtype=torch.long,device=device)  # (1,T)
        out=model(x)
        logits=out if isinstance(out,torch.Tensor) else out.logits  # (1,T,V)
        a=first-start
        z=logits[:,a-1:-1,:].float()  # (1,scored_targets,V)
        y=x[:,a:]                    # (1,scored_targets)
        loss=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum')
        total+=float(loss); count+=y.numel()
        details.append([start,end,first,y.numel()])
    if count!=len(ids)-1:
        raise AssertionError('every text token must be scored exactly once')
    nll=total/count
    return {'nll_nats':total,'tokens':count,'mean_nll':nll,'ppl':math.exp(nll),
            'bytes':byte_count,'bits_per_byte':total/(math.log(2)*byte_count) if byte_count else None,
            'context':context,'stride':stride,'windows':len(details)}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',required=True,help='HF name or trusted lab checkpoint .pt')
    ap.add_argument('--text',required=True)
    ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    ap.add_argument('--context',type=int,default=64)
    ap.add_argument('--strides',default='16,32,63')
    ap.add_argument('--out',required=True)
    args=ap.parse_args()
    text=Path(args.text).read_text(encoding='utf-8')
    lab=args.model.endswith('.pt')
    if lab:
        model,tok,_=load_lab(args.model,args.device)
        if args.context>model.cfg.max_seq_len:
            raise ValueError('context exceeds lab checkpoint limit')
    else:
        from transformers import AutoModelForCausalLM,AutoTokenizer
        tok=AutoTokenizer.from_pretrained(args.model)
        dtype=torch.bfloat16 if args.device=='cuda' else torch.float32
        model=AutoModelForCausalLM.from_pretrained(args.model,dtype=dtype).to(args.device).eval()
        limit=getattr(model.config,'max_position_embeddings',None) or getattr(model.config,'n_positions',None)
        if limit and args.context>limit:
            raise ValueError('context exceeds model position limit')
    ids=encode_exact(tok,text,lab)
    rows=[score_ids(model,ids,args.context,int(s),args.device,len(text.encode('utf-8'))) for s in args.strides.split(',')]
    revision=None
    if not lab:
        from huggingface_hub import try_to_load_from_cache
        cached=try_to_load_from_cache(args.model,'config.json')
        if isinstance(cached,str):
            revision=Path(cached).parent.name
    record={'model':args.model,'revision':revision,
            'sha256':hashlib.sha256(text.encode()).hexdigest(),'prefix_id':ids[0],
            'dtype':str(next(model.parameters()).dtype),'device':args.device,'results':rows}
    Path(args.out).write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    for row in rows:
        print(json.dumps({'model':args.model,**row}))


if __name__=='__main__':
    main()
