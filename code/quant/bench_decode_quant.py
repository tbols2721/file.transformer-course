"""Small-model eager decode + fixed-slice perplexity; packed and fake modes separate.
CPU path is supported. Device auto-selection is deliberately avoided.
"""
import argparse, gc, hashlib, json, statistics, time, traceback
from pathlib import Path
import torch
from quantize_basics import ROOT,SNAPSHOT,quantize_torch
from perplexity_eval import token_prefix,evaluate

def sync(device):
    if device=='cuda':torch.cuda.synchronize()

def load(mode,device):
    from transformers import AutoModelForCausalLM,BitsAndBytesConfig
    kw=dict(local_files_only=True,dtype=torch.bfloat16 if device=='cuda' else torch.float32,attn_implementation='sdpa')
    if mode in ('fp16','bnb8_fp16') and device=='cuda':kw['dtype']=torch.float16
    if mode.startswith('bnb'):
        kw['quantization_config']=BitsAndBytesConfig(load_in_8bit=mode.startswith('bnb8'),load_in_4bit=mode=='bnb4',bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16)
        kw['device_map']={'':device}
    m=AutoModelForCausalLM.from_pretrained(SNAPSHOT,**kw).eval()
    if not mode.startswith('bnb'):m=m.to(device)
    if mode.startswith('fake'):
        bits=int(mode[-1])
        for name,lin in m.named_modules():
            if isinstance(lin,torch.nn.Linear) and name!='lm_head':
                _,_,r=quantize_torch(lin.weight,bits,128) # weight (out,in), r (out,in)
                lin.weight.data.copy_(r.to(lin.weight.dtype))
    elif mode.startswith('ao'):
        from torchao.quantization import quantize_,Int8WeightOnlyConfig,Int4WeightOnlyConfig
        from torchao.quantization.quant_api import Int4PackingFormat
        cfg=Int8WeightOnlyConfig() if mode=='ao8' else Int4WeightOnlyConfig(group_size=128)
        if mode=='ao4_tile':cfg=Int4WeightOnlyConfig(group_size=128,int4_packing_format=Int4PackingFormat.TILE_PACKED_TO_4D)
        quantize_(m,cfg,filter_fn=lambda mod,name:isinstance(mod,torch.nn.Linear) and name!='lm_head')
    return m

@torch.inference_mode()
def decode(m,ids,steps,device):
    o=m(ids,use_cache=True)                             # logits (1,T,V), cache of K/V per layer
    cache=o.past_key_values
    nxt=o.logits[:,-1:].argmax(-1)                      # (1,1)
    for _ in range(4):
        o=m(nxt,past_key_values=cache,use_cache=True);cache=o.past_key_values # logits (1,1,V)
        nxt=o.logits[:,-1:].argmax(-1)                  # (1,1)
    sync(device);t0=time.perf_counter()
    for _ in range(steps):
        o=m(nxt,past_key_values=cache,use_cache=True);cache=o.past_key_values # logits (1,1,V)
        nxt=o.logits[:,-1:].argmax(-1)                  # (1,1)
    sync(device)
    return steps/(time.perf_counter()-t0)

def storage_bytes(m):
    """Flatten torchao wrapper tensors; deduplicate actual underlying storage."""
    seen={}
    def visit(t):
        if hasattr(t,'__tensor_flatten__'):
            names,_=t.__tensor_flatten__()
            for name in names:visit(getattr(t,name))
            return
        try:
            st=t.untyped_storage();seen[(str(t.device),st.data_ptr())]=st.nbytes()
        except (NotImplementedError,RuntimeError):pass
    for t in list(m.parameters())+list(m.buffers()):visit(t)
    return sum(seen.values())

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['bf16','fp16','bnb8_fp16','fake8','fake4','fake3','bnb8','bnb4','ao8','ao4','ao4_tile'],default='bf16');p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--steps',type=int,default=32)
    a=p.parse_args();torch.manual_seed(0);torch.set_num_threads(4)
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(SNAPSHOT,local_files_only=True)
    text=(ROOT/'runs/41/wikitext_slice.txt').read_text()
    ids=token_prefix(tok,text).to(a.device)              # (1,1024)
    prefix=tok('Explain why smaller weights can make decoding faster.',return_tensors='pt').input_ids.to(a.device) # (1,T)
    result=dict(mode=a.mode,device=a.device,snapshot=SNAPSHOT.name,text_sha256=hashlib.sha256(text.encode()).hexdigest(),token_sha256=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),decode_steps=a.steps,prompt_tokens=prefix.shape[1])
    try:
        m=load(a.mode,a.device)
        result.update(storage_bytes=storage_bytes(m),linear_weight_type=type(m.model.layers[0].self_attn.q_proj.weight).__name__)
        speeds=[decode(m,prefix,a.steps,a.device) for _ in range(2)]
        result.update(tok_s=statistics.median(speeds),decode_repeats=speeds)
        result.update(evaluate(m,ids))
        result['status']='ok'
        del m;gc.collect()
        if a.device=='cuda':torch.cuda.empty_cache()
    except Exception as e:
        result.update(status='failed',error=type(e).__name__+': '+str(e));traceback.print_exc()
    (ROOT/f'runs/41/{a.mode}_{a.device}.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,sort_keys=True))
    if result['status']!='ok':raise SystemExit(1)

if __name__=='__main__':main()
