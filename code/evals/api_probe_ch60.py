"""Build a tiny local HF fixture, then time real Engine requests over HTTP."""
import argparse
import json
import math
import statistics
import threading
import time
import urllib.request
from pathlib import Path
import torch
from tests_examples.support import CODE
from nvidia.serve_hf_model import load_model, Engine, make_handler
from http.server import ThreadingHTTPServer


def create(root):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, GPT2Config, GPT2LMHeadModel
    torch.manual_seed(0)
    root.mkdir(parents=True,exist_ok=True)
    backend = Tokenizer(WordLevel({'[PAD]':0,'[UNK]':1,'[EOS]':2,'hello':3,'ok':4},unk_token='[UNK]'))
    backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend,pad_token='[PAD]',unk_token='[UNK]',eos_token='[EOS]')
    tok.chat_template = "{% for message in messages %}{{ message['content'] }} {% endfor %}"
    tok.save_pretrained(root)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=5,n_positions=128,n_embd=16,n_layer=1,n_head=2,
                                     bos_token_id=2,eos_token_id=2,pad_token_id=0))
    model.save_pretrained(root)
    print('tiny model parameters',sum(p.numel() for p in model.parameters()))


def main():
    root=Path(__file__).resolve().parents[2]
    p=argparse.ArgumentParser()
    p.add_argument('--create',action='store_true')
    # Your fixture and timings go to work/chapters/ch60/; --model runs/60/tiny_hf with
    # --out runs/60/latency.json reproduces the reference locations.
    p.add_argument('--model',type=Path,default=root/'work/chapters/ch60/tiny_hf')
    p.add_argument('--out',type=Path,default=root/'work/chapters/ch60/latency.json')
    a=p.parse_args()
    for path in (a.model,a.out):
        if path.resolve().is_relative_to(root/'runs'):
            p.error('--model/--out must not be under runs/ (author evidence)')
    if not a.create and not (a.model/'config.json').exists():
        p.error(f'no model at {a.model}; create it first with --create (same --model)')
    if a.create:
        create(Path(a.model))
        return
    tok,model = load_model(str(a.model),'cpu',torch.float32)
    server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(Engine(tok,model,'cpu'),'tiny'))
    thread=threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    durations=[]
    try:
        for i in range(23):
            body=json.dumps(dict(messages=[dict(role='user',content='hello')],temperature=0,max_tokens=4)).encode()
            req=urllib.request.Request(f'http://127.0.0.1:{server.server_port}/v1/chat/completions',data=body,
                                       headers={'Content-Type':'application/json'})
            start=time.perf_counter()
            with urllib.request.urlopen(req,timeout=5) as r: result=json.load(r)
            dt=time.perf_counter()-start
            assert result['usage']['total_tokens']==result['usage']['prompt_tokens']+result['usage']['completion_tokens']
            if i>=3: durations.append(dt*1000)
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=2)
    ordered=sorted(durations)
    result=dict(warmup=3,n=len(durations),milliseconds=durations,
                p50_ms=ordered[math.ceil(.5*len(ordered))-1],p95_ms=ordered[math.ceil(.95*len(ordered))-1],
                mean_ms=statistics.mean(durations),sd_ms=statistics.stdev(durations),slo_ms=1000)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    assert result['p95_ms'] < result['slo_ms'],result

if __name__=='__main__': main()
