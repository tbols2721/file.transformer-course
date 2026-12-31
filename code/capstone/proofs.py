"""CPU-only mental-model experiments. No downloads, GPU calls or cloud calls."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('topic', choices=['identity','environment','batch','corpus','optimization','artifacts',
                                    'translation','lifetime','budget','backup','evaluation','lora','mask','reflection'])
    topic = ap.parse_args().topic
    if topic == 'identity':
        import platform
        print('architecture:',platform.machine())
        print('venv:',sys.prefix != sys.base_prefix)
        print('repository:',ROOT)
    elif topic == 'environment':
        env = dict(os.environ)
        env.pop('CAPSTONE_PROOF',None)
        cmd = [sys.executable,'-c','import os; print(os.getenv("CAPSTONE_PROOF"))']
        subprocess.run(cmd,env=env,check=True)
        env['CAPSTONE_PROOF']='parent'
        subprocess.run(cmd,env=env,check=True)
    elif topic == 'batch':
        for b,t,k in [(32,128,1),(8,512,1),(4,1024,1),(2,1024,2)]:
            print(f'{b} x {t} x {k} = {b*t*k} tokens/update')
    elif topic == 'corpus':
        text = (ROOT/'paper/attention_is_all_you_need.txt').read_text()
        print('paper characters:',len(text))
        print('paper UTF-8 bytes:',len(text.encode()))
        print('300-step token exposures:',300*4096)
    elif topic == 'optimization':
        import torch
        torch.manual_seed(0)
        q,k,v = [torch.randn(2,2,8,4) for _ in range(3)]  # (B,H,T,D)
        a = q@k.transpose(-2,-1)/2
        a = a.masked_fill(~torch.ones(8,8,dtype=torch.bool).tril(),float('-inf'))
        manual = a.softmax(-1)@v
        sdpa = torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True)
        print('CPU causal SDPA matches:',torch.allclose(manual,sdpa,atol=1e-6))
        print('score entries:',a.numel())
    elif topic == 'artifacts':
        sys.path.insert(0,str(ROOT/'code'))
        from nvidia.experiment import ExperimentConfig
        c = ExperimentConfig(name='proof').validate()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'config.json'
            c.to_json(p)
            print('config round-trip:',ExperimentConfig.from_json(p)==c)
        print('canonical output root: runs/36')
    elif topic == 'translation':
        src=['I','am','here']
        tgt=['Ich','bin','hier']
        print('encoder input:',src)
        print('decoder input:',['BOS']+tgt)
        print('decoder targets:',tgt+['EOS'])
    elif topic == 'lifetime':
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'lock'
            held = subprocess.Popen(['flock',str(p),sys.executable,'-c','import time; print("ready",flush=True); time.sleep(1)'],stdout=subprocess.PIPE,text=True)
            held.stdout.readline()
            second = subprocess.run(['flock','-n',str(p),'true'])
            print('second advisory-lock caller exit:',second.returncode)
            held.wait()
            print('caller after release exit:',subprocess.run(['flock','-n',str(p),'true']).returncode)
    elif topic == 'budget':
        seconds = 100000*0.143
        print(f'H100 training hours: {seconds/3600:.3f}')
        print(f'H100 training dollars at historical rate: {seconds/3600*5.15:.2f}')
        print(f'60000 to 100000 additional dollars: {40000*0.143/3600*5.15:.2f}')
    elif topic == 'backup':
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p/'source').write_bytes(b'checkpoint example')
            (p/'copy').write_bytes((p/'source').read_bytes())
            digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
            print('independent files:',(p/'source').stat().st_ino!=(p/'copy').stat().st_ino)
            print('content hashes agree:',digest(p/'source')==digest(p/'copy'))
    elif topic == 'evaluation':
        import torch
        values=[torch.tensor(float(i)) for i in [96,97,98,99,100]]
        print('toy last-five scalar weight average:',float(torch.stack(values).mean()))
        print('training optimizer included in average: False')
    elif topic == 'lora':
        import torch
        from lora import LoRALinear
        torch.manual_seed(0)
        layer=LoRALinear(torch.nn.Linear(16,12),rank=8)
        x=torch.randn(2,16)
        print('base parameters:',sum(p.numel() for p in layer.base.parameters()))
        print('adapter parameters:',layer.A.numel()+layer.B.numel())
        print('initial outputs identical:',torch.equal(layer(x),layer.base(x)))
    elif topic == 'mask':
        from lora import rows
        train,held=rows()
        prompts=lambda data:{r['messages'][1]['content'] for r in data}
        print('train rows:',len(train),'held-out rows:',len(held))
        print('prompt overlap:',len(prompts(train)&prompts(held)))
        print('assistant-only loss: prompt labels must be -100')
    elif topic == 'reflection':
        print('A token unit: Unicode character')
        print('B token unit: shared SentencePiece subword')
        print('C token unit: pretrained tokenizer subword; assistant targets only')
        print('raw loss values directly comparable across A/B/C: False')

if __name__=='__main__':
    main()
