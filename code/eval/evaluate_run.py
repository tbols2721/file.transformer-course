"""Read a Ch36 run, score its trusted lab checkpoint, atomically write an eval card."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile
import torch
from bootstrap_ci import bootstrap_ci
from perplexity import encode_exact, load_lab, score_ids


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'w') as f:
            json.dump(value,f,indent=2,allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


@torch.inference_mode()
def choice_tasks(model,tok,tasks,context,device):
    """Teaching fixtures supplied by caller, not scores on named public benchmarks."""
    rows=[]
    for task in tasks:
        prompt=task['prompt']; options=task['choices']; gold=task['answer']
        if not prompt or len(options)<2 or not 0 <= gold < len(options):
            raise ValueError('need prompt, multiple choices, valid answer index')
        if len(set(options))!=len(options) or any(not s for s in options):
            raise ValueError('distinct nonempty choices required')
        scores=[]
        for choice in options:
            ids=encode_exact(tok,prompt+choice,lab=True)
            # This char tokenizer preserves the prompt boundary exactly.
            first=1+len(tok.encode(prompt)); total=0.
            for target in range(first,len(ids)):
                x=torch.tensor([ids[max(0,target-(context-1)):target]],device=device)  # (1,T)
                logits=model(x)[:,-1,:].float()  # (1,V)
                total += float(torch.log_softmax(logits,-1)[0,ids[target]])
            scores.append(total)
        predicted=max(range(len(scores)),key=scores.__getitem__)
        rows.append({'id':task.get('id'),'scores':scores,'predicted':predicted,
                     'gold':gold,'correct':int(predicted==gold)})
    return {'metric':'summed continuation log-probability accuracy','n':len(rows),
            'accuracy_ci':bootstrap_ci([r['correct'] for r in rows]) if rows else None,'rows':rows}


def evaluate(run_dir,text_path,tasks_path=None,device='cpu',context=64,stride=32,output=None):
    run=Path(run_dir); checkpoint=run/'ckpt/last.pt'
    cfg=json.loads((run/'config.json').read_text())
    if not checkpoint.is_file(): raise FileNotFoundError(checkpoint)
    model,tok,ck=load_lab(checkpoint,device)
    # Ch36 stores the resolved experiment config inside the checkpoint too.
    if ck['config'] != cfg:
        raise ValueError('saved checkpoint config does not match run config.json')
    if context>model.cfg.max_seq_len: raise ValueError('context exceeds checkpoint limit')
    if 'data_sha256' in ck and Path(cfg['data']).exists() and sha(cfg['data'])!=ck['data_sha256']:
        raise ValueError('training data changed since checkpoint')
    raw=Path(text_path).read_bytes(); text=raw.decode('utf-8')
    ids=encode_exact(tok,text,lab=True)
    tasks=json.loads(Path(tasks_path).read_text()) if tasks_path else []
    record={'schema_version':1,'created_utc':datetime.now(timezone.utc).isoformat(),
            'run':str(run),'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),
            'step':ck['step'],'complete_training':(run/'done.json').exists(),
            'training_data_sha256':ck.get('data_sha256'),'config':cfg,
            'evaluation_text':str(text_path),'evaluation_sha256':hashlib.sha256(raw).hexdigest(),
            'tasks_sha256':sha(tasks_path) if tasks_path else None,
            'prefix_id':ids[0],'device':device,'dtype':str(next(model.parameters()).dtype),
            'versions':{p:importlib.metadata.version(p) for p in ['torch','numpy']},
            'evaluator_sha256':{p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},
            'perplexity':score_ids(model,ids,context,stride,device,len(raw)),
            'tasks':choice_tasks(model,tok,tasks,context,device),
            'limitations':['character vocabulary only; rejects unsupported text',
                          'fixture tasks are a smoke test, not general capability',
                          'CI covers item resampling only; requires independent items']}
    output=Path(output) if output else run/'eval.json'
    atomic_json(output,record)
    print(json.dumps({'output':str(output),'step':record['step'],'ppl':record['perplexity']['ppl'],
                      'bits_per_byte':record['perplexity']['bits_per_byte'],
                      'tasks':{k:v for k,v in record['tasks'].items() if k!='rows'}},sort_keys=True))
    return record


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('run_dir'); ap.add_argument('--text',required=True); ap.add_argument('--tasks')
    ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    ap.add_argument('--context',type=int,default=64); ap.add_argument('--stride',type=int,default=32)
    ap.add_argument('--output',help='default: RUN/eval.json')
    a=ap.parse_args()
    evaluate(a.run_dir,a.text,a.tasks,a.device,a.context,a.stride,a.output)


if __name__=='__main__': main()
