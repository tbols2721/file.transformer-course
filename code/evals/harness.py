"""Chapter 58: small auditable eval harness; CPU is the default device."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code/eval'))
from bootstrap_ci import bootstrap_ci
from scorers import SCORERS, constraint_details


def digest(value):
    """Canonical JSON identity: key order cannot create spurious cache misses.

    NaN is rejected because it is not a portable JSON value. Hash complete
    items, including grading metadata, rather than trusting mutable filenames.
    """
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def atomic_json(path,value):
    """Publish a complete file; the caller must be its sole writer.

    Flush before replacement so a normal process interruption cannot expose a
    half-written final JSON file. This is not a distributed transaction protocol.
    """
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w') as f:
        json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(temporary,path)


# Reader-safe paths (walkthrough 4). The author's evidence in runs/58 is read,
# never written, by default; your own outputs go to work/chapters/ch58.
REFERENCE_RUNS=ROOT/'runs/58'
READER_OUT=ROOT/'work/chapters/ch58'
DOWNLOAD_HINT=("run the one-time model download in Chapter 58, section 'One-time setup: download the "
               "models' (just before §58.1), on the Spark")


def output_dir(path,parser=None):
    """Resolve an output directory and refuse the author's runs/ tree."""
    resolved=Path(path).expanduser().resolve()
    if resolved.is_relative_to((ROOT/'runs').resolve()):
        message=(f'--out {path} is under runs/ (author evidence); '
                 'use the default work/chapters/ch58 ')
        if parser: parser.error(message)
        raise SystemExit(message)
    return resolved


def io_args(ap,out=True,runs=False,cache=False):
    """The shared --out/--runs/--cache flags of the Chapter 58 scripts."""
    if out: ap.add_argument('--out',default=str(READER_OUT),
                            help='output directory (default work/chapters/ch58)')
    if runs: ap.add_argument('--runs',default=str(REFERENCE_RUNS),
                             help="directory holding the saved model reports to read (default: the author's runs/58)")
    if cache: ap.add_argument('--cache',default=str(READER_OUT/'cache'),
                              help='response cache (default work/chapters/ch58/cache; the reference cache is runs/58/cache)')
    return ap


def parse_io(ap):
    a=ap.parse_args()
    for name in ['out','cache']:
        if getattr(a,name,None) is not None: setattr(a,name,output_dir(getattr(a,name),ap))
    if getattr(a,'runs',None) is not None: a.runs=Path(a.runs).expanduser().resolve()
    return a


def cached_snapshot(model,revision=None):
    """Return the cached snapshot directory, or exit with the download instruction."""
    from huggingface_hub import try_to_load_from_cache
    path=Path(model)
    if path.exists(): return path
    config=try_to_load_from_cache(model,'config.json',revision=revision)
    weights=[Path(config).parent/n for n in ['model.safetensors','model.safetensors.index.json','pytorch_model.bin']] if isinstance(config,str) else []
    if not any(w.exists() for w in weights):   # a tracked symlink to a missing blob is not a weight file
        raise SystemExit(f'model weights for {model} not found in the Hugging Face cache '
                         f"(HF_HOME={os.environ.get('HF_HOME','unset')}, HF_HUB_CACHE={os.environ.get('HF_HUB_CACHE','unset')}): "
                         f'{DOWNLOAD_HINT}')
    return Path(config).parent


def load_task(registry,name,limit=None):
    """Validate the full bank before applying a diagnostic prefix limit.

    A valid prefix must not hide duplicate IDs or malformed rows later in the
    released dataset. Registry paths resolve relative to the registry itself.
    """
    registry=Path(registry)
    if registry.suffix in ('.yaml','.yml'):
        import yaml
        tasks=yaml.safe_load(registry.read_text())
    else: tasks=json.loads(registry.read_text())
    task=tasks[name]; path=registry.parent/task['file']; raw=path.read_bytes()
    if task['scorer'] not in SCORERS:
        raise ValueError('unknown scorer plugin')
    if task.get('sha256') and hashlib.sha256(raw).hexdigest()!=task['sha256']:
        raise ValueError('task checksum differs: version and rebuild registry explicitly')
    items=[json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    ids=[x['id'] for x in items]
    if len(set(ids))!=len(ids): raise ValueError('duplicate item IDs')
    if not items: raise ValueError('empty task')
    if task.get('count',len(items)) != len(items):
        raise ValueError('registry count differs from data')
    for x in items:
        if not isinstance(x.get('id'),str) or not x['id']:
            raise ValueError('nonempty string ID required')
        if not isinstance(x.get('metadata'),dict):
            raise ValueError('metadata object required')
        if x.get('version') != task.get('version'):
            raise ValueError('item and registry versions differ')
        if not isinstance(x.get('prompt'),str) or not x['prompt']: raise ValueError('empty prompt')
        if not isinstance(x.get('references'),list): raise ValueError('references must be list')
        if any(not isinstance(v,str) for v in x['references']):
            raise ValueError('reference answers must be strings')
        if task['scorer'] != 'constraints' and not x['references']:
            raise ValueError('reference-based scorer needs an accepted answer')
        if x.get('task')!=name: raise ValueError('wrong task')
        if x.get('split')!='test': raise ValueError('test split required')
    if limit is not None and limit<1: raise ValueError('limit must be positive')
    return task,items[:limit] if limit else items


def cache_key(model,item,params):
    return digest({'model':model,'item':item,'params':params,'adapter_version':2})


class HFRunner:
    """Local-only causal decoder adapter; no implicit device selection.

    Returned response dictionaries deliberately match EndpointRunner's minimal
    interface. Downstream scorers never need access to tokenizer or model state.
    Snapshot names identify immutable cached weights in the published runs.
    """
    def __init__(self,model,device='cpu',revision=None):
        import torch
        from transformers import AutoTokenizer,AutoModelForCausalLM
        self.torch=torch; self.device=device
        path=cached_snapshot(model,revision)
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side='left')
        self.model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,
            dtype=torch.bfloat16 if device=='cuda' else torch.float32).to(device).eval()
        if self.tokenizer.pad_token_id is None: self.tokenizer.pad_token=self.tokenizer.eos_token
        self.identity={'model':model,'snapshot':path.name,'device':device,'dtype':str(next(self.model.parameters()).dtype),
                       'transformers':importlib.metadata.version('transformers'),'torch':torch.__version__,
                       'tokenizer_sha256':digest(self.tokenizer.backend_tokenizer.to_str()),
                       'chat_template_sha256':digest(self.tokenizer.chat_template)}

    def render(self,prompt):
        if not self.tokenizer.chat_template: return prompt
        return self.tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,
                                                  add_generation_prompt=True,enable_thinking=False)

    def generate(self,items,params):
        torch=self.torch; tok=self.tokenizer
        # Sampling runs are intentionally singleton: item seeds survive resume/order changes.
        if params['temperature']>0 and len(items)>1:
            return [self.generate([item],params)[0] for item in items]
        seed=(params['seed']+int(digest(items[0]['id'])[:8],16)) % (2**32)
        torch.manual_seed(seed)
        prompts=[self.render(x['prompt']) for x in items]
        inputs=tok(prompts,return_tensors='pt',padding=True,add_special_tokens=False).to(self.device) # IDs/mask (B,T)
        width=inputs.input_ids.shape[1]
        context=getattr(self.model.config,'max_position_embeddings',getattr(self.model.config,'n_positions',1024))
        if width+params['max_new_tokens']>context: raise ValueError('context overflow; no silent truncation')
        kw={'max_new_tokens':params['max_new_tokens'],'do_sample':params['temperature']>0,'pad_token_id':tok.pad_token_id}
        if params['temperature']>0: kw.update(temperature=params['temperature'],top_p=params['top_p'])
        with torch.inference_mode(): output=self.model.generate(**inputs,**kw) # (B,T+new)
        rows=[]
        for ids in output[:,width:]: # (new,)
            eos=tok.eos_token_id
            positions=(ids==eos).nonzero().flatten() if eos is not None else []
            n=int(positions[0])+1 if len(positions) else len(ids)
            rows.append({'text':tok.decode(ids[:n],skip_special_tokens=True),'tokens':n,
                         'finish_reason':'stop' if len(positions) else 'length'})
        return rows

    def choice_logprobs(self,prompt,choices):
        """Score explicit continuation token IDs, summing rather than averaging.

        The split tokenization boundary is part of this method's contract. The
        chapter uses short choice labels, not arbitrary prose continuations.
        """
        torch=self.torch; tok=self.tokenizer; prefix=tok.encode(self.render(prompt),add_special_tokens=False)
        scores=[]
        with torch.inference_mode():
            for choice in choices:
                suffix=tok.encode(choice,add_special_tokens=False)
                ids=torch.tensor([prefix+suffix],device=self.device) # (1,T)
                logits=self.model(ids).logits.float() # (1,T,V)
                start=len(prefix)-1
                lp=logits[0,start:-1].log_softmax(-1) # (answer_tokens,V)
                target=ids[0,len(prefix):] # (answer_tokens,)
                scores.append(float(lp.gather(1,target[:,None]).sum()))
        return scores


class EndpointRunner:
    """Non-streaming chat adapter; deployment identity is caller supplied.

    A sent seed is not proof that the remote server honors it. Validate that
    separately before using endpoint samples as reproducible seed replicates.
    """
    def __init__(self,url,model,revision):
        if not revision: raise ValueError('endpoint requires explicit --revision deployment identity')
        self.url=url.rstrip('/')
        self.identity={'model':model,'url':self.url,'deployment_revision':revision}

    def generate(self,items,params):
        outputs=[]
        for item in items:
            body={'model':self.identity['model'],'messages':[{'role':'user','content':item['prompt']}],
                  'temperature':params['temperature'],'top_p':params['top_p'],'seed':params['seed'],
                  'max_tokens':params['max_new_tokens']}
            headers={'Content-Type':'application/json'}
            if os.environ.get('EVAL_API_KEY'): headers['Authorization']='Bearer '+os.environ['EVAL_API_KEY']
            request=urllib.request.Request(self.url+'/v1/chat/completions',json.dumps(body).encode(),headers)
            with urllib.request.urlopen(request,timeout=90) as response: value=json.load(response)
            choice=value['choices'][0]; content=choice['message']['content']
            if not isinstance(content,str): raise ValueError('endpoint returned non-text content')
            outputs.append({'text':content,'tokens':value.get('usage',{}).get('completion_tokens'),
                            'finish_reason':choice.get('finish_reason'),'usage':value.get('usage')})
        return outputs


def run(task,items,runner,params,out,cache,batch_size=8):
    """Observe, persist, then score each batch; retain errors in the denominator.

    Responses are the expensive observations. Scores are derived views and are
    recomputed on every invocation, including cache-only resumptions. Report
    order always follows the selected task order for reliable paired joins.
    """
    start=time.perf_counter(); out=Path(out); cache=Path(cache)
    out.mkdir(parents=True,exist_ok=True); cache.mkdir(parents=True,exist_ok=True)
    # One process owns an output directory. Separate parallel jobs need separate dirs.
    rows=[]; hits=0; failed=0
    for offset in range(0,len(items),batch_size):
        batch=items[offset:offset+batch_size]; values={}; missing=[]
        # Greedy bf16 observations can depend on their padded batch neighbors.
        # Sampling is singleton inside HFRunner and retains item-level identity.
        execution = dict(params)
        if params.get('temperature',0)==0:
            execution['batch_context']=[digest(item) for item in batch]
        for item in batch:
            key=cache_key(runner.identity,item,execution); path=cache/(key+'.json')
            if path.exists():
                entry=json.loads(path.read_text())
                if entry.get('key')!=key: raise ValueError('corrupt cache key')
                if not isinstance(entry.get('response',{}).get('text'),str):
                    raise ValueError('cached response must contain text')
                values[item['id']]=entry['response']; hits+=1
            else: missing.append(item)
        if missing:
            try:
                requested=batch if params.get('temperature',0)==0 else missing
                generated=runner.generate(requested,params)
                if len(generated)!=len(requested): raise ValueError('runner cardinality mismatch')
                for item,response in zip(requested,generated):
                    if not isinstance(response.get('text'),str):
                        raise ValueError('runner returned non-text response')
                    key=cache_key(runner.identity,item,execution)
                    atomic_json(cache/(key+'.json'),{'key':key,'response':response})
                    values[item['id']]=response
            except Exception as exc:
                # Failures remain visible and are never cached as successful answers.
                for item in missing: values[item['id']]={'text':'','error':type(exc).__name__+': '+str(exc)}
        for item in batch:
            response=values[item['id']]; error=response.get('error')
            score=0.0 if error else SCORERS[task['scorer']](response['text'],item)
            row={'id':item['id'],'item_sha256':digest(item),'group':item['metadata'].get('group',item['id']),
                 'metadata':item['metadata'],'response':response,'score':score,'error':error}
            if task['scorer']=='constraints' and not error: row['checks']=constraint_details(response['text'],item)
            rows.append(row); failed+=bool(error)
        # Atomic checkpoint: a killed process can recover responses already in cache.
        atomic_json(out/'partial.json',rows)
    scores=[r['score'] for r in rows]; interval=bootstrap_ci(scores)
    groups={}
    for row in rows: groups.setdefault(row['group'],[]).append(row['score'])
    cluster=bootstrap_ci([sum(v)/len(v) for v in groups.values()])
    report={'model':runner.identity,'task':task,'params':params,'n':len(rows),'failures':failed,'cache_hits':hits,
            'accuracy':interval,'group_mean_ci':cluster,'groups':len(groups),
            'seconds':time.perf_counter()-start,'batch_size':batch_size,
            'truncated':sum(r['response'].get('finish_reason')=='length' for r in rows),
            'code_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'code/evals/scorers.py']},
            'rows':rows}
    atomic_json(out/'report.json',report)
    text=f"# Evaluation\n\nModel: `{runner.identity['model']}`\n\nN={len(rows)}; failures={failed}; cache hits={hits}.\n\n"
    text+=f"Item-bootstrap mean and 95% CI: {interval['mean']:.4f} [{interval['low']:.4f}, {interval['high']:.4f}].\n\n"
    text+=f"Group-mean bootstrap: {cluster}. Item CI is conditional on this task; correlated templates require group interpretation.\n"
    (out/'report.md').write_text(text)
    print(json.dumps({k:report[k] for k in ['n','failures','cache_hits','accuracy','truncated']},sort_keys=True),flush=True)
    return report


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--registry',default=str(ROOT/'code/evals/tasks/registry.json'))
    ap.add_argument('--task',required=True); ap.add_argument('--model',default='Qwen/Qwen2.5-0.5B-Instruct')
    ap.add_argument('--device',choices=['cpu','cuda'],default='cpu'); ap.add_argument('--endpoint'); ap.add_argument('--revision')
    ap.add_argument('--limit',type=int); ap.add_argument('--dry-run',action='store_true')
    ap.add_argument('--out',default=str(READER_OUT/'smoke')); ap.add_argument('--cache',default=str(READER_OUT/'cache'))
    ap.add_argument('--batch-size',type=int,default=8); ap.add_argument('--max-new-tokens',type=int,default=96)
    ap.add_argument('--temperature',type=float,default=0); ap.add_argument('--top-p',type=float,default=1)
    ap.add_argument('--seed',type=int,default=58)
    a=parse_io(ap)
    if a.batch_size<1 or a.max_new_tokens<1 or a.temperature<0 or not 0<a.top_p<=1: ap.error('invalid generation settings')
    task,items=load_task(a.registry,a.task,a.limit)
    if a.dry_run:
        print(json.dumps({'task':a.task,'n':len(items),'scorer':task['scorer'],'first_id':items[0]['id']},sort_keys=True)); return
    runner=EndpointRunner(a.endpoint,a.model,a.revision) if a.endpoint else HFRunner(a.model,a.device,a.revision)
    params={k:getattr(a,k) for k in ['max_new_tokens','temperature','top_p','seed']}
    result=run(task,items,runner,params,a.out,a.cache,a.batch_size)
    if result['failures']: raise SystemExit(2)

if __name__=='__main__': main()
