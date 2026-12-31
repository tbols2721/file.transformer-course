"""CPU leakage audit, scorer examples, trusted lab GPT and local HTTP smoke.

Writes leakage.json, scorer_examples.json and lab_gpt.json to --out (default
work/chapters/ch58). Needs the cached
MiniLM encoder (one-time download, Chapter 58) and, for the lab-GPT smoke only, the
gitignored Chapter 36 checkpoint runs/36/seed-0/ckpt/last.pt (skipped if absent).
"""
import argparse
import hashlib
import json
import sys
import threading
from pathlib import Path
from harness import ROOT,atomic_json,load_task,io_args,parse_io,DOWNLOAD_HINT
from scorers import exact,normalized,numeric_close,set_f1,trusted_subprocess
sys.path.insert(0,str(ROOT/'code/eval'))
from contamination import overlap
from perplexity import load_lab,encode_exact,score_ids


def repo_path(recorded):
    """The Chapter 36 config records an absolute Spark path; resolve it inside this checkout."""
    path=Path(recorded)
    if path.exists(): return path
    for i in range(1,len(path.parts)):
        candidate=ROOT.joinpath(*path.parts[i:])
        if candidate.exists(): return candidate
    raise SystemExit(f'training corpus {recorded} not found here or under {ROOT}')


def main():
    a=parse_io(io_args(argparse.ArgumentParser(description=__doc__)))
    import torch
    from transformers import AutoTokenizer,AutoModel
    from sacrebleu.metrics import BLEU,CHRF
    # Compare against the actual corpus named in the Chapter 36 training config.
    cfg=json.loads((ROOT/'runs/36/seed-0/config.json').read_text()); path=repo_path(cfg['data'])
    corpus=path.read_text(); paragraphs=[x for x in corpus.split('\n\n') if x.strip()]
    tasks={k:load_task(ROOT/'code/evals/tasks/registry.json',k)[1] for k in ['arithmetic','instructions','papers']}
    texts=[x['metadata'].get('question',x['prompt']) for rows in tasks.values() for x in rows]
    lexical=overlap(paragraphs,texts,8)
    model_dir=ROOT/'runs/59/model_cache/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
    if not (model_dir/'model.safetensors').exists():   # tracked symlink, gitignored blob
        raise SystemExit(f'MiniLM weights not found in runs/59/model_cache: {DOWNLOAD_HINT}')
    tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
    model=AutoModel.from_pretrained(model_dir,local_files_only=True).eval().to('cpu')
    def embed(strings):
        all_vectors=[]
        with torch.inference_mode():
            for offset in range(0,len(strings),32):
                batch=tok(strings[offset:offset+32],padding=True,truncation=True,max_length=256,return_tensors='pt') # (B,T)
                hidden=model(**batch).last_hidden_state # (B,T,D)
                mask=batch.attention_mask[:,:,None] # (B,T,1)
                pooled=(hidden*mask).sum(1)/mask.sum(1) # (B,D)
                all_vectors.append(torch.nn.functional.normalize(pooled,dim=-1)) # (B,D)
        return torch.cat(all_vectors) # (N,D)
    matrix=embed(texts) @ embed(paragraphs).T # (items,documents)
    best,index=matrix.max(1) # (items,)
    controls=['a shared phrase in a corpus document','an unrelated cactus dances']
    control=overlap([controls[0]],controls,4)
    result={'training_path':str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),'recorded_training_path':cfg['data'],'training_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'scope':'local lab training corpus only; Qwen pretraining unavailable','lexical':lexical,
            'embedding_model':str(model_dir.relative_to(ROOT)),'embedding_threshold':.8,'embedding_flags':int((best>=.8).sum()),
            'embedding_max':float(best.max()),'embedding_rows':[{'item':i,'cosine':float(v),'paragraph':int(j)} for i,(v,j) in enumerate(zip(best,index))],
            'positive_negative_control':control,'embedding_self_cosine':float((embed([controls[0]])*embed([controls[0]])).sum())}
    atomic_json(a.out/'leakage.json',result)
    print('leakage',json.dumps({'items':len(texts),'ngram_flags':lexical['flagged'],'embedding_flags':result['embedding_flags'],'max_cosine':round(result['embedding_max'],6),'positive_control':control['flagged']}))
    hypothesis=['the cat sat on the mat']; references=[['the cat is on the mat']]
    bleu=BLEU(effective_order=True); chrf=CHRF()
    example={'exact':exact(' LayerNorm. ',{'references':['layernorm']}),'normalized':normalized(' LayerNorm. ',{'references':['layernorm']}),
             'numeric_close':numeric_close('1.000001',1),'set_f1':set_f1(['a','b'],['b','c']),
             'bleu':bleu.corpus_score(hypothesis,references).score,'bleu_signature':str(bleu.get_signature()),
             'chrf':chrf.corpus_score(hypothesis,references).score,'chrf_signature':str(chrf.get_signature()),
             'subprocess_pass':trusted_subprocess('assert 2+2==4'),'subprocess_timeout':trusted_subprocess('while True: pass',timeout=.05)}
    atomic_json(a.out/'scorer_examples.json',example); print('scorers',json.dumps(example,sort_keys=True))
    checkpoint=ROOT/'runs/36/seed-0/ckpt/last.pt'
    if not checkpoint.exists():   # *.pt is gitignored; Chapter 36 trains it
        print('lab_gpt skipped: runs/36/seed-0/ckpt/last.pt not found (checkpoints are not in git; train it in Chapter 36)'); return
    model,tok,ck=load_lab(checkpoint,'cpu')
    text='The model uses attention.'; ids=encode_exact(tok,text,lab=True)
    lab=score_ids(model,ids,min(64,model.cfg.max_seq_len),16,'cpu',len(text.encode()))
    lab.update(checkpoint='runs/36/seed-0/ckpt/last.pt',checkpoint_sha256=hashlib.sha256((ROOT/'runs/36/seed-0/ckpt/last.pt').read_bytes()).hexdigest(),text=text,
               interpretation='training-domain likelihood smoke; not held-out capability')
    atomic_json(a.out/'lab_gpt.json',lab)
    print('lab_gpt',json.dumps({k:lab[k] for k in ['tokens','ppl','bits_per_byte']}))

if __name__=='__main__': main()
