"""Run custom arithmetic through lm-eval HFLM; persist per-item reconciliation.

Compares with the qwen25 arithmetic report in --runs (default: the author's runs/58)
and writes lm_eval.json, lm_reconciliation.json and lm_timing.json to --out
(default work/chapters/ch58).
"""
import argparse
import json
import time
from pathlib import Path
from harness import ROOT,atomic_json,io_args,parse_io,cached_snapshot

def main():
    a=parse_io(io_args(argparse.ArgumentParser(description=__doc__),runs=True))
    cached_snapshot('Qwen/Qwen2.5-0.5B-Instruct')
    from lm_eval import evaluator
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager
    start=time.perf_counter()
    model=HFLM(pretrained='Qwen/Qwen2.5-0.5B-Instruct',device='cuda',dtype='bfloat16',batch_size=16)
    result=evaluator.simple_evaluate(model=model,tasks=['ch58_arithmetic'],num_fewshot=0,batch_size=16,
        task_manager=TaskManager(include_path=str(ROOT/'code/evals/lm_tasks')),apply_chat_template=True,
        log_samples=True,bootstrap_iters=1000,random_seed=58,numpy_random_seed=58,torch_random_seed=58)
    atomic_json(a.out/'lm_eval.json',json.loads(json.dumps(result,default=str)))
    own=json.loads((a.runs/'qwen25/arithmetic/report.json').read_text())['rows']
    samples=result['samples']['ch58_arithmetic']; by_id={s['doc']['id']:s for s in samples}
    different=[]; text_difference=0
    for row in own:
        sample=by_id[row['id']]
        if row['score']!=sample['acc']: different.append(row['id'])
        text_difference+=row['response']['text']!=sample['resps'][0][0]
    summary={'lm_eval_accuracy':result['results']['ch58_arithmetic']['acc,none'],
             'own_accuracy':sum(x['score'] for x in own)/len(own),'n':len(own),
             'score_disagreements':different,'text_differences':text_difference}
    atomic_json(a.out/'lm_reconciliation.json',summary)
    elapsed=time.perf_counter()-start
    atomic_json(a.out/'lm_timing.json',{'seconds':elapsed,'gpu_minutes':elapsed/60})
    print(json.dumps(summary,sort_keys=True),flush=True)
if __name__=='__main__': main()
