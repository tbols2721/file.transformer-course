"""CPU reconciliation: separate prompt differences, generation differences and scoring.

Reads lm_reconciliation.json, lm_eval.json and the qwen25 arithmetic report from --runs
(default: the author's runs/58); writes <out>/lm_reconciliation.json (default
work/chapters/ch58). --runs and --out both runs/58 reproduce the original in-place update.
"""
import argparse
import json
from transformers import AutoTokenizer
from harness import ROOT,atomic_json,load_task,io_args,parse_io,cached_snapshot
from scorers import arithmetic

def main():
    a=parse_io(io_args(argparse.ArgumentParser(description=__doc__),runs=True))
    original=json.loads((a.runs/'lm_reconciliation.json').read_text())
    lm=json.loads((a.runs/'lm_eval.json').read_text())['samples']['ch58_arithmetic']
    own=json.loads((a.runs/'qwen25/arithmetic/report.json').read_text())['rows']; by_id={x['id']:x for x in own}
    tok=AutoTokenizer.from_pretrained(cached_snapshot('Qwen/Qwen2.5-0.5B-Instruct'),local_files_only=True)
    prompt_diffs=[]; rescore=[]; rows=[]
    for sample in lm:
        item=sample['doc']; rendered=tok.apply_chat_template([{'role':'user','content':item['prompt']}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        if rendered!=sample['arguments'][0][0]: prompt_diffs.append(item['id'])
        generated=sample['resps'][0][0]; score=arithmetic(generated,item); rescore.append(score)
        rows.append({'id':item['id'],'own_score':by_id[item['id']]['score'],'lm_score':sample['acc'],'rescored_lm':score,
                     'same_text':generated==by_id[item['id']]['response']['text']})
    result={**original,'prompt_disagreements':prompt_diffs,'rescored_lm_accuracy':sum(rescore)/len(rescore),
            'scorer_disagreements':sum(x['lm_score']!=x['rescored_lm'] for x in rows),
            'conclusion':'Different generated texts, not scorer mismatch; exact generation cause not isolated. Batching/numerics hypothesis only.','rows':rows}
    atomic_json(a.out/'lm_reconciliation.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['rows','conclusion']},sort_keys=True))
if __name__=='__main__': main()
