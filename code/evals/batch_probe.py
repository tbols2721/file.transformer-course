"""Controlled ordering intervention: match installed lm-eval's generation collator.

Reads lm_eval.json from --runs (default: the author's runs/58) and writes
<out>/batch_probe.json (default work/chapters/ch58).
"""
import argparse
import json
import time
from harness import ROOT,HFRunner,load_task,atomic_json,io_args,parse_io
from scorers import arithmetic

def main():
    a=parse_io(io_args(argparse.ArgumentParser(description=__doc__),runs=True))
    start=time.perf_counter(); runner=HFRunner('Qwen/Qwen2.5-0.5B-Instruct','cuda')
    _,items=load_task(ROOT/'code/evals/tasks/registry.json','arithmetic')
    def key(item):
        prompt=runner.render(item['prompt'])
        return -len(runner.tokenizer.encode(prompt,add_special_tokens=False)),prompt
    ordered=sorted(items,key=key); responses={}
    params={'max_new_tokens':96,'temperature':0.,'top_p':1.,'seed':58}
    for offset in range(0,len(ordered),16):
        batch=ordered[offset:offset+16]
        for item,response in zip(batch,runner.generate(batch,params)): responses[item['id']]=response
    lm=json.loads((a.runs/'lm_eval.json').read_text())['samples']['ch58_arithmetic']
    rows=[{'id':x['id'],'response':responses[x['id']],'score':arithmetic(responses[x['id']]['text'],x)} for x in items]
    differences=[x['doc']['id'] for x in lm if x['resps'][0][0]!=responses[x['doc']['id']]['text']]
    result={'accuracy':sum(x['score'] for x in rows)/len(rows),'text_differences_from_lm_eval':differences,'rows':rows,
            'seconds':time.perf_counter()-start}
    result['gpu_minutes']=result['seconds']/60
    atomic_json(a.out/'batch_probe.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['rows','seconds','gpu_minutes']},sort_keys=True))
if __name__=='__main__': main()
