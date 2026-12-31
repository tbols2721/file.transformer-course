"""Post-hoc diagnostics; never overwrite the released strict reports.

Reads the saved arithmetic reports from --runs (default: the author's runs/58) and
writes <out>/format_diagnostic.json (default work/chapters/ch58). This is the
Chapter 58 🔬 experiment.
"""
import argparse
import json
from harness import ROOT,atomic_json,load_task,io_args,parse_io
from scorers import arithmetic
from bootstrap_ci import bootstrap_ci

def main():
    a=parse_io(io_args(argparse.ArgumentParser(description=__doc__),runs=True))
    _,items=load_task(ROOT/'code/evals/tasks/registry.json','arithmetic')
    result={}
    for label in ['qwen25','qwen3']:
        saved=json.loads((a.runs/label/'arithmetic/report.json').read_text())['rows']
        rows=[]
        for item,row in zip(items,saved):
            text=row['response']['text']
            score=arithmetic(text.replace('**',''),item)
            rows.append({'id':item['id'],'strict':row['score'],'remove_bold_markers':score})
        result[label]={'strict':bootstrap_ci([x['strict'] for x in rows]),'posthoc_remove_bold':bootstrap_ci([x['remove_bold_markers'] for x in rows]),
                       'rescued':sum(x['remove_bold_markers']>x['strict'] for x in rows),'rows':rows}
    atomic_json(a.out/'format_diagnostic.json',result)
    print(json.dumps({k:{'strict':v['strict']['mean'],'posthoc_remove_bold':v['posthoc_remove_bold']['mean'],'rescued':v['rescued']} for k,v in result.items()},sort_keys=True))
if __name__=='__main__': main()
