"""Worked item-review and perturbation controls: author drafts, never synthetic evidence."""
import argparse
import json
from harness import ROOT,atomic_json,load_task,io_args,parse_io
from scorers import arithmetic,constraint_details


def main():
    a=parse_io(io_args(argparse.ArgumentParser(description='Authoring controls; writes <out>/authoring_examples.json (default work/chapters/ch58).')))
    _,items=load_task(ROOT/'code/evals/tasks/registry.json','arithmetic')
    parent=items[0]
    variants=[{**parent,'id':parent['id']+'-space','prompt':parent['prompt'].replace('Calculate','  Calculate')},
              {**parent,'id':parent['id']+'-rephrase','prompt':'Please compute '+parent['metadata']['expression']+'. End with FINAL: and the integer.'}]
    # A negative control deliberately changes the reference: scorer must reject old answer.
    wrong={**parent,'references':[str(int(parent['references'][0])+1)]}
    result={'parent_id':parent['id'],'variants':variants,'positive_score':arithmetic(parent['references'][0],parent),
            'negative_score':arithmetic(parent['references'][0],wrong),
            'review_queue':[{'id':'draft-001','origin':'model-style authored draft, no model run claimed',
                            'prompt':'Write a short response about attention.','defect':'short has no operational definition',
                            'rewrite':'Write exactly five whitespace-separated words including attention.',
                            'human_status':'pending'}]}
    atomic_json(a.out/'authoring_examples.json',result)
    print(json.dumps({'parent':parent['id'],'variants':len(variants),'positive_score':result['positive_score'],'negative_score':result['negative_score'],'human_review':'pending'},sort_keys=True))
if __name__=='__main__': main()
