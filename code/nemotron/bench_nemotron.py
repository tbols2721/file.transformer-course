"""Matched three-prompt benchmark. Run each mode in a separate bounded lifecycle."""
import argparse
import json
from pathlib import Path
import statistics
import uuid
from nemotron_client import Client

PROMPTS = {
 'explanation': 'Explain how Python dictionaries work, including hash collisions and why lookups are usually fast. Use at least 300 words.',
 'code': 'Write a Python function that merges overlapping integer intervals, with type hints, a docstring, and five example assertions. Explain its complexity afterward.',
 'planning': 'Create a detailed practical plan for organizing a home workshop with limited space, including storage, lighting, workflow, and a weekend schedule. Use at least 300 words.',
}

def validate_measurement(row, tokens=256):
    if row['reasoning'] or not row['content'] or row['ttft_s'] is None:
        raise ValueError('Expected non-thinking content')
    if row['finish_reason'] not in ('stop','length') or not row['usage']:
        raise ValueError('Missing finish or usage')
    if row['usage']['completion_tokens'] != tokens:
        raise ValueError('Not a matched token budget')
    return row['usage']['completion_tokens']/row['elapsed_s']


def benchmark(client, output, mode, repeats=2):
    output=Path(output)
    if output.exists(): raise FileExistsError(output)
    def run(prompt,n):
        return client.stream([{'role':'user','content':prompt}],max_tokens=n,
            seed=1234, top_p=.8, top_k=20, min_p=0, presence_penalty=1.5,
            repetition_penalty=1, cache_salt=uuid.uuid4().hex)
    run('Reply exactly READY',16)
    rows=[]
    result={'mode':mode,'prompts':PROMPTS,'runs':rows,
            'metric':'completion tokens / full HTTP duration; TTFT is first content',
            'seed':1234,'repeats':repeats,'cache':'unique cache_salt per request'}
    for repeat in range(repeats):
        for name,prompt in PROMPTS.items():
            row={'repeat':repeat,'prompt':name,**run(prompt,256)}
            row['delivered_tps']=validate_measurement(row)
            rows.append(row); output.write_text(json.dumps(result,indent=2)+'\n')
            print(json.dumps({k:row[k] for k in ('prompt','repeat','delivered_tps','ttft_s')}),flush=True)
    result['summary']={name:statistics.median(r['delivered_tps'] for r in rows if r['prompt']==name) for name in PROMPTS}
    result['overall_delivered_tps']=sum(r['usage']['completion_tokens'] for r in rows)/sum(r['elapsed_s'] for r in rows)
    result['median_ttft_s']=statistics.median(r['ttft_s'] for r in rows)
    output.write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--url',default='http://127.0.0.1:8020')
    p.add_argument('--mode',choices=['dspark','none'],required=True);p.add_argument('--out',required=True)
    a=p.parse_args();benchmark(Client(a.url),a.out,a.mode)
