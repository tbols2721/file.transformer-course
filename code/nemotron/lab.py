"""Requests made while start_nemotron.sh owns the GPU lock; no server of its own."""
import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from nemotron_client import Client
from bench_nemotron import benchmark

ROOT=Path(__file__).resolve().parents[2]

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',required=True);p.add_argument('--context',type=int,required=True)
    a=p.parse_args();c=Client()
    def save(name,value): (a.out/name).write_text(json.dumps(value,indent=2)+'\n')
    def metrics(name):
        with c.open('/metrics') as r: (a.out/name).write_bytes(r.read())
    metrics('metrics-before.txt')
    subprocess.run([sys.executable,str(ROOT/'code/nemotron/validate_nemotron.py'),
        '--out',str(a.out),'--context',str(a.context),'--long-tokens','20500','--probe-required'],check=True)
    chats=[]
    for think in (False,True):
        h=[]
        for prompt in ('Remember the integer 42. Repeat it.', 'Add one to that number. Answer briefly.'):
            h.append({'role':'user','content':prompt})
            r=c.stream(h,max_tokens=768,chat_template_kwargs={'enable_thinking':think})
            chats.append({'think':think,'prompt':prompt,**r})
            m={'role':'assistant','content':r['content']}
            if r['reasoning']:m['reasoning_content']=r['reasoning']
            h.append(m)
    save('chats.json',chats)
    metrics('metrics-prebench.txt')
    bench_start=time.time()
    b=benchmark(c,a.out/'benchmark.json',a.mode)
    save('bench-window.json',{'start_epoch':bench_start,'end_epoch':time.time()})
    print('BENCH_SUMMARY',json.dumps({k:b[k] for k in ('summary','overall_delivered_tps','median_ttft_s')}),flush=True)
    metrics('metrics-postbench.txt')
    if a.mode=='dspark':
        # Reuse Ch35's CPU sparse retriever and calculator without downloading embeddings.
        sys.path.insert(0,str(ROOT/'code'))
        # Caches sit beside the run directories (runs/57/... for the reference run).
        os.environ['MPLCONFIGDIR']=str(a.out.parent/'matplotlib')
        m=importlib.import_module('19_moe_rag_agents')
        corpus=ROOT/'runs/57/rag/text'
        chunks=[];sources=[]
        for f in sorted(corpus.glob('*.txt')):
            for chunk in m.chunk_words(f.read_text(errors='replace')):
                chunks.append(chunk);sources.append(f.stem)
        if not chunks: raise RuntimeError('Missing prepared paper index')
        retriever=m.Retriever(chunks,sources)
        rag=[]
        for q in ('Why does scaled dot-product attention divide by the square root of the key dimension?',
                  'How does Mamba avoid storing an attention key and value for every previous token?'):
            hits=retriever.sparse(q,k=3)
            evidence=[{'source':sources[i],'text':chunks[i]} for i,score in hits]
            prompt='Answer only from these excerpts; cite the source labels. If insufficient, say so.\n'+json.dumps(evidence)+'\nQUESTION: '+q
            r=c.chat([{'role':'user','content':prompt}],max_tokens=384)
            rag.append({'question':q,'evidence':evidence,'response':r})
        save('rag.json',{'retrieval':'Ch35 BM25 over cached paper text; no dense model','chunks':len(chunks),'papers':len(set(sources)),'answers':rag})
        tool={'type':'function','function':{'name':'calculator','description':'Evaluate arithmetic.',
          'parameters':{'type':'object','properties':{'expression':{'type':'string'}},'required':['expression'],'additionalProperties':False}}}
        history=[{'role':'user','content':'Use calculator to compute 6144 * 4, then explain the result in one sentence.'}]
        first=c.chat(history,tools=[tool],tool_choice='auto'); call=first['choices'][0]['message']['tool_calls'][0]
        assert call['function']['name']=='calculator'
        value=m.calculator(json.loads(call['function']['arguments'])['expression'])
        final=c.chat(history+[first['choices'][0]['message'],{'role':'tool','tool_call_id':call['id'],'content':value}],tools=[tool])
        save('agent.json',{'first':first,'tool_result':value,'final':final})
        # Existing Chapter 42 judge audit, identical prompts and strict parser.
        subprocess.run([sys.executable,str(ROOT/'code/eval/judge.py'),'--url',c.url,'--model',c.model,
                        '--out',str(a.out/'judge.json')],check=True)
        env=dict(os.environ,HF_HOME=str(a.out.parent/'hf-cache'),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
        env.pop('OPENAI_API_KEY',None)
        command=[sys.executable,'-m','lm_eval','--model','local-chat-completions',
          '--model_args',f'model={c.model},base_url={c.url}/v1/chat/completions,num_concurrent=1,max_retries=1,tokenized_requests=False',
          '--apply_chat_template','--include_path',str(ROOT/'runs/57/tasks'),'--tasks','ch57_smoke',
          '--limit','4','--output_path',str(a.out/'eval'),'--log_samples']
        with (a.out/'harness.txt').open('w') as f:
            result=subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT)
        save('harness-status.json',{'command':command,'returncode':result.returncode})
    metrics('metrics-after.txt')

if __name__=='__main__':main()
