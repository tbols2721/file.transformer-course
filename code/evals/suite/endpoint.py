"""Bounded real HTTP probe: local Chapter 33 model or an explicitly supplied endpoint."""
import argparse
import json
import threading
import urllib.request
from .support import write


def probe(base_url,model):
    def request(path,body=None):
        req=urllib.request.Request(base_url.rstrip('/')+path,
            data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        return urllib.request.urlopen(req,timeout=30)
    with request('/v1/models') as response: models=json.load(response)
    assert model in [m['id'] for m in models['data']]
    payload=dict(model=model,messages=[dict(role='user',content='Reply with the word hello.')],temperature=0,max_tokens=8)
    with request('/v1/chat/completions',payload) as response: normal=json.load(response)
    assert normal['object']=='chat.completion'
    choice=normal['choices'][0]
    assert choice['message']['role']=='assistant' and isinstance(choice['message']['content'],str)
    usage=normal['usage']; assert usage['total_tokens']==usage['prompt_tokens']+usage['completion_tokens']
    assert 0<usage['completion_tokens']<=8
    with request('/v1/chat/completions',{**payload,'stream':True}) as response:
        assert response.headers.get_content_type()=='text/event-stream'
        lines=response.read().decode().splitlines()
    frames=[line[6:] for line in lines if line.startswith('data: ')]
    assert frames[-1]=='[DONE]'
    chunks=[json.loads(s) for s in frames[:-1]]
    text=''.join(c['choices'][0]['delta'].get('content','') for c in chunks if c['choices'])
    assert text==choice['message']['content']
    assert all(c['object']=='chat.completion.chunk' for c in chunks)
    assert any(c['choices'] and c['choices'][0]['finish_reason'] is not None for c in chunks)
    return dict(model=model,nonstream=normal,stream_frames=len(frames),stream_matches=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--base-url'); p.add_argument('--model',default='Qwen/Qwen2.5-0.5B-Instruct')
    p.add_argument('--device',default='cpu'); p.add_argument('--out',default='work/chapters/ch62/endpoint.json'); a=p.parse_args()
    if a.base_url: result=probe(a.base_url,a.model)
    else:
        from evals.harness import HFRunner
        from nvidia.serve_hf_model import Engine,serve
        runner=HFRunner(a.model,a.device)
        httpd=serve(Engine(runner.tokenizer,runner.model,a.device),a.model,'127.0.0.1',0)
        thread=threading.Thread(target=httpd.serve_forever,daemon=True); thread.start()
        try:
            result=probe(f'http://127.0.0.1:{httpd.server_port}',a.model)
            result['identity']=runner.identity
        finally:
            httpd.shutdown(); httpd.server_close(); thread.join(timeout=5)
            assert not thread.is_alive()
    write(a.out,result)
    print(json.dumps(dict(model=result['model'],usage=result['nonstream']['usage'],stream_frames=result['stream_frames'],stream_matches=result['stream_matches']),sort_keys=True))

if __name__=='__main__': main()
