"""CPU-only HTTP contract tests: no weights, torch, Docker or GPU needed."""
import importlib.util
import json
from pathlib import Path
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import pytest

HERE = Path(__file__).parent

def module(name):
    spec=importlib.util.spec_from_file_location('ch56_'+name,HERE/(name+'.py'))
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

client=module('client'); bench=module('bench_local')

def test_response():
    assert client.content({'choices':[{'message':{'content':'42'}}]})=='42'
    assert client.content({'choices':[{'message':{'content':None,'tool_calls':[{}]}}]})==''
    with pytest.raises(ValueError): client.content({'error':'bad request'})

@pytest.mark.parametrize('script',['serve_vllm.sh','health_check.sh','small_lab.sh'])
def test_shell_syntax(script):
    subprocess.run(['bash','-n',str(HERE/script)],check=True)

@pytest.fixture
def stub():
    class Handler(BaseHTTPRequestHandler):
        mode='normal'
        def log_message(self,*args): pass
        def do_GET(self):
            self.send_response(200); self.end_headers()
            self.wfile.write(b'{"data":[{"id":"stub"}]}')
        def do_POST(self):
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            assert self.path=='/v1/chat/completions'
            assert 'cache_salt' not in body  # Generic protocol must stay generic.
            self.send_response(200); self.end_headers()
            if not body.get('stream'):
                self.wfile.write(b'{"choices":[{"message":{"content":"42"}}]}'); return
            count=body['max_tokens']
            events=[{'choices':[{'delta':{'role':'assistant'}}]},
                    {'choices':[{'delta':{'content':'answer'}}]},
                    {'choices':[{'delta':{},'finish_reason':'length'}]}]
            if self.mode!='no_usage': events.append({'choices':[],'usage':{'completion_tokens':count}})
            self.wfile.write(b': heartbeat\n\n')
            for event in events:
                self.wfile.write(('data: '+json.dumps(event)+'\n\n').encode()); self.wfile.flush()
            if self.mode!='truncated': self.wfile.write(b'data: [DONE]\n\n')
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    worker=threading.Thread(target=server.serve_forever); worker.start()
    yield f'http://127.0.0.1:{server.server_port}',Handler
    server.shutdown(); worker.join(); server.server_close()

def test_client_http(stub):
    base,_=stub
    assert client.content(client.chat(base+'/v1','stub','hi'))=='42'

def test_benchmark_end_to_end(stub,tmp_path):
    base,_=stub; out=tmp_path/'result.json'
    result=bench.main(['--url',base,'--repeats','1','--tokens','8','--output',str(out),'--require-full-budget'])
    assert len(result['runs'])==3
    assert sum(r['completion_tokens'] for r in result['runs'])==24
    assert result['overall_delivered_tps']>0
    assert json.loads(out.read_text())['cache_condition']=='uncontrolled'
    with pytest.raises(SystemExit): bench.main(['--url',base,'--output',str(out)])

@pytest.mark.parametrize('mode',['truncated','no_usage'])
def test_bad_stream(stub,mode):
    base,handler=stub; handler.mode=mode
    with pytest.raises(ValueError): bench.measure(base+'/v1',bench.payload('stub','hi',8,'generic'))

def test_multiline_sse():
    assert list(bench.events([b': hello\n',b'data: {"a":\n',b'data: 1}\n',b'\n']))==['{"a":\n1}']

def test_sse_event_without_its_final_blank_line_is_dropped():
    """HTML standard 9.2.6: at the end of the stream pending data is discarded, the event is not dispatched."""
    assert list(bench.events([b'data: one\n',b'\n',b'data: [DONE]\n']))==['one']
    assert list(bench.events([b'data: {"cut":\n']))==[]
    assert list(bench.events([b'data: one\n',b'\n',b'data: [DONE]\n',b'\n']))==['one','[DONE]']

def test_backend_controls():
    a=bench.payload('m','hi',8,'vllm'); b=bench.payload('m','hi',8,'vllm')
    assert a['cache_salt']!=b['cache_salt']
    c=bench.payload('m','hi',8,'llama')
    assert c['cache_prompt'] is False and c['repeat_penalty']==1
