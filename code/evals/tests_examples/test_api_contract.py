"""Real HTTP handler and Engine with a deterministic small generation double."""
import json
import threading
import urllib.request
import urllib.error
from http.server import ThreadingHTTPServer
import pytest
import torch
from .support import CODE
from nvidia.serve_hf_model import Engine, make_handler

class Tokenizer:
    pad_token_id = 0
    def apply_chat_template(self, messages, **kwargs):
        return {'input_ids':torch.tensor([[1,2,3]]), 'attention_mask':torch.ones(1,3,dtype=torch.long)}
    def decode(self, ids, **kwargs):
        return ' '.join('ok' for _ in ids)

class Model:
    def generate(self, input_ids, attention_mask, max_new_tokens, streamer=None, **kwargs):
        new = torch.full((1,max_new_tokens),4,dtype=torch.long)  # (B,N)
        if streamer is not None:
            streamer.put(input_ids)
            for token in new[0]: streamer.put(token.reshape(1))
            streamer.end()
        return torch.cat([input_ids,new],dim=1)

@pytest.fixture
def endpoint():
    engine = Engine(Tokenizer(),Model(),'cpu')
    httpd = ThreadingHTTPServer(('127.0.0.1',0),make_handler(engine,'fixture'))
    thread = threading.Thread(target=httpd.serve_forever,daemon=True)
    thread.start()
    yield f'http://127.0.0.1:{httpd.server_port}'
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=2)
    assert not thread.is_alive()

def request(url, body=None):
    req = urllib.request.Request(url, data=None if body is None else body,
                                 headers={'Content-Type':'application/json'})
    return urllib.request.urlopen(req,timeout=5)

def payload(**extra):
    return json.dumps(dict(model='fixture', messages=[dict(role='user',content='hello')],
                           max_tokens=2,temperature=0,**extra)).encode()

def test_schema_usage_and_model_listing(endpoint):
    with request(endpoint+'/v1/models') as r:
        assert json.load(r)['data'][0]['id'] == 'fixture'
    with request(endpoint+'/health') as r: assert json.load(r) == {'status':'ok'}
    with request(endpoint+'/v1/chat/completions',payload()) as r:
        obj = json.load(r)
    assert obj['object'] == 'chat.completion' and obj['id'].startswith('chatcmpl-')
    assert obj['choices'][0]['message'] == {'role':'assistant','content':'ok ok'}
    assert obj['choices'][0]['finish_reason'] == 'length'
    assert obj['usage'] == dict(prompt_tokens=3,completion_tokens=2,total_tokens=5)

def test_sse_reconstructs_content_and_final_usage(endpoint):
    with request(endpoint+'/v1/chat/completions',payload(stream=True)) as r:
        assert r.headers['Content-Type'] == 'text/event-stream'
        lines = r.read().decode().splitlines()
    frames = [line[6:] for line in lines if line.startswith('data: ')]
    assert frames[-1] == '[DONE]'
    chunks = [json.loads(s) for s in frames[:-1]]
    assert len({c['id'] for c in chunks}) == 1
    assert ''.join(c['choices'][0]['delta'].get('content','') for c in chunks) == 'ok ok'
    assert chunks[-1]['usage']['total_tokens'] == 5
    assert chunks[-1]['choices'][0]['finish_reason'] == 'length'

@pytest.mark.parametrize('path,body,status', [('/missing',None,404),
    ('/missing',b'{}',404),('/v1/chat/completions',b'{',400),
    ('/v1/chat/completions',b'{"messages":[]}',400)])
def test_documented_error_codes(endpoint,path,body,status):
    with pytest.raises(urllib.error.HTTPError) as exc: request(endpoint+path,body)
    assert exc.value.code == status
    assert 'error' in json.load(exc.value)

def parse_tool_call(text):
    """Client-side fixture contract. The existing server does not parse tool calls."""
    obj = json.loads(text)
    if not isinstance(obj,dict) or set(obj) != {'name','arguments'}:
        raise ValueError('tool schema')
    if obj['name'] != 'calculator' or not isinstance(obj['arguments'],dict):
        raise ValueError('tool schema')
    if set(obj['arguments']) != {'expression'} or not isinstance(obj['arguments']['expression'],str):
        raise ValueError('argument schema')
    return obj

def test_client_tool_parser_accepts_schema_rejects_text():
    assert parse_tool_call('{"name":"calculator","arguments":{"expression":"2+3"}}')['name'] == 'calculator'
    for text in ('hello','[]','{"name":"other","arguments":{}}','{"name":"calculator","arguments":{}}'):
        with pytest.raises(ValueError): parse_tool_call(text)
