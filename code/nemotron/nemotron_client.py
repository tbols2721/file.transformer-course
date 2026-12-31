"""Dependency-free local chat client; complete SSE streams or explicit errors."""
import argparse
import json
import sys
import time
import urllib.request

class Client:
    def __init__(self, url='http://127.0.0.1:8020', model='nemotron35-lightning'):
        self.url = url.rstrip('/').removesuffix('/v1')
        self.model = model
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def open(self, path, body=None, timeout=120):
        data = None if body is None else json.dumps(body).encode()
        return self.http.open(urllib.request.Request(self.url + path, data=data,
                              headers={'Content-Type': 'application/json'}), timeout=timeout)

    def call(self, path, body=None):
        with self.open(path, body) as response:
            return json.load(response)

    def chat(self, messages, **options):
        return self.call('/v1/chat/completions', self.body(messages, **options))

    def body(self, messages, **options):
        return dict(model=self.model, messages=messages, **{
            'temperature': 0, 'max_tokens': 256,
            'chat_template_kwargs': {'enable_thinking': False}, **options})

    def stream(self, messages, on_text=None, on_reasoning=None, **options):
        body = self.body(messages, stream=True, stream_options={'include_usage': True}, **options)
        start = time.monotonic()
        with self.open('/v1/chat/completions', body) as response:
            return parse_stream(response, start, on_text, on_reasoning)


def parse_stream(lines, start=None, on_text=None, on_reasoning=None):
    start = time.monotonic() if start is None else start
    content = ''; reasoning = ''; finish = None; usage = None; ttft = None; done = False
    for line in lines:
        if isinstance(line, bytes): line = line.decode()
        if not line.startswith('data:'): continue
        data = line[5:].strip()
        if data == '[DONE]': done = True; break
        event = json.loads(data)
        if 'error' in event: raise RuntimeError(event['error'])
        usage = event.get('usage') or usage
        for choice in event.get('choices', []):
            delta = choice.get('delta', {})
            text = delta.get('content') or ''
            thought = delta.get('reasoning_content') or delta.get('reasoning') or ''
            if text and ttft is None: ttft = time.monotonic() - start
            content += text; reasoning += thought
            if on_text and text: on_text(text)
            if on_reasoning and thought: on_reasoning(thought)
            finish = choice.get('finish_reason') or finish
    elapsed = time.monotonic() - start
    if not done or finish is None: raise ValueError('Incomplete SSE stream')
    return dict(content=content, reasoning=reasoning, finish_reason=finish, usage=usage,
                ttft_s=ttft, elapsed_s=elapsed)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('prompt', nargs='*'); p.add_argument('--url', default='http://127.0.0.1:8020')
    p.add_argument('--model', default='nemotron35-lightning'); p.add_argument('--think', action='store_true')
    p.add_argument('--max-tokens', type=int, default=2048)
    a=p.parse_args(); client=Client(a.url,a.model); history=[]
    while True:
        prompt=' '.join(a.prompt) if a.prompt else input('You> ')
        if prompt in ('/quit','/exit'): break
        if prompt == '/clear': history.clear(); continue
        candidate=history+[{'role':'user','content':prompt}]
        r=client.stream(candidate, max_tokens=a.max_tokens, temperature=1, top_p=.95,
            chat_template_kwargs={'enable_thinking':a.think},
            on_text=lambda s:print(s,end='',flush=True),
            on_reasoning=lambda s:print(s,end='',file=sys.stderr,flush=True))
        print()
        if r['finish_reason']=='length': print('[Output limit reached]',file=sys.stderr)
        msg={'role':'assistant','content':r['content']}
        if r['reasoning']: msg['reasoning_content']=r['reasoning']
        history=candidate+[msg]
        if a.prompt: break

if __name__=='__main__':
    try: main()
    except (EOFError,KeyboardInterrupt): print()
