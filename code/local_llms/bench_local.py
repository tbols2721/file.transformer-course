#!/usr/bin/env python3
"""Delivered throughput over SSE. No token counts are inferred from chunks.

Generic mode uses common Chat Completions fields only. Engine modes reproduce
research_notes/file.redux/file.research/compare_local_models.py sampler/cache
settings. A missing usage count is an error, not a guessed benchmark result.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import time
import urllib.request
import uuid

PROMPTS = {
    'explanation': 'Explain how Python dictionaries work, including hash collisions and why lookups are usually fast. Use at least 300 words.',
    'code': 'Write a Python function that merges overlapping integer intervals, with type hints, a docstring, and five example assertions. Explain its complexity afterward.',
    'planning': 'Create a detailed practical plan for organizing a home workshop with limited space, including storage, lighting, workflow, and a weekend schedule. Use at least 300 words.',
}
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def headers():
    h = {'Content-Type': 'application/json'}
    key = os.environ.get('LOCAL_LLM_API_KEY')
    if key:
        h['Authorization'] = 'Bearer ' + key
    return h


def events(response):
    """Read SSE frames, including comments and multiple data lines per event.

    An event is complete only when a blank line follows it. Data still pending when the stream
    ends is dropped, not yielded: the HTML standard, section 9.2.6 "Interpreting an event stream",
    says that at the end of the file "any pending data must be discarded". A stream that is cut
    off in the middle of its last event therefore ends without that event, and `measure` reports
    it as incomplete because it never saw `[DONE]`.
    """
    data = []
    for raw in response:
        line = raw.decode('utf-8').rstrip('\r\n')
        if not line:
            if data:
                yield '\n'.join(data)
                data = []
        elif line.startswith('data:'):
            data.append(line[5:].removeprefix(' '))


def measure(base, body, timeout=60):
    req = urllib.request.Request(base.rstrip('/') + '/chat/completions',
                                 json.dumps(body).encode(), headers())
    start = time.monotonic()
    ttft = None
    done = False
    usage = finish = None
    chunks, raw_events = [], []
    with HTTP.open(req, timeout=timeout) as response:
        for frame in events(response):
            if frame == '[DONE]':
                done = True
                break
            event = json.loads(frame)
            if 'error' in event:
                raise ValueError(event['error'])
            raw_events.append(event)
            usage = event.get('usage') or usage
            for choice in event.get('choices', []):
                delta = choice.get('delta', {})
                if delta.get('reasoning') or delta.get('reasoning_content') or delta.get('tool_calls'):
                    raise ValueError('Text-only speed protocol received reasoning/tools')
                chunk = delta.get('content') or ''
                if chunk and ttft is None:
                    ttft = time.monotonic() - start
                chunks.append(chunk)
                finish = choice.get('finish_reason') or finish
    elapsed = time.monotonic() - start
    if not done or finish not in ('stop', 'length') or ttft is None or not usage:
        raise ValueError('Incomplete stream, empty answer, or missing usage')
    tokens = usage.get('completion_tokens')
    if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens <= 0:
        raise ValueError('Invalid completion token count')
    return dict(ttft_s=ttft, elapsed_s=elapsed, completion_tokens=tokens,
                delivered_tps=tokens / elapsed, finish_reason=finish, usage=usage,
                content=''.join(chunks), events=raw_events)


def payload(model, prompt, tokens, engine):
    body = dict(model=model, messages=[dict(role='user', content=prompt)],
                stream=True, stream_options={'include_usage': True},
                temperature=0, max_tokens=tokens)
    if engine != 'generic':
        body.update(seed=1234, top_p=.8, top_k=20, min_p=0, presence_penalty=1.5,
                    chat_template_kwargs={'enable_thinking': False})
        if engine == 'vllm':
            body.update(cache_salt=uuid.uuid4().hex, repetition_penalty=1)
        else:
            body.update(cache_prompt=False, repeat_penalty=1)
    return body


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url', required=True, help='API base, with or without /v1')
    p.add_argument('--model', help='Otherwise discover first /models entry')
    p.add_argument('--engine', choices=['generic', 'vllm', 'llama'], default='generic')
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--tokens', type=int, default=256)
    p.add_argument('--timeout', type=float, default=60)
    p.add_argument('--require-full-budget', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(argv)
    if min(args.repeats, args.tokens, args.timeout) <= 0:
        p.error('repeats, tokens and timeout must be positive')
    if args.output.exists():
        p.error('refusing to overwrite output')
    base = args.url.rstrip('/')
    if not base.endswith('/v1'):
        base += '/v1'
    model = args.model
    if not model:
        req = urllib.request.Request(base + '/models', headers=headers())
        with HTTP.open(req, timeout=args.timeout) as r:
            model = json.load(r)['data'][0]['id']
    result = dict(model=model, engine=args.engine, prompts=PROMPTS, runs=[],
                  metric='completion_tokens / whole HTTP seconds',
                  cache_condition='uncontrolled' if args.engine == 'generic' else 'fresh',
                  started=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                  arguments={k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents accidental overwrite even if another process races.
    with args.output.open('x') as f:
        json.dump(result, f, indent=2)
    result['warmup'] = measure(base, payload(model, 'Reply exactly READY', 16, args.engine), args.timeout)
    for repeat in range(args.repeats):
        for name, prompt in PROMPTS.items():
            body = payload(model, prompt, args.tokens, args.engine)
            row = dict(repeat=repeat, prompt=name, request=body,
                       **measure(base, body, args.timeout))
            result['runs'].append(row)
            args.output.write_text(json.dumps(result, indent=2) + '\n')
            if args.require_full_budget and row['completion_tokens'] != args.tokens:
                raise ValueError('Early EOS: result preserved, fixed-budget comparison invalid')
            print(json.dumps({k: row[k] for k in ('repeat','prompt','completion_tokens','delivered_tps','ttft_s')}), flush=True)
    rows = result['runs']
    result['overall_delivered_tps'] = sum(r['completion_tokens'] for r in rows) / sum(r['elapsed_s'] for r in rows)
    result['median_ttft_s'] = statistics.median(r['ttft_s'] for r in rows)
    result['summary'] = {name: statistics.median(r['delivered_tps'] for r in rows if r['prompt']==name) for name in PROMPTS}
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('overall_delivered_tps','median_ttft_s','summary')}, indent=2))
    return result


if __name__ == '__main__':
    main()
