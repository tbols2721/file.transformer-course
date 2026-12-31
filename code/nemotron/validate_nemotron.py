#!/usr/bin/env python3
"""Check the Nemotron local API, tools, JSON, reasoning, and long-input recall."""
import argparse
import http.client
import json
import re
from pathlib import Path
import subprocess
import sys
import time
import urllib.error

from nemotron_client import Client

class Helpers:
    def __init__(self, url):
        self.client=Client(url)
        self.BASE=self.client.url
        self.HTTP=self.client.http
    def call(self, path, data=None, timeout=None):
        return self.client.call(path,data)
    def meminfo(self):
        return {line.split(':')[0]: int(line.split()[1])*1024
                for line in Path('/proc/meminfo').read_text().splitlines()
                if line.split(':')[0] in ('MemAvailable','SwapFree')}

def check_single_call(response):
    choice=response['choices'][0]
    if choice['finish_reason'] not in ('stop','tool_calls'):
        raise ValueError('Tool response truncated or incomplete')
    calls=choice['message'].get('tool_calls') or []
    if len(calls)!=1 or calls[0]['function']['name']!='add':
        raise ValueError('Expected exactly one add call')
    args=json.loads(calls[0]['function']['arguments'])
    if set(args)!={'a','b'} or any(type(v) is not int for v in args.values()):
        raise ValueError('Invalid add arguments')
    if sorted(args.values()) != [17,25]: raise ValueError('Wrong operands')
    return calls[0]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--label', default='validation')
    p.add_argument('--url', default='http://127.0.0.1:8020')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--context', type=int, default=32768)
    p.add_argument('--long-tokens', type=int, default=28000)
    p.add_argument('--long-only', action='store_true')
    p.add_argument('--probe-required', action='store_true', help='Include known failing unconstrained required-tool diagnostic')
    args = p.parse_args()
    if args.long_only and args.long_tokens <= 0:
        p.error('--long-only requires a positive --long-tokens value')
    shared=Helpers(args.url)
    folder=args.out
    folder.mkdir(parents=True,exist_ok=True)
    output=folder/(args.label+'.json')
    if output.exists(): raise SystemExit(f'Refusing to overwrite {output}')
    models=shared.call('/v1/models')
    model = models['data'][0]['id']
    assert model == 'nemotron35-lightning', models
    assert models['data'][0]['max_model_len'] == args.context, models
    result = {'models': models, 'tests': [], 'memory_start': shared.meminfo()}
    def save():
        output.write_text(json.dumps(result, indent=2) + '\n')
    def chat(messages, **kw):
        return shared.call('/v1/chat/completions', {'model': model, 'messages': messages,
            'temperature': 0, 'max_tokens': 256, 'chat_template_kwargs': {'enable_thinking': False}, **kw})
    def user(prompt, **kw):
        return chat([{'role': 'user', 'content': prompt}], **kw)
    def exact():
        r = user('Reply with exactly: SPARK_READY', max_tokens=32)
        assert r['choices'][0]['message']['content'].strip() == 'SPARK_READY', r
        return r
    def schema():
        s = {'type': 'object', 'properties': {'result': {'type': 'integer'}}, 'required': ['result'], 'additionalProperties': False}
        r = user('What is 17 plus 25? Return the result as JSON.', response_format={'type': 'json_schema', 'json_schema': {'name': 'sum', 'strict': True, 'schema': s}})
        assert r['choices'][0]['finish_reason'] == 'stop', r
        assert json.loads(r['choices'][0]['message']['content']) == {'result': 42}, r
        return r
    def tool_loop(choice="auto", **options):
        tool = {'type': 'function', 'function': {'name': 'add', 'description': 'Add two integers.',
            'parameters': {'type': 'object', 'properties': {'a': {'type': 'integer'}, 'b': {'type': 'integer'}}, 'required': ['a', 'b'], 'additionalProperties': False}}}
        messages = [{'role': 'user', 'content': 'Use the add tool to add 17 and 25. After the tool returns, tell me the result.'}]
        first = chat(messages, tools=[tool], tool_choice=choice, **options)
        message = first['choices'][0]['message']
        assert first['choices'][0]['finish_reason'] in ['tool_calls', 'stop'], first
        calls = message.get('tool_calls') or []
        assert len(calls) == 1 and calls[0]['function']['name'] == 'add', first
        check_single_call(first)
        second = chat(messages + [message, {'role': 'tool', 'tool_call_id': calls[0]['id'], 'content': '42'}], tools=[tool])
        assert second['choices'][0]['finish_reason'] == 'stop', second
        assert re.search(r'(?<!\d)42(?!\d)', second['choices'][0]['message']['content']), second
        return {'first': first, 'second': second}
    def thinking():
        r = user('A box has 3 rows of 7 marbles. Four are removed. How many remain?', max_tokens=768,
                 chat_template_kwargs={'enable_thinking': True})
        message = r['choices'][0]['message']
        assert re.search(r'(?<!\d)17(?!\d)', message.get('content') or '') and r['choices'][0]['finish_reason'] == 'stop', r
        assert message.get('reasoning') or message.get('reasoning_content'), r
        return r
    def long_input():
        def metrics():
            names = ['vllm:request_prefill_time_seconds_sum', 'vllm:request_decode_time_seconds_sum',
                     'vllm:request_queue_time_seconds_sum']
            with shared.HTTP.open(shared.BASE + '/metrics', timeout=10) as response:
                lines = response.read().decode().splitlines()
            return {name: sum(float(line.rsplit(' ', 1)[1]) for line in lines
                             if line.split('{', 1)[0] == name) for name in names}
        unit = 'Archive entry: ordinary maintenance records contain no access code.\n'
        n = shared.call('/tokenize', {'model': model, 'prompt': unit, 'add_special_tokens': False})['count']
        chunk = unit * ((args.long_tokens - 500) // (3 * n))
        codes = ['COPPER-7391', 'MAPLE-2846', 'ORBIT-5163']
        prompt = ('Read this archive and return the three checkpoint codes in order.\n'
                  + 'Checkpoint ALPHA code: ' + codes[0] + '\n' + chunk
                  + 'Checkpoint BETA code: ' + codes[1] + '\n' + chunk
                  + 'Checkpoint GAMMA code: ' + codes[2] + '\n' + chunk
                  + '\nWhat are the ALPHA, BETA, and GAMMA checkpoint codes? Return only the three codes in order.')
        before = metrics()
        r = user(prompt, max_tokens=128)
        after = metrics()
        text=r['choices'][0]['message']['content']
        assert r['choices'][0]['finish_reason']=='stop', r
        assert all(code in text for code in codes), r
        assert [text.index(code) for code in codes] == sorted(text.index(code) for code in codes), r
        assert args.long_tokens * .9 < r['usage']['prompt_tokens'] < args.context - 128, r
        return {'api_response': r, 'server_metric_deltas': {key: after[key] - before[key] for key in before}}
    tests = [] if args.long_only else [('exact_answer', exact), ('json_schema', schema), ('automatic_tool_round_trip', tool_loop),
        ('named_tool_round_trip', lambda: tool_loop({'type': 'function', 'function': {'name': 'add'}})),
        ('required_single_tool_round_trip', lambda: tool_loop('required', stop=['</tool_call>'], include_stop_str_in_output=True)),
        ('thinking', thinking)]
    if args.probe_required and not args.long_only:
        tests.append(('unconstrained_required_tool', lambda: tool_loop('required')))
    if args.long_tokens:
        tests.append(('long_context_recall', long_input))
    for name, fn in tests:
        start = time.monotonic()
        try:
            row = {'name': name, 'passed': True, 'response': fn()}
        except Exception as e:
            row = {'name': name, 'passed': False, 'error': e.read().decode() if isinstance(e, urllib.error.HTTPError) else str(e)}
        row['elapsed_s'] = time.monotonic() - start
        row['memory_after'] = shared.meminfo()
        result['tests'].append(row)
        save()
        print(json.dumps({k: v for k, v in row.items() if k != 'response'}), flush=True)
    result['memory_end'] = shared.meminfo()
    save()
    if not all(t['passed'] for t in result['tests'] if t['name']!='unconstrained_required_tool'):
        raise SystemExit(1)

if __name__ == '__main__':
    main()
