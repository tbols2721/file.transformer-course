#!/usr/bin/env python3
"""Small standard-library Chat Completions client; URL ends in /v1."""
import argparse
import json
import os
import urllib.request

def content(response):
    """Extract an answer; preserve the response separately for tools and usage."""
    if 'error' in response:
        raise ValueError(response['error'])
    return response['choices'][0]['message'].get('content') or ''


def chat(base, model, prompt, max_tokens=128):
    body = dict(model=model, messages=[dict(role='user', content=prompt)],
                max_tokens=max_tokens, temperature=0)
    headers = {'Content-Type': 'application/json'}
    if os.environ.get('LOCAL_LLM_API_KEY'):
        headers['Authorization'] = 'Bearer ' + os.environ['LOCAL_LLM_API_KEY']
    request = urllib.request.Request(base.rstrip('/') + '/chat/completions',
                                     json.dumps(body).encode(), headers)
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=60) as r:
        return json.load(r)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url', default='http://127.0.0.1:8019/v1'); p.add_argument('--model', required=True)
    p.add_argument('prompt'); args = p.parse_args(); print(content(chat(args.url, args.model, args.prompt)))
