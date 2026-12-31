"""Snapshot public GitHub issue lists with curl, without credentials."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import urllib.parse

QUERIES = [
    ('pytorch', 'pytorch/pytorch', 'good first issue'),
    ('vllm', 'vllm-project/vllm', 'good first issue'),
    ('transformers', 'huggingface/transformers', 'Good First Issue'),
    ('llama', 'ggml-org/llama.cpp', 'good first issue'),
    ('triton', 'triton-lang/triton', 'good first issue'),
    ('transformers_fallback', 'huggingface/transformers', 'contributions-welcome'),
    ('triton_fallback', 'triton-lang/triton', 'help wanted'),
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name, repo, label in QUERIES:
        url = f'https://api.github.com/repos/{repo}/issues?' + urllib.parse.urlencode(
            {'state': 'open', 'labels': label, 'per_page': 100})
        raw = subprocess.check_output(['curl', '--fail', '--silent', '--show-error',
                                       '--max-time', '60', url], text=True)
        data = json.loads(raw)
        issues = [item for item in data if 'pull_request' not in item]
        record = {'url': url, 'fetched_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  'label': label, 'first_page_only': True, 'items': issues}
        (a.out / f'{name}.json').write_text(json.dumps(record, indent=2) + '\n')
        print(f'{repo}: label={label!r}, open issues on first page={len(issues)}')


if __name__ == '__main__':
    main()
