"""Render a strict README template or an existing Markdown file to local HTML."""
import argparse
import html
import json
from pathlib import Path
import re


def render(template: str, values: dict) -> str:
    keys = set(re.findall(r'\{\{([A-Z_]+)\}\}', template))
    if keys != set(values):
        raise ValueError(f'keys must match exactly: {sorted(keys)}')
    return re.sub(r'\{\{([A-Z_]+)\}\}', lambda m: str(values[m[1]]), template)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--values', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    body = args.input.read_text()
    if args.values:
        body = render(body, json.loads(args.values.read_text()))
    if args.out.suffix == '.html':
        import markdown
        body = ('<!doctype html><meta charset="utf-8"><title>' + html.escape(args.input.name)
                + '</title><style>body{max-width:850px;margin:3em auto;font:18px/1.6 sans-serif}'
                + 'pre{overflow:auto;background:#eee;padding:1em}td,th{padding:.4em;border:1px solid #aaa}</style>'
                + markdown.markdown(body, extensions=['fenced_code', 'tables']))
    args.out.write_text(body)

if __name__ == '__main__':
    main()
