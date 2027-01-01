"""Static source checks. Does not import or execute course code."""
import ast
import csv
import fnmatch
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib
from urllib.parse import urlparse

SCOPE = ['PIPELINE.md', '.github/', 'code/*.py', 'interactive/', 'README.md', 'PUBLIC_EDITION.md', 'paper/PDF-REVIEW.json', 'paper/PDF-MANIFEST.tsv', 'paper/README.md', 'courses/README.md']
TEXT_SUFFIXES = {'.py', '.sh', '.bash', '.json', '.ipynb', '.toml', '.yaml',
                 '.yml', '.md', '.txt', '.tsv', '.html', '.js', '.css', '.c', '.h'}
SIGNATURES = {
    'private key': r'-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----',
    'GitHub token': r'(?<![A-Za-z0-9_])(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{60,})',
    'AWS access key ID': r'(?<![A-Z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Z0-9])',
    'Google API key': r'AIza[A-Za-z0-9_-]{35}',
    'Slack token': r'xox[baprs]-[0-9A-Za-z-]{20,}',
    'OpenAI project key': r'(?<![A-Za-z0-9_-])sk-(?:proj-|svcacct-)[A-Za-z0-9_-]{30,}',
}

def secret_types(text):
    return [name for name, regex in SIGNATURES.items() if re.search(regex, text)]

def in_scope(name):
    return any(name.startswith(p) if p.endswith('/') or p == 'file.'
               else (fnmatch.fnmatchcase(name, p) and '/' not in name[len('code/'):])
               if p == 'code/*.py' else name == p for p in SCOPE)

def secure_path(name):
    path = Path(name)
    return not path.is_absolute() and '..' not in path.parts

def tracked():
    return subprocess.check_output(['git', 'ls-files', '-z']).decode().rstrip('\0').split('\0')

def verify_materials(paths):
    if 'MATERIALS.tsv' not in paths or not in_scope('MATERIALS.tsv'):
        return []
    failures = []
    with Path('MATERIALS.tsv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    for row in rows:
        path = row.get('path', '')
        if not secure_path(path) or path not in paths or not re.fullmatch(r'[0-9a-f]{64}', row.get('sha256', '')) or not row.get('bytes', '').isdigit():
            failures.append('MATERIALS.tsv: malformed entry or missing tracked path')
    return failures

def verify_pdf_metadata(paths):
    """Validate declared metadata only; never open or fetch PDF files."""
    manifest = 'paper/PDF-MANIFEST.tsv'
    review = 'paper/PDF-REVIEW.json'
    if not in_scope(manifest):
        return []
    failures = []
    with Path(manifest).open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream, delimiter='\t'))
    by_path = {}
    for row in rows:
        path = row.get('path', '')
        source = urlparse(row.get('source', ''))
        if (not secure_path(path) or path not in paths or path in by_path
                or not path.endswith('.pdf') or source.scheme != 'https'
                or not source.hostname or source.username or source.password
                or not re.fullmatch(r'[0-9a-f]{64}', row.get('sha256', ''))
                or not row.get('size', '').isdigit() or not row.get('pages', '').isdigit()):
            failures.append('PDF-MANIFEST.tsv: malformed metadata, duplicate, or missing path')
        by_path[path] = row
    for row in rows:
        duplicate = row.get('duplicate_of', '')
        if duplicate and (duplicate == row['path'] or duplicate not in by_path
                          or by_path[duplicate]['sha256'] != row['sha256']):
            failures.append('PDF-MANIFEST.tsv: duplicate hash reference inconsistent')
    reviews = json.loads(Path(review).read_text(encoding='utf-8'))
    if not isinstance(reviews, list):
        return failures + ['PDF-REVIEW.json: expected a list']
    seen = set()
    for row in reviews:
        path = row['path']
        match = by_path.get(path, {})
        if (path in seen or not re.fullmatch(r'[0-9a-f]{64}', row.get('source_sha256', ''))
                or match.get('sha256') != row.get('staged_sha256')
                or match.get('source') != row.get('source')
                or match.get('size') != str(row.get('staged_size'))):
            failures.append('PDF-REVIEW.json: inconsistent reviewed hash, size or source')
        seen.add(path)
    return failures


def self_test():
    cases = ['gh'+'p_'+'A'*36, 'AK'+'IA'+'A'*16, '-----BEGIN '+'PRIVATE KEY-----', 'sk-'+'proj-'+'A'*35]
    assert all(secret_types(x) for x in cases)
    assert not secret_types('example placeholder: YOUR_TOKEN')
    assert not secure_path('../outside')
    print('Static checker self-test passed')

def main():
    self_test()
    paths = set(tracked())
    errors = verify_materials(paths) + verify_pdf_metadata(paths)
    checked = 0
    for name in sorted(paths):
        path = Path(name)
        if not in_scope(name) or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        if not secure_path(name) or path.is_symlink():
            errors.append(f'{name}: unsafe path or symlink')
            continue
        try:
            text = path.read_text(encoding='utf-8')
            checked += 1
            for label in secret_types(text):
                errors.append(f'{name}: possible {label} (value withheld)')
            if path.suffix == '.py':
                ast.parse(text, filename=name)
            elif path.suffix in {'.json', '.ipynb'}:
                value = json.loads(text)
                if path.suffix == '.ipynb' and (not isinstance(value, dict) or not isinstance(value.get('cells'), list)):
                    errors.append(f'{name}: malformed notebook structure')
            elif path.suffix == '.toml':
                tomllib.loads(text)
            elif path.suffix in {'.sh', '.bash'}:
                if subprocess.run(['bash', '-n', str(path)], capture_output=True).returncode:
                    errors.append(f'{name}: shell syntax failed')
        except (OSError, UnicodeError, SyntaxError, ValueError) as exc:
            errors.append(f'{name}: {type(exc).__name__}')
    for error in errors:
        print(error, file=sys.stderr)
    print(f'Static checks: {checked} scoped text files, {len(errors)} failures')
    if not checked or errors:
        return 1
    return 0

if __name__ == '__main__':
    sys.exit(main())
