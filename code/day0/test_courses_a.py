"""Offline contract checks for the systems/tools course mirrors (CPU only)."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import re
import subprocess
from urllib.parse import unquote, urlsplit

import pytest
from markdown_it import MarkdownIt

from course_assets import check_targets, refill_hint, require

ROOT = Path(__file__).resolve().parents[2]
SLUGS = ('gpu_mode', 'berkeley_cs267', 'mit_6s191', 'fastai_practical_dl', 'karpathy_zero_to_hero')
MD = MarkdownIt('commonmark')


def markdown_links(text):
    def walk(tokens):
        for token in tokens:
            if token.type in ('link_open', 'image'):
                yield token.attrGet('href') or token.attrGet('src')
            if token.children:
                yield from walk(token.children)
    yield from walk(MD.parse(text))


def local_links(path):
    if path.suffix == '.ipynb':
        cells = json.loads(path.read_text())['cells']
        text = '\n'.join(''.join(c['source']) for c in cells if c['cell_type'] == 'markdown')
    else:
        text = path.read_text()
    yield from markdown_links(text)
    # HTML images/anchors embedded in original notebooks are also dependencies.
    yield from re.findall(r'<(?:img|a)\b[^>]*?(?:src|href)=["\']([^"\']+)', text, re.I)


@pytest.mark.parametrize('slug', SLUGS)
def test_layout_licence_and_provenance(slug):
    folder = ROOT / 'courses' / slug
    for name in ('README.md', 'MAP.md', 'fetch.sh', 'notes/toc.md', 'notes/availability.md', 'sources.json', 'downloads.json'):
        assert (folder / name).is_file(), name
    for name in ('notes', 'code', 'assets'):
        assert (folder / name).is_dir()
    readme = (folder / 'README.md').read_text()
    assert '[from docs]' in readme
    assert any(s in readme for s in ('MIT License', 'Apache License', 'GNU GENERAL PUBLIC LICENSE', 'No licence stated; mirrored for private study only — do not redistribute'))
    for source in json.loads((folder / 'sources.json').read_text()):
        assert re.fullmatch('[0-9a-f]{40}', source['commit'])
        assert source['date'] == '2026-10-06'
        assert source['repo'] in readme
        repo = folder / 'code' / source['repo'].split('/')[-1]
        for licence in ('LICENSE', 'LICENSE.md', 'LICENSE.txt', 'COPYING'):
            if (repo / licence).is_file():
                assert (folder / 'LICENSE').is_file()
                assert (folder / 'licenses' / (repo.name + '-' + licence)).read_bytes() == (repo / licence).read_bytes()
    assert not list(folder.rglob('.git'))


@pytest.mark.parametrize('slug', SLUGS)
def test_map_and_fetch_shell(slug):
    folder = ROOT / 'courses' / slug
    text = (folder / 'MAP.md').read_text()
    for marker in ('🔬 Do', '📓 Act', 'Prediction:', 'variance', 'falsifier', 'critique_prompt.md', f'work/courses/{slug}/log.md', '## Schedule', '## Done when', 'What it adds', 'What we add'):
        assert marker in text
    subprocess.run(['bash', '-n', str(folder / 'fetch.sh')], check=True, capture_output=True)


@pytest.mark.parametrize('slug', SLUGS)
def test_all_local_document_links(slug):
    folder = ROOT / 'courses' / slug
    broken = []
    refillable = [folder / item['path'] for item in json.loads((folder / 'downloads.json').read_text())]
    for path in sorted(folder.rglob('*')):
        if path.suffix not in ('.md', '.ipynb') or not path.is_file():
            continue
        for link in local_links(path):
            if not link:
                continue
            parsed = urlsplit(link)
            if parsed.scheme or link.startswith(('#', '//')) or not parsed.path:
                continue
            target = path.parent / unquote(parsed.path)
            if not target.exists():
                broken.append((f'{path.relative_to(folder)} -> {link}', target))
    check_targets(broken, refill_hint(folder), refillable)


@pytest.mark.parametrize('slug', SLUGS)
def test_download_manifest_and_present_pdfs(slug):
    folder = ROOT / 'courses' / slug
    manifest = json.loads((folder / 'downloads.json').read_text())
    paths = set()
    absent = []
    readme = (folder / 'README.md').read_text()
    for item in manifest:
        path = folder / item['path']
        assert path.resolve().is_relative_to(folder.resolve())
        assert item['path'] not in paths
        paths.add(item['path'])
        assert item['url'].startswith('https://')
        assert re.fullmatch('[0-9a-f]{64}', item['sha256'])
        assert item['bytes'] > 0
        assert item['sha256'] in readme
        if item['kind'] == 'pdf':
            if not path.exists():
                absent.append(path)
                continue
            assert path.read_bytes().startswith(b'%PDF')
            assert path.stat().st_size == item['bytes']
            assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256']
    for pdf in folder.rglob('*.pdf'):
        assert str(pdf.relative_to(folder)) in paths
    require(absent, f'bash courses/{slug}/fetch.sh')


@pytest.mark.parametrize('slug', SLUGS)
def test_size_notebooks_and_code(slug):
    folder = ROOT / 'courses' / slug
    # Includes already tracked files and new trackable files; no staging required.
    result = subprocess.run(['git', 'ls-files', '-z', '--cached', '--others', '--exclude-standard', str(folder)], cwd=ROOT, check=True, capture_output=True)
    text_bytes = 0
    for name in set(result.stdout.decode().split('\0')) - {''}:
        path = ROOT / name
        if path.is_symlink():
            assert path.exists()
            continue
        content = path.read_bytes()
        try:
            content.decode('utf-8')
        except UnicodeDecodeError:
            continue
        text_bytes += len(content)
    assert text_bytes <= 25_000_000
    for path in (folder / 'code').rglob('*'):
        if path.is_file() and not path.is_symlink():
            assert path.stat().st_size <= 2_000_000, path
        if path.suffix == '.ipynb':
            notebook = json.loads(path.read_text())
            assert notebook['nbformat'] == 4
            assert path.with_suffix('.py').is_file(), path


def test_micrograd_cpu_forward_backward():
    path = ROOT / 'courses/karpathy_zero_to_hero/code/micrograd/micrograd/engine.py'
    spec = importlib.util.spec_from_file_location('mirrored_micrograd_engine', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    x = module.Value(3.0)
    y = (x * x + 2 * x).relu()
    y.backward()
    assert y.data == 15.0
    assert x.grad == 8.0
