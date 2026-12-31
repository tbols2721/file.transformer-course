"""Offline integrity checks for the curated course and book shelf."""
from __future__ import annotations
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'paper/11_courses_and_books/manifest.json'
GUIDE = ROOT / 'tutorial/00_outside_courses_and_books.md'


def entries():
    data = json.loads(MANIFEST.read_text())
    assert data['schema_version'] == 1
    assert isinstance(data['entries'], list) and data['entries']
    return data['entries']


def test_manifest_fields_and_unique_asset_names():
    required = {'slug', 'title', 'authors_institution', 'kind', 'url', 'pdf_url',
                'licence_note', 'year_edition', 'pages', 'maps_to', 'pdfs',
                'recommended_parts', 'skip', 'effort_hours', 'source_status'}
    slugs, assets = set(), set()
    for entry in entries():
        assert required <= entry.keys(), entry.get('slug')
        assert entry['kind'] in {'course', 'lecture notes', 'textbook', 'video series'}
        assert entry['slug'] not in slugs
        slugs.add(entry['slug'])
        for field in ('title', 'authors_institution', 'licence_note', 'year_edition'):
            assert isinstance(entry[field], str) and entry[field].strip()
        assert urlsplit(entry['url']).scheme in {'http', 'https'}
        assert entry['effort_hours'] >= 0
        assert entry['maps_to']
        if entry['pdf_url'] is not None:
            assert re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', entry['slug'])
            assert entry['pdfs']
            assert entry['pdf_url'] == entry['pdfs'][0]['url']
        else:
            assert entry['pdfs'] == []
            assert entry['pages'] is None
        for asset in entry['pdfs']:
            assert re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', asset['slug'])
            assert asset['slug'] not in assets
            assets.add(asset['slug'])
            assert urlsplit(asset['url']).scheme in {'http', 'https'}
            if asset['pages'] is not None:
                assert isinstance(asset['pages'], int) and asset['pages'] > 0
                assert re.fullmatch(r'[a-f0-9]{64}', asset['sha256'])
            if asset.get('scan_sha256'):
                assert asset['scan_sha256'] == asset['sha256']
                assert asset['inspected_title'] and asset['inspection_note']
        if entry['pages'] is not None:
            assert entry['pages'] == sum(a['pages'] for a in entry['pdfs'])


def test_every_mapping_resolves_inside_tutorial():
    tutorial = (ROOT / 'tutorial').resolve()
    for entry in entries():
        for mapping in entry['maps_to']:
            assert {'chapter', 'section', 'take', 'effort_hours'} <= mapping.keys()
            target = (tutorial / mapping['chapter']).resolve()
            assert target.parent == tutorial
            assert target.suffix == '.md' and target.is_file(), target
            assert mapping['section'].strip() and mapping['take'].strip()
            assert isinstance(mapping['effort_hours'], (int, float))
            assert mapping['effort_hours'] >= 0


def test_guide_links_every_entry_and_asset():
    guide = GUIDE.read_text()
    for entry in entries():
        assert f'id="{entry["slug"]}"' in guide
        assert f']({entry["url"]})' in guide
        for asset in entry['pdfs']:
            assert f'../paper/11_courses_and_books/{asset["slug"]}.pdf' in guide
            if asset['sha256']:
                assert asset['sha256'] in guide
        for mapping in entry['maps_to']:
            assert f']({mapping["chapter"]})' in guide


def test_guide_contract():
    guide = GUIDE.read_text()
    for number in range(1, 10):
        section = re.search(rf'^## C\.{number} .+\n\n(.+)', guide, re.M)
        assert section and section[1].startswith('> **Mental model:**')
    assert '🔬 Do' in guide and '📓 Act' in guide
    assert guide.rstrip().endswith('Next: [Start here →](00_START_HERE.md)')
    for stale in ('the owner', 'this assignment', 'executor'):
        assert stale not in guide.lower()


def test_downloader_list_runs_offline_from_another_directory(tmp_path):
    env = dict(os.environ, OMP_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1',
               HTTP_PROXY='http://127.0.0.1:9', HTTPS_PROXY='http://127.0.0.1:9')
    before = MANIFEST.read_bytes()
    result = subprocess.run([sys.executable, str(ROOT / 'paper/download_courses.py'), '--list'],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    for entry in entries():
        assert f'{entry["slug"]}: {entry["title"]}' in result.stdout
    assert MANIFEST.read_bytes() == before
