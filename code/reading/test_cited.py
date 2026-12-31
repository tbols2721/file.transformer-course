"""Offline integrity checks for the lesson citation shelf."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SHELF = ROOT / 'paper/10_cited_in_chapters'


def test_manifest_and_citation_paths():
    data = json.loads((SHELF / 'manifest.json').read_text())
    assert data['schema_version'] == 1
    works = data['works']
    assert works
    identifiers = [w['identifier'] for w in works]
    assert len(identifiers) == len(set(identifiers))
    assert len({w['file'] for w in works}) == len(works)
    alias_owners = {}
    for w in works:
        for identifier in set([w['identifier']] + w['aliases']):
            assert identifier not in alias_owners, identifier
            alias_owners[identifier] = w['identifier']
        assert all(k in w for k in ('file', 'title', 'year', 'cited_in'))
        assert w['file'].startswith('paper/')
        assert w['title']
        assert w['year'] is None or isinstance(w['year'], int)
        assert w['cited_in']
        for c in w['cited_in']:
            p = ROOT / c['file']
            assert p.is_file(), c
            assert 1 <= c['line'] <= len(p.read_text().splitlines())


def test_index_covers_manifest():
    index = (SHELF / 'cited_index.md').read_text()
    works = json.loads((SHELF / 'manifest.json').read_text())['works']
    for w in works:
        assert w['identifier'].replace('|', '\\|') in index
        assert Path(w['file']).name in index


def test_list_is_offline_and_complete():
    result = subprocess.run([sys.executable, str(ROOT / 'paper/download_cited.py'), '--list'], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    works = json.loads((SHELF / 'manifest.json').read_text())['works']
    for w in works:
        assert w['identifier'] in result.stdout


def test_extraction_maps_every_hit():
    extraction = json.loads((SHELF / 'extraction.json').read_text())
    identifiers = {w['identifier'] for w in json.loads((SHELF / 'manifest.json').read_text())['works']}
    assert len(extraction['files_scanned']) >= 105
    for h in extraction['hits']:
        assert h['resolved_identifier'] in identifiers
        assert all(k in h for k in ('file', 'line', 'pattern', 'title', 'year', 'pdf', 'confidence'))
