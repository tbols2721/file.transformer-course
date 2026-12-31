"""Offline contract checks for the courses_c textbook shelf; no downloads or lab execution."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
from urllib.parse import unquote, urlsplit

import pytest

from course_assets import check_targets, refill_hint, require

ROOT = Path(__file__).resolve().parents[2]
SLUGS = (
    'yale_cpsc202 mit_math_for_cs axler_linear_algebra boyd_convex_optimization '
    'blitzstein_probability mackay_information_theory deisenroth_mml prince_udl '
    'murphy_pml hastie_esl islp sutton_barto_rl bishop_deep_learning '
    'jurafsky_martin_slp goodfellow_deep_learning'
).split()
FOLDERS = [ROOT / 'courses' / slug for slug in SLUGS]
ONLINE_ONLY = {'blitzstein_probability', 'bishop_deep_learning', 'goodfellow_deep_learning'}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def ignored_paths(paths):
    result = subprocess.run(
        ['git', 'check-ignore', '--stdin'], cwd=ROOT,
        input=''.join(str(p.relative_to(ROOT)) + '\n' for p in paths),
        text=True, capture_output=True,
    )
    assert result.returncode in (0, 1), result.stderr
    return {ROOT / line for line in result.stdout.splitlines()}


@pytest.mark.parametrize('folder', FOLDERS, ids=SLUGS)
def test_layout_licence_map_and_shell(folder):
    for name in ('README.md', 'MAP.md', 'fetch.sh', 'downloads.json', 'notes/toc.md', 'code/README.md', 'assets/README.md'):
        assert (folder / name).is_file(), name
    readme = (folder / 'README.md').read_text()
    assert '## Licence' in readme and '[from docs]' in readme
    assert '> ' in readme and ('licen' in readme.lower() or 'rights' in readme.lower())
    assert '2026-10-06' in readme and 'Source commit:' in readme
    mapping = (folder / 'MAP.md').read_text()
    for required in ('### 🔬 Do:', '### 📓 Act:', 'Prediction:', 'Metric:', 'Variance source:', 'Falsifier:',
                     'critique_prompt.md', f'work/courses/{folder.name}/log.md',
                     '## Done when', '## Interleaved schedule', 'What the source adds', 'Do / skip'):
        assert required in mapping, required
    subprocess.run(['bash', '-n', str(folder / 'fetch.sh')], check=True)
    assert 'sha256' in (folder / 'fetch.sh').read_text()


@pytest.mark.parametrize('folder', FOLDERS, ids=SLUGS)
def test_markdown_local_links(folder):
    # Check copied Markdown too; ignore literal code blocks and network links.
    broken = []
    for page in folder.rglob('*.md'):
        text = re.sub(r'(?ms)^(`{3,}|~{3,}).*?^\1\s*$', '', page.read_text(errors='replace'))
        targets = re.findall(r'\]\((<[^>]+>|[^\s)]+)(?:\s+"[^"]*")?\)', text)
        targets += re.findall(r'(?m)^\s*\[[^\]]+\]:\s*(\S+)', text)
        for target in targets:
            target = target.strip('<>')
            if target.startswith(('#', '//')) or urlsplit(target).scheme:
                continue
            path = unquote(urlsplit(target).path)
            if not (page.parent / path).exists():
                broken.append((f'{page.relative_to(ROOT)} -> {target}', page.parent / path))
        # Tutorial section anchors authored in MAP must exist as headings.
        if page.name == 'MAP.md':
            for target in targets:
                parts = urlsplit(target)
                if parts.path.startswith('../../tutorial/') and parts.fragment:
                    content = (page.parent / parts.path).read_text()
                    headings = re.findall(r'^#{1,6} (.+)$', content, re.M)
                    anchors = {re.sub(r'[^\w\s-]', '', h.lower()).replace(' ', '-') for h in headings}
                    assert unquote(parts.fragment) in anchors, target
    downloads = [folder / x['path'] for x in json.loads((folder / 'downloads.json').read_text())]
    check_targets(broken, refill_hint(folder), downloads)


@pytest.mark.parametrize('folder', FOLDERS, ids=SLUGS)
def test_manifests_pdfs_and_refill_check(folder):
    downloads = json.loads((folder / 'downloads.json').read_text())
    paths = set()
    absent = []
    for item in downloads:
        rel = Path(item['path'])
        assert not rel.is_absolute() and '..' not in rel.parts
        assert item['path'] not in paths
        paths.add(item['path'])
        assert re.fullmatch('[0-9a-f]{64}', item['sha256'])
        assert item['bytes'] >= 0 and item['url'].startswith(('http://', 'https://'))
        if not item.get('optional'):
            path = folder / rel
            if not path.exists():
                absent.append(path)
                continue
            assert path.stat().st_size == item['bytes'] and digest(path) == item['sha256']
            assert path.read_bytes()[:5] == b'%PDF-'
            assert item['sha256'] in (folder / 'README.md').read_text()
    expected = {folder / x['path'] for x in downloads if not x.get('optional')}
    pdfs = set(folder.joinpath('notes').glob('*.pdf'))
    assert pdfs == expected - set(absent)
    if folder.name not in ONLINE_ONLY:
        assert expected
    else:
        assert not expected
    # The manifest PDFs must be gitignored, whether present or not.
    assert expected <= ignored_paths(sorted(expected)) if expected else True
    if expected:
        metadata = json.loads((folder / 'notes/pdf-metadata.json').read_text())
        assert {folder / x['path'] for x in metadata} == expected
        assert all(x['pages'] > 0 for x in metadata)
    require(absent, f'bash {folder.relative_to(ROOT)}/fetch.sh')
    subprocess.run(['bash', str(folder / 'fetch.sh'), '--check'], check=True, capture_output=True)


@pytest.mark.parametrize('folder', FOLDERS, ids=SLUGS)
def test_code_provenance_notebooks_and_size(folder):
    assert not any(p.name == '.git' for p in folder.rglob('*'))
    manifest = folder / 'source-repository.json'
    if manifest.exists():
        repo = json.loads(manifest.read_text())
        assert re.fullmatch('[0-9a-f]{40}', repo['commit'])
        for item in repo['files']:
            path = folder / item['path']
            if 'excluded' not in item:
                assert path.is_file() and path.stat().st_size <= 2_000_000
                if path.suffix == '.ipynb':
                    assert digest(path) == item['sha256'], 'Original notebook was altered'
                    json.loads(path.read_text())
                    assert path.with_suffix('.py').exists() or path.with_suffix('.jupytext.py').exists()
            if Path(item['path']).parent == Path('code/upstream') and Path(item['path']).name.startswith('LICENSE') and 'excluded' not in item:
                assert (folder / 'LICENSE').read_bytes() == path.read_bytes()
    originals = folder / 'original-code.json'
    if originals.exists():
        for item in json.loads(originals.read_text()):
            assert digest(folder / item['path']) == item['sha256']
    files = [p for p in folder.rglob('*') if p.is_file()]
    ignored = ignored_paths(files)
    # Conservatively count all trackable bytes, including images, against the text limit.
    assert sum(p.stat().st_size for p in files if p not in ignored) <= 25_000_000
