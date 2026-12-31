"""Offline contract checks for the Karpathy shelf; no network or GPU execution."""
from pathlib import Path
import hashlib,json,re,subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'courses/karpathy'
MANIFEST=json.loads((BASE/'manifest.json').read_text())
FOLDERS=[BASE/v['folder'] for v in MANIFEST]
EXPECTED={'VMj-3S1tku0','PaCmpygFfXo','TCH_1BHY58I','P6sfmUTpUmc','q8SA3rM6ckI','t3YJ5hKiMQ0','kCc8FmEb1nY','zduSFxRajkE','l8pRSuU81PU','zjkBMFhNj_g','7xTGNNLPyMI','EWvNQjAaOHw','bZQun8Y4L2A'}

def test_inventory_and_index():
    declared={p.name for p in FOLDERS}
    actual={p.name for p in BASE.iterdir() if p.is_dir() and re.match(r'^\d\d_',p.name)}
    assert declared==actual
    ids=[v['id'] for v in MANIFEST[:13]]
    assert len(ids)==len(set(ids))==13
    assert set(ids)==EXPECTED
    index=(BASE/'README.md').read_text()
    for v in MANIFEST:
        assert f"({v['folder']}/README.md)" in index
        assert v['duration']>0 and v['duration_hms'] in index
        assert v['webpage_url'] in index
    assert 'karpathy_zero_to_hero/README.md' in index
    assert 'attribution remains unverified' in index

@pytest.mark.parametrize('folder',FOLDERS,ids=lambda p:p.name)
def test_folder_contract(folder):
    for name in ['README.md','MAP.md','transcript.md','exercises.md','fetch.sh']:
        assert (folder/name).is_file(),name
    readme=(folder/'README.md').read_text()
    assert 'MIT' in readme and 'licence' in readme.lower()
    assert 'https://www.youtube.com/watch?v=' in readme
    assert 'duration' in readme and 'upload date' in readme
    mapping=(folder/'MAP.md').read_text()
    assert '🔬' in mapping and '📓' in mapping
    assert 'code/research/critique_prompt.md' in mapping
    assert f'work/courses/karpathy/{folder.name[:2]}/log.md' in mapping
    transcript=(folder/'transcript.md').read_text().lower()
    assert 'unavailable in this folder' in transcript or re.search(r'\d\d:\d\d:\d\d',transcript)
    if int(folder.name[:2])<=13:
        text=(folder/'companion.md').read_text()
        assert '> **In this program**' in text
        assert 'not a full transcript' in text
        assert (folder/'evidence/metrics.json').is_file()
    else:
        assert 'Instructor attribution is unverified' in readme
        assert not (folder/'companion.md').exists()
    assert not list(folder.rglob('.git'))
    size=sum(p.stat().st_size for p in folder.rglob('*') if p.is_file() and 'results' not in p.parts and '__pycache__' not in p.parts)
    assert size<=25_000_000
    assert not [p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in {'.mp4','.webm','.mkv'}]

@pytest.mark.parametrize('script',[BASE/'fetch.sh']+[p/'fetch.sh' for p in FOLDERS],ids=lambda p:str(p.relative_to(BASE)))
def test_bash_syntax(script):
    subprocess.run(['bash','-n',str(script)],check=True,capture_output=True)

def test_refill_integrity_offline():
    for asset in json.loads((BASE/'restore.json').read_text()):
        p=BASE/asset['path'];assert p.exists(),str(p)
        assert p.stat().st_size==asset['bytes']<2_000_000
        assert hashlib.sha256(p.read_bytes()).hexdigest()==asset['sha256']
    subprocess.run(['bash',str(BASE/'fetch.sh'),'--verify'],check=True,capture_output=True)

# Authored navigation and preserved source Markdown are both checked for local paths.
# Code fences are excluded: examples need not name an existing reader-created output.
def markdown_links(path):
    text=re.sub(r'(?ms)^(`{3,}|~{3,})[^\n]*\n.*?^\1\s*$','',path.read_text())
    for match in re.finditer(r'!?\[[^\]\n]*\]\((<[^>]+>|[^)\s]+)(?:\s+"[^"]*")?\)',text):
        target=match.group(1).strip('<>')
        if re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*:',target) or target.startswith('#'):continue
        yield target.split('#',1)[0].split('?',1)[0]

def test_local_markdown_links():
    checked=[BASE/'README.md',BASE/'00_course_page.md']
    checked += [p for folder in FOLDERS for p in folder.rglob('*.md') if 'results' not in p.parts]
    missing=[]
    from urllib.parse import unquote
    for path in checked:
        for target in markdown_links(path):
            if target and not (path.parent/unquote(target)).exists():missing.append(f'{path.relative_to(ROOT)} -> {target}')
    assert not missing,'\n'.join(missing)

def test_exercise_statuses_are_not_overclaimed():
    counts=[v['exercise_counts'] for v in MANIFEST[:13]]
    assert sum(c['identified'] for c in counts)==30
    assert sum(c['identified'] for c in counts)==sum(c['solved_run']+c['spark_only']+c['partial_unverified'] for c in counts)
    assert all(not c['spoken_inventory_complete'] for c in counts)
    for v in MANIFEST:
        if v['repos']:
            assert all(re.fullmatch('[0-9a-f]{40}',pin) for pin in v['repos'].values())
