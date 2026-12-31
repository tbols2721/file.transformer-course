"""Offline contract checks for the eight courses_b mirrors (no training/network)."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
from urllib.parse import unquote, urlsplit
import pytest
from course_assets import check_targets, refill_hint, require
ROOT=Path(__file__).resolve().parents[2]
SLUGS=('stanford_cme295','stanford_cs224n','stanford_cs231n','stanford_cs25','stanford_cs229','berkeley_cs285','stanford_cs336','d2l')
@pytest.fixture(params=SLUGS)
def folder(request):return ROOT/'courses'/request.param

def test_contract(folder):
    for name in ('README.md','MAP.md','fetch.sh','sources.json','notes/toc.md','code','assets'):
        assert (folder/name).exists(),name
    readme=(folder/'README.md').read_text()
    assert '[from docs]' in readme and 'licence' in readme.lower()
    assert 'No licence stated; mirrored for private study only — do not redistribute' in readme or 'Creative Commons Attribution-ShareAlike 4.0' in readme
    for needle in ('🔬 Do','📓 Act','variance','Falsifier','Prediction:','critique_prompt.md',f'work/courses/{folder.name}/log.md','Done when','Schedule','What it adds','What we add'):
        assert needle in (folder/'MAP.md').read_text(),needle
    subprocess.run(['bash','-n',str(folder/'fetch.sh')],check=True)
    assert not list(folder.rglob('.git'))

def resources(folder):
    return [folder/r['path'] for r in json.loads((folder/'sources.json').read_text())['resources']]

def test_local_markdown_links(folder):
    failures=[]
    for p in folder.rglob('*.md'):
        text=re.sub(r'```.*?```','',p.read_text(errors='replace'),flags=re.S)
        text=re.sub(r'`[^`]*`','',text)
        # Inline links and images; URL-encoded spaces/parentheses are used in generated documents.
        links=re.findall(r'!?\[[^\]\n]*\]\(([^\n]*?)\)',text)
        links += re.findall(r'^\s*\[[^\]]+\]:\s*(\S+)',text,re.M)
        for link in links:
            link=link.strip().split(' "')[0].strip('<>')
            if not link or link.startswith(('#','http:','https:','mailto:','data:','tel:')):continue
            if re.search(r'\$|\\|\s',link):continue # math notation, not a URL
            target=unquote(urlsplit(link).path)
            if target and not (p.parent/target).exists():failures.append((f'{p.relative_to(folder)} -> {target}',p.parent/target))
    check_targets(failures,refill_hint(folder),resources(folder))

def test_pdf_inventory_and_hashes(folder):
    data=json.loads((folder/'sources.json').read_text())
    resources={r['path']:r for r in data['resources']}
    readme=(folder/'README.md').read_text()
    for p in folder.rglob('*.pdf'):
        key=str(p.relative_to(folder));assert key in resources,key
        r=resources[key]
        assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'],key
        assert p.stat().st_size==r['bytes'] and p.read_bytes().startswith(b'%PDF')
        assert key in readme and r['sha256'] in readme
    for r in resources.values():
        assert re.fullmatch('[0-9a-f]{64}',r['sha256'])
        assert r['url'].startswith(('https://','http://'))
    for r in data['repositories']:
        assert re.fullmatch('[0-9a-f]{40}',r['commit'])
        assert r['depth']==1
    subprocess.run(['bash',str(folder/'fetch.sh'),'--verify'],check=True,capture_output=True)

def test_size_and_snapshot(folder):
    # Eligible for tracking, not added to git: this task must not stage or commit.
    paths=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard','-z','--',str(folder)],cwd=ROOT,text=True).split('\0')
    total=0
    for rel in paths:
        p=ROOT/rel
        if not p.is_file():continue
        b=p.read_bytes()
        if b'\x00' not in b[:8192]:total+=len(b)
    assert total<=25_000_000,(folder.name,total)
    for p in (folder/'code').rglob('*'):
        if p.is_file():assert p.stat().st_size<=2_000_000,p
    assert list((folder/'notes').glob('*.md'))
    for p in (folder/'code').rglob('*.ipynb'):
        assert p.with_suffix('.py').exists() or p.with_name(p.stem+'_notebook.py').exists(),p

def listed_pdfs(folder,pattern):
    """Manifest PDFs matching ``pattern``: present ones count; absent ignored ones skip."""
    listed=[p for p in resources(folder) if p.parent==folder/'notes' and p.match(pattern)]
    absent=[p for p in listed if not p.exists()]
    return listed,absent

def test_required_course_materials():
    base=ROOT/'courses'
    absent=[]
    for slug,pattern,minimum in (('stanford_cme295','*cheatsheet*.pdf',1),('stanford_cs224n','*notes*.pdf',1),
                                 ('stanford_cs229','*main_notes.pdf',1),('berkeley_cs285','lec-*.pdf',20)):
        listed,missing=listed_pdfs(base/slug,pattern)
        assert len(listed)>=minimum,(slug,pattern)
        # Every present PDF matching the pattern is in the manifest (no stray copies).
        assert set((base/slug/'notes').glob(pattern))<=set(listed),(slug,pattern)
        absent+=missing
    assert len(list((base/'stanford_cs231n/notes').glob('*.md'))) > 10
    assert len(list((base/'stanford_cs336/code').glob('assignment*'))) == 5
    assert (base/'d2l/notes/chapter_attention-mechanisms-and-transformers/transformer.md').exists()
    for p in (base/'d2l/notes').rglob('*.md'):
        s=p.read_text()
        assert not re.search(r'^\s*(?:# )?%%tab ',s,re.M) and ':begin_tab:' not in s
        assert not re.search(r'^(?:from|import) (?:mxnet|tensorflow|jax)\b',s,re.M)
    require(absent,'bash courses/<slug>/fetch.sh for stanford_cme295, stanford_cs224n, stanford_cs229, berkeley_cs285')
