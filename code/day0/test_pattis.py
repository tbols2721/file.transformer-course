"""Offline source-conversion checks; explicit xfails record unavailable source quotas.

Question-level worked documents are checked separately from whole quiz sheets.
Existing companion exercises never substitute for missing source assessments.
"""
from pathlib import Path
from collections import Counter
import hashlib
import json
import os
import re
import subprocess
import sys
from urllib.parse import unquote,urlsplit
import pytest
from course_assets import check_targets, require

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/pattis3'
FAMILIES=[ROOT/'courses'/x for x in ('pattis_uci','thornton_uci')]
RECORDS=[(f,r) for f in FAMILIES for r in json.loads((f/'inventory.json').read_text())]
COURSES=[f/r['slug'] for f,r in RECORDS]
NOTES=json.loads((RUN/'notes_manifest.json').read_text())
MIRROR_REFILL='bash courses/uci_mirror.sh'
PRIVATE='private study copy — no licence stated by the source; do not redistribute'

def test_inventory_and_folder_contract():
    assert len(COURSES)==11
    for folder in COURSES:
        for name in ('README.md','MAP.md','sources.json','fetch.sh','SHA256SUMS'):
            assert (folder/name).is_file()
        directories = ('assets',) if folder == ROOT/'courses/pattis_uci/ics32' else ('notes','code','quizzes','assets')
        for name in directories:
            assert (folder/name).is_dir()
        assert PRIVATE in (folder/'README.md').read_text()
        text=(folder/'MAP.md').read_text()
        for marker in ('🔬 Do','📓 Act','Metric:','Falsifier:','Variance','critique_prompt.md','work/courses/'):
            assert marker in text,(folder,marker)
    for family in FAMILIES:
        listed={r['slug'] for f,r in RECORDS if f==family}
        actual={p.name for p in family.iterdir() if p.is_dir() and not p.name.startswith('.') and p.name not in ('mirror','code','__pycache__')}
        assert actual==listed

@pytest.mark.parametrize('folder',COURSES,ids=lambda p:'/'.join(p.parts[-2:]))
def test_integrity_and_text_budget(folder):
    expected=set();absent=[]
    for line in (folder/'SHA256SUMS').read_text().splitlines():
        digest,relative=line.split('  ',1);target=folder/relative
        assert target.resolve().is_relative_to(folder.resolve())
        expected.add(target)
        if not target.exists():absent.append(target);continue
        assert target.is_file()
        assert hashlib.sha256(target.read_bytes()).hexdigest()==digest,str(target)
    actual={p for p in folder.rglob('*') if p.is_file() and p.name!='SHA256SUMS' and '__pycache__' not in p.parts}
    assert actual==expected-set(absent)
    text_bytes=sum(p.stat().st_size for p in actual if p.suffix.lower() in ('.md','.py','.txt','.json','.sh','.cpp','.h','.html','.css','.csv','.xml'))
    assert text_bytes<=25_000_000
    require(absent,f'bash {folder.relative_to(ROOT)}/fetch.sh (or {MIRROR_REFILL} for mirrored images)')

@pytest.mark.parametrize('folder',FAMILIES+COURSES,ids=lambda p:'/'.join(p.parts[-2:]))
def test_fetch_shell_syntax(folder):
    r=subprocess.run(['bash','-n',str(folder/'fetch.sh')],capture_output=True,text=True)
    assert r.returncode==0,r.stderr

def test_conversion_attribution_and_maps():
    assert len(NOTES)==290
    sources=[]
    for note in NOTES:
        path=ROOT/note['output'];text=path.read_text()
        assert note['url'] in '\n'.join(text.splitlines()[:4])
        assert '[from docs]' in text.splitlines()[0]
        assert PRIVATE in '\n'.join(text.splitlines()[:4])
        folder=ROOT/'courses'/note['family']/note['course']
        assert path.name in (folder/'MAP.md').read_text()
        assert path.name in (folder/'README.md').read_text()
        sources.append(ROOT/note['source'])
    # The raw sources live in the gitignored mirror/ folders.
    require(sources,MIRROR_REFILL)

COVERAGE=json.loads((RUN/'lecture_coverage.json').read_text())
@pytest.mark.parametrize('entry',COVERAGE,ids=lambda x:x['family']+'/'+x['course']+'/'+x['url'].split('/')[-2]+'/'+x['url'].split('/')[-1])
def test_one_converted_note_per_inventoried_lecture(entry):
    if entry['note'] is None:
        assert entry['url']=='https://ics.uci.edu/~pattis/ICS-31/lectures/functionsasresults/index.html'
        pytest.xfail('Inventoried functions-as-results lecture is absent from the supplied local mirror; no network permitted')
    assert (ROOT/entry['note']).is_file()

def test_lecture_coverage_derived_from_prior_inventory():
    """Prevent a shortened manifest from silently dropping inventoried lectures."""
    def normalized(url):
        p=unquote(urlsplit(url).path).rstrip('/')
        return p.removesuffix('/index.html').removesuffix('.html')
    expected=set()
    for family,record in RECORDS:
        for page in json.loads((family/record['slug']/'sources.json').read_text())['pages']:
            entries=list(page.get('notes_links',[]))
            if family.name=='pattis_uci' and record['slug'] in ('ics31','ics33'):
                entries += [x for x in page.get('links',[]) if '/lectures/' in x['url'] and Path(urlsplit(x['url']).path).suffix.lower() in ('','.html','.htm','.txt')]
            expected.update((family.name,record['slug'],normalized(x['url'])) for x in entries)
    actual={(x['family'],x['course'],normalized(x['url'])) for x in COVERAGE}
    assert actual==expected

@pytest.mark.parametrize('family,slug',[
 ('pattis_uci','ics31'),('pattis_uci','ics33'),
 ('thornton_uci','ics32'),('thornton_uci','icsh32'),('thornton_uci','ics33')])
def test_at_least_three_source_worked_documents(family,slug):
    folder=ROOT/'courses'/family/slug/'quizzes'
    files=[p for p in folder.glob('[0-9]*.md') if '## Program addition — worked solution' in p.read_text()]
    assert len(files)>=3
    for p in files:
        text=p.read_text()
        assert '[run here]' in text and 'Captured output:' in text
        assert 'Original URL:' in text or 'Source:' in text
        assert re.search(r'^> ',text,re.M),p

@pytest.mark.parametrize('family,slug',[
 ('pattis_uci','ics31'),('pattis_uci','ics33'),
 ('thornton_uci','ics32'),('thornton_uci','icsh32'),('thornton_uci','ics33')])
def test_three_distinct_source_quiz_or_exercise_sheets(family,slug):
    """Count distinct source sheets, never projects or split questions."""
    sources=set()
    for p in (ROOT/'courses'/family/slug/'quizzes').glob('[0-9]*.md'):
        text=p.read_text()
        if '## Program addition — worked solution' not in text:continue
        source_text,solution=text.split('## Program addition — worked solution',1)
        # Fully solved sheets, not the later GUI exercises or partially verified quiz.
        if '**Solved' not in solution and '**Solved offline' not in solution:continue
        urls=re.findall(r'https://ics\.uci\.edu/[^\s)>]+',source_text)
        for url in urls[:1]:
            if '/Exercises/Set' in url or '/lectures/' in url or re.search(r'ICS33q[1-8]spr22\.pdf',url):
                sources.add(url)
    if (family,slug) in {('thornton_uci','icsh32'),('thornton_uci','ics33')}:
        assert len(sources)<3
        pytest.xfail(f'{family}/{slug}: only {len(sources)} distinct supplied source exercise/quiz sheets; project and companion counts excluded')
    assert len(sources)>=3,sources


def prose_without_code(text):
    output=[];fence=None
    for line in text.splitlines():
        bare=re.sub(r'^(?:>\s*)+','',line)
        match=re.match(r'^\s*(`{3,}|~{3,})',bare)
        if match:
            token=match.group(1)
            if fence is None:fence=token
            elif token[0]==fence[0] and len(token)>=len(fence):fence=None
            continue
        if fence is None:output.append(line)
    return '\n'.join(output)

def test_local_markdown_links():
    failures=[]
    for family in FAMILIES:
        for path in family.rglob('*.md'):
            if 'mirror' in path.parts or 'code' in path.parts:continue
            for match in re.finditer(r'!?\[[^\]\n]*\]\(([^\s)]+)(?:\s+"[^"]*")?\)',prose_without_code(path.read_text())):
                raw=match.group(1).strip('<>');parsed=urlsplit(raw)
                if parsed.scheme or parsed.netloc or not parsed.path:continue
                if not (path.parent/unquote(parsed.path)).resolve().exists():failures.append((f'{path.relative_to(ROOT)} -> {raw}',(path.parent/unquote(parsed.path)).resolve()))
    check_targets(failures,'bash courses/<family>/<course>/fetch.sh (PDFs; see pdf_manifest.json)')

def test_posted_payloads_copied_verbatim_and_archives_unpacked():
    import zipfile
    for family in FAMILIES:
        destinations={}
        for folder in [p for p in family.iterdir() if p.is_dir() and p.name!='mirror']:
            for p in folder.rglob('*'):
                if p.is_file() and p.suffix.lower() in ('.py','.txt','.zip'):
                    destinations.setdefault(hashlib.sha256(p.read_bytes()).hexdigest(),[]).append(p)
        for src in (family/'mirror').rglob('*'):
            if not src.is_file() or src.suffix.lower() not in ('.py','.txt','.zip'):continue
            digest=hashlib.sha256(src.read_bytes()).hexdigest()
            assert digest in destinations,src
            if src.suffix.lower()=='.zip':
                target=next((p for p in destinations[digest] if p.suffix.lower()=='.zip'),None)
                assert target is not None
                with zipfile.ZipFile(src) as archive:
                    members=[m for m in archive.infolist() if not m.is_dir()]
                    # Both converters use the archive stem as extraction folder.
                    for member in members:
                        p=target.with_suffix('')/member.filename
                        assert p.is_file(),p
                        assert p.read_bytes()==archive.read(member),p

def test_pdfs_ignored_hashed_and_restorable():
    absent=[]
    for family in FAMILIES:
        records=json.loads((family/'pdf_manifest.json').read_text())
        actual={p for p in family.rglob('*') if p.is_file() and p.suffix.lower()=='.pdf' and 'mirror' not in p.parts}
        listed={family/r['path'] for r in records}
        absent+=[p for p in listed if not p.exists()]
        assert actual==listed-set(absent)
        for item in records:
            path=family/item['path']
            if path.exists():
                assert path.stat().st_size==item['bytes']
                assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
            result=subprocess.run(['git','check-ignore','--quiet',str(path)],cwd=ROOT)
            assert result.returncode==0,path
            fetch=family/'fetch.sh' if item['path'].startswith('code/') else family/item['path'].split('/')[0]/'fetch.sh'
            assert item['sha256'] in fetch.read_text()
            assert 'source' in item or 'archive' in item
    require(absent,'bash courses/<family>/<course>/fetch.sh for each folder in pdf_manifest.json')

PRACTICE=[f/r['slug'] for f,r in RECORDS if r['mode']=='original-companion']
@pytest.mark.parametrize('folder',PRACTICE,ids=lambda p:'/'.join(p.parts[-2:]))
def test_original_companion_solutions_still_run(folder):
    tests=list((folder/'code').glob('test_*.py'));assert len(tests)==1
    result=subprocess.run([sys.executable,'-B','-m','pytest',str(tests[0]),'-q','-p','no:cacheprovider'],cwd=ROOT,env={**os.environ,'OMP_NUM_THREADS':'4','PYTHONDONTWRITEBYTECODE':'1'},capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr
    assert '3 passed' in result.stdout


def test_pattis_ics32_points_to_thornton():
    pointer = ROOT/'courses/pattis_uci/ics32/README.md'
    assert pointer.is_file()
    text = pointer.read_text()
    assert '../../thornton_uci/ics32/README.md' in text
    assert '404' in text
