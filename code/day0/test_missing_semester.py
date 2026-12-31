"""CPU/offline contract for the self-contained 2020 and 2026 Missing Semester course."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from course_assets import check_targets, require, skip_if_output_names_absent

ROOT=Path(__file__).resolve().parents[2]
COURSE=ROOT/'courses/missing_semester'
REFILL='bash courses/missing_semester/fetch.sh'
BUNDLE=COURSE/'assets/course-history.bundle'   # gitignored; fetch.sh rebuilds it


def skip_if_bundle_absent(p):
    """A replay that failed only because the ignored history bundle is absent is a skip."""
    if p.returncode!=0:
        skip_if_output_names_absent(p.stdout+p.stderr,[BUNDLE],REFILL)
MANIFEST=json.loads((COURSE/'provenance/manifest.json').read_text())
LECTURES=MANIFEST['lectures']
DRILLS=json.loads((COURSE/'drills/drills.json').read_text())
RUNS=json.loads((COURSE/'provenance/solution-runs.json').read_text())


def rendered_source(text):
    text=re.sub(r'\A---\n.*?\n---\n','',text,flags=re.S)
    return re.sub(r'[ \t]*{% comment %}.*?{% endcomment %}[^\S\n]*','',text,flags=re.S)


def rewrite_lecture_links(text):
    slugs=[x['slug'] for x in LECTURES]
    def sub(m):
        url=m[1].replace('{{ site.baseurl }}','')
        if url.startswith('/static/') or url.startswith('/2020/files/'):
            url='../assets/'+url.lstrip('/')
        elif url.startswith('/2020/'):
            a=url[len('/2020/'):];slug=a.split('/')[0].split('#')[0]
            anchor='#'+a.split('#',1)[1] if '#' in a else ''
            url=f'{slugs.index(slug)+1:02}_{slug}.md'+anchor if slug in slugs else '../README.md'
        elif url.startswith('/2019/'):
            url='../2019/'+url[len('/2019/'):].strip('/')+'.md'
        return ']('+url+')'
    return re.sub(r'\]\(([^\n]*?)\)',sub,text)


@pytest.mark.parametrize('lecture',LECTURES,ids=lambda x:x['name'])
def test_lecture_source_preserved(lecture):
    src=(COURSE/f"provenance/2020/{lecture['slug']}.md").read_text()
    actual=(COURSE/f"lectures/{lecture['name']}.md").read_text()
    expected=rewrite_lecture_links(rendered_source(src))
    assert expected in actual
    assert '**In this program**' in actual
    assert 'CC BY-NC-SA 4.0' in actual
    assert '{{ site.baseurl }}' not in actual
    assert '{% ' not in actual
    # Every visible fenced code block must survive byte-for-byte.
    assert re.findall(r'^\s*```.*?^\s*```',rendered_source(src),re.M|re.S)==re.findall(r'^\s*```.*?^\s*```',expected,re.M|re.S)
    page=(COURSE/f"exercises/{lecture['name']}.md").read_text()
    assert len(re.findall(r'^## Exercise \d+',page,re.M))==len(lecture['exercises'])
    if not lecture['exercises']:assert 'no exercise section' in page
    for e in lecture['exercises']:
        assert RUNS[e['id']]['returncode']==0
        assert e['explanation'] in page
        assert RUNS[e['id']]['stdout'] in page
        assert (COURSE/f"solutions/{lecture['name']}/{e['id']}.sh").is_file()


def prose(text):
    """Discard Markdown code examples (including quoted fences) before link scan."""
    lines=[];fence=False
    for line in text.splitlines():
        line=re.sub(r'^> ?', '',line)
        if re.match(r'^\s*(`{3,}|~{3,})',line):fence=not fence;continue
        if not fence:lines.append(line)
    return re.sub(r'`[^`\n]*`','', '\n'.join(lines))


def anchors(text):
    found=set(re.findall(r'<a\s+id=["\']([^"\']+)',text))
    for line in text.splitlines():
        m=re.match(r'^#{1,6}\s+(.+)',line)
        if m:
            value=re.sub(r'[^\w\- ]','',m[1].lower()).replace(' ','-')
            found.add(value)
    return found


# Exact historical sources and third-party source/docs preserve their original
# links. Converted reader pages and authored solution docs must resolve locally.
PAGES=[COURSE/'README.md',COURSE/'MAP.md',COURSE/'assets/README.md',COURSE/'2019/README.md',COURSE/'drills/README.md',*sorted((COURSE/'lectures').glob('*.md')),*sorted((COURSE/'exercises').glob('*.md')),*sorted((COURSE/'solutions').rglob('*.md'))]


@pytest.mark.parametrize('path',PAGES,ids=lambda p:str(p.relative_to(COURSE)))
def test_local_links(path):
    text=prose(path.read_text())
    urls=re.findall(r'\]\(([^\s)]*)\)',text)
    urls+=re.findall(r'(?:href|src)=["\']([^"\']+)',text)
    absent=[]
    for url in urls:
        if re.match(r'^[a-zA-Z][\w+.-]*:',url):continue
        target,_,fragment=url.partition('#')
        assert not target.startswith('/'),f'{path}: nonlocal site-root link {url}'
        dest=(path.parent/target).resolve() if target else path
        if not dest.exists():
            absent.append((f'{path}: missing {url}',dest));continue
        if fragment and dest.suffix=='.md':
            assert fragment in anchors(dest.read_text()),f'{path}: missing anchor {url}'
    check_targets(absent,REFILL)


def test_original_exercise_inventory():
    assert len(LECTURES)==11
    assert [len(l['exercises']) for l in LECTURES]==[11,5,8,6,18,7,9,5,4,0,0]
    for l in LECTURES:
        text=rendered_source((COURSE/f"provenance/2020/{l['slug']}.md").read_text())
        for e in l['exercises']:
            assert e['quote'] in text
            assert e['status'] in {'solved','limited','spark-only'}
            if e['status']=='limited':assert e['limitation']


def assert_asset_hash(path, digest):
    """Only regenerated history bundles may differ from the byte manifest."""
    if hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return
    assert path.name == 'course-history.bundle', path
    result = subprocess.run(['git', 'bundle', 'verify', str(path)], cwd=ROOT,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    heads = subprocess.run(['git', 'bundle', 'list-heads', str(path)],
                           check=True, capture_output=True, text=True)
    assert '80fd81cff24ea9b69b85f8efcd4c2c220eedc2fb' in {
        line.split()[0] for line in heads.stdout.splitlines()
    }, path


def test_licence_assets_and_attribution():
    readme=(COURSE/'README.md').read_text()
    assert MANIFEST['commit'] in readme
    assert 'CC BY-NC-SA 4.0' in (COURSE/'LICENSE').read_text()
    assert all(name in readme for name in ['Anish Athalye','Jon Gjengset','Jose Javier Gonzalez Ortiz'])
    absent=[]
    for path,digest in json.loads((COURSE/'provenance/assets-sha256.json').read_text()).items():
        if not (COURSE/path).exists():
            absent.append(COURSE/path);continue
        assert_asset_hash(COURSE/path, digest)
    require(absent,REFILL)


def test_every_drill_has_answer_and_check():
    assert [d['id'] for d in DRILLS]==list(range(1,46))
    assert sum(d['automated'] for d in DRILLS)==39
    for d in DRILLS:
        assert d['answer'].strip() and d['task'].strip()
        assert ('stdout' if d['automated'] else 'manual') in d['check']


def test_automated_reference_answers():
    p=subprocess.run(['bash',str(COURSE/'drills/drill.sh'),'--check'],capture_output=True,text=True,timeout=90,env={**os.environ,'OMP_NUM_THREADS':'4','PYTHONDONTWRITEBYTECODE':'1'})
    skip_if_bundle_absent(p)
    assert p.returncode==0,p.stdout+p.stderr
    assert p.stdout.count('PASS ')==39


@pytest.mark.parametrize('drill',[d for d in DRILLS if d['automated']],ids=lambda d:str(d['id']))
def test_empty_answer_is_rejected(drill,tmp_path):
    answer=tmp_path/'wrong.sh';answer.write_text('exit 0\n')
    p=subprocess.run(['bash',str(COURSE/'drills/drill.sh'),str(drill['id']),'--check',str(answer)],capture_output=True,text=True,timeout=30)
    if p.returncode!=1:skip_if_bundle_absent(p)
    assert p.returncode==1,p.stdout+p.stderr


def test_manual_is_not_an_automatic_pass():
    p=subprocess.run(['bash',str(COURSE/'drills/drill.sh'),'11','--check'],capture_output=True,text=True)
    assert p.returncode==2
    assert 'MANUAL' in p.stdout


@pytest.mark.parametrize('exercise',[e for l in LECTURES for e in l['exercises']],ids=lambda e:e['id'])
def test_solution_replays(exercise):
    p=subprocess.run(['bash',str(COURSE/'solutions/run.sh'),exercise['id']],capture_output=True,text=True,timeout=40,env={**os.environ,'OMP_NUM_THREADS':'4','PYTHONDONTWRITEBYTECODE':'1'})
    skip_if_bundle_absent(p)
    assert p.returncode==0,p.stdout+p.stderr


# 2026 extends the historical package without changing its 2020 source contract.
NEW=COURSE/'2026'
MANIFEST2026=json.loads((NEW/'provenance/manifest.json').read_text())
LECTURES2026=MANIFEST2026['lectures']
_spec=importlib.util.spec_from_file_location('missing2026_convert',NEW/'provenance/convert.py')
CONVERTER2026=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CONVERTER2026)


def source_exercises_2026(text):
    """Top-level source items, preserving nested questions and code examples."""
    section=re.split(r'^# Exercises[^\n]*\n',text,flags=re.M)[1]
    starts=list(re.finditer(r'^1\. ',section,re.M))
    result=[]
    for i,start in enumerate(starts):
        end=starts[i+1].start() if i+1<len(starts) else len(section)
        result.append(re.split(r'\n#{1,6} ',section[start.start():end])[0].rstrip())
    return result


@pytest.mark.parametrize('lecture',LECTURES2026,ids=lambda x:'2026-'+x['name'])
def test_2026_source_and_exercises(lecture):
    source=(NEW/f"provenance/source/{lecture['slug']}.md").read_text()
    rendered=CONVERTER2026.rendered(source)
    expected=CONVERTER2026.convert(source)
    actual=(NEW/f"lectures/{lecture['name']}.md").read_text()
    assert expected in actual
    assert '**In this program**' in actual
    assert 'CC BY-NC-SA 4.0' in actual and '[from docs]' in actual
    assert not re.search(r'{%-?|{{\s*site\.',actual)
    assert re.findall(r'^\s*```.*?^\s*```',rendered,re.M|re.S)==re.findall(r'^\s*```.*?^\s*```',expected,re.M|re.S)
    page=(NEW/f"exercises/{lecture['name']}.md").read_text()
    assert 'CC BY-NC-SA 4.0' in page and 'Program additions' in page
    originals=source_exercises_2026(rendered)
    assert len(originals)==len(lecture['exercises'])
    assert len(re.findall(r'^## Exercise \d+',page,re.M))==len(originals)
    unquoted='\n'.join(re.sub(r'^> ?', '',line) for line in page.splitlines())
    for original,e in zip(originals,lecture['exercises']):
        assert original==e['quote']
        converted=CONVERTER2026.exercise_quote(original,lecture['name'])
        # Quote blank lines may carry an extra space; preserve all nonblank prose/code.
        assert '\n'.join(line.rstrip() for line in converted.splitlines()) in '\n'.join(line.rstrip() for line in unquoted.splitlines())
        assert e['status'] in {'solved','limited','spark-only'}
        if e['status']=='limited':assert e['limitation'] and e['limitation'] in page
        assert (NEW/e['script']).is_file()
        assert e['returncode']==0
        assert e['stdout'].rstrip() in page
        if e['stderr'].strip():assert e['stderr'].rstrip() in page
        assert '[run here]' in page


NEW_PAGES=[NEW/'CHANGES.md',NEW/'about.md',NEW/'assets/README.md',NEW/'assets/exercise-data/README.md',NEW/'assets/group3/README.md',NEW/'assets/group3/STACKOVERFLOW-ATTRIBUTION.md',*sorted((NEW/'lectures').glob('*.md')),*sorted((NEW/'exercises').glob('*.md')),*sorted((NEW/'solutions').rglob('*.md'))]


@pytest.mark.parametrize('path',NEW_PAGES,ids=lambda p:str(p.relative_to(COURSE)))
def test_2026_local_links(path):
    test_local_links(path)
    # Reference-style links need checking as well as inline Markdown and HTML.
    for url in re.findall(r'^\[[^]]+\]:\s*(\S+)',prose(path.read_text()),re.M):
        if re.match(r'^[a-zA-Z][\w+.-]*:',url):continue
        target,_,fragment=url.partition('#')
        dest=(path.parent/target).resolve() if target else path
        assert dest.exists(),f'{path}: missing reference {url}'
        if fragment and dest.suffix=='.md':assert fragment in anchors(dest.read_text())


def test_2026_inventory_attribution_and_comparison():
    assert [len(l['exercises']) for l in LECTURES2026]==[18,24,4,10,8,6,6,7,6]
    assert set(CONVERTER2026.SLUGS)=={l['slug'] for l in LECTURES2026}
    assert {p.stem for p in (NEW/'provenance/source').glob('*.md')}==set(CONVERTER2026.SLUGS)|{'index'}
    changes=(NEW/'CHANGES.md').read_text()
    for l in [*LECTURES,*LECTURES2026]:assert l['name'] in changes
    readme=(COURSE/'README.md').read_text()
    assert MANIFEST2026['commit'] in readme
    assert '2026' in readme and 'CC BY-NC-SA 4.0' in readme
    assert (NEW/'provenance/license.md').read_bytes()==(COURSE/'LICENSE').read_bytes()
    for name in MANIFEST2026['lecturers']:assert name in readme
    asset_hashes=json.loads((NEW/'provenance/assets-sha256.json').read_text())
    absent=[NEW/path for path in asset_hashes if not (NEW/path).exists()]
    assert set(asset_hashes)-{str(p.relative_to(NEW)) for p in absent}=={str(p.relative_to(NEW)) for p in (NEW/'assets').rglob('*') if p.is_file()}
    for path,digest in asset_hashes.items():
        if (NEW/path).exists():assert_asset_hash(NEW/path, digest)
    stats=json.loads((NEW/'provenance/diff-stats.json').read_text())
    assert {x['baseline'] for x in stats if x['baseline']}=={l['name'] for l in LECTURES}
    assert {x['destination'] for x in stats if x['destination']}=={l['name'] for l in LECTURES2026}
    for row in stats:
        path=NEW/'provenance/diffs'/f"{row['baseline'] or 'new'}__{row['destination'] or 'removed'}.diff"
        patch=path.read_text().splitlines()
        assert row['removed_lines']==sum(s.startswith('-') and not s.startswith('---') for s in patch)
        assert row['added_lines']==sum(s.startswith('+') and not s.startswith('+++') for s in patch)
    require(absent,REFILL)


@pytest.mark.parametrize('exercise',[e for l in LECTURES2026 for e in l['exercises']],ids=lambda e:'2026-'+e['id'])
def test_2026_solution_replays(exercise):
    script=NEW/exercise['script']
    command=[sys.executable if script.suffix=='.py' else 'bash',str(script)]
    p=subprocess.run(command,capture_output=True,text=True,timeout=60,env={**os.environ,'OMP_NUM_THREADS':'4','PYTHONDONTWRITEBYTECODE':'1'})
    skip_if_bundle_absent(p)
    assert p.returncode==0,p.stdout+p.stderr
