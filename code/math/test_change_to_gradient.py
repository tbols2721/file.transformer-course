"""Independent rational fixtures and actual temporary-portfolio reader checks."""
from fractions import Fraction as F
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import pytest
ROOT=Path(__file__).resolve().parents[2]
BOOK=ROOT/'tutorial/00_math_foundations_3a_change_to_gradient.md'
SCRIPT=ROOT/'code/math/change_to_gradient.py'
PRESERVATION=json.loads((ROOT/'code/math/fixtures/change_to_gradient_preservation.json').read_text())['files']
# Independently enumerated exact numbers, including transfer-example outputs.
FIXTURES={
 'values':[2,7,5,13], 'changes':[3,6,-3,-6], 'rate':[2,2], 'slope':[2,2,5,7],
 'nearby':[F(1,2),F(13,2),F(1,4),F(25,4),F(-1,4),F(23,4)],
 'limit':[F(1,200)], 'derivative':[3,F(25,4),3,6],
 'prediction':[F(3,2),F(21,2),F(169,16),F(1,16)],
 'corner':[F(1,4),1,0,F(-1,4),-1,0], 'partials':[7,F(41,10),3],
 'gradient':[F(-1,5),F(-19,100),F(681,100),F(1,100)],
 'descent':[3,4,F(25,2),F(1,4),F(9,4),3,F(225,32),3,-6,-8,50],
}

def reader():
    spec=importlib.util.spec_from_file_location('bridge_reader',ROOT/'code/research/lesson.py')
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj

@pytest.mark.parametrize('unit',FIXTURES)
def test_published_output_and_independent_exact_fixture(unit):
    r=reader()
    blocks=[b for s in r.split_sections(BOOK.read_text()) for b in r.run_blocks(s.text)]
    block=next(b for b in blocks if b.command.strip().endswith('--unit '+unit))
    run=subprocess.run([sys.executable,'-B',str(SCRIPT),'--unit',unit],text=True,capture_output=True,check=True)
    assert run.stderr=='' and run.stdout==block.expected
    # No numbers parsed from the chapter or golden transcript to generate these fixtures.
    actual=[F(n) for n in re.findall(r'(?<![A-Za-z])[-+]?\d+(?:/\d+|\.\d+)?',run.stdout)]
    assert actual==FIXTURES[unit]
    assert json.loads((ROOT/'runs/change_to_gradient_20261008/examples.json').read_text())[unit]==run.stdout

@pytest.mark.parametrize('a,h',[ (F(3),F(1,2)),(F(3),F(1,4)),(F(3),F(-1,4)),(F(-2),F(1,10)),(F(0),F(-2,7)) ])
def test_square_identity_for_changed_inputs(a,h):
    assert ((a+h)**2-a*a)/h==2*a+h
    assert (a+h)**2-(a*a+2*a*h)==h*h

@pytest.mark.parametrize('h,k',[(F(1,10),F(-1,5)),(F(-1,10),F(1,5)),(F(0),F(1,7)),(F(-3,5),F(2,3))])
def test_joint_remainder_without_assuming_partials(h,k):
    actual=(2+h)**2+3*(1+k)-7
    assert actual-(4*h+3*k)==h*h
    # Squared inequality equivalent to remainder/Euclidean length <= length.
    assert h*h<=h*h+k*k

@pytest.mark.parametrize('eta', [F(-1),F(0),F(1,4),F(1,2),F(2),F(3)])
def test_loss_identity_and_threshold(eta):
    x,y=F(3),F(4);old=(x*x+y*y)/2
    nx,ny=x-eta*x,y-eta*y
    new=(nx*nx+ny*ny)/2
    assert new==(1-eta)**2*old
    assert (new<old)==(0<eta<2)

def test_corner_zero_gradient_and_held_fixed_counterexamples():
    for h in [F(1,8),F(-1,8),F(1,1000),F(-1,1000)]:
        assert abs(h)/h==(1 if h>0 else -1)
        assert (abs(h)-abs(-h))/(2*h)==0
    assert -(F(1,10)**2+F(0)**2)/2<0  # -L at origin has a maximum, despite zero gradient.
    q=lambda x,y: x*y/(x*x+y*y) if x or y else F(0)
    assert q(F(1,10),0)==q(0,F(1,10))==0
    assert q(F(1,10),F(1,10))==F(1,2)

def test_each_unit_contract():
    sections=re.split(r'^## B\.\d+ ',BOOK.read_text(),flags=re.M)[1:]
    assert len(sections)==12
    for s in sections:
        s=s.split('## 📓')[0]
        for label in ['Goal.','Prerequisites.','Worked calculation.','Boundary case.','Runnable check.','Changed-input exercise.','Ready for the next step?','Next step.']:
            assert '**'+label+'**' in s
            assert s.split('**'+label+'**', 1)[1].split('\n**', 1)[0].strip(), label
        assert 'We say' in s and '<details><summary>Explained solution' in s

def assert_navigation_preserved(r,baseline,text):
    sections=r.split_sections(text)
    assert [s.title for s in sections]==baseline['titles'], 'heading order or spelling changed'
    assert re.findall(r'<a id="([^\"]+)"',text)==baseline['anchors'], 'explicit anchors changed'
    return sections


def assert_conservative_revisit(r,baseline,sections):
    previous=baseline['section_manifest']
    current=[r.section_identity(s) for s in sections]
    assert len(previous)==len(current)
    assert len(set(previous))==len(previous) and len(set(current))==len(current)
    changed=[i for i,(old,new) in enumerate(zip(previous,current)) if old!=new]
    unchanged=[i for i,(old,new) in enumerate(zip(previous,current)) if old==new]
    assert changed, 'the reviewed bridge entry links must require a revisit'
    assert unchanged, 'unchanged historical read coverage must remain meaningful'
    # This is a real saved version-2 manifest, not guessed text or a new manifest.
    # Check every cursor, including unchanged content, and retain the prior record.
    for index in range(len(previous)):
        state={'version':2,'section_manifest':list(previous),'section':index,
               'read':list(range(len(previous))),'runs':[],'check':None}
        message=r.reconcile_progress(state,sections)
        assert state['section']==(0 if index in changed else index), 'cursor mapping changed'
        assert state['read']==unchanged, 'read coverage must exclude edited content and retain unchanged content'
        assert state['section_manifest']==current
        snapshot=state['revision_history'][-1]
        assert snapshot['section']==index and snapshot['read']==list(range(len(previous)))
        assert snapshot['section_manifest']==previous
        if index in changed:
            assert 'no historical identity was guessed' in message
        else:
            assert 'matched by exact section content' in message
        assert r.reconcile_progress(state,sections)==''
        assert len(state['revision_history'])==1


@pytest.mark.parametrize('name',PRESERVATION)
def test_original_headings_and_conservative_content_revisit(name):
    r=reader()
    sections=assert_navigation_preserved(r,PRESERVATION[name],(ROOT/'tutorial'/name).read_text())
    assert_conservative_revisit(r,PRESERVATION[name],sections)


@pytest.mark.parametrize('name',PRESERVATION)
@pytest.mark.parametrize('change',('insert','remove','reorder','rename','anchor'))
def test_preservation_rejects_navigation_changes(name,change):
    r=reader();text=(ROOT/'tutorial'/name).read_text();sections=r.split_sections(text)
    if change=='insert':
        changed=text+'\n## Unreviewed heading\n'
    elif change=='remove':
        changed=text.replace(sections[-1].text,'',1)
    elif change=='reorder':
        changed='\n'.join([sections[1].text,sections[0].text]+[s.text for s in sections[2:]])
    elif change=='rename':
        replacement=sections[1].text.replace(sections[1].title,'Unreviewed replacement heading',1)
        changed=text.replace(sections[1].text,replacement,1)
    else:
        changed=text+'\n<a id="unreviewed-anchor"></a>\n'
    with pytest.raises(AssertionError,match='heading|anchors'):
        assert_navigation_preserved(r,PRESERVATION[name],changed)


@pytest.mark.parametrize('name',PRESERVATION)
@pytest.mark.parametrize('bug',('keep_edited_read_coverage','reset_unchanged_cursor'))
def test_progress_assertions_reject_incorrect_reconciliation(name,bug,monkeypatch):
    r=reader();sections=assert_navigation_preserved(r,PRESERVATION[name],(ROOT/'tutorial'/name).read_text())
    real_reconcile=r.reconcile_progress
    def broken(state,sections,existing=True):
        message=real_reconcile(state,sections,existing)
        if bug=='keep_edited_read_coverage':
            state['read']=list(range(len(sections)))
        else:
            state['section']=0
        return message
    monkeypatch.setattr(r,'reconcile_progress',broken)
    with pytest.raises(AssertionError,match='read coverage|cursor mapping'):
        assert_conservative_revisit(r,PRESERVATION[name],sections)


def verify_real_reader(tmp_path):
    r=reader()
    (tmp_path/'work').mkdir();(tmp_path/'tutorial').mkdir();(tmp_path/'code/math').mkdir(parents=True)
    (tmp_path/'code/research').mkdir();(tmp_path/'.venv/bin').mkdir(parents=True)
    (tmp_path/'.venv/bin/python').symlink_to(sys.executable)
    shutil.copy(BOOK,tmp_path/'tutorial'/BOOK.name)
    shutil.copy(SCRIPT,tmp_path/'code/math'/SCRIPT.name)
    for name in ('research_log_template.md','notes_template.md'):
        shutil.copy(ROOT/'code/research'/name,tmp_path/'code/research'/name)
    (tmp_path/'tutorial/00_START_HERE.md').write_text(f'[Bridge]({BOOK.name})\n')
    identifier='day0/math_foundations_3a_change_to_gradient'
    def cli(*args,stdin=''):
        return subprocess.run([sys.executable,str(ROOT/'code/research/lesson.py'),*args,'--root',str(tmp_path)],input=stdin,text=True,capture_output=True,timeout=20)
    assert identifier in r.catalogue(tmp_path) and identifier in cli('list').stdout
    sections=r.split_sections(BOOK.read_text())
    indices=[i+1 for i,s in enumerate(sections) if list(r.run_blocks(s.text))]
    assert len(indices)==13
    folder=r.work_path(tmp_path,identifier)
    assert cli(identifier,'--print-section','1').returncode==0 and not folder.exists()
    blocked=cli(identifier,'--run-section',str(indices[0]),'--yes')
    assert blocked.returncode==2 and 'Prediction' in blocked.stdout
    (folder/'log.md').write_text('Prediction: rate three overshoots and raises this loss.\n')
    for index in indices:
        printed=cli(identifier,'--print-section',str(index));assert printed.returncode==0
        assert 'Old output: 2(-1)+3=-2+3=1.' not in printed.stdout
        assert 'Input change: -1-1=-2.' not in printed.stdout
        run=cli(identifier,'--run-section',str(index),'--yes')
        assert run.returncode==0,run.stderr
        assert 'same' in run.stdout and 'different' not in run.stdout
    expected=json.loads((ROOT/'runs/change_to_gradient_20261008/examples.json').read_text())
    raw=sorted(p.read_text() for p in (folder/'raw').glob('*.txt'))
    assert raw==sorted(list(expected.values())+[expected['values']])
    assert cli(identifier,stdin='n\nq\n').returncode==0
    state=json.loads((folder/'.progress.json').read_text());saved=state['section']
    assert state['version']==2 and len(state['runs'])==13
    assert cli(identifier,stdin='q\n').returncode==0
    assert json.loads((folder/'.progress.json').read_text())['section']==saved
    return {'synthetic_portfolio_only':True,'cli_runs':13,'discovery_gate_print_run_resume':'passed','raw_outputs':raw,'progress':state}


def test_real_reader_temporary_portfolio(tmp_path):
    verify_real_reader(tmp_path)

@pytest.mark.parametrize('name,actual,expected', [
 ('values',(2*(-1)+3,2*1+3),(1,5)),
 ('changes',(-1-1,1-5),(-2,-4)),
 ('rate',(F(4-10,3-1),),(F(-3),)),
 ('slope',(F(1-0,1-0),F(4-1,2-1)),(F(1),F(3))),
 ('nearby',(((3+F(1,8))**2-9)/F(1,8),),(F(49,8),)),
 ('limit',(abs(F(-1,2000)),abs(F(-1,2000))<F(1,1000)),(F(1,2000),True)),
 ('derivative',(2*F(-2),((-2+F(1,10))**2-4)/F(1,10)),(F(-4),F(-39,10))),
 ('prediction',(-4*F(1,10),4-4*F(1,10),(-2+F(1,10))**2,F(1,10)**2),(F(-2,5),F(18,5),F(361,100),F(1,100))),
 ('corner',(2*abs(F(1,8))/F(1,8),2*abs(F(-1,8))/F(-1,8),(2*abs(F(1,8))-2*abs(F(-1,8)))/(2*F(1,8))),(F(2),F(-2),F(0))),
 ('partials',(3**2+5*2,2*3,5),(19,6,5)),
 ('gradient',(4*F(-1,10)+3*F(1,5),(2-F(1,10))**2+3*(1+F(1,5))-7,(2-F(1,10))**2+3*(1+F(1,5)),F(1,10)**2),(F(1,5),F(21,100),F(721,100),F(1,100))),
 ('descent',((F(2)**2+F(-1)**2)/2,(F(1)**2+F(-1,2)**2)/2,(F(-4)**2+F(2)**2)/2),(F(5,2),F(5,8),F(10))),
])
def test_independent_exact_exercise_solutions(name,actual,expected):
    assert actual==expected


@pytest.mark.parametrize('unit',FIXTURES)
def test_manual_solution_reveal_is_exact_and_no_write(unit,tmp_path):
    r=reader()
    section=next(s for s in r.split_sections(BOOK.read_text()) if ('--unit '+unit+'\n') in s.text and 'Changed-input exercise' in s.text)
    solution=re.search(r'<details><summary>.*?</summary>\n(.*?)\n</details>',section.text,re.S)[1]
    reveal=subprocess.run([sys.executable,'-B',str(SCRIPT),'--solution',unit],cwd=tmp_path,text=True,capture_output=True,check=True)
    assert reveal.stdout==solution+'\n' and reveal.stderr==''
    assert list(tmp_path.iterdir())==[]
    # Rich terminal Markdown must suppress the entire HTML details block.
    import contextlib,io
    output=io.StringIO()
    with contextlib.redirect_stdout(output):
        r.show(section.text)
    assert solution.split('.')[0] not in output.getvalue()
