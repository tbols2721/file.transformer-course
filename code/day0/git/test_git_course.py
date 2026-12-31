"""Offline behavioral and documentation contracts for the Git course."""
import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest
import yaml

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
COURSE=ROOT/'tutorial/00_git_and_github_for_research.md'
spec=importlib.util.spec_from_file_location('day0_repo_audit',HERE/'repo_audit.py')
audit_module=importlib.util.module_from_spec(spec); spec.loader.exec_module(audit_module)

def call(*args,cwd=None,env=None):
    return subprocess.run(args,cwd=cwd,env=env,text=True,capture_output=True,check=True)

@pytest.mark.parametrize('number',range(1,31))
def test_scenario(number):
    result=call('bash',str(HERE/'drills.sh'),str(number),env=dict(os.environ,DAY0_PYTHON=sys.executable))
    assert f'PASS {number:02d}' in result.stdout

def _trace(number,tmp_path):
    import json
    log=tmp_path/'trace.jsonl'
    call('bash',str(HERE/'drills.sh'),str(number),env=dict(os.environ,DAY0_PYTHON=sys.executable,DAY0_TRACE=str(log)))
    return [json.loads(line) for line in log.read_text().splitlines()]

def test_fork_preflight_checks_base_not_a_literal(tmp_path):
    # Scenario 30 must inspect the remote base and the proposal's fork point.
    rows=_trace(30,tmp_path)
    base=next(r['output'].strip() for r in rows if r['argv'][1:]==['rev-parse','HEAD'])
    heads=next(r['output'] for r in rows if r['argv'][1:3]==['ls-remote','--heads'])
    assert f'{base}\trefs/heads/main' in heads and 'refs/heads/proposal' in heads
    merge_base=next(r for r in rows if r['argv'][1]=='merge-base')
    assert merge_base['output'].strip()==base
    assert next(r for r in rows if r['argv'][1:3]==['rev-list','--count'])['output'].strip()=='1'

def test_stale_lease_rejected_for_the_right_reason(tmp_path):
    rows=_trace(24,tmp_path)
    push=next(r for r in rows if '--force-with-lease' in r['argv'])
    assert push['exit']!=0 and 'stale info' in push['output']
    theirs=[r for r in rows if r['argv'][1:]==['rev-parse','HEAD']][-1]['output'].strip()
    remote_tip=next(r for r in rows if r['argv'][1:]==['rev-parse','refs/heads/main'])['output'].strip()
    assert remote_tip==theirs

def test_invalid_scenario():
    p=subprocess.run(['bash',str(HERE/'drills.sh'),'31'],capture_output=True,text=True)
    assert p.returncode==2

def test_audit_historical_blob_and_ignore(tmp_path):
    def git(*a): return call('git',*a,cwd=tmp_path).stdout.strip()
    git('init','-q','-b','main'); git('config','user.name','Fixture'); git('config','user.email','fixture@example.invalid'); git('config','commit.gpgsign','false')
    weird='old name\twith newline\n.bin'
    (tmp_path/weird).write_bytes(b'x'*4096)
    git('add','.'); git('commit','-qm','introduce')
    tip=git('rev-parse','HEAD'); blob=git('rev-parse',f'HEAD:{weird}')
    git('rm',weird); (tmp_path/'.gitignore').write_text('cache/\n')
    git('add','.'); git('commit','-qm','remove current copy')
    (tmp_path/'cache').mkdir(); (tmp_path/'cache/ignored').write_bytes(b'y'*8192)
    (tmp_path/'loose').write_text('free')
    data=audit_module.audit(tmp_path)
    first=data['largest'][0]
    assert first==dict(oid=blob,bytes=4096,commit=tip,path=weird)
    assert data['directories']['cache']['ignored']==8192
    assert data['directories']['(root)']['untracked']==4
    assert data['over_limit']==[]

def test_audit_limits(tmp_path):
    # Highly compressible fixture: exercise exact logical limits cheaply.
    def git(*a): return call('git',*a,cwd=tmp_path).stdout
    git('init','-q','-b','main'); git('config','user.name','Fixture'); git('config','user.email','fixture@example.invalid'); git('config','commit.gpgsign','false')
    with (tmp_path/'large').open('wb') as f: f.truncate(100*1024**2+1)
    git('add','.'); git('commit','-qm','large fixture')
    data=audit_module.audit(tmp_path)
    assert len(data['over_warning'])==len(data['over_limit'])==1
    assert data['over_limit'][0]['bytes']==100*1024**2+1

def test_course_structure():
    text=COURSE.read_text()
    for field in ('Level','Goal','Code','Time'): assert f'**{field}:**' in text
    assert re.findall(r'^## Week (\d)',text,re.M)==['1','2','3']
    units=re.findall(r'^### [123]\.\d+[^\n]*\n\n([^\n]+)',text,re.M)
    assert len(units)==30
    assert all(x=='> **Mental model**' for x in units)
    for x in ('### 🔬 Do:', '### 📓 Act:', '## Git cheat table','## gh cheat table','critique_prompt.md','work/day0/'):
        assert x in text
    questions=text.split('## ✅ Check yourself\n',1)[1].split('\n## ',1)[0]
    assert len(re.findall(r'^\d+\. ',questions,re.M))==12
    trouble=text.split('## Troubleshooting index\n',1)[1].split('\n## ',1)[0]
    assert len(re.findall(r'^\| \d+ \|',trouble,re.M))==25
    assert text.rstrip().endswith('Next: [Chapter 50: Producing public work →](50_producing_public_work.md)')
    assert not re.search(r'\b(the owner|this assignment|executor)\b',text,re.I)

def test_workflow_contract():
    data=yaml.safe_load((HERE/'tests.yml').read_text())
    assert set(data['on'])=={'push','pull_request'}
    cpu=data['jobs']['cpu']; assert cpu['timeout-minutes']==20
    assert cpu['runs-on']=='ubuntu-latest'
    assert data['permissions']=={'contents':'read'}
    assert any(s.get('with',{}).get('python-version')=='3.13' for s in cpu['steps'])
    command='\n'.join(s.get('run','') for s in cpu['steps'])
    assert '-m pytest code/ -q --ignore=code/hf' in command
    assert '-r requirements.txt' in command
    assert any(s.get('with',{}).get('path')=='.venv' for s in cpu['steps'])
    assert 'self-hosted' not in cpu['runs-on']
    assert cpu['env']['OMP_NUM_THREADS']=='4'

def test_gh_no_scope_fallback(tmp_path):
    # Mock only gh. The fallback must not reach repo creation or Git commands.
    mock=tmp_path/'gh'; mock.write_text('''#!/bin/sh
case "$*" in
  'auth status') printf "Token scopes: 'repo', 'gist'\\n" ;;
  *--help) printf 'fixture help\\n' ;;
  *) echo 'Unexpected network operation' >&2; exit 88 ;;
esac
'''); mock.chmod(0o755)
    result=call('bash',str(HERE/'gh_drill.sh'),'--live',env=dict(os.environ,PATH=str(tmp_path)+':'+os.environ['PATH']))
    assert 'created no remote objects' in result.stdout

def test_gh_refuses_existing_repo(tmp_path):
    mock=tmp_path/'gh'; mock.write_text('''#!/bin/sh
case "$*" in
  'auth status') printf "Token scopes: 'repo', 'delete_repo'\\n" ;;
  'api user --jq .login') echo learner ;;
  'api repos/'*) echo '{}' ;;
  *) echo 'Unexpected mutation' >&2; exit 88 ;;
esac
'''); mock.chmod(0o755)
    result=subprocess.run(['bash',str(HERE/'gh_drill.sh'),'--live'],env=dict(os.environ,PATH=str(tmp_path)+':'+os.environ['PATH']),text=True,capture_output=True)
    assert result.returncode==2 and 'refusing to reuse or delete' in result.stdout

def test_ci_asset_policy_explicit(monkeypatch, request):
    spec=importlib.util.spec_from_file_location('day0_ci_assets',HERE/'ci_assets.py')
    policy=importlib.util.module_from_spec(spec); spec.loader.exec_module(policy)
    policy.pytest_configure(request.config)
    class Config:
        rootpath=ROOT
    class Item:
        def __init__(self,path): self.path=ROOT/path; self.marks=[]
        def add_marker(self,mark): self.marks.append(mark)
    assets=Item('code/reading/test_cited.py')
    ordinary=Item('code/day0/git/test_git_course.py')
    config=Config()
    monkeypatch.setenv('DAY0_CI_NO_ASSETS','1')
    policy.pytest_collection_modifyitems(config,[assets,ordinary])
    assert len(assets.marks)==2 and ordinary.marks==[]
    assert config._day0_asset_skips==1
    monkeypatch.delenv('DAY0_CI_NO_ASSETS')
    untouched=Item('code/reading/test_cited.py')
    policy.pytest_collection_modifyitems(config,[untouched])
    assert untouched.marks==[]
