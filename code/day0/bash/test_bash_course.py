"""CPU-only contract tests. Every file the scripts write goes to a per-session temporary
directory (BASH_COURSE_OUT), never to the reader's work/day0/bash/ or to the tracked tree."""
from pathlib import Path
import atexit
import os
import shutil
import subprocess
import tempfile
import pytest
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[2]
_OUT=Path(tempfile.mkdtemp(prefix='bash-course-test-'))
atexit.register(shutil.rmtree,_OUT,ignore_errors=True)
os.environ['BASH_COURSE_OUT']=str(_OUT)   # read by checks.verify in this process
from checks import verify  # noqa: E402
ENV={**os.environ,'OMP_NUM_THREADS':'4','LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1',
     'BASH_COURSE_OUT':str(_OUT)}
TMP=_OUT/'tmp'
TMP.mkdir(parents=True,exist_ok=True)


def run(path,*args,**kwargs):
    return subprocess.run(['bash',str(path),*args],text=True,capture_output=True,
            cwd=ROOT,env=ENV,timeout=20,**kwargs)

@pytest.mark.parametrize('path',sorted(BASE.rglob('*.sh')),ids=lambda p:str(p.relative_to(BASE)))
def test_syntax(path):
    p=subprocess.run(['bash','-n',str(path)],capture_output=True,text=True)
    assert p.returncode==0,p.stderr

# Drill solutions that call an optional tool the course installs only on the Spark.
_DRILL_TOOLS={39:'jq'}


@pytest.mark.parametrize('n',range(1,51))
def test_drills(n):
    import shutil
    tool=_DRILL_TOOLS.get(n)
    if tool and shutil.which(tool) is None:
        pytest.skip(f'drill {n} needs {tool}, which is not installed here (it is on the Spark)')
    assert verify(n,BASE/f'drills/solutions/{n:02}.sh')>=1

@pytest.mark.parametrize('name,args,fragment',[
    ('launcher',['--','printf','hello'],'timeout'),
    ('watcher',[str(ROOT/'runs/multigpu/session.log'),':: done ===','1'],'matched'),
    ('remote_one_shot',[],'remote source:'),('nohup_job',[],'stdin EOF'),
    ('sweep_resume',['--cpu-demo','--','0.00017'],'cpu'),
    ('idempotent_setup',[],'threads=4'),('sync_dry_run',[],'a b'),
    ('lock_wrapper',[],'locked CPU demo'),('report',[],'# Bash practice report'),
    ('scheduled',[],'scheduled'),('pool',['2'],'pool failures=0')])
def test_templates(name,args,fragment):
    p=run(BASE/f'templates/{name}.sh',*args)
    assert p.returncode==0,(p.stdout,p.stderr)
    assert fragment in p.stdout

def test_launcher_invalid_and_status():
    for args in [[],['-r','../escape','--','true'],['-t','1+2','--','true'],['-t'],['--wat']]:
        assert run(BASE/'launch_v2.sh',*args).returncode==64
    p=run(BASE/'launch_v2.sh','--execute','-r','course-test','--','bash','-c','printf "a b\\n"; exit 7')
    assert p.returncode==7 and 'a b' in p.stdout
    path=Path(p.stderr.split('run directory: ')[1].splitlines()[0])
    assert (path/'status').read_text()=='7\n'
    assert (path/'output.log').read_text()=='a b\n'

def test_launcher_arg_boundaries():
    p=run(BASE/'launch_v2.sh','--execute','-r','argv-test','--',str(ROOT/'.venv/bin/python'),'-c',
          'import sys; assert sys.argv[1:]==["a b","","*"]; print("argv OK")','a b','','*')
    assert p.returncode==0 and 'argv OK' in p.stdout

def test_deadlines():
    p=run(BASE/'launch_v2.sh','--execute','-r','timeout-test','-t','1','--','sleep','3')
    assert p.returncode==124
    p=run(BASE/'templates/watcher.sh',str(ROOT/'runs/day0_bash/missing'),'done','1')
    assert p.returncode==124

def test_sweep_cpu_resume():
    import time
    unique_steps=str(time.monotonic_ns()%999999+1)
    args=['--execute','--cpu-demo','--steps',unique_steps,'--','0.000123']
    p=run(BASE/'sweep_v2.sh',*args); assert p.returncode==0,p.stderr
    p=run(BASE/'sweep_v2.sh',*args); assert 'resume: skip' in p.stdout
    assert run(BASE/'sweep_v2.sh','--','bad;command').returncode==64

def test_orchestration_preview_and_gate():
    p=run(BASE/'orchestrate_v2.sh','--host','example-host')
    assert p.returncode==0 and 'preview:' in p.stdout
    # Invalid input fails before any network request, even with --execute.
    assert run(BASE/'orchestrate_v2.sh','--execute','--host','-bad').returncode==64

def test_negative_control():
    with tempfile.TemporaryDirectory(dir=TMP) as d:
        bad=Path(d)/'bad.sh'; bad.write_text('printf "%s\\n" $@\n')
        with pytest.raises(AssertionError): verify(2,bad)

def test_authored_shellcheck():
    tool=ROOT/'runs/day0_bash/shellcheck-v0.11.0/shellcheck'
    if not tool.exists():
        # The scripts' disable comments target v0.11.0 (e.g. SC2329); older system builds
        # report different codes, so only the pinned binary is a meaningful check.
        pytest.skip('pinned shellcheck v0.11.0 absent (the course downloads it under runs/day0_bash/ on the Spark)')
    paths=[BASE/'lib.sh',BASE/'launch_v2.sh',BASE/'sweep_v2.sh',BASE/'orchestrate_v2.sh',BASE/'drill.sh',*sorted((BASE/'templates').glob('*.sh'))]
    p=subprocess.run([str(tool),'-x',*map(str,paths)],cwd=ROOT,capture_output=True,text=True)
    assert p.returncode==0,p.stdout+p.stderr

def test_run_name_lock_conflict():
    # Lock in this process; a launcher cannot enter while it is held.
    import fcntl
    lock=_OUT/'launches/conflict-test.lock'
    lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('w') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=run(BASE/'launch_v2.sh','--execute','-r','conflict-test','--','true')
        assert p.returncode==75

def test_pool_aggregates_child_failure():
    # Execute a deliberate fixture mutation; the template itself stays unchanged.
    with tempfile.TemporaryDirectory(dir=TMP) as d:
        fixture=Path(d)/'pool-failure.sh'
        fixture.write_text((BASE/'templates/pool.sh').read_text().replace("sleep 0.02; exit 0", "sleep 0.02; exit 7"))
        p=run(fixture,'2')
        assert p.returncode==1 and p.stdout=='pool failures=1\n'

def test_remote_source_rejects_stale_completion_locally():
    import re
    remote=re.search(r"^remote='(.*)'$",(BASE/'orchestrate_v2.sh').read_text(),re.M)[1]
    with tempfile.TemporaryDirectory(dir=TMP) as d:
        target=Path(d)/'file.transformer/runs/multigpu'
        target.mkdir(parents=True); (target/'session.log').write_text(':: done ===\n')
        p=subprocess.run(['bash','-c',remote],env={**ENV,'HOME':d},capture_output=True,text=True,timeout=3)
        assert p.returncode==64
        assert 'Refusing stale' in p.stderr
        assert not (target/'nohup.out').exists()

def test_course_structure_and_transcripts():
    import json,re
    s=(ROOT/'tutorial/00_bash_fluency.md').read_text()
    assert len(re.findall(r'^## B\.[0-9]+ ',s,re.M))==14
    assert s.rstrip().endswith('Next: [Chapter 0: Foundations →](00_foundations_ai_ml_deep_learning.md)')
    for target in re.findall(r'\]\(([^)]+)\)',s):
        if '://' not in target:
            path=target.split('#')[0]
            if path: assert (ROOT/'tutorial'/path).exists(),target
    for n in range(1,31):
        d=json.loads((ROOT/f'runs/day0_bash/evidence/q{n:02}.json').read_text())
        assert d['returncode']==0
        # The receipt is immutable; only the reader output prefix changed.
        command = re.sub(r'runs/(?:ch)?(\d{2})(?=/|\s|$)', r'work/chapters/ch\1', d['command'].strip())
        command = command.replace('runs/day0_bash', 'work/day0/bash').replace('runs/day0_linux', 'work/day0/linux')
        assert command in s or d['command'].strip() in s
        assert d['output'].rstrip('\n') in s
    for icon in ['🧠 Think:','🔬 Do:','🛠 Build:','🗣 Speak:','📓 Act:']:
        assert s.count(icon)==1
