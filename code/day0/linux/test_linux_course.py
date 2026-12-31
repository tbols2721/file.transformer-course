"""Contract checks: empty/wrong artifacts fail; published solutions pass."""
import json,os,pathlib,shutil,subprocess,tempfile
import pytest
HERE=pathlib.Path(__file__).resolve().parent
ROOT=HERE.parents[2]
CAT=json.loads((HERE/'drills/catalog.json').read_text())
ENV={'PATH':'/usr/bin:/bin','HOME':str(pathlib.Path.home()),'LC_ALL':'C'}
def call(command,cwd,env=ENV):
 return subprocess.run(command,cwd=cwd,env=env,text=True,capture_output=True,timeout=15)
@pytest.mark.parametrize('d',CAT,ids=lambda d:f"drill-{d['n']:02}")
def test_drill_contract(d):
 # A temp folder, never the reader's work/day0/linux.
 with tempfile.TemporaryDirectory(prefix='test-drill-') as tmp:
  env=dict(ENV,LINUX_DRILL_ROOT=tmp)
  cli=['bash',str(HERE/'drills/drill.sh'),str(d['n'])]
  assert call(cli,ROOT,env).returncode==0
  assert call(cli+['--check'],ROOT,env).returncode==1
  wd=pathlib.Path(tmp)/f"{d['n']:02}"
  solution=call(cli+['--solution'],ROOT,env)
  assert solution.returncode==0
  p=call(['bash','--noprofile','--norc','-c',solution.stdout],wd)
  assert p.returncode==0,(p.stdout,p.stderr)
  p=call(cli+['--check'],ROOT,env)
  assert p.returncode==0,(p.stdout,p.stderr)
  # A deliberately corrupted answer or removed artifact must be detected.
  if (wd/'answer').exists(): (wd/'answer').write_text('WRONG\n')
  else:
   for x in wd.iterdir():
    if x.is_dir() and not x.is_symlink(): shutil.rmtree(x)
    else: x.unlink()
  assert call(cli+['--check'],ROOT,env).returncode==1
@pytest.mark.parametrize('script',sorted(HERE.rglob('*.sh')))
def test_bash_syntax(script):
 p=call(['bash','-n',str(script)],ROOT)
 assert p.returncode==0,p.stderr

def test_health_report():
 p=call(['bash',str(HERE/'linux_report.sh')],ROOT)
 assert p.returncode==0,p.stderr
 assert 'LINUX HEALTH' in p.stdout and 'PID1:' in p.stdout and 'cgroup:' in p.stdout
 assert len(p.stdout.splitlines())<=24

def test_bad_cli_and_root():
 p=call(['bash',str(HERE/'drills/drill.sh'),'61'],ROOT)
 assert p.returncode!=0
 for bad in (tempfile.gettempdir(),str(pathlib.Path.home()),'/etc'):
  p=call(['bash',str(HERE/'drills/drill.sh'),'1'],ROOT,dict(ENV,LINUX_DRILL_ROOT=bad))
  assert p.returncode==2 and 'must stay under' in p.stderr,bad

def test_chapter_contract():
 import re
 s=(ROOT/'tutorial/00_linux_mastery.md').read_text()
 assert len(re.findall(r'^## L\.\d+ ',s,re.M))==17
 assert s.count('> **Mental model:**')==17
 for heading in ['🧠 Think: the question behind this chapter','🔬 Do: an experiment, end to end','🛠 Build: the artefact','🗣 Speak: explain it out loud',"📓 Act: the researcher's log"]:
  assert heading in s
 assert '{{' not in s
 assert s.rstrip().endswith('Next: [Chapter 0: Foundations →](00_foundations_ai_ml_deep_learning.md)')
 for target in re.findall(r'\]\(([^)]+)\)',s):
  if '://' not in target:
   assert (ROOT/'tutorial'/target.split('#')[0]).exists(),target
