"""Read-only audits of pinned external source and Chapter 49 evidence."""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[2]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=ROOT/'work/chapters/ch63/micrograd',
                    help='your micrograd clone (the author clone was runs/63/micrograd, not tracked in git)')
    ap.add_argument('--out',type=Path,default=ROOT/'work/chapters/ch63/audit',
                    help='directory for audit.json and the captured outputs (author reference: runs/63)')
    a=ap.parse_args(); repo=a.repo.resolve(); OUT=a.out.resolve()
    if OUT.is_relative_to(ROOT/'runs') or OUT==ROOT/'runs/63':
        ap.error('refusing to overwrite author evidence; choose another --out (e.g. runs/63/<new name>)')
    if not (repo/'.git').exists():
        ap.error(f'{repo} is not a git clone; first run: git clone --depth 1 https://github.com/karpathy/micrograd.git {repo}')
    OUT.mkdir(parents=True,exist_ok=True)
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
    readme=(repo/'README.md').read_text()
    example=re.findall(r'```python\n(.*?)```',readme,re.S)[0]
    env=dict(os.environ,OMP_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(repo))
    run=subprocess.run([sys.executable,'-c',example],cwd=repo,env=env,text=True,capture_output=True,timeout=60)
    (OUT/'micrograd-example.txt').write_text(run.stdout+run.stderr)
    print('micrograd commit='+revision+' README example exit='+str(run.returncode))
    print(run.stdout,end='')
    tests=subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider'],cwd=repo,env=env,text=True,capture_output=True,timeout=60)
    (OUT/'micrograd-tests.txt').write_text(tests.stdout+tests.stderr)
    print(tests.stdout,end='')
    legacy=subprocess.run([sys.executable,'code/research/audit49.py'],cwd=ROOT,env=env,text=True,capture_output=True,timeout=60)
    (OUT/'audit49-legacy.txt').write_text(legacy.stdout+legacy.stderr)
    print('Chapter 49 legacy audit exit='+str(legacy.returncode))
    jobs=json.loads((ROOT/'runs/49/grid/jobs.json').read_text())
    evidence=[]
    for path in sorted((ROOT/'runs/49/grid').glob('*/result.json')):
        r=json.loads(path.read_text()); c=json.loads((path.parent/'config.json').read_text())
        hashes={k: hashlib.sha256((ROOT/'code'/('lab_gpt' if k in ['my_gpt.py','train_gpt.py'] else 'research')/k).read_bytes()).hexdigest()==v for k,v in c['source_sha256'].items()}
        evidence.append(dict(cell=path.parent.name,complete=r['status']=='complete',tokens_ok=r['tokens']==c['steps']*c['batch']*c['block'],compute_ok=r['compute_proxy']==6*r['params']*r['tokens'],source_hashes=hashes))
    print(f'Chapter 49 jobs={len(jobs)} successful={sum(j["returncode"]==0 for j in jobs)}')
    print(f'Chapter 49 cells={len(evidence)} complete={sum(x["complete"] for x in evidence)} token_checks={sum(x["tokens_ok"] for x in evidence)} compute_checks={sum(x["compute_ok"] for x in evidence)} source_checks={sum(all(x["source_hashes"].values()) for x in evidence)}')
    result=dict(external=dict(repo='https://github.com/karpathy/micrograd',revision=revision,example_exit=run.returncode,test_exit=tests.returncode,readme_sha256=hashlib.sha256(readme.encode()).hexdigest()),chapter49=dict(legacy_exit=legacy.returncode,evidence=evidence),environment=dict(python=platform.python_version(),arch=platform.machine(),packages={k:importlib.metadata.version(k) for k in ['torch','numpy','scipy','pytest']},lm_eval_available=importlib.util.find_spec('lm_eval') is not None),chapters58_59={str(n):(ROOT/f'runs/{n}').exists() for n in [58,59]})
    (OUT/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['environment'],sort_keys=True))
if __name__=='__main__': main()
