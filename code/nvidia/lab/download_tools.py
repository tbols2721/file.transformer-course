# Provenance: from the author's Spark run directory,
# ~/file.transformer/runs/28b/download_tools.py (2026-10-06 13:40 CDT,
# sha256 3b61593d...8d2dcc33), for Chapter 28b §28b.6. The only change is runs:
# the confined output directory. The author's run wrote runs/28b; the default is
# now the reader's work/chapters/ch28b, and RUNS_DIR=DIR names another folder (the
# author sets RUNS_DIR=runs/28b to rewrite the tracked downloads.txt on purpose).
# Run from the repository root: .venv/bin/python code/nvidia/lab/download_tools.py
# Downloads gh, fzf and the Miniforge installer from GitHub (network needed),
# verifies the published SHA-256, and installs only under the output directory.
import hashlib,json,os,urllib.request,tarfile,subprocess
from pathlib import Path
runs=Path(os.environ.get('RUNS_DIR',Path.cwd()/'work/chapters/ch28b')).resolve()
root=runs/'downloads'; root.mkdir(parents=True,exist_ok=True)
report=[]
for repo,match,label in [('cli/cli',lambda n:n.endswith('_linux_arm64.tar.gz'),'gh'),('junegunn/fzf',lambda n:n.endswith('-linux_arm64.tar.gz'),'fzf'),('conda-forge/miniforge',lambda n:n=='Miniforge3-Linux-aarch64.sh','miniforge')]:
 try:
  req=urllib.request.Request(f'https://api.github.com/repos/{repo}/releases/latest',headers={'User-Agent':'spark-tutorial'})
  release=json.load(urllib.request.urlopen(req,timeout=30)); assets=release['assets']
  asset=next(a for a in assets if match(a['name']))
  data=urllib.request.urlopen(asset['browser_download_url'],timeout=60).read()
  digest=hashlib.sha256(data).hexdigest()
  expected=asset.get('digest')
  if expected:
   assert expected=='sha256:'+digest,(asset['name'],'digest mismatch')
  else:
   checksum=next((a for a in assets if a['name'] in {asset['name']+'.sha256',asset['name']+'.sha256sum'} or 'checksums' in a['name']),None)
   if checksum is None: raise RuntimeError('No published checksum; refusing execution')
   text=urllib.request.urlopen(checksum['browser_download_url'],timeout=30).read().decode()
   assert digest in text,'published checksum mismatch'
  path=root/asset['name']; path.write_bytes(data)
  report.append(f'{label}: {release["tag_name"]}; SHA256={digest}; verified published digest; {asset["browser_download_url"]}')
  if label=='miniforge':
   dest=root/'miniforge'
   if not dest.exists():
    confined_home=runs/'miniforge-home'; confined_home.mkdir(exist_ok=True)
    confined_tmp=runs/'tmp'; confined_tmp.mkdir(exist_ok=True)
    child_env=dict(os.environ,HOME=str(confined_home),CONDA_PKGS_DIRS=str(dest/'pkgs'),TMPDIR=str(confined_tmp))
    subprocess.run(['bash',str(path),'-b','-p',str(dest)],env=child_env,check=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
   out=subprocess.check_output([str(dest/'bin/conda'),'--version'],text=True)
  else:
   dest=root/label; dest.mkdir(exist_ok=True)
   with tarfile.open(path) as t: t.extractall(dest,filter='data')
   binary=next(dest.rglob(label)); binary.chmod(0o755)
   out=subprocess.check_output([str(binary),'--version'],text=True)
  report.append(out.strip())
 except Exception as e: report.append(f'{label}: unavailable ({type(e).__name__}: {e})')
(runs/'downloads.txt').write_text('\n'.join(report)+'\n')
print('\n'.join(report))
