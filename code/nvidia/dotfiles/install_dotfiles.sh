#!/usr/bin/env bash
# Default scope: absent tmux/inputrc/gitconfig + backed-up safe Bash marker.
# --full adds interactive history/prompt/completion in a test HOME or after review.
# Never writes ~/.profile, ~/.bash_profile or ~/.ssh; warns (with the fix) when
# login shells would skip ~/.bashrc. Backups remain inside the project.
set -euo pipefail
dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$dir/../../.." && pwd)
dry=0; full=0
for arg in "$@"; do
    case "$arg" in --dry-run) dry=1;; --full) full=1;; *) echo "Unknown option: $arg" >&2; exit 2;; esac
done
export SPARK_DOTFILES_DIR="$dir" SPARK_DOTFILES_ROOT="$root"
export SPARK_DOTFILES_DRY="$dry" SPARK_DOTFILES_FULL="$full"
python3 - <<'PY'
import difflib, os, shutil, tempfile, time
from pathlib import Path
home = Path.home()
source = Path(os.environ['SPARK_DOTFILES_DIR'])
root = Path(os.environ['SPARK_DOTFILES_ROOT'])
dry = os.environ['SPARK_DOTFILES_DRY'] == '1'
full = os.environ['SPARK_DOTFILES_FULL'] == '1'
start, end = '# >>> Spark tutorial 28b >>>', '# <<< Spark tutorial 28b <<<'
block = (source/'bashrc_block.sh').read_text()
if not full:
    block = block.split('# SAFE-BEGIN\n',1)[1].split('# SAFE-END',1)[0]
target = home/'.bashrc'
if target.is_symlink():
    raise SystemExit('Refusing symlink ~/.bashrc: review the real target first.')
old = target.read_text() if target.exists() else ''
if old.count(start) != old.count(end) or old.count(start) > 1:
    raise SystemExit('Malformed/duplicate marker; refusing to guess.')
marked = start+'\n'+block.rstrip()+'\n'+end+'\n'
if start in old:
    before, tail = old.split(start,1)
    _, after = tail.split(end,1)
    new = before+marked+after.removeprefix('\n')
else:
    new = old+('' if not old or old.endswith('\n') else '\n')+marked
changes=[]
if old != new:
    print(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile=str(target),tofile=str(target)+' (proposed)')),end='')
    changes.append((target,new))
else: print('KEEP unchanged '+str(target))
# Bash login shells (an interactive `ssh spark`, every new tmux window) read only
# the FIRST of ~/.bash_profile, ~/.bash_login, ~/.profile. If that file never
# sources ~/.bashrc (directly, or via Ubuntu's ~/.profile), the block above is
# invisible there. Detect it and print the fix; never edit login files.
import re
def sources(path, name):
    pattern = r'(^|[\s;&|{(])(\.|source)\s+["\']?(\$HOME|\$\{HOME\}|~|' + re.escape(str(home)) + r')/\.' + name + r'\b'
    return path.is_file() and any(re.search(pattern, line.split('#', 1)[0])
                                  for line in path.read_text(errors='replace').splitlines())
login = next((home/n for n in ('.bash_profile','.bash_login','.profile') if (home/n).is_file()), None)
if login is None or not (sources(login, 'bashrc') or (login.name != '.profile' and sources(login, 'profile') and sources(home/'.profile', 'bashrc'))):
    if login: print('WARNING: login shells read ~/'+login.name+', which does not source ~/.bashrc.')
    else: print('WARNING: no ~/.bash_profile, ~/.bash_login or ~/.profile, so login shells never read ~/.bashrc.')
    print('  So `ssh spark` and new tmux windows (login shells) will NOT see this block;')
    print('  one-shot `ssh spark \'cmd\'` stops at .bashrc\'s interactive guard either way.')
    print('  Fix (review first; this installer never edits login files): add this line to')
    print('  the end of ~/.bash_profile, or put the exports you need in ~/.bash_profile itself:')
    print('    [ -f ~/.bashrc ] && . ~/.bashrc')
for name in ('tmux.conf','inputrc','gitconfig'):
    path = home/('.'+name)
    if path.exists() or path.is_symlink(): print('KEEP existing '+str(path))
    else:
        print('CREATE '+str(path)+' from '+str(source/name))
        changes.append((path,(source/name).read_text()))
if dry:
    print('DRY RUN: no files changed'); raise SystemExit(0)
# Default: the reader's lesson folder. SPARK_DOTFILES_BACKUP names another folder
# (the tests use a temp dir; the author's recorded runs wrote runs/28b/dotfile-backups).
backup = Path(os.environ.get('SPARK_DOTFILES_BACKUP') or root/'work/chapters/ch28b/dotfile-backups')/f'{time.time_ns()}'
for path, content in changes:
    if path.exists():
        backup.mkdir(parents=True,exist_ok=True)
        saved = backup/path.name
        shutil.copy2(path,saved)
        print('BACKUP '+str(saved))
    # Atomic replacement preserves permissions of an existing regular file.
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o600
    fd, tmp = tempfile.mkstemp(prefix='.spark28b-',dir=home)
    try:
        with os.fdopen(fd,'w') as f: f.write(content)
        os.chmod(tmp,mode); os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    print('WROTE '+str(path))
print('DONE: '+str(len(changes))+' files changed')
PY
