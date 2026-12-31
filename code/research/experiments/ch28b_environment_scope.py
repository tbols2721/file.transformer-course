"""Observe env.sh defaults and an already-running child's unchanged environment."""
import os
import subprocess
import sys
from rt4_common import ROOT, cli, finish, run

def main(argv=None):
    args = cli('28b', argv)
    # Only print these nonsecret fields through the chapter's allowlist reader.
    probe = "import sys; sys.path.insert(0,sys.argv[1]); import print_env; print(print_env.current('OMP_NUM_THREADS'),flush=True); sys.stdin.readline(); print(print_env.current('OMP_NUM_THREADS'),flush=True)"
    env = dict(os.environ, OMP_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
    child = subprocess.Popen([sys.executable,'-u','-c',probe,str(ROOT/'code/nvidia')],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
    try:
        before = child.stdout.readline().strip()
        # A separate launch sources actual chapter defaults; no real dotfiles touched.
        clean = dict(env)
        clean.pop('OMP_NUM_THREADS')
        shell = 'source "$1"; "$2" -c "$3" "$4"'
        once = "import sys; sys.path.insert(0,sys.argv[1]); import print_env; print(print_env.current('OMP_NUM_THREADS'))"
        cmd = ['bash','--noprofile','--norc','-c',shell,'rt4',ROOT/'code/nvidia/dotfiles/env.sh',sys.executable,once,ROOT/'code/nvidia']
        default = run(cmd, env=clean).stdout.strip()
        override = run(cmd, env=env).stdout.strip()
        remaining, _ = child.communicate('\n', timeout=2)
    finally:
        if child.poll() is None:
            child.kill(); child.wait()
    rows = dict(existing_before=before, new_default=default, new_override=override,
                existing_after=remaining.strip())
    output = 'observation OMP_NUM_THREADS\n'+''.join(f'{k} {v}\n' for k,v in rows.items())
    return finish(args, '28b', rows, output,
                  ['code/nvidia/dotfiles/env.sh','code/nvidia/print_env.py'])

if __name__ == '__main__':
    main()
