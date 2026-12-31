"""Execute Chapter 27's launcher locally, distinguishing launch from job success."""
import os
import re
import subprocess
import time
import uuid
from pathlib import Path
from rt4_common import ROOT, cli, finish, run

def main(argv=None):
    args = cli('27', argv)
    # Socket state remains in the assigned tree, never in the normal tmux server.
    socket_root = ROOT / 'work/scratch/rt4/tmux'
    socket_root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, TMUX_TMPDIR=str(socket_root), PYTHONDONTWRITEBYTECODE='1')
    env.pop('TMUX', None)
    rows = []
    for status in [0, 7]:
        name = 'ch27/job_' + uuid.uuid4().hex[:8]
        session = name.replace('/', '-')
        logfile = ROOT/'work/chapters'/f'{name}.log'
        command = f"sleep 0.3; printf 'payload complete\\n'; exit {status}"
        try:
            launched = run(['bash', ROOT/'code/nvidia/remote_run.sh', '--here', name, command], env=env)
            deadline = time.monotonic()+3
            while time.monotonic() < deadline:
                text = logfile.read_text() if logfile.exists() else ''
                match = re.search(r'\[remote_run\] exit code (\d+)', text)
                if match:
                    break
                time.sleep(.025)
            else:
                raise RuntimeError('job did not produce an exit stamp')
            rows.append(dict(requested=status, launcher=launched.returncode, job=int(match[1]),
                             payload='payload complete\n' in text))
        finally:
            subprocess.run(['tmux', 'kill-session', '-t', session], env=env, capture_output=True, timeout=2)
            # The launcher's record files are scratch here; leave nothing in the lesson folder.
            for leftover in (logfile, logfile.with_suffix('.cmd')):
                leftover.unlink(missing_ok=True)
    output = 'requested launcher job payload\n' + ''.join(
        f"{r['requested']} {r['launcher']} {r['job']} {r['payload']}\n" for r in rows)
    return finish(args, '27', rows, output, ['code/nvidia/remote_run.sh'])

if __name__ == '__main__':
    main()
