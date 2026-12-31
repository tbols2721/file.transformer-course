"""Fresh-process default/strict arms of the chapter's real determinism script."""
import os
import re
import sys
from rt4_common import ROOT, cli, finish, run

def main(argv=None):
    args = cli('29', argv)
    rows, transcripts = [], []
    for strict in [False, True]:
        env = dict(os.environ, OMP_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1')
        env.pop('CUBLAS_WORKSPACE_CONFIG', None)
        env.pop('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE', None)
        if args.device == 'cpu':
            env['CUDA_VISIBLE_DEVICES'] = ''
        cmd = [sys.executable, ROOT/'code/nvidia/determinism_check.py', '--device', args.device,
               '--steps', '1' if args.smoke else '30']
        if strict:
            cmd.append('--deterministic')
        result = run(cmd, env=env, timeout=60 if not args.smoke else 4)
        transcripts.append(result.stdout)
        a = re.search(r'bitwise: (identical|DIFFER).*max \|diff\| = ([\deE.+-]+)', result.stdout)
        b = re.search(r'final loss run1 (\S+) run2 (\S+): (identical|DIFFER)', result.stdout)
        if not a or not b:
            raise RuntimeError('chapter output format changed')
        rows.append(dict(strict=strict, scatter_equal=a[1]=='identical', max_diff=float(a[2]),
                         loss1=float(b[1]), loss2=float(b[2]), loss_equal=b[3]=='identical'))
    return finish(args, '29', rows, ''.join(transcripts), ['code/nvidia/determinism_check.py'])

if __name__ == '__main__':
    main()
