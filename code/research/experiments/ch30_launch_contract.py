"""Factorial dry-run experiment on the actual container launcher; no Docker calls."""
import itertools
import os
import shlex
from rt4_common import ROOT, cli, finish, run

def main(argv=None):
    args = cli('30', argv)
    rows, commands = [], []
    for gpu, private, user in itertools.product([False,True], repeat=3):
        env = dict(os.environ, REPO=str(ROOT), HF_CACHE=str(args.out/'cache'),
                   SHM='', GPUS='all', NAME='rt4-preview', JUPYTER_PORT='8888',
                   IMAGE='nvcr.io/nvidia/pytorch:26.09-py3')
        cmd = ['bash', ROOT/'code/nvidia/run_container.sh', '--dry-run']
        if not gpu: cmd.append('--no-gpu')
        if private: cmd += ['--shm-size','1g']
        if user: cmd.append('--user')
        cmd += ['--','python','-c','print(1)']
        result = run(cmd, env=env, stdin=-3)
        commands.append(result.stdout)
        tokens = shlex.split(result.stdout)
        row = dict(gpu='--gpus' in tokens, private='--shm-size' in tokens,
                   user='--user' in tokens, loopback=tokens[tokens.index('-p')+1].startswith('127.0.0.1:'),
                   threads=next(x.split('=',1)[1] for x in tokens if x.startswith('OMP_NUM_THREADS=')))
        assert (row['gpu'],row['private'],row['user']) == (gpu,private,user)
        assert ('--ipc=host' in tokens) != private
        rows.append(row)
    (args.out/'commands.txt').write_text(''.join(commands))
    output = 'gpu_request private_shm explicit_user loopback omp_threads\n'+''.join(
        f"{r['gpu']} {r['private']} {r['user']} {r['loopback']} {r['threads']}\n" for r in rows)
    return finish(args, '30', rows, output, ['code/nvidia/run_container.sh'],
                  dict(containers_started=0, images_pulled=0))

if __name__ == '__main__':
    main()
