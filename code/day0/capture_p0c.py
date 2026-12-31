"""Author's scoped evidence capture. GPU commands individually hold the shared lock."""
import argparse
import json
import os
import pathlib
import shlex
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / 'work/day0'
ENV = dict(os.environ, OMP_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1')


def run(key, command):
    print(key, flush=True)
    proc = subprocess.run(command, shell=True, executable='/bin/bash', cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=350)
    record = dict(command=command, stdout=proc.stdout, stderr=proc.stderr, exit_code=proc.returncode)
    (OUT / (key + '.json')).write_text(json.dumps(record, indent=2) + '\n')
    print(proc.stdout + proc.stderr, end='', flush=True)
    print(f'[exit {proc.returncode}]', flush=True)
    return proc.returncode


def gpu():
    run('gpu_smi', 'nvidia-smi')
    run('gpu_list', 'nvidia-smi -L')
    run('gpu_free', 'free -g')
    run('gpu_uptime', 'uptime')
    prefix = 'flock ~/file.transformer/.gpu.lock timeout 300 env OMP_NUM_THREADS=4 .venv/bin/python code/day0/gpu_hello.py '
    for mode in ['info', 'transfer', 'timing', 'memory', 'oom']:
        run('gpu_' + mode, prefix + '--mode ' + mode)
    run('gpu_bench', prefix + '--sizes 1024 2048 4096')
    run('gpu_dmon', 'nvidia-smi dmon -c 5')
    run('gpu_cpu', 'CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 .venv/bin/python code/day0/gpu_hello.py --mode cpu')
    run('gpu_train', 'flock ~/file.transformer/.gpu.lock timeout 300 env OMP_NUM_THREADS=4 timeout 30 .venv/bin/python -u code/02_train_reverse_task.py')
    run('gpu_after', 'nvidia-smi')


def docker():
    names = ['day0-hello', 'day0-shell', 'day0-sleeper', 'day0-python', 'day0-owner', 'day0-web', 'day0-client', 'day0-startup']
    for name in names:
        existing = subprocess.check_output(['docker', 'ps', '-aq', '--filter', 'name=^/' + name + '$']).strip()
        if existing:
            raise SystemExit(f'{name} exists; inspect collision before using it')
    comp = 'docker compose -f code/day0/compose/compose.yaml '
    try:
        run('docker_version', "docker version --format '{{.Client.Version}} / {{.Server.Version}}'")
        run('docker_compose_version', 'docker compose version')
        run('docker_images', "docker images --format '{{.Repository}}:{{.Tag}}'")
        run('docker_info', 'docker info --format "{{.Name}} {{.Architecture}} {{.DefaultRuntime}} {{json .CDISpecDirs}} {{json .DiscoveredDevices}}"')
        run('docker_pull', 'docker pull hello-world')
        run('docker_hello', 'docker run --rm --name day0-hello hello-world')
        run('docker_shell', "docker run --rm --name day0-shell alpine:3 sh -c 'printf \"alpine shell ready\\n\"'")
        run('docker_run', "docker run -d --name day0-sleeper alpine:3 sh -c 'echo day0-ready; exec sleep 90'")
        run('docker_ps', "docker ps --filter name=day0-sleeper --format '{{.Names}} {{.Image}}'")
        run('docker_logs', 'docker logs day0-sleeper')
        run('docker_exec', "docker exec day0-sleeper sh -c 'printf \"second process\\n\"'")
        run('docker_stop', 'docker stop day0-sleeper')
        run('docker_stopped', "docker ps -a --filter name=day0-sleeper --format '{{.Names}} {{.State}}'")
        run('docker_rm', 'docker rm day0-sleeper')
        run('docker_mount', 'docker run --rm --name day0-python -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD:/workspace:ro" -w /workspace python:3.12-slim python code/day0/container_probe.py')
        run('docker_ids', 'id -u; id -g')
        run('docker_owner', 'docker run --rm --name day0-owner --user "$(id -u):$(id -g)" -v "$PWD/runs/day0:/out" python:3.12-slim python -c "from pathlib import Path; Path(\'/out/owner.txt\').write_text(\'host-owned\\n\')"')
        run('docker_owner_stat', "stat -c '%U:%G %n' runs/day0/owner.txt")
        run('docker_build', 'BUILDX_CONFIG="$PWD/runs/day0/buildx" docker build --pull=false -t day0-python:primer code/day0/compose')
        run('docker_build_inspect', "docker image inspect day0-python:primer --format '{{.Config.User}} {{.Config.WorkingDir}}'")
        run('docker_config', comp + 'config --services')
        run('docker_up', comp + 'up -d --wait')
        run('docker_compose_ps', comp + "ps --format '{{.Name}} {{.Service}} {{.State}}'")
        # curl readiness includes Alpine package download; bounded and checks actual HTTP.
        run('docker_client_wait', "timeout 60 sh -c 'until docker logs day0-client 2>/dev/null | grep -q \"two containers talked\"; do sleep 1; done'")
        run('docker_client_logs', comp + 'logs --no-log-prefix client')
        run('docker_host_curl', 'curl --fail --silent --show-error http://127.0.0.1:8765/')
        run('docker_compose_exec', comp + 'exec -T web python -c "import os; print(os.getcwd())"')
        run('docker_web_logs', comp + 'logs --no-log-prefix web')
        run('docker_down', comp + 'down')
        run('docker_bench', '.venv/bin/python code/day0/startup_bench.py')
    finally:
        subprocess.run(shlex.split(comp + 'down'), cwd=ROOT, capture_output=True)
        for name in names:
            subprocess.run(['docker', 'rm', '-f', name], capture_output=True)
        subprocess.run(['docker', 'image', 'rm', 'day0-python:primer'], capture_output=True)
    run('docker_cleanup', "docker ps -a --filter name=day0- --format '{{.Names}}'; docker network ls --filter name=day0-compose --format '{{.Name}}'")
    run('docker_final_images', "docker images --format '{{.Repository}}:{{.Tag}}'")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--docker', action='store_true')
    args = p.parse_args()
    if args.gpu:
        gpu()
    if args.docker:
        docker()
