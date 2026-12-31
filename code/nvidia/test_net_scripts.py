"""CPU-only checks for Chapter 27b. No containers or network settings changed."""
from pathlib import Path
import json
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = [ROOT / 'code/nvidia' / name for name in
           ('net_check.sh', 'transfer_bench.sh', 'tunnel.sh')]

@pytest.mark.parametrize('script', SCRIPTS, ids=lambda p: p.name)
def test_bash_syntax(script):
    subprocess.run(['bash', '-n', str(script)], check=True)
    assert script.stat().st_mode & 0o111

@pytest.mark.skipif(not shutil.which('docker'), reason='docker unavailable')
def test_compose_paths_and_exposure():
    if subprocess.run(['docker', 'compose', 'version'], capture_output=True).returncode:
        pytest.skip('Compose plugin unavailable')
    result = subprocess.run([
        'docker', 'compose', '--project-directory', str(ROOT / 'code/nvidia'),
        '-f', str(ROOT / 'code/nvidia/compose/compose.yaml'),
        '--env-file', str(ROOT / 'code/nvidia/compose/.env.example'),
        'config', '--format', 'json'], check=True, capture_output=True, text=True)
    config = json.loads(result.stdout)
    assert set(config['services']) == {'train', 'tensorboard', 'api'}
    for service in config['services'].values():
        assert service['container_name'].startswith('ch27b-')
        workspace = next(v for v in service['volumes'] if v['target'] == '/workspace')
        assert Path(workspace['source']).resolve() == ROOT
        assert workspace['read_only']
        for port in service.get('ports', []):
            assert port['host_ip'] == '127.0.0.1'
    assert config['services']['train']['depends_on']['api']['condition'] == 'service_healthy'

@pytest.mark.skipif(not shutil.which('ip') or not shutil.which('ss'), reason='iproute2 unavailable')
def test_net_check_report():
    result = subprocess.run([str(SCRIPTS[0])], cwd=ROOT, capture_output=True,
                            text=True, timeout=15, check=True)
    for heading in ('NETWORK CHECK', 'INTERFACES', 'ROUTES', 'DNS',
                    'LISTENING PORTS', 'REACHABILITY'):
        assert heading in result.stdout

@pytest.mark.parametrize('args', [['bad'], ['127.0.0.1:0'], ['127.0.0.1:65536']])
def test_net_check_rejects_bad_targets(args):
    result = subprocess.run([str(SCRIPTS[0]), *args], cwd=ROOT,
                            capture_output=True, timeout=15)
    assert result.returncode == 2

@pytest.mark.parametrize('args', [['open', '../escape', 'spark', '8888:localhost:8888'],
                                  ['open', 'badport', 'spark', '80:localhost:8000']])
def test_tunnel_rejects_unsafe_input(args, tmp_path):
    import os
    # RUNS_DIR keeps the per-name lock file out of work/chapters/ch27b/tunnels.
    result = subprocess.run([str(SCRIPTS[2]), *args], capture_output=True, timeout=5,
                            env={**os.environ, 'RUNS_DIR': str(tmp_path)})
    assert result.returncode == 2


def _isolated_script(name):
    """Run a copy from a temporary root, so mock-transport writes never touch runs/."""
    import tempfile
    scratch = tempfile.TemporaryDirectory(prefix='script-test-')
    root = Path(scratch.name)
    (root / 'code/nvidia').mkdir(parents=True)
    script = root / 'code/nvidia' / name
    shutil.copy2(ROOT / 'code/nvidia' / name, script)
    return scratch, root, script


def test_tunnel_open_list_close_contract():
    import os
    scratch, root, script = _isolated_script('tunnel.sh')
    with scratch:
        binary = root / 'bin'
        binary.mkdir()
        ssh = binary / 'ssh'
        # Simulate a control socket only; no SSH server or credential changes.
        ssh.write_text('''#!/usr/bin/env python3
import pathlib,sys
args=sys.argv[1:]
sock=pathlib.Path(args[args.index('-S')+1])
if '-O' in args:
    op=args[args.index('-O')+1]
    if op=='check': sys.exit(0 if sock.exists() else 1)
    if op=='exit': sock.unlink(); sys.exit(0)
assert '-M' in args and '-N' in args and '-f' in args
assert args[args.index('-L')+1]=='127.0.0.1:8888:localhost:8888'
sock.touch()
''')
        ssh.chmod(0o755)
        env = {**os.environ, 'PATH': str(binary) + ':' + os.environ['PATH']}
        def invoke(*args):
            return subprocess.run([str(script), *args], env=env, text=True,
                                  capture_output=True, check=True, timeout=5).stdout
        assert 'Opened ml' in invoke('open', 'ml', 'mock-host', '8888:localhost:8888')
        assert 'ml: active' in invoke('list')
        assert 'Closed ml' in invoke('close', 'ml')
        assert 'No named tunnels' in invoke('list')
        # Default state folder: the reader's lesson folder, never runs/27b.
        state = root / 'work/chapters/ch27b/tunnels'
        assert (state / 'ml.lock').is_file()
        assert not list(state.glob('*.sock'))
        assert not (root / 'runs').exists()


@pytest.mark.skipif(any(not shutil.which(c) for c in ('rsync', 'zstd', 'tar')),
                    reason='transfer tools unavailable')
def test_transfer_bench_four_methods_and_checksums():
    import os
    scratch, root, script = _isolated_script('transfer_bench.sh')
    with scratch:
        binary = root / 'bin'
        remote = root / 'remote'
        binary.mkdir(); remote.mkdir()
        source = root / 'sample.pt'
        source.write_bytes(bytes(range(256)) * 100)
        ssh = binary / 'ssh'
        # rsync itself is real. Only the SSH transport is replaced by a local
        # process in a distinct remote directory; tar/zstd remain real too.
        ssh.write_text('''#!/usr/bin/env python3
import os,subprocess,sys
args=sys.argv[1:]
while args and args[0].startswith('-'):
    args=args[2:] if args[0] in ('-o','-l','-p','-i') else args[1:]
assert args.pop(0)=='mock-host'
os.chdir(os.environ['TEST_REMOTE_ROOT'])
if len(args)==1: sys.exit(subprocess.run(['bash','-c',args[0]]).returncode)
os.execvp(args[0],args)
''')
        scp = binary / 'scp'
        scp.write_text('''#!/usr/bin/env python3
import os,pathlib,shutil,sys
source,destination=sys.argv[-2:]
host,path=destination.split(':',1)
assert host=='mock-host'
shutil.copy2(source,pathlib.Path(os.environ['TEST_REMOTE_ROOT'])/path)
''')
        ssh.chmod(0o755); scp.chmod(0o755)
        env = {**os.environ, 'PATH': str(binary)+':'+os.environ['PATH'],
               'TEST_REMOTE_ROOT': str(remote)}
        result = subprocess.run([str(script), str(source), 'mock-host'], env=env,
                                text=True, capture_output=True, check=True, timeout=15)
        rows = [line.split('\t') for line in result.stdout.splitlines()
                if line.startswith(('scp\t','rsync\t','rsync-z\t','tar-zstd\t'))]
        assert [row[0] for row in rows] == ['scp','rsync','rsync-z','tar-zstd']
        assert all(float(row[1]) > 0 and float(row[2]) > 0 and row[3]=='OK' for row in rows)
        copies = list(remote.glob('file.transformer/work/chapters/ch27b/transfer-*/*/sample.pt'))
        assert len(copies) == 4
        assert all(copy.read_bytes() == source.read_bytes() for copy in copies)
        assert not (remote / 'file.transformer/runs').exists() and not (root / 'runs').exists()
        # RUNS_DIR names another folder on both sides; an absolute or escaping value is refused.
        subprocess.run([str(script), str(source), 'mock-host'], env={**env, 'RUNS_DIR': 'runs/27b'},
                       text=True, capture_output=True, check=True, timeout=15)
        assert len(list(remote.glob('file.transformer/runs/27b/transfer-*/*/sample.pt'))) == 4
        for bad in ('/tmp/x', '../x'):
            refused = subprocess.run([str(script), str(source), 'mock-host'], env={**env, 'RUNS_DIR': bad},
                                     capture_output=True, timeout=15)
            assert refused.returncode == 2
