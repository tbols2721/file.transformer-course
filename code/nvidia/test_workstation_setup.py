"""Workstation deliverable contracts: preservation, idempotency, secrets, syntax."""
import configparser
import os
from pathlib import Path
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[2]
DOT = ROOT / 'code/nvidia/dotfiles'

def test_all_bash_scripts_parse():
    scripts = sorted((ROOT / 'code/nvidia').rglob('*.sh'))
    assert scripts
    for script in scripts:
        subprocess.run(['bash', '-n', str(script)], check=True, capture_output=True)

def test_installer_preserves_home_and_is_idempotent(tmp_path):
    home = tmp_path / 'home'
    home.mkdir()
    (home/'.bashrc').write_text('# owner\nexport OWNER_VALUE=kept\n')
    (home/'.gitconfig').write_text('[user]\n name = Original\n')
    (home/'.profile').write_text('never change\n')
    ssh = home/'.ssh'
    ssh.mkdir()
    (ssh/'config').write_text('Host original\n')
    env = dict(os.environ, HOME=str(home), SPARK_DOTFILES_BACKUP=str(tmp_path/'backups'))
    cmd = ['bash', str(DOT/'install_dotfiles.sh')]
    before = (home/'.bashrc').read_bytes()
    dry = subprocess.run(cmd+['--dry-run'], env=env, check=True, text=True, capture_output=True)
    assert 'DRY RUN' in dry.stdout and (home/'.bashrc').read_bytes() == before
    subprocess.run(cmd, env=env, check=True, capture_output=True)
    first = {p.name:p.read_bytes() for p in home.iterdir() if p.is_file()}
    repeat = subprocess.run(cmd, env=env, check=True, text=True, capture_output=True)
    assert '0 files changed' in repeat.stdout
    assert first == {p.name:p.read_bytes() for p in home.iterdir() if p.is_file()}
    assert first['.bashrc'].count(b'# >>> Spark tutorial 28b >>>') == 1
    assert b'HISTSIZE' not in first['.bashrc']
    assert first['.profile'] == b'never change\n'
    assert (ssh/'config').read_text() == 'Host original\n'
    assert first['.gitconfig'] == b'[user]\n name = Original\n'
    backup = next(line.split('BACKUP ',1)[1] for line in subprocess.run(cmd+['--full'],env=env,check=True,text=True,capture_output=True).stdout.splitlines() if line.startswith('BACKUP '))
    assert Path(backup).read_bytes() == first['.bashrc']
    assert Path(backup).is_relative_to(tmp_path/'backups')   # never under runs/ in a test

def test_print_env_redacts_credentials():
    env = dict(os.environ, HF_TOKEN='test-secret-not-real', WANDB_API_KEY='other-secret', UV_INDEX_URL='https://user:secret@example.test/simple')
    out = subprocess.check_output([sys.executable,str(ROOT/'code/nvidia/print_env.py')],env=env,text=True)
    assert 'test-secret-not-real' not in out and 'other-secret' not in out
    assert 'user:secret' not in out
    assert 'CUDA_HOME' in out and '<set: redacted>' in out

def test_service_and_project_parse():
    cfg = configparser.ConfigParser(interpolation=None, strict=False)
    cfg.read(ROOT/'code/nvidia/jupyter.service')
    assert set(cfg.sections()) == {'Unit','Service','Install'}
    assert '--ip=127.0.0.1' in cfg['Service']['ExecStart']
    assert 'port_retries=0' in cfg['Service']['ExecStart']
    project = tomllib.loads((ROOT/'code/nvidia/pyproject.example.toml').read_text())
    assert project['tool']['uv']['index'][0]['explicit'] is True

def test_installer_refuses_bad_marker(tmp_path):
    (tmp_path/'.bashrc').write_text('# >>> Spark tutorial 28b >>>\n')
    r = subprocess.run(['bash',str(DOT/'install_dotfiles.sh')],env=dict(os.environ,HOME=str(tmp_path)),capture_output=True)
    assert r.returncode != 0
    assert (tmp_path/'.bashrc').read_text() == '# >>> Spark tutorial 28b >>>\n'

def test_queue_preserves_arguments_and_job_status(tmp_path):
    """No GPU workload: exercise the trusted queue with one printf command."""
    import shutil
    scripts = tmp_path/'code/nvidia'
    scripts.mkdir(parents=True)
    queue_script = scripts/'gpuq'
    shutil.copyfile(ROOT/'code/nvidia/gpuq', queue_script)
    subprocess.run(['bash','-n',str(queue_script)],check=True)
    subprocess.run(['bash',str(queue_script),'submit','printf','%s\\n','a b; literal'],check=True,capture_output=True)
    subprocess.run(['bash',str(queue_script),'run-next'],check=True,capture_output=True)
    queue = tmp_path/'runs/gpuq'
    assert next(queue.glob('*.log')).read_text() == 'a b; literal\n'
    assert next(queue.glob('*.status')).read_text() == '0\n'
    assert not list(queue.glob('*.job'))

def test_waiter_deadline_and_cleanup_boundary(tmp_path):
    log = tmp_path/'worker.log'
    log.write_text('DONE\n')
    waiter = ROOT/'code/nvidia/wait_for.sh'
    subprocess.run(['bash',str(waiter),str(log),'DONE','2'],check=True,capture_output=True)
    r = subprocess.run(['bash',str(waiter),str(log),'MISSING','1'],capture_output=True,timeout=5)
    assert r.returncode == 124
    # first_hour deliberately places pytest's tmp_path under repo/runs; use
    # a guaranteed external directory to test rejection in either environment.
    import tempfile
    with tempfile.TemporaryDirectory(prefix='spark28b-boundary-', dir='/tmp') as external:
        external_log = Path(external)/'keep.log'
        external_log.write_text('keep\n')
        r = subprocess.run(['bash',str(ROOT/'code/nvidia/preview_old_logs.sh'),external,'--delete'],capture_output=True)
        assert r.returncode != 0 and external_log.read_text() == 'keep\n'

def test_installer_warns_when_login_shell_skips_bashrc(tmp_path):
    """The Spark's ~/.bash_profile (ngc-cli PATH, cargo env) shadows ~/.profile and never sources ~/.bashrc."""
    def dry(files):
        home = tmp_path/str(len(list(tmp_path.iterdir())))
        home.mkdir()
        (home/'.bashrc').write_text('# owner\n')
        for name, text in files.items():
            (home/name).write_text(text)
        out = subprocess.run(['bash', str(DOT/'install_dotfiles.sh'), '--dry-run'], env=dict(os.environ, HOME=str(home)),
                             check=True, text=True, capture_output=True).stdout
        assert not (home/'.bash_profile').exists() or (home/'.bash_profile').read_text() == files.get('.bash_profile')
        return 'WARNING' in out and '[ -f ~/.bashrc ] && . ~/.bashrc' in out
    ubuntu_profile = 'if [ -f "$HOME/.bashrc" ]; then\n\t. "$HOME/.bashrc"\nfi\n'
    spark_profile = 'export PATH="$PATH:/home/u/ngc-cli"\n. "$HOME/.cargo/env"\n'
    assert dry({'.bash_profile': spark_profile, '.profile': ubuntu_profile})
    assert dry({'.bash_profile': '# . ~/.bashrc\n'})
    assert not dry({'.bash_profile': spark_profile + '[ -f ~/.bashrc ] && . ~/.bashrc\n'})
    assert not dry({'.profile': ubuntu_profile})
    assert not dry({'.bash_profile': 'source ~/.profile\n', '.profile': ubuntu_profile})
