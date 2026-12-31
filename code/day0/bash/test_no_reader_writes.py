"""The bash course scripts write to BASH_COURSE_OUT when it is set, so tests never touch the
reader's work/day0/bash. Before 2026-12-08 the templates hard-coded that folder and one test run
left demo.lock, setup-demo/config, launches/, sweeps/ and tmp/ there."""
from pathlib import Path
import os
import shutil
import subprocess
import pytest

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
READER = ROOT / 'work/day0/bash'
WRITERS = ['launch_v2.sh', 'sweep_v2.sh', 'orchestrate_v2.sh', 'templates/idempotent_setup.sh',
           'templates/lock_wrapper.sh', 'templates/nohup_job.sh', 'templates/sync_dry_run.sh']


def snapshot(folder):
    """Every entry under a folder with its modification time; {} when the folder is absent."""
    folder = Path(folder)
    if not folder.exists():
        return {}
    return {str(p.relative_to(folder)): p.lstat().st_mtime_ns for p in [folder, *folder.rglob('*')]}


def run(script, *args, out, cwd=ROOT):
    env = {**os.environ, 'OMP_NUM_THREADS': '4', 'LC_ALL': 'C', 'PYTHONDONTWRITEBYTECODE': '1'}
    env.pop('BASH_COURSE_OUT', None)
    if out is not None:
        env['BASH_COURSE_OUT'] = str(out)
    return subprocess.run(['bash', str(script), *args], text=True, capture_output=True, cwd=cwd, env=env, timeout=30)


def test_every_writer_honours_the_override_and_leaves_the_reader_folder_alone(tmp_path):
    before = snapshot(READER)
    out = tmp_path / 'course-out'
    for name in ('idempotent_setup', 'lock_wrapper', 'nohup_job', 'sync_dry_run', 'report', 'scheduled'):
        done = run(BASE / f'templates/{name}.sh', out=out)
        assert done.returncode == 0, (name, done.stderr)
    done = run(BASE / 'launch_v2.sh', '--execute', '-r', 'guard-test', '--', 'printf', 'ok\n', out=out)
    assert done.returncode == 0 and str(out / 'launches') in done.stderr, done.stderr
    done = run(BASE / 'sweep_v2.sh', '--execute', '--cpu-demo', '--steps', '7', '--', '0.000123', out=out)
    assert done.returncode == 0, done.stderr
    assert (out / 'setup-demo/config').read_text() == 'threads=4\n'
    assert (out / 'demo.lock').exists() and any((out / 'launches').iterdir()) and any((out / 'sweeps').iterdir())
    assert snapshot(READER) == before


def test_without_the_override_a_script_writes_its_own_checkouts_work_folder(tmp_path):
    # Negative control in a throwaway checkout: the default is <checkout>/work/day0/bash, and
    # snapshot() sees the write. This is the write the override keeps out of the real tree.
    template = tmp_path / 'code/day0/bash/templates/idempotent_setup.sh'
    template.parent.mkdir(parents=True)
    shutil.copy(BASE / 'templates/idempotent_setup.sh', template)
    reader = tmp_path / 'work/day0/bash'
    before = snapshot(reader)
    done = run(template, out=None, cwd=tmp_path)
    assert done.returncode == 0 and done.stdout == 'threads=4\n'
    assert snapshot(reader) != before and (reader / 'setup-demo/config').exists()
    assert not (tmp_path / 'runs').exists()


@pytest.mark.parametrize('name', WRITERS)
def test_reader_folder_is_only_the_fallback_of_the_override(name):
    text = (BASE / name).read_text()
    code = [line for line in text.splitlines() if 'work/day0/bash' in line and not line.lstrip().startswith('#')]
    assert code, name
    for line in code:
        assert 'course_out=${BASH_COURSE_OUT:-$' in line and line.rstrip().endswith('/work/day0/bash}'), (name, line)
    assert 'runs/day0_bash' not in text


def test_no_other_course_script_names_a_tree_folder_to_write():
    listed = {BASE / name for name in WRITERS}
    for script in sorted(BASE.rglob('*.sh')):
        if script in listed or 'drills' in script.parts:
            continue
        text = script.read_text()
        assert 'work/day0/bash' not in text and 'runs/day0_bash' not in text, script.relative_to(BASE)


def test_template_generator_reproduces_the_templates_on_disk():
    # make_assets.py rewrites templates/*.sh; a stale generator would bring the hard-coded folder back.
    source = (BASE / 'make_assets.py').read_text()
    head = source[:source.index('for name, body in templates.items()')]
    scope = {'__file__': str(BASE / 'make_assets.py')}
    exec(compile(head, 'make_assets head', 'exec'), scope)
    assert len(scope['templates']) == 11
    for name, body in scope['templates'].items():
        assert (BASE / f'templates/{name}.sh').read_text() == scope['HEADER'] + body, name


def test_the_course_tests_set_the_override_before_they_run_anything():
    text = (BASE / 'test_bash_course.py').read_text()
    assert "os.environ['BASH_COURSE_OUT']=str(_OUT)" in text and "tempfile.mkdtemp(" in text
    assert "'BASH_COURSE_OUT':str(_OUT)" in text
    assert "ROOT/'work/day0/bash" not in text
    checks = (BASE / 'checks.py').read_text()
    assert "os.environ.get('BASH_COURSE_OUT', REPO/'work/day0/bash')" in checks
