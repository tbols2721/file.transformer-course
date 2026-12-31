"""Optional host diagnostics must not prevent the synthetic statistics exercise."""
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
COURSE = ROOT / 'courses/missing_semester'
SCRIPT = COURSE / 'solutions/04_data-wrangling/04-04.sh'
EXPECTED = 'boots: 10 mean: 5.95 median: 6.05 max: 10.0'


def run_exercise(tmp_path, journal_body, course=COURSE):
    executable = tmp_path / 'journalctl'
    executable.write_text(f'#!{sys.executable}\n' + journal_body)
    executable.chmod(0o755)
    return subprocess.run(
        ['bash', str(SCRIPT)], capture_output=True, text=True, timeout=10,
        env={**os.environ, 'COURSE': str(course), 'PY': sys.executable,
             'PATH': str(tmp_path) + os.pathsep + os.environ['PATH']},
    )


@pytest.mark.parametrize('status', [1, 124, 127])
def test_unavailable_journal_preserves_fixture_analysis(tmp_path, status):
    result = run_exercise(tmp_path, f'import sys; print("journal diagnostic"); sys.exit({status})\n')
    assert result.returncode == 0, result.stderr
    assert f'Host boot journal unavailable (exit {status})' in result.stderr
    assert 'synthetic fixture, not host measurements' in result.stdout
    assert EXPECTED in result.stdout


def test_large_journal_is_consumed_but_display_is_bounded(tmp_path):
    result = run_exercise(tmp_path, 'import sys; sys.stdout.write("boot entry\\n" * 30000)\n')
    assert result.returncode == 0, result.stderr
    assert result.stdout.count('boot entry\n') == 8
    assert EXPECTED in result.stdout
    assert 'unavailable' not in result.stderr


def test_bad_fixture_still_fails(tmp_path):
    course = tmp_path / 'course'
    (course / 'assets').mkdir(parents=True)
    stats = course / 'solutions/04_data-wrangling/boot_stats.py'
    stats.parent.mkdir(parents=True)
    shutil.copyfile(COURSE / 'solutions/04_data-wrangling/boot_stats.py', stats)
    (course / 'assets/boot-times.txt').write_text('not a duration\n')
    result = run_exercise(tmp_path, 'raise SystemExit(1)\n', course=course)
    assert result.returncode != 0
    assert 'ValueError' in result.stderr


def cleanup_stalled_journal(process, marker):
    # Popen must use start_new_session=True. Kill the isolated group even when
    # its parent has exited: a descendant may still hold the capture pipes open.
    # GNU timeout puts the journal in a separate group. Kill our recorded
    # stub regardless of whether the shell has already exited.
    if marker.exists():
        try:
            os.kill(int(marker.read_text()), signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return process.communicate(timeout=3)


@pytest.mark.parametrize('ignore_term, status', [(False, 124), (True, 137)])
def test_stalled_journal_is_terminated_and_fixture_analysis_continues(tmp_path, ignore_term, status):
    marker = tmp_path / 'journal.pid'
    executable = tmp_path / 'journalctl'
    executable.write_text(
        f'#!{sys.executable}\nimport os, signal, time\n'
        + ('signal.signal(signal.SIGTERM, signal.SIG_IGN)\n' if ignore_term else '')
        + f'with open({str(marker)!r}, "w") as f: f.write(str(os.getpid()))\n'
        + 'time.sleep(60)\n'
    )
    executable.chmod(0o755)
    process = subprocess.Popen(
        ['bash', str(SCRIPT)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        start_new_session=True,
        env={**os.environ, 'COURSE': str(COURSE), 'PY': sys.executable,
             'PATH': str(tmp_path) + os.pathsep + os.environ['PATH']},
    )
    try:
        stdout, stderr = process.communicate(timeout=12)
    finally:
        cleanup_stalled_journal(process, marker)
    assert marker.exists(), 'the real journal stub must have started'
    assert process.returncode == 0, stderr
    assert f'Host boot journal unavailable (exit {status})' in stderr
    assert EXPECTED in stdout


def test_cleanup_releases_pipes_after_parent_exits(tmp_path):
    marker = tmp_path / 'orphan.pid'
    # The parent exits only after its child has inherited both output pipes.
    program = (
        'import os, time\n'
        'read_fd, write_fd = os.pipe()\n'
        'if os.fork() == 0:\n'
        '    os.close(read_fd)\n'
        f'    with open({str(marker)!r}, "w") as f: f.write(str(os.getpid()))\n'
        '    os.write(write_fd, b"ready"); os.close(write_fd)\n'
        '    time.sleep(60)\n'
        'else:\n'
        '    os.close(write_fd); os.read(read_fd, 5); os.close(read_fd)\n'
    )
    process = subprocess.Popen(
        [sys.executable, '-c', program], stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    try:
        assert process.wait(timeout=3) == 0
        assert marker.exists()
        with pytest.raises(subprocess.TimeoutExpired):
            process.communicate(timeout=0.1)
        assert cleanup_stalled_journal(process, marker) == ('', '')
    finally:
        # Independent cleanup also bounds a failing regression of the helper.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.communicate(timeout=3)


def test_cleanup_terminates_journal_in_timeout_process_group(tmp_path):
    import time
    marker = tmp_path / 'journal.pid'
    journal = tmp_path / 'journal.py'
    journal.write_text(
        'import os, signal, time\n'
        'signal.signal(signal.SIGTERM, signal.SIG_IGN)\n'
        f'with open({str(marker) + ".tmp"!r}, "w") as f: f.write(str(os.getpid()))\n'
        f'os.rename({str(marker) + ".tmp"!r}, {str(marker)!r})\n'
        'time.sleep(60)\n'
    )
    process = subprocess.Popen(
        ['bash', '-c', 'timeout 30 "$1" "$2" | sed -n "1,8p"',
         'bash', sys.executable, str(journal)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 3
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert marker.exists(), 'the journal stub must have started'
        assert os.getpgid(int(marker.read_text())) != process.pid
        cleanup_stalled_journal(process, marker)
        assert process.returncode is not None
    finally:
        # Independently clean both groups even if the helper regresses.
        if marker.exists():
            try:
                os.kill(int(marker.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.communicate(timeout=3)


def test_exercise_page_and_provenance_match_the_script():
    """The lesson shows the body that runs and an output that carries the fixture label."""
    import json
    body = SCRIPT.read_text().split('set -euo pipefail\n', 1)[1]
    page = (COURSE / 'exercises/04_data-wrangling.md').read_text()
    assert '```bash\n' + body + '```' in page
    manifest = json.loads((COURSE / 'provenance/manifest.json').read_text())
    commands = [e['command'] for lecture in manifest['lectures'] for e in lecture['exercises']
                if e['id'] == '04-04']
    assert commands == [body]
    recorded = json.loads((COURSE / 'provenance/solution-runs.json').read_text())['04-04']
    assert recorded['returncode'] == 0 and recorded['stderr'] == ''
    assert recorded['stdout'].endswith(
        'Boot statistics below use the synthetic fixture, not host measurements.\n' + EXPECTED + '\n')
    assert '```text\n' + recorded['stdout'] + '```' in page
