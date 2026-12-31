"""Offline behavioural tests; every write uses a temporary learner portfolio."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location('lesson', HERE / 'lesson.py')
lesson = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lesson)


@pytest.fixture
def root(tmp_path):
    (tmp_path / 'tutorial').mkdir()
    (tmp_path / 'work/chapters').mkdir(parents=True)
    (tmp_path / 'code/research').mkdir(parents=True)
    (tmp_path / '.venv/bin').mkdir(parents=True)
    (tmp_path / '.venv/bin/python').symlink_to(sys.executable)
    for name in ('research_log_template.md', 'notes_template.md'):
        shutil.copy(HERE / name, tmp_path / 'code/research' / name)
    shutil.copy(HERE / 'fixtures/99_terminal_fixture.md', tmp_path / 'tutorial/99_terminal_fixture.md')
    (tmp_path / 'tutorial/00_START_HERE.md').write_text('[Fixture](99_terminal_fixture.md)\n')
    return tmp_path


def cli(root, *args, stdin=''):
    return subprocess.run([sys.executable, str(HERE / 'lesson.py'), *args, '--root', str(root)],
                          input=stdin, text=True, capture_output=True,
                          env=dict(os.environ, OMP_NUM_THREADS='4'), timeout=20)


def predicted(root):
    folder = lesson.starter.start('ch99', root=root)
    (folder / 'log.md').write_text('Prediction: 105\nPrediction score: near\n')
    return folder


@pytest.mark.parametrize(('name', 'count'), [
    ('07_transformer_architecture.md', 24),
    ('00_bash_fluency.md', 22),
    ('00_phd_research_2_the_craft_of_doctoral_research.md', 59),
])
def test_real_section_counts(name, count):
    sections = lesson.split_sections((ROOT / 'tutorial' / name).read_text())
    assert len(sections) == count
    assert any('🔬' in s.title for s in sections)
    assert any('📓' in s.title for s in sections)


def test_headings_inside_fences_are_not_sections():
    text = '# Intro\n## First\n````bash\n### hidden\n```\n## hidden too\n````\n### Last\ntext'
    assert [s.title for s in lesson.split_sections(text)] == ['Intro', 'First', 'Last']


def test_print_is_read_only_and_gate_blocks_jump_and_run(root):
    intro = cli(root, 'ch99', '--print-section', '1')
    assert intro.returncode == 0 and 'short introduction' in intro.stdout
    assert not (root / 'work/chapters/ch99').exists()
    for args in [('--print-section', '3'), ('--print-section', '6'), ('--run-section', '3', '--yes')]:
        out = cli(root, 'ch99', *args)
        assert out.returncode == 2, out.stderr
        assert 'Predict: will' in out.stdout
        assert 'value=100' not in out.stdout
        assert 'value=105' not in out.stdout
    folder = root / 'work/chapters/ch99'
    (folder / 'log.md').write_text('Prediction: 105\n')
    out = cli(root, 'ch99', '--print-section', '3')
    assert out.returncode == 0 and 'value=100' in out.stdout


@pytest.mark.parametrize('log', ['Prediction:', 'Prediction: ____', 'Prediction score: hit',
    'Prediction (write before running, numeric threshold and scope):\nSetup: foo',
    'Prediction: (a) / (b): __', 'Prediction: TODO'])
def test_empty_prediction(log):
    assert not lesson.field(log, 'Prediction')


def test_scaffold_prediction_and_reread(root):
    folder = predicted(root)
    sections = lesson.split_sections((root / 'tutorial/99_terminal_fixture.md').read_text())
    assert lesson.gate(sections, 2, folder) is None
    (folder / 'log.md').write_text('Prediction (write before running, numeric threshold and scope): 100\n')
    assert lesson.gate(sections, 2, folder) is None
    (folder / 'log.md').write_text('Prediction: \n')
    assert lesson.gate(sections, 2, folder) is not None


def test_run_tees_output_compares_and_retains_reruns(root):
    folder = predicted(root)
    for _ in range(2):
        out = cli(root, 'ch99', '--run-section', '3', '--yes')
        assert out.returncode == 0, out.stderr
        assert 'within 10 %' in out.stdout and 'same' in out.stdout and 'different' in out.stdout
    assert (folder / 'raw/3-1.txt').read_text() == 'value=105 exact=2 mismatch=20\n'
    assert len(list((folder / 'raw').glob('3-1*.txt'))) == 2
    state = json.loads((folder / '.progress.json').read_text())
    assert len(state['runs']) == 2 and state['section'] == 2
    assert all(r['returncode'] == 0 for r in state['runs'])


def test_progress_roundtrip_and_bad_json(root):
    folder = predicted(root)
    state = lesson.load_progress(folder)
    state['section'] = 3
    lesson.save_progress(folder, state)
    assert lesson.load_progress(folder) == state
    (folder / '.progress.json').write_text('broken')
    with pytest.raises(ValueError, match='Cannot read'):
        lesson.load_progress(folder)


def test_list_and_check_status_journal(root):
    out = cli(root, 'list')
    assert 'ch99 · not started' in out.stdout
    folder = predicted(root)
    sections = lesson.split_sections((root / 'tutorial/99_terminal_fixture.md').read_text())
    state = lesson.load_progress(folder)
    lesson.check_lesson(sections, 'ch99', folder, state, root)
    assert lesson.load_progress(folder)['check']['passed']
    assert 'done-when PASS' in (root / 'work/journal.md').read_text()
    assert 'done-when passed' in cli(root, 'list').stdout
    (folder / 'log.md').write_text('Prediction: 1\n')
    lesson.check_lesson(sections, 'ch99', folder, state, root)
    assert not lesson.load_progress(folder)['check']['passed']
    assert 'done-when FAIL' in (root / 'work/journal.md').read_text()


@pytest.mark.parametrize(('source', 'expected'), [
    (r'\alpha \beta \gamma \delta \epsilon \theta \lambda \mu \pi \sigma \omega', 'α β γ δ ε θ λ μ π σ ω'),
    (r'\Gamma \Delta \Theta \Lambda \Sigma \Phi \Psi \Omega', 'Γ Δ Θ Λ Σ Φ Ψ Ω'),
    (r'\prod \cdot \leq \geq \infty \partial \nabla', '∏ · ≤ ≥ ∞ ∂ ∇'),
    (r'x^{2} + a_1', 'x² + a₁'), (r'\frac{a}{b}', '(a)/(b)'),
    (r'\mathbf{x}', 'x'), (r'\mystery{x}', r'\mystery{x}'),
    (r'x_{unknown}', r'x_{unknown}'), (r'\alphabeta', r'\alphabeta'),
    (r'\sum_{i=0}^{2} \alpha_i \times \sqrt{x}', '∑ᵢ₌₀² αᵢ × √{x}'),
])
def test_math_table(source, expected):
    assert lesson.latex_unicode(source) == expected


def test_math_leaves_shell_variables_alone():
    parts = list(lesson.renderables('```bash\necho "$HOME $PATH"\n```\n`$TERM` and $\\alpha$'))
    assert sum(isinstance(p, lesson.Panel) for p in parts) == 1
    assert parts[0].markup.startswith('```bash')


def test_figure_four_by_four():
    output = lesson.figure_text(HERE / 'fixtures/tiny.png', width=4)
    assert output.count('▀') == 8
    assert '\x1b[38;5;' in output and '\x1b[48;5;' in output
    assert len(output.splitlines()) == 2
    assert lesson.figure_text(HERE / 'fixtures/absent.png') .endswith('absent.png')


def test_labels_do_not_leak_and_reference_label_is_supported():
    text = '[run here]\n```bash\necho first\n```\n```text\nfirst\n```\n```bash\necho unlabelled\n```'
    assert len(list(lesson.run_blocks(text))) == 1
    text = '```bash\necho first\n```\nReference [run here]\n```text\nfirst\n```'
    assert next(lesson.run_blocks(text)).command == 'echo first\n'
    sections = lesson.split_sections((ROOT / 'tutorial/07_transformer_architecture.md').read_text())
    block = next(lesson.run_blocks(next(s.text for s in sections if '🔬' in s.title)))
    assert 'ch07_position_intervention.py' in block.command


def test_spark_and_long_work_need_explicit_y(root, monkeypatch):
    folder = predicted(root)
    state = lesson.load_progress(folder)
    monkeypatch.setattr(lesson, 'execute', lambda *a: pytest.fail('must not execute'))
    monkeypatch.setattr('builtins.input', lambda _: '')
    remote = lesson.Section('Remote', '[run on the Spark]\n```bash\necho hello\n```')
    lesson.run_section(remote, 0, folder, state, root, yes=True)
    lesson.run_section(remote, 0, folder, state, root, yes=True, spark=True)
    long = lesson.Section('Long', '[run here]\n```bash\ntimeout 11m echo hello\n```')
    lesson.run_section(long, 0, folder, state, root, yes=True)
    assert not state['runs']
    assert 'ssh learner@192.0.2.11' in lesson.execution_command(next(lesson.run_blocks(remote.text)))


def test_failure_exit_and_pipefail(root):
    folder = predicted(root)
    section = lesson.Section('Failure', '[run here]\n```bash\nfalse | cat\n```')
    state = lesson.load_progress(folder)
    assert lesson.run_section(section, 0, folder, state, root, yes=True) == 1
    assert state['runs'][0]['returncode'] == 1


def test_line_input_navigation_resume_and_end(root):
    folder = predicted(root)
    out = cli(root, 'ch99', stdin='g\n6\nq\n')
    assert out.returncode == 0 and 'Prediction scored: True' in out.stdout
    assert 'git add work/chapters/ch99 && git commit' in out.stdout
    assert lesson.load_progress(folder)['section'] == 5
    out = cli(root, 'ch99', stdin='q\n')
    assert 'ch99 · 6/6' in out.stdout


def test_invalid_section_and_unknown_id(root):
    for args in [('ch99', '--print-section', '0'), ('ch99', '--print-section', '200'), ('ch888',)]:
        assert cli(root, *args).returncode == 2


def test_next_uses_read_column_and_skips_passed(root):
    shutil.copy(root / 'tutorial/99_terminal_fixture.md', root / 'tutorial/98_other.md')
    (root / 'tutorial/00_START_HERE.md').write_text('[99](99_terminal_fixture.md) [98](98_other.md)')
    (root / 'tutorial/38_study_guide.md').write_text('### Path B: test\n[optional](99_terminal_fixture.md)\n| 1 | [98](98_other.md) | [99](99_terminal_fixture.md) |\n| 2 | [99](99_terminal_fixture.md) | other |')
    (root / 'work/journal.md').write_text('Study path: B\n')
    out = cli(root, 'next', '--print-section', '1')
    assert 'Next lesson: ch98' in out.stdout
    folder = lesson.starter.start('ch98', root=root)
    state = lesson.load_progress(folder)
    binding = lesson.completion_binding('ch98', root / 'tutorial/98_other.md', root)
    binding['stable_inputs'] = True
    state['check'] = {'passed': True, 'returncode': 0, 'command': binding['command'], 'completion': binding}
    lesson.save_progress(folder, state)
    assert 'Next lesson: ch99' in cli(root, 'next', '--print-section', '1').stdout


def test_phd_destination_and_catalogue_unique():
    assert lesson.work_path(ROOT, 'phd/2') == ROOT / 'work/phd/part2'
    lessons = lesson.catalogue(ROOT)
    assert 'day0/git' in lessons and 'phd/2' in lessons and 'ch07' in lessons
    expected = {p.resolve() for p in (ROOT / 'tutorial').glob('*.md')} - {ROOT / 'tutorial/00_START_HERE.md'}
    assert set(lessons.values()) == expected


def test_symlink_outputs_rejected(root, tmp_path):
    folder = predicted(root)
    (folder / 'raw').symlink_to(root / 'tutorial', target_is_directory=True)
    with pytest.raises(ValueError, match='stay inside'):
        lesson.safe_path(folder, 'raw/output.txt')


def test_workdir_required(tmp_path):
    out = cli(tmp_path, 'list')
    assert out.returncode == 2 and 'TUI BLOCKED: run workdir first' in out.stdout


def test_single_keys_and_terminal_restoration(root):
    import pty
    import select
    import termios
    import time
    master, slave = pty.openpty()
    old = termios.tcgetattr(slave)
    proc = subprocess.Popen([sys.executable, str(HERE / 'lesson.py'), 'ch99', '--root', str(root)],
                            stdin=slave, stdout=slave, stderr=slave,
                            env=dict(os.environ, TERM='xterm-256color', LINES='100', OMP_NUM_THREADS='4'))
    received = b''
    def until(needle):
        nonlocal received
        end = time.monotonic() + 5
        while needle not in received and time.monotonic() < end:
            if select.select([master], [], [], .1)[0]:
                received += os.read(master, 65536)
        assert needle in received, received.decode(errors='replace')
        received = received[received.index(needle) + len(needle):]
    try:
        until(b'q quit')
        os.write(master, b'n')
        until(b'Write a non-empty Prediction')
        until(b'q quit')
        os.write(master, b'q')
        assert proc.wait(timeout=5) == 0
        assert termios.tcgetattr(slave) == old
        assert lesson.load_progress(root / 'work/chapters/ch99')['section'] == 1
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        os.close(master)
        os.close(slave)


def test_optional_pillow_and_required_rich(monkeypatch):
    import builtins
    original = builtins.__import__
    def no_pillow(name, *args, **kwargs):
        if name == 'PIL':
            raise ImportError('fixture')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', no_pillow)
    image = HERE / 'fixtures/tiny.png'
    assert lesson.figure_text(image) == str(image)
    # -S excludes site packages without changing the environment or installing anything.
    out = subprocess.run([sys.executable, '-S', str(HERE / 'lesson.py'), 'list'], capture_output=True, text=True)
    assert out.returncode != 0 and 'needs rich' in out.stderr


def test_day0_prompt_hides_preceding_results(root):
    sections = lesson.split_sections('# Intro\n### 🔬 Do\nThe measured result is SECRET. Predict the count before running.\n\n```text\nSECRET OUTPUT\n```')
    text = lesson.gate(sections, 1, root / 'work/chapters/ch99')
    assert 'Predict the count before running' in text
    assert 'SECRET' not in text


def test_phd_starter_begin_hint(root, capsys):
    folder = lesson.starter.start('phd/2', root=root)
    assert folder == root / 'work/phd/part2'
    assert 'lesson.py phd/2' in capsys.readouterr().out


def test_long_sections_use_ansi_less(monkeypatch):
    import io
    class Terminal(io.StringIO):
        def isatty(self):
            return True
    monkeypatch.setattr(lesson.sys, 'stdout', Terminal())
    monkeypatch.setattr(lesson.sys, 'stdin', Terminal())
    monkeypatch.setattr(lesson.shutil, 'get_terminal_size', lambda *a: (60, 8))
    monkeypatch.setattr(lesson.shutil, 'which', lambda _: '/usr/bin/less')
    calls = []
    monkeypatch.setattr(lesson.subprocess, 'run', lambda command, **kw: calls.append((command, kw)))
    lesson.show('## Read\n\n' + '\n\n'.join('**Bold** paragraph.' for _ in range(20)), page=True)
    assert calls[0][0] == ['less', '-R', '-F', '-X']
    assert '\x1b[' in calls[0][1]['input']


def test_repository_study_routes_parse_without_writes(tmp_path):
    (tmp_path / 'work').mkdir()
    (tmp_path / 'tutorial').symlink_to(ROOT / 'tutorial', target_is_directory=True)
    lessons = lesson.catalogue(tmp_path)
    for route in 'ABCDMR':
        (tmp_path / 'work/journal.md').write_text('Study path: ' + route)
        path = lesson.reader_path(tmp_path, lessons)
        assert path and len(path) == len(set(path))


def test_editor_respects_command_options(root, monkeypatch):
    folder = predicted(root)
    monkeypatch.setenv('EDITOR', 'vi -n')
    calls = []
    monkeypatch.setattr(lesson.subprocess, 'run', lambda command, **kwargs: calls.append(command))
    lesson.edit(folder, 'log.md')
    assert calls == [['vi', '-n', str(folder / 'log.md')]]
    assert (folder / 'log.md').read_text().startswith('Prediction: 105')


def test_key_preserves_typeahead():
    import pty
    master, slave = pty.openpty()
    proc = None
    try:
        # Queue the key before raw mode starts. The default TCSAFLUSH loses it.
        os.write(master, b'q')
        proc = subprocess.Popen([sys.executable, '-c',
            'import lesson; assert lesson.key() == "q"'], cwd=HERE,
            stdin=slave, stdout=slave, stderr=slave,
            env=dict(os.environ, OMP_NUM_THREADS='4'))
        assert proc.wait(timeout=5) == 0
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        os.close(master)
        os.close(slave)


def course_state(text, index, read=None):
    sections = lesson.split_sections(text)
    state = {'section': index, 'read': read or [], 'runs': [], 'check': None}
    lesson.reconcile_progress(state, sections, existing=False)
    state['section'], state['read'] = index, list(read or [])
    return state


BASE = '# Course\n## Alpha\na\n## Beta\nb\n## Gamma\nc'


@pytest.mark.parametrize('revised', [
    '# Course\n## Added\nx\n## Alpha\na\n## Beta\nb\n## Gamma\nc',
    '# Course\n## Gamma\nc\n## Beta\nb\n## Alpha\na',
    '# Course\n## Beta\nb\n## Gamma\nc',
])
def test_revision_tracks_content_and_read_coverage(revised):
    state = course_state(BASE, 2, [1, 2])
    sections = lesson.split_sections(revised)
    assert 'matched' in lesson.reconcile_progress(state, sections)
    assert sections[state['section']].title == 'Beta'
    assert {sections[i].title for i in state['read']} == ({'Alpha', 'Beta'} & {s.title for s in sections})
    assert state['revision_history'][0]['section'] == 2
    assert state['revision_history'][0]['read'] == [1, 2]
    assert lesson.reconcile_progress(state, sections) == ''


@pytest.mark.parametrize('revised', [
    '# Course\n## Alpha\na\n## Gamma\nc',
    BASE.replace('Beta', 'Renamed'),
    BASE.replace('## Beta\nb', '## Beta\nedited'),
])
def test_changed_or_deleted_section_does_not_guess(revised):
    state = course_state(BASE, 2, [1, 2])
    assert 'no historical identity was guessed' in lesson.reconcile_progress(state, lesson.split_sections(revised))
    assert state['section'] == 0 and state['read'] == [1]


def test_duplicate_and_missing_headings():
    text = 'intro without heading\n## Same\na\n## Same\nb'
    state = course_state(text, 2, [1, 2])
    revised = 'intro without heading\n## Same\nb\n## Same\na'
    lesson.reconcile_progress(state, lesson.split_sections(revised))
    assert state['section'] == 1 and state['read'] == [1, 2]
    identical = '# Intro\n## Same\na\n## Same\na'
    state = course_state(identical, 2, [1, 2])
    assert lesson.reconcile_progress(state, lesson.split_sections(identical)) == ''
    assert state['section'] == 2
    assert 'ambiguous' in lesson.reconcile_progress(state, lesson.split_sections(identical + '\n## Added\nx'))
    assert state['section'] == 0 and state['read'] == []


@pytest.mark.parametrize('index', [2, -20, 200])
def test_legacy_migration_preserves_unknown_history(root, index):
    folder = predicted(root)
    original = {'section': index, 'read': [1, 2, 200], 'runs': [{'section': 2}],
                'check': {'passed': True}, 'custom': 'keep me'}
    path = folder / '.progress.json'
    path.write_text(json.dumps(original))
    before = path.read_bytes()
    assert 'prior check retained; lesson/readiness version unknown' in cli(root, 'list').stdout
    assert cli(root, 'ch99', '--print-section', '1').returncode == 0
    assert path.read_bytes() == before
    out = cli(root, 'ch99', stdin='q\n')
    assert 'historical section identity is unknown' in out.stdout
    migrated = lesson.load_progress(folder)
    assert migrated['legacy_progress'] == original
    assert migrated['section'] == 0 and migrated['read'] == [0]
    assert migrated['runs'] == original['runs'] and migrated['custom'] == 'keep me'
    assert 'historical section identity' not in cli(root, 'ch99', stdin='q\n').stdout


@pytest.mark.parametrize('change', [
    {'version': 3}, {'version': True}, {'section': True}, {'read': [{}]},
    {'version': 2, 'section_manifest': []}, {'check': []}, {'revision_history': {}}, {'check_history': {}},
])
def test_invalid_state_never_overwritten(root, change):
    folder = predicted(root)
    state = dict(section=0, read=[], runs=[], check=None)
    state.update(change)
    path = folder / '.progress.json'
    path.write_text(json.dumps(state))
    before = path.read_bytes()
    out = cli(root, 'ch99', stdin='q\n')
    assert out.returncode == 2 and 'Cannot read' in out.stderr
    assert path.read_bytes() == before


def test_stale_v2_indices_and_history_snapshot_independence():
    state = course_state(BASE, 200, [-1, 1, 200])
    state['runs'] = [{'section': 1}]
    lesson.reconcile_progress(state, lesson.split_sections(BASE))
    assert state['section'] == 0 and state['read'] == [1]
    state['runs'].append({'section': 0})
    assert state['revision_history'][0]['read'] == [-1, 1, 200]
    assert state['revision_history'][0]['runs'] == [{'section': 1}]


def test_revised_cli_navigation_and_read_only_modes(root):
    folder = predicted(root)
    source = root / 'tutorial/99_terminal_fixture.md'
    source.write_text(BASE)
    assert cli(root, 'ch99', stdin='n\nn\nq\n').returncode == 0
    source.write_text('# Course\n## Added\nx\n## Alpha\na\n## Beta\nb\n## Gamma\nc')
    path = folder / '.progress.json'
    before = path.read_bytes()
    assert cli(root, 'list').returncode == 0
    assert cli(root, 'ch99', '--print-section', '4').returncode == 0
    assert path.read_bytes() == before
    out = cli(root, 'ch99', stdin='p\nn\np\nn\nq\n')
    assert out.returncode == 0 and 'ch99 · 4/5 · Beta' in out.stdout
    state = lesson.load_progress(folder)
    assert state['section'] == 3 and state['read'] == [0, 2, 3]
    assert len(state['revision_history']) == 1


def test_atomic_save_failure_keeps_resume_record(root, monkeypatch):
    folder = predicted(root)
    state = course_state(BASE, 2, [1, 2])
    lesson.save_progress(folder, state)
    path = folder / '.progress.json'
    before = path.read_bytes()
    lesson.reconcile_progress(state, lesson.split_sections(BASE.replace('Beta', 'Renamed')))
    def interrupted(*args):
        raise KeyboardInterrupt
    monkeypatch.setattr(lesson.os, 'replace', interrupted)
    with pytest.raises(KeyboardInterrupt):
        lesson.save_progress(folder, state)
    assert path.read_bytes() == before
    assert lesson.load_progress(folder)['section'] == 2


def test_interrupted_session_resumes_revised_content(root, monkeypatch):
    folder = predicted(root)
    source = root / 'tutorial/99_terminal_fixture.md'
    source.write_text(BASE)
    assert cli(root, 'ch99', '--section', '3', stdin='q\n').returncode == 0
    source.write_text('# Course\n## Added\nx\n## Alpha\na\n## Beta\nb\n## Gamma\nc')
    args = type('Args', (), dict(print_section=None, run_section=None, section=None,
                                yes=False, spark=False))()
    monkeypatch.setattr(lesson, 'show', lambda *a, **kw: None)
    def interrupted():
        raise KeyboardInterrupt
    monkeypatch.setattr(lesson, 'key', interrupted)
    with pytest.raises(KeyboardInterrupt):
        lesson.open_lesson('ch99', source, args, root)
    assert lesson.load_progress(folder)['section'] == 3
    out = cli(root, 'ch99', stdin='q\n')
    assert out.returncode == 0 and 'ch99 · 4/5 · Beta' in out.stdout
    assert 'Course revised:' not in out.stdout


def test_old_run_history_never_relabelled_and_snapshots_are_frozen():
    state = course_state(BASE, 2, [2])
    state['runs'] = [{'section': 2, 'raw': '3-1.txt'}]
    revised = lesson.split_sections('# Course\n## Added\nx\n## Alpha\na\n## Beta\nb\n## Gamma\nc')
    lesson.reconcile_progress(state, revised)
    state['runs'].append({'section': 3, 'section_id': lesson.section_identity(revised[3])})
    assert state['runs'][0] == {'section': 2, 'raw': '3-1.txt'}
    assert state['revision_history'][0]['runs'] == [{'section': 2, 'raw': '3-1.txt'}]


@pytest.mark.parametrize('index', [1, 200])
def test_unchanged_manifest_preserves_stale_read_coverage_once(root, index):
    folder = predicted(root)
    original = course_state(BASE, index, [-1, 1, 200])
    original['runs'] = [{'section': 1}]
    lesson.save_progress(folder, original)
    state = lesson.load_progress(folder)
    sections = lesson.split_sections(BASE)
    assert 'previous record is retained' in lesson.reconcile_progress(state, sections)
    assert state['section'] == (index if index == 1 else 0)
    assert state['read'] == [1]
    assert state['revision_history'] == [original]
    lesson.save_progress(folder, state)
    resumed = lesson.load_progress(folder)
    assert lesson.reconcile_progress(resumed, sections) == ''
    assert len(resumed['revision_history']) == 1
    assert resumed['revision_history'][0] == original
    resumed['runs'].append({'section': 0})
    assert resumed['revision_history'][0]['runs'] == [{'section': 1}]


def pass_fixture(root):
    folder = predicted(root)
    source = root / 'tutorial/99_terminal_fixture.md'
    state = lesson.load_progress(folder)
    sections = lesson.split_sections(source.read_text())
    lesson.reconcile_progress(state, sections, existing=False)
    lesson.check_lesson(sections, 'ch99', folder, state, root, source=source)
    assert state['check']['passed'] and state['check']['completion']['stable_inputs']
    return folder, source, lesson.load_progress(folder)


def assert_current_status(root, state, source, current):
    binding = lesson.completion_binding('ch99', source, root)
    assert lesson.completion_status(state, binding)[0] is current
    listing = cli(root, 'list')
    assert listing.returncode == 0, listing.stderr
    assert ('done-when passed (current verified)' in listing.stdout) is current
    nxt = cli(root, 'next', '--print-section', '1')
    assert nxt.returncode == 0, nxt.stderr
    assert ('Every lesson on this path has a current verified done-when pass.' in nxt.stdout) is current
    assert ('Next lesson: ch99' in nxt.stdout) is (not current)


def test_current_pass_unchanged_and_read_only_queries(root):
    folder, source, state = pass_fixture(root)
    path = folder / '.progress.json'
    before = path.read_bytes()
    assert_current_status(root, state, source, True)
    assert cli(root, 'ch99', '--print-section', '1').returncode == 0
    assert path.read_bytes() == before
    assert lesson.load_progress(folder) == state
    assert (folder / state['check']['raw']).read_text() == 'ok\n'


@pytest.mark.parametrize('revision', ['teaching', 'command', 'helper', 'configuration', 'remove-check'])
def test_revisions_revisit_without_rewriting_pass_or_runs(root, revision):
    # Direct checker source changes must invalidate even an unchanged command.
    helper = root / 'code/research/readiness.py'
    helper.write_text('# Original readiness definition\n')
    folder, source, original = pass_fixture(root)
    path = folder / '.progress.json'
    before = path.read_bytes()
    if revision == 'teaching':
        source.write_text(source.read_text().replace('short introduction', 'revised teaching introduction'))
    elif revision == 'command':
        source.write_text(source.read_text().replace("print('ok')", "print('ok again')"))
    elif revision == 'helper':
        helper.write_text('# Changed readiness definition\n')
    elif revision == 'configuration':
        (root / 'pytest.ini').write_text('[pytest]\naddopts = -x\n')
    else:
        source.write_text(source.read_text().replace('Done when this prints ok:', 'An ordinary command:'))
    assert_current_status(root, original, source, False)
    assert 'prior pass retained' in cli(root, 'list').stdout
    assert path.read_bytes() == before
    assert lesson.load_progress(folder)['check'] == original['check']
    assert lesson.load_progress(folder)['runs'] == original['runs']


def test_pass_rerun_then_failure_retains_every_exact_check_record(root):
    folder, source, state = pass_fixture(root)
    state['check']['unknown_extension'] = {'keep': ['all', 'fields']}
    first = json.loads(json.dumps(state['check']))
    lesson.save_progress(folder, state)
    sections = lesson.split_sections(source.read_text())
    lesson.check_lesson(sections, 'ch99', folder, state, root)
    second = json.loads(json.dumps(state['check']))
    assert state['check_history'] == [first]
    assert_current_status(root, state, source, True)
    (folder / 'log.md').write_text('Prediction: 1\n')
    lesson.check_lesson(sections, 'ch99', folder, state, root)
    assert not state['check']['passed']
    assert state['check_history'] == [first, second]
    assert_current_status(root, state, source, False)
    assert 'latest done-when failed; prior passes retained' in cli(root, 'list').stdout
    # Restore the input and rerun explicitly; a current pass is possible again.
    (folder / 'log.md').write_text('Prediction: 105\n')
    failed = json.loads(json.dumps(state['check']))
    lesson.check_lesson(sections, 'ch99', folder, state, root)
    assert state['check_history'] == [first, second, failed]
    assert_current_status(root, state, source, True)


@pytest.mark.parametrize('versioned', [False, True])
def test_unbound_legacy_pass_is_not_inferred_from_navigation_manifest(root, versioned):
    folder = predicted(root)
    source = root / 'tutorial/99_terminal_fixture.md'
    state = lesson.load_progress(folder)
    if versioned:
        lesson.reconcile_progress(state, lesson.split_sections(source.read_text()), existing=False)
    original = {'passed': True, 'returncode': 0, 'command': 'historical command', 'custom': {'proof': 'retained'}}
    state['check'] = original
    state['runs'] = [{'section': 200, 'raw': 'historical.txt'}]
    lesson.save_progress(folder, state)
    before = (folder / '.progress.json').read_bytes()
    assert_current_status(root, state, source, False)
    assert 'version unknown' in cli(root, 'list').stdout
    assert (folder / '.progress.json').read_bytes() == before
    lesson.check_lesson(lesson.split_sections(source.read_text()), 'ch99', folder, state, root)
    migrated = lesson.load_progress(folder)
    assert migrated['check_history'][0] == original
    assert migrated['runs'] == [{'section': 200, 'raw': 'historical.txt'}]
    assert_current_status(root, migrated, source, True)


@pytest.mark.parametrize('revision', ['rename-same-id', 'rename-new-id', 'remove'])
def test_missing_or_renamed_lesson_never_transfers_history(root, revision):
    folder, source, original = pass_fixture(root)
    before = (folder / '.progress.json').read_bytes()
    if revision == 'remove':
        source.unlink()
        (root / 'tutorial/00_START_HERE.md').write_text('# No current lessons\n')
        listing = cli(root, 'list')
        assert listing.returncode == 0 and 'ch99' not in listing.stdout
        assert cli(root, 'ch99', '--print-section', '1').returncode == 2
    else:
        moved = root / 'tutorial' / ('99_renamed.md' if revision == 'rename-same-id' else '98_renamed.md')
        source.rename(moved)
        (root / 'tutorial/00_START_HERE.md').write_text(f'[Renamed]({moved.name})\n')
        listing = cli(root, 'list')
        assert listing.returncode == 0 and 'current verified' not in listing.stdout
        nxt = cli(root, 'next', '--print-section', '1')
        assert nxt.returncode == 0 and 'Next lesson:' in nxt.stdout
        if revision == 'rename-same-id':
            assert 'lesson identity changed' in listing.stdout
        else:
            assert 'ch98 · not started' in listing.stdout
            assert not (root / 'work/chapters/ch98').exists()
    assert (folder / '.progress.json').read_bytes() == before
    assert lesson.load_progress(folder)['check'] == original['check']


@pytest.mark.parametrize('revision', ['change', 'delete'])
def test_changed_during_check_result_is_preserved_but_unverified(root, monkeypatch, revision):
    folder, source, state = pass_fixture(root)
    original = json.loads(json.dumps(state['check']))
    def changed(command, root, raw):
        if revision == 'delete':
            source.unlink()
        else:
            source.write_text(source.read_text() + '\nChanged during execution.\n')
        return 0, 'ok\n'
    monkeypatch.setattr(lesson, 'execute', changed)
    lesson.check_lesson(lesson.split_sections(source.read_text()), 'ch99', folder, state, root)
    preserved = lesson.load_progress(folder)
    assert preserved['check']['passed'] is True
    assert preserved['check']['completion']['stable_inputs'] is False
    assert preserved['check_history'] == [original]
    if revision == 'delete':
        source.write_text('# Restored with changed teaching\n')
    assert_current_status(root, preserved, source, False)


def test_session_loaded_before_revision_must_reopen_before_check(root, monkeypatch, capsys):
    folder, source, state = pass_fixture(root)
    before = (folder / '.progress.json').read_bytes()
    loaded = lesson.split_sections(source.read_text())
    source.write_text(source.read_text() + '\nNew teaching.\n')
    monkeypatch.setattr(lesson, 'execute', lambda *a: pytest.fail('stale session must not execute'))
    lesson.check_lesson(loaded, 'ch99', folder, state, root)
    assert 'Reopen it before checking' in capsys.readouterr().out
    assert (folder / '.progress.json').read_bytes() == before


@pytest.mark.parametrize('metadata', [None, {'version': 9}, {'version': 1, 'fingerprint': 'a' * 64}])
def test_unknown_completion_metadata_retains_pass_as_unknown(root, metadata):
    folder, source, state = pass_fixture(root)
    state['check']['completion'] = metadata
    lesson.save_progress(folder, state)
    before = (folder / '.progress.json').read_bytes()
    assert_current_status(root, state, source, False)
    assert (folder / '.progress.json').read_bytes() == before


def test_fingerprint_ignores_learner_inputs_and_runtime_caches(root, monkeypatch):
    folder, source, state = pass_fixture(root)
    binding = lesson.completion_binding('ch99', source, root)
    (folder / 'notes.md').write_text('Private synthetic learning notes changed.\n')
    (root / 'code/__pycache__').mkdir()
    (root / 'code/__pycache__/generated.pyc').write_bytes(b'cache')
    assert lesson.completion_binding('ch99', source, root) == binding
    # A source path that traverses to learner work is never read as a definition.
    learner = folder / 'private.py'
    learner.write_text('do not fingerprint learner content')
    original = Path.read_bytes
    def guarded(path):
        if path.resolve() == learner.resolve():
            pytest.fail('must not read learner content')
        return original(path)
    monkeypatch.setattr(Path, 'read_bytes', guarded)
    _, available = lesson.definition_digest(root, ['runs/../work/chapters/ch99/private.py'])
    assert available is False


def test_external_readiness_definition_and_fallback_command_are_versioned(root):
    folder = predicted(root)
    source = root / 'tutorial/99_terminal_fixture.md'
    helper = root / 'runs/helper.py'
    helper.parent.mkdir()
    helper.write_text('print("ok")\n')
    source.write_text('# Intro\n## Build\nDone when this prints ok:\n```bash\npython runs/helper.py\n```\n')
    state = lesson.load_progress(folder)
    lesson.check_lesson(lesson.split_sections(source.read_text()), 'ch99', folder, state, root)
    assert_current_status(root, state, source, True)
    helper.write_text('print("changed check")\n')
    assert_current_status(root, state, source, False)
    # Existing README fallback commands are captured without hashing learner files.
    source.write_text('# Intro\nNo inline command.\n')
    (root / 'work/chapters/README.md').write_text('- ch99: done when `python -c "print(1)"`\n')
    first = lesson.completion_binding('ch99', source, root)
    (root / 'work/chapters/README.md').write_text('- ch99: done when `python -c "print(2)"`\n')
    second = lesson.completion_binding('ch99', source, root)
    assert first['fingerprint'] != second['fingerprint']


def test_missing_catalogued_file_blocks_completion_claim_and_retains_history(root):
    folder, source, original = pass_fixture(root)
    before = (folder / '.progress.json').read_bytes()
    source.unlink()
    for args in [('list',), ('next', '--print-section', '1')]:
        result = cli(root, *args)
        assert result.returncode == 2
        assert 'Catalogued lesson is missing' in result.stderr
        assert 'Historical' not in result.stdout and 'Every lesson' not in result.stdout
    assert (folder / '.progress.json').read_bytes() == before
    assert lesson.load_progress(folder)['check'] == original['check']


def test_git_definition_inventory_excludes_caches_and_keeps_missing_source_unknown(root):
    subprocess.run(['git', 'init', '-q', str(root)], check=True)
    (root / '.gitignore').write_text('__pycache__/\n')
    helper = root / 'code/research/definition.py'
    helper.write_text('# authored readiness source\n')
    subprocess.run(['git', '-C', str(root), 'add', 'code', '.gitignore'], check=True)
    folder, source, state = pass_fixture(root)
    binding = lesson.completion_binding('ch99', source, root)
    (root / 'code/__pycache__').mkdir()
    (root / 'code/__pycache__/temporary.pyc').write_bytes(b'runtime cache')
    assert lesson.completion_binding('ch99', source, root) == binding
    helper.unlink()
    missing = lesson.completion_binding('ch99', source, root)
    assert missing['available'] is False
    assert_current_status(root, state, source, False)
    assert 'definition missing or unavailable' in cli(root, 'list').stdout


def test_declining_spark_check_retains_prior_record_and_policy(root, monkeypatch):
    folder, source, state = pass_fixture(root)
    before = (folder / '.progress.json').read_bytes()
    source.write_text('# Intro\n## Build\nDone when this prints ok:\n[run on the Spark]\n```bash\necho ok\n```\n')
    sections = lesson.split_sections(source.read_text())
    monkeypatch.setattr(lesson, 'execute', lambda *a: pytest.fail('declined remote check must not execute'))
    monkeypatch.setattr(lesson, 'confirm', lambda *a: False)
    lesson.check_lesson(sections, 'ch99', folder, state, root, spark=False)
    lesson.check_lesson(sections, 'ch99', folder, state, root, spark=True)
    assert (folder / '.progress.json').read_bytes() == before


def test_symlinked_definition_never_reads_learner_file(root, monkeypatch):
    folder, source, state = pass_fixture(root)
    learner = folder / 'learner.py'
    learner.write_text('private synthetic learner contents')
    (root / 'code/research/linked.py').symlink_to(learner)
    original = Path.read_bytes
    def guarded(path):
        if path.resolve() == learner.resolve():
            pytest.fail('must not read learner file through an author-source symlink')
        return original(path)
    monkeypatch.setattr(Path, 'read_bytes', guarded)
    binding = lesson.completion_binding('ch99', source, root)
    assert binding['available'] is False
    assert lesson.completion_status(state, binding)[0] is False


def test_explicit_ignored_checker_is_still_fingerprinted(root):
    subprocess.run(['git', 'init', '-q', str(root)], check=True)
    (root / '.gitignore').write_text('code/research/ignored_check.py\n')
    helper = root / 'code/research/ignored_check.py'
    helper.write_text('print("ok")\n')
    source = root / 'tutorial/99_terminal_fixture.md'
    source.write_text('# Intro\n## Build\nDone when this prints ok:\n```bash\npython code/research/ignored_check.py\n```\n')
    folder = predicted(root)
    state = lesson.load_progress(folder)
    lesson.check_lesson(lesson.split_sections(source.read_text()), 'ch99', folder, state, root)
    assert_current_status(root, state, source, True)
    helper.write_text('print("changed definition")\n')
    assert_current_status(root, state, source, False)


def test_remote_pass_retained_without_inventing_remote_definition_version(root, monkeypatch):
    folder, source, state = pass_fixture(root)
    old = json.loads(json.dumps(state['check']))
    source.write_text('# Intro\n## Build\nDone when this prints ok:\n[run on the Spark]\n```bash\necho ok\n```\n')
    monkeypatch.setattr(lesson, 'confirm', lambda *a: True)
    monkeypatch.setattr(lesson, 'execute', lambda *a: (0, 'ok\n'))
    lesson.check_lesson(lesson.split_sections(source.read_text()), 'ch99', folder, state, root, spark=True)
    assert state['check']['passed'] is True and state['check']['completion']['spark'] is True
    assert state['check']['completion']['available'] is False
    assert state['check_history'] == [old]
    assert_current_status(root, state, source, False)


@pytest.mark.parametrize('directory', ['runs', 'courses', 'prereq', 'code/research'])
@pytest.mark.parametrize('prefix', ['./', '././'])
def test_dot_prefixed_checker_edit_deletion_and_queries_are_read_only(root, directory, prefix):
    subprocess.run(['git', 'init', '-q', str(root)], check=True)
    helper = root / directory / 'check helper.py'
    helper.parent.mkdir(parents=True, exist_ok=True)
    helper.write_text('print("ok")\n')
    # Make code's helper invisible to the broad inventory: explicit paths must
    # cover ignored definitions too. Track other directories to test deletion.
    if directory.startswith('code'):
        (root / '.gitignore').write_text('code/research/check helper.py\n')
    else:
        subprocess.run(['git', '-C', str(root), 'add', directory], check=True)
    source = root / 'tutorial/99_terminal_fixture.md'
    command = f'python "{prefix}{directory}/check helper.py"'
    source.write_text(f'# Intro\n## Build\nDone when this prints ok:\n```bash\n{command}\n```\n')
    folder = predicted(root)
    state = lesson.load_progress(folder)
    lesson.check_lesson(lesson.split_sections(source.read_text()), 'ch99', folder, state, root)
    assert state['check']['passed'] is True
    before = {p.relative_to(folder): p.read_bytes() for p in folder.rglob('*') if p.is_file()}
    assert_current_status(root, state, source, True)
    helper.write_text('print("changed checker")\n')
    assert_current_status(root, state, source, False)
    helper.unlink()
    assert_current_status(root, state, source, False)
    after = {p.relative_to(folder): p.read_bytes() for p in folder.rglob('*') if p.is_file()}
    assert after == before


@pytest.mark.parametrize(('command', 'paths', 'supported'), [
    ('python ./runs/helper.py', ['runs/helper.py'], True),
    ('bash ././courses/check.sh', ['courses/check.sh'], True),
    ('python "./prereq/check helper.py"', ['prereq/check helper.py'], True),
    ('python -c "open(\'./runs/check data.json\')"', ['runs/check data.json'], True),
    ('python ./runs/../work/private.py', ['runs/../work/private.py'], True),
    ('python ./work/private.py', [], False),
    ('python /tmp/external.py', [], False),
    ('python "$CHECKER"', [], False),
    ('python ./runs/check*.py', ['runs/check*.py'], False),
    ('python -m external_checker', [], False),
    ('python -m pytest code/research/test_check.py', ['code/research/test_check.py'], True),
])
def test_literal_input_recognition_is_normalized_without_shell_expansion(command, paths, supported):
    assert lesson.explicit_definition_inputs(command) == (paths, supported)


def test_dot_traversal_and_symlinks_do_not_read_learner_data(root, monkeypatch):
    folder = predicted(root)
    learner = folder / 'private.py'
    learner.write_text('synthetic private data')
    (root / 'runs').mkdir()
    (root / 'runs/linked.py').symlink_to(learner)
    source = root / 'tutorial/99_terminal_fixture.md'
    original = Path.read_bytes
    def guarded(path):
        if path.resolve() == learner.resolve():
            pytest.fail('completion tracking must not read learner data')
        return original(path)
    monkeypatch.setattr(Path, 'read_bytes', guarded)
    for script in ['./runs/../work/chapters/ch99/private.py', './runs/linked.py', str(learner)]:
        source.write_text(f'# Intro\n## Build\nDone when:\n```bash\npython {script}\n```\n')
        assert lesson.completion_binding('ch99', source, root)['available'] is False


@pytest.mark.parametrize('chapter', [60, 61])
def test_real_build_literal_heredoc_pass_is_current_and_queries_do_not_save(root, chapter):
    name = {60: '60_testing_ml_code.md', 61: '61_eval_and_test_infrastructure.md'}[chapter]
    command = lesson.done_command(lesson.split_sections((ROOT / 'tutorial' / name).read_text()), ROOT, f'ch{chapter}')
    assert ".venv/bin/python - <<'PY'" in command
    # Execute the real Build command in an entirely synthetic repository. Its
    # separate authored readiness checker is a harmless stub; all learner
    # receipts below are synthetic and never touch the actual course portfolio.
    checker = root / f'code/evals/check_ch{chapter}.py'
    checker.parent.mkdir()
    checker.write_text('print("synthetic readiness: ok")\n')
    portfolio = root / f'work/chapters/ch{chapter}'
    portfolio.mkdir()
    (portfolio / 'log.md').write_text('Prediction: synthetic fixture\nPrediction score: hit\n')
    if chapter == 60:
        (portfolio / 'ch47_mutant.py').write_text('va[i:i+64]\n')
        for screen in ['correct', 'mutant']:
            (portfolio / f'screen_{screen}').mkdir()
            rows = [{'lr': lr, 'final_val': lr} for lr in [0.001, 0.003, 0.01] for _ in range(2)]
            (portfolio / f'screen_{screen}/summary.json').write_text(json.dumps(rows))
        (portfolio / 'contracts_correct.txt').write_text('2 passed')
        (portfolio / 'contracts_mutant.txt').write_text('1 failed')
        (portfolio / 'results.md').write_text('0.001')
    else:
        (portfolio / 'ch58').mkdir()
        for task, count in [('arithmetic', 200), ('instructions', 60), ('papers', 40)]:
            suffix = '' if task == 'arithmetic' else '-' + task
            (portfolio / f'ch58/gate{suffix}.json').write_text(json.dumps({'n': count, 'paired_ci': [0, .1], 'decision': 'FAIL'}))
            (portfolio / f'ch58/aa-{task}.json').write_text(json.dumps({'paired_ci': [0, 0]}))
        (portfolio / 'results.md').write_text('0.100')
    source = root / 'tutorial/99_terminal_fixture.md'
    source.write_text(f'# Intro\n## Build\nDone when:\n```bash\n{command}```\n')
    folder = predicted(root)
    state = lesson.load_progress(folder)
    lesson.check_lesson(lesson.split_sections(source.read_text()), 'ch99', folder, state, root)
    assert state['check']['passed'] is True
    before = {p.relative_to(folder): p.read_bytes() for p in folder.rglob('*') if p.is_file()}
    assert_current_status(root, state, source, True)
    source.write_text(source.read_text().replace('import json, pathlib, re', 'import json, pathlib, re  # inline revision'))
    assert_current_status(root, state, source, False)
    assert {p.relative_to(folder): p.read_bytes() for p in folder.rglob('*') if p.is_file()} == before


@pytest.mark.parametrize('command', [
    "python - <<PY\nprint('ok')\nPY\n",
    "python - <<'PY'\nprint('ok')\n",
    "python - <<'PY'\nprint('ok')\n PY\n",
    'python - <<"$DELIMITER"\nprint("ok")\n$DELIMITER\n',
    "python - <<'PY'\nopen(f'./runs/{checker}')\nPY\n",
    'python -',
    'python - __LESSON_LITERAL_STDIN__',
    "bash - <<'SH'\npython /tmp/unknown.py\nSH\n",
])
def test_unsupported_or_dynamic_stdin_is_not_certified(command):
    assert lesson.explicit_definition_inputs(command)[1] is False


def test_literal_heredoc_explicit_author_inputs_are_still_tracked():
    command = "python - <<'PY'\nopen('./runs/check.json')\nPY\n"
    assert lesson.explicit_definition_inputs(command) == (['runs/check.json'], True)


@pytest.mark.parametrize('wrapper', ['bash', 'sh'])
def test_shell_c_external_checker_never_becomes_current(root, tmp_path, wrapper):
    helper = tmp_path / 'external_checker.py'
    helper.write_text('print("ok")\n')
    source = root / 'tutorial/99_terminal_fixture.md'
    source.write_text(f'# Intro\n## Build\nDone when:\n```bash\n{wrapper} -c \'python {helper}\'\n```\n')
    folder = predicted(root)
    state = lesson.load_progress(folder)
    lesson.check_lesson(lesson.split_sections(source.read_text()), 'ch99', folder, state, root)
    assert state['check']['passed'] is True
    assert state['check']['completion']['available'] is False
    # Model the prior reader's successful certification, retaining unknown
    # metadata. The new interpreter must not upgrade or rewrite this history.
    state['check']['completion']['available'] = True
    state['check']['completion']['stable_inputs'] = True
    state['check']['review_fixture'] = 'historical field preserved'
    lesson.save_progress(folder, state)
    before = {p.relative_to(folder): p.read_bytes() for p in folder.rglob('*') if p.is_file()}
    for action in ['unchanged', 'edited', 'deleted']:
        if action == 'edited': helper.write_text('print("changed")\n')
        if action == 'deleted': helper.unlink()
        assert_current_status(root, state, source, False)
    assert {p.relative_to(folder): p.read_bytes() for p in folder.rglob('*') if p.is_file()} == before


@pytest.mark.parametrize('wrapper', ['bash', 'sh'])
@pytest.mark.parametrize('flags', ['-c', '-lc', '-ec'])
def test_shell_command_strings_are_conservatively_unsupported(wrapper, flags):
    for body in ['python /tmp/unknown.py', 'python ./runs/helper.py', 'python "$CHECKER"', 'echo ok']:
        assert lesson.explicit_definition_inputs(f"{wrapper} {flags} '{body}'")[1] is False


def test_real_chapter63_inline_literal_reference_and_regex_are_supported(root):
    actual = next((ROOT / 'tutorial').glob('63_*.md'))
    command = lesson.done_command(lesson.split_sections(actual.read_text()), ROOT, 'ch63')
    assert r'\b(hit|near|miss)\b' in command
    reference = root / 'runs/research/reference/ch63/abstract.md'
    reference.parent.mkdir(parents=True)
    reference.write_text('A synthetic reference sentence long enough to check reuse without copying learner prose.')
    portfolio = root / 'work/chapters/ch63'
    (portfolio / 'factorial').mkdir(parents=True)
    (portfolio / 'factorial/config.json').write_text(json.dumps({'preregistration': 'synthetic'}))
    (portfolio / 'log.md').write_text('Prediction score: hit\n')
    (portfolio / 'abstract.md').write_text('My synthetic original summary.')
    checker = root / 'code/evals/check_ch63.py'
    checker.parent.mkdir()
    checker.write_text('print("synthetic readiness: ok")\n')
    source = root / 'tutorial/99_terminal_fixture.md'
    source.write_text('# Intro\n## Build\nDone when:\n```bash\n' + command + '```\n')
    folder = predicted(root)
    state = lesson.load_progress(folder)
    lesson.check_lesson(lesson.split_sections(source.read_text()), 'ch99', folder, state, root)
    assert state['check']['passed'] is True
    before = {p.relative_to(folder): p.read_bytes() for p in folder.rglob('*') if p.is_file()}
    assert_current_status(root, state, source, True)
    reference.write_text('An edited synthetic reference.')
    assert_current_status(root, state, source, False)
    reference.unlink()
    assert_current_status(root, state, source, False)
    assert {p.relative_to(folder): p.read_bytes() for p in folder.rglob('*') if p.is_file()} == before


@pytest.mark.parametrize('source', [
    "import re; re.search(r'\\b[x]+$', 'x'); open('./runs/check.json')",
    "open('./runs/check[$*?].json')",
    "print('unrelated [regex] $ syntax'); open('./runs/check.json')",
])
@pytest.mark.parametrize('form', ['c', 'heredoc'])
def test_python_literal_paths_ignore_unrelated_shell_metacharacters(source, form):
    import shlex
    command = 'python -c ' + shlex.quote(source) if form == 'c' else "python - <<'PY'\n" + source + '\nPY\n'
    paths, supported = lesson.explicit_definition_inputs(command)
    assert supported is True
    assert any(p.startswith('runs/check') for p in paths)


@pytest.mark.parametrize('source', [
    "open(f'./runs/{name}.py')",
    "open('./runs/' + name)",
    "open('./runs/{}.py'.format(name))",
    "open(pathlib.Path('./runs/checks') / name)",
    "open(pathlib.Path('./runs/checks').joinpath(name))",
    "open(os.path.join('./runs/checks', name))",
    "open('./runs/check.py'",  # invalid Python, never evaluated
])
@pytest.mark.parametrize('form', ['c', 'heredoc'])
def test_recognizable_dynamic_python_paths_remain_unverified(source, form):
    import shlex
    command = 'python -c ' + shlex.quote(source) if form == 'c' else "python - <<'PY'\n" + source + '\nPY\n'
    assert lesson.explicit_definition_inputs(command)[1] is False


def test_python_c_literal_filename_with_metacharacters_is_hashed(root):
    import shlex
    helper = root / 'runs/check[$*?].json'
    helper.parent.mkdir()
    helper.write_text('ok')
    # Git pathspec globs must not substitute another file for this Python
    # literal filename. The decoy matches the old pathspec interpretation.
    (root / 'runs/check$.json').write_text('unchanged decoy')
    subprocess.run(['git', 'init', '-q', str(root)], check=True)
    subprocess.run(['git', '-C', str(root), 'add', 'runs'], check=True)
    payload = "import pathlib,re; assert re.search(r'\\b(ok)\\b', pathlib.Path('./runs/check[$*?].json').read_text()); print('ok')"
    command = 'python -c ' + shlex.quote(payload)
    source = root / 'tutorial/99_terminal_fixture.md'
    source.write_text('# Intro\n## Build\nDone when:\n```bash\n' + command + '\n```\n')
    folder = predicted(root)
    state = lesson.load_progress(folder)
    lesson.check_lesson(lesson.split_sections(source.read_text()), 'ch99', folder, state, root)
    assert state['check']['passed'] is True
    assert_current_status(root, state, source, True)
    (root / 'runs/check$.json').write_text('edited decoy')
    assert_current_status(root, state, source, True)
    before = (folder / '.progress.json').read_bytes()
    helper.write_text('changed')
    assert_current_status(root, state, source, False)
    helper.unlink()
    assert_current_status(root, state, source, False)
    assert (folder / '.progress.json').read_bytes() == before


def test_python_inline_traversal_cannot_read_learner_file(root, monkeypatch):
    learner = root / 'work/private.py'
    learner.write_text('synthetic private data')
    (root / 'runs').mkdir()
    original = Path.read_bytes
    def guarded(path):
        if path.resolve() == learner.resolve(): pytest.fail('must not hash learner data')
        return original(path)
    monkeypatch.setattr(Path, 'read_bytes', guarded)
    source = root / 'tutorial/99_terminal_fixture.md'
    source.write_text("# Intro\n## Build\nDone when:\n```bash\npython - <<'PY'\nopen('./runs/../work/private.py')\nPY\n```\n")
    assert lesson.completion_binding('ch99', source, root)['available'] is False


@pytest.mark.parametrize('command', [
    'python -c "open(\'./runs/$(printf actual).json\').read()"',
    'python -c "open(\'./runs/`printf actual`.json\').read()"',
    'CHECKER=actual python -c "open(\'./runs/${CHECKER:-actual}.json\').read()"',
    'CHECKER=actual; python -c "open(\'./runs/$CHECKER.json\').read()"',
    r'''python -c "open('./runs/\$(printf actual).json').read()"''',
    r'''python -c "open('./runs/\`printf actual\`.json').read()"''',
])
def test_python_c_shell_expansion_with_literal_decoy_never_certifies(root, command):
    folder = predicted(root)
    (root / 'runs').mkdir()
    actual = root / 'runs/actual.json'
    actual.write_text('ok')
    for filename in ['$(printf actual).json', '`printf actual`.json', '${CHECKER:-actual}.json', '$CHECKER.json']:
        (root / 'runs' / filename).write_text('literal decoy')
    source = root / 'tutorial/99_terminal_fixture.md'
    source.write_text('# Intro\n## Build\nDone when:\n```bash\n' + command + '\n```\n')
    state = lesson.load_progress(folder)
    lesson.check_lesson(lesson.split_sections(source.read_text()), 'ch99', folder, state, root)
    assert state['check']['passed'] is True
    assert state['check']['completion']['available'] is False
    before = {p.relative_to(folder): p.read_bytes() for p in folder.rglob('*') if p.is_file()}
    assert_current_status(root, state, source, False)
    actual.write_text('edited actual dependency')
    assert_current_status(root, state, source, False)
    actual.unlink()
    assert_current_status(root, state, source, False)
    assert {p.relative_to(folder): p.read_bytes() for p in folder.rglob('*') if p.is_file()} == before


@pytest.mark.parametrize('filename', ['$(printf actual).json', '`printf actual`.json', '$CHECKER.json'])
def test_single_quoted_python_c_metacharacters_are_literal_dependencies(root, filename):
    import shlex
    (root / 'runs').mkdir()
    literal = root / 'runs' / filename
    literal.write_text('literal')
    (root / 'runs/actual.json').write_text('unrelated actual')
    payload = f'open("./runs/{filename}").read()'
    command = 'python -c ' + shlex.quote(payload)
    assert command.startswith("python -c '")
    source = root / 'tutorial/99_terminal_fixture.md'
    source.write_text('# Intro\n## Build\nDone when:\n```bash\n' + command + '\n```\n')
    folder = predicted(root)
    state = lesson.load_progress(folder)
    lesson.check_lesson(lesson.split_sections(source.read_text()), 'ch99', folder, state, root)
    assert state['check']['passed'] is True
    assert_current_status(root, state, source, True)
    (root / 'runs/actual.json').write_text('edited unrelated actual')
    assert_current_status(root, state, source, True)
    literal.write_text('edited literal dependency')
    assert_current_status(root, state, source, False)
    literal.unlink()
    assert_current_status(root, state, source, False)


@pytest.mark.parametrize(('command', 'supported'), [
    ('python -c "print(\'ok\')"', True),
    (r'python -c "print(\"ok\")"', True),
    (r'''python -c "open('./runs/\$(printf actual).json').read()"''', False),
    (r'''python -c "open('./runs/\`printf actual\`.json').read()"''', False),
    ('python -c "open(\'./runs/"\'$CHECKER\'".json\').read()"', True),
    ('python -c "open(\'./runs/""$CHECKER"".json\').read()"', False),
])
def test_raw_python_c_quote_and_escape_boundaries(command, supported):
    assert lesson.explicit_definition_inputs(command)[1] is supported


# --- stopping a run: the whole process group, not only the direct child ---------------------------------------

IGNORES_TERM = """import os, signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
open(sys.argv[1], 'w').write(str(os.getpid()))
time.sleep(120)
"""


def _wait_for(path, seconds=10):
    import time
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if path.exists() and path.read_text().strip():
            return int(path.read_text())
        time.sleep(0.02)
    raise AssertionError(f'{path.name} was not written')


def _gone(pid, seconds=5):
    """True when the process no longer runs: it has no entry in /proc, or it is a zombie waiting to be collected."""
    import time
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            state = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0]
        except (FileNotFoundError, ProcessLookupError):
            return True
        if state == 'Z':
            return True
        time.sleep(0.02)
    return False


def _sweep(pgid=None, pid=None):
    """Whatever a test started must not outlive it, also when the test fails half way."""
    import signal
    for target, send in ((pgid, os.killpg), (pid, os.kill)):
        if target:
            try:
                send(target, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


def test_stop_group_kills_a_descendant_that_ignores_term(tmp_path):
    import signal
    import time
    script, pidfile = tmp_path / 'ignores_term.py', tmp_path / 'pid'
    script.write_text(IGNORES_TERM)
    # The shell is the direct child. It dies at SIGTERM; the Python process it started ignores SIGTERM.
    proc = subprocess.Popen(['bash', '-c', f'"{sys.executable}" "{script}" "{pidfile}" & wait'], start_new_session=True)
    try:
        pid = _wait_for(pidfile)
        started = time.monotonic()
        lesson.stop_group(proc, grace=0.5)
        took = time.monotonic() - started
        assert proc.returncode == -signal.SIGTERM          # the shell left at SIGTERM, well inside the grace
        assert _gone(pid), 'a descendant that ignores SIGTERM outlived the stop'
        assert 0.4 < took < 3, took                        # the group was given the grace, and no more than that
    finally:
        _sweep(pgid=proc.pid)


def test_stop_group_returns_at_once_when_the_group_obeys_term(tmp_path):
    import time
    proc = subprocess.Popen(['bash', '-c', 'sleep 120 & wait'], start_new_session=True)
    try:
        time.sleep(0.2)
        started = time.monotonic()
        lesson.stop_group(proc, grace=3.0)
        assert time.monotonic() - started < 1.5            # nothing is left, so the grace is not waited out
        with pytest.raises(ProcessLookupError):
            os.killpg(proc.pid, 0)
    finally:
        _sweep(pgid=proc.pid)


def test_stop_group_accepts_a_group_that_has_already_ended():
    proc = subprocess.Popen(['bash', '-c', 'true'], start_new_session=True)
    proc.wait()
    lesson.stop_group(proc, grace=0.5)                 # must not raise
    assert proc.returncode == 0


def _record_group_signals(monkeypatch, proc):
    """Every os.killpg call is recorded with whether the direct child was still uncollected at that moment."""
    calls, real = [], os.killpg

    def killpg(pgid, sig):
        try:
            os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            held = True
        except ChildProcessError:
            held = False
        calls.append((pgid, int(sig), held))
        return real(pgid, sig)

    monkeypatch.setattr(os, 'killpg', killpg)
    return calls


def test_stop_group_sends_every_group_signal_while_the_leader_is_uncollected(tmp_path, monkeypatch):
    """An uncollected child keeps its number, which is the group's number. Both signals must be sent before it is collected."""
    import signal
    script, pidfile = tmp_path / 'ignores_term.py', tmp_path / 'pid'
    script.write_text(IGNORES_TERM)
    proc = subprocess.Popen(['bash', '-c', f'"{sys.executable}" "{script}" "{pidfile}" & wait'], start_new_session=True)
    try:
        pid = _wait_for(pidfile)
        calls = _record_group_signals(monkeypatch, proc)
        lesson.stop_group(proc, grace=0.5)
        sent = list(calls)
        assert sent == [(proc.pid, signal.SIGTERM, True), (proc.pid, signal.SIGKILL, True)], sent
        assert proc.returncode == -signal.SIGTERM          # collected only after the last signal
        assert _gone(pid)
    finally:
        monkeypatch.undo()
        _sweep(pgid=proc.pid)


def test_stop_group_sends_nothing_once_the_leader_is_collected(monkeypatch):
    """After the caller has collected the child, its number may belong to someone else: no numeric group signal."""
    proc = subprocess.Popen(['bash', '-c', 'true'], start_new_session=True)
    proc.wait()
    calls = _record_group_signals(monkeypatch, proc)
    lesson.stop_group(proc, grace=0.5)
    assert calls == []
    # The same when the child was collected by a call that Popen did not see.
    other = subprocess.Popen(['bash', '-c', 'true'], start_new_session=True)
    os.waitpid(other.pid, 0)
    assert other.returncode is None
    calls = _record_group_signals(monkeypatch, other)
    lesson.stop_group(other, grace=0.5)                # must not raise
    assert calls == [] and other.returncode is not None


def test_stop_group_does_not_take_an_ended_leader_for_a_member(tmp_path, monkeypatch):
    """The whole group obeys SIGTERM. The leader, ended and not yet collected, still answers signal 0;
    it must not be counted as a member that is left, or the grace would be waited out and SIGKILL sent."""
    import signal
    import time
    proc = subprocess.Popen(['bash', '-c', 'sleep 120 & wait'], start_new_session=True)
    try:
        time.sleep(0.2)
        calls = _record_group_signals(monkeypatch, proc)
        started = time.monotonic()
        lesson.stop_group(proc, grace=3.0)
        assert time.monotonic() - started < 1.5
        assert list(calls) == [(proc.pid, signal.SIGTERM, True)]
    finally:
        monkeypatch.undo()
        _sweep(pgid=proc.pid)


def test_interrupted_run_leaves_no_descendant(tmp_path):
    """Ctrl+C during execute(): return code 130, raw output kept, and the SIGTERM-ignoring descendant is gone."""
    import signal
    script, pidfile, raw = tmp_path / 'ignores_term.py', tmp_path / 'pid', tmp_path / 'raw/1-1.txt'
    script.write_text(IGNORES_TERM)
    command = f'echo started; "{sys.executable}" "{script}" "{pidfile}" & wait'
    driver = (
        'import importlib.util, pathlib, signal, sys\n'
        # A parent that ignores SIGINT hands that on; the driver must be interruptible whatever started the tests.
        'signal.signal(signal.SIGINT, signal.default_int_handler)\n'
        f'spec = importlib.util.spec_from_file_location("lesson", {str(HERE / "lesson.py")!r})\n'
        'lesson = importlib.util.module_from_spec(spec); spec.loader.exec_module(lesson)\n'
        f'code, out = lesson.execute({command!r}, pathlib.Path({str(tmp_path)!r}), pathlib.Path({str(raw)!r}))\n'
        'print("CODE", code)\n'
    )
    run = subprocess.Popen([sys.executable, '-c', driver], stdout=subprocess.PIPE, text=True)
    pid = None
    try:
        pid = _wait_for(pidfile)
        run.send_signal(signal.SIGINT)
        out, _ = run.communicate(timeout=30)
        assert 'CODE 130' in out
        assert raw.read_text() == 'started\n'
        assert _gone(pid), 'a descendant that ignores SIGTERM outlived an interrupted run'
    finally:
        _sweep(pid=pid)
        if run.poll() is None:
            run.kill()
            run.wait()
