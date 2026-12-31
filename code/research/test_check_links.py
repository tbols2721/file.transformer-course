"""check_links.py: same targets as the historical checker, plus ignore-aware gating and anchors."""
from pathlib import Path
import subprocess
import sys

import pytest

import check_links as cl

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('heading,slug', [
    ('🧠 Think: the question behind this chapter', '-think-the-question-behind-this-chapter'),
    ('2. Commands', '2-commands'),
    ('`foo_bar()` and _emphasis_ **bold**', 'foo_bar-and-emphasis-bold'),
    ('See [Chapter 3](03_x.md) — why?', 'see-chapter-3--why'),
    ('B.1 Ownership & lifetime', 'b1-ownership--lifetime'),
])
def test_github_slug(heading, slug):
    assert cl.github_slug(heading) == slug


@pytest.fixture
def repo(tmp_path):
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    (tmp_path / '.gitignore').write_text('paper/**/*.pdf\nprereq/textbook/\n')
    t = tmp_path / 'tutorial'
    t.mkdir()
    (t / 'b.md').write_text('# Title\n\n## Section one\n\n## Section one\n\n<a id="custom"></a>\n')
    (t / 'a.md').write_text(
        '[ok](b.md#section-one) [dup](b.md#section-one-1) [custom](b.md#custom) [self](#local)\n'
        '[bad anchor](b.md#nope)\n'
        '[pdf](../paper/x.pdf) [book](../prereq/textbook/index.html)\n'
        '[gone](missing.md)\n'
        '```\n[in code](also_missing.md)\n```\n'
        '`[inline](inline_missing.md)`\n'
        '## Local\n')
    for name in cl.EXTRA_FILES:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text('nothing\n')
    return tmp_path


def test_classifies_missing_targets_and_anchors(repo):
    r = cl.check(repo)
    assert [w for w, _ in r['truly']] == ['tutorial/a.md:4: missing.md']
    assert sorted(w for w, _ in r['absent']) == ['tutorial/a.md:3: ../paper/x.pdf',
                                                 'tutorial/a.md:3: ../prereq/textbook/index.html']
    assert r['anchors'] == ['tutorial/a.md:2: b.md#nope']
    assert r['anchor_count'] == 5


def test_exit_codes(repo, capsys):
    assert cl.main(['--root', str(repo)]) == 1                     # missing.md is truly missing
    (repo / 'tutorial/missing.md').write_text('x\n')
    assert cl.main(['--root', str(repo)]) == 0                     # ignored absences and anchors pass
    assert cl.main(['--root', str(repo), '--gate-anchors']) == 1   # unless anchors gate
    assert cl.main(['--root', str(repo), '--strict']) == 1         # old behaviour: any absence fails
    out = capsys.readouterr().out
    assert 'refill with: OMP_NUM_THREADS=4 .venv/bin/python paper/download_papers.py' in out


def test_strict_list_matches_historical_checker():
    """On this checkout, --strict reports exactly the historical checker's missing targets."""
    old = subprocess.run([sys.executable, 'runs/integration2/check_links.py'], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    new = subprocess.run([sys.executable, 'code/research/check_links.py', '--strict'], cwd=ROOT,
                         capture_output=True, text=True).stdout
    old_missing = sorted(x[len('MISSING '):] for x in old.splitlines() if x.startswith('MISSING '))
    new_missing = sorted(x.split(' ', 2)[2] if x.startswith('ABSENT') else x[len('MISSING '):]
                         for x in new.splitlines() if x.startswith(('MISSING ', 'ABSENT ')))
    assert new_missing == old_missing
    assert old.splitlines()[0].split(' local paths')[0] == new.splitlines()[0].split(' local paths')[0]


def test_prereq_files_are_checked_in_a_section_of_their_own(repo, capsys):
    """A link into a folder that was not imported is counted; any other missing target fails."""
    (repo / 'tutorial/missing.md').write_text('x\n')              # the main list is clean
    lessons = repo / 'prereq/lessons/01_foundations'
    lessons.mkdir(parents=True)
    (lessons / '002_next.md').write_text('x\n')
    (lessons / '001_first.md').write_text(
        '[next](002_next.md) [receipt](../../staging/paper01/receipt.json) '
        '[check](../../verification/check.json) [book](../../textbook/index.html)\n'
        '```\n[in code](nowhere.md)\n```\n')
    q = cl.check_prereq(repo)
    assert [p.name for p in q['files']] == ['001_first.md', '002_next.md']      # prereq/README.md is in the main list
    assert q['count'] == 4 and q['truly'] == []
    assert sorted(w.split(': ')[1] for w, _ in q['not_imported']) == ['../../staging/paper01/receipt.json',
                                                                      '../../verification/check.json']
    assert [w.split(': ')[1] for w, _ in q['absent']] == ['../../textbook/index.html']
    assert cl.main(['--root', str(repo)]) == 0
    assert cl.main(['--root', str(repo), '--strict']) == 1          # strict still means the main list's absences
    capsys.readouterr()
    (lessons / '002_next.md').write_text('[gone](003_gone.md) [not a folder](../../staging_notes.md)\n')
    assert cl.main(['--root', str(repo)]) == 1
    out = capsys.readouterr().out
    assert 'PREREQ MISSING prereq/lessons/01_foundations/002_next.md:1: 003_gone.md' in out
    assert 'PREREQ MISSING prereq/lessons/01_foundations/002_next.md:1: ../../staging_notes.md' in out
    assert '2 into author-copy folders that were not imported (see prereq/README.md); 1 absent but gitignored; 2 truly missing targets.' in out


def test_prereq_section_on_this_checkout_has_no_truly_missing_target():
    if not (ROOT / '.git').exists():
        pytest.skip('needs git to tell gitignored targets from missing ones')
    q = cl.check_prereq()
    assert len(q['files']) > 300 and q['count'] > 6000
    assert q['truly'] == []

