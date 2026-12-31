"""CPU regression tests for observable behavior, extraction and portfolio integrity."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'drills'))
from prose_lint import lint, safe_output, sentences, prose_lines
from drill import CATALOG, check
# Another suite imports infra61/gate.py as 'gate'; load this gate by its own path.
_gate_spec = importlib.util.spec_from_file_location('writing_drill_gate', HERE / 'drills/gate.py')
_gate_module = importlib.util.module_from_spec(_gate_spec)
_gate_spec.loader.exec_module(_gate_module)
gate = _gate_module.gate
from examples import examples


def test_seeded_error_classes():
    flags, stats = lint((HERE / 'fixtures/seeded.md').read_text())
    expected = {'long', 'passive', 'nominal', 'weasel', 'significance', 'acronym',
                'referent', 'hyphen', 'notation', 'percent', 'data', 'eg', 'emdash', 'spaces', 'numeral'}
    assert expected <= {f.kind for f in flags}
    assert all(f.line > 0 and f.rule.startswith('W1.') for f in flags)
    assert stats['words'] > stats['sentences'] > 0
    assert stats['passive_percent'] > 0


@pytest.mark.parametrize('text,kind', [
    ('The weights were held fixed.', 'passive'),
    ('We conducted an analysis.', 'nominal'),
    ('Obviously the result proves everything.', 'weasel'),
    ('The loss significantly decreased.', 'significance'),
    ('ABC predicts tokens.', 'acronym'),
    ('It predicts tokens.', 'referent'),
    ('Which output changed?', 'referent'),
    ('The data is noisy.', 'data'),
    ('Examples, e.g. attention, matter.', 'eg'),
    ('The model—our baseline—failed.', 'emdash'),
    ('The model  failed.', 'spaces'),
    ('4 models failed.', 'numeral'),
    ('Accuracy is 20%.', 'percent'),
    ('The pretrained model is pre-trained.', 'hyphen'),
    ('The rate is 1e-3 or 10^-3.', 'notation'),
])
def test_single(text, kind):
    flags, _ = lint(text)
    assert kind in {f.kind for f in flags}


def test_markdown_literal_regions_and_quotes():
    text = '```text\nClearly XYZ is trained.\n```\n\nWe use `XYZ` here.\n\n> Clearly the model is trained.\n'
    flags, _ = lint(text)
    assert not any(f.line < 7 for f in flags)
    assert {'weasel', 'passive'} <= {f.kind for f in flags}
    assert not lint('We use `a` and `b` here.')[0]


def test_definitions_are_ordered_and_not_every_parenthesis_defines():
    flags, _ = lint('Stochastic gradient descent (SGD) trains the model. SGD converges.')
    assert not any(f.kind == 'acronym' for f in flags)
    flags, _ = lint('SGD trains it. Stochastic gradient descent (SGD) follows.')
    assert any(f.kind == 'acronym' for f in flags)
    flags, _ = lint('We use the method (XYZ).')
    assert any(f.kind == 'acronym' for f in flags)
    flags, _ = lint('Association for Computational Linguistics (ACL) supplies a guide.')
    assert not any(f.kind == 'acronym' for f in flags)


def test_wraps_abbreviations_decimals_and_lines():
    text = 'We use examples, e.g., loss at 0.25.\n\n' + ' '.join(['word']*16) + '\n' + ' '.join(['word']*16) + '.'
    flags, stats = lint(text)
    assert stats['sentences'] == 2
    assert next(f for f in flags if f.kind == 'long').line == 3
    assert not any(f.kind == 'eg' for f in flags)


def test_significance_cue_is_not_proof():
    flags, _ = lint('Loss significantly fell in our test.')
    assert not any(f.kind == 'significance' for f in flags)


def test_tex_retains_prose_and_percent():
    flags, _ = lint('\\section{Results}\nThe model is trained. Accuracy is 90\\%. % ignore XYZ\n', '.tex')
    assert {'passive', 'percent'} <= {f.kind for f in flags}
    assert not any(f.kind == 'acronym' for f in flags)


def test_plain_text_does_not_hide_backtick_prose():
    assert any(f.kind == 'weasel' for f in lint('`Clearly` the run failed.', '.txt')[0])


def test_refusal_resolves_symlinks(tmp_path):
    ref = ROOT / 'runs/research/reference'
    with pytest.raises(ValueError):
        safe_output(ref / 'writing/part1/forbidden.md')
    link = tmp_path / 'alias'
    link.symlink_to(ref, target_is_directory=True)
    with pytest.raises(ValueError):
        safe_output(link / 'forbidden.md')


def test_cli_threshold_and_default_report(tmp_path):
    src = tmp_path / 'source.md'
    src.write_text('Clearly the model converged.')
    out = tmp_path / 'report.md'
    cmd = [sys.executable, str(HERE / 'prose_lint.py'), str(src), '--out', str(out), '--stats']
    bad = subprocess.run(cmd + ['--max-flags', '0'], capture_output=True, text=True)
    good = subprocess.run(cmd + ['--max-flags', '1'], capture_output=True, text=True)
    assert bad.returncode == 1 and good.returncode == 0
    assert json.loads(good.stdout.splitlines()[0])['flags'] == 1
    assert '| 1 | W1.3.4 |' in out.read_text()
    assert subprocess.run(cmd[:-3] + ['--out', str(src)], capture_output=True).returncode == 2
    assert src.read_text() == 'Clearly the model converged.'


def test_drill_integrity_and_course_rules():
    course = (ROOT / 'tutorial/00_writing_1_grammar_and_style.md').read_text()
    assert len(CATALOG) == 60
    assert [d['number'] for d in CATALOG] == list(range(1,61))
    assert {d['level'] for d in CATALOG} == {1,2,3,4}
    for d in CATALOG:
        assert d['prompt'] and d['answer'] and d['reason']
        assert '### ' + d['rule'] + ' ' in course
    assert course.rstrip().endswith('Next: [Writing 2: The research paper →](00_writing_2_the_research_paper.md)')
    assert len(lint(course)[0]) <= 10


def test_gate_requires_reader_work_and_check_is_only_completion(tmp_path):
    assert gate(tmp_path)
    for name, words in [('draft.md', 110), ('claim_ledger.md', 70), ('error_log.md', 50)]:
        (tmp_path / name).write_text(' '.join(['simulation'] * words))
    (tmp_path / 'drills').mkdir()
    for d in CATALOG:
        (tmp_path / 'drills' / f'{d["number"]:02}.md').write_text(
            f'## Answer\n{d["answer"]}\n## Reason\n{d["reason"]} '
            'This simulated portfolio exercises the completion check; human review must assess its scientific meaning and correctness.\n'
            f'## Rule\n{d["rule"]}\n')
    assert not gate(tmp_path)
    (tmp_path / 'drills/01.md').write_text('TODO')
    assert not check(1, tmp_path / 'drills')[0]
    (tmp_path / 'draft.md').write_text((ROOT / 'runs/research/reference/writing/part1/abstract_after.md').read_text())
    assert any('byte copy' in error for error in gate(tmp_path))


def test_abstract_and_literal_examples():
    abstract = ROOT / 'runs/research/reference/writing/part1/abstract_after.md'
    assert len(abstract.read_text().split()) == 150
    assert len(examples()) >= 60
    assert any('Using a learning rate' in block for block in examples())
