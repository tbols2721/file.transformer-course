"""CPU-only structural and adversarial checks for Writing 2."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('writing2_paper_check', HERE / 'paper_check.py')
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)

# Constructed independent reader fixture: software audit, not a disguised capstone.
ABSTRACT = '''A numerical audit should show that a comparison can detect a known defect before small agreement errors are treated as evidence of correctness. We specify a controlled gradient comparison in which the input arrays and parameter state remain unchanged while the tested backward expression is replaced. The primary endpoint is maximum componentwise disagreement with an independently computed derivative, and the defective expression supplies a negative control for sensitivity. The fixture reports an illustrative discrepancy in explicit units and separates the intended audit procedure from any claim that a real training system has been validated. This report is a constructed writing example used to test document structure, rather than a new experiment, and its conclusion is limited to the need for a capable comparison with declared scope, preserved inputs, a stated endpoint, and an inspectable route from each claim to its evidence.'''
LIMITS = '''This document is a constructed software fixture and does not report a newly executed scientific experiment. Its purpose is to test whether a structural checker can inspect an independently written draft. The illustrative result cannot establish that a real model implementation is correct, that a numerical audit covers every parameter, or that agreement transfers across precision settings. A genuine study would require preserved input arrays, independently verified derivatives, controlled state, and repeated checks at relevant parameter settings. The fixture also cannot show that passing automated writing checks makes an argument novel, useful, or ready for publication.'''

def independent_draft():
    return f'''# A controlled derivative audit with an explicit negative control

## Abstract
{ABSTRACT}

## Introduction
A useful numerical comparison must detect a known defect.
Our contributions are:
- A scoped audit procedure with a negative control.
- An explicit distinction between a writing fixture and measured evidence.

## Related work
Derivative checking supplies the comparison; the fixture claims no new algorithm.

## Method
Hold the parameter state and input arrays fixed, then compare derivatives.

## Experimental setup
This is a constructed fixture with no claim of new training measurements.

## Results
The illustrative discrepancy is 0.25 dimensionless units.
Table 1 states the illustrative outcome.

Table 1: Constructed discrepancy, not a measured experiment.

| Condition | Difference (dimensionless) |
|---|---|
| Defective expression | 0.25 |

Figure 1 describes the comparison to inspect.
Figure 1: A described comparison of componentwise derivatives.

## Discussion
A capable negative control is needed before agreement is interpreted.

## Limitations
{LIMITS}

## Conclusion
The fixture demonstrates a scoped reporting structure.

## Reproducibility statement
The independent fixture is preserved in the course test module.
'''

def codes(text, **kwargs):
    return [f['code'] for f in pc.audit(text, **kwargs)['flags']]

def test_independent_fixture_is_clean():
    assert codes(independent_draft()) == []

def test_worked_paper_is_clean():
    assert codes(pc.WORKED.read_text()) == []

@pytest.mark.parametrize('section', pc.DEFAULT_ORDER[1:])
def test_missing_sections(section):
    text = independent_draft()
    text = text.replace('## ' + section.capitalize(), '## Unrecognized section')
    assert 'missing-section' in codes(text)

def test_missing_title():
    assert 'missing-section' in codes(independent_draft().split('\n', 1)[1])

def test_section_order_and_configurable_order():
    text = independent_draft().replace('## Method', '## TEMP').replace('## Related work', '## Method').replace('## TEMP', '## Related work')
    assert 'section-order' in codes(text)
    order = list(pc.DEFAULT_ORDER)
    order[3], order[4] = order[4], order[3]
    assert 'section-order' not in codes(text, order=order)

@pytest.mark.parametrize('replacement', ['Too short.', 'word ' * 200])
def test_abstract_length(replacement):
    assert 'abstract-length' in codes(independent_draft().replace(ABSTRACT, replacement))

def test_contributions():
    assert 'contributions' in codes(independent_draft().replace('Our contributions are:', 'Our observations follow:'))

def test_short_limitations():
    assert 'limitations-length' in codes(independent_draft().replace(LIMITS, 'Small study.'))

@pytest.mark.parametrize('kind', ['Figure', 'Table'])
def test_caption_does_not_count_as_reference(kind):
    text = independent_draft()
    sentence = 'Figure 1 describes the comparison to inspect.' if kind == 'Figure' else 'Table 1 states the illustrative outcome.'
    assert 'unreferenced-object' in codes(text.replace(sentence, ''))

def test_bare_result_number():
    assert 'bare-result-number' in codes(independent_draft().replace('0.25 dimensionless units', '0.25'))

@pytest.mark.parametrize('value', ['0.25%', '0.25 nats per character', '0.25 ± 0.01', '[0.20, 0.30]'])
def test_units_and_intervals(value):
    assert 'bare-result-number' not in codes(independent_draft().replace('0.25 dimensionless units', value))

def test_table_column_requires_unit():
    assert 'bare-result-number' in codes(independent_draft().replace('Difference (dimensionless)', 'Difference'))

def test_acronym_defined_first():
    text = independent_draft().replace('Hold the parameter', 'Use maximum mean discrepancy (MMD). Hold the parameter')
    assert 'undefined-acronym' not in codes(text)
    assert 'undefined-acronym' in codes(text.replace('maximum mean discrepancy (MMD)', 'MMD'))
    assert 'undefined-acronym' in codes(text.replace('maximum mean discrepancy (MMD)', 'MMD first, then maximum mean discrepancy (MMD)'))

def test_comments_and_code_do_not_supply_content():
    text = independent_draft().replace(LIMITS, '<!-- ' + LIMITS + ' -->\n```text\n' + LIMITS + '\n```')
    assert 'limitations-length' in codes(text)

def test_duplicate_heading():
    assert 'duplicate-section' in codes(independent_draft() + '\n## Results\nAnother result.')

def test_unnumbered_image_and_table():
    assert 'unnumbered-object' in codes(independent_draft() + '\n![plot](plot.png)')
    assert 'unnumbered-object' in codes(independent_draft().replace('Table 1:', 'Unnumbered table:'))

def test_latex_parsing_and_reference():
    text = independent_draft()
    sections = pc.parse_sections(text)
    tex = '\\documentclass{article}\n'
    for name, body in sections:
        if name == 'title': tex += '\\title{A derivative audit}\n'
        elif name == 'abstract': tex += '\\begin{abstract}\n' + body + '\n\\end{abstract}\n'
        else: tex += '\\section{' + name.title() + '}\n' + body + '\n'
    tex += '\\begin{figure}\n\\caption{Audit}\n\\label{fig:audit}\n\\end{figure}\n'
    assert 'unreferenced-object' in codes(tex)
    tex += '\nSee \\ref{fig:audit}.\n'
    assert codes(tex) == []

@pytest.mark.parametrize('variant', ['same', 'title', 'reordered'])
def test_copy_detection(variant):
    worked = pc.WORKED.read_text()
    candidate = worked
    if variant == 'title': candidate = '# Renamed paper\n' + worked.split('\n', 1)[1]
    if variant == 'reordered': candidate = '\n'.join(reversed(worked.split('\n\n')))
    assert pc.is_copy(candidate, worked)
    assert not pc.is_copy(independent_draft(), worked)

@pytest.mark.parametrize('relative', ['runs/job/check.md', 'runs/research/reference/check.md', 'runs/research/reference/writing/check.md'])
def test_protected_output(tmp_path, relative):
    with pytest.raises(ValueError): pc.safe_output(tmp_path / relative, tmp_path)

def test_protected_symlink(tmp_path):
    protected = tmp_path / 'runs'
    protected.mkdir(parents=True)
    (tmp_path / 'alias').symlink_to(protected, target_is_directory=True)
    with pytest.raises(ValueError): pc.safe_output(tmp_path / 'alias/check.md', tmp_path)

def test_cli_gate_fresh_then_reader_then_copy(tmp_path):
    cmd = [sys.executable, str(HERE / 'paper_check.py'), '--check']
    missing = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)
    assert missing.returncode == 1 and 'FAIL' in missing.stdout
    draft = tmp_path / 'work/writing/paper_draft.md'
    draft.parent.mkdir(parents=True)
    draft.write_text(independent_draft())
    reader = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)
    assert reader.returncode == 0 and '0 flags' in reader.stdout
    draft.write_text(pc.WORKED.read_text())
    copied = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)
    assert copied.returncode == 1
    assert 'copied-worked-paper' in (draft.parent / 'paper_check.md').read_text()

def test_gate_cannot_relax_rubric(tmp_path):
    result = subprocess.run([sys.executable, str(HERE / 'paper_check.py'), '--check', '--order', 'title'], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0

def test_templates_exist_and_have_slots_and_questions():
    expected = 'title abstract introduction related_work method experimental_setup results discussion limitations conclusion impact_statement reproducibility_statement'.split()
    for name in expected:
        text = (HERE / 'templates/paper_sections' / (name + '.md')).read_text()
        assert '<!--' in text and '[' in text
        assert all(f'{i}. ' in text for i in (1, 2, 3))

def test_chapter_and_worked_paper_coverage():
    chapter = (pc.ROOT / 'tutorial/00_writing_2_the_research_paper.md').read_text()
    bodies = dict(pc.parse_sections(pc.WORKED.read_text()))
    for name in pc.DEFAULT_ORDER:
        assert name in bodies
        assert pc.WORD.search(pc.prose(bodies[name])), name
    assert chapter.rstrip().endswith('Next: [Writing 3: From draft to published →](00_writing_3_from_draft_to_published.md)')


def test_title_acronym_is_first_use():
    assert 'undefined-acronym' in codes(independent_draft().replace('A controlled derivative audit', 'An XYZ derivative audit'))

def test_latex_escaped_percentage():
    text = independent_draft().replace('0.25 dimensionless units', r'25\%')
    assert 'bare-result-number' not in codes(text)


def test_math_delimited_result_unit():
    text = independent_draft().replace('0.25 dimensionless units', '$0.25$~nats per character')
    assert 'bare-result-number' not in codes(text)


def test_archived_numbers():
    """Recompute paper summaries from original run records, without training."""
    import json
    import statistics
    primary = {}
    worked = pc.WORKED.read_text()
    for rate in ('0.0003', '0.001', '0.003'):
        values = [json.loads((pc.ROOT / f'runs/47/sweep/lr{rate}-s{s}/done.json').read_text())['final_val'] for s in (0, 1)]
        primary[rate] = values
        mean, spread = statistics.mean(values), statistics.stdev(values)
        for value in values + [mean, spread]:
            assert f'{value:.6f}' in worked
        print(f'lr={rate} mean={mean:.6f} sample_sd={spread:.6f}')
    differences = [a-b for a,b in zip(primary['0.001'], primary['0.003'])]
    mean, spread = statistics.mean(differences), statistics.stdev(differences)
    for value in differences + [mean, spread]:
        assert f'{value:.6f}'.replace('-', '−') in worked
    print(f'paired mean={mean:.6f} sample_sd={spread:.6f}')
    for seed in (2,3):
        a,b = [json.loads((pc.ROOT / f'runs/47/replication/lr{rate}-s{seed}/done.json').read_text())['final_val'] for rate in ('0.001', '0.003')]
        assert f'{a-b:.6f}' in worked
