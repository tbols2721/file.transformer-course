"""Arithmetic outputs, transfer controls, prerequisite coverage and safe integration."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'code/math/arithmetic_steps.py'
BOOK = ROOT / 'tutorial/00_math_foundations_1a_arithmetic.md'
MAIN = ROOT / 'tutorial/00_math_foundations_1_numbers_algebra_functions.md'
spec = importlib.util.spec_from_file_location('arithmetic_steps', SCRIPT)
steps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(steps)
TEXT = BOOK.read_text()
PATTERN = (r'\*\*Python check\.\*\* Unit `([^`]+)`:\n\n```python\n(.*?)\n```'
           r'\n\n\*\*Run this unit in the terminal reader\.\*\*[^\n]*'
           r'\n\n\*\*\[run here\]\*\*\n\n```bash\n[^\n]+\n```'
           r'\n\n\*\*\[run here\]\*\*\n\n```text\n(.*?)```')
EXAMPLES = {name: (code, output) for name, code, output in re.findall(PATTERN, TEXT, re.S)}
EXPECTED_ROUTE = ['quantity', 'whole-place', 'compare', 'addition', 'subtraction',
                  'multiplication', 'division', 'negative', 'signed-add',
                  'signed-product', 'order', 'fraction-meaning', 'equivalent',
                  'fraction-compare', 'fraction-add', 'fraction-multiply',
                  'fraction-divide', 'decimal-place', 'ratio', 'percent',
                  'percent-change', 'mean', 'weighted', 'units', 'powers',
                  'zero-negative-power', 'roots', 'square-equations', 'scientific', 'exact', 'represented']


@pytest.mark.parametrize('name', EXPECTED_ROUTE)
def test_independently_run_each_example(name):
    code, expected = EXAMPLES[name]
    ast.parse(code)
    assert code == steps.EXAMPLES[name]
    # Run each published block in a separate process, with no state from another unit.
    result = subprocess.run([sys.executable, '-B', '-c', code],
                            capture_output=True, text=True, check=True, timeout=10)
    assert result.stdout == expected
    assert result.stderr == ''
    cli = subprocess.run([sys.executable, '-B', str(SCRIPT), '--unit', name],
                         capture_output=True, text=True, check=True, timeout=10)
    assert cli.stdout == expected == steps.run_unit(name)
    evidence = json.loads((ROOT / 'runs/math/arithmetic_steps/examples_corrected_final.json').read_text())
    assert evidence[name] == expected


@pytest.mark.parametrize('name', EXPECTED_ROUTE)
def test_numeric_exercise_solutions(name):
    # These independently authored assertions check exercise calculations, not output labels.
    from fractions import Fraction
    import math
    exec(compile(steps.EXERCISE_CHECKS[name], f'exercise:{name}', 'exec'),
         {'Fraction': Fraction, 'math': math})


def test_route_and_unit_coverage():
    assert list(EXAMPLES) == list(steps.EXAMPLES) == list(steps.EXERCISE_CHECKS) == EXPECTED_ROUTE
    sections = re.split(r'^## A\.\d+ ', TEXT, flags=re.M)[1:]
    assert len(sections) == len(EXPECTED_ROUTE)
    for number, section in enumerate(sections, 1):
        section = section.split('<a id="return-route">')[0]
        for label in ['Prerequisites.', 'Vocabulary.', 'Worked calculation.',
                      'Boundary case.', 'Python check.', 'Independent practice.',
                      'Ready for the next step?']:
            assert f'**{label}**' in section
            assert section.split(f'**{label}**', 1)[1].split('\n**', 1)[0].strip(), label
        assert 'We say' in section
        assert '<details><summary>Explained solutions</summary>' in section
        exercise = section.split('**Independent practice.**')[1].split('<details>')[0]
        assert len(re.findall(r'^\d+\. ', exercise, re.M)) == (3 if EXPECTED_ROUTE[number-1] == 'units' else 2)
        solution = section.split('<details><summary>Explained solutions</summary>')[1].split('</details>')[0]
        assert len(re.findall(r'^\d+\. ', solution, re.M)) == (3 if EXPECTED_ROUTE[number-1] == 'units' else 2)
        prereq = section.split('**Prerequisites.**')[1].split('**Vocabulary.**')[0]
        references = [int(x) for x in re.findall(r'\b\d+\b', prereq)]
        assert all(x < number for x in references)


def test_prerequisite_sensitive_transfer_cases():
    from fractions import Fraction as F
    # Part-to-part and part-to-whole ratios differ; sequential percentage bases differ.
    assert F(2, 3) != F(2, 2 + 3)
    assert (1 - F(2, 5)) * (1 - F(1, 4)) == F(9, 20)
    assert 1 - F(2, 5) - F(1, 4) == F(7, 20)
    assert 100 * F(6, 5) * F(4, 5) == 96
    # Pooled accuracy is weighted by count; pooled throughput is weighted by time.
    assert F(7 + 45, 10 + 90) == F(13, 25)
    assert F(10 + 90, 2 + 9) == F(100, 11)
    assert F(10 + 90, 2 + 9) != (F(10, 2) + F(90, 9)) / 2
    assert F(1, 3) - F('0.333333') == F(1, 3000000)
    assert F(0.1) != F('0.1') == F(1, 10)


def load_reader():
    path = ROOT / 'code/research/lesson.py'
    spec = importlib.util.spec_from_file_location('arithmetic_lesson_compat', path)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    return reader


def test_existing_saved_section_positions_and_anchors():
    reader = load_reader()
    # Fingerprint of titles produced by the actual reader at main 6cc3b3f.
    # No title was inserted, removed or reordered; this protects numeric read/runs indices too.
    titles = [section.title for section in reader.split_sections(MAIN.read_text())]
    encoded = json.dumps(titles, ensure_ascii=False).encode()
    assert hashlib.sha256(encoded).hexdigest() == 'deb651d0c53a50770e27826ac40d8f6438894fa3aa317a5c758295799f67921a'
    anchors = re.findall(r'<a id="([^"]+)"', MAIN.read_text())
    assert hashlib.sha256(json.dumps(anchors).encode()).hexdigest() == '419f0cb6d8b1fdc6febb6c909f474d89c3019e1ea22e143889fc5b7dd5b9142d'


def test_catalogue_and_shell_only_execution():
    reader = load_reader()
    catalog = reader.catalogue(ROOT)
    key = 'day0/math_foundations_1a_arithmetic'
    assert catalog[key] == BOOK.resolve()
    assert key != reader.lesson_id(MAIN)
    # New lesson has a distinct folder; no saved main-book position is reinterpreted.
    assert reader.work_path(ROOT, key) != reader.work_path(ROOT, reader.lesson_id(MAIN))
    blocks = list(reader.run_blocks(TEXT))
    assert len(blocks) == len(EXPECTED_ROUTE) + 2
    assert all('arithmetic_steps.py --' in block[0] for block in blocks)
    sections = re.split(r'^## A\.\d+ ', TEXT, flags=re.M)[1:]
    for name, section in zip(EXPECTED_ROUTE, sections):
        section = section.split('<a id="return-route">')[0]
        unit_blocks = list(reader.run_blocks(section))
        assert len(unit_blocks) == 1
        assert unit_blocks[0].command.strip().endswith('--unit ' + name)
        assert unit_blocks[0].expected == EXAMPLES[name][1]
        comparison = reader.numeric_diff(unit_blocks[0].expected, steps.run_unit(name))
        assert 'No pasted output' not in comparison
        assert 'different' not in comparison
    for snippet in steps.EXAMPLES.values():
        assert not list(reader.run_blocks('**[run here]**\n\n```python\n' + snippet + '\n```'))


def slug(heading):
    text = re.sub(r'<[^>]*>', '', heading).lower()
    text = text.replace('`', '')
    text = ''.join(c for c in text if c.isalnum() or c in ' _-')
    return text.replace(' ', '-')


def test_changed_navigation_targets_and_fragments():
    sources = [BOOK, MAIN, ROOT / 'TEACHING_DEPTH.md',
               ROOT / 'tutorial/00_START_HERE.md', ROOT / 'tutorial/38_study_guide.md']
    # Only new links in the old navigation files; all outgoing links in the two new documents.
    for source in sources:
        text = source.read_text()
        if source not in [BOOK, ROOT / 'TEACHING_DEPTH.md']:
            text = '\n'.join(line for line in text.splitlines()
                             if '1a_arithmetic.md' in line or 'TEACHING_DEPTH.md' in line)
        for raw in re.findall(r'\]\(([^\s)]+)\)', text):
            url = urlsplit(raw)
            if url.scheme:
                continue
            target = (source.parent / unquote(url.path)).resolve() if url.path else source
            assert target.exists(), (source, raw)
            if url.fragment:
                content = target.read_text()
                explicit = set(re.findall(r'<a id="([^"]+)"', content))
                headings = {slug(h) for h in re.findall(r'^#{1,6} (.*)$', content, re.M)}
                assert unquote(url.fragment) in explicit | headings, (source, raw)


def test_invalid_cli_input_and_full_check():
    result = subprocess.run([sys.executable, str(SCRIPT), '--unit', 'unknown'], capture_output=True)
    assert result.returncode == 2
    result = subprocess.run([sys.executable, str(SCRIPT), '--unit', 'quantity', '--check'],
                            capture_output=True, text=True, check=True)
    assert result.stdout.endswith(f'Exercise arithmetic checked for {len(EXPECTED_ROUTE)} units.\n')


@pytest.mark.parametrize('terms', [1, 3, 10, 20, 100])
def test_repeated_addition_measures_stored_value_against_exact_target(terms):
    from fractions import Fraction as F
    total, target, error = steps.repeated_addition(terms)
    assert target == F(terms, 10)
    assert abs(float(error)) <= terms * sys.float_info.epsilon * max(1, terms / 10)
    assert error == F(total) - F(terms, 10)
    if terms == 10:
        assert total == 0.9999999999999999
        assert error < 0  # independent control for the default experiment


@pytest.mark.parametrize('terms', [0, -1, 1.5, True])
def test_experiment_rejects_nonpositive_or_noninteger_counts(terms):
    with pytest.raises(ValueError):
        steps.repeated_addition(terms)


def test_fraction_division_increase_requires_positive_divisor():
    from fractions import Fraction as F
    section = TEXT.split('<a id="fraction-divide"></a>')[1].split('<a id="decimal-place"></a>')[0]
    assert 'positive fraction strictly between zero and one' in section
    assert 1 / F(-1, 2) == -2 < 1
    assert (-2) * F(-1, 2) == 1
    for amount in [F(1, 3), F(1), F(7, 2)]:
        for divisor in [F(1, 4), F(1, 2), F(3, 4)]:
            assert amount / divisor > amount
        assert amount / 1 == amount
        assert amount / 2 < amount
        assert amount / F(-1, 2) < 0


def test_prediction_and_log_documentation_matches_reader_path(tmp_path):
    reader = load_reader()
    identifier = reader.lesson_id(BOOK)
    relative = reader.work_path(ROOT, identifier).relative_to(ROOT).as_posix()
    assert relative == 'work/day0/math_foundations_1a_arithmetic'
    do_and_act = TEXT.split('## 🔬 Do:')[1]
    assert do_and_act.count(relative + '/log.md') >= 2
    assert relative + '/notes.md' in do_and_act
    assert 'work/day0/math/arithmetic/' not in TEXT
    sections = reader.split_sections(TEXT)
    first, prompt = reader.prediction_prompt(sections)
    assert '🔬 Do' in sections[first].title
    assert reader.gate(sections, first, tmp_path) is not None
    (tmp_path / 'notes.md').write_text('Prediction: stored sum is smaller than the exact target.\n')
    assert reader.gate(sections, first, tmp_path) is not None
    (tmp_path / 'log.md').write_text('Prediction: stored sum is smaller than the exact target.\n')
    assert reader.gate(sections, first, tmp_path) is None


def test_unit_shell_execution_compares_reference_without_using_learner_data(tmp_path, capsys):
    reader = load_reader()
    sections = reader.split_sections(TEXT)
    index, section = next((i, s) for i, s in enumerate(sections)
                          if '**Python check.** Unit `fraction-divide`:' in s.text)
    state = reader.load_progress(tmp_path)
    assert reader.run_section(section, index, tmp_path, state, ROOT, yes=True) == 0
    captured = capsys.readouterr().out
    assert 'Numeric comparison' in captured
    assert 'No pasted output to compare' not in captured
    assert 'different' not in captured
    assert (tmp_path / state['runs'][0]['raw']).read_text() == EXAMPLES['fraction-divide'][1]
    assert reader.load_progress(tmp_path)['runs'][0]['returncode'] == 0
    assert 'different' in reader.numeric_diff('1\n', '999\n')


def test_mean_and_root_units_have_prerequisite_safe_scope():
    assert EXPECTED_ROUTE.index('mean') < EXPECTED_ROUTE.index('weighted') < EXPECTED_ROUTE.index('units')
    parts = {name: TEXT.split(f'<a id="{name}"></a>')[1].split('<a id=')[0]
             for name in ['mean', 'weighted', 'units', 'roots', 'square-equations', 'scientific']}
    assert 'observations' in parts['mean'] and 'share' in parts['mean']
    assert 'records per second' not in parts['weighted']
    assert 'one hundred elevenths' in parts['units']
    assert 'Later depth.' in parts['roots']
    assert 'x^2=49' not in parts['roots']
    assert 'x^2=49' in parts['square-equations']
    assert 'one distinct solution' in parts['square-equations']
    assert 'absolute value' not in parts['scientific']
