"""CPU/offline checks for the Fall 2026 CS 61A mirror and worked answers."""
from pathlib import Path
import importlib.util
import json
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit

from course_assets import check_targets, require

ROOT = Path(__file__).resolve().parents[2]
COURSE = ROOT / 'courses/berkeley_cs61a'
REFILL = 'bash courses/berkeley_cs61a/fetch.sh'


def load(path):
    spec = importlib.util.spec_from_file_location('cs61a_' + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_required_structure_and_inventory():
    for name in ['README.md', 'MAP.md', 'fetch.sh', 'textbook', 'lectures', 'labs',
                 'homework', 'discussions', 'projects', 'exams', 'notes', 'code']:
        assert (COURSE / name).exists(), name
    readme = (COURSE / 'README.md').read_text()
    assert 'private study only' in readme
    assert 'Attribution-ShareAlike 3.0' in readme
    inventory = json.loads((COURSE / 'inventory.json').read_text())
    for item in inventory['lectures']:
        assert item['path'] in readme
        assert (COURSE / item['path']).is_file()
    for item in inventory['assignments']:
        assert item['handout'] in readme
        assert (COURSE / item['handout']).is_file()
    assert len(inventory['lectures']) == 40
    assert sum(item['published'] for item in inventory['lectures']) == 17
    assert len(inventory['assignments']) == 19
    assert len(inventory['exams']) == 189
    # assets/ is gitignored as a whole (lecture PDFs); fetch.sh restores it.
    require([COURSE / 'assets'], REFILL)


def test_map_and_fetch_script():
    text = (COURSE / 'MAP.md').read_text()
    assert '🔬 Do' in text and '📓 Act' in text
    assert 'work/courses/cs61a/log.md' in text
    assert 'critique_prompt.md' in text
    subprocess.run(['bash', '-n', str(COURSE / 'fetch.sh')], check=True)


def test_local_markdown_links():
    errors = []
    # Unmodified source archives/vendor docs are provenance, not converted navigation.
    for path in COURSE.rglob('*.md'):
        if any(part in {'starter', '.grader', 'assets'} for part in path.relative_to(COURSE).parts):
            continue
        text = re.sub(r'^\s*(`{3,}|~{3,}).*?^\s*\1\s*$', '', path.read_text(), flags=re.M | re.S)
        text = re.sub(r'`[^`\n]*`', '', text)
        for target in re.findall(r'!?\[[^\]\n]*\]\(([^\s)]+)(?:\s+[^)]*)?\)', text):
            target = target.strip('<>')
            if target.startswith(('#', '/', '$', '{')) or urlsplit(target).scheme:
                continue
            local = unquote(target.split('#', 1)[0].split('?', 1)[0])
            if local and not (path.parent / local).exists():
                errors.append((f'{path.relative_to(COURSE)}: {target}', path.parent / local))
    check_targets(errors, REFILL)


def test_hw01_against_independent_factor_oracle():
    m = load(COURSE / 'homework/hw01/solutions/hw01.py')
    for n in range(2, 300):
        assert m.largest_factor(n) == max(d for d in range(1, n) if n % d == 0)


def test_lab01_double_eights():
    m = load(COURSE / 'labs/lab01/solutions/lab01.py')
    for n in range(10000):
        assert m.double_eights(n) == ('88' in str(n))


def test_hw02_higher_order_functions():
    m = load(COURSE / 'homework/hw02/solutions/hw02.py')
    plus = lambda x: x + 1
    square = lambda x: x * x
    for n in range(1, 12):
        assert m.product(n, plus) == __import__('math').factorial(n+1)
    assert m.composite_identity(plus, square)(0) is True
    assert m.composite_identity(plus, square)(2) is False


def test_complete_worked_solution_doctests():
    result = subprocess.run([sys.executable, str(COURSE / 'homework/verify_solutions.py')],
                            cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'failed=0' in result.stdout or '0 failed' in result.stdout


def test_exam_python_answers():
    m = load(COURSE / 'exams/solutions/worked.py')
    m.check_midterm()
    m.check_final()


def test_exam_scheme_answers():
    result = subprocess.run([sys.executable, str(COURSE / 'exams/solutions/scheme_check.py')],
                            cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'PASS:' in result.stdout
