"""CPU checks of the statistical mechanism and Chapter 52 artifact contract."""
import importlib.util
from pathlib import Path
import re
import subprocess
import sys
import pytest

from runs_artefacts import require_runs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location('power52', HERE / 'power_sim.py')
power = importlib.util.module_from_spec(spec)
spec.loader.exec_module(power)
spec_r = importlib.util.spec_from_file_location('render52', HERE / 'render_template.py')
renderer = importlib.util.module_from_spec(spec_r)
spec_r.loader.exec_module(renderer)


def test_power_matches_analytic_and_null_family():
    rows = power.simulate(40, 8, .01, .02, 50000)
    plain, adjusted = rows
    assert abs(plain['power'] - plain['analytic_power']) < .012
    assert abs(adjusted['power'] - adjusted['analytic_power']) < .012
    assert abs(plain['null_any'] - (1-.95**8)) < .012
    assert abs(adjusted['null_any'] - (1-(1-.05/8)**8)) < .012
    assert adjusted['power'] < plain['power']
    assert adjusted['null_any'] < plain['null_any']


def test_null_and_direction_symmetry():
    null = power.simulate(10, 1, 0, .02, 50000)[0]
    negative = power.simulate(40, 1, -.01, .02, 50000)[0]
    positive = power.simulate(40, 1, .01, .02, 50000)[0]
    assert abs(null['power'] - .05) < .01
    assert abs(negative['power'] - positive['power']) < .012
    assert positive == power.simulate(40, 1, .01, .02, 50000)[0]


@pytest.mark.parametrize('sigma', [0, -1, float('nan')])
def test_invalid_noise(sigma):
    with pytest.raises(ValueError):
        power.simulate(3, 1, .01, sigma, 100)


def test_cli_help_and_recorded_artifacts(tmp_path):
    help_run = subprocess.run([sys.executable, str(HERE/'power_sim.py'), '--help'],
                              capture_output=True, text=True, check=True)
    assert '--sigma' in help_run.stdout
    run = subprocess.run([sys.executable, str(HERE/'power_sim.py'), '--out', str(tmp_path)],
                         capture_output=True, text=True, check=True)
    assert (tmp_path/'config.json').is_file()
    require_runs('runs/52')
    assert run.stdout == (ROOT/'runs/52/power_output.txt').read_text()
    assert (tmp_path/'results.csv').read_text() == (ROOT/'runs/52/power/results.csv').read_text()


@pytest.mark.parametrize('name', ['project_plan_template.md', 'litreview_template.md',
                                  'ch52_results_template.md', 'ch52_review_template.md'])
def test_templates_render(name):
    source = (HERE/name).read_text()
    slots = renderer.slots(source)
    assert slots
    rendered = renderer.render(source, {slot: 'Example evidence' for slot in slots})
    assert not renderer.slots(rendered)
    assert 'Example evidence' in rendered


def test_chapter_contract_and_measured_rows():
    chapter = (ROOT/'tutorial/52_your_research_project.md').read_text()
    assert len(re.findall(r'^## 52\.[1-8] ', chapter, re.M)) == 8
    assert chapter.count('> **Mental model**') == 8
    for emoji in ['🧠 Think:', '🔬 Do:', '🛠 Build:', '🗣 Speak:', '📓 Act:']:
        assert chapter.count('### '+emoji) == 1
    assert chapter.rstrip().endswith('(53_path_to_a_research_lab.md)')
    abstract = chapter.split('A 150-word abstract about the measured result:\n\n> ')[1].split('\n\n')[0]
    assert abstract.strip()  # measured argument required, independent of word count
    require_runs('runs/52')
    output = (ROOT/'runs/52/power_output.txt').read_text()
    for line in chapter.splitlines():
        if re.match(r'^\s*\d+\s+\d+\s+(none|bonferroni)\s+', line):
            assert line in output.splitlines()
