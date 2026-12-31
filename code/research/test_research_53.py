"""CPU-only behavioral checks for Chapter 53 deliverables."""
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

from ch53_evidence import attention, audit, digest, experiment
from render_template import render, slots
from runs_artefacts import require_runs

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / 'code/research'

@pytest.mark.parametrize('seed', [0, 1, 2, 9])
@pytest.mark.parametrize('tile', [1, 7, 23, 30])
def test_online_attention_equivalence(seed, tile):
    # Includes a remainder tile, single-key tiles and a tile longer than input.
    error = attention(seed, tile)
    assert np.isfinite(error)
    assert error < 1e-12

def test_ablation_and_tampering(tmp_path):
    out = tmp_path / 'run'
    experiment(out)
    full = json.loads((out / 'complete.json').read_text())
    source = CODE / 'ch53_evidence.py'
    result = out / 'results.json'
    assert all(audit(full, source, result).values())
    assert sum(audit(json.loads((out / 'abridged.json').read_text()), source, result).values()) == 3
    assert not audit(json.loads((out / 'tampered.json').read_text()), source, result)['result_sha256']
    result.write_text('[]\n')
    assert not audit(full, source, result)['result_sha256']
    different_source = tmp_path / 'changed.py'
    different_source.write_text('# different source\n')
    assert not audit(full, different_source, result)['source_sha256']
    with pytest.raises(FileExistsError):
        experiment(out)

@pytest.mark.parametrize('name', ['research_statement_template.md', 'cv_template.md'])
def test_templates_render_without_missing_slots(name):
    text = (CODE / name).read_text()
    names = slots(text)
    assert names
    values = {key: f'Filled {key.lower()}' for key in names}
    result = render(text, values)
    assert not slots(result)
    assert all(value in result for value in values.values())
    assert slots(render(text, {})) == names  # incomplete templates remain visible

def test_cli_help_and_numbers():
    for argument in ('--help', 'numbers'):
        proc = subprocess.run([sys.executable, str(CODE / 'ch53_evidence.py'), argument],
                              capture_output=True, text=True, check=True)
        assert proc.stdout
    assert '112.0' in proc.stdout
    assert 'not hardware measurements' in proc.stdout

def test_bank_and_chapter_contract():
    bank = (CODE / 'interview_bank.md').read_text()
    assert re.findall(r'^### Q(\d+)\.', bank, re.M) == [f'{i:02d}' for i in range(1, 61)]
    assert bank.count('**Answer:**') == 60
    chapter = (ROOT / 'tutorial/53_path_to_a_research_lab.md').read_text()
    for i in range(1, 9):
        section = chapter.split(f'## 53.{i} ', 1)[1]
        assert section.splitlines()[2] == '> **Mental model**'
    for heading in ('🧠 Think: the question behind this chapter', '🔬 Do: an experiment, end to end',
                    '🛠 Build: the artefact', '🗣 Speak: explain it out loud', '📓 Act: the researcher\'s log'):
        assert '### ' + heading in chapter
    abstract = next(line[2:] for line in chapter.splitlines() if line.startswith('> We examined'))
    assert abstract.strip()  # measured argument required, independent of word count
    assert chapter.rstrip().endswith('Next: [Chapter 54: Thinking and communicating like a researcher: claims, explanations, talks, discussions →](54_communicating_like_a_researcher.md)')
    require_runs('runs/53')
    assert (ROOT / 'runs/53/evidence/stdout.txt').read_text().strip() in chapter
    assert (ROOT / 'runs/53/numbers.txt').read_text().strip() in chapter
