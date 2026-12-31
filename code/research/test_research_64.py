"""Chapter 64 template/render checks and evidence arithmetic. No training in tests.

Run directly to reproduce the chapter's small arithmetic examples:
  .venv/bin/python code/research/test_research_64.py
"""
from pathlib import Path
import json
import math
import re
import statistics

ROOT = Path(__file__).resolve().parents[2]


def render_template(text, values):
    """Strict placeholder substitution: omission is an error, never silent deletion."""
    keys = set(re.findall(r"\{\{([A-Z_]+)\}\}", text))
    missing = keys - values.keys()
    if missing:
        raise ValueError(f"missing fields: {sorted(missing)}")
    return re.sub(r"\{\{([A-Z_]+)\}\}", lambda m: str(values[m[1]]), text)


def examples():
    """Designed arithmetic fixtures, not empirical observations."""
    return {
        'accuracy_step_n100': 1 / 100,
        'accuracy_se_80_of_100': math.sqrt(.8 * .2 / 100),
        'at_least_one_false_positive_20_independent_tests': 1 - .95 ** 20,
        'paired_example_mean': statistics.mean([.02, -.01, .05]),
        'paired_example_sd': statistics.stdev([.02, -.01, .05]),
    }


def test_templates_exist_and_render():
    from markdown_it import MarkdownIt
    for name in ['standards.md', 'validity_audit_template.md']:
        text = (ROOT / 'code/research' / name).read_text()
        keys = set(re.findall(r"\{\{([A-Z_]+)\}\}", text))
        assert keys
        rendered = render_template(text, {k: f'explicit value for {k}' for k in keys})
        assert '{{' not in rendered
        assert rendered.startswith('# ')
        assert rendered.count('```') % 2 == 0
        assert all(f'explicit value for {k}' in rendered for k in keys)
        html = MarkdownIt().render(rendered)
        assert '<h1>' in html and '<p>' in html
        assert '{{' not in html
        if name == 'standards.md':
            assert html.count('<li>') == 10
        else:
            assert html.count('<h2>') == 5


def test_render_rejects_missing_field():
    import pytest
    with pytest.raises(ValueError, match='CLAIM'):
        render_template('# {{CLAIM}}', {})


def test_audit_preserves_evidence_and_unknowns():
    text = (ROOT / 'code/research/validity_audit_template.md').read_text()
    keys = set(re.findall(r"\{\{([A-Z_]+)\}\}", text))
    values = dict.fromkeys(keys, 'unknown; requires measurement')
    values['EVIDENCE'] = 'runs/research/reference/ch64/summary.json'
    rendered = render_template(text, values)
    assert values['EVIDENCE'] in rendered
    assert 'Error bar' in rendered and 'unknown; requires measurement' in rendered
    assert 'retrospective' in rendered


def test_measured_summary_matches_raw_pairs():
    p = ROOT / 'runs/research/reference/ch64'
    summary = json.loads((p / 'summary.json').read_text())
    differences = []
    for row in summary['rows']:
        seed = row['seed']
        a, b = [json.loads((p / f'lr{lr}-s{seed}/done.json').read_text())
                for lr in ['0.001', '0.003']]
        assert a['seed'] == b['seed'] == seed
        assert a['steps'] == b['steps'] == 120
        assert row['control'] == a['final_val']
        assert row['candidate'] == b['final_val']
        differences.append(a['final_val'] - b['final_val'])
    assert summary['paired_mean'] == statistics.mean(differences)
    assert summary['paired_sd'] == statistics.stdev(differences)


def test_analyze_ch64_replays_reference_without_touching_it(tmp_path):
    import hashlib
    import importlib.util
    import pytest
    spec = importlib.util.spec_from_file_location('analyze_ch64', ROOT / 'code/research/analyze_ch64.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    ref = ROOT / 'runs/research/reference/ch64'
    before = hashlib.sha256((ref / 'summary.json').read_bytes()).hexdigest()
    out = tmp_path / 'summary.json'
    summary = mod.main([str(ref), '--threshold', '0.02', '--out', str(out)])
    author = json.loads((ref / 'summary.json').read_text())
    for k in ['rows', 'paired_mean', 'paired_sd', 'prediction_met']:
        assert summary[k] == author[k]
    assert json.loads(out.read_text())['threshold'] == 0.02
    assert hashlib.sha256((ref / 'summary.json').read_bytes()).hexdigest() == before
    with pytest.raises(SystemExit):  # the threshold must be the reader's, never a hidden default
        mod.main([str(ref), '--out', str(out)])
    with pytest.raises(SystemExit):  # never write into the author's evidence
        mod.main([str(ref), '--threshold', '0.02', '--out', str(ref / 'summary.json')])


if __name__ == '__main__':
    print(json.dumps(examples(), indent=2))
