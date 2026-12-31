"""Each RT2 driver imports and executes --smoke in an isolated CPU process (<10s)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import pytest

ROOT = Path(__file__).resolve().parents[2]
DRIVERS = [
    'ch10_smoothing', 'ch11_padding', 'ch12_online_softmax', 'ch13_causal_control',
    'ch14_bpe_budget', 'ch15_gradient_audit', 'ch16_ngram_sweep', 'ch17_lora_rank',
    'ch18_warmup_sweep',
]


@pytest.mark.parametrize('driver', DRIVERS)
def test_import_and_smoke(driver, tmp_path):
    env = dict(os.environ, OMP_NUM_THREADS='4', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               PYTHONPATH=str(ROOT/'code/research/experiments'), PYTHONDONTWRITEBYTECODE='1')
    # Import is inside the timed process: expensive import side effects count too.
    command = [sys.executable, '-c',
               'import importlib,sys; importlib.import_module(sys.argv[1]).main(sys.argv[2:])',
               driver, '--smoke', '--out', str(tmp_path)]
    start = time.monotonic()
    result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr
    assert time.monotonic()-start < 10
    rows = json.loads((tmp_path/'results.json').read_text())
    metadata = json.loads((tmp_path/'environment.json').read_text())
    assert rows and metadata['smoke'] is True and metadata['threads'] == 4
    assert result.stdout == (tmp_path/'raw.txt').read_text()
    # Independent checks on the scientific properties, not just successful exit.
    if driver == 'ch10_smoothing':
        assert rows[1]['exclude_correct_nats'] == pytest.approx(0.434944202258, abs=1e-10)
    elif driver == 'ch11_padding':
        assert all(r['masked_delta'] < 1e-12 < r['unmasked_delta'] for r in rows)
    elif driver == 'ch12_online_softmax':
        assert {r['chunk'] for r in rows} == {1,5,37}
        assert max(r['max_abs_error'] for r in rows) < 1e-5
    elif driver == 'ch13_causal_control':
        assert [r['prefix_max_delta'] == 0 for r in rows] == [True, False]
    elif driver == 'ch14_bpe_budget':
        assert rows[-1]['tokens'] < rows[0]['tokens']
        assert rows[-1]['unk'] == rows[0]['unk']
    elif driver == 'ch15_gradient_audit':
        assert {r['tied'] for r in rows} == {True, False}
        assert all(r['grad_max_error'] < 1e-12 < r['doubled_grad_error'] for r in rows)
    elif driver == 'ch16_ngram_sweep':
        assert len({r['positions'] for r in rows}) == 1
        assert all(r['ppl_per_byte'] == pytest.approx(2**r['bits_per_byte']) for r in rows)
    elif driver == 'ch17_lora_rank':
        assert all(r['trainable'] == 32*r['rank'] and r['merge_max_error'] < 1e-5 for r in rows)
    elif driver == 'ch18_warmup_sweep':
        assert {r['warmup'] for r in rows} == {0,100}
        assert all(r['steps'] == 2 for r in rows)
