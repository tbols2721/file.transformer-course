"""CPU smoke runs plus scientific invariants for each RT3 experiment."""
import importlib
import json
import math
import sys
import time
from pathlib import Path

import pytest

EXPERIMENTS = Path(__file__).parent / 'experiments'
sys.path.insert(0, str(EXPERIMENTS))
DRIVERS = ['ch19_lr_sweep','ch20_head_intervention','ch21_count_audit',
           'ch22_saved_memory','ch23_batch_audit','ch24_preference_audit',
           'ch25_window_sweep','ch26_spatial_control']


@pytest.mark.parametrize('name', DRIVERS)
def test_driver_smoke(name, tmp_path):
    start = time.perf_counter()
    driver = importlib.import_module(name)
    rows = driver.main(['--smoke','--out',str(tmp_path)])
    assert time.perf_counter()-start < 10, 'smoke budget exceeded'
    assert json.loads((tmp_path/'results.json').read_text()) == rows
    assert json.loads((tmp_path/'manifest.json').read_text())['smoke'] is True
    assert all(math.isfinite(v) for row in rows for v in row.values() if isinstance(v,float))
    chapter = int(name[2:4])
    if chapter == 19:
        assert {r['peak_lr'] for r in rows} == {0.001,0.003}
        assert all(r['steps']==2 for r in rows)
    elif chapter == 20:
        assert {r['mode'] for r in rows} == {'mean','zero'}
        assert len({r['intact_nats'] for r in rows}) == 1
        assert all(abs(r['ablated_nats']-r['intact_nats']-r['delta_nats']) < 2e-6 for r in rows)
    elif chapter == 21:
        assert rows[2]['computed']-rows[0]['computed'] == 4000*512
        assert rows[3]['computed']-rows[1]['computed'] == 4000*1024
        assert rows[0]['computed'] == 63082496
    elif chapter == 22:
        assert all(r['gap_bytes']==0 for r in rows)
        assert rows[1]['saved_bytes'] > rows[0]['saved_bytes']
        assert len({r['tokens'] for r in rows}) == 1
    elif chapter == 23:
        a,b = rows
        assert a['batches']==b['batches'] and a['real_cells']==b['real_cells']
        assert a['target_tokens']==b['target_tokens']
        assert a['padded_cells']>b['padded_cells']
    elif chapter == 24:
        assert rows[0]['final_true'] < 0.6 < rows[2]['final_true']
        assert rows[0]['dpo_loss'] == rows[2]['dpo_loss']
    elif chapter == 25:
        assert len({r['params'] for r in rows})==1
        assert {r['window'] for r in rows}=={8,64}
    elif chapter == 26:
        assert rows[0]['test_acc']==0.5
        assert float(rows[0]['paired_logit_gap'])<1e-5
