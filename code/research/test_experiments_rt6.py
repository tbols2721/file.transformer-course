"""CPU smoke contracts for all nine RT6 drivers; no cached model/data required."""
import importlib
import json
from pathlib import Path
import sys
import tempfile
import time

import pytest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent/'experiments'))
DRIVERS = ['ch37_lr_rehearsal', 'ch39_shard_sampling', 'ch40_precision_replay',
           'ch41_calibration_shift', 'ch42_paired_protocol', 'ch43_kl_tradeoff',
           'ch44_resume_intervention', 'ch45_cache_contract', 'ch46_completion_contract']


@pytest.mark.parametrize('name', DRIVERS)
def test_cpu_smoke(name):
    start = time.perf_counter()
    module = importlib.import_module(name)
    # A system temp folder: a test run never writes under the reader's work/.
    with tempfile.TemporaryDirectory(prefix=name+'-') as folder:
        r = module.main(['--smoke', '--out', folder])
        assert r['device'] == 'cpu' and r['smoke']
        assert (Path(folder)/'raw.txt').stat().st_size > 0
        if r['chapter'] == 37:
            assert len({x['targets'] for x in r['rows']}) == 1
            assert len(list((Path(folder)/'arms').glob('*/done.json'))) == 2
            configs = [json.loads(p.read_text()) for p in (Path(folder)/'arms').glob('*/config.json')]
            assert sorted(c['lr'] for c in configs) == [.0003, .003]
        elif r['chapter'] == 39:
            assert all(x['shifted'] and not x['writable'] for x in r['rows'])
            assert r['rows'][0]['weighted_short'] < r['rows'][0]['uniform_short']
        elif r['chapter'] == 40:
            assert set(r['results']) == {'fp32', 'bf16'}
            assert all(len(x['losses']) == 2 and x['skipped'] == 0 for x in r['results'].values())
        elif r['chapter'] == 41:
            assert all(x[k] >= 0 for x in r['rows'] for k in ['weight_mse','calibration','held','shifted'])
            assert r['rows'][0]['method'] == 'RTN' and r['rows'][1]['method'] == 'GPTQ'
        elif r['chapter'] == 42:
            assert r['paired']['mean'] == 0 and r['gains'] == r['losses'] == 1
            assert r['paired']['low'] < 0 < r['paired']['high']
        elif r['chapter'] == 43:
            assert all(len(x['history']) == 3 and 0 <= x['reward'] <= 6 for x in r['rows'])
        elif r['chapter'] == 44:
            stale, fresh, restored = r['rows']
            assert not stale['owner_matches'] and stale['actual_delta'] == 0
            assert fresh['owner_matches'] and fresh['replay_max_error'] > 0
            assert restored['owner_matches'] and restored['replay_max_error'] == 0
        elif r['chapter'] == 45:
            assert all(x['max_error'] < 1e-6 and x['stored_kv_heads'] == 2 for x in r['rows'])
        elif r['chapter'] == 46:
            good, bad = r['rows']
            assert r['pad_equals_eos'] and good['eos_targets'] == 2 and bad['eos_targets'] == 0
            assert good['eos_position_grad_l1'] > 0 and bad['eos_position_grad_l1'] == 0
    assert time.perf_counter()-start < 10, 'each imported smoke must complete within ten seconds'


def test_out_guard_accepts_work_or_fresh_temp_only():
    import rt6_common
    for bad in [ROOT/'runs/rt6-guard-test', Path.home()/'rt6-guard-test', Path(tempfile.gettempdir())]:
        with pytest.raises(SystemExit):
            rt6_common.cli(37, lambda *a: None, lambda *a: None, ['--smoke', '--out', str(bad)])
        assert not (ROOT/'runs/rt6-guard-test').exists() and not (Path.home()/'rt6-guard-test').exists()
