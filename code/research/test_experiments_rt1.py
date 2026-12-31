"""CPU regression checks for every RT1 driver, including its artifact contract."""
import importlib.util
import json
from pathlib import Path
import sys
import time

import pytest

EXPERIMENTS = Path(__file__).parent / 'experiments'
DRIVERS = sorted(EXPERIMENTS.glob('ch0[2-9]_*.py'))

@pytest.mark.parametrize('path', DRIVERS, ids=lambda path: path.stem)
def test_smoke(path, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXPERIMENTS))
    start = time.monotonic()
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path / path.stem
    result = module.main(['--smoke','--out',str(out)])
    elapsed = time.monotonic()-start
    assert elapsed < 10, f'{path.name}: {elapsed:.2f}s exceeds smoke budget'
    assert result['rows']
    assert all(len(row)==len(result['columns']) for row in result['rows'])
    assert json.loads((out/'results.json').read_text()) == result
    assert 'mode=smoke' in (out/'raw.txt').read_text()
    metadata = json.loads((out/'metadata.json').read_text())
    assert metadata['device']=='cpu' and metadata['smoke'] is True
    assert all(len(value)==64 for value in metadata['sha256'].values())
    ch = path.name[2:4]
    rows=result['rows']
    if ch=='02':
        assert rows[1][3] < 1e-12 < rows[2][3]
    elif ch=='03':
        assert rows[-1][1] < 1e-8
    elif ch=='04':
        assert rows[1][1] == pytest.approx(2*rows[0][1])
        assert rows[2][2] == 0
    elif ch=='05':
        assert [r[2] for r in rows if r[1]=='lowest']==[7,4,2]
        assert all(r[3]==1 for r in rows if r[1]=='zoo')
    elif ch=='06':
        assert rows[0][3]>0 and rows[1][3]==0
    elif ch=='07':
        assert all(r[2]<1e-12 if r[1]!='fixed_positions' else r[2]>1e-3 for r in rows)
    elif ch=='08':
        assert all(r[1]<1e-12 and r[2]>.001 for r in rows)
    elif ch=='09':
        assert [r[1] for r in rows]==[0,2,0,2,0,2]
        assert all(rows[i+1][2]<rows[i][2] for i in (0,2,4))
