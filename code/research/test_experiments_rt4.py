"""CPU smoke contracts; imports plus actual --smoke execution, <=10s per driver."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import os
import pytest, shutil

ROOT = Path(__file__).resolve().parents[2]
DRIVERS = ['ch27_job_status','ch27b_reachability','ch28_gemm_shapes',
           'ch28b_environment_scope','ch29_repeatability','ch30_launch_contract']

@pytest.mark.parametrize('name', DRIVERS)
def test_cpu_smoke(name):
    if name == 'ch27_job_status' and shutil.which('tmux') is None:
        pytest.skip('needs tmux (run this one on the Spark)')
    directory = ROOT/'code/research/experiments'
    # Import every driver in the test process; imports must not run the experiment.
    sys.path.insert(0, str(directory))
    try:
        spec = importlib.util.spec_from_file_location(name, directory/(name+'.py'))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert callable(module.main)
    finally:
        sys.path.pop(0)
    # A system temp folder: a test run never writes under the reader's work/.
    # Chapter 27's launcher (code/nvidia/remote_run.sh --here) writes job_<hex>.cmd and
    # job_<hex>.log into ~/file.transformer/work/chapters/ch27; the driver must remove both.
    job_folders = {ROOT/'work/chapters/ch27', Path.home()/'file.transformer/work/chapters/ch27'}
    job_files = lambda: {str(p) for folder in job_folders for p in folder.glob('job_*')}
    before = job_files()
    with tempfile.TemporaryDirectory(prefix=name+'-') as scratch:
        env = dict(os.environ, OMP_NUM_THREADS='4', CUDA_VISIBLE_DEVICES='',
                   PYTHONDONTWRITEBYTECODE='1')
        result = subprocess.run([sys.executable,str(directory/(name+'.py')),'--smoke','--out',scratch],
                                env=env,capture_output=True,text=True,timeout=10)
        assert result.returncode == 0, result.stderr
        data = json.loads((Path(scratch)/'results.json').read_text())
        assert data['device'] == 'cpu' and data['smoke'] is True
        assert data['sources'] and (Path(scratch)/'raw.txt').read_text() == result.stdout
        rows = data['rows']
        if name.startswith('ch27_'):
            assert [r['job'] for r in rows] == [0,7]
            assert all(r['launcher']==0 and r['payload'] for r in rows)
            assert job_files() - before == set(), 'the driver left launcher files under work/chapters/ch27'
        elif name.startswith('ch27b_'):
            assert [r['http'] for r in rows] == [503,200,None]
            assert [r['tcp'] for r in rows] == [True,True,False]
        elif name.startswith('ch28_'):
            assert len(rows)==8 and all(r['ms']>0 and r['tflops']>0 for r in rows)
            for row in rows:
                assert row['tflops'] == pytest.approx(2*row['n']**3/(row['ms']/1000)/1e12)
        elif name.startswith('ch28b_'):
            assert rows == dict(existing_before='2',new_default='4',new_override='2',existing_after='2')
        elif name.startswith('ch29_'):
            assert len(rows)==2 and all(r['scatter_equal'] and r['loss_equal'] for r in rows)
        else:
            assert len(rows)==8 and all(r['loopback'] and r['threads']=='8' for r in rows)
            assert len({(r['gpu'],r['private'],r['user']) for r in rows})==8
            assert data['containers_started']==data['images_pulled']==0
