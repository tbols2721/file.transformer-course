"""CPU-only checks for actual research failure modes and artifact interfaces."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('scaling49',HERE/'scaling49.py')
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

def test_frontier_rejects_dominated_and_equal_compute():
    rows=[{'compute_proxy':c,'val_loss':l} for c,l in [(2,5),(1,6),(2,4),(3,5),(4,3)]]
    assert [(r['compute_proxy'],r['val_loss']) for r in m.frontier(rows)]==[(1,6),(2,4),(4,3)]

def test_windows_shift_and_no_cross_source():
    arrays=[np.arange(40),np.arange(100,160)]
    x,y=m.windows(arrays,30,8,np.random.default_rng(0))
    assert tuple(x.shape)==(30,8)
    assert np.array_equal(x[:,1:].numpy(),y[:,:-1].numpy())
    assert np.all((y-x).numpy()==1)
    xx,yy=m.windows(arrays,30,8,np.random.default_rng(0))
    assert np.array_equal(x,xx) and np.array_equal(y,yy)

def test_short_source_rejected():
    with pytest.raises(ValueError): m.windows([np.arange(8)],1,8,np.random.default_rng(0))

@pytest.mark.parametrize('script',['scaling49.py','run_scaling49.py','numbers49.py','repro_repo_skeleton/scripts/reproduce.py'])
def test_help(script):
    p=subprocess.run([sys.executable,str(HERE/script),'--help'],text=True,capture_output=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
    assert p.returncode==0 and 'usage:' in p.stdout

def test_templates_have_required_fields():
    plan=(HERE/'repro_plan_template.md').read_text().replace('{{title}}','CPU test')
    assert '{{title}}' not in plan
    for phrase in ['Claim','Figure','Scale-down','Budget','Success','NOT reproduce']: assert phrase in plan
    for phrase in ['Date','Question','Prediction','Result','Surprise','Next']:
        assert phrase in (HERE/'research_log_template.md').read_text()

def test_cpu_end_to_end(tmp_path):
    data=tmp_path/'data'; data.mkdir()
    for split in ['train','val']:
        np.savez(data/f'{split}.npz',source0=np.arange(160,dtype=np.uint8))
    out=tmp_path/'run'
    p=subprocess.run([sys.executable,str(HERE/'scaling49.py'),'train','--device','cpu','--data',str(data),'--out',str(out),'--size','smoke','--steps','2','--block','8','--batch','2','--eval-batches','2'],capture_output=True,text=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'4','PYTHONDONTWRITEBYTECODE':'1'})
    assert p.returncode==0,p.stderr
    r=json.loads((out/'result.json').read_text())
    assert r['tokens']==32 and r['status']=='complete' and np.isfinite(r['val_loss'])
    assert (out/'final.pt').exists()
    cfg=json.loads((out/'config.json').read_text())
    assert cfg['environment']['device']=='cpu'
    assert r['compute_proxy']==6*r['params']*r['tokens']


def test_prepare_relative_output_preserves_source_provenance(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = Path('relative-data')
    out.mkdir()
    (out/'alice.txt').write_text('*** START OF THE PROJECT GUTENBERG EBOOK\n' + 'local offline fixture ' * 100 + '\n*** END OF THE PROJECT GUTENBERG EBOOK')
    m.prepare(out)
    manifest = json.loads((out/'manifest.json').read_text())
    assert (m.ROOT/manifest['sources'][1]['path']).resolve() == (out/'alice.txt').resolve()
    assert manifest['sources'][1]['sha256'] == m.digest(out/'alice.txt')
    assert all((out/f'{split}.npz').is_file() for split in ['train', 'val', 'test'])

def test_numbers49_runs_on_a_clone_from_the_tracked_manifest(tmp_path):
    # runs/49/data/manifest.json is not tracked; runs/49/prepare.log holds the same JSON.
    import importlib.util
    spec=importlib.util.spec_from_file_location('numbers49_under_test',HERE/'numbers49.py')
    n=importlib.util.module_from_spec(spec); spec.loader.exec_module(n)
    root=HERE.parents[1]
    assert n.MANIFESTS==('runs/49/data/manifest.json','runs/49/prepare.log')
    tracked,_=n.load_manifest(root/'runs/49/prepare.log')
    assert sum(x['train'] for x in tracked['counts'])==170353
    # A checkout that has only the tracked file: the fallback is used.
    (tmp_path/'runs/49').mkdir(parents=True)
    (tmp_path/'runs/49/prepare.log').write_text((root/'runs/49/prepare.log').read_text())
    m,source=n.load_manifest(root=tmp_path)
    assert source==tmp_path/'runs/49/prepare.log' and m==tracked
    # The untracked manifest wins when it exists.
    (tmp_path/'runs/49/data').mkdir()
    (tmp_path/'runs/49/data/manifest.json').write_text(json.dumps({'counts':[{'train':1,'val':2}]}))
    assert n.load_manifest(root=tmp_path)[1]==tmp_path/'runs/49/data/manifest.json'
    # Neither file: one message with the restore command, no traceback.
    with pytest.raises(SystemExit) as stop: n.load_manifest(root=tmp_path/'empty')
    assert 'scaling49.py prepare --out runs/49/data' in str(stop.value)
    p=subprocess.run([sys.executable,str(HERE/'numbers49.py'),'--manifest',str(tmp_path/'absent.json')],text=True,capture_output=True)
    assert p.returncode==1 and 'Restore it with:' in p.stderr and 'Traceback' not in p.stderr

def test_numbers49_output_equals_the_recorded_log():
    root=HERE.parents[1]
    p=subprocess.run([sys.executable,str(HERE/'numbers49.py'),'--manifest',str(root/'runs/49/prepare.log')],text=True,capture_output=True)
    assert p.returncode==0,p.stderr
    assert p.stdout==(root/'runs/49/numbers.log').read_text()
    assert '30M_target_compute=108000000000000000' in p.stdout   # the figure Chapter 49 section 49.3 cites

