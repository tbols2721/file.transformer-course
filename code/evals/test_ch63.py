"""CPU numerical contracts; fixtures are mathematical examples, not fabricated evals."""
import importlib.util
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from claims63 import adjust, factorial, mcnemar, sign_test, paired_bootstrap, beta_win

@pytest.mark.parametrize('bad',[[],[float('nan')],[float('inf')],[[1,2]]])
def test_invalid_sign_vectors(bad):
    with pytest.raises(ValueError): sign_test(bad)

def test_sign_exact_and_ties():
    assert sign_test([1]*8)['p']==2/256
    assert sign_test([1]*2+[-1]*6)['p']==74/256
    assert sign_test([0,0])==dict(wins=0,losses=0,ties=2,p=1.)

def test_mcnemar_discordance_and_swap():
    a=[1]*10+[0]*8+[1]*2; b=[1]*10+[1]*8+[0]*2
    x,y=mcnemar(a,b),mcnemar(b,a)
    assert x['p']==y['p']==.109375
    assert x['delta']==-y['delta']==.3
    assert x['b_only']==8 and x['a_only']==2

@pytest.mark.parametrize('a,b',[([0],[1,0]),([.5],[1]),([0],[2])])
def test_mcnemar_rejects_bad_pairs(a,b):
    with pytest.raises(ValueError): mcnemar(a,b)

def test_factorial_interaction_identity():
    # Additive toy effects: intercept 2, W .3, S -.2, interaction zero.
    x=np.array([[[2,1.8],[2.3,2.1]],[[3,2.8],[3.3,3.1]]])
    c=factorial(x)
    np.testing.assert_allclose(c['warmup'],.3)
    np.testing.assert_allclose(c['smoothing'],-.2)
    np.testing.assert_allclose(c['interaction'],0,atol=1e-14)
    x[:,1,1]+=.4
    np.testing.assert_allclose(factorial(x)['interaction'],.4)

def test_bootstrap_matches_ch42():
    path=Path(__file__).resolve().parents[1]/'eval/bootstrap_ci.py'
    spec=importlib.util.spec_from_file_location('ch42_bootstrap',path)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    a=np.array([1.,3.,-2.,7.]); b=a+[.2,.4,-.1,.8]
    actual=paired_bootstrap(a,b); reference=mod.paired_ci(b,a)
    for k in actual: assert actual[k]==reference[k]

def test_pairing_removes_shared_offset():
    assert paired_bootstrap([1,100,-20],[2,101,-19])==dict(mean=1.,low=1.,high=1.)

def test_corrections_unsorted_hand_answer():
    r=adjust([.01,.04,.03])
    np.testing.assert_allclose(r['bonferroni'],[.03,.12,.09])
    np.testing.assert_allclose(r['holm'],[.03,.06,.06])
    np.testing.assert_allclose(r['bh'],[.03,.04,.04])

@pytest.mark.parametrize('bad',[[-.1],[1.1],[]])
def test_invalid_pvalues(bad):
    with pytest.raises(ValueError): adjust(bad)

def test_bayes_uniform_and_all_positive():
    assert beta_win([0,0])['mean']==.5
    x=beta_win([1]*8)
    assert x['a']==9 and x['b']==1 and x['mean']==.9
    assert x['probability_above_half']==1-.5**9

def test_factorial_shape():
    with pytest.raises(ValueError): factorial([[1,2],[3,4]])


def _check_ch63(*args):
    import subprocess
    script = Path(__file__).resolve().parent/'check_ch63.py'
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True, timeout=60)


def test_done_when_fails_cleanly_on_fresh_dir_outside_repo(tmp_path):
    # A fresh clone has no work/chapters/ch63; any --dir, even outside the repo, must give a clean FAIL.
    p = _check_ch63('--dir', str(tmp_path))
    assert p.returncode == 1 and 'Traceback' not in p.stderr, p.stderr
    assert 'log.md missing' in p.stdout and 'abstract.md missing' in p.stdout and 'factorial' in p.stdout


def test_done_when_rejects_copy_of_reference(tmp_path):
    import shutil
    from check_ch63 import REF, ROOT
    if not (REF/'abstract.md').is_file() or not (ROOT/'runs/63/factorial/cells.jsonl').is_file():
        pytest.skip('author reference bundle absent')
    shutil.copytree(REF, tmp_path/'mine')
    shutil.copytree(ROOT/'runs/63/factorial', tmp_path/'mine/factorial')
    p = _check_ch63('--dir', str(tmp_path/'mine'))
    assert p.returncode == 1 and "model abstract" in p.stdout, p.stdout + p.stderr
    # Whitespace changes do not turn the reference abstract into your own text.
    text = (REF/'abstract.md').read_text()
    (tmp_path/'mine/abstract.md').write_text('  ' + text.replace(' ', '\n'))
    p = _check_ch63('--dir', str(tmp_path/'mine'))
    assert p.returncode == 1 and "model abstract" in p.stdout
