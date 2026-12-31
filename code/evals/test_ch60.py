"""Chapter 60 demonstration entry points have meaningful exit contracts."""
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent

def run(name,*args):
    return subprocess.run([sys.executable,str(HERE/name),*args],capture_output=True,text=True,
                          timeout=30,env={**os.environ,'OMP_NUM_THREADS':'4'})

def test_measurement_cli_reports_all_named_invariants(tmp_path):
    out=tmp_path/'measurements.json'
    result=run('measure_ch60.py','--out',str(out))
    assert result.returncode==0,result.stderr
    data=json.loads(result.stdout)
    assert json.loads(out.read_text())==data
    assert data['passed']==data['total']==len(data['invariants'])
    assert all(data['invariants'].values())
    assert data['gradient_error'] < 1e-8

def test_deliberate_false_property_exits_nonzero_and_shrinks():
    result=run('shrink_demo.py')
    assert result.returncode==1
    assert 'tokens=[0]' in result.stderr
    assert 'additional target token' in result.stderr

def test_mutation_demo_requires_original_pass_and_mutant_failure():
    result=run('mutation_ch60.py')
    assert result.returncode==0,result.stderr
    assert result.stdout.splitlines()==[
        'original causal attention: PASS',
        'mutant ignores mask: KILLED by future-token perturbation']

def test_reader_outputs_refuse_the_reference_bundle():
    for name,flag in [('measure_ch60.py','--out'),('train_checks.py','--output'),('api_probe_ch60.py','--out')]:
        result=run(name,flag,str(HERE.parents[1]/'runs/workdir/forbidden.json'))
        assert result.returncode==2 and 'author evidence' in result.stderr,(name,result.stderr)


def test_done_when_fails_on_fresh_dir_and_rejects_reference_text(tmp_path):
    sys.path.insert(0,str(HERE))
    from check_ch60 import abstract_problems,chapter_abstract,log_problems
    result=run('check_ch60.py','--dir',str(tmp_path))
    assert result.returncode==1 and 'measurements.json missing' in result.stdout
    # The copy guard is only as good as the extraction: the markers must still find the abstract.
    chapter=HERE.parents[1]/'tutorial/60_testing_ml_code.md'
    reference=chapter_abstract(chapter,'A measured-result abstract to revise:','Research-discussion')
    assert 120<=len(reference.split())<=180
    assert any('reference abstract' in p for p in abstract_problems(reference,reference))
    assert any('reference abstract' in p for p in abstract_problems(reference.replace(' ','\n  '),reference))
    ref_log=HERE.parents[1]/'runs/research/reference/ch60/log.md'
    if ref_log.is_file():
        assert log_problems(ref_log.read_text())  # the author's unscored log does not pass
