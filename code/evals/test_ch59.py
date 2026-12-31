"""CPU tests: mathematics, label provenance, execution boundary, shared-harness plugins."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import pytest
from ch59_metrics import retrieval_metrics,cohen,fleiss,pass_at_k,rate
from ch59_data import pairs,problems
from ch59_sandbox import execute,validate


def test_retrieval():
    r=retrieval_metrics(['x','a','b'],{'a','b'},3)
    assert r['recall']==1 and r['rr']==0.5
    assert r['ndcg']==pytest.approx(0.6934264036172708)
    with pytest.raises(ValueError):retrieval_metrics(['a','a'],{'a'},2)


def test_pass_estimator_exhaustive():
    from itertools import combinations
    for n in range(1,9):
        for c in range(n+1):
            for k in range(1,n+1):
                samples=list(combinations(range(n),k))
                direct=sum(any(i<c for i in row) for row in samples)/len(samples)
                assert pass_at_k(n,c,k)==pytest.approx(direct)
    with pytest.raises(ValueError):pass_at_k(2,1,3)


def test_agreement():
    assert cohen(['A','A','B','B'],['A','B','B','B'])['kappa']==0.5
    assert fleiss([[2,0],[0,2]])['kappa']==1
    assert cohen(['A'],['A'])['kappa'] is None
    assert rate(0,0) is None


def test_data_provenance():
    assert len(pairs())==50 and len(problems())==30
    assert all(x['human_1'] is None for x in pairs())
    assert len({p['name'] for p in problems()})==30

@pytest.mark.parametrize('item',problems(),ids=lambda x:x['name'])
def test_reference_program(item):
    assert execute(item['reference'],item['tests'])['status']=='pass'

@pytest.mark.parametrize('source',[
    'import os\ndef solve(x): return x',
    'def solve(x): return open("file").read()',
    'def solve(x): return x.__class__',
    'def solve(x): return eval(x)',
    'def solve(x): return __import__("socket")',
])
def test_reject_capabilities(source):
    assert execute(source,[])['status']=='rejected'


def test_infinite_loop_bounded():
    assert execute('def solve(x):\n    while True: pass',[[1,1]])['status'] in ('resource_or_runtime','timeout')


def test_plugin_contract():
    from ch59_plugin import judge_vote,RubricJudge
    item={'id':'test','references':['A'],'metadata':{'question':'Which?'}}
    assert judge_vote('A',item)==1 and judge_vote('A or B',item)==0
    judge=RubricJudge(lambda p:'TIE')
    assert judge('answer',item)==1 and judge.records[0]['choice']=='TIE'


def test_kernel_denies_network():
    import subprocess
    p=subprocess.run([sys.executable,str(Path(__file__).parent/'ch59_sandbox.py'),'--probe-network'],capture_output=True,text=True,timeout=3)
    assert p.returncode==0 and p.stdout.strip()=='socket_denied_errno=1'


def test_out_guard_and_default():
    import ch59_run
    assert ch59_run.OUT==ch59_run.ROOT/'work/chapters/ch59'  # reader default, not runs/59
    with pytest.raises(SystemExit,match='author evidence'):
        ch59_run.resolve_out('runs/research/reference/ch59')


def test_missing_weights_is_a_friendly_exit(tmp_path,monkeypatch):
    import ch59_run
    monkeypatch.setattr(ch59_run,'REF',tmp_path)
    with pytest.raises(SystemExit,match='Chapter 58'):
        ch59_run.model_path('minilm')


def test_done_when_check_needs_reader_work(tmp_path):
    import json
    from ch59_report import check
    assert len(check(tmp_path))==6  # card, log, prediction, score, table, abstract
    (tmp_path/'suite.json').write_text(json.dumps({'padding_identity':{}}))
    (tmp_path/'suite_card.md').write_text('# card\n')
    log=('Prediction (write before running): padding raises B identity wins by at least 10 of 100\n'
         '| Original | Baseline | 14 | 71 | ties dominate |\n| Padded B | up | 46 | 31 | B gains |\n')
    (tmp_path/'log.md').write_text(log)
    assert any('score' in p for p in check(tmp_path))
    (tmp_path/'log.md').write_text(log+'Prediction score (met / failed / unresolved): supported, +32\n')
    (tmp_path/'abstract.md').write_text('word '*150)
    assert check(tmp_path)==[]
    (tmp_path/'log.md').write_text(log.replace('| 46 |','| Fill from your run |')+'Prediction score: supported\n')
    assert check(tmp_path)


def test_done_when_rejects_copied_abstract(tmp_path):
    import ch59_report
    chapter = (ch59_report.ROOT/'tutorial/59_evaluating_systems.md').read_text()
    original = next(line[2:] for line in chapter.splitlines() if line.startswith('> We evaluated a local system suite'))
    (tmp_path/'abstract.md').write_text(original)
    assert any('copies' in p for p in ch59_report.check(tmp_path))
    (tmp_path/'abstract.md').write_text('My opening sentence. ' + original)
    assert any('copies' in p for p in ch59_report.check(tmp_path))
    (tmp_path/'abstract.md').write_text(' '.join(f'novelword{i}' for i in range(150)))
    assert not any('copies' in p for p in ch59_report.check(tmp_path))


def test_done_when_rejects_copy_of_reference_bundle(tmp_path):
    import json, shutil
    import ch59_report
    ref = ch59_report.ROOT/'runs/research/reference/ch59'
    if not (ref/'log.md').is_file():
        pytest.skip('author reference bundle absent')
    shutil.copytree(ref, tmp_path/'mine')
    assert ch59_report.check(tmp_path/'mine')  # straight copy fails
    # Even with every other condition met, the reference's placeholder prediction is refused.
    mine = tmp_path/'mine'
    (mine/'suite.json').write_text(json.dumps({'padding_identity': {}}))
    (mine/'suite_card.md').write_text('# card\n')
    (mine/'log.md').write_text((ref/'log.md').read_text()
        + '| Original | Baseline | 14 | 71 | ties dominate |\n| Padded B | up | 46 | 31 | B gains |\n'
        + 'Prediction score: met\n')
    (mine/'abstract.md').write_text(' '.join(f'novelword{i}' for i in range(150)))
    problems = ch59_report.check(mine)
    assert any('reference Prediction' in p for p in problems), problems
    log = (mine/'log.md').read_text().replace('- Prediction: Not preregistered',
                                               '- Prediction: padding adds at least 10 B wins. Not preregistered')
    (mine/'log.md').write_text(log)
    assert ch59_report.check(mine) == []


def test_ch59_scripts_keep_matplotlib_cache_out_of_the_tree():
    """Importing the Chapter 59 scripts must not create files under the reader's work/ folder."""
    import pathlib
    here = pathlib.Path(__file__).resolve().parent
    for name in ('ch59_run.py', 'ch59_report.py'):
        lines = [l for l in (here / name).read_text().splitlines() if 'MPLCONFIGDIR' in l]
        assert lines, name
        for line in lines:
            assert 'gettempdir' in line and 'work/' not in line.split('#')[0], (name, line)
