"""Default tests are CPU only and use no model downloads."""
import json
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).parent))
from scorers import arithmetic,extract_integer,normalized,numeric_close,set_f1,constraints,trusted_subprocess
from harness import cache_key,load_task,run,ROOT

@pytest.mark.parametrize('text,want',[('FINAL: 1,234',1234),('FINAL: -2',-2),('work 2+2=4\nFINAL: 4',4),('4',4),('14,0',None),('FINAL: 4\nFINAL: 5',None),('Maybe 4 or 5',None),('FINAL: 4.5',None)])
def test_extract(text,want): assert extract_integer(text)==want

def test_normalized():
    assert normalized('  LayerNorm. ',{'references':['layernorm']})==1
    assert normalized('not LayerNorm',{'references':['layernorm']})==0

def test_numeric_and_set():
    assert numeric_close('1.000001',1)
    assert not numeric_close('nan',1)
    assert not numeric_close('inf','inf')
    assert set_f1(['a','b'],['b','c'])==.5
    assert set_f1([],[])==1

def test_constraints():
    def item(r): return {'metadata':{'constraints':r}}
    assert constraints('river is very calm today',item({'words':5,'contains':'river'}))==1
    assert constraints('rivers are very calm today',item({'words':5,'contains':'river'}))==0
    assert constraints('{"x":1,"x":1}',item({'json_keys':['x']}))==0
    assert constraints('```json\n{"x":1}\n```',item({'json_keys':['x']}))==0
    with pytest.raises(ValueError): constraints('x',item({'unknown':1}))

def test_data_contract():
    for name,n in [('arithmetic',200),('instructions',60),('papers',40)]:
        task,items=load_task(ROOT/'code/evals/tasks/registry.json',name)
        assert len(items)==n
        if name=='arithmetic':
            assert all(arithmetic(x['references'][0],x)==1 for x in items)
        if name=='papers': assert all((ROOT/x['metadata']['source']).is_file() for x in items)

def test_cache_invalidation():
    key=cache_key('m',{'prompt':'a'}, {'seed':1})
    assert key!=cache_key('m',{'prompt':'b'},{'seed':1})
    assert key!=cache_key('m',{'prompt':'a'},{'seed':2})
    assert key!=cache_key('n',{'prompt':'a'},{'seed':1})

def test_resume_and_failure(tmp_path):
    class Fake:
        identity={'model':'fixture'}
        def generate(self,items,params): return [{'text':'FINAL: '+i['references'][0]} for i in items]
    task,items=load_task(ROOT/'code/evals/tasks/registry.json','arithmetic',3)
    a=run(task,items,Fake(),{},tmp_path/'out',tmp_path/'cache',2)
    b=run(task,items,Fake(),{},tmp_path/'out',tmp_path/'cache',2)
    assert a['accuracy']['mean']==b['accuracy']['mean']==1
    assert b['cache_hits']==3
    class Broken(Fake):
        identity={'model':'broken'}
        def generate(self,items,params): raise TimeoutError('fixture')
    c=run(task,items,Broken(),{},tmp_path/'bad',tmp_path/'cache',2)
    assert c['failures']==3 and c['accuracy']['mean']==0

def test_trusted_execution():
    assert trusted_subprocess('assert 2+2==4')['passed']
    assert not trusted_subprocess('assert 2+2==5')['passed']
    assert trusted_subprocess('while True: pass',timeout=.05)['timeout']

def test_statistical_contracts():
    from ch58_stats import exact_sign,holm
    assert exact_sign(8,2)==.109375
    assert exact_sign(0,0)==1
    assert exact_sign(8,2)==exact_sign(2,8)
    assert holm([.03,.001,.9])==pytest.approx([.06,.003,.9])

def test_task_mutation_detected(tmp_path):
    task,items=load_task(ROOT/'code/evals/tasks/registry.json','arithmetic',1)
    (tmp_path/'arithmetic.jsonl').write_text(json.dumps(items[0])+'\n')
    (tmp_path/'registry.json').write_text(json.dumps({'arithmetic':task}))
    with pytest.raises(ValueError,match='checksum'): load_task(tmp_path/'registry.json','arithmetic')

def test_rejected_bold_is_deliberate():
    item={'references':['880']}
    assert arithmetic('**FINAL: 880**',item)==0
    assert arithmetic('**FINAL: 880**'.replace('**',''),item)==1
    assert arithmetic('FINAL: 880\nFINAL: 881',item)==0

def test_greedy_cache_tracks_batch_neighbors(tmp_path):
    class BatchSensitive:
        identity={'model':'batch-fixture'}
        calls=[]
        def generate(self,items,params):
            self.calls.append([x['id'] for x in items])
            return [{'text':i['references'][0]} for i in items]
    task,items=load_task(ROOT/'code/evals/tasks/registry.json','arithmetic',3)
    runner=BatchSensitive()
    run(task,items,runner,{'temperature':0},tmp_path/'a',tmp_path/'cache',2)
    changed=run(task,list(reversed(items)),runner,{'temperature':0},tmp_path/'b',tmp_path/'cache',2)
    assert changed['cache_hits']==0
    # Losing one cache entry retries the original full batch rather than shrinking it.
    from harness import digest
    batch=items[:2]; execution={'temperature':0,'batch_context':[digest(x) for x in batch]}
    key=cache_key(runner.identity,batch[0],execution)
    (tmp_path/'cache'/f'{key}.json').unlink()
    runner.calls=[]
    run(task,items,runner,{'temperature':0},tmp_path/'c',tmp_path/'cache',2)
    assert runner.calls==[[x['id'] for x in batch]]


def test_out_guard_refuses_author_reference():
    # Walkthrough 4: reader outputs never land in the author's reference tree.
    from harness import output_dir
    with pytest.raises(SystemExit,match='author evidence'):
        output_dir(ROOT/'runs/research/reference/ch58/x')
    assert output_dir(ROOT/'work/chapters/ch58')==(ROOT/'work/chapters/ch58').resolve()


def test_done_when_fails_on_empty_bundle_and_passes_on_reader_work(tmp_path):
    import check_ch58, eval_diagnostics, portfolio, sys
    assert not all(ok for _,ok,_ in check_ch58.checks(tmp_path))
    argv=sys.argv
    try:
        sys.argv=['eval_diagnostics.py','--out',str(tmp_path)]; eval_diagnostics.main()
        (tmp_path/'eval_card.md').write_text('my card\n')
        sys.argv=['portfolio.py','--out',str(tmp_path)]; portfolio.main()
    finally: sys.argv=argv
    assert (tmp_path/'eval_card.md').read_text()=='my card\n'   # never overwritten
    assert not all(ok for _,ok,_ in check_ch58.checks(tmp_path))   # starter log, no abstract
    words=('Under the strict arithmetic parser Qwen2.5 scored 0.60 and Qwen3 0.365; a post-hoc bold diagnostic '
           'raised Qwen3 to 0.92. '*12).split()[:150]
    (tmp_path/'abstract.md').write_text(' '.join(words)+'\n')
    (tmp_path/'log.md').write_text('Prediction: Qwen3 changes more, by at least 0.2.\nPrediction score: met (Qwen3 +0.555).\n')
    assert all(ok for _,ok,_ in check_ch58.checks(tmp_path))


@pytest.mark.parametrize('prediction', ['   ', '\t', '____', '[write yours]'])
def test_done_when_rejects_blank_prediction(tmp_path, prediction):
    import check_ch58
    (tmp_path/'log.md').write_text(f'Prediction: {prediction}\nPrediction score: met (observed change).\n')
    log_check = next(row for row in check_ch58.checks(tmp_path) if row[0] == 'log')
    assert not log_check[1]
